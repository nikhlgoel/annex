//! A reader/writer lock in which a waiting writer goes first.
//!
//! Searches share the graph and writes take it alone. Readers must not keep a writer out: with a lock that lets a new
//! reader in while older ones are still inside, a steady stream of searches can hold the graph forever, and a polling
//! lock once kept a write waiting for minutes behind a tight loop of searches (RESULTS R51). Whether `std::sync::RwLock`
//! itself prefers writers depends on the platform (it does on Linux; it is not promised elsewhere), so the order is kept
//! here: a writer counts itself in `writers` and holds the turnstile from the moment it queues until it holds the lock,
//! and a reader that sees a writer counted passes the turnstile first, which parks it behind that writer. With no writer
//! about, a reader touches only the counter and the lock. A waiting thread is parked by the operating system, never
//! spinning.
//!
//! A write that panics leaves the value as far as it got, which for the graph is a half-made insert or purge. So the
//! lock is then **broken**: every later read and write is refused with [`Broken`] instead of handing out the value
//! (L34). The owner rebuilds from its own records.
//!
//! Nothing here knows about Python. The rule for the binding layer is: never block in this lock while holding the GIL,
//! because a reader inside may be a search that calls back into Python and needs the GIL to finish.
//! [`WriterFirst::read_beside`] is that rule as code, with the GIL abstracted as an outer lock.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Mutex, PoisonError, RwLock, RwLockReadGuard, RwLockWriteGuard, TryLockError};

/// A reader/writer lock that serves a queued writer before new readers.
pub struct WriterFirst<T> {
    inner: RwLock<T>,
    /// Writers queued for the lock or about to take it.
    writers: AtomicUsize,
    /// Held by a queued writer until it holds the lock; readers that see a writer counted wait here, behind it.
    turnstile: Mutex<()>,
}

/// A write panicked while it held the lock: the value may be half-changed and is not handed out again.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Broken;

impl core::fmt::Display for Broken {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "a write panicked while it held the lock; the value may be half-changed")
    }
}

impl std::error::Error for Broken {}

/// Counts a writer in for as long as it lives, so that a wait that unwinds cannot leave readers parked behind nobody.
struct Queued<'a>(&'a AtomicUsize);

impl<'a> Queued<'a> {
    fn new(writers: &'a AtomicUsize) -> Self {
        writers.fetch_add(1, Ordering::AcqRel);
        Queued(writers)
    }
}

impl Drop for Queued<'_> {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::AcqRel);
    }
}

impl<T> WriterFirst<T> {
    pub fn new(value: T) -> Self {
        WriterFirst {
            inner: RwLock::new(value),
            writers: AtomicUsize::new(0),
            turnstile: Mutex::new(()),
        }
    }

    /// Shared access, behind any writer already queued.
    pub fn read(&self) -> Result<RwLockReadGuard<'_, T>, Broken> {
        if self.writers.load(Ordering::Acquire) > 0 {
            // the turnstile guards nothing but the order of arrival: a panic while it was held breaks nothing
            drop(self.turnstile.lock().unwrap_or_else(PoisonError::into_inner));
        }
        self.inner.read().map_err(|_| Broken)
    }

    /// Shared access if it can be had at once with no writer queued, `None` otherwise. For a caller that must not block
    /// where it is: see [`read_beside`](Self::read_beside).
    pub fn try_read(&self) -> Option<Result<RwLockReadGuard<'_, T>, Broken>> {
        if self.writers.load(Ordering::Acquire) > 0 {
            return None;
        }
        match self.inner.try_read() {
            Ok(guard) => Some(Ok(guard)),
            Err(TryLockError::Poisoned(_)) => Some(Err(Broken)),
            Err(TryLockError::WouldBlock) => None,
        }
    }

    /// Shared access for a caller that holds an outer lock (the GIL) which a reader already inside may need in order to
    /// finish. It takes the lock only when that can be done at once; otherwise it calls `wait_without` with a function
    /// that blocks until a reader could get in, and `wait_without` must run it with the outer lock released (the binding
    /// layer passes `py.detach`). Then it tries again: a writer that queued meanwhile goes first. Blocking here while
    /// holding the outer lock would deadlock: the reader inside waits for the outer lock, the queued writer for that
    /// reader, and this caller for the writer.
    pub fn read_beside(
        &self,
        mut wait_without: impl FnMut(&(dyn Fn() + Sync)),
    ) -> Result<RwLockReadGuard<'_, T>, Broken>
    where
        T: Send + Sync,
    {
        loop {
            if let Some(got) = self.try_read() {
                return got;
            }
            wait_without(&|| drop(self.read()));
        }
    }

    /// Exclusive access if it can be had at once, `None` otherwise: for a short write by a caller that must not block
    /// where it is. It does not queue, so no reader is held back on its account.
    pub fn try_write(&self) -> Option<Result<RwLockWriteGuard<'_, T>, Broken>> {
        match self.inner.try_write() {
            Ok(guard) => Some(Ok(guard)),
            Err(TryLockError::Poisoned(_)) => Some(Err(Broken)),
            Err(TryLockError::WouldBlock) => None,
        }
    }

    /// Exclusive access: queue, so that no new reader gets in, and take the lock once the readers inside have left.
    pub fn write(&self) -> Result<RwLockWriteGuard<'_, T>, Broken> {
        let _queued = Queued::new(&self.writers);
        let _turn = self.turnstile.lock().unwrap_or_else(PoisonError::into_inner);
        self.inner.write().map_err(|_| Broken)
    }

    /// Exclusive access even after a write panicked, for one purpose: dropping data the value holds a copy of. The value
    /// may be half-changed, so nothing may be read from it.
    pub fn write_even_if_broken(&self) -> RwLockWriteGuard<'_, T> {
        let _queued = Queued::new(&self.writers);
        let _turn = self.turnstile.lock().unwrap_or_else(PoisonError::into_inner);
        self.inner.write().unwrap_or_else(PoisonError::into_inner)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicBool, AtomicU64};
    use std::sync::{mpsc, Arc};
    use std::time::{Duration, Instant};

    #[test]
    fn readers_hold_the_lock_at_the_same_time() {
        let lock = WriterFirst::new(0u32);
        let (tx, rx) = mpsc::channel();
        std::thread::scope(|s| {
            let first = lock.read().unwrap();
            s.spawn(|| {
                // an exclusive lock parks this thread until `first` is dropped, and `first` waits for this message
                let second = lock.read().unwrap();
                tx.send(*second).unwrap();
            });
            let got = rx.recv_timeout(Duration::from_secs(10));
            drop(first);
            assert_eq!(got, Ok(0), "a second reader was kept out while the first held the lock");
        });
    }

    #[test]
    fn a_writer_gets_in_while_readers_overlap_without_a_gap() {
        // Four readers each hold the lock for a millisecond and take it again at once, staggered so that some reader is
        // always inside: a lock that admits a new reader whenever one is inside never lets the writer in.
        let lock = WriterFirst::new(0u64);
        let stop = AtomicBool::new(false);
        let reads = AtomicUsize::new(0);
        std::thread::scope(|s| {
            for r in 0..4u64 {
                let (lock, stop, reads) = (&lock, &stop, &reads);
                s.spawn(move || {
                    std::thread::sleep(Duration::from_micros(250 * r));
                    while !stop.load(Ordering::Relaxed) {
                        let g = lock.read().unwrap();
                        std::thread::sleep(Duration::from_millis(1));
                        drop(g);
                        reads.fetch_add(1, Ordering::Relaxed);
                    }
                });
            }
            std::thread::sleep(Duration::from_millis(50));
            let t = Instant::now();
            for _ in 0..20 {
                *lock.write().unwrap() += 1;
            }
            let waited = t.elapsed();
            stop.store(true, Ordering::Relaxed);
            assert!(
                waited < Duration::from_secs(5),
                "20 writes took {waited:?} beside the readers"
            );
        });
        assert_eq!(*lock.read().unwrap(), 20);
        assert!(reads.load(Ordering::Relaxed) > 0);
    }

    #[test]
    fn a_new_reader_does_not_overtake_a_queued_writer() {
        let lock = WriterFirst::new(());
        let held = lock.read().unwrap();
        std::thread::scope(|s| {
            let writer = s.spawn(|| drop(lock.write().unwrap()));
            let t = Instant::now();
            while lock.writers.load(Ordering::Acquire) == 0 {
                assert!(t.elapsed() < Duration::from_secs(10), "the writer never queued");
                std::thread::yield_now();
            }
            assert!(lock.try_read().is_none(), "a new reader overtook a queued writer");
            drop(held);
            writer.join().unwrap();
        });
        assert!(lock.try_read().is_some());
    }

    #[test]
    fn try_write_waits_for_nobody_and_gets_in_only_when_the_lock_is_free() {
        let lock = WriterFirst::new(1u32);
        let held = lock.read().unwrap();
        assert!(lock.try_write().is_none());
        assert_eq!(lock.writers.load(Ordering::Acquire), 0);
        drop(held);
        *lock.try_write().expect("the lock is free").unwrap() += 1;
        assert_eq!(*lock.read().unwrap(), 2);
    }

    #[test]
    fn a_panic_under_the_write_lock_breaks_the_lock_for_good() {
        // L34: the value a panicking write leaves may be half-changed, so it is not handed out again
        let lock = WriterFirst::new(7u32);
        let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let mut g = lock.write().unwrap();
            *g = 8;
            panic!("inside a write");
        }));
        assert!(r.is_err());
        assert_eq!(lock.writers.load(Ordering::Acquire), 0, "the writer stayed counted");
        assert_eq!(lock.read().err(), Some(Broken));
        assert_eq!(lock.write().err(), Some(Broken));
        assert!(matches!(lock.try_read(), Some(Err(Broken))));
        assert!(matches!(lock.try_write(), Some(Err(Broken))));
        assert_eq!(lock.read_beside(|wait| wait()).err(), Some(Broken));
        // an erasure must still be able to drop what the value holds (the graph's 8-bit codes)
        assert_eq!(*lock.write_even_if_broken(), 8);
    }

    #[test]
    fn a_panic_under_a_read_guard_breaks_nothing() {
        let lock = WriterFirst::new(3u32);
        let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _g = lock.read().unwrap();
            panic!("inside a search");
        }));
        assert!(r.is_err());
        *lock.write().unwrap() += 1;
        assert_eq!(*lock.read().unwrap(), 4);
    }

    /// The protocol of the binding layer under load, with the GIL played by a mutex: callable searches hold a shared
    /// guard and keep taking and giving back the "GIL" (a Python callback runs with it, and the interpreter hands it to
    /// other threads between bytecodes); accessors keep the "GIL" and take the lock through `read_beside`; writers and
    /// plain searches give the "GIL" up and block in the lock. If any thread blocked in the lock while holding the
    /// "GIL", a callable search inside would wait for the "GIL", the queued writer for that search, and the blocked
    /// thread for the writer: everything would stop, and the watchdog below would see no progress.
    #[test]
    fn callable_searches_accessors_and_queued_writers_never_deadlock() {
        struct Shared {
            gil: Mutex<()>,
            lock: WriterFirst<Vec<u64>>,
            stop: AtomicBool,
            ops: [AtomicU64; 4], // callable searches, accessors, writes, plain searches
        }
        let sh = Arc::new(Shared {
            gil: Mutex::new(()),
            lock: WriterFirst::new(vec![0u64; 64]),
            stop: AtomicBool::new(false),
            ops: Default::default(),
        });
        let mut handles = Vec::new();
        for (role, count) in [(0usize, 4usize), (1, 3), (2, 2), (3, 3)] {
            for t in 0..count {
                let sh = Arc::clone(&sh);
                handles.push(std::thread::spawn(move || {
                    let mut gil = Some(sh.gil.lock().unwrap());
                    let mut n = t as u64;
                    while !sh.stop.load(Ordering::Relaxed) {
                        n += 1;
                        match role {
                            0 => {
                                let g = sh
                                    .lock
                                    .read_beside(|wait| {
                                        drop(gil.take());
                                        wait();
                                        gil = Some(sh.gil.lock().unwrap());
                                    })
                                    .unwrap();
                                // the callback runs, and the "GIL" is handed round meanwhile
                                for i in 0..8 {
                                    drop(gil.take());
                                    if (n + i).is_multiple_of(3) {
                                        std::thread::yield_now();
                                    }
                                    gil = Some(sh.gil.lock().unwrap());
                                    std::hint::black_box(g[(n + i) as usize % 64]);
                                }
                                drop(g);
                            }
                            1 => {
                                let g = sh
                                    .lock
                                    .read_beside(|wait| {
                                        drop(gil.take());
                                        wait();
                                        gil = Some(sh.gil.lock().unwrap());
                                    })
                                    .unwrap();
                                std::hint::black_box(g.len());
                            }
                            2 => {
                                drop(gil.take());
                                {
                                    let mut g = sh.lock.write().unwrap();
                                    let i = n as usize % 64;
                                    g[i] += 1;
                                }
                                gil = Some(sh.gil.lock().unwrap());
                            }
                            _ => {
                                drop(gil.take());
                                {
                                    let g = sh.lock.read().unwrap();
                                    std::hint::black_box(g.iter().sum::<u64>());
                                }
                                gil = Some(sh.gil.lock().unwrap());
                            }
                        }
                        sh.ops[role].fetch_add(1, Ordering::Relaxed);
                        // give the "GIL" up between operations, as the interpreter does between bytecodes
                        drop(gil.take());
                        gil = Some(sh.gil.lock().unwrap());
                    }
                }));
            }
        }
        let total = |sh: &Shared| sh.ops.iter().map(|a| a.load(Ordering::Relaxed)).sum::<u64>();
        let (start, mut last, mut last_change) = (Instant::now(), 0u64, Instant::now());
        while start.elapsed() < Duration::from_secs(3) {
            std::thread::sleep(Duration::from_millis(50));
            let now = total(&sh);
            if now != last {
                (last, last_change) = (now, Instant::now());
            }
            // the threads are left behind on a failure: a deadlocked thread cannot be joined
            assert!(
                last_change.elapsed() < Duration::from_secs(2),
                "no progress for 2 s: deadlock ({:?})",
                sh.ops.iter().map(|a| a.load(Ordering::Relaxed)).collect::<Vec<_>>()
            );
        }
        sh.stop.store(true, Ordering::Relaxed);
        for h in handles {
            h.join().unwrap();
        }
        let ops: Vec<u64> = sh.ops.iter().map(|a| a.load(Ordering::Relaxed)).collect();
        assert!(ops.iter().all(|&n| n > 0), "every kind of thread got through: {ops:?}");
        let writes = sh.lock.read().unwrap().iter().sum::<u64>();
        assert_eq!(writes, ops[2], "every write landed once");
    }
}
