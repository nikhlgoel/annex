# Concurrency: every lock, the order the code follows, and the reads that take none

Audited 2026-12-16 (lock audit; tests in `tests/test_lock_hunt.py` and `tests/test_security_hunt.py`). Line numbers are
those of this revision. The Rust kernel's graph lock is being changed to a shared read lock in separate work, so its
rows describe the `Mutex` design as read here.

## The locks

| Lock | Where | Type | Protects | Held across |
|---|---|---|---|---|
| Collection lock `Collection._lock` | `src/annex/db.py:339` | `threading.RLock` | every write to the collection's in-memory state (version table, visibility arrays, payload index, BM25 index, field statistics, owner counts, scope serials) and to its store; reads that must not see half a transaction (`get` `db.py:794`, `ids_where` `:1610`, `owned_by` `:1653`, `stats` `:1955`) | the log append and its fsync (`_write`, `db.py:577`), a memtable flush and compaction (`maybe_flush`, `:599`; file writes and fsyncs), a save of the graph (`_save_graph`; a file write and fsync), an erasure's purge and verification scan of every file (`erase_many`, `:1752`), an index rebuild (`:1888`), the native graph's write lock (`index.add`/`add_many`/`purge`/`remove` inside it), and, in the retry path of a search (`_consistent_read`, `:1322`), a whole search including the `allow` and `scope_visible` callables and certificate signing (`:1566-1567`). It is exposed as `Collection.write_lock` (`:1657`) so `ScopedCollection` can make check-then-write one step |
| Payload index lock | `src/annex/query/payload.py:70` | the collection lock (passed in at `db.py:349`) | lazily built inverted and sorted lists (`ensure` `:93`, `ensure_range` `:116`), and the locked retry of a range slice (`range_keys` `:164`) | building a list: one pass over the version table |
| Snapshot registry lock `SnapshotRegistry._lock` | `src/annex/mvcc.py:67` | `threading.Lock` | the open readers and their sequence numbers | nothing: dict operations, and `read()` (an attribute load, `db.py:1295-1296`) inside `acquire_current` (`mvcc.py:86`) |
| Rewrite epoch `Collection._epoch` | `src/annex/db.py:1274`, `_rewriting` `:1278` | a sequence counter (odd while an erasure or rebuild runs), changed only under the collection lock | readers against versions vanishing (erasure) or keys being renumbered (rebuild) | the erasure or rebuild it brackets |
| Payload index sequence `_mutations` | `src/annex/query/payload.py:72` | a sequence counter, bumped twice by each `add`/`remove` under the collection lock (`:189-193`, `:210-214`) | lock-free range slices (`range_keys` `:155-166`) | one add or remove |
| Registry lock `Database._registry_lock` | `src/annex/db.py:2083` | `threading.RLock` | the name -> `Collection` map: create, open, drop, close, the staging, publishing and discarding of an atomic import (`_stage_collection`, `_publish_staged`: a flush and the directory rename), and the signing key walk (`:2099`) | building a collection (recovery: replaying the log, rebuilding the index, `:2152` -> `:2197`, `:2209` -> `:2226`), closing collections (`:2253`), `shutil.rmtree` of a dropped one (`:2242`) |
| Directory lock `annex.lock` | `src/annex/db.py:2008-2039` (`fcntl.flock` / `msvcrt.locking`), released by `_release_lock_fd` `:2042` | OS advisory lock, non-blocking (`_try_lock` `:1972`) | one `Database` object per directory, across processes | the life of the `Database` object; a forked child closes its inherited copies without unlocking (`:1997-2005`) |
| Activation log lock `ActivationLog._lock` | `src/annex/activation.py:118` | `threading.RLock` | the in-memory use table and `activation.log` | an append with fsync (`:179-188`) and a rewrite with fsync and directory fsync (`:193-223`) |
| `_LOGS_LOCK` | `src/annex/activation.py:287` | `threading.Lock` | the collection -> `ActivationLog` weak map | creating a log and registering its erase listener (`:293-297`) |
| Rate limiter lock `RateLimiter._lock` | `src/annex/authority.py:319` | `threading.Lock` | token buckets | arithmetic only (`:327-336`) |
| `_RECORDERS_LOCK` | `src/annex/authority.py:550` | `threading.Lock` | the collection -> `_Recorder` weak map | a dict lookup (`:554`) |
| Raft service lock `RaftService._lock` | `src/annex/cluster/service.py:42` | `threading.RLock` | the Raft node | `node.handle`, which applies committed entries to the collection (`raft.py:753-754` -> `state_machine.py:185-202`: collection writes, erasures, fsyncs). Not held while the transport sends (`service.py:82`) |
| Node key lock `NodeAuth._lock` | `src/annex/cluster/identity.py:162` | `threading.Lock` | the peers of a cluster node: their keys, the counters sent and received, how each last proved itself | lookups and arithmetic only: no hashing of a message, no I/O and no other lock. A leaf: the transport takes it with no lock held, the server before and after, never inside, `RaftService._lock` |
| BM25 counters lock `BM25Index._counters` | `src/annex/text/bm25.py` | `threading.RLock` | the running statistics (`N`, lengths, `df`, the same per group), so that `idf` and `statistics` read one state of them | one document's bookkeeping, or a copy of the counters; a caller's `groups` predicate runs outside it |
| Scope digest lock `ScopeDigests._lock` | `src/annex/certify.py` | `threading.Lock` | the digests and the row order remembered for certificates | dict operations; digests are computed outside it, and stored only if the epoch has not moved |
| Native graph lock `PyGraph.inner` | `kernel/src/lib.rs:182` | `std::sync::Mutex<Graph>` plus a `writers` counter (`:184`) | the HNSW graph | a search (`:322-350`), including calls back into Python for an `allow` callable with the GIL held (`:330`); every wait for it releases the GIL (`acquire` `:207-216`) |

Lock-like mechanisms that are not locks: snapshot pins (`Snapshot`, `mvcc.py:111`; `Transaction` holds one,
`db.py:214-218`), which hold back vacuum; the published visibility tuple `_vis` (`db.py:824-851`); the BM25 rule that
statistics are read only while the collection lock is free (`db.py:1347`, `:1370`).

## The order the code follows

A thread that holds a lock on the left may take one to its right, never the reverse:

```
RaftService._lock
  -> Database._registry_lock
    -> Collection._lock (= payload index lock)
      -> ActivationLog._lock          (mark_used authority.py:887; erase listeners under ScopedCollection.erase authority.py:748)
      -> _LOGS_LOCK, _RECORDERS_LOCK  (authority.py:684 under the write lock; activation.log_for)
      -> BM25Index._counters, ScopeDigests._lock  (index writes and statistics; `_rewriting` empties the digests)
      -> SnapshotRegistry._lock       (vacuum db.py:1712, erase db.py:1752, Transaction db.py:214)
      -> native graph lock            (index writes; a search in the locked retry path)
        -> (GIL, for an allow callable)
```

`RaftService._lock` reaches the collection through the state machine only; nothing in `src` holds a collection or
registry lock and then calls into the Raft service, so the order is acyclic. `Database._registry_lock` is taken before a
collection lock by `close` and `drop_collection` (`db.py:2233-2242`, `:2253`); no path holds a collection lock and then
asks the registry. The activation, limiter, recorder, registry-map, BM25 counters and scope digest locks are leaves: nothing is acquired under them.
Every acquisition is a `with` block or a `try/finally` (`db.py:1346-1361`, `:1370-1375`), so each is released on every
exception path; the directory lock is released by `close`, a `weakref.finalize` (`db.py:2108`) or process exit.

Erase listeners run after `erase_many` leaves its own `with` block (`db.py:1812`), so a direct `Collection.erase_many`
calls them outside the lock. `ScopedCollection.erase` goes through the same path: promoted copies and derived records
are found inside the erasure's own hold of the collection lock (`Collection._linked`), so no write can add one between
the lookup and the erasure.

## Rules for contributors

1. Take locks only in the order above. A new lock is either a leaf or placed in this list with a reason.
2. A callable handed to the engine (`allow`, `scope_visible`, a filter predicate, an erase listener) must not take a
   lock or block: `allow` runs inside the native graph lock with the GIL held (`lib.rs:322-336`), and `scope_visible` runs
   under the collection lock when BM25 statistics are taken (`db.py:1347-1354`). The engine's own callables only read
   arrays and dicts (`db.py:898-957`, `authority.py:630-652`).
3. Check-then-act on records goes in one hold of `Collection.write_lock`: quota then write (`authority.py:697`), the
   existence check then the activation record (`:887`), read the promotion source then copy it (`:908`), check that
   the sources a record names exist then write it, find what depends on an erased record then erase it. A read outside the lock followed by a write inside it is a race with
   erasure (R19); see `tests/test_security_hunt.py`.
4. Answer from inside the lock when the answer is the record just written (`supersede`, `promote` read back before the
   lock goes): an erasure may run the moment it is released.
5. A writer never mutates state a lock-free reader iterates. It replaces it (the `_vis` tuple, neighbour lists in
   `index/hnsw.py:133-144`, a payload key array `payload.py:203`), or the reader copies it in one C call (BM25 postings
   in `BM25Index.search`), or the reader is checked by a sequence counter (`_epoch`, `_mutations`).
6. Anything that removes versions a reader may hold or renumbers keys is bracketed by `_rewriting()` under the
   collection lock. Vacuum is not: it removes only versions no pinned reader can see (`db.py:1712-1726`).
7. A pin is released on every path: `with` blocks, `try/finally` (`db.py:1359-1361`), and since this audit a
   `weakref.finalize` for `Collection.snapshot()` (`db.py:811`) and `Transaction` (`db.py:218`), so a dropped object no
   longer holds the vacuum horizon for the life of the process.
8. A closed `Collection` or store writes nothing again (`lsm.py` `close` and `_check_usable`): after its `Database`
   closes, another may hold the directory.
9. A collection directory is used only under its exact spelling (`Database._spelling_clash`): on a case-insensitive
   filesystem two spellings are one directory, and two `Collection` objects on one store lose writes.
10. Do not hold the collection lock across work a request controls beyond its size (L31, resolved by T107: certificate verification and bundle export copy the version table under the lock, pin the snapshot, and read lock-free with the erasure/rebuild epoch check; `certify.read_scope`). The HTTP server also limits how many worker threads one collection may occupy (L32, T108).

## Unlocked reads of state a writer changes, and why each is safe

| Read | Where | Why it is safe |
|---|---|---|
| `current_seq` / `_visible_seq` | `db.py:391-393`, `:1296` | one attribute load; set only after a write is fully applied (`:595`, `:1796`), so a snapshot never sees half a transaction |
| `len(collection)`, `id in collection` | `db.py:395-399` | one dict operation; an approximate answer by contract |
| the visibility tuple `_vis` | `db.py:824-851`, `_live_view` `:888`, `_live_keys` | published as one tuple; in-place writes only change slots a reader at an older snapshot cannot tell apart (new keys are born after it, a key dies after it) |
| `_live_cache`, `_range_masks` | `db.py:895`, `:1005-1010` | single stores and `get`/`pop` with defaults; a lost cache entry is recomputed |
| the last change per scope, `_scope_changed` | `Collection._last_change` | copied in one C call; an entry later than the search's snapshot is not used, the version table is read under the lock instead |
| the selectivity sample | `db.py:1057-1060` | an estimate for the planner; each key is looked up once with `get` |
| `PayloadIndex.ensure` fast path, `lookup` | `payload.py:89-91`, `:236-246` | `field in dict` is one operation; `out |= bucket` runs in C under the GIL, so a writer cannot change the bucket mid-union. Not safe on a free-threaded build: revisit before supporting one |
| `PayloadIndex.range_count` | `payload.py:151` | two bisections that may straddle an insertion: used only to choose a plan and to estimate; correctness comes from `range_keys` |
| `PayloadIndex.range_keys` | `payload.py:155-166` | sequence lock: lock-free only when `_mutations` was even and unchanged, else repeated under the lock |
| BM25 postings | `BM25Index.search`, `BM25Index._stats` | copied (`dict.copy`) or intersected in one C call before they are walked |
| BM25 running counters | `Collection._read_once`, `Collection._lexical_stats` | read only while the collection lock is free (non-blocking acquire), else statistics are recomputed from the snapshot's keys |
| filter diagnostics | `db.py:1661-1669` | a writer resizing a table raises `RuntimeError`; the read is repeated under the lock |
| `_epoch` | `db.py:1312-1323` | sequence lock: a read that overlapped an erasure or rebuild runs again under the lock |
| `_redactions` | `db.py:1574` | iterating a list another thread appends to is safe in CPython; the count is advisory |
| `signing_key` | `db.py:1566-1567` | one attribute load; the setter now runs under the registry lock (`:2099`) |
| `Database._collections.get(name)` | `db.py:2206` | one dict operation; a collection that a concurrent `close` is closing refuses writes (`DatabaseLockedError`) |
| the vector matrix in a native search | `index/hnsw_native.py:160-177` | read before the graph lock; a key the view lacks is reported by the kernel and the search retries with a fresh view |
| `compat/hnswlib.py` live ids | L23 | not safe: open |
| `BM25Index.idf`, `avg_doc_len` | `src/annex/text/bm25.py` | read under `_counters`, which every change to the counters also takes |

## Kernel (design remarks, `kernel/src/lib.rs`)

* The callback path keeps the graph lock and the GIL together while it calls Python (`:322-336`). Every other waiter
  releases the GIL (`:207-216`), so there is no GIL/graph deadlock between threads; but an `allow` callable that searched
  the same graph would wait on itself forever (the mutex is not re-entrant). Rule 2 above keeps the engine's callables
  lock-free.
* A poisoned mutex is taken over (`:211`): after a panic inside `add` or `purge` the graph may be half updated and is
  used as it is (L34).
* Readers wait for writers by spinning with `yield_now` (`:191-193`), which burns a core per waiting reader during a
  long `add_batch` (L35).
* A search borrows the whole vector matrix as a shared slice with the GIL released (`:305-350`), while Python stores the
  rows of new keys into the same buffer outside the graph lock (`index/hnsw_native.py:123`). The rows are disjoint (a
  key is not in the graph until its row is written), so no value is read torn, but it is outside Rust's aliasing rules
  (L33).
* Panics do not cross the FFI boundary as undefined behaviour: PyO3 turns them into `PanicException`.
