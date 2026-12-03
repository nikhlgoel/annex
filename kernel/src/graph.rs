//! A native HNSW graph (ADR 0009).
//!
//! This is a port, function by function, of `annex.index.hnsw.HNSWIndex`: the Python implementation
//! is the specification and the oracle of the differential tests, and **a graph built here must
//! equal the graph built there, neighbour list for neighbour list**. That is why the details that
//! look incidental are copied exactly:
//!
//! * every distance is canonical (f64, a sequential sum with no FMA), so the bits are the ones Python sees.
//!   A batch of neighbours goes through `core::canon_gather`, which interleaves eight rows so that the
//!   latency of each row's dependent additions is hidden: same bits as one row at a time, several times faster;
//! * the candidate heap orders `(distance, key)` ascending and the result heap pops the largest
//!   distance and, among equal distances, the smallest key, which is what `heapq` does with the
//!   tuples `(d, k)` and `(-d, k)`;
//! * the greedy descent takes the first minimal element, as `numpy.argmin` does;
//! * a removed entry point is replaced by the first-inserted key of the highest level, which is what
//!   iterating a Python dict in insertion order gives.
//!
//! The vectors are not stored here: every call is given the row-major matrix of the space, and a
//! key is a row index. No Python types appear in this module, so it is tested with plain `cargo test`.

use std::cmp::{Ordering, Reverse};
use std::collections::{BinaryHeap, HashMap, HashSet};

use crate::core::{canon_distance, canon_gather, Metric};

const KEYS_OK: &str = "every key in the graph is a row of the matrix (checked on entry)";

/// Cycle counters for finding where the time goes (`--features prof`; nothing is compiled in otherwise).
/// Sections nest, so a section's time includes the sections inside it.
#[cfg(feature = "prof")]
pub mod prof {
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

    pub const NAMES: [&str; 16] = [
        "insert (whole add)",
        "  greedy descent",
        "  beam search (insert)",
        "  select neighbours (new node)",
        "  prune an over-full neighbour",
        "gather in a beam search",
        "gather in select neighbours",
        "gather in a prune",
        "gather in descent",
        "query (whole search)",
        "select: candidate rejected by one of the first 8 chosen",
        "select: candidate rejected by a later one",
        "beam: neighbour list and unvisited filter",
        "beam: heap updates after the gather",
        "beam: pop the next candidate",
        "",
    ];
    pub const ADD: usize = 0;
    pub const DESCEND: usize = 1;
    pub const SEARCH_INSERT: usize = 2;
    pub const SELECT_NEW: usize = 3;
    pub const PRUNE: usize = 4;
    pub const G_SEARCH: usize = 5;
    pub const G_SELECT: usize = 6;
    pub const G_PRUNE: usize = 7;
    pub const G_DESCEND: usize = 8;
    pub const QUERY: usize = 9;
    pub const FRESH: usize = 12;
    pub const HEAPS: usize = 13;
    pub const POP: usize = 14;

    pub static CYCLES: [AtomicU64; 16] = [const { AtomicU64::new(0) }; 16];
    pub static CALLS: [AtomicU64; 16] = [const { AtomicU64::new(0) }; 16];
    pub static ITEMS: [AtomicU64; 16] = [const { AtomicU64::new(0) }; 16];
    /// Gather batch sizes of the beam search, 0 to 40.
    pub static BATCH_SEARCH: [AtomicU64; 41] = [const { AtomicU64::new(0) }; 41];
    pub static BATCH_SELECT: [AtomicU64; 41] = [const { AtomicU64::new(0) }; 41];
    /// Cycles spent in beam-search gathers, by batch size.
    pub static CYC_SEARCH: [AtomicU64; 41] = [const { AtomicU64::new(0) }; 41];
    pub static CYC_SELECT: [AtomicU64; 41] = [const { AtomicU64::new(0) }; 41];

    /// `a += v` without a lock-prefixed instruction (the profiler runs on one thread).
    #[inline]
    pub fn bump(a: &AtomicU64, v: u64) {
        a.store(a.load(Relaxed).wrapping_add(v), Relaxed);
    }

    pub fn reset() {
        for a in CYCLES
            .iter()
            .chain(&CALLS)
            .chain(&ITEMS)
            .chain(&BATCH_SEARCH)
            .chain(&BATCH_SELECT)
            .chain(&CYC_SEARCH)
            .chain(&CYC_SELECT)
        {
            a.store(0, Relaxed);
        }
    }

    pub struct Scope(usize, u64, usize);
    impl Scope {
        #[inline]
        pub fn new(id: usize, items: u64) -> Scope {
            bump(&CALLS[id], 1);
            bump(&ITEMS[id], items);
            if id == G_SEARCH {
                bump(&BATCH_SEARCH[(items as usize).min(40)], 1);
            } else if id == G_SELECT {
                bump(&BATCH_SELECT[(items as usize).min(40)], 1);
            }
            // SAFETY: reading the time-stamp counter has no preconditions.
            Scope(id, unsafe { core::arch::x86_64::_rdtsc() }, items as usize)
        }
    }
    impl Drop for Scope {
        #[inline]
        fn drop(&mut self) {
            // SAFETY: as above; `rdtscp` waits until the earlier instructions have executed.
            let now = unsafe { core::arch::x86_64::__rdtscp(&mut 0) };
            bump(&CYCLES[self.0], now - self.1);
            if self.0 == G_SEARCH {
                bump(&CYC_SEARCH[self.2.min(40)], now - self.1);
            } else if self.0 == G_SELECT {
                bump(&CYC_SELECT[self.2.min(40)], now - self.1);
            }
        }
    }
}

/// Time the rest of the enclosing block under a section name (a no-op without `--features prof`).
macro_rules! prof {
    ($id:ident, $items:expr) => {
        #[cfg(feature = "prof")]
        let _prof_scope = prof::Scope::new(prof::$id, ($items) as u64);
    };
}

/// Errors the graph reports; the binding layer maps them to Python exceptions.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum GraphError {
    /// The key has no node in the graph.
    UnknownKey(u32),
    /// The matrix handed in has fewer rows than the graph has keys.
    RowOutOfBounds { key: u32, rows: usize },
    /// A vector or matrix has the wrong length.
    Shape(String),
}

impl core::fmt::Display for GraphError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            GraphError::UnknownKey(k) => write!(f, "unknown key {k}"),
            GraphError::RowOutOfBounds { key, rows } => {
                write!(f, "key {key} is outside the matrix of {rows} rows")
            }
            GraphError::Shape(s) => write!(f, "{s}"),
        }
    }
}

impl std::error::Error for GraphError {}

/// A finite `f64` with a total order (distances are never NaN: inputs are validated finite).
#[derive(Clone, Copy, Debug)]
struct Dist(f64);

impl PartialEq for Dist {
    fn eq(&self, other: &Self) -> bool {
        self.0 == other.0
    }
}
impl Eq for Dist {}
impl PartialOrd for Dist {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for Dist {
    fn cmp(&self, other: &Self) -> Ordering {
        self.0.partial_cmp(&other.0).unwrap_or(Ordering::Equal)
    }
}

/// Which results a search may return. Nodes that fail are still traversed, never returned.
pub enum Allow<'a> {
    /// Everything is acceptable.
    All,
    /// `mask[key]` accepts; a key beyond the mask is refused (a version born after the snapshot).
    Mask(&'a [bool]),
    /// An arbitrary predicate, called once per candidate that could enter the result set.
    Callback(&'a mut dyn FnMut(u32) -> bool),
}

impl Allow<'_> {
    #[inline]
    fn ok(&mut self, key: u32) -> bool {
        match self {
            Allow::All => true,
            Allow::Mask(mask) => mask.get(key as usize).copied().unwrap_or(false),
            Allow::Callback(f) => f(key),
        }
    }
}

/// The graph: levels, adjacency lists, deleted flags and the entry point.
pub struct Graph {
    dim: usize,
    metric: Metric,
    m: usize,
    m_max0: usize,
    ef_construction: usize,
    /// Top level of each key, `-1` where the key has no node.
    levels: Vec<i32>,
    /// Insertion sequence of each live key: the order a Python dict would iterate in.
    seq: Vec<u64>,
    next_seq: u64,
    /// `links[level][key]`; a key has a node on a level iff `levels[key] >= level`.
    links: Vec<Vec<Vec<u32>>>,
    deleted: Vec<bool>,
    live: usize,
    n_deleted: usize,
    entry: Option<u32>,
    max_level: i32,
    /// One more than the largest key ever added: the matrix must have at least that many rows.
    high: usize,
    distance_calls: u64,
    visit: Vec<u32>,
    visit_gen: u32,
}

impl Graph {
    /// An empty graph over `dim`-dimensional rows.
    pub fn new(
        dim: usize,
        metric: Metric,
        m: usize,
        m_max0: usize,
        ef_construction: usize,
    ) -> Self {
        Graph {
            dim,
            metric,
            m,
            m_max0,
            ef_construction,
            levels: Vec::new(),
            seq: Vec::new(),
            next_seq: 0,
            links: Vec::new(),
            deleted: Vec::new(),
            live: 0,
            n_deleted: 0,
            entry: None,
            max_level: -1,
            high: 0,
            distance_calls: 0,
            visit: Vec::new(),
            visit_gen: 0,
        }
    }

    // ------------------------------------------------------------------ small accessors
    /// The row width this graph was made for.
    pub fn dim(&self) -> usize {
        self.dim
    }
    /// Live nodes minus deleted ones (`len(_levels) - len(_deleted)`).
    pub fn size(&self) -> usize {
        self.live - self.n_deleted
    }
    /// Nodes in the graph, deleted ones included.
    pub fn nodes(&self) -> usize {
        self.live
    }
    /// Keys flagged deleted (still in the graph).
    pub fn deleted_count(&self) -> usize {
        self.n_deleted
    }
    /// The entry point, if the graph is not empty.
    pub fn entry_point(&self) -> Option<u32> {
        self.entry
    }
    /// Highest level of any node, `-1` when empty.
    pub fn max_level(&self) -> i32 {
        self.max_level
    }
    /// Distances evaluated since creation (the same accounting as the Python index).
    pub fn distance_calls(&self) -> u64 {
        self.distance_calls
    }
    /// Whether `key` has a node.
    pub fn contains(&self, key: u32) -> bool {
        self.levels.get(key as usize).is_some_and(|&l| l >= 0)
    }
    /// The top level of `key`.
    pub fn level_of(&self, key: u32) -> Result<usize, GraphError> {
        match self.levels.get(key as usize) {
            Some(&l) if l >= 0 => Ok(l as usize),
            _ => Err(GraphError::UnknownKey(key)),
        }
    }
    /// The neighbours of `key` on `level` (empty if there are none or no such node).
    pub fn neighbors(&self, key: u32, level: usize) -> Vec<u32> {
        if level >= self.links.len() || !self.contains(key) {
            return Vec::new();
        }
        self.links[level].get(key as usize).cloned().unwrap_or_default()
    }
    /// Sum of the degrees on level 0, and the number of nodes there (for the average degree).
    pub fn degree_sum_l0(&self) -> (u64, usize) {
        if self.links.is_empty() {
            return (0, 0);
        }
        let mut sum = 0u64;
        let mut n = 0usize;
        for (k, &l) in self.levels.iter().enumerate() {
            if l >= 0 {
                sum += self.links[0][k].len() as u64;
                n += 1;
            }
        }
        (sum, n)
    }

    // ------------------------------------------------------------------ distances
    #[inline]
    fn row<'a>(&self, data: &'a [f32], key: u32) -> &'a [f32] {
        let s = key as usize * self.dim;
        &data[s..s + self.dim]
    }

    #[inline]
    fn dist(&self, data: &[f32], q: &[f32], key: u32) -> f64 {
        canon_distance(q, self.row(data, key), self.metric)
    }

    fn check(&self, data: &[f32], extra: Option<u32>) -> Result<usize, GraphError> {
        if self.dim == 0 || !data.len().is_multiple_of(self.dim) {
            return Err(GraphError::Shape(format!(
                "matrix of {} values is not a whole number of {}-d rows",
                data.len(),
                self.dim
            )));
        }
        let rows = data.len() / self.dim;
        let need = extra.map_or(self.high, |k| self.high.max(k as usize + 1));
        if need > rows {
            return Err(GraphError::RowOutOfBounds { key: (need - 1) as u32, rows });
        }
        Ok(rows)
    }

    fn ensure_key(&mut self, key: usize) {
        if self.levels.len() <= key {
            self.levels.resize(key + 1, -1);
            self.seq.resize(key + 1, 0);
            self.deleted.resize(key + 1, false);
            for layer in &mut self.links {
                layer.resize_with(key + 1, Vec::new);
            }
        }
    }

    fn ensure_levels(&mut self, level: usize) {
        while self.links.len() <= level {
            self.links.push(vec![Vec::new(); self.levels.len()]);
        }
    }

    fn begin_visit(&mut self) {
        if self.visit.len() < self.levels.len() {
            self.visit.resize(self.levels.len(), 0);
        }
        self.visit_gen = self.visit_gen.wrapping_add(1);
        if self.visit_gen == 0 {
            self.visit.fill(0);
            self.visit_gen = 1;
        }
    }

    // ------------------------------------------------------------------ construction
    /// Insert `key` (whose row of `data` is already written) at `level`. A key that is already in
    /// the graph is unlinked first, as the Python index does on an overwrite.
    pub fn add(&mut self, data: &[f32], key: u32, level: usize) -> Result<(), GraphError> {
        self.check(data, Some(key))?;
        prof!(ADD, 1);
        if self.contains(key) {
            self.unlink(key);
        }
        self.ensure_key(key as usize);
        self.high = self.high.max(key as usize + 1);
        let k = key as usize;
        if self.deleted[k] {
            self.deleted[k] = false;
            self.n_deleted -= 1;
        }
        self.levels[k] = level as i32;
        self.seq[k] = self.next_seq;
        self.next_seq += 1;
        self.live += 1;
        self.ensure_levels(level);
        for layer in self.links.iter_mut().take(level + 1) {
            layer[k].clear();
        }

        let Some(first_ep) = self.entry else {
            self.entry = Some(key);
            self.max_level = level as i32;
            return Ok(());
        };
        let q = self.row(data, key);
        let mut ep = first_ep;
        let mut ep_dist = self.dist(data, q, ep);

        // Phase 1: zoom in through the layers above this node's top level.
        let mut lv = self.max_level;
        {
            prof!(DESCEND, 1);
            while lv > level as i32 {
                (ep, ep_dist) = self.greedy_descend(data, q, ep, ep_dist, lv as usize);
                lv -= 1;
            }
        }

        // Phase 2: insert with a beam search on every layer the node belongs to.
        let top = level.min(self.max_level.max(0) as usize);
        for lv in (0..=top).rev() {
            let mut all = Allow::All;
            let candidates = {
                prof!(SEARCH_INSERT, 1);
                self.search_layer(
                    data,
                    q,
                    &[(ep_dist, ep)],
                    self.ef_construction,
                    lv,
                    &mut all,
                    false,
                )
            };
            let selected = {
                prof!(SELECT_NEW, 1);
                self.select_neighbors(data, key, candidates.clone(), self.m)
            };
            self.links[lv][k] = selected.clone();
            let cap = if lv == 0 { self.m_max0 } else { self.m };
            for &nb in &selected {
                let nbi = nb as usize;
                if !self.links[lv][nbi].contains(&key) {
                    self.links[lv][nbi].push(key);
                }
                if self.links[lv][nbi].len() > cap {
                    prof!(PRUNE, 1);
                    let list = self.links[lv][nbi].clone();
                    let pool = self.dists_from(data, nb, &list);
                    let pruned = self.select_neighbors(data, nb, pool, cap);
                    self.links[lv][nbi] = pruned;
                }
            }
            if let Some(&(d, kk)) =
                candidates.iter().min_by(|a, b| Dist(a.0).cmp(&Dist(b.0)).then(a.1.cmp(&b.1)))
            {
                ep_dist = d;
                ep = kk;
            }
        }
        if level as i32 > self.max_level {
            self.max_level = level as i32;
            self.entry = Some(key);
        }
        Ok(())
    }

    /// Re-elect the entry point: the first-inserted key among those of the highest level, which is
    /// what iterating a Python dict in insertion order and keeping the first strictly higher level gives.
    fn reelect_entry(&mut self) {
        let mut best: Option<(i32, u64, u32)> = None; // (level, insertion sequence, key)
        for (k, &l) in self.levels.iter().enumerate() {
            if l < 0 {
                continue;
            }
            let better = match best {
                None => true,
                Some((bl, bs, _)) => l > bl || (l == bl && self.seq[k] < bs),
            };
            if better {
                best = Some((l, self.seq[k], k as u32));
            }
        }
        match best {
            Some((l, _, k)) => {
                self.entry = Some(k);
                self.max_level = l;
            }
            None => {
                self.entry = None;
                self.max_level = -1;
            }
        }
    }

    /// Detach `key` from the graph entirely (an overwrite). Does not touch the deleted flag.
    fn unlink(&mut self, key: u32) {
        let k = key as usize;
        let top = self.levels[k];
        if top < 0 {
            return;
        }
        let top = (top as usize).min(self.links.len().saturating_sub(1));
        for layer in self.links.iter_mut().take(top + 1) {
            let mine = std::mem::take(&mut layer[k]);
            for nb in mine {
                let list = &mut layer[nb as usize];
                if let Some(p) = list.iter().position(|&x| x == key) {
                    list.remove(p);
                }
            }
        }
        for layer in &mut self.links {
            layer[k].clear();
        }
        self.levels[k] = -1;
        self.live -= 1;
        if self.entry == Some(key) {
            self.reelect_entry();
        }
    }

    /// Flag `key` deleted: it stays in the graph for navigation and is never returned.
    pub fn remove(&mut self, key: u32) -> Result<(), GraphError> {
        if !self.contains(key) {
            return Err(GraphError::UnknownKey(key));
        }
        if !self.deleted[key as usize] {
            self.deleted[key as usize] = true;
            self.n_deleted += 1;
        }
        Ok(())
    }

    /// Remove `key` from the graph and reconnect what pointed at it, with the same diversity
    /// heuristic as insertion. The caller wipes the vector afterwards: the distances below need it.
    pub fn purge(&mut self, data: &[f32], key: u32) -> Result<(), GraphError> {
        self.check(data, None)?;
        let top = self.level_of(key)?;
        let k = key as usize;
        let top = top.min(self.links.len().saturating_sub(1));
        for lv in 0..=top {
            let via: Vec<u32> =
                std::mem::take(&mut self.links[lv][k]).into_iter().filter(|&n| n != key).collect();
            let limit = if lv == 0 { self.m_max0 } else { self.m };
            for node in 0..self.levels.len() {
                if node == k || self.levels[node] < lv as i32 {
                    continue;
                }
                if !self.links[lv][node].contains(&key) {
                    continue;
                }
                let mut pool: Vec<u32> = self.links[lv][node]
                    .iter()
                    .chain(via.iter())
                    .copied()
                    .filter(|&c| {
                        c != key && c as usize != node && self.levels[c as usize] >= lv as i32
                    })
                    .collect();
                pool.sort_unstable();
                pool.dedup();
                let pairs = self.dists_from(data, node as u32, &pool);
                self.links[lv][node] = self.select_neighbors(data, node as u32, pairs, limit);
            }
        }
        for layer in &mut self.links {
            layer[k].clear();
        }
        self.levels[k] = -1;
        self.live -= 1;
        if self.deleted[k] {
            self.deleted[k] = false;
            self.n_deleted -= 1;
        }
        if self.entry == Some(key) {
            self.reelect_entry();
        }
        Ok(())
    }

    // ------------------------------------------------------------------ search primitives
    /// `(distance(a, key), key)` for each of `keys`, in order.
    fn dists_from(&mut self, data: &[f32], a: u32, keys: &[u32]) -> Vec<(f64, u32)> {
        self.distance_calls += keys.len() as u64;
        let qa = self.row(data, a);
        let mut out = vec![0.0f64; keys.len()];
        {
            prof!(G_PRUNE, keys.len());
            canon_gather(data, self.dim, keys, qa, self.metric, &mut out).expect(KEYS_OK);
        }
        out.into_iter().zip(keys.iter().copied()).collect()
    }

    /// Single-entry greedy walk used on the upper layers.
    fn greedy_descend(
        &mut self,
        data: &[f32],
        q: &[f32],
        mut ep: u32,
        mut ep_dist: f64,
        level: usize,
    ) -> (u32, f64) {
        loop {
            let nbs = &self.links[level][ep as usize];
            if nbs.is_empty() {
                break;
            }
            self.distance_calls += nbs.len() as u64;
            let mut dists = vec![0.0f64; nbs.len()];
            {
                prof!(G_DESCEND, nbs.len());
                canon_gather(data, self.dim, nbs, q, self.metric, &mut dists).expect(KEYS_OK);
            }
            let mut best: Option<(u32, f64)> = None;
            for (&n, &d) in nbs.iter().zip(dists.iter()) {
                if best.is_none_or(|(_, bd)| d < bd) {
                    best = Some((n, d));
                }
            }
            match best {
                Some((n, d)) if d < ep_dist => {
                    ep = n;
                    ep_dist = d;
                }
                _ => break,
            }
        }
        (ep, ep_dist)
    }

    /// Beam search on one layer (a port of `_search_layer`). Nodes that are deleted (when asked) or
    /// refused by `allow` are traversed but never returned.
    #[allow(clippy::too_many_arguments)]
    fn search_layer(
        &mut self,
        data: &[f32],
        q: &[f32],
        entries: &[(f64, u32)],
        ef: usize,
        level: usize,
        allow: &mut Allow<'_>,
        skip_deleted: bool,
    ) -> Vec<(f64, u32)> {
        self.begin_visit();
        let gen = self.visit_gen;
        let (dim, metric) = (self.dim, self.metric);
        let layer = &self.links[level];
        let deleted = &self.deleted;
        let visit = &mut self.visit;
        let calls = &mut self.distance_calls;
        let acceptable = |k: u32, allow: &mut Allow<'_>| -> bool {
            if skip_deleted && deleted[k as usize] {
                return false;
            }
            allow.ok(k)
        };

        for &(_, k) in entries {
            visit[k as usize] = gen;
        }
        let mut candidates: BinaryHeap<Reverse<(Dist, u32)>> =
            entries.iter().map(|&(d, k)| Reverse((Dist(d), k))).collect();
        let mut results: BinaryHeap<(Dist, Reverse<u32>)> = BinaryHeap::new();
        let mut dists: Vec<f64> = Vec::new();
        let mut fresh: Vec<u32> = Vec::new();
        for &(d, k) in entries {
            if acceptable(k, allow) {
                results.push((Dist(d), Reverse(k)));
            }
        }
        while results.len() > ef {
            results.pop();
        }

        loop {
            let popped = {
                prof!(POP, 1);
                candidates.pop()
            };
            let Some(Reverse((Dist(dist), node))) = popped else { break };
            if !results.is_empty() && results.len() >= ef && dist > results.peek().unwrap().0 .0 {
                break;
            }
            {
                prof!(FRESH, 1);
                let nbs = &layer[node as usize];
                if nbs.is_empty() {
                    continue;
                }
                // The unvisited neighbours, in order, written without a branch (whether a neighbour was seen
                // depends on the data and is hard to predict) into a buffer that is reused, so that an expansion
                // allocates nothing. They are marked afterwards, in a second pass,
                // so that a neighbour listed twice would still count twice, as it did.
                fresh.clear();
                fresh.resize(nbs.len(), 0);
                let mut len = 0;
                for &n in nbs {
                    fresh[len] = n;
                    len += usize::from(visit[n as usize] != gen);
                }
                fresh.truncate(len);
                if fresh.is_empty() {
                    continue;
                }
                for &n in &fresh {
                    visit[n as usize] = gen;
                }
            }
            // The candidate that is nearest now is often the next one popped: start fetching its neighbour list (the
            // header, then the first line of the buffer) while the gather below runs.
            #[cfg(target_arch = "x86_64")]
            if let Some(&Reverse((_, next))) = candidates.peek() {
                use std::arch::x86_64::{_mm_prefetch, _MM_HINT_T0};
                let list = &layer[next as usize];
                // SAFETY: a prefetch is a hint and never faults.
                unsafe { _mm_prefetch::<_MM_HINT_T0>(list.as_ptr().cast::<i8>()) };
            }
            *calls += fresh.len() as u64;
            dists.resize(fresh.len(), 0.0);
            {
                prof!(G_SEARCH, fresh.len());
                canon_gather(data, dim, &fresh, q, metric, &mut dists).expect(KEYS_OK);
            }
            prof!(HEAPS, fresh.len());
            let mut worst = results.peek().map_or(f64::INFINITY, |t| t.0 .0);
            for (&kk, &dd) in fresh.iter().zip(dists.iter()) {
                if results.len() >= ef && dd >= worst {
                    continue;
                }
                candidates.push(Reverse((Dist(dd), kk)));
                if acceptable(kk, allow) {
                    results.push((Dist(dd), Reverse(kk)));
                    if results.len() > ef {
                        results.pop();
                    }
                    worst = results.peek().unwrap().0 .0;
                }
            }
        }
        results.into_iter().map(|(Dist(d), Reverse(k))| (d, k)).collect()
    }

    /// Layer-0 beam search that only evaluates nodes passing the filter (ACORN-1), a port of
    /// `_search_layer_filtered`. May return fewer than `ef` results when the allowed set is sparse.
    fn search_layer_filtered(
        &mut self,
        data: &[f32],
        q: &[f32],
        entries: &[(f64, u32)],
        ef: usize,
        allow: &mut Allow<'_>,
    ) -> Vec<(f64, u32)> {
        let (dim, metric, want, budget) = (self.dim, self.metric, self.m, self.m_max0);
        let layer = &self.links[0];
        let deleted = &self.deleted;
        let calls = &mut self.distance_calls;
        let mut verdict: HashMap<u32, bool> = HashMap::new();
        let mut ok = |n: u32, allow: &mut Allow<'_>| -> bool {
            *verdict.entry(n).or_insert_with(|| !deleted[n as usize] && allow.ok(n))
        };

        let mut visited: HashSet<u32> = entries.iter().map(|&(_, k)| k).collect();
        let mut expanded: HashSet<u32> = HashSet::new();
        let mut candidates: BinaryHeap<Reverse<(Dist, u32)>> =
            entries.iter().map(|&(d, k)| Reverse((Dist(d), k))).collect();
        let mut results: BinaryHeap<(Dist, Reverse<u32>)> = BinaryHeap::new();
        let mut dists: Vec<f64> = Vec::new();
        for &(d, k) in entries {
            if ok(k, allow) {
                results.push((Dist(d), Reverse(k)));
            }
        }
        while results.len() > ef {
            results.pop();
        }

        while let Some(Reverse((Dist(dist), node))) = candidates.pop() {
            if results.len() >= ef && dist > results.peek().unwrap().0 .0 {
                break;
            }
            let mut passing: Vec<u32> = Vec::new();
            let mut failing: Vec<u32> = Vec::new();
            for &n in &layer[node as usize] {
                if visited.contains(&n) {
                    continue;
                }
                visited.insert(n);
                if ok(n, allow) {
                    passing.push(n);
                } else {
                    failing.push(n);
                }
            }
            if passing.len() < want {
                for &f in &failing {
                    if !expanded.insert(f) {
                        continue;
                    }
                    for &n2 in &layer[f as usize] {
                        if !visited.contains(&n2) && ok(n2, allow) {
                            visited.insert(n2);
                            passing.push(n2);
                        }
                    }
                    if passing.len() >= budget {
                        break;
                    }
                }
            }
            if passing.is_empty() {
                continue;
            }
            *calls += passing.len() as u64;
            dists.resize(passing.len(), 0.0);
            canon_gather(data, dim, &passing, q, metric, &mut dists).expect(KEYS_OK);
            let mut worst = results.peek().map_or(f64::INFINITY, |t| t.0 .0);
            for (&kk, &dd) in passing.iter().zip(dists.iter()) {
                if results.len() >= ef && dd >= worst {
                    continue;
                }
                candidates.push(Reverse((Dist(dd), kk)));
                results.push((Dist(dd), Reverse(kk)));
                if results.len() > ef {
                    results.pop();
                }
                worst = results.peek().unwrap().0 .0;
            }
        }
        results.into_iter().map(|(Dist(d), Reverse(k))| (d, k)).collect()
    }

    /// Algorithm 4 of the HNSW paper: keep a candidate only if it is closer to `base` than to any
    /// neighbour already chosen, then top up with the best rejects (keepPrunedConnections).
    fn select_neighbors(
        &mut self,
        data: &[f32],
        base: u32,
        candidates: Vec<(f64, u32)>,
        m: usize,
    ) -> Vec<u32> {
        let mut pool: Vec<(f64, u32)> =
            candidates.into_iter().filter(|&(_, k)| k != base).collect();
        pool.sort_by(|a, b| Dist(a.0).cmp(&Dist(b.0)).then(a.1.cmp(&b.1)));
        let mut selected: Vec<u32> = Vec::new();
        let mut discarded: Vec<u32> = Vec::new();
        let mut scratch: Vec<f64> = Vec::new();
        for (dist, cand) in pool {
            if selected.len() >= m {
                break;
            }
            // all of `selected` in one batch, as the Python index does, and counted the same
            self.distance_calls += selected.len() as u64;
            let keep = if selected.is_empty() {
                true
            } else {
                let qc = self.row(data, cand);
                scratch.resize(selected.len(), 0.0);
                prof!(G_SELECT, selected.len());
                canon_gather(data, self.dim, &selected, qc, self.metric, &mut scratch)
                    .expect(KEYS_OK);
                #[cfg(feature = "prof")]
                {
                    match scratch.iter().position(|&d| d < dist) {
                        Some(i) if i < 8 => prof::bump(&prof::CALLS[10], 1),
                        Some(_) => prof::bump(&prof::CALLS[11], 1),
                        None => (),
                    };
                }
                scratch.iter().all(|&d| d >= dist)
            };
            if keep {
                selected.push(cand);
            } else {
                discarded.push(cand);
            }
        }
        for cand in discarded {
            if selected.len() >= m {
                break;
            }
            selected.push(cand);
        }
        selected
    }

    // ------------------------------------------------------------------ query
    /// The `k` nearest accepted nodes to `q` as `(key, canonical distance)`, ascending by
    /// `(distance, key)`. `ef` is raised to `k`; `acorn` selects the filtered walk.
    pub fn search(
        &mut self,
        data: &[f32],
        q: &[f32],
        k: usize,
        ef: usize,
        allow: &mut Allow<'_>,
        acorn: bool,
    ) -> Result<Vec<(u32, f64)>, GraphError> {
        self.check(data, None)?;
        if q.len() != self.dim {
            return Err(GraphError::Shape(format!(
                "query has {} values, the graph has {} dimensions",
                q.len(),
                self.dim
            )));
        }
        prof!(QUERY, 1);
        let Some(first_ep) = self.entry else {
            return Ok(Vec::new());
        };
        if k == 0 {
            return Ok(Vec::new());
        }
        let ef = ef.max(k);
        let mut ep = first_ep;
        let mut ep_dist = self.dist(data, q, ep);
        let mut lv = self.max_level;
        while lv > 0 {
            (ep, ep_dist) = self.greedy_descend(data, q, ep, ep_dist, lv as usize);
            lv -= 1;
        }
        let mut found = if acorn && !matches!(allow, Allow::All) {
            self.search_layer_filtered(data, q, &[(ep_dist, ep)], ef, allow)
        } else {
            self.search_layer(data, q, &[(ep_dist, ep)], ef, 0, allow, true)
        };
        found.sort_by(|a, b| Dist(a.0).cmp(&Dist(b.0)).then(a.1.cmp(&b.1)));
        found.truncate(k);
        Ok(found.into_iter().map(|(d, key)| (key, d)).collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A deterministic pseudo-random matrix (xorshift), no dependencies.
    fn matrix(n: usize, dim: usize, seed: u64) -> Vec<f32> {
        let mut s = seed | 1;
        (0..n * dim)
            .map(|_| {
                s ^= s << 13;
                s ^= s >> 7;
                s ^= s << 17;
                ((s >> 11) as f64 / (1u64 << 53) as f64 * 2.0 - 1.0) as f32
            })
            .collect()
    }

    fn level_for(key: u32) -> usize {
        // a fixed, skewed stand-in for the exponential level draw
        match key % 16 {
            0 => 2,
            1 | 5 | 9 | 13 => 1,
            _ => 0,
        }
    }

    fn build(n: usize, dim: usize) -> (Graph, Vec<f32>) {
        let data = matrix(n, dim, 7);
        let mut g = Graph::new(dim, Metric::L2, 8, 16, 40);
        for key in 0..n as u32 {
            g.add(&data, key, level_for(key)).unwrap();
        }
        (g, data)
    }

    /// Where the time goes: `ANNEX_PROF_DATA=<raw f32 matrix> ANNEX_PROF_DIM=128 cargo test --release --features prof
    /// -- --ignored profile --nocapture`. Not a correctness test, so it is ignored.
    #[cfg(feature = "prof")]
    #[test]
    #[ignore]
    fn profile() {
        use std::sync::atomic::Ordering::Relaxed;
        let path = std::env::var("ANNEX_PROF_DATA").expect("ANNEX_PROF_DATA");
        let dim: usize = std::env::var("ANNEX_PROF_DIM").map_or(128, |v| v.parse().unwrap());
        let bytes = std::fs::read(path).unwrap();
        let data: Vec<f32> =
            bytes.as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes(*c)).collect();
        let n = data.len() / dim;
        let (m, efc) = (16usize, 200usize);
        let mut g = Graph::new(dim, Metric::Cosine, m, 2 * m, efc);
        let ml = 1.0 / (m as f64).ln();
        let mut s = 0x9E37_79B9_7F4A_7C15u64;
        let mut level = || {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let u = (((s >> 11) as f64) / (1u64 << 53) as f64).max(1e-12);
            (-u.ln() * ml) as usize
        };
        prof::reset();
        for _ in 0..1_000_000 {
            let _s = prof::Scope::new(prof::POP, 1);
        }
        println!(
            "cost of an empty section: {:.0} ticks (subtract it from the small sections)",
            prof::CYCLES[prof::POP].load(Relaxed) as f64 / 1e6
        );
        prof::reset();
        let t = std::time::Instant::now();
        for key in 0..n as u32 {
            let lv = level();
            g.add(&data, key, lv).unwrap();
        }
        let secs = t.elapsed().as_secs_f64();
        let tsc = prof::CYCLES[prof::ADD].load(Relaxed) as f64;
        println!(
            "\nbuild of {n} x {dim}: {secs:.2} s ({:.0} ns per insert); distances {}",
            secs / n as f64 * 1e9,
            g.distance_calls()
        );
        println!(
            "{:<34}{:>12}{:>9}{:>12}{:>12}",
            "section (cycles inclusive)", "calls", "% build", "cycles/call", "items/call"
        );
        for i in (0..10).chain(12..15) {
            let (c, k, it) = (
                prof::CYCLES[i].load(Relaxed),
                prof::CALLS[i].load(Relaxed),
                prof::ITEMS[i].load(Relaxed),
            );
            if k > 0 && i != prof::QUERY {
                println!(
                    "{:<34}{:>12}{:>8.1}%{:>12.0}{:>12.1}",
                    prof::NAMES[i],
                    k,
                    c as f64 / tsc * 100.0,
                    c as f64 / k as f64,
                    it as f64 / k as f64
                );
            }
        }
        let gathers: u64 = [prof::G_SEARCH, prof::G_SELECT, prof::G_PRUNE, prof::G_DESCEND]
            .iter()
            .map(|&i| prof::CYCLES[i].load(Relaxed))
            .sum();
        println!("all gathers together: {:.1}% of the build", gathers as f64 / tsc * 100.0);
        let rest = tsc - gathers as f64;
        println!("everything that is not a gather: {:.1}% (heaps, the visited marks, sorting, copying, link updates)", rest / tsc * 100.0);
        let (r8, rl) = (prof::CALLS[10].load(Relaxed), prof::CALLS[11].load(Relaxed));
        let checks = prof::CALLS[prof::G_SELECT].load(Relaxed);
        println!(
            "select checks {checks}: rejected by one of the first 8 chosen {r8} ({:.1}%), by a later one {rl} ({:.1}%), kept {} ({:.1}%)",
            r8 as f64 / checks as f64 * 100.0,
            rl as f64 / checks as f64 * 100.0,
            checks - r8 - rl,
            (checks - r8 - rl) as f64 / checks as f64 * 100.0
        );
        println!("cycles per gather call by batch size (beam search | select neighbours):");
        for sz in (1..=32usize).step_by(1) {
            let (cs, ns) =
                (prof::CYC_SEARCH[sz].load(Relaxed), prof::BATCH_SEARCH[sz].load(Relaxed));
            let (cl, nl) =
                (prof::CYC_SELECT[sz].load(Relaxed), prof::BATCH_SELECT[sz].load(Relaxed));
            if ns > 2000 || nl > 2000 {
                println!(
                    "  {sz:2}: {:6.0} ({:5.0}/row) | {:6.0} ({:5.0}/row)",
                    cs as f64 / ns.max(1) as f64,
                    cs as f64 / (ns.max(1) * sz as u64) as f64,
                    cl as f64 / nl.max(1) as f64,
                    cl as f64 / (nl.max(1) * sz as u64) as f64
                );
            }
        }
        println!("beam-search gather batch sizes (size: calls):");
        let line = |h: &[std::sync::atomic::AtomicU64; 41]| {
            h.iter()
                .enumerate()
                .filter(|(_, c)| c.load(Relaxed) > 0)
                .map(|(i, c)| format!("{i}:{}", c.load(Relaxed)))
                .collect::<Vec<_>>()
                .join(" ")
        };
        println!("  {}", line(&prof::BATCH_SEARCH));
        println!("select-neighbour gather batch sizes:");
        println!("  {}", line(&prof::BATCH_SELECT));

        // queries: a graph search for rows of the data, ef 32 and 64
        for ef in [32usize, 64] {
            prof::reset();
            let nq = 2000usize;
            let t = std::time::Instant::now();
            let mut sink = 0usize;
            for i in 0..nq {
                let q = &data[(i * 7 % n) * dim..(i * 7 % n + 1) * dim];
                sink += g.search(&data, q, 10, ef, &mut Allow::All, false).unwrap().len();
            }
            let secs = t.elapsed().as_secs_f64();
            let tot = prof::CYCLES[prof::QUERY].load(Relaxed) as f64;
            let gq = prof::CYCLES[prof::G_SEARCH].load(Relaxed)
                + prof::CYCLES[prof::G_DESCEND].load(Relaxed);
            println!(
                "\nquery ef={ef}: {:.1} us each ({sink} results); gathers {:.1}% of the query; {:.1} gather calls and {:.1} distances per query",
                secs / nq as f64 * 1e6,
                gq as f64 / tot * 100.0,
                (prof::CALLS[prof::G_SEARCH].load(Relaxed) + prof::CALLS[prof::G_DESCEND].load(Relaxed)) as f64 / nq as f64,
                (prof::ITEMS[prof::G_SEARCH].load(Relaxed) + prof::ITEMS[prof::G_DESCEND].load(Relaxed)) as f64 / nq as f64
            );
        }
    }

    #[test]
    fn degrees_respect_the_caps_and_links_stay_inside_the_layer() {
        let (g, _) = build(300, 12);
        for lv in 0..g.links.len() {
            let cap = if lv == 0 { 16 } else { 8 };
            for (k, list) in g.links[lv].iter().enumerate() {
                if g.levels[k] < lv as i32 {
                    assert!(list.is_empty());
                    continue;
                }
                assert!(
                    list.len() <= cap,
                    "degree {} over cap {} at level {}",
                    list.len(),
                    cap,
                    lv
                );
                assert!(!list.contains(&(k as u32)), "self link");
                for &n in list {
                    assert!(g.levels[n as usize] >= lv as i32, "link leaves the layer");
                }
            }
        }
    }

    #[test]
    fn search_with_a_wide_beam_finds_the_exact_nearest_neighbours() {
        let (mut g, data) = build(400, 12);
        for qi in (0..400).step_by(37) {
            let q = &data[qi * 12..(qi + 1) * 12];
            let got = g.search(&data, q, 5, 200, &mut Allow::All, false).unwrap();
            let mut exact: Vec<(f64, u32)> = (0..400u32)
                .map(|k| {
                    (canon_distance(q, &data[k as usize * 12..k as usize * 12 + 12], Metric::L2), k)
                })
                .collect();
            exact.sort_by(|a, b| Dist(a.0).cmp(&Dist(b.0)).then(a.1.cmp(&b.1)));
            let want: Vec<u32> = exact.iter().take(5).map(|x| x.1).collect();
            assert_eq!(got.iter().map(|x| x.0).collect::<Vec<_>>(), want);
        }
    }

    #[test]
    fn removed_keys_are_never_returned_but_stay_navigable() {
        let (mut g, data) = build(200, 8);
        let q = data[0..8].to_vec();
        g.remove(0).unwrap();
        let got = g.search(&data, &q, 3, 100, &mut Allow::All, false).unwrap();
        assert!(got.iter().all(|x| x.0 != 0));
        assert_eq!(g.size(), 199);
        assert_eq!(g.nodes(), 200);
    }

    #[test]
    fn purge_removes_every_link_to_the_key_and_keeps_the_graph_connected_enough_to_search() {
        let (mut g, data) = build(250, 8);
        g.purge(&data, 10).unwrap();
        assert!(!g.contains(10));
        for layer in &g.links {
            for list in layer {
                assert!(!list.contains(&10), "a link to the purged key remains");
            }
        }
        let q = data[20 * 8..21 * 8].to_vec();
        let got = g.search(&data, &q, 1, 100, &mut Allow::All, false).unwrap();
        assert_eq!(got[0].0, 20);
        assert_eq!(g.search(&data, &q, 3, 50, &mut Allow::All, false).unwrap().len(), 3);
    }

    #[test]
    fn purging_the_entry_point_elects_the_first_inserted_key_of_the_highest_level() {
        let (mut g, data) = build(100, 8);
        let entry = g.entry_point().unwrap();
        assert_eq!(entry, 0, "the first key with the top level is the entry");
        g.purge(&data, entry).unwrap();
        assert_eq!(g.entry_point(), Some(16), "the next key of level 2, in insertion order");
    }

    #[test]
    fn a_mask_and_a_callback_agree() {
        let (mut g, data) = build(300, 8);
        let mask: Vec<bool> = (0..300u32).map(|k| k.is_multiple_of(3)).collect();
        let q = data[5 * 8..6 * 8].to_vec();
        let a = g.search(&data, &q, 8, 60, &mut Allow::Mask(&mask), false).unwrap();
        let mut f = |k: u32| k.is_multiple_of(3);
        let b = g.search(&data, &q, 8, 60, &mut Allow::Callback(&mut f), false).unwrap();
        assert_eq!(a, b);
        assert!(a.iter().all(|x| x.0 % 3 == 0));
    }

    #[test]
    fn a_matrix_with_too_few_rows_is_refused_not_read() {
        let (mut g, data) = build(50, 8);
        let short = &data[..40 * 8];
        assert!(matches!(
            g.search(short, &data[..8], 3, 20, &mut Allow::All, false),
            Err(GraphError::RowOutOfBounds { .. })
        ));
    }
}
