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
//! Two rules keep every row within reach (the Python class documents them in full). Layer 0 holds a spanning tree whose
//! links are in both lists and are never pruned, so it is strongly connected. And rows with the same bytes share one
//! node, so copies cannot fill each other's lists.
//!
//! The vectors are not stored here: every call is given the row-major matrix of the space (and the codes of a
//! product-quantised one, [`Pq`]), and a key is a row index. No Python types appear in this module, so it is tested with plain `cargo test`.

use std::borrow::Cow;
use std::cmp::{Ordering, Reverse};
use std::collections::{BinaryHeap, HashMap, HashSet};
use std::hash::{BuildHasher, Hasher, RandomState};
use std::sync::atomic::{self, AtomicU64, AtomicUsize};
use std::sync::{Mutex, PoisonError};

use crate::core::{canon_distance, canon_gather, Metric};
use crate::pq::{CodesOnly, Pq};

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
    /// A worker thread of a batch search panicked (the message it panicked with).
    Worker(String),
}

impl core::fmt::Display for GraphError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            GraphError::UnknownKey(k) => write!(f, "unknown key {k}"),
            GraphError::RowOutOfBounds { key, rows } => {
                write!(f, "key {key} is outside the matrix of {rows} rows")
            }
            GraphError::Shape(s) => write!(f, "{s}"),
            GraphError::Worker(s) => write!(f, "a batch search thread panicked: {s}"),
        }
    }
}

impl std::error::Error for GraphError {}

/// A finite `f64` with a total order (distances are never NaN: inputs are validated finite).
#[derive(Clone, Copy, Debug)]
struct Dist(f64);

impl PartialEq for Dist {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == Ordering::Equal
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
        // NaN ranks after every number, and level with itself: calling it equal to everything is not a total order,
        // and Rust's sort panics on that. Numbers compare as before (-0.0 == 0.0), so no finite answer changes.
        self.0.partial_cmp(&other.0).unwrap_or_else(|| self.0.is_nan().cmp(&other.0.is_nan()))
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

/// The parent of a key that has no node.
const NO_NODE: u32 = u32::MAX;
/// The parent of the one node of the layer-0 tree that has none.
const ROOT: u32 = u32::MAX - 1;
/// No group, and the end of a chain.
const NONE: u32 = u32::MAX;

/// Children given out but not yet in the lists of layer 0, by parent.
type Given = HashMap<u32, Vec<u32>>;

/// The layer-0 tree as its rules read it. Every node but one has a parent, the links between the two are in both lists,
/// and no re-selection drops them. The children of a node are the nodes of its list whose parent it is.
#[derive(Clone, Copy)]
struct Tree<'a> {
    parent: &'a [u32],
    layer: &'a [Vec<u32>],
    /// The most children a node may have.
    fan: usize,
}

impl Tree<'_> {
    /// The children of `node`: those in its list, then those in `given`.
    fn children(&self, node: u32, given: &Given) -> Vec<u32> {
        let mut kids: Vec<u32> = self.layer[node as usize]
            .iter()
            .copied()
            .filter(|&n| self.parent[n as usize] == node)
            .collect();
        for &n in given.get(&node).into_iter().flatten() {
            if !kids.contains(&n) {
                kids.push(n);
            }
        }
        kids
    }

    /// A parent for `key`: the first of `near` with room for a child, else a node with room below `near[0]` (a leaf has
    /// room, so the way down ends; the digits of `key` choose the branches).
    fn room(&self, near: &[u32], given: &Given, key: u32) -> u32 {
        for &node in near {
            if self.children(node, given).len() < self.fan {
                return node;
            }
        }
        let (mut node, mut turn) = (near[0], key as usize);
        loop {
            let kids = self.children(node, given);
            if kids.len() < self.fan {
                return node;
            }
            node = kids[turn % kids.len()];
            turn /= kids.len();
        }
    }
}

/// The rows of one node that carries more than one: `rows` ascending, `node` the one the graph knows it by.
struct Group {
    node: u32,
    rows: Vec<u32>,
}

/// Which rows share a node because their bytes are the same.
#[derive(Default)]
struct Shared {
    /// The group of each row, `NONE` for a row that has a node to itself (or is not in the graph).
    of: Vec<u32>,
    groups: Vec<Group>,
    /// Places in `groups` that are free again.
    free: Vec<u32>,
    /// Rows that are carried by another row's node.
    copies: usize,
}

impl Shared {
    #[inline]
    fn group(&self, row: u32) -> Option<&Group> {
        match self.of.get(row as usize) {
            None | Some(&NONE) => None,
            Some(&g) => Some(&self.groups[g as usize]),
        }
    }

    /// Let `node` carry `row`.
    fn join(&mut self, node: u32, row: u32) {
        let mut g = self.of[node as usize];
        if g == NONE {
            let group = Group { node, rows: vec![node] };
            g = match self.free.pop() {
                Some(g) => {
                    self.groups[g as usize] = group;
                    g
                }
                None => {
                    self.groups.push(group);
                    (self.groups.len() - 1) as u32
                }
            };
            self.of[node as usize] = g;
        }
        let rows = &mut self.groups[g as usize].rows;
        let at = rows.partition_point(|&r| r < row);
        rows.insert(at, row);
        self.of[row as usize] = g;
        self.copies += 1;
    }

    /// Take `row` out of its group. If it gave the node its key, the lowest row that stays does now, and is returned.
    fn leave(&mut self, row: u32) -> Option<u32> {
        let g = self.of[row as usize];
        self.of[row as usize] = NONE;
        self.copies -= 1;
        let group = &mut self.groups[g as usize];
        if let Ok(at) = group.rows.binary_search(&row) {
            group.rows.remove(at);
        }
        let heir = (group.node == row).then(|| group.rows[0]);
        if let Some(heir) = heir {
            group.node = heir;
        }
        if let [last] = group.rows[..] {
            self.of[last as usize] = NONE;
            group.rows = Vec::new();
            self.free.push(g);
        }
        heir
    }
}

/// What a search asks before it returns a node: the rows the node carries, and which rows are deleted.
#[derive(Clone, Copy)]
struct Carried<'a> {
    deleted: &'a [bool],
    shared: &'a Shared,
}

impl Carried<'_> {
    /// Whether `node` carries a row that may be returned.
    #[inline]
    fn ok(&self, node: u32, allow: &mut Allow<'_>, skip_deleted: bool) -> bool {
        match self.shared.group(node) {
            None => self.row_ok(node, allow, skip_deleted),
            Some(group) => group.rows.iter().any(|&r| self.row_ok(r, allow, skip_deleted)),
        }
    }

    #[inline]
    fn row_ok(&self, row: u32, allow: &mut Allow<'_>, skip_deleted: bool) -> bool {
        !(skip_deleted && self.deleted[row as usize]) && allow.ok(row)
    }

    /// The `k` nearest rows that may be returned on the nodes `found`, ascending by `(distance, key)`. The beam holds
    /// nodes, so `ef` counts distinct vectors and copies of one cannot push the others out of it; their rows are listed
    /// here, at most `k` for each node.
    fn rows_near(
        &self,
        mut found: Vec<(f64, u32)>,
        k: usize,
        allow: &mut Allow<'_>,
    ) -> Vec<(u32, f64)> {
        let nearest =
            |a: &(f64, u32), b: &(f64, u32)| Dist(a.0).cmp(&Dist(b.0)).then(a.1.cmp(&b.1));
        found.sort_by(nearest);
        if self.shared.copies > 0 {
            let mut near: Vec<(f64, u32)> = Vec::with_capacity(k.min(found.len()));
            for (d, node) in found {
                if near.len() >= k && d > near[k - 1].0 {
                    break;
                }
                match self.shared.group(node) {
                    None => near.push((d, node)),
                    Some(group) => {
                        let rows = group.rows.iter().filter(|&&r| self.row_ok(r, allow, true));
                        near.extend(rows.take(k).map(|&r| (d, r)));
                    }
                }
            }
            near.sort_by(nearest);
            found = near;
        }
        found.truncate(k);
        found.into_iter().map(|(d, key)| (key, d)).collect()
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
    /// The layer-0 tree ([`Tree`]): the parent of each node, `ROOT` for one, `NO_NODE` where the key has no node.
    parent: Vec<u32>,
    /// The rows that share a node.
    shared: Shared,
    /// Hash of each node's row, taken when the row was written: an overwrite replaces the row before the graph is told.
    /// The key of the hash is drawn for each graph, and a match is settled by the bytes, so no answer depends on it.
    print: Vec<u32>,
    hasher: RandomState,
    /// First node with a hash, and the next one after each: the nodes whose rows may equal a new row.
    by_print: HashMap<u32, u32>,
    next_print: Vec<u32>,
    deleted: Vec<bool>,
    /// Nodes (a row carried by another row's node is not one).
    live: usize,
    n_deleted: usize,
    entry: Option<u32>,
    max_level: i32,
    /// One more than the largest key ever added: the matrix must have at least that many rows.
    high: usize,
    /// Distances evaluated since creation. Atomic because searches share the graph and each adds its count when it ends;
    /// a write holds the graph alone and counts through `get_mut`, a plain integer.
    distance_calls: AtomicU64,
    /// Visited marks of the writes, which hold the graph alone.
    visits: Visits,
    /// Visited marks lent to searches, which share the graph and so cannot use `visits`: one set per search running at
    /// once, kept between searches because a new set is a zeroed vector as long as the graph.
    search_visits: Mutex<Vec<Visits>>,
    /// The 8-bit copy the layer-0 walk may skip exact distances with (S5), when enabled. Every write of a row goes
    /// through `add`, `add_batch` or `purge`, which re-encode it here.
    #[cfg(feature = "s5")]
    codes: Option<crate::lvq8::Lvq8>,
    walk_codes: bool,
    /// Exact distances skipped by searches since creation.
    #[cfg(feature = "s5")]
    skipped: AtomicU64,
}

/// Rows per batch when a candidate is measured against the chosen neighbours: one quad of the AVX2 kernel.
const SELECT_CHUNK: usize = 4;

/// The matrix a graph operation reads, with the metric: everything a distance needs.
#[derive(Clone, Copy)]
struct Rows<'a> {
    data: &'a [f32],
    dim: usize,
    metric: Metric,
    /// Set for a product-quantised space: walks go by its table, and pairs by its codes if no vectors are kept.
    pq: Option<Pq<'a>>,
    /// Set for a query that walks on the 8-bit codes (and rescores what it returns from `data`).
    #[cfg(feature = "s5")]
    coded: Option<(&'a crate::lvq8::Lvq8, &'a crate::lvq8::QueryPrep)>,
}

impl<'a> Rows<'a> {
    #[inline]
    fn row(&self, key: u32) -> &'a [f32] {
        let s = key as usize * self.dim;
        &self.data[s..s + self.dim]
    }

    /// The codes, if they are all that is kept of a row.
    #[inline]
    fn codes_only(&self) -> Option<(Pq<'a>, CodesOnly<'a>)> {
        self.pq.and_then(|pq| Some((pq, pq.only?)))
    }

    /// Row `key` as the space gives it back: its vector, or the one its codes stand for.
    fn stored(&self, key: u32) -> Cow<'a, [f32]> {
        match self.codes_only() {
            Some((pq, only)) => Cow::Owned(pq.decode(only, key, self.dim)),
            None => Cow::Borrowed(self.row(key)),
        }
    }

    /// The distances of `keys` from the vector a walk goes with: `q`, or that of the quantiser's table.
    #[inline]
    fn walk_dists(&self, q: &[f32], keys: &[u32], out: &mut [f64]) {
        match self.pq {
            Some(pq) => pq.adc(self.metric, keys, out),
            None => {
                canon_gather(self.data, self.dim, keys, q, self.metric, out).expect(KEYS_OK);
            }
        }
    }

    /// The distances of `keys` from row `a`.
    #[inline]
    fn row_dists(&self, a: u32, keys: &[u32], out: &mut [f64]) {
        match self.codes_only() {
            Some((pq, only)) => pq.sdc(only, self.metric, a, keys, out),
            None => canon_gather(self.data, self.dim, keys, self.row(a), self.metric, out)
                .expect(KEYS_OK),
        }
    }

    /// The distance a walk starts with.
    fn start_dist(&self, q: &[f32], ep: u32) -> f64 {
        let mut out = [0.0];
        self.walk_dists(q, &[ep], &mut out);
        out[0]
    }
}

/// Visited marks of the beam searches: one generation counter, so a search clears nothing.
struct Visits {
    mark: Vec<u32>,
    gen: u32,
}

impl Visits {
    fn new() -> Self {
        Visits { mark: Vec::new(), gen: 0 }
    }

    /// Start a search over `keys` key slots; the generation that marks this search's visits.
    fn begin(&mut self, keys: usize) -> u32 {
        if self.mark.len() < keys {
            self.mark.resize(keys, 0);
        }
        self.gen = self.gen.wrapping_add(1);
        if self.gen == 0 {
            self.mark.fill(0);
            self.gen = 1;
        }
        self.gen
    }
}

/// `(distance(a, key), key)` for each of `keys`, in order.
fn dists_from_core(rows: Rows<'_>, calls: &mut u64, a: u32, keys: &[u32]) -> Vec<(f64, u32)> {
    *calls += keys.len() as u64;
    let mut out = vec![0.0f64; keys.len()];
    {
        prof!(G_PRUNE, keys.len());
        rows.row_dists(a, keys, &mut out);
    }
    out.into_iter().zip(keys.iter().copied()).collect()
}

/// Single-entry greedy walk used on the upper layers.
fn greedy_descend_core(
    rows: Rows<'_>,
    layer: &[Vec<u32>],
    calls: &mut u64,
    q: &[f32],
    mut ep: u32,
    mut ep_dist: f64,
) -> (u32, f64) {
    loop {
        let nbs = &layer[ep as usize];
        if nbs.is_empty() {
            break;
        }
        *calls += nbs.len() as u64;
        let mut dists = vec![0.0f64; nbs.len()];
        {
            prof!(G_DESCEND, nbs.len());
            rows.walk_dists(q, nbs, &mut dists);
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

/// Whether every estimate a code walk went by was within a tenth of the spread of the distances it returned. When
/// not, the codes are too coarse for this data around this query.
#[cfg(feature = "s5")]
fn codes_agree(seen: &[f64], exact: &[f64]) -> bool {
    if exact.len() < 2 {
        return true;
    }
    let lo = exact.iter().copied().fold(f64::INFINITY, f64::min);
    let hi = exact.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let room = 0.1 * (hi - lo);
    seen.iter().zip(exact).all(|(a, b)| (a - b).abs() <= room)
}

/// What the code walk goes by for `keys`. The pass over the codes calls nothing, so it stays tight; the rows a code
/// is too coarse for, rare on most data, are measured exactly in a second pass.
#[cfg(feature = "s5")]
#[inline(always)]
fn walk_values(
    (codes, prep): (&crate::lvq8::Lvq8, &crate::lvq8::QueryPrep),
    rows: Rows<'_>,
    q: &[f32],
    keys: &[u32],
    out: &mut [f64],
) {
    let mut coarse = false;
    for (o, &k) in out.iter_mut().zip(keys) {
        let (est, fine) = codes.walk_value(prep, k);
        *o = est;
        coarse |= !fine;
    }
    if coarse {
        measure_coarse((codes, prep), rows, q, keys, out);
    }
}

#[cfg(feature = "s5")]
#[cold]
#[inline(never)]
fn measure_coarse(
    (codes, prep): (&crate::lvq8::Lvq8, &crate::lvq8::QueryPrep),
    rows: Rows<'_>,
    q: &[f32],
    keys: &[u32],
    out: &mut [f64],
) {
    for (o, &k) in out.iter_mut().zip(keys) {
        if codes.walk_estimate(prep, k).is_none() {
            *o = canon_distance(q, rows.row(k), rows.metric);
        }
    }
}

/// Beam search on one layer (a port of `_search_layer`). Nodes that are deleted (when asked) or
/// refused by `allow` are traversed but never returned.
#[allow(clippy::too_many_arguments)]
fn search_layer_core(
    rows: Rows<'_>,
    layer: &[Vec<u32>],
    carried: Carried<'_>,
    visits: &mut Visits,
    calls: &mut u64,
    q: &[f32],
    entries: &[(f64, u32)],
    ef: usize,
    allow: &mut Allow<'_>,
    skip_deleted: bool,
) -> Vec<(f64, u32)> {
    let gen = visits.begin(layer.len());
    let visit = &mut visits.mark;
    let acceptable = |k: u32, allow: &mut Allow<'_>| carried.ok(k, allow, skip_deleted);

    for &(_, k) in entries {
        visit[k as usize] = gen;
    }
    #[cfg(feature = "s5")]
    let given = entries;
    #[cfg(feature = "s5")]
    let estimated: Vec<(f64, u32)>;
    #[cfg(feature = "s5")]
    let entries: &[(f64, u32)] = match rows.coded {
        Some((codes, prep)) => {
            let keys: Vec<u32> = entries.iter().map(|&(_, k)| k).collect();
            let mut values = vec![0.0; keys.len()];
            walk_values((codes, prep), rows, q, &keys, &mut values);
            estimated = values.into_iter().zip(keys).collect();
            &estimated
        }
        None => entries,
    };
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
            #[cfg(feature = "s5")]
            let coded = match rows.coded {
                Some((codes, prep)) => {
                    for &n in &fresh {
                        codes.prefetch(n);
                    }
                    walk_values((codes, prep), rows, q, &fresh, &mut dists);
                    true
                }
                None => false,
            };
            #[cfg(not(feature = "s5"))]
            let coded = false;
            if !coded {
                rows.walk_dists(q, &fresh, &mut dists);
            }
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
    #[cfg(feature = "s5")]
    if rows.coded.is_some() {
        // the walk ordered them by estimate: give each its canonical distance, which is what callers see and rank by
        let (seen, keys): (Vec<f64>, Vec<u32>) =
            results.into_iter().map(|(Dist(d), Reverse(k))| (d, k)).unzip();
        let mut exact = vec![0.0; keys.len()];
        rows.walk_dists(q, &keys, &mut exact);
        if codes_agree(&seen, &exact) {
            return exact.into_iter().zip(keys).collect();
        }
        // the codes ordered these wrongly, so what they led past is unknown: walk again without them
        let plain = Rows { coded: None, ..rows };
        return search_layer_core(
            plain,
            layer,
            carried,
            visits,
            calls,
            q,
            given,
            ef,
            allow,
            skip_deleted,
        );
    }
    results.into_iter().map(|(Dist(d), Reverse(k))| (d, k)).collect()
}

/// Algorithm 4 of the HNSW paper: keep a candidate only if it is closer to `base` than to any
/// neighbour already chosen, then top up with the best rejects (keepPrunedConnections).
fn select_neighbors_core(
    rows: Rows<'_>,
    calls: &mut u64,
    base: u32,
    candidates: Vec<(f64, u32)>,
    m: usize,
) -> Vec<u32> {
    let mut pool: Vec<(f64, u32)> = candidates.into_iter().filter(|&(_, k)| k != base).collect();
    pool.sort_by(|a, b| Dist(a.0).cmp(&Dist(b.0)).then(a.1.cmp(&b.1)));
    let mut selected: Vec<u32> = Vec::new();
    let mut discarded: Vec<u32> = Vec::new();
    let mut scratch: Vec<f64> = Vec::new();
    for (dist, cand) in pool {
        if selected.len() >= m {
            break;
        }
        // The Python index measures `cand` against all of `selected` in one batch and counts that many distances;
        // `distance_calls` counts what the algorithm requires, and still does. Whether any chosen neighbour is nearer
        // to `cand` than `base` is does not depend on the order the distances are found in, so they are found four
        // at a time (a quad, the unit the kernel's time follows), nearest-to-`base` first, and the search stops at
        // the first quad with a nearer one: most candidates are turned away by the first few chosen.
        *calls += selected.len() as u64;
        let mut turned_away_at = None;
        if !selected.is_empty() {
            let mut start = 0;
            while start < selected.len() {
                let end = (start + SELECT_CHUNK).min(selected.len());
                scratch.resize(end - start, 0.0);
                prof!(G_SELECT, end - start);
                rows.row_dists(cand, &selected[start..end], &mut scratch);
                // `!(d >= dist)` and not `d < dist`: a NaN distance turns the candidate away, as it always did
                #[allow(clippy::neg_cmp_op_on_partial_ord)]
                if scratch.iter().any(|&d| !(d >= dist)) {
                    turned_away_at = Some(start);
                    break;
                }
                start = end;
            }
        }
        #[cfg(feature = "prof")]
        match turned_away_at {
            Some(0) => prof::bump(&prof::CALLS[10], 1),
            Some(_) => prof::bump(&prof::CALLS[11], 1),
            None => (),
        }
        if turned_away_at.is_none() {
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

/// Choose `node`'s list again from `links`. On layer 0 (`parent` given) the tree's links stay: those the heuristic did not
/// choose are kept on top of the cap, so they never cost the list a link it did choose.
fn reselect_core(
    rows: Rows<'_>,
    calls: &mut u64,
    parent: Option<&[u32]>,
    node: u32,
    links: &[u32],
    cap: usize,
) -> Vec<u32> {
    let pool = dists_from_core(rows, calls, node, links);
    let mut chosen = select_neighbors_core(rows, calls, node, pool, cap);
    if let Some(parent) = parent {
        for &n in links {
            let tree = parent[node as usize] == n || parent[n as usize] == node;
            if tree && !chosen.contains(&n) {
                chosen.push(n);
            }
        }
    }
    chosen
}

/// How a batch build groups its inserts: a batch holds at most `1 / share` of the nodes already in the graph, and at most
/// `max` points. Small graphs are built one point at a time, as `add` does; a point in a batch does not see the other
/// points of its batch through the graph, so the batch is kept a small part of it (the points do measure themselves
/// against the earlier points of their own batch, exactly, so no near neighbour in the batch is missed).
#[derive(Clone, Copy, Debug)]
pub struct BatchPlan {
    pub share: usize,
    pub max: usize,
}

impl Default for BatchPlan {
    fn default() -> Self {
        BatchPlan { share: 8, max: 512 }
    }
}

impl BatchPlan {
    /// Points in the next batch, with `live` nodes in the graph and `remaining` points left to add.
    pub fn size(&self, live: usize, remaining: usize) -> usize {
        (live / self.share.max(1)).clamp(1, self.max.max(1)).min(remaining)
    }
}

/// What a batch point needs to plan its links: the graph as it stood when the batch began, and the batch itself.
struct BatchView<'a> {
    rows: Rows<'a>,
    links: &'a [Vec<Vec<u32>>],
    carried: Carried<'a>,
    keys: &'a [u32],
    levels: &'a [usize],
    entry: u32,
    max_level: i32,
    ef: usize,
    m: usize,
    /// Walk-codes mode: the candidate walks run on the codes (and return exact distances).
    #[cfg(feature = "s5")]
    codes: Option<&'a crate::lvq8::Lvq8>,
}

/// The neighbours point `i` of a batch chooses on each of its layers (`level + 1` lists). Reads the frozen graph and the
/// rows only, so the plans of all points of a batch can be made at once, in any order, on any number of threads, and are
/// the same.
fn plan_point(v: &BatchView<'_>, visits: &mut Visits, calls: &mut u64, i: usize) -> Vec<Vec<u32>> {
    let (key, level) = (v.keys[i], v.levels[i]);
    let q = v.rows.row(key);
    #[cfg(feature = "s5")]
    let prep = v.codes.map(|_| crate::lvq8::QueryPrep::new(q, v.rows.metric));
    #[allow(unused_mut)]
    let mut walk_rows = v.rows;
    #[cfg(feature = "s5")]
    {
        walk_rows.coded = v.codes.zip(prep.as_ref()).filter(|(c, p)| c.can_estimate(p));
    }
    let mut ep = v.entry;
    let mut ep_dist = canon_distance(q, v.rows.row(ep), v.rows.metric);
    let mut lv = v.max_level;
    while lv > level as i32 {
        (ep, ep_dist) = greedy_descend_core(v.rows, &v.links[lv as usize], calls, q, ep, ep_dist);
        lv -= 1;
    }
    let mut cands: Vec<Vec<(f64, u32)>> = vec![Vec::new(); level + 1];
    let top = level.min(v.max_level.max(0) as usize);
    for lv in (0..=top).rev() {
        let found = search_layer_core(
            walk_rows,
            &v.links[lv],
            v.carried,
            visits,
            calls,
            q,
            &[(ep_dist, ep)],
            v.ef,
            &mut Allow::All,
            false,
        );
        if let Some(&(d, k)) =
            found.iter().min_by(|a, b| Dist(a.0).cmp(&Dist(b.0)).then(a.1.cmp(&b.1)))
        {
            ep_dist = d;
            ep = k;
        }
        cands[lv] = found;
    }
    // the points of the batch that come before this one, on every layer both belong to
    for (lv, list) in cands.iter_mut().enumerate() {
        let earlier: Vec<u32> = (0..i).filter(|&j| v.levels[j] >= lv).map(|j| v.keys[j]).collect();
        if earlier.is_empty() {
            continue;
        }
        list.extend(dists_from_core(v.rows, calls, key, &earlier));
        list.sort_by(|a, b| Dist(a.0).cmp(&Dist(b.0)).then(a.1.cmp(&b.1)));
        list.truncate(v.ef);
    }
    cands.into_iter().map(|list| select_neighbors_core(v.rows, calls, key, list, v.m)).collect()
}

/// Threads a build uses when it is not told: the machine's, at most 64.
fn resolve_threads(asked: usize) -> usize {
    let n = if asked == 0 {
        std::thread::available_parallelism().map_or(1, std::num::NonZero::get)
    } else {
        asked
    };
    n.clamp(1, 64)
}

/// Run `work(i)` for `i` in `0..n` on up to `scratch.len()` threads and return the results in index order, with the
/// distance count. Which thread takes which `i` varies from run to run; the results do not, because `work` reads only
/// what was fixed before the call.
fn run_parallel<T, F>(n: usize, scratch: &mut [Visits], work: F) -> (Vec<T>, u64)
where
    T: Send,
    F: Fn(usize, &mut Visits, &mut u64) -> T + Sync,
{
    let workers = scratch.len().min(n).max(1);
    let parts: Vec<(Vec<(usize, T)>, u64)> = if workers == 1 {
        let mut calls = 0u64;
        let out = (0..n).map(|i| (i, work(i, &mut scratch[0], &mut calls))).collect();
        vec![(out, calls)]
    } else {
        let next = std::sync::atomic::AtomicUsize::new(0);
        std::thread::scope(|s| {
            let handles: Vec<_> = scratch[..workers]
                .iter_mut()
                .map(|visits| {
                    let (next, work) = (&next, &work);
                    s.spawn(move || {
                        let (mut out, mut calls) = (Vec::new(), 0u64);
                        loop {
                            let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                            if i >= n {
                                break;
                            }
                            out.push((i, work(i, visits, &mut calls)));
                        }
                        (out, calls)
                    })
                })
                .collect();
            handles.into_iter().map(|h| h.join().expect("a build thread panicked")).collect()
        })
    };
    let mut slots: Vec<Option<T>> = (0..n).map(|_| None).collect();
    let mut total = 0u64;
    for (out, calls) in parts {
        total += calls;
        for (i, t) in out {
            slots[i] = Some(t);
        }
    }
    (slots.into_iter().map(|t| t.expect("every index was worked")).collect(), total)
}

/// Threads a batch search uses at most, whatever it is asked for.
pub const MAX_SEARCH_THREADS: usize = 64;

/// `work(i)` for `i` in `0..n` on `workers` threads, the results in index order. The indices are handed out in chunks
/// through one counter, so a thread that drew cheap queries takes more. A thread that panics does not take the caller
/// down: every thread is joined, and the first panic comes back as the error, with its message.
fn try_parallel<T, F>(n: usize, workers: usize, work: F) -> Result<Vec<T>, String>
where
    T: Send,
    F: Fn(usize) -> T + Sync,
{
    let workers = workers.clamp(1, n.max(1));
    if workers == 1 {
        return std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            (0..n).map(&work).collect()
        }))
        .map_err(|p| panic_message(p.as_ref()));
    }
    // about sixteen chunks per thread: few trips to the counter, and the last chunks small enough to even out the end
    let chunk = (n / (workers * 16)).clamp(1, 64);
    let next = AtomicUsize::new(0);
    let parts: Vec<std::thread::Result<Vec<(usize, T)>>> = std::thread::scope(|s| {
        let handles: Vec<_> = (0..workers)
            .map(|_| {
                let (next, work) = (&next, &work);
                s.spawn(move || {
                    let mut out = Vec::new();
                    loop {
                        let start = next.fetch_add(chunk, atomic::Ordering::Relaxed);
                        if start >= n {
                            break;
                        }
                        for i in start..(start + chunk).min(n) {
                            out.push((i, work(i)));
                        }
                    }
                    out
                })
            })
            .collect();
        // joined here, every one of them, so the scope itself never panics on a worker's behalf
        handles.into_iter().map(|h| h.join()).collect()
    });
    let mut slots: Vec<Option<T>> = (0..n).map(|_| None).collect();
    for part in parts {
        for (i, t) in part.map_err(|p| panic_message(p.as_ref()))? {
            slots[i] = Some(t);
        }
    }
    Ok(slots.into_iter().map(|t| t.expect("every index was worked")).collect())
}

fn panic_message(p: &(dyn std::any::Any + Send)) -> String {
    p.downcast_ref::<&str>()
        .map(|s| (*s).to_string())
        .or_else(|| p.downcast_ref::<String>().cloned())
        .unwrap_or_else(|| "a panic with no message".into())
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
            parent: Vec::new(),
            shared: Shared::default(),
            print: Vec::new(),
            hasher: RandomState::new(),
            by_print: HashMap::new(),
            next_print: Vec::new(),
            deleted: Vec::new(),
            live: 0,
            n_deleted: 0,
            entry: None,
            max_level: -1,
            high: 0,
            distance_calls: AtomicU64::new(0),
            visits: Visits::new(),
            search_visits: Mutex::new(Vec::new()),
            #[cfg(feature = "s5")]
            codes: None,
            walk_codes: false,
            #[cfg(feature = "s5")]
            skipped: AtomicU64::new(0),
        }
    }

    // ------------------------------------------------------------------ the 8-bit copy (S5)
    /// Encode `data` and use the copy in searches from now on; `false` if this kernel was built without the feature.
    pub fn enable_codes(&mut self, data: &[f32]) -> Result<bool, GraphError> {
        self.check(data, None)?;
        #[cfg(feature = "s5")]
        {
            self.codes = Some(crate::lvq8::Lvq8::build(data, self.dim, self.metric));
        }
        Ok(cfg!(feature = "s5"))
    }

    /// Drop the copy; searches compute every distance again.
    pub fn disable_codes(&mut self) {
        #[cfg(feature = "s5")]
        {
            self.codes = None;
        }
    }

    /// Walk queries on the codes (approximate order, exact scores) instead of using them to skip exact distances.
    pub fn set_walk_codes(&mut self, on: bool) {
        self.walk_codes = on;
    }

    /// Whether an 8-bit copy of the vectors is held.
    pub fn has_codes(&self) -> bool {
        #[cfg(feature = "s5")]
        return self.codes.is_some();
        #[cfg(not(feature = "s5"))]
        false
    }

    /// Exact distances searches have skipped because of the copy.
    pub fn codes_skipped(&self) -> u64 {
        #[cfg(feature = "s5")]
        return self.skipped.load(atomic::Ordering::Relaxed);
        #[cfg(not(feature = "s5"))]
        0
    }

    /// Re-encode row `key` from `data` (the caller has checked that the matrix holds it).
    #[cfg_attr(not(feature = "s5"), allow(unused_variables))]
    fn refresh_code(&mut self, data: &[f32], key: u32) {
        #[cfg(feature = "s5")]
        if let Some(codes) = &mut self.codes {
            let at = key as usize * self.dim;
            codes.set_row(key, &data[at..at + self.dim]);
        }
    }

    /// Stop trusting the code of `key` until the row is encoded again: call before the row's vector changes.
    #[cfg_attr(not(feature = "s5"), allow(unused_variables))]
    pub fn forget_code(&mut self, key: u32) {
        #[cfg(feature = "s5")]
        if let Some(codes) = &mut self.codes {
            codes.forget_row(key);
        }
    }

    /// Overwrite the code of `key` with that of a wiped row: the code is a copy of the vector, so erasure covers it.
    #[cfg_attr(not(feature = "s5"), allow(unused_variables))]
    fn wipe_code(&mut self, key: u32) {
        #[cfg(feature = "s5")]
        if let Some(codes) = &mut self.codes {
            if (key as usize) < codes.rows() {
                codes.set_row(key, &vec![0.0; self.dim]);
            }
        }
    }

    // ------------------------------------------------------------------ small accessors
    /// The row width this graph was made for.
    pub fn dim(&self) -> usize {
        self.dim
    }
    /// Rows in the graph minus deleted ones.
    pub fn size(&self) -> usize {
        self.live + self.shared.copies - self.n_deleted
    }
    /// Nodes in the graph (distinct vectors), deleted ones included.
    pub fn nodes(&self) -> usize {
        self.live
    }
    /// Rows carried by the node of another row with the same bytes.
    pub fn copies(&self) -> usize {
        self.shared.copies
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
        self.distance_calls.load(atomic::Ordering::Relaxed)
    }
    /// Whether row `key` is in the graph.
    pub fn contains(&self, key: u32) -> bool {
        self.node_of(key).is_ok()
    }
    /// The node that carries row `key`: `key` itself, unless another node holds the same bytes.
    pub fn node_of(&self, key: u32) -> Result<u32, GraphError> {
        match self.shared.group(key) {
            Some(group) => Ok(group.node),
            None if self.levels.get(key as usize).is_some_and(|&l| l >= 0) => Ok(key),
            None => Err(GraphError::UnknownKey(key)),
        }
    }
    /// The parent, in the layer-0 tree, of the node that carries `key`; `None` for the root.
    pub fn parent_of(&self, key: u32) -> Result<Option<u32>, GraphError> {
        let parent = self.parent[self.node_of(key)? as usize];
        Ok((parent != ROOT).then_some(parent))
    }
    /// The top level of the node that carries `key`.
    pub fn level_of(&self, key: u32) -> Result<usize, GraphError> {
        Ok(self.levels[self.node_of(key)? as usize] as usize)
    }
    /// The neighbours, on `level`, of the node that carries `key` (empty if there are none or no such node). A list above
    /// the node's level is returned as it is, not hidden: it would be a broken graph, and the tests look for it.
    pub fn neighbors(&self, key: u32, level: usize) -> Vec<u32> {
        match self.node_of(key) {
            Ok(node) if level < self.links.len() => self.links[level][node as usize].clone(),
            _ => Vec::new(),
        }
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

    fn check(&self, data: &[f32], extra: Option<u32>) -> Result<usize, GraphError> {
        if self.dim == 0 || !data.len().is_multiple_of(self.dim) {
            return Err(GraphError::Shape(format!(
                "matrix of {} values is not a whole number of {}-d rows",
                data.len(),
                self.dim
            )));
        }
        let rows = data.len() / self.dim;
        self.check_rows(rows, extra)?;
        Ok(rows)
    }

    fn check_rows(&self, rows: usize, extra: Option<u32>) -> Result<(), GraphError> {
        let need = extra.map_or(self.high, |k| self.high.max(k as usize + 1));
        if need > rows {
            return Err(GraphError::RowOutOfBounds { key: (need - 1) as u32, rows });
        }
        Ok(())
    }

    /// The rows of a product-quantised space, checked as [`Graph::check`] does. `data` is not read if only codes are kept.
    fn quantised<'a>(
        &self,
        data: &'a [f32],
        pq: Pq<'a>,
        extra: Option<u32>,
        walks: bool,
    ) -> Result<Rows<'a>, GraphError> {
        self.check_rows(pq.check(self.dim, walks)?, extra)?;
        if pq.only.is_none() {
            self.check(data, extra)?;
        }
        Ok(Rows { pq: Some(pq), ..self.rows(data) })
    }

    fn ensure_key(&mut self, key: usize) {
        if self.levels.len() <= key {
            self.levels.resize(key + 1, -1);
            self.seq.resize(key + 1, 0);
            self.parent.resize(key + 1, NO_NODE);
            self.shared.of.resize(key + 1, NONE);
            self.print.resize(key + 1, 0);
            self.next_print.resize(key + 1, NONE);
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

    // ------------------------------------------------------------------ construction
    /// Insert `key` (whose row of `data` is already written) at `level`. A key that is already in
    /// the graph is unlinked first, as the Python index does on an overwrite. A row whose bytes a node already holds
    /// joins that node; the level is then not used.
    pub fn add(&mut self, data: &[f32], key: u32, level: usize) -> Result<(), GraphError> {
        self.check(data, Some(key))?;
        prof!(ADD, 1);
        self.refresh_code(data, key);
        self.place(self.rows(data), key, level);
        Ok(())
    }

    /// [`Graph::add`] in a product-quantised space: `pq.table` is that of the vector being added.
    pub fn add_pq(
        &mut self,
        data: &[f32],
        pq: Pq<'_>,
        key: u32,
        level: usize,
    ) -> Result<(), GraphError> {
        let rows = self.quantised(data, pq, Some(key), true)?;
        self.place(rows, key, level);
        Ok(())
    }

    /// Insert row `key` again, as [`Graph::add`] does, but a row that was deleted stays deleted.
    pub fn relink(
        &mut self,
        data: &[f32],
        pq: Option<Pq<'_>>,
        key: u32,
        level: usize,
    ) -> Result<(), GraphError> {
        let was_deleted = self.deleted.get(key as usize).copied().unwrap_or(false);
        match pq {
            Some(pq) => self.add_pq(data, pq, key, level)?,
            None => self.add(data, key, level)?,
        }
        if was_deleted {
            self.remove(key)?;
        }
        Ok(())
    }

    fn place(&mut self, rows: Rows<'_>, key: u32, level: usize) {
        self.detach(rows, key);
        self.arrive(key);
        let node = self.claim(rows, key);
        if node == key {
            self.insert(rows, key, level);
        } else {
            self.shared.join(node, key);
        }
    }

    /// Room for row `key`, which is not deleted (any more).
    fn arrive(&mut self, key: u32) {
        let k = key as usize;
        self.ensure_key(k);
        self.high = self.high.max(k + 1);
        if self.deleted[k] {
            self.deleted[k] = false;
            self.n_deleted -= 1;
        }
    }

    /// The node whose row has the bytes of row `key`; if there is none, `key`, which is registered as that node.
    fn claim(&mut self, rows: Rows<'_>, key: u32) -> u32 {
        let row = rows.stored(key);
        let mut hash = self.hasher.build_hasher();
        for x in row.iter() {
            hash.write_u32(x.to_bits());
        }
        let print = hash.finish() as u32;
        let first = self.by_print.get(&print).copied().unwrap_or(NONE);
        let mut at = first;
        while at != NONE {
            let same = |(a, b): (&f32, &f32)| a.to_bits() == b.to_bits();
            if rows.stored(at).iter().zip(row.iter()).all(same) {
                return at;
            }
            at = self.next_print[at as usize];
        }
        self.print[key as usize] = print;
        self.next_print[key as usize] = first;
        self.by_print.insert(print, key);
        key
    }

    /// Put `heir` in the place of node `key` among the hashes, or nothing: the hash is derived from the row, so erasing
    /// the row erases it.
    fn unclaim(&mut self, key: u32, heir: Option<u32>) {
        let print = std::mem::take(&mut self.print[key as usize]);
        let after = std::mem::replace(&mut self.next_print[key as usize], NONE);
        let instead = match heir {
            Some(heir) => {
                self.print[heir as usize] = print;
                self.next_print[heir as usize] = after;
                heir
            }
            None => after,
        };
        let Some(first) = self.by_print.get_mut(&print) else { return };
        if *first == key {
            if instead == NONE {
                self.by_print.remove(&print);
            } else {
                *first = instead;
            }
            return;
        }
        let mut at = *first;
        while at != NONE {
            let next = &mut self.next_print[at as usize];
            if *next == key {
                *next = instead;
                return;
            }
            at = *next;
        }
    }

    /// A node for `key` on levels 0 to `level`, with no links yet.
    fn make_node(&mut self, key: u32, level: usize) {
        self.arrive(key);
        let k = key as usize;
        self.levels[k] = level as i32;
        self.seq[k] = self.next_seq;
        self.next_seq += 1;
        self.live += 1;
        self.ensure_levels(level);
        for layer in self.links.iter_mut().take(level + 1) {
            layer[k].clear();
        }
    }

    /// Insert a node for `key`, which has none.
    fn insert(&mut self, rows: Rows<'_>, key: u32, level: usize) {
        self.make_node(key, level);
        let k = key as usize;
        let Some(first_ep) = self.entry else {
            self.entry = Some(key);
            self.max_level = level as i32;
            self.parent[k] = ROOT;
            return;
        };
        let q = if rows.pq.is_some() { &[] } else { rows.row(key) };
        let mut ep = first_ep;
        let mut ep_dist = rows.start_dist(q, ep);

        // Phase 1: zoom in through the layers above this node's top level.
        let mut lv = self.max_level;
        {
            prof!(DESCEND, 1);
            while lv > level as i32 {
                (ep, ep_dist) = self.greedy_descend(rows, q, ep, ep_dist, lv as usize);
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
                    rows,
                    q,
                    &[(ep_dist, ep)],
                    self.ef_construction,
                    lv,
                    &mut all,
                    false,
                )
            };
            // the nearest candidate is the entry point of the next layer down
            let nearest = candidates
                .iter()
                .min_by(|a, b| Dist(a.0).cmp(&Dist(b.0)).then(a.1.cmp(&b.1)))
                .copied();
            let mut selected = {
                prof!(SELECT_NEW, 1);
                self.select_neighbors(rows, key, candidates, self.m)
            };
            if lv == 0 {
                let parent = self.tree().room(&selected, &Given::new(), key);
                if !selected.contains(&parent) {
                    selected.push(parent);
                }
                self.parent[k] = parent; // before the links back: they must not be pruned again
            }
            self.links[lv][k].clone_from(&selected);
            let cap = if lv == 0 { self.m_max0 } else { self.m };
            for &nb in &selected {
                let nbi = nb as usize;
                if !self.links[lv][nbi].contains(&key) {
                    self.links[lv][nbi].push(key);
                }
                if self.links[lv][nbi].len() > cap {
                    prof!(PRUNE, 1);
                    let list = std::mem::take(&mut self.links[lv][nbi]);
                    self.links[lv][nbi] = self.reselect(rows, nb, &list, cap, lv);
                }
            }
            if let Some((d, kk)) = nearest {
                ep_dist = d;
                ep = kk;
            }
        }
        if level as i32 > self.max_level {
            self.max_level = level as i32;
            self.entry = Some(key);
        }
    }

    /// Add `keys` (their rows of `data` already written, none of them in the graph) at `levels`, in batches built on
    /// `threads` threads (0: the machine's).
    ///
    /// This is **not** the graph `add` makes one key at a time, and it is not meant to be: a batch is planned all at
    /// once against the graph as it stood when the batch began (plus an exact comparison of each point with the earlier
    /// points of its own batch), and then committed in key order, which is what lets the plans be made on every core.
    /// What it keeps: it is a pure function of the graph before the call, the keys, their levels and the [`BatchPlan`],
    /// so the graph is identical for every number of threads and every run, bit for bit; and a batch of one point is
    /// `add`. The graph is as good as `add`'s at equal `ef` (RESULTS R51). A batch is counted in nodes: a row that is a
    /// copy (of a node, or of an earlier point) is met on the way and joins its node when the batch is in.
    pub fn add_batch(
        &mut self,
        data: &[f32],
        keys: &[u32],
        levels: &[usize],
        threads: usize,
        plan: BatchPlan,
    ) -> Result<(), GraphError> {
        if keys.len() != levels.len() {
            return Err(GraphError::Shape("keys and levels have different lengths".into()));
        }
        let mut seen = HashSet::with_capacity(keys.len());
        for &k in keys {
            if !seen.insert(k) || self.contains(k) {
                return Err(GraphError::Shape(format!(
                    "add_batch takes keys that are new and distinct; {k} is not"
                )));
            }
        }
        if let Some(&most) = keys.iter().max() {
            self.check(data, Some(most))?;
        }
        for &k in keys {
            self.refresh_code(data, k);
            self.arrive(k);
        }
        let threads = resolve_threads(threads);
        let mut scratch: Vec<Visits> = (0..threads).map(|_| Visits::new()).collect();
        let mut i = 0;
        while i < keys.len() {
            let size = if self.entry.is_none() { 1 } else { plan.size(self.live, keys.len() - i) };
            let (mut own, mut own_levels, mut copies) = (Vec::new(), Vec::new(), Vec::new());
            while i < keys.len() && own.len() < size {
                let node = self.claim(self.rows(data), keys[i]);
                if node == keys[i] {
                    own.push(node);
                    own_levels.push(levels[i]);
                } else {
                    copies.push((node, keys[i]));
                }
                i += 1;
            }
            match own[..] {
                [] => (),
                [key] => self.insert(self.rows(data), key, own_levels[0]),
                _ => self.commit_batch(data, &own, &own_levels, &mut scratch),
            }
            for (node, key) in copies {
                self.shared.join(node, key);
            }
        }
        Ok(())
    }

    /// One batch: plan every point against the graph as it is, then commit the plans in key order. The graph must be
    /// non-empty and `keys` new and distinct (see [`Graph::add_batch`]).
    fn commit_batch(
        &mut self,
        data: &[f32],
        keys: &[u32],
        levels: &[usize],
        scratch: &mut [Visits],
    ) {
        let nb = keys.len();
        let rows = self.rows(data);
        let (entry, max_level) = (self.entry.expect("a batch needs a graph"), self.max_level);
        // the nodes, as `add` makes them, before anything is planned (a node with no links cannot be reached)
        for (&key, &level) in keys.iter().zip(levels) {
            self.make_node(key, level);
        }
        // 1. every point chooses its neighbours: read-only, so on every thread
        let (mut plans, calls) = {
            let view = BatchView {
                rows,
                links: &self.links,
                carried: self.carried(),
                keys,
                levels,
                entry,
                max_level,
                ef: self.ef_construction,
                m: self.m,
                #[cfg(feature = "s5")]
                codes: self.codes.as_ref().filter(|_| self.walk_codes),
            };
            run_parallel(nb, scratch, |i, visits, calls| plan_point(&view, visits, calls, i))
        };
        *self.distance_calls.get_mut() += calls;
        // a parent for each, in key order: an older node or an earlier point, which is in the tree already
        let mut given = Given::new();
        for (&key, plan) in keys.iter().zip(&mut plans) {
            let parent = self.tree().room(&plan[0], &given, key);
            if !plan[0].contains(&parent) {
                plan[0].push(parent);
            }
            self.parent[key as usize] = parent;
            given.entry(parent).or_default().push(key);
        }
        // 2. the points' own links
        for (i, plan) in plans.iter().enumerate() {
            for (lv, list) in plan.iter().enumerate() {
                self.links[lv][keys[i] as usize].clone_from(list);
            }
        }
        // 3. the links back to them: for each node that was chosen, the points that chose it join its list in key order, and
        // a list over its cap is chosen again once (`add` does that after every single link)
        let top = levels.iter().copied().max().unwrap_or(0);
        for lv in 0..=top {
            let cap = if lv == 0 { self.m_max0 } else { self.m };
            let mut pairs: Vec<(u32, u32)> = Vec::new();
            for (i, plan) in plans.iter().enumerate() {
                if let Some(list) = plan.get(lv) {
                    pairs.extend(list.iter().map(|&t| (t, keys[i])));
                }
            }
            pairs.sort_by_key(|&(t, _)| t); // stable: within a node, the points stay in key order
            let mut groups: Vec<(u32, Vec<u32>)> = Vec::new();
            for (t, p) in pairs {
                match groups.last_mut() {
                    Some((last, members)) if *last == t => members.push(p),
                    _ => groups.push((t, vec![p])),
                }
            }
            let layer = &self.links[lv];
            let parent = (lv == 0).then_some(&self.parent[..]);
            let (lists, calls) = run_parallel(groups.len(), scratch, |g, _visits, calls| {
                let (t, members) = &groups[g];
                let mut list = layer[*t as usize].clone();
                for &p in members {
                    if !list.contains(&p) {
                        list.push(p);
                    }
                }
                if list.len() > cap {
                    list = reselect_core(rows, calls, parent, *t, &list, cap);
                }
                list
            });
            *self.distance_calls.get_mut() += calls;
            for ((t, _), list) in groups.iter().zip(lists) {
                self.links[lv][*t as usize] = list;
            }
        }
        // 4. the entry point, as `add` moves it: to the first point above the top
        for (&key, &level) in keys.iter().zip(levels) {
            if level as i32 > self.max_level {
                self.max_level = level as i32;
                self.entry = Some(key);
            }
        }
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

    fn tree(&self) -> Tree<'_> {
        Tree { parent: &self.parent, layer: &self.links[0], fan: self.m }
    }

    fn carried(&self) -> Carried<'_> {
        Carried { deleted: &self.deleted, shared: &self.shared }
    }

    fn reselect(
        &mut self,
        rows: Rows<'_>,
        node: u32,
        links: &[u32],
        cap: usize,
        level: usize,
    ) -> Vec<u32> {
        let parent = (level == 0).then_some(&self.parent[..]);
        reselect_core(rows, self.distance_calls.get_mut(), parent, node, links, cap)
    }

    /// Take node `key` out of the tree and hang its children on what stays. Returns the new `(parent, child)` links; they
    /// are not in the lists yet. Each child brings its own subtree, and is hung on the part that is already whole.
    fn uproot(&mut self, rows: Rows<'_>, key: u32) -> Vec<(u32, u32)> {
        let mut kids = self.tree().children(key, &Given::new());
        let mut above = std::mem::replace(&mut self.parent[key as usize], NO_NODE);
        if above == ROOT {
            if kids.is_empty() {
                return Vec::new();
            }
            above = kids.remove(0);
            self.parent[above as usize] = ROOT;
        }
        let (mut whole, mut given, mut links) = (vec![above], Given::new(), Vec::new());
        for kid in kids {
            let mut near = self.dists_from(rows, kid, &whole);
            near.sort_by(|a, b| Dist(a.0).cmp(&Dist(b.0)).then(a.1.cmp(&b.1)));
            let near: Vec<u32> = near.into_iter().map(|(_, n)| n).collect();
            let parent = self.tree().room(&near, &given, kid);
            self.parent[kid as usize] = parent;
            given.entry(parent).or_default().push(kid);
            links.push((parent, kid));
            whole.push(kid);
        }
        links
    }

    /// Row `node`, which gives a node its key, has left, and copies of it stay: `heir` takes the node over. The vector is
    /// the same, so every link and every distance stays right; only the name changes, everywhere.
    fn hand_over(&mut self, node: u32, heir: u32) {
        let (n, h) = (node as usize, heir as usize);
        self.unclaim(node, Some(heir));
        let top = std::mem::replace(&mut self.levels[n], -1);
        self.levels[h] = top;
        self.seq[h] = self.next_seq;
        self.next_seq += 1;
        for lv in 0..=top as usize {
            self.links[lv][h] = std::mem::take(&mut self.links[lv][n]);
            for (list, &level) in self.links[lv].iter_mut().zip(&self.levels) {
                if level >= lv as i32 {
                    for x in list.iter_mut().filter(|x| **x == node) {
                        *x = heir;
                    }
                }
            }
        }
        self.parent[h] = std::mem::replace(&mut self.parent[n], NO_NODE);
        for &x in &self.links[0][h] {
            if self.parent[x as usize] == node {
                self.parent[x as usize] = heir;
            }
        }
        if self.entry == Some(node) {
            self.entry = Some(heir);
        }
    }

    /// Take row `key` out of the graph, if it is there (a purge, and an overwrite), a port of `_detach`. A copy leaves its
    /// node, and a node with copies goes to one of them; a node of its own is unlinked. Links are not symmetric, so every
    /// list on the node's levels is checked; a node that lost the link is re-linked from its remaining neighbours plus the
    /// detached node's, with the same diversity heuristic as insertion.
    /// Dropping only the links back from the node's own neighbours, as an overwrite once did, left links to it from the
    /// nodes it had not chosen, on levels it no longer had once it came back lower. Does not touch the deleted flag, and
    /// does not read the node's own row (every distance below is between two other nodes).
    fn detach(&mut self, rows: Rows<'_>, key: u32) {
        if self.shared.group(key).is_some() {
            if let Some(heir) = self.shared.leave(key) {
                self.hand_over(key, heir);
            }
            return;
        }
        let k = key as usize;
        let top = self.levels.get(k).copied().unwrap_or(-1);
        if top < 0 {
            return;
        }
        self.unclaim(key, None);
        let bonds = self.uproot(rows, key);
        let top = (top as usize).min(self.links.len().saturating_sub(1));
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
                self.links[lv][node] = self.reselect(rows, node as u32, &pool, limit, lv);
            }
        }
        for (parent, kid) in bonds {
            for (a, b) in [(parent, kid), (kid, parent)] {
                if !self.links[0][a as usize].contains(&b) {
                    self.links[0][a as usize].push(b);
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
        // before the lookup: a key with no node still has its row wiped by the caller, so its code must go too
        self.wipe_code(key);
        self.expel(self.rows(data), key)
    }

    /// [`Graph::purge`] in a product-quantised space (it makes no walk, so `pq.table` may be empty).
    pub fn purge_pq(&mut self, data: &[f32], pq: Pq<'_>, key: u32) -> Result<(), GraphError> {
        let rows = self.quantised(data, pq, None, false)?;
        self.expel(rows, key)
    }

    fn expel(&mut self, rows: Rows<'_>, key: u32) -> Result<(), GraphError> {
        self.level_of(key)?;
        self.detach(rows, key);
        let k = key as usize;
        if self.deleted[k] {
            self.deleted[k] = false;
            self.n_deleted -= 1;
        }
        Ok(())
    }

    // ------------------------------------------------------------------ search primitives
    fn rows<'a>(&self, data: &'a [f32]) -> Rows<'a> {
        Rows {
            data,
            dim: self.dim,
            metric: self.metric,
            pq: None,
            #[cfg(feature = "s5")]
            coded: None,
        }
    }

    /// `(distance(a, key), key)` for each of `keys`, in order.
    fn dists_from(&mut self, rows: Rows<'_>, a: u32, keys: &[u32]) -> Vec<(f64, u32)> {
        dists_from_core(rows, self.distance_calls.get_mut(), a, keys)
    }

    /// Single-entry greedy walk used on the upper layers.
    fn greedy_descend(
        &mut self,
        rows: Rows<'_>,
        q: &[f32],
        ep: u32,
        ep_dist: f64,
        level: usize,
    ) -> (u32, f64) {
        greedy_descend_core(rows, &self.links[level], self.distance_calls.get_mut(), q, ep, ep_dist)
    }

    /// Beam search on one layer (a port of `_search_layer`). Nodes that are deleted (when asked) or
    /// refused by `allow` are traversed but never returned.
    #[allow(clippy::too_many_arguments)]
    fn search_layer(
        &mut self,
        rows: Rows<'_>,
        q: &[f32],
        entries: &[(f64, u32)],
        ef: usize,
        level: usize,
        allow: &mut Allow<'_>,
        skip_deleted: bool,
    ) -> Vec<(f64, u32)> {
        search_layer_core(
            rows,
            &self.links[level],
            Carried { deleted: &self.deleted, shared: &self.shared },
            &mut self.visits,
            self.distance_calls.get_mut(),
            q,
            entries,
            ef,
            allow,
            skip_deleted,
        )
    }

    /// Layer-0 beam search that only evaluates nodes passing the filter (ACORN-1), a port of
    /// `_search_layer_filtered`. May return fewer than `ef` results when the allowed set is sparse.
    #[allow(clippy::too_many_arguments)]
    fn search_layer_filtered(
        &self,
        rows: Rows<'_>,
        q: &[f32],
        entries: &[(f64, u32)],
        ef: usize,
        allow: &mut Allow<'_>,
        calls: &mut u64,
    ) -> Vec<(f64, u32)> {
        let (want, budget) = (self.m, self.m_max0);
        let layer = &self.links[0];
        let carried = self.carried();
        let mut verdict: HashMap<u32, bool> = HashMap::new();
        let mut ok = |n: u32, allow: &mut Allow<'_>| -> bool {
            *verdict.entry(n).or_insert_with(|| carried.ok(n, allow, true))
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
            rows.walk_dists(q, &passing, &mut dists);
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

    /// Algorithm 4 of the HNSW paper (see [`select_neighbors_core`]).
    fn select_neighbors(
        &mut self,
        rows: Rows<'_>,
        base: u32,
        candidates: Vec<(f64, u32)>,
        m: usize,
    ) -> Vec<u32> {
        select_neighbors_core(rows, self.distance_calls.get_mut(), base, candidates, m)
    }

    // ------------------------------------------------------------------ query
    /// Lend a set of visited marks to a search.
    fn lend_visits(&self) -> Visits {
        let mut pool = self.search_visits.lock().unwrap_or_else(PoisonError::into_inner);
        pool.pop().unwrap_or_else(Visits::new)
    }

    /// Take back the marks a search used (one that unwinds drops its set instead: the pool only saves allocations).
    fn take_back(&self, visits: Visits) {
        self.search_visits.lock().unwrap_or_else(PoisonError::into_inner).push(visits);
    }

    /// The `k` nearest accepted nodes to `q` as `(key, canonical distance)`, ascending by
    /// `(distance, key)`. `ef` is raised to `k`; `acorn` selects the filtered walk.
    ///
    /// Reads the graph through a shared reference, so any number of searches can run at once: the visited marks are
    /// lent from a pool and the distance count is kept here and added to the graph's when the walk ends. The walk and
    /// its order are those of a search that held the graph alone, so the results are the same bits.
    pub fn search(
        &self,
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
        #[cfg(feature = "s5")]
        let prep = match &self.codes {
            Some(_) if self.walk_codes => Some(crate::lvq8::QueryPrep::new(q, self.metric)),
            _ => None,
        };
        #[cfg(feature = "s5")]
        let coded =
            self.codes.as_ref().zip(prep.as_ref()).filter(|(codes, prep)| codes.can_estimate(prep));
        #[cfg(feature = "s5")]
        if let (false, Some(codes)) = (self.walk_codes, &self.codes) {
            if !acorn || matches!(allow, Allow::All) {
                let mut stats = crate::lvq8::SkipStats::default();
                let found = self.search_lvq8(data, codes, q, k, ef, allow, &mut stats)?;
                self.skipped.fetch_add(stats.skipped, atomic::Ordering::Relaxed);
                return Ok(found);
            }
        }
        if k == 0 {
            return Ok(Vec::new());
        }
        #[allow(unused_mut)]
        let mut rows = self.rows(data);
        #[cfg(feature = "s5")]
        {
            rows.coded = coded;
        }
        let found = self.walk(rows, q, ef.max(k), allow, acorn);
        Ok(self.carried().rows_near(found, k, allow))
    }

    /// The rows a search in a product-quantised space ranks by their vectors before it answers: those on the `fetch` nodes
    /// nearest by what the walk goes by, at most `k` for each node. Until the quantiser is trained there is no `pq`, and
    /// the walk goes by the vectors too.
    #[allow(clippy::too_many_arguments)]
    pub fn search_rows(
        &self,
        data: &[f32],
        pq: Option<Pq<'_>>,
        q: &[f32],
        k: usize,
        fetch: usize,
        ef: usize,
        allow: &mut Allow<'_>,
        acorn: bool,
    ) -> Result<Vec<u32>, GraphError> {
        let rows = match pq {
            Some(pq) => self.quantised(data, pq, None, true)?,
            None => {
                self.check(data, None)?;
                self.rows(data)
            }
        };
        let mut found = self.walk(rows, q, ef.max(fetch).max(1), allow, acorn);
        found.sort_by(|a, b| Dist(a.0).cmp(&Dist(b.0)).then(a.1.cmp(&b.1)));
        found.truncate(fetch);
        let carried = self.carried();
        let mut out = Vec::with_capacity(found.len());
        for (_, node) in found {
            match self.shared.group(node) {
                None => out.push(node),
                Some(group) => {
                    let rows = group.rows.iter().filter(|&&r| carried.row_ok(r, allow, true));
                    out.extend(rows.take(k));
                }
            }
        }
        Ok(out)
    }

    /// The nodes a search finds, in no order: down the upper layers, then a beam of `ef` on layer 0.
    fn walk(
        &self,
        rows: Rows<'_>,
        q: &[f32],
        ef: usize,
        allow: &mut Allow<'_>,
        acorn: bool,
    ) -> Vec<(f64, u32)> {
        let Some(first_ep) = self.entry else {
            return Vec::new();
        };
        let mut calls = 0u64;
        let mut ep = first_ep;
        let mut ep_dist = rows.start_dist(q, ep);
        let mut lv = self.max_level;
        while lv > 0 {
            (ep, ep_dist) =
                greedy_descend_core(rows, &self.links[lv as usize], &mut calls, q, ep, ep_dist);
            lv -= 1;
        }
        let found = if acorn && !matches!(allow, Allow::All) {
            self.search_layer_filtered(rows, q, &[(ep_dist, ep)], ef, allow, &mut calls)
        } else {
            let mut visits = self.lend_visits();
            let found = search_layer_core(
                rows,
                &self.links[0],
                self.carried(),
                &mut visits,
                &mut calls,
                q,
                &[(ep_dist, ep)],
                ef,
                allow,
                true,
            );
            self.take_back(visits);
            found
        };
        self.distance_calls.fetch_add(calls, atomic::Ordering::Relaxed);
        found
    }

    /// `search` for each row of `queries` (row-major, `dim` wide), on `threads` threads (0: the machine's, never more
    /// than the queries or [`MAX_SEARCH_THREADS`]). Row `i` of the answer is what `search` returns for row `i` with the
    /// same arguments, bit for bit: each row is one `search` call, and the threads only change which call runs where.
    /// The shapes and the matrix are checked once, before any thread starts. A callable filter has no place here (it
    /// would need the GIL on every thread); a mask does.
    #[allow(clippy::too_many_arguments)]
    pub fn search_batch(
        &self,
        data: &[f32],
        queries: &[f32],
        k: usize,
        ef: usize,
        mask: Option<&[bool]>,
        acorn: bool,
        threads: usize,
    ) -> Result<Vec<Vec<(u32, f64)>>, GraphError> {
        self.check(data, None)?;
        if !queries.len().is_multiple_of(self.dim) {
            return Err(GraphError::Shape(format!(
                "{} query values are not a whole number of {}-d rows",
                queries.len(),
                self.dim
            )));
        }
        let n = queries.len() / self.dim;
        if n == 0 {
            return Ok(Vec::new());
        }
        let workers = if threads == 0 {
            std::thread::available_parallelism().map_or(1, std::num::NonZero::get)
        } else {
            threads
        }
        .clamp(1, MAX_SEARCH_THREADS)
        .min(n);
        let one = |i: usize| {
            let q = &queries[i * self.dim..(i + 1) * self.dim];
            match mask {
                Some(m) => self.search(data, q, k, ef, &mut Allow::Mask(m), acorn),
                None => self.search(data, q, k, ef, &mut Allow::All, acorn),
            }
        };
        try_parallel(n, workers, one).map_err(GraphError::Worker)?.into_iter().collect()
    }
}

// S5 prototype (limit L43): the layer-0 search with the lossless 8-bit skip. Off unless the  feature is on.
#[cfg(feature = "s5")]
#[path = "lvq8_search.rs"]
mod lvq8_search;

#[path = "graph_saved.rs"]
mod saved;
pub use saved::{Dump, Saved};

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

    /// Build time and a digest of the finished graph (entry point, levels, every neighbour list), for exact A/B work:
    /// `ANNEX_PROF_DATA=<raw f32 matrix> ANNEX_PROF_DIM=128 ANNEX_PROF_METRIC=l2 cargo test --release -- --ignored
    /// build_time --nocapture`. Two builds with the same digest made the same graph, neighbour list for neighbour list.
    #[test]
    #[ignore]
    fn build_time() {
        let path = std::env::var("ANNEX_PROF_DATA").expect("ANNEX_PROF_DATA");
        let dim: usize = std::env::var("ANNEX_PROF_DIM").map_or(128, |v| v.parse().unwrap());
        let bytes = std::fs::read(path).unwrap();
        let data: Vec<f32> =
            bytes.as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes(*c)).collect();
        let n = data.len() / dim;
        let metric = if std::env::var("ANNEX_PROF_METRIC").is_ok_and(|v| v == "l2") {
            Metric::L2
        } else {
            Metric::Cosine
        };
        let (m, efc) = (16usize, 200usize);
        let mut g = Graph::new(dim, metric, m, 2 * m, efc);
        let ml = 1.0 / (m as f64).ln();
        let mut s = 0x9E37_79B9_7F4A_7C15u64;
        let levels: Vec<usize> = (0..n)
            .map(|_| {
                s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                let u = (((s >> 11) as f64) / (1u64 << 53) as f64).max(1e-12);
                (-u.ln() * ml) as usize
            })
            .collect();
        let env = |name: &str, default: usize| {
            std::env::var(name).map_or(default, |v| v.parse().expect(name))
        };
        let t = std::time::Instant::now();
        if let Ok(threads) = std::env::var("ANNEX_PROF_THREADS") {
            let keys: Vec<u32> = (0..n as u32).collect();
            let plan = BatchPlan {
                share: env("ANNEX_PROF_SHARE", BatchPlan::default().share),
                max: env("ANNEX_PROF_MAX", BatchPlan::default().max),
            };
            g.add_batch(&data, &keys, &levels, threads.parse().unwrap(), plan).unwrap();
        } else {
            for (key, &level) in levels.iter().enumerate() {
                g.add(&data, key as u32, level).unwrap();
            }
        }
        let secs = t.elapsed().as_secs_f64();
        let mut h = 0xcbf2_9ce4_8422_2325u64;
        let mut mix = |v: u64| {
            for b in v.to_le_bytes() {
                h ^= u64::from(b);
                h = h.wrapping_mul(0x0100_0000_01b3);
            }
        };
        mix(g.entry_point().map_or(u64::MAX, u64::from));
        mix(g.max_level() as u64);
        for lv in 0..=g.max_level().max(0) as usize {
            for key in 0..n as u32 {
                let nbs = g.neighbors(key, lv);
                mix(nbs.len() as u64);
                for nb in nbs {
                    mix(u64::from(nb));
                }
            }
        }
        println!(
            "BUILD {n}x{dim} {secs:.3} s  graph digest {h:016x}  distance_calls {}",
            g.distance_calls()
        );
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
        let metric = if std::env::var("ANNEX_PROF_METRIC").is_ok_and(|v| v == "l2") {
            Metric::L2
        } else {
            Metric::Cosine
        };
        let mut g = Graph::new(dim, metric, m, 2 * m, efc);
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

    /// Entry point, levels and every neighbour list, folded into one number.
    fn digest(g: &Graph, n: usize) -> u64 {
        let mut h = 0xcbf2_9ce4_8422_2325u64;
        let mut mix = |v: u64| {
            for b in v.to_le_bytes() {
                h ^= u64::from(b);
                h = h.wrapping_mul(0x0100_0000_01b3);
            }
        };
        mix(g.entry_point().map_or(u64::MAX, u64::from));
        mix(g.max_level() as u64);
        for lv in 0..=g.max_level().max(0) as usize {
            for key in 0..n as u32 {
                let nbs = g.neighbors(key, lv);
                mix(nbs.len() as u64);
                for nb in nbs {
                    mix(u64::from(nb));
                }
            }
        }
        h
    }

    fn levels_for(n: usize) -> Vec<usize> {
        (0..n as u32).map(level_for).collect()
    }

    fn sequential(data: &[f32], dim: usize, n: usize) -> Graph {
        let mut g = Graph::new(dim, Metric::L2, 8, 16, 40);
        for (key, level) in levels_for(n).into_iter().enumerate() {
            g.add(data, key as u32, level).unwrap();
        }
        g
    }

    fn batched(data: &[f32], dim: usize, n: usize, threads: usize, plan: BatchPlan) -> Graph {
        let mut g = Graph::new(dim, Metric::L2, 8, 16, 40);
        let keys: Vec<u32> = (0..n as u32).collect();
        g.add_batch(data, &keys, &levels_for(n), threads, plan).unwrap();
        g
    }

    #[test]
    fn a_batch_of_one_point_is_add() {
        // the batch machinery (plan, own links, links back, entry point) on one point at a time must make the very graph
        // `add` makes: neighbour list for neighbour list, and the same distance count
        let (n, dim) = (700, 12);
        let data = matrix(n, dim, 11);
        let want = sequential(&data, dim, n);
        let mut g = Graph::new(dim, Metric::L2, 8, 16, 40);
        let levels = levels_for(n);
        g.add(&data, 0, levels[0]).unwrap();
        let mut scratch = vec![Visits::new()];
        for (key, &level) in levels.iter().enumerate().skip(1) {
            g.commit_batch(&data, &[key as u32], &[level], &mut scratch);
        }
        assert_eq!(digest(&g, n), digest(&want, n));
        assert_eq!(g.distance_calls(), want.distance_calls());
        // and a plan whose batches are all one point goes through `add`
        let g = batched(&data, dim, n, 3, BatchPlan { share: 8, max: 1 });
        assert_eq!(digest(&g, n), digest(&want, n));
    }

    #[test]
    fn the_graph_is_the_same_for_every_number_of_threads() {
        let (n, dim) = (3000, 16);
        let data = matrix(n, dim, 5);
        let plan = BatchPlan::default();
        let one = batched(&data, dim, n, 1, plan);
        for threads in [2, 3, 5, 8, 16] {
            let g = batched(&data, dim, n, threads, plan);
            assert_eq!(digest(&g, n), digest(&one, n), "{threads} threads");
            assert_eq!(g.distance_calls(), one.distance_calls(), "{threads} threads");
        }
        // run to run on one thread count too (threads race for the work; the answer must not depend on who wins)
        for _ in 0..3 {
            assert_eq!(digest(&batched(&data, dim, n, 8, plan), n), digest(&one, n));
        }
    }

    #[test]
    fn a_batch_build_is_as_good_a_graph_as_the_sequential_one() {
        // recall at the same beam width, against the exact answer, on the same rows and the same queries
        let (n, dim) = (4000, 16);
        let data = matrix(n, dim, 21);
        let seq = sequential(&data, dim, n);
        let bat = batched(&data, dim, n, 4, BatchPlan::default());
        let queries = matrix(100, dim, 22);
        let recall = |g: &mut Graph, ef: usize| -> f64 {
            let mut hit = 0usize;
            for q in queries.chunks_exact(dim) {
                let mut exact: Vec<(f64, u32)> = (0..n as u32)
                    .map(|k| {
                        (
                            canon_distance(
                                q,
                                &data[k as usize * dim..(k as usize + 1) * dim],
                                Metric::L2,
                            ),
                            k,
                        )
                    })
                    .collect();
                exact.sort_by(|a, b| Dist(a.0).cmp(&Dist(b.0)).then(a.1.cmp(&b.1)));
                let truth: HashSet<u32> = exact.iter().take(10).map(|&(_, k)| k).collect();
                let found = g.search(&data, q, 10, ef, &mut Allow::All, false).unwrap();
                hit += found.iter().filter(|(k, _)| truth.contains(k)).count();
            }
            hit as f64 / (queries.len() / dim * 10) as f64
        };
        let (mut seq, mut bat) = (seq, bat);
        for ef in [16, 32, 64] {
            let (a, b) = (recall(&mut seq, ef), recall(&mut bat, ef));
            assert!(b + 0.01 >= a, "ef {ef}: batch {b:.4} against sequential {a:.4}");
        }
    }

    #[test]
    fn a_batch_build_refuses_what_it_cannot_do_and_changes_nothing() {
        let (n, dim) = (100, 8);
        let data = matrix(n, dim, 3);
        let mut g = batched(&data, dim, 50, 2, BatchPlan::default());
        let before = digest(&g, 50);
        // a key already in the graph, a key twice, a key beyond the matrix, keys and levels of different lengths
        for (keys, levels) in [
            (vec![10u32, 60], vec![0usize, 0]),
            (vec![60, 60], vec![0, 0]),
            (vec![60, 1000], vec![0, 0]),
            (vec![60, 61], vec![0]),
        ] {
            assert!(
                g.add_batch(&data, &keys, &levels, 2, BatchPlan::default()).is_err(),
                "{keys:?}"
            );
            assert_eq!(digest(&g, 50), before);
            assert_eq!(g.nodes(), 50);
        }
        g.add_batch(&data, &[], &[], 2, BatchPlan::default()).unwrap();
        assert_eq!(g.nodes(), 50);
        // after a failed call the graph still takes a good one
        let keys: Vec<u32> = (50..100).collect();
        g.add_batch(&data, &keys, &vec![0; 50], 2, BatchPlan::default()).unwrap();
        assert_eq!(g.nodes(), 100);
    }

    #[test]
    fn a_batch_build_on_a_graph_with_deletions_and_purges_keeps_working() {
        let (n, dim) = (600, 8);
        let data = matrix(n, dim, 9);
        let mut g = batched(&data, dim, 300, 3, BatchPlan::default());
        for key in (0..300u32).step_by(7) {
            g.remove(key).unwrap();
        }
        for key in (3..300u32).step_by(31) {
            g.purge(&data, key).unwrap();
        }
        let keys: Vec<u32> = (300..600).collect();
        g.add_batch(&data, &keys, &vec![0; 300], 3, BatchPlan::default()).unwrap();
        // a search for a stored row still finds it, whichever half it is in
        let found =
            g.search(&data, &data[450 * dim..451 * dim], 1, 64, &mut Allow::All, false).unwrap();
        assert_eq!(found[0].0, 450);
        // a key whose node was purged can be added again
        g.add_batch(&data, &[3], &[0], 2, BatchPlan::default()).unwrap();
        assert!(g.contains(3));
    }

    #[test]
    fn degrees_respect_the_caps_and_links_stay_inside_the_layer() {
        let (g, _) = build(300, 12);
        assert_layers_sound(&g);
    }

    #[test]
    fn an_overwrite_on_a_lower_level_leaves_no_link_to_the_levels_it_left() {
        // Every node of level 1 and above but the entry comes back on level 0. An overwrite once dropped only the links
        // back from the node's own neighbours, so nodes that had chosen it kept pointing at it on levels it no longer had;
        // a later insert then wrote a list for it there.
        let (n, dim) = (400, 8);
        let data = matrix(n, dim, 13);
        let mut g = Graph::new(dim, Metric::L2, 8, 16, 40);
        for key in 0..200u32 {
            g.add(&data, key, level_for(key)).unwrap();
        }
        let entry = g.entry_point().unwrap();
        for key in (0..200u32).filter(|&k| level_for(k) > 0 && k != entry) {
            g.add(&data, key, 0).unwrap();
            assert_layers_sound(&g);
        }
        let keys: Vec<u32> = (200..400).collect();
        g.add_batch(&data, &keys, &levels_for(400)[200..], 2, BatchPlan::default()).unwrap();
        assert_layers_sound(&g);
        for key in (0..200u32).step_by(9) {
            g.purge(&data, key).unwrap();
            assert_layers_sound(&g);
        }
    }

    /// Every list within its cap, on a level its node has, with no self link, no link twice and no link to a node not on
    /// that level; the layer-0 tree whole; and every row carried by the one node that holds its bytes.
    fn assert_layers_sound(g: &Graph) {
        for lv in 0..g.links.len() {
            for (k, list) in g.links[lv].iter().enumerate() {
                if g.levels[k] < lv as i32 {
                    assert!(list.is_empty());
                    continue;
                }
                let tree = |&&n: &&u32| g.parent[k] == n || g.parent[n as usize] == k as u32;
                let kept = list.iter().filter(tree).count();
                assert!(kept <= g.m + 1, "{k} has {kept} tree links");
                let cap = if lv == 0 { g.m_max0 + kept } else { g.m };
                assert!(list.len() <= cap, "degree {} over cap {cap} at level {lv}", list.len());
                assert_eq!(list.iter().collect::<HashSet<_>>().len(), list.len(), "a link twice");
                assert!(!list.contains(&(k as u32)), "self link");
                for &n in list {
                    assert!(g.levels[n as usize] >= lv as i32, "link leaves the layer");
                }
            }
        }
        let nodes: Vec<u32> =
            (0..g.levels.len() as u32).filter(|&k| g.levels[k as usize] >= 0).collect();
        assert_eq!(nodes.len(), g.live);
        for k in 0..g.levels.len() as u32 {
            assert_eq!(g.parent[k as usize] == NO_NODE, !nodes.contains(&k), "{k} in the tree");
        }
        for &k in &nodes {
            let (mut at, mut steps) = (k, 0);
            while g.parent[at as usize] != ROOT {
                let up = g.parent[at as usize];
                assert!(
                    g.links[0][at as usize].contains(&up) && g.links[0][up as usize].contains(&at)
                );
                at = up;
                steps += 1;
                assert!(steps < nodes.len(), "a circle");
            }
        }
        let roots = nodes.iter().filter(|&&k| g.parent[k as usize] == ROOT).count();
        assert_eq!(roots, usize::from(!nodes.is_empty()), "one tree");
        let mut copies = 0;
        for (row, &group) in g.shared.of.iter().enumerate().filter(|(_, &group)| group != NONE) {
            let group = &g.shared.groups[group as usize];
            assert!(group.rows.len() > 1 && group.rows.is_sorted());
            assert!(group.rows.contains(&(row as u32)) && group.rows.contains(&group.node));
            assert!(g.levels[group.node as usize] >= 0);
            copies += usize::from(group.node != row as u32);
        }
        assert_eq!(copies, g.shared.copies);
        let mut hashed: Vec<u32> = Vec::new();
        for &first in g.by_print.values() {
            let mut at = first;
            while at != NONE {
                hashed.push(at);
                at = g.next_print[at as usize];
            }
        }
        hashed.sort_unstable();
        assert_eq!(hashed, nodes, "a hash for every node and for nothing else");
    }

    /// Random writes at a small `m`, where pruning cuts nodes off most readily: `rows` distinct vectors over `n` keys.
    fn churn(
        seed: u64,
        m: usize,
        metric: Metric,
        rows: usize,
        threads: usize,
    ) -> (Graph, Vec<f32>) {
        let (n, dim) = (60usize, 3usize);
        let pool = matrix(rows, dim, seed + 1);
        let mut data = vec![0.0f32; n * dim];
        let mut s = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
        let mut draw = |below: usize| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            (s >> 11) as usize % below
        };
        let mut g = Graph::new(dim, metric, m, 2 * m, 12);
        for _ in 0..90 {
            let key = draw(n) as u32;
            let mut write = |key: u32, from: usize| {
                let at = key as usize * dim;
                data[at..at + dim].copy_from_slice(&pool[from * dim..(from + 1) * dim]);
            };
            match draw(5) {
                0 | 1 => {
                    write(key, draw(rows));
                    g.add(&data, key, level_for(draw(16) as u32)).unwrap();
                }
                2 => {
                    let free: Vec<u32> =
                        (0..n as u32).filter(|&k| !g.contains(k)).take(20).collect();
                    free.iter().for_each(|&k| write(k, draw(rows)));
                    let levels: Vec<usize> =
                        free.iter().map(|_| level_for(draw(16) as u32)).collect();
                    let plan = BatchPlan { share: 2, max: 8 };
                    g.add_batch(&data, &free, &levels, threads, plan).unwrap();
                }
                3 if g.contains(key) => g.remove(key).unwrap(),
                _ if g.contains(key) => {
                    g.purge(&data, key).unwrap();
                    data[key as usize * dim..(key as usize + 1) * dim].fill(0.0);
                }
                _ => (),
            }
            assert_layers_sound(&g);
            let live: Vec<u32> =
                (0..n as u32).filter(|&k| g.contains(k) && !g.deleted[k as usize]).collect();
            assert_eq!(live.len(), g.size());
            let mut found: Vec<u32> = g
                .search(&data, &pool[..dim], n, n, &mut Allow::All, false)
                .unwrap()
                .iter()
                .map(|x| x.0)
                .collect();
            found.sort_unstable();
            assert_eq!(found, live, "seed {seed} m {m}: a walk of full width finds every row");
        }
        (g, data)
    }

    #[test]
    fn every_row_stays_within_reach_whatever_is_written() {
        for seed in 0..60 {
            let metric = [Metric::L2, Metric::Cosine, Metric::Dot][seed as usize % 3];
            // from nearly all distinct to nearly all equal
            let rows = [1000, 12, 2][seed as usize / 3 % 3];
            let (mut g, data) = churn(seed, 2 + seed as usize % 4, metric, rows, 1);
            let (other, _) = churn(seed, 2 + seed as usize % 4, metric, rows, 5);
            assert_eq!(digest(&g, 60), digest(&other, 60), "one thread and five");
            assert_eq!(g.parent, other.parent);
            for key in 0..60 {
                if g.contains(key) {
                    g.purge(&data, key).unwrap();
                    assert_layers_sound(&g);
                }
            }
            assert_eq!((g.nodes(), g.size(), g.entry_point()), (0, 0, None));
            assert!(g.by_print.is_empty() && g.print.iter().all(|&p| p == 0));
        }
    }

    fn saved(d: &Dump) -> Saved<'_> {
        Saved {
            carrier: &d.carrier,
            level: &d.level,
            parent: &d.parent,
            degree: &d.degree,
            links: &d.links,
            entry: d.entry,
        }
    }

    #[test]
    fn a_saved_graph_loads_whole_with_any_of_its_rows_gone() {
        for seed in 0..60u64 {
            let metric = [Metric::L2, Metric::Cosine, Metric::Dot][seed as usize % 3];
            let rows = [1000, 12, 2][seed as usize / 3 % 3];
            let m = 2 + seed as usize % 4;
            let (g, data) = churn(seed, m, metric, rows, 1);
            let Some(dump) = g.dump(60) else { continue };
            for share in [0, 3, 9] {
                let gone: Vec<bool> = (0..60u32)
                    .map(|k| !g.contains(k) || (u64::from(k) * 7 + seed) % 10 < share)
                    .collect();
                let rows: Vec<f32> = (0..60)
                    .filter(|&k| !gone[k])
                    .flat_map(|k| data[k * 3..k * 3 + 3].to_vec())
                    .collect();
                let load = |threads| {
                    let mut h = Graph::new(3, metric, m, 2 * m, 12);
                    let done = h.load(&rows, &saved(&dump), &gone, threads);
                    (h, done)
                };
                let (h, done) = load(1);
                if rows.is_empty() {
                    assert!(done.is_err() && h.entry_point().is_none());
                    continue;
                }
                done.unwrap();
                assert_layers_sound(&h);
                let n = rows.len() / 3;
                assert_eq!((h.size(), h.deleted_count()), (n, 0));
                assert_eq!(digest(&h, n), digest(&load(4).0, n), "one thread and four");
            }
        }
    }

    #[test]
    fn a_saved_graph_that_is_wrong_is_refused_and_changes_nothing() {
        let (g, data) = build(80, 4);
        let good = g.dump(80).unwrap();
        let (stay, root) = ([false; 80], good.parent.iter().position(|&p| p == ROOT).unwrap());
        let refused = |change: &dyn Fn(&mut Dump), why: &str| {
            let mut bad = g.dump(80).unwrap();
            change(&mut bad);
            let mut h = Graph::new(4, Metric::L2, 8, 16, 40);
            let err = h.load(&data, &saved(&bad), &stay, 1).unwrap_err().to_string();
            assert!(err.contains(why), "{err}");
            assert_eq!((h.nodes(), h.entry_point(), h.links.len()), (0, None, 0));
        };
        let kid = good.parent.iter().position(|&p| p == root as u32).unwrap();
        refused(&|d| d.parent[root] = kid as u32, "not one root");
        refused(&|d| d.parent[kid] = ROOT, "not one root");
        refused(&|d| d.parent[kid] = 80, "a parent that is no row");
        refused(&|d| d.links[0] = u32::MAX, "leaves its level");
        refused(&|d| d.links[1] = d.links[0], "a link twice");
        refused(&|d| d.degree[0] = u32::MAX, "over its cap");
        refused(&|d| d.level[3] = i32::MAX, "a level out of range");
        refused(&|d| d.level[3] = -5, "a level out of range");
        refused(&|d| d.carrier[3] = 4, "does not carry itself");
        refused(&|d| d.entry = 80, "a wrong entry point");
        refused(&|d| drop(d.links.split_off(9)), "a wrong number of links");
        refused(&|d| d.degree.push(0), "a wrong number of lists");
        refused(&|d| drop(d.parent.split_off(9)), "columns of unequal length");
        let mut h = Graph::new(4, Metric::L2, 8, 16, 40);
        let short = h.load(&data[..40], &saved(&good), &stay, 1);
        assert_eq!(short, Err(GraphError::RowOutOfBounds { key: 79, rows: 10 }));
        h.load(&data, &saved(&good), &stay, 1).unwrap();
        assert_eq!(digest(&h, 80), digest(&g, 80));
        assert!(h.load(&data, &saved(&good), &stay, 1).is_err(), "only into an empty graph");
    }

    #[test]
    fn copies_of_one_vector_share_a_node_and_do_not_hide_what_is_near_them() {
        let (n, dim) = (1200usize, 8usize);
        let mut data = matrix(n, dim, 17);
        let clump: Vec<f32> = data[..dim].to_vec();
        for key in 200..1000 {
            data[key * dim..(key + 1) * dim].copy_from_slice(&clump);
        }
        let mut g = Graph::new(dim, Metric::L2, 8, 16, 40);
        let keys: Vec<u32> = (0..n as u32).collect();
        g.add_batch(&data, &keys, &levels_for(n), 3, BatchPlan::default()).unwrap();
        assert_layers_sound(&g);
        assert_eq!((g.nodes(), g.copies(), g.size()), (n - 800, 800, n));
        // every copy visible: the lowest keys, as an exact scan orders equal distances
        let found = g.search(&data, &clump, 5, 32, &mut Allow::All, false).unwrap();
        assert_eq!(found.iter().map(|x| x.0).collect::<Vec<_>>(), [0, 200, 201, 202, 203]);
        // none of them visible: a full answer all the same, at the default width
        let mask: Vec<bool> = (0..n).map(|k| (1..200).contains(&k) || k >= 1000).collect();
        let near = g.search(&data, &clump, 10, 64, &mut Allow::Mask(&mask), false).unwrap();
        assert_eq!(near.len(), 10);
        assert!(near.iter().all(|x| mask[x.0 as usize]));
        // the row that named the node goes: a copy names it, and no distance is computed
        let before = g.distance_calls();
        g.purge(&data, 0).unwrap();
        assert_eq!(g.distance_calls(), before);
        assert_eq!(g.node_of(700), Ok(200));
        assert_layers_sound(&g);
        for key in 200..1000 {
            g.purge(&data, key).unwrap();
        }
        assert_layers_sound(&g);
        assert_eq!((g.nodes(), g.copies()), (n - 801, 0));
    }

    #[test]
    fn search_with_a_wide_beam_finds_the_exact_nearest_neighbours() {
        let (g, data) = build(400, 12);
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
        let (g, data) = build(300, 8);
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
        let (g, data) = build(50, 8);
        let short = &data[..40 * 8];
        assert!(matches!(
            g.search(short, &data[..8], 3, 20, &mut Allow::All, false),
            Err(GraphError::RowOutOfBounds { .. })
        ));
    }

    /// A search's results as bits, so that equal means the same keys in the same order with the same `f64` scores.
    fn bits(found: &[(u32, f64)]) -> Vec<(u32, u64)> {
        found.iter().map(|&(k, d)| (k, d.to_bits())).collect()
    }

    #[test]
    fn searches_on_many_threads_at_once_give_the_sequential_results_and_counts() {
        // the graph is searched through a shared reference from several threads at once
        fn shared<T: Send + Sync>() {}
        shared::<Graph>();
        let (dim, n, nq, threads) = (16, 2000, 64, 8);
        let (mut g, data) = build(n, dim);
        g.remove(17).unwrap();
        g.purge(&data, 33).unwrap();
        let queries = matrix(nq, dim, 99);
        let mask: Vec<bool> = (0..n as u32).map(|k| !k.is_multiple_of(3)).collect();
        let run = |g: &Graph, i: usize| -> Vec<Vec<(u32, u64)>> {
            let q = &queries[i * dim..(i + 1) * dim];
            let mut odd = |k: u32| k % 2 == 1;
            let mut fifth = |k: u32| !k.is_multiple_of(5);
            vec![
                bits(&g.search(&data, q, 10, 50, &mut Allow::All, false).unwrap()),
                bits(&g.search(&data, q, 10, 50, &mut Allow::Mask(&mask), false).unwrap()),
                bits(&g.search(&data, q, 10, 50, &mut Allow::Callback(&mut odd), false).unwrap()),
                bits(&g.search(&data, q, 10, 50, &mut Allow::Callback(&mut fifth), true).unwrap()),
            ]
        };
        let before = g.distance_calls();
        let want: Vec<_> = (0..nq).map(|i| run(&g, i)).collect();
        let per_pass = g.distance_calls() - before;
        assert!(per_pass > 0);
        let g = &g;
        std::thread::scope(|s| {
            let handles: Vec<_> = (0..threads)
                .map(|t| {
                    // each thread starts at a different query, so that different searches overlap
                    s.spawn(move || {
                        (0..nq)
                            .map(|j| (j + 8 * t) % nq)
                            .map(|i| (i, run(g, i)))
                            .collect::<Vec<_>>()
                    })
                })
                .collect();
            for h in handles {
                for (i, got) in h.join().unwrap() {
                    assert_eq!(got, want[i], "query {i}");
                }
            }
        });
        assert_eq!(g.distance_calls() - before, per_pass * (1 + threads as u64));
        let kept = g.search_visits.lock().unwrap().len();
        assert!((1..=threads).contains(&kept), "{kept} sets of marks kept");
    }

    #[test]
    fn marks_lent_to_a_search_on_a_smaller_graph_serve_a_search_on_the_grown_one() {
        let dim = 8;
        let data = matrix(1000, dim, 7);
        let (full, _) = build(1000, dim);
        let mut grown = Graph::new(dim, Metric::L2, 8, 16, 40);
        for key in 0..100u32 {
            grown.add(&data, key, level_for(key)).unwrap();
        }
        let q = &data[3 * dim..4 * dim];
        assert_eq!(grown.search(&data, q, 5, 40, &mut Allow::All, false).unwrap().len(), 5);
        for key in 100..1000u32 {
            grown.add(&data, key, level_for(key)).unwrap();
        }
        for i in 0..50 {
            let q = &data[i * dim..(i + 1) * dim];
            assert_eq!(
                bits(&grown.search(&data, q, 10, 60, &mut Allow::All, false).unwrap()),
                bits(&full.search(&data, q, 10, 60, &mut Allow::All, false).unwrap()),
            );
        }
    }

    #[test]
    fn a_batch_search_is_the_searches_one_by_one_bit_for_bit() {
        let (dim, n, nq) = (16, 1500, 70);
        let (mut g, data) = build(n, dim);
        for key in [3u32, 17, 400, 999] {
            g.remove(key).unwrap();
        }
        g.purge(&data, 33).unwrap();
        g.purge(&data, 0).unwrap();
        let queries = matrix(nq, dim, 5);
        let mask: Vec<bool> = (0..n as u32).map(|k| !k.is_multiple_of(4)).collect();
        for (mask, acorn) in [(None, false), (Some(&mask[..]), false), (Some(&mask[..]), true)] {
            let before = g.distance_calls();
            let want: Vec<_> = (0..nq)
                .map(|i| {
                    let q = &queries[i * dim..(i + 1) * dim];
                    let found = match mask {
                        Some(m) => g.search(&data, q, 10, 40, &mut Allow::Mask(m), acorn),
                        None => g.search(&data, q, 10, 40, &mut Allow::All, acorn),
                    };
                    bits(&found.unwrap())
                })
                .collect();
            let per_pass = g.distance_calls() - before;
            for threads in [1, 3, 0, 500] {
                let before = g.distance_calls();
                let got = g.search_batch(&data, &queries, 10, 40, mask, acorn, threads).unwrap();
                let got: Vec<_> = got.iter().map(|r| bits(r)).collect();
                assert_eq!(got, want, "mask {} acorn {acorn} threads {threads}", mask.is_some());
                assert_eq!(g.distance_calls() - before, per_pass, "threads {threads}");
            }
        }
    }

    #[test]
    fn a_batch_search_checks_its_shapes_before_it_starts() {
        let (g, data) = build(50, 8);
        assert_eq!(g.search_batch(&data, &[], 3, 20, None, false, 0), Ok(Vec::new()));
        assert!(matches!(
            g.search_batch(&data, &data[..12], 3, 20, None, false, 0),
            Err(GraphError::Shape(_))
        ));
        assert!(matches!(
            g.search_batch(&data[..40 * 8], &data[..16], 3, 20, None, false, 0),
            Err(GraphError::RowOutOfBounds { .. })
        ));
        let empty = Graph::new(8, Metric::L2, 8, 16, 40);
        assert_eq!(
            empty.search_batch(&data, &data[..16], 3, 20, None, false, 2),
            Ok(vec![Vec::new(), Vec::new()])
        );
    }

    #[test]
    fn a_parallel_map_keeps_the_order_and_reports_a_panic_after_joining_every_thread() {
        for workers in [1, 2, 7, 64] {
            let got = try_parallel(1000, workers, |i| i * 3).unwrap();
            assert_eq!(got, (0..1000).map(|i| i * 3).collect::<Vec<_>>(), "{workers} workers");
            let done = AtomicUsize::new(0);
            let err = try_parallel(1000, workers, |i| {
                if i == 637 {
                    panic!("query {i} went wrong");
                }
                done.fetch_add(1, atomic::Ordering::Relaxed);
            })
            .unwrap_err();
            assert_eq!(err, "query 637 went wrong", "{workers} workers");
        }
        assert_eq!(try_parallel(0, 8, |i| i), Ok(Vec::new()));
    }
}
