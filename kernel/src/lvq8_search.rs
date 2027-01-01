//! S5 prototype: the layer-0 beam search with the lossless skip (feature `s5`, a child module of `graph` so that it
//! can use the graph's private pieces without widening them).
//!
//! [`search_layer_core_lvq8`] is [`super::search_layer_core`] with one change. When an expansion starts with the result
//! set full (`ef` results, `worst` their largest distance), each unvisited neighbour whose 8-bit lower bound already
//! proves `canonical distance >= worst` is dropped before the distances are gathered. The original loop would have
//! computed that distance and rejected the neighbour (`results.len() >= ef && dd >= worst`) without touching any state:
//! once the set is full it stays full, and `worst` never grows during the expansion, so a neighbour that is `>= worst`
//! at the start is `>=` the worst of the moment it is looked at. Dropping it is a no-op on the heaps, on the filter
//! callback (never called for a rejected neighbour) and on the visited marks (set before), so the walk, the order of
//! the heaps and the returned `(distance, key)` list are the same bits. While the set is not full nothing is skipped.
//!
//! `distance_calls` still counts every neighbour evaluation the algorithm makes, skipped or not: it is the
//! algorithm's count (`annex.index.hnsw` adds `len(keys)` per expansion, and the Python/Rust differential tests compare
//! it), not a count of floating-point work. The skipped evaluations are reported separately in [`SkipStats`].

use std::cmp::Reverse;
use std::collections::BinaryHeap;

use super::{greedy_descend_core, Allow, Carried, Dist, Graph, GraphError, Rows, Visits, KEYS_OK};
use crate::core::canon_gather;
use crate::lvq8::{Lvq8, QueryPrep, SkipStats};

/// Beam search on one layer with the lossless skip (see the module documentation). Same arguments and same result as
/// [`super::search_layer_core`], plus the 8-bit copy, the prepared query and the counters. (The search mode of
/// [`search_layer_core_lvq8_with`], under the name the core-level tests use; `Graph::search_lvq8` calls that directly.)
#[cfg(test)]
#[allow(clippy::too_many_arguments)]
pub(super) fn search_layer_core_lvq8(
    rows: Rows<'_>,
    lvq: &Lvq8,
    prep: &QueryPrep,
    layer: &[Vec<u32>],
    carried: Carried<'_>,
    visits: &mut Visits,
    calls: &mut u64,
    stats: &mut SkipStats,
    q: &[f32],
    entries: &[(f64, u32)],
    ef: usize,
    allow: &mut Allow<'_>,
    skip_deleted: bool,
) -> Vec<(f64, u32)> {
    search_layer_core_lvq8_with::<SKIP>(
        rows,
        lvq,
        prep,
        layer,
        carried,
        visits,
        calls,
        stats,
        q,
        entries,
        ef,
        allow,
        skip_deleted,
    )
}

/// Modes of [`search_layer_core_lvq8_with`]; every mode returns the same results. `SKIP` is the search: prefetch the
/// codes of all fresh neighbours, then decide every skip and compact the list without a branch.
const SKIP: u8 = 0;
/// The first version (benchmark only): no prefetch, `retain` (a data-dependent branch per neighbour).
#[cfg(test)]
const SKIP_NAIVE: u8 = 1;
/// Benchmark only: compute and count the bound as `SKIP` does, then gather every distance anyway.
#[cfg(test)]
const BOUND_ONLY: u8 = 2;

/// The search with the skip in one of the modes above.
#[allow(clippy::too_many_arguments)]
fn search_layer_core_lvq8_with<const MODE: u8>(
    rows: Rows<'_>,
    lvq: &Lvq8,
    prep: &QueryPrep,
    layer: &[Vec<u32>],
    carried: Carried<'_>,
    visits: &mut Visits,
    calls: &mut u64,
    stats: &mut SkipStats,
    q: &[f32],
    entries: &[(f64, u32)],
    ef: usize,
    allow: &mut Allow<'_>,
    skip_deleted: bool,
) -> Vec<(f64, u32)> {
    let gen = visits.begin(layer.len());
    let (data, dim, metric) = (rows.data, rows.dim, rows.metric);
    let visit = &mut visits.mark;
    let acceptable = |k: u32, allow: &mut Allow<'_>| carried.ok(k, allow, skip_deleted);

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

    while let Some(Reverse((Dist(dist), node))) = candidates.pop() {
        if !results.is_empty() && results.len() >= ef && dist > results.peek().unwrap().0 .0 {
            break;
        }
        {
            let nbs = &layer[node as usize];
            if nbs.is_empty() {
                continue;
            }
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
        #[cfg(target_arch = "aarch64")]
        if let Some(&Reverse((_, next))) = candidates.peek() {
            let list = &layer[next as usize];
            crate::lvq8::prefetch_line(list.as_ptr());
        }
        #[cfg(target_arch = "x86_64")]
        if let Some(&Reverse((_, next))) = candidates.peek() {
            use std::arch::x86_64::{_mm_prefetch, _MM_HINT_T0};
            let list = &layer[next as usize];
            // SAFETY: a prefetch is a hint and never faults.
            unsafe { _mm_prefetch::<_MM_HINT_T0>(list.as_ptr().cast::<i8>()) };
        }
        // The algorithm evaluates every fresh neighbour; the count is the algorithm's, skipped or not.
        *calls += fresh.len() as u64;
        stats.evaluations += fresh.len() as u64;
        // The skip: only with the result set full at the start of the expansion (then it stays full, and its worst
        // distance only falls). `!is_empty()` keeps `ef == 0` out (its worst would be +inf).
        if !results.is_empty() && results.len() >= ef {
            let thr = prep.threshold(results.peek().unwrap().0 .0);
            let before = fresh.len();
            if MODE == 1 {
                // SKIP_NAIVE (written as a literal: that constant exists only in tests)
                fresh.retain(|&n| !lvq.skip(prep, n, &thr));
                stats.skipped += (before - fresh.len()) as u64;
            } else {
                for &n in &fresh {
                    lvq.prefetch(n);
                }
                if MODE == SKIP {
                    let mut len = 0;
                    for i in 0..before {
                        let n = fresh[i];
                        let skip = lvq.skip(prep, n, &thr);
                        fresh[len] = n;
                        len += usize::from(!skip);
                    }
                    fresh.truncate(len);
                    stats.skipped += (before - len) as u64;
                } else {
                    // BOUND_ONLY: decide and count, keep every neighbour.
                    let mut skipped = 0u64;
                    for &n in &fresh {
                        skipped += u64::from(lvq.skip(prep, n, &thr));
                    }
                    stats.skipped += skipped;
                }
            }
            if fresh.is_empty() {
                continue;
            }
        } else {
            stats.not_full += fresh.len() as u64;
        }
        dists.resize(fresh.len(), 0.0);
        canon_gather(data, dim, &fresh, q, metric, &mut dists).expect(KEYS_OK);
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

impl Graph {
    /// [`Graph::search`] (traversal mode, not ACORN) with the layer-0 lossless skip. Returns the same list, bit for bit,
    /// and adds the same count to `distance_calls`; `stats` receives the layer-0 counters. `lvq` must be the code of
    /// `data` for this graph's metric and dimension.
    #[allow(clippy::too_many_arguments)]
    pub fn search_lvq8(
        &self,
        data: &[f32],
        lvq: &Lvq8,
        q: &[f32],
        k: usize,
        ef: usize,
        allow: &mut Allow<'_>,
        stats: &mut SkipStats,
    ) -> Result<Vec<(u32, f64)>, GraphError> {
        self.search_lvq8_with::<SKIP>(data, lvq, q, k, ef, allow, stats)
    }

    /// [`Graph::search_lvq8`] in another mode of the layer-0 core (benchmark breakdown and tests only).
    #[cfg(test)]
    #[allow(clippy::too_many_arguments)]
    fn search_lvq8_mode<const MODE: u8>(
        &self,
        data: &[f32],
        lvq: &Lvq8,
        q: &[f32],
        k: usize,
        ef: usize,
        allow: &mut Allow<'_>,
        stats: &mut SkipStats,
    ) -> Result<Vec<(u32, f64)>, GraphError> {
        self.search_lvq8_with::<MODE>(data, lvq, q, k, ef, allow, stats)
    }

    #[allow(clippy::too_many_arguments)]
    fn search_lvq8_with<const MODE: u8>(
        &self,
        data: &[f32],
        lvq: &Lvq8,
        q: &[f32],
        k: usize,
        ef: usize,
        allow: &mut Allow<'_>,
        stats: &mut SkipStats,
    ) -> Result<Vec<(u32, f64)>, GraphError> {
        self.check(data, None)?;
        if q.len() != self.dim {
            return Err(GraphError::Shape(format!(
                "query has {} values, the graph has {} dimensions",
                q.len(),
                self.dim
            )));
        }
        if lvq.dim() != self.dim || lvq.metric() != self.metric || lvq.rows() < self.high {
            return Err(GraphError::Shape("the 8-bit copy does not match the graph".into()));
        }
        let Some(first_ep) = self.entry else {
            return Ok(Vec::new());
        };
        if k == 0 {
            return Ok(Vec::new());
        }
        let ef = ef.max(k);
        let rows = self.rows(data);
        let mut calls = 0u64;
        let mut ep = first_ep;
        let mut ep_dist = rows.start_dist(q, ep);
        let mut lv = self.max_level;
        while lv > 0 {
            (ep, ep_dist) =
                greedy_descend_core(rows, &self.links[lv as usize], &mut calls, q, ep, ep_dist);
            lv -= 1;
        }
        let prep = QueryPrep::new(q, self.metric);
        let mut visits = self.lend_visits();
        let found = search_layer_core_lvq8_with::<MODE>(
            rows,
            lvq,
            &prep,
            &self.links[0],
            self.carried(),
            &mut visits,
            &mut calls,
            stats,
            q,
            &[(ep_dist, ep)],
            ef,
            allow,
            true,
        );
        self.take_back(visits);
        self.distance_calls.fetch_add(calls, std::sync::atomic::Ordering::Relaxed);
        Ok(self.carried().rows_near(found, k, allow))
    }
}

#[cfg(test)]
mod tests {
    use super::super::{search_layer_core, Shared};
    use super::*;
    use crate::core::Metric;

    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }
        fn unit(&mut self) -> f64 {
            (self.next() >> 11) as f64 / (1u64 << 53) as f64 * 2.0 - 1.0
        }
        fn below(&mut self, n: u64) -> u64 {
            self.next() % n
        }
    }

    fn bits(v: &[(f64, u32)]) -> Vec<(u64, u32)> {
        v.iter().map(|&(d, k)| (d.to_bits(), k)).collect()
    }

    /// Found by the independent review. L2, d = 1, q = [-7], rows [6, -8, NaN, -5] (distances 169, 1, NaN, 4). The plain
    /// search returns [(4.0, 3)]. Before the matrix-wide switch the skipping search returned [(NaN, 2)]: the NaN row was
    /// pushed, the pop removed the finite maximum, `worst` became NaN, and key 3, rightly dropped against worst 1.0,
    /// then passed `dd >= NaN == false`.
    type Hits = Vec<(f64, u32)>;

    /// Both searches over `data` (one value per row), layer 0 node 1 -> [2, 2, 3, 0], entry (1.0, key 1), ef = 1.
    fn nan_case(data: &[f32], metric: Metric, q: &[f32]) -> (Hits, Hits, bool) {
        let layer: Vec<Vec<u32>> = vec![vec![], vec![2, 2, 3, 0], vec![], vec![2]];
        let deleted = vec![false; 4];
        let entries = [(1.0f64, 1u32)];
        let rows = Rows { data, dim: 1, metric, pq: None, coded: None };
        let lvq = Lvq8::build(data, 1, metric);
        let prep = QueryPrep::new(q, metric);
        let (mut va, mut vb) = (Visits::new(), Visits::new());
        let (mut ca, mut cb) = (0u64, 0u64);
        let mut st = SkipStats::default();
        let a = search_layer_core(
            rows,
            &layer,
            Carried { deleted: &deleted, shared: &Shared::default() },
            &mut va,
            &mut ca,
            q,
            &entries,
            1,
            &mut Allow::All,
            true,
        );
        let b = search_layer_core_lvq8(
            rows,
            &lvq,
            &prep,
            &layer,
            Carried { deleted: &deleted, shared: &Shared::default() },
            &mut vb,
            &mut cb,
            &mut st,
            q,
            &entries,
            1,
            &mut Allow::All,
            true,
        );
        assert_eq!(ca, cb, "distance_calls differ");
        (a, b, lvq.all_finite())
    }

    #[test]
    fn a_nan_row_anywhere_switches_the_skip_off_for_the_whole_matrix() {
        let (a, b, finite) = nan_case(&[6.0, -8.0, f32::NAN, -5.0], Metric::L2, &[-7.0]);
        assert!(!finite);
        assert_eq!(bits(&a), bits(&b), "a NaN row changed the result of the skipping search");
        // the same rows without the NaN: the matrix is finite and the skip is allowed to act
        let (a, b, finite) = nan_case(&[6.0, -8.0, 3.0, -5.0], Metric::L2, &[-7.0]);
        assert!(finite);
        assert_eq!(bits(&a), bits(&b));
    }

    /// An infinity alone reaches NaN in the cosine and dot products (inf * 0), so it needs the same switch. The cases
    /// are small random graphs over d = 1..2 with small integer values; with the switch removed this loop diverges
    /// (the review found about 74 divergences per 200,000 cases).
    #[test]
    fn an_infinite_row_switches_the_skip_off_for_cosine_and_dot() {
        let mut rng = Rng(0x1AF1_5EED_u64);
        let mut compared = 0u64;
        for _ in 0..120_000u32 {
            let dim = 1 + rng.below(2) as usize;
            let n = 4 + rng.below(10) as usize;
            let metric = [Metric::Cosine, Metric::Dot][rng.below(2) as usize];
            let mut data: Vec<f32> =
                (0..n * dim).map(|_| (rng.unit() * 8.0).round() as f32).collect();
            let r = rng.below(n as u64) as usize;
            data[r * dim] = if rng.below(2) == 0 { f32::INFINITY } else { f32::NEG_INFINITY };
            let layer: Vec<Vec<u32>> =
                (0..n).map(|_| (0..4).map(|_| rng.below(n as u64) as u32).collect()).collect();
            let deleted = vec![false; n];
            let q: Vec<f32> = (0..dim).map(|_| (rng.unit() * 8.0).round() as f32).collect();
            let e = rng.below(n as u64) as u32;
            let row = &data[e as usize * dim..(e as usize + 1) * dim];
            let entries = [(crate::core::canon_distance(&q, row, metric), e)];
            let ef = 1 + rng.below(3) as usize;
            let rows = Rows { data: &data, dim, metric, pq: None, coded: None };
            let lvq = Lvq8::build(&data, dim, metric);
            assert!(!lvq.all_finite());
            let prep = QueryPrep::new(&q, metric);
            let (mut va, mut vb) = (Visits::new(), Visits::new());
            let (mut ca, mut cb) = (0u64, 0u64);
            let mut st = SkipStats::default();
            let a = search_layer_core(
                rows,
                &layer,
                Carried { deleted: &deleted, shared: &Shared::default() },
                &mut va,
                &mut ca,
                &q,
                &entries,
                ef,
                &mut Allow::All,
                true,
            );
            let b = search_layer_core_lvq8(
                rows,
                &lvq,
                &prep,
                &layer,
                Carried { deleted: &deleted, shared: &Shared::default() },
                &mut vb,
                &mut cb,
                &mut st,
                &q,
                &entries,
                ef,
                &mut Allow::All,
                true,
            );
            assert_eq!(
                (bits(&a), ca),
                (bits(&b), cb),
                "{metric:?} dim {dim} data {data:?} q {q:?} layer {layer:?}"
            );
            compared += 1;
        }
        assert_eq!(compared, 120_000);
    }

    fn level_for(rng: &mut Rng) -> usize {
        match rng.below(32) {
            0 => 2,
            1..=4 => 1,
            _ => 0,
        }
    }

    /// Clustered rows (a few centres, small spread), normalised for cosine.
    fn clustered(rng: &mut Rng, n: usize, dim: usize, metric: Metric) -> Vec<f32> {
        let centres: Vec<Vec<f64>> =
            (0..8).map(|_| (0..dim).map(|_| rng.unit() * 3.0).collect()).collect();
        let mut out = Vec::with_capacity(n * dim);
        for _ in 0..n {
            let c = &centres[rng.below(8) as usize];
            let mut v: Vec<f64> = c.iter().map(|&x| x + rng.unit() * 0.4).collect();
            if metric == Metric::Cosine {
                let nrm = v.iter().map(|x| x * x).sum::<f64>().sqrt();
                v.iter_mut().for_each(|x| *x /= nrm);
            }
            out.extend(v.into_iter().map(|x| x as f32));
        }
        out
    }

    /// Data that stresses ties and the bound: duplicates, constant rows, last-ulp neighbours, grid rows (eps = 0),
    /// huge dynamic range, one-outlier rows (eps far above the gaps between distances).
    fn awkward(rng: &mut Rng, n: usize, dim: usize) -> Vec<f32> {
        let mut out: Vec<f32> = Vec::with_capacity(n * dim);
        for i in 0..n {
            let kind = rng.below(9);
            let row: Vec<f32> = match kind {
                0 if i > 0 => {
                    let j = rng.below(i as u64) as usize;
                    out[j * dim..(j + 1) * dim].to_vec()
                }
                1 => vec![(rng.below(5) as f32) * 0.5; dim],
                2 if i > 0 => {
                    let j = rng.below(i as u64) as usize;
                    out[j * dim..(j + 1) * dim].iter().map(|v| v.next_up()).collect()
                }
                3 => (0..dim).map(|_| (8_388_608 + rng.below(255)) as f32).collect(),
                4 => (0..dim)
                    .map(|j| {
                        if j == 0 {
                            (rng.unit() * 1e20) as f32
                        } else {
                            (rng.unit() * 1e-20) as f32
                        }
                    })
                    .collect(),
                5 => (0..dim)
                    .map(|j| if j == 0 { 1e4 } else { (rng.unit() * 1e-2) as f32 })
                    .collect(),
                6 => (0..dim).map(|_| ((rng.unit() * 2.0).round() * 0.25) as f32).collect(),
                _ => (0..dim).map(|_| rng.unit() as f32).collect(),
            };
            out.extend(row);
        }
        out
    }

    fn graph_of(data: &[f32], dim: usize, metric: Metric, rng: &mut Rng) -> Graph {
        let n = data.len() / dim;
        let mut g = Graph::new(dim, metric, 6, 12, 32);
        for key in 0..n as u32 {
            g.add(data, key, level_for(rng)).unwrap();
        }
        g
    }

    /// The core functions side by side, from given entry points, with every kind of filter.
    fn compare_cores(
        g: &Graph,
        data: &[f32],
        q: &[f32],
        entries: &[(f64, u32)],
        ef: usize,
        total: &mut SkipStats,
    ) {
        let rows = g.rows(data);
        let lvq = Lvq8::build(data, g.dim, g.metric);
        let prep = QueryPrep::new(q, g.metric);
        let n = data.len() / g.dim;
        let mask: Vec<bool> = (0..n).map(|i| i % 3 != 1).collect();
        for mode in 0..3 {
            for skip_deleted in [true, false] {
                let (mut seen_a, mut seen_b) = (Vec::new(), Vec::new());
                let mut cb_a = |k: u32| {
                    seen_a.push(k);
                    k % 5 != 2
                };
                let mut cb_b = |k: u32| {
                    seen_b.push(k);
                    k % 5 != 2
                };
                let (mut allow_a, mut allow_b) = match mode {
                    0 => (Allow::All, Allow::All),
                    1 => (Allow::Mask(&mask), Allow::Mask(&mask)),
                    _ => (Allow::Callback(&mut cb_a), Allow::Callback(&mut cb_b)),
                };
                let (mut va, mut vb) = (Visits::new(), Visits::new());
                let (mut ca, mut cb) = (0u64, 0u64);
                let mut st = SkipStats::default();
                let a = search_layer_core(
                    rows,
                    &g.links[0],
                    g.carried(),
                    &mut va,
                    &mut ca,
                    q,
                    entries,
                    ef,
                    &mut allow_a,
                    skip_deleted,
                );
                let b = search_layer_core_lvq8(
                    rows,
                    &lvq,
                    &prep,
                    &g.links[0],
                    g.carried(),
                    &mut vb,
                    &mut cb,
                    &mut st,
                    q,
                    entries,
                    ef,
                    &mut allow_b,
                    skip_deleted,
                );
                assert_eq!(bits(&a), bits(&b), "ef {ef} mode {mode} skip_deleted {skip_deleted}");
                assert_eq!(ca, cb, "distance counts differ");
                assert_eq!(seen_a, seen_b, "the filter was consulted differently");
                total.evaluations += st.evaluations;
                total.skipped += st.skipped;
                total.not_full += st.not_full;
            }
        }
    }

    const EFS: [usize; 7] = [1, 2, 5, 10, 32, 64, 128];

    fn differential(metric: Metric, data_kind: u8, seed: u64) -> SkipStats {
        let mut rng = Rng(seed);
        let mut total = SkipStats::default();
        for &(n, dim) in &[(300usize, 1usize), (400, 3), (600, 16), (500, 33), (400, 128)] {
            let data = if data_kind == 0 {
                clustered(&mut rng, n, dim, metric)
            } else {
                awkward(&mut rng, n, dim)
            };
            let mut g = graph_of(&data, dim, metric, &mut rng);
            for key in (0..n as u32).step_by(7) {
                g.remove(key).unwrap();
            }
            let mut queries: Vec<Vec<f32>> = (0..6)
                .map(|_| {
                    let i = rng.below(n as u64) as usize;
                    data[i * dim..(i + 1) * dim].to_vec()
                })
                .collect();
            queries.push((0..dim).map(|_| rng.unit() as f32).collect());
            queries.push(vec![0.0; dim]);
            for q in &queries {
                for &ef in &EFS {
                    // through the public search (descent, sort, truncate, distance_calls)
                    let mut st = SkipStats::default();
                    let before = g.distance_calls();
                    let a = g.search(&data, q, 10, ef, &mut Allow::All, false).unwrap();
                    let mid = g.distance_calls();
                    let lvq = Lvq8::build(&data, dim, metric);
                    let b =
                        g.search_lvq8(&data, &lvq, q, 10, ef, &mut Allow::All, &mut st).unwrap();
                    assert_eq!(mid - before, g.distance_calls() - mid, "distance_calls differ");
                    let ab: Vec<(u32, u64)> = a.iter().map(|&(k, d)| (k, d.to_bits())).collect();
                    let bb: Vec<(u32, u64)> = b.iter().map(|&(k, d)| (k, d.to_bits())).collect();
                    assert_eq!(ab, bb, "dim {dim} ef {ef}");
                    // the benchmark-only modes return the same list and make the same decisions
                    for mode in [SKIP_NAIVE, BOUND_ONLY] {
                        let mut sm = SkipStats::default();
                        let c = if mode == SKIP_NAIVE {
                            g.search_lvq8_mode::<SKIP_NAIVE>(
                                &data,
                                &lvq,
                                q,
                                10,
                                ef,
                                &mut Allow::All,
                                &mut sm,
                            )
                        } else {
                            g.search_lvq8_mode::<BOUND_ONLY>(
                                &data,
                                &lvq,
                                q,
                                10,
                                ef,
                                &mut Allow::All,
                                &mut sm,
                            )
                        }
                        .unwrap();
                        let cb: Vec<(u32, u64)> =
                            c.iter().map(|&(k, d)| (k, d.to_bits())).collect();
                        assert_eq!(ab, cb, "mode {mode} dim {dim} ef {ef}");
                        assert_eq!(sm.skipped, st.skipped, "mode {mode} decided differently");
                    }
                    total.evaluations += st.evaluations;
                    total.skipped += st.skipped;
                    // and the cores directly, from several entry points at once
                    let entries: Vec<(f64, u32)> = (0..3)
                        .map(|_| {
                            let e = rng.below(n as u64) as u32;
                            (
                                crate::core::canon_distance(
                                    q,
                                    &data[e as usize * dim..(e as usize + 1) * dim],
                                    metric,
                                ),
                                e,
                            )
                        })
                        .collect();
                    let mut dedup = entries.clone();
                    dedup.sort_by_key(|e| e.1);
                    dedup.dedup_by_key(|e| e.1);
                    compare_cores(&g, &data, q, &dedup, ef, &mut total);
                }
            }
        }
        total
    }

    #[test]
    fn the_skipping_search_returns_the_same_bits_on_clustered_data() {
        for (i, metric) in [Metric::L2, Metric::Cosine, Metric::Dot].into_iter().enumerate() {
            let st = differential(metric, 0, 0xC1u64 + i as u64);
            // the comparison is only worth something if the skip actually happens
            assert!(
                st.skipped * 10 > st.evaluations,
                "{metric:?}: skipped {} of {}",
                st.skipped,
                st.evaluations
            );
            println!("{metric:?} clustered: {st:?}");
        }
    }

    #[test]
    fn the_skipping_search_returns_the_same_bits_on_awkward_data() {
        for (i, metric) in [Metric::L2, Metric::Cosine, Metric::Dot].into_iter().enumerate() {
            let st = differential(metric, 1, 0xA1u64 + i as u64);
            assert!(st.skipped > 0, "{metric:?}: nothing skipped");
            println!("{metric:?} awkward: {st:?}");
        }
    }

    #[test]
    fn ties_at_exactly_worst_are_rejected_by_both() {
        // Every row at the same distance from the query: after the set fills, each new neighbour ties with worst.
        let dim = 8;
        let n = 200;
        let mut data = Vec::new();
        for i in 0..n {
            let mut row = vec![0.0f32; dim];
            row[i % dim] = if (i / dim) % 2 == 0 { 1.0 } else { -1.0 };
            data.extend(row);
        }
        for metric in [Metric::L2, Metric::Cosine, Metric::Dot] {
            let mut rng = Rng(9);
            let g = graph_of(&data, dim, metric, &mut rng);
            let lvq = Lvq8::build(&data, dim, metric);
            let q = vec![0.0f32; dim];
            for ef in [1, 3, 10, 64] {
                let mut st = SkipStats::default();
                let a = g.search(&data, &q, 10, ef, &mut Allow::All, false).unwrap();
                let b = g.search_lvq8(&data, &lvq, &q, 10, ef, &mut Allow::All, &mut st).unwrap();
                let ab: Vec<(u32, u64)> = a.iter().map(|&(k, d)| (k, d.to_bits())).collect();
                let bb: Vec<(u32, u64)> = b.iter().map(|&(k, d)| (k, d.to_bits())).collect();
                assert_eq!(ab, bb);
            }
        }
    }

    #[test]
    fn the_graphs_own_copy_follows_add_batch_and_purge() {
        use super::super::BatchPlan;
        let (n, dim) = (600usize, 24usize);
        for metric in [Metric::L2, Metric::Cosine, Metric::Dot] {
            let mut rng = Rng(11);
            let mut data = clustered(&mut rng, n, dim, metric);
            let mut g = Graph::new(dim, metric, 8, 16, 60);
            assert!(g.enable_codes(&[]).unwrap());
            for key in 0..200u32 {
                g.add(&data, key, level_for(&mut rng)).unwrap();
            }
            let keys: Vec<u32> = (200..n as u32).collect();
            let levels: Vec<usize> = keys.iter().map(|_| level_for(&mut rng)).collect();
            g.add_batch(&data, &keys, &levels, 2, BatchPlan { share: 4, max: 64 }).unwrap();
            for key in (0..n as u32).step_by(7) {
                g.purge(&data, key).unwrap(); // the caller wipes the row afterwards
                data[key as usize * dim..(key as usize + 1) * dim].fill(0.0);
            }
            assert!(g.purge(&data, 0).is_err()); // no node any more, and its code stays wiped

            let want = Lvq8::build(&data, dim, metric);
            let got = g.codes.as_ref().unwrap();
            assert_eq!(got.rows(), want.rows());
            for key in 0..n as u32 {
                assert_eq!(got.code(key), want.code(key), "code of row {key}");
                assert_eq!(got.params(key), want.params(key), "numbers of row {key}");
            }

            let q = data[dim..2 * dim].to_vec();
            let with = g.search(&data, &q, 10, 64, &mut Allow::All, false).unwrap();
            assert!(g.codes_skipped() > 0, "the graph did not use its copy");
            g.disable_codes();
            let without = g.search(&data, &q, 10, 64, &mut Allow::All, false).unwrap();
            assert_eq!(
                with.iter().map(|&(k, d)| (k, d.to_bits())).collect::<Vec<_>>(),
                without.iter().map(|&(k, d)| (k, d.to_bits())).collect::<Vec<_>>()
            );
        }
    }

    #[test]
    fn a_mismatched_code_is_refused() {
        let mut rng = Rng(3);
        let data = clustered(&mut rng, 50, 4, Metric::L2);
        let g = graph_of(&data, 4, Metric::L2, &mut rng);
        let wrong_metric = Lvq8::build(&data, 4, Metric::Dot);
        let short = Lvq8::build(&data[..40], 4, Metric::L2);
        let mut st = SkipStats::default();
        let q = [0.0f32; 4];
        assert!(g.search_lvq8(&data, &wrong_metric, &q, 5, 10, &mut Allow::All, &mut st).is_err());
        assert!(g.search_lvq8(&data, &short, &q, 5, 10, &mut Allow::All, &mut st).is_err());
    }

    // ----------------------------------------------------------------------------------------- benchmark

    fn read_f32(path: &str) -> Vec<f32> {
        let bytes = std::fs::read(path).unwrap_or_else(|e| panic!("{path}: {e}"));
        bytes.as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes(*c)).collect()
    }

    fn levels(n: usize, m: usize) -> Vec<usize> {
        let ml = 1.0 / (m as f64).ln();
        let mut s = 0x9E37_79B9_7F4A_7C15u64;
        (0..n)
            .map(|_| {
                s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                let u = (((s >> 11) as f64) / (1u64 << 53) as f64).max(1e-12);
                (-u.ln() * ml) as usize
            })
            .collect()
    }

    /// Alternating A/B timing of the search with and without the skip, single thread:
    /// `S5_DATA=<raw f32> S5_DIM=128 S5_METRIC=l2|cosine S5_INDEX=19800 S5_QUERIES=200 cargo test --release
    /// --features s5 -- --ignored s5_bench --nocapture --test-threads=1`. With `S5_SYNTH=<rows>` the data is a
    /// synthetic clustered set instead (the last `S5_QUERIES` rows are the queries).
    #[test]
    #[ignore]
    fn s5_bench() {
        let env = |name: &str, default: usize| {
            std::env::var(name).map_or(default, |v| v.parse().expect(name))
        };
        let dim = env("S5_DIM", 128);
        let nq = env("S5_QUERIES", 200);
        let reps = env("S5_REPS", 11);
        // S5_THREE=1 adds two arms per alternation (A B C D A B C D ...): C = the bound computed and counted but not
        // used (every distance gathered), D = the first version of the skip (no prefetch, `retain`).
        let three = env("S5_THREE", 0) == 1;
        let metric = match std::env::var("S5_METRIC").as_deref() {
            Ok("cosine") => Metric::Cosine,
            Ok("dot") => Metric::Dot,
            _ => Metric::L2,
        };
        let (data, label) = if let Ok(n) = std::env::var("S5_SYNTH") {
            let n: usize = n.parse().unwrap();
            let mut rng = Rng(0x5157_0001);
            let centres: Vec<Vec<f64>> =
                (0..1000).map(|_| (0..dim).map(|_| rng.unit()).collect()).collect();
            let mut out = Vec::with_capacity(n * dim);
            for _ in 0..n {
                let c = &centres[rng.below(1000) as usize];
                out.extend(c.iter().map(|&x| (x + rng.unit() * 0.8) as f32));
            }
            (out, format!("synthetic-clustered {n}x{dim}"))
        } else {
            let path = std::env::var("S5_DATA").expect("S5_DATA or S5_SYNTH");
            let d = read_f32(&path);
            (d, path)
        };
        let total = data.len() / dim;
        let n_index = env("S5_INDEX", total - nq);
        assert!(n_index + nq <= total);
        let index = &data[..n_index * dim];
        let queries = &data[(total - nq) * dim..total * dim];
        let (m, efc) = (16usize, env("S5_EFC", 200));
        let t = std::time::Instant::now();
        let mut g = Graph::new(dim, metric, m, 2 * m, efc);
        let keys: Vec<u32> = (0..n_index as u32).collect();
        g.add_batch(index, &keys, &levels(n_index, m), 0, super::super::BatchPlan::default())
            .unwrap();
        let build_s = t.elapsed().as_secs_f64();
        let t = std::time::Instant::now();
        let lvq = Lvq8::build(index, dim, metric);
        let code_s = t.elapsed().as_secs_f64();
        let unusable = (0..lvq.rows() as u32).filter(|&k| !lvq.params(k).eps.is_finite()).count();
        println!(
            "S5BENCH data {label} metric {metric:?} index {n_index} queries {nq} dim {dim} M {m} efC {efc} \
             build {build_s:.1}s code {code_s:.2}s bytes/row f32 {} lvq8 {} unusable_rows {unusable}",
            dim * 4,
            lvq.bytes_per_row()
        );
        for ef in [32usize, 64, 128] {
            let k = 10;
            // warm-up and the identity check
            let mut st = SkipStats::default();
            let mut base: Vec<Vec<(u32, u64)>> = Vec::new();
            for qi in 0..nq {
                let q = &queries[qi * dim..(qi + 1) * dim];
                let a = g.search(index, q, k, ef, &mut Allow::All, false).unwrap();
                let b = g.search_lvq8(index, &lvq, q, k, ef, &mut Allow::All, &mut st).unwrap();
                let ab: Vec<(u32, u64)> = a.iter().map(|&(k, d)| (k, d.to_bits())).collect();
                let bb: Vec<(u32, u64)> = b.iter().map(|&(k, d)| (k, d.to_bits())).collect();
                assert_eq!(ab, bb, "query {qi} ef {ef}: results differ");
                base.push(ab);
            }
            let mut ta = Vec::new();
            let mut tb = Vec::new();
            let mut tc = Vec::new();
            let mut td = Vec::new();
            let mut sink = 0u64;
            for _ in 0..reps {
                let t = std::time::Instant::now();
                for qi in 0..nq {
                    let q = &queries[qi * dim..(qi + 1) * dim];
                    let a = g.search(index, q, k, ef, &mut Allow::All, false).unwrap();
                    sink = sink.wrapping_add(u64::from(a[0].0));
                }
                ta.push(t.elapsed().as_secs_f64() * 1e6 / nq as f64);
                let t = std::time::Instant::now();
                let mut stb = SkipStats::default();
                for (qi, want) in base.iter().enumerate() {
                    let q = &queries[qi * dim..(qi + 1) * dim];
                    let b =
                        g.search_lvq8(index, &lvq, q, k, ef, &mut Allow::All, &mut stb).unwrap();
                    sink = sink.wrapping_add(u64::from(b[0].0));
                    debug_assert_eq!(b.len(), want.len());
                }
                tb.push(t.elapsed().as_secs_f64() * 1e6 / nq as f64);
                if three {
                    let t = std::time::Instant::now();
                    let mut stc = SkipStats::default();
                    for qi in 0..nq {
                        let q = &queries[qi * dim..(qi + 1) * dim];
                        let c = g
                            .search_lvq8_mode::<BOUND_ONLY>(
                                index,
                                &lvq,
                                q,
                                k,
                                ef,
                                &mut Allow::All,
                                &mut stc,
                            )
                            .unwrap();
                        sink = sink.wrapping_add(u64::from(c[0].0));
                    }
                    tc.push(t.elapsed().as_secs_f64() * 1e6 / nq as f64);
                    sink = sink.wrapping_add(stc.skipped);
                    let t = std::time::Instant::now();
                    let mut std_ = SkipStats::default();
                    for qi in 0..nq {
                        let q = &queries[qi * dim..(qi + 1) * dim];
                        let d = g
                            .search_lvq8_mode::<SKIP_NAIVE>(
                                index,
                                &lvq,
                                q,
                                k,
                                ef,
                                &mut Allow::All,
                                &mut std_,
                            )
                            .unwrap();
                        sink = sink.wrapping_add(u64::from(d[0].0));
                    }
                    td.push(t.elapsed().as_secs_f64() * 1e6 / nq as f64);
                }
            }
            let median = |v: &[f64]| {
                let mut s = v.to_vec();
                s.sort_by(f64::total_cmp);
                s[s.len() / 2]
            };
            let min = |v: &[f64]| v.iter().copied().fold(f64::INFINITY, f64::min);
            let (ma, mb) = (median(&ta), median(&tb));
            println!(
                "S5BENCH ef {ef} k {k} reps {reps} | base us/query median {ma:.2} min {:.2} | skip median {mb:.2} min {:.2} \
                 | speedup(median) {:.3} | evals/query {:.1} skipped {:.1}% not_full {:.1}% | identical {}/{} | sink {sink}",
                min(&ta),
                min(&tb),
                ma / mb,
                st.evaluations as f64 / nq as f64,
                100.0 * st.skipped as f64 / st.evaluations as f64,
                100.0 * st.not_full as f64 / st.evaluations as f64,
                nq,
                nq
            );
            println!("S5RAW ef {ef} base {ta:?}");
            println!("S5RAW ef {ef} skip {tb:?}");
            if three {
                println!(
                    "S5BENCH ef {ef} bound-computed-but-not-used (C) us/query median {:.2} min {:.2} | C - base {:.2} \
                     | C - skip {:.2}",
                    median(&tc),
                    min(&tc),
                    median(&tc) - ma,
                    median(&tc) - mb
                );
                println!("S5RAW ef {ef} bound_only {tc:?}");
                println!(
                    "S5BENCH ef {ef} skip-naive (D: no prefetch, retain) us/query median {:.2} min {:.2} | speedup(median) {:.3}",
                    median(&td),
                    min(&td),
                    ma / median(&td)
                );
                println!("S5RAW ef {ef} skip_naive {td:?}");
            }
        }
    }
}
