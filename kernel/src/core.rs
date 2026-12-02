//! Pure-Rust distance and selection kernels.
//!
//! This module has **no Python dependency**, so it is unit tested with plain `cargo test`.
//!
//! # Two kinds of arithmetic
//!
//! * **Canonical** (`canon_*`): the one definition of a score the engine returns. f32 inputs are
//!   widened to f64 and summed sequentially in index order, each product rounded and then added
//!   (no FMA, no reassociation). The result depends only on the inputs: not on the CPU, the
//!   instruction set, the thread count or how many rows were asked for.
//! * **Fast** (`fast_*`, in [`crate::simd`]): f32 kernels free to reassociate and to use FMA. They
//!   are only used to *find candidates*; the engine bounds their error (see `annex.kernel`) and
//!   re-scores the survivors canonically, so their exact bits never reach a caller.

use crate::simd::{fast_dot, fast_l2, Isa};

/// Distance metrics, matching `annex.types.Metric` one for one.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Metric {
    /// Squared euclidean distance. Smaller is nearer.
    L2,
    /// `1 - <a, b>` on unit-norm vectors. Smaller is nearer.
    Cosine,
    /// `-<a, b>`. Smaller is nearer.
    Dot,
}

impl Metric {
    /// Decode the integer tag used on the Python boundary.
    pub fn from_tag(tag: u8) -> Option<Self> {
        match tag {
            0 => Some(Metric::L2),
            1 => Some(Metric::Cosine),
            2 => Some(Metric::Dot),
            _ => None,
        }
    }
}

// ---------------------------------------------------------------------------------------------
// canonical arithmetic
// ---------------------------------------------------------------------------------------------

/// Canonical squared L2 distance: `sum_i (f64(x_i) - f64(q_i))^2`, sequential in index order.
#[inline]
pub fn canon_l2(x: &[f32], q: &[f32]) -> f64 {
    debug_assert_eq!(x.len(), q.len());
    let mut s = 0.0f64;
    for i in 0..x.len() {
        let t = x[i] as f64 - q[i] as f64;
        s += t * t;
    }
    s
}

/// Canonical inner product: `sum_i f64(x_i) * f64(q_i)`, sequential in index order. Each f32
/// product is exact in f64, so the only rounding is in the additions.
#[inline]
pub fn canon_dot(x: &[f32], q: &[f32]) -> f64 {
    debug_assert_eq!(x.len(), q.len());
    let mut s = 0.0f64;
    for i in 0..x.len() {
        s += x[i] as f64 * q[i] as f64;
    }
    s
}

/// Canonical distance for a metric: L2 -> L2^2, Cosine -> `1 - dot`, Dot -> `-dot`.
#[inline]
pub fn canon_distance(query: &[f32], row: &[f32], metric: Metric) -> f64 {
    match metric {
        Metric::L2 => canon_l2(row, query),
        Metric::Cosine => 1.0 - canon_dot(row, query),
        Metric::Dot => -canon_dot(row, query),
    }
}

/// Rows interleaved by [`canon_lanes`].
const LANES: usize = 8;

/// `LANES` canonical sums at once. Each lane is its own strictly sequential chain, so the values
/// are bit-identical to `LANES` calls of the scalar function; interleaving only hides the latency
/// of the dependent additions.
#[inline]
fn canon_lanes(rows: [&[f32]; LANES], q: &[f32], l2: bool) -> [f64; LANES] {
    let mut s = [0.0f64; LANES];
    for (j, &qj) in q.iter().enumerate() {
        let qj = qj as f64;
        for (acc, row) in s.iter_mut().zip(rows.iter()) {
            let x = row[j] as f64;
            if l2 {
                let t = x - qj;
                *acc += t * t;
            } else {
                *acc += x * qj;
            }
        }
    }
    s
}

#[inline]
fn finish(sum: f64, metric: Metric) -> f64 {
    match metric {
        Metric::L2 => sum,
        Metric::Cosine => 1.0 - sum,
        Metric::Dot => -sum,
    }
}

/// Errors the kernel can report across the Python boundary.
#[derive(Debug, PartialEq, Eq)]
pub enum KernelError {
    /// A key indexes past the end of the matrix.
    KeyOutOfBounds { key: usize, rows: usize },
    /// `query.len()` does not match the matrix row length.
    DimMismatch { query: usize, dim: usize },
    /// The output buffer is not the same length as the result.
    OutputLength { out: usize, wanted: usize },
}

impl core::fmt::Display for KernelError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            KernelError::KeyOutOfBounds { key, rows } => {
                write!(f, "key {key} out of bounds for {rows} rows")
            }
            KernelError::DimMismatch { query, dim } => {
                write!(f, "query has {query} dimensions, matrix has {dim}")
            }
            KernelError::OutputLength { out, wanted } => {
                write!(f, "output buffer holds {out} slots, need {wanted}")
            }
        }
    }
}

fn row_count(data: &[f32], dim: usize) -> usize {
    data.len().checked_div(dim).unwrap_or(0)
}

fn check_keys(keys: &[u32], rows: usize) -> Result<(), KernelError> {
    match keys.iter().find(|&&k| k as usize >= rows) {
        Some(&k) => Err(KernelError::KeyOutOfBounds { key: k as usize, rows }),
        None => Ok(()),
    }
}

/// Canonical distances from `query` to the rows of a row-major `(rows, dim)` matrix named by
/// `keys`.
pub fn canon_gather(
    data: &[f32],
    dim: usize,
    keys: &[u32],
    query: &[f32],
    metric: Metric,
    out: &mut [f64],
) -> Result<(), KernelError> {
    if query.len() != dim {
        return Err(KernelError::DimMismatch { query: query.len(), dim });
    }
    if out.len() != keys.len() {
        return Err(KernelError::OutputLength { out: out.len(), wanted: keys.len() });
    }
    check_keys(keys, row_count(data, dim))?;
    let row = |k: u32| &data[k as usize * dim..(k as usize + 1) * dim];
    let l2 = metric == Metric::L2;
    let (groups, key_rest) = keys.as_chunks::<LANES>();
    let (slots, slot_rest) = out.as_chunks_mut::<LANES>();
    for (ks, slot) in groups.iter().zip(slots.iter_mut()) {
        let sums = canon_lanes(std::array::from_fn(|i| row(ks[i])), query, l2);
        for (o, s) in slot.iter_mut().zip(sums) {
            *o = finish(s, metric);
        }
    }
    for (&k, o) in key_rest.iter().zip(slot_rest.iter_mut()) {
        *o = canon_distance(query, row(k), metric);
    }
    Ok(())
}

/// Canonical norms `sqrt(canon_dot(x, x))` of every row of a `(rows, dim)` matrix.
pub fn row_norms(data: &[f32], dim: usize, out: &mut [f64]) -> Result<(), KernelError> {
    let rows = row_count(data, dim);
    if out.len() != rows {
        return Err(KernelError::OutputLength { out: out.len(), wanted: rows });
    }
    for (o, row) in out.iter_mut().zip(data.chunks_exact(dim.max(1))) {
        *o = canon_dot(row, row).sqrt();
    }
    Ok(())
}

// ---------------------------------------------------------------------------------------------
// fast arithmetic
// ---------------------------------------------------------------------------------------------

/// Fast f32 distance under `metric`: `l2`, `1 - dot` or `-dot`, all computed in f32.
#[inline]
pub fn fast_distance(isa: Isa, query: &[f32], row: &[f32], metric: Metric) -> f32 {
    match metric {
        Metric::L2 => fast_l2(isa, query, row),
        Metric::Cosine => 1.0 - fast_dot(isa, query, row),
        Metric::Dot => -fast_dot(isa, query, row),
    }
}

/// Fast distances from `query` to the rows named by `keys`.
pub fn fast_gather(
    isa: Isa,
    data: &[f32],
    dim: usize,
    keys: &[u32],
    query: &[f32],
    metric: Metric,
    out: &mut [f32],
) -> Result<(), KernelError> {
    if query.len() != dim {
        return Err(KernelError::DimMismatch { query: query.len(), dim });
    }
    if out.len() != keys.len() {
        return Err(KernelError::OutputLength { out: out.len(), wanted: keys.len() });
    }
    check_keys(keys, row_count(data, dim))?;
    for (slot, &key) in out.iter_mut().zip(keys.iter()) {
        let start = key as usize * dim;
        *slot = fast_distance(isa, query, &data[start..start + dim], metric);
    }
    Ok(())
}

/// Fast distances from `query` to every row of a contiguous `(rows, dim)` matrix.
pub fn fast_scan(
    isa: Isa,
    data: &[f32],
    dim: usize,
    query: &[f32],
    metric: Metric,
    out: &mut [f32],
) -> Result<(), KernelError> {
    if query.len() != dim {
        return Err(KernelError::DimMismatch { query: query.len(), dim });
    }
    let rows = row_count(data, dim);
    if out.len() != rows {
        return Err(KernelError::OutputLength { out: out.len(), wanted: rows });
    }
    for (slot, row) in out.iter_mut().zip(data.chunks_exact(dim.max(1))) {
        *slot = fast_distance(isa, query, row, metric);
    }
    Ok(())
}

// ---------------------------------------------------------------------------------------------
// selection
// ---------------------------------------------------------------------------------------------

/// The `k` smallest values in `dists`, ascending, as `(index, value)` pairs.
///
/// Bounded selection rather than a full sort: `O(n log k)` instead of `O(n log n)`. Ties break on
/// the lower index. A NaN ranks as `+inf` (last), so one poisoned value cannot displace real ones.
pub fn top_k(dists: &[f32], k: usize) -> Vec<(u32, f32)> {
    let k = k.min(dists.len());
    if k == 0 {
        return Vec::new();
    }
    let rank = |d: f32| if d.is_nan() { f32::INFINITY } else { d };
    // A bounded, sorted vec beats a real heap here: k is small, so the linear insert is cheaper
    // than the heap's constant factor and pointer chasing.
    let mut best: Vec<(u32, f32)> = Vec::with_capacity(k + 1);
    for (i, &d) in dists.iter().enumerate() {
        let d = rank(d);
        if best.len() == k && d >= best[k - 1].1 {
            continue;
        }
        let pos = best.partition_point(|&(_, v)| v <= d);
        best.insert(pos, (i as u32, d));
        if best.len() > k {
            best.pop();
        }
    }
    best
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::simd::{available_isas, selected_isa};

    /// Deterministic pseudo-random f32 in roughly [-2, 2] with a few exponent decades mixed in.
    fn lcg(seed: &mut u64) -> f32 {
        *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let unit = ((*seed >> 40) as f32) / (1u64 << 24) as f32 - 0.5;
        let scale = [1.0f32, 1e-3, 1e3, 1e-8, 4.0][((*seed >> 33) % 5) as usize];
        unit * 4.0 * scale
    }

    fn vec_of(n: usize, seed: u64) -> Vec<f32> {
        let mut s = seed;
        (0..n).map(|_| lcg(&mut s)).collect()
    }

    fn naive_l2(x: &[f32], q: &[f32]) -> f64 {
        let mut s = 0.0f64;
        for (a, b) in x.iter().zip(q) {
            let d = f64::from(*a) - f64::from(*b);
            let sq = d * d;
            s += sq;
        }
        s
    }

    fn naive_dot(x: &[f32], q: &[f32]) -> f64 {
        let mut s = 0.0f64;
        for (a, b) in x.iter().zip(q) {
            let p = f64::from(*a) * f64::from(*b);
            s += p;
        }
        s
    }

    #[test]
    fn canon_matches_the_naive_loop_bit_for_bit_for_every_tail_length() {
        for d in 0..=70usize {
            let x = vec_of(d, 1 + d as u64);
            let q = vec_of(d, 900 + d as u64);
            assert_eq!(canon_l2(&x, &q).to_bits(), naive_l2(&x, &q).to_bits(), "l2 d={d}");
            assert_eq!(canon_dot(&x, &q).to_bits(), naive_dot(&x, &q).to_bits(), "dot d={d}");
        }
    }

    #[test]
    fn canon_is_strictly_sequential_not_pairwise() {
        // 1 + 2^-53 rounds back to 1, twice; summing the two tiny terms first would give 1 + 2^-52
        let h = 2.0f32.powi(-53);
        let ones = [1.0f32; 3];
        assert_eq!(canon_dot(&[1.0, h, h], &ones), 1.0);
        assert_eq!(canon_dot(&[h, h, 1.0], &ones), 1.0 + 2.0f64.powi(-52));
    }

    #[test]
    fn canon_distance_applies_the_metric() {
        let q = [1.0f32, 0.0, 0.0];
        let r = [0.5f32, 0.5, 0.0];
        assert_eq!(canon_distance(&q, &r, Metric::L2), 0.5);
        assert_eq!(canon_distance(&q, &r, Metric::Cosine), 0.5);
        assert_eq!(canon_distance(&q, &r, Metric::Dot), -0.5);
    }

    #[test]
    fn canon_gather_equals_the_scalar_definition_including_the_lane_remainder() {
        let dim = 19;
        let rows = 19;
        let data = vec_of(dim * rows, 7);
        let q = vec_of(dim, 8);
        for metric in [Metric::L2, Metric::Cosine, Metric::Dot] {
            for n in 0..=rows {
                let keys: Vec<u32> = (0..n as u32).rev().collect();
                let mut out = vec![0.0f64; n];
                canon_gather(&data, dim, &keys, &q, metric, &mut out).unwrap();
                for (o, &k) in out.iter().zip(&keys) {
                    let row = &data[k as usize * dim..(k as usize + 1) * dim];
                    assert_eq!(o.to_bits(), canon_distance(&q, row, metric).to_bits());
                }
            }
        }
    }

    #[test]
    fn row_norms_are_the_canonical_root() {
        let data = vec_of(5 * 13, 3);
        let mut out = vec![0.0f64; 5];
        row_norms(&data, 13, &mut out).unwrap();
        for (i, o) in out.iter().enumerate() {
            let row = &data[i * 13..(i + 1) * 13];
            assert_eq!(o.to_bits(), naive_dot(row, row).sqrt().to_bits());
        }
    }

    /// gamma_n = n u / (1 - n u) with u = 2^-24.
    fn gamma32(n: usize) -> f64 {
        let t = n as f64 * 2.0f64.powi(-24);
        t / (1.0 - t)
    }

    #[test]
    fn every_isa_kernel_is_within_the_documented_bound_of_the_canonical_value() {
        let isas = available_isas();
        assert!(isas.contains(&Isa::Scalar));
        for d in (0..=70usize).chain([128, 257, 768]) {
            let rows = 6;
            let data = vec_of(d * rows, 40 + d as u64);
            let q = vec_of(d, 50 + d as u64);
            for isa in &isas {
                for r in 0..rows {
                    let x = &data[r * d..(r + 1) * d];
                    let l2 = f64::from(fast_l2(*isa, x, &q));
                    let want = canon_l2(x, &q);
                    let tol = gamma32(d + 2) * want + d as f64 * 2.0f64.powi(-100);
                    assert!((l2 - want).abs() <= tol, "{isa:?} l2 d={d}: {l2} vs {want}");
                    let dot = f64::from(fast_dot(*isa, x, &q));
                    let want = canon_dot(x, &q);
                    let nx = canon_dot(x, x).sqrt();
                    let nq = canon_dot(&q, &q).sqrt();
                    let tol = gamma32(d) * nx * nq + d as f64 * 2.0f64.powi(-100);
                    assert!((dot - want).abs() <= tol, "{isa:?} dot d={d}: {dot} vs {want}");
                }
            }
        }
    }

    #[test]
    fn the_selected_isa_is_available() {
        assert!(available_isas().contains(&selected_isa()));
    }

    #[test]
    fn fast_scan_and_gather_agree_with_the_per_row_kernel() {
        let dim = 33;
        let rows = 9;
        let data = vec_of(dim * rows, 11);
        let q = vec_of(dim, 12);
        let isa = selected_isa();
        for metric in [Metric::L2, Metric::Cosine, Metric::Dot] {
            let mut scan = vec![0.0f32; rows];
            fast_scan(isa, &data, dim, &q, metric, &mut scan).unwrap();
            let keys: Vec<u32> = (0..rows as u32).collect();
            let mut gathered = vec![0.0f32; rows];
            fast_gather(isa, &data, dim, &keys, &q, metric, &mut gathered).unwrap();
            assert_eq!(scan, gathered);
            for (i, s) in scan.iter().enumerate() {
                let row = &data[i * dim..(i + 1) * dim];
                assert_eq!(s.to_bits(), fast_distance(isa, &q, row, metric).to_bits());
            }
        }
    }

    #[test]
    fn gather_rejects_an_out_of_bounds_key() {
        let data = vec![0.0f32; 4];
        let mut out = [0.0f64; 1];
        let err = canon_gather(&data, 2, &[7], &[1.0, 1.0], Metric::L2, &mut out);
        assert_eq!(err, Err(KernelError::KeyOutOfBounds { key: 7, rows: 2 }));
        let mut fast = [0.0f32; 1];
        let err = fast_gather(selected_isa(), &data, 2, &[7], &[1.0, 1.0], Metric::L2, &mut fast);
        assert_eq!(err, Err(KernelError::KeyOutOfBounds { key: 7, rows: 2 }));
    }

    #[test]
    fn gather_rejects_a_dimension_mismatch() {
        let data = vec![0.0f32; 4];
        let mut out = [0.0f64; 1];
        let err = canon_gather(&data, 2, &[0], &[1.0, 1.0, 1.0], Metric::L2, &mut out);
        assert_eq!(err, Err(KernelError::DimMismatch { query: 3, dim: 2 }));
    }

    #[test]
    fn gather_rejects_a_short_output_buffer() {
        let data = vec![0.0f32; 4];
        let mut out = [0.0f64; 1];
        let err = canon_gather(&data, 2, &[0, 1], &[1.0, 1.0], Metric::L2, &mut out);
        assert_eq!(err, Err(KernelError::OutputLength { out: 1, wanted: 2 }));
    }

    #[test]
    fn scan_covers_every_row() {
        let data = vec![0.0, 0.0, 3.0, 4.0];
        let mut out = [0.0f32; 2];
        fast_scan(selected_isa(), &data, 2, &[0.0, 0.0], Metric::L2, &mut out).unwrap();
        assert_eq!(out, [0.0, 25.0]);
    }

    #[test]
    fn metric_tags_decode() {
        assert_eq!(Metric::from_tag(0), Some(Metric::L2));
        assert_eq!(Metric::from_tag(1), Some(Metric::Cosine));
        assert_eq!(Metric::from_tag(2), Some(Metric::Dot));
        assert_eq!(Metric::from_tag(9), None);
    }

    #[test]
    fn top_k_returns_the_k_smallest_in_order() {
        let dists = [5.0f32, 1.0, 4.0, 0.5, 9.0];
        assert_eq!(top_k(&dists, 3), vec![(3, 0.5), (1, 1.0), (2, 4.0)]);
    }

    #[test]
    fn top_k_breaks_ties_on_the_lower_index() {
        let dists = [1.0f32, 1.0, 1.0];
        assert_eq!(top_k(&dists, 2), vec![(0, 1.0), (1, 1.0)]);
    }

    #[test]
    fn top_k_handles_degenerate_inputs() {
        assert!(top_k(&[], 5).is_empty());
        assert!(top_k(&[1.0, 2.0], 0).is_empty());
        assert_eq!(top_k(&[2.0, 1.0], 9).len(), 2);
    }

    #[test]
    fn top_k_ranks_nan_last() {
        let dists = [f32::NAN, 3.0, f32::INFINITY, 1.0];
        let picked = top_k(&dists, 2);
        assert_eq!(picked, vec![(3, 1.0), (1, 3.0)]);
        assert_eq!(top_k(&[f32::NAN, f32::NAN], 1).len(), 1);
    }

    #[test]
    fn top_k_agrees_with_a_full_sort() {
        let dists: Vec<f32> = (0..500).map(|i| ((i * 37) % 500) as f32).collect();
        let mut sorted: Vec<(u32, f32)> =
            dists.iter().enumerate().map(|(i, &d)| (i as u32, d)).collect();
        sorted.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap().then(a.0.cmp(&b.0)));
        assert_eq!(top_k(&dists, 10), sorted[..10].to_vec());
    }
}
