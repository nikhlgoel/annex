//! Pure-Rust distance and selection kernels.
//!
//! This module deliberately has **no Python dependency** so it can be unit
//! tested with plain `cargo test`, fuzzed, and reused from a WASM build.
//!
//! # Why this exists
//!
//! The hot loop of an HNSW search is "given a query and a handful of neighbour
//! row ids, compute the distance to each". In NumPy that is
//! `data[keys] @ query`, which materialises a temporary `(len(keys), dim)`
//! copy on every graph expansion - for `M = 16` neighbours and `dim = 128`
//! that is an 8 KB allocation per hop, thousands of times per query.
//!
//! These kernels gather and reduce in one pass with no allocation. The inner
//! loops use four independent accumulators so LLVM can vectorise them into
//! SIMD FMA chains instead of one serially-dependent add.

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

/// Squared L2 distance between two equal-length slices.
#[inline]
pub fn l2_squared(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    let n = a.len();
    let chunks = n / 4;
    let (mut s0, mut s1, mut s2, mut s3) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
    for i in 0..chunks {
        let j = i * 4;
        let d0 = a[j] - b[j];
        let d1 = a[j + 1] - b[j + 1];
        let d2 = a[j + 2] - b[j + 2];
        let d3 = a[j + 3] - b[j + 3];
        s0 += d0 * d0;
        s1 += d1 * d1;
        s2 += d2 * d2;
        s3 += d3 * d3;
    }
    let mut tail = 0.0f32;
    for i in (chunks * 4)..n {
        let d = a[i] - b[i];
        tail += d * d;
    }
    (s0 + s1) + (s2 + s3) + tail
}

/// Inner product of two equal-length slices.
#[inline]
pub fn inner_product(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    let n = a.len();
    let chunks = n / 4;
    let (mut s0, mut s1, mut s2, mut s3) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
    for i in 0..chunks {
        let j = i * 4;
        s0 += a[j] * b[j];
        s1 += a[j + 1] * b[j + 1];
        s2 += a[j + 2] * b[j + 2];
        s3 += a[j + 3] * b[j + 3];
    }
    let mut tail = 0.0f32;
    for i in (chunks * 4)..n {
        tail += a[i] * b[i];
    }
    (s0 + s1) + (s2 + s3) + tail
}

/// Distance between a query and one row, under `metric`.
#[inline]
pub fn distance(query: &[f32], row: &[f32], metric: Metric) -> f32 {
    match metric {
        Metric::L2 => l2_squared(query, row),
        Metric::Cosine => 1.0 - inner_product(query, row),
        Metric::Dot => -inner_product(query, row),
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

/// Gather the rows named by `keys` out of a row-major `(rows, dim)` matrix and
/// write each one's distance to `query` into `out`.
///
/// No allocation: this is the operation that replaces `data[keys] @ query`.
pub fn gather_distances(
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
    let rows = if dim == 0 { 0 } else { data.len() / dim };
    for (slot, &key) in out.iter_mut().zip(keys.iter()) {
        let key = key as usize;
        if key >= rows {
            return Err(KernelError::KeyOutOfBounds { key, rows });
        }
        let start = key * dim;
        *slot = distance(query, &data[start..start + dim], metric);
    }
    Ok(())
}

/// Distances from `query` to every row of a contiguous `(rows, dim)` matrix.
pub fn scan_distances(
    data: &[f32],
    dim: usize,
    query: &[f32],
    metric: Metric,
    out: &mut [f32],
) -> Result<(), KernelError> {
    if query.len() != dim {
        return Err(KernelError::DimMismatch { query: query.len(), dim });
    }
    let rows = if dim == 0 { 0 } else { data.len() / dim };
    if out.len() != rows {
        return Err(KernelError::OutputLength { out: out.len(), wanted: rows });
    }
    for (i, slot) in out.iter_mut().enumerate() {
        let start = i * dim;
        *slot = distance(query, &data[start..start + dim], metric);
    }
    Ok(())
}

/// The `k` smallest values in `dists`, ascending, as `(index, value)` pairs.
///
/// Bounded selection rather than a full sort: `O(n log k)` instead of
/// `O(n log n)`, which matters because `k` is typically 10 while `n` can be the
/// whole collection on the planner's exact-scan path. Ties break on the lower
/// index, so the ordering is deterministic and matches NumPy's stable sort.
pub fn top_k(dists: &[f32], k: usize) -> Vec<(u32, f32)> {
    let k = k.min(dists.len());
    if k == 0 {
        return Vec::new();
    }
    // A bounded, sorted vec beats a real heap here: k is small, so the linear
    // insert is cheaper than the heap's constant factor and pointer chasing.
    let mut best: Vec<(u32, f32)> = Vec::with_capacity(k + 1);
    for (i, &d) in dists.iter().enumerate() {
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

    fn naive_l2(a: &[f32], b: &[f32]) -> f32 {
        a.iter().zip(b).map(|(x, y)| (x - y) * (x - y)).sum()
    }

    #[test]
    fn l2_matches_the_naive_definition() {
        let a: Vec<f32> = (0..37).map(|i| i as f32 * 0.5).collect();
        let b: Vec<f32> = (0..37).map(|i| (37 - i) as f32 * 0.25).collect();
        assert!((l2_squared(&a, &b) - naive_l2(&a, &b)).abs() < 1e-3);
    }

    #[test]
    fn l2_of_a_vector_with_itself_is_zero() {
        let a: Vec<f32> = (0..64).map(|i| i as f32).collect();
        assert_eq!(l2_squared(&a, &a), 0.0);
    }

    #[test]
    fn inner_product_matches_the_naive_definition() {
        let a: Vec<f32> = (0..31).map(|i| i as f32 * 0.125).collect();
        let b: Vec<f32> = (0..31).map(|i| 1.0 / (i as f32 + 1.0)).collect();
        let naive: f32 = a.iter().zip(&b).map(|(x, y)| x * y).sum();
        assert!((inner_product(&a, &b) - naive).abs() < 1e-4);
    }

    #[test]
    fn tail_elements_are_not_dropped() {
        // 4-wide unrolling must still handle lengths that are not multiples of 4
        for n in 1..12usize {
            let a = vec![1.0f32; n];
            let b = vec![2.0f32; n];
            assert_eq!(inner_product(&a, &b), 2.0 * n as f32);
            assert_eq!(l2_squared(&a, &b), n as f32);
        }
    }

    #[test]
    fn metric_tags_decode() {
        assert_eq!(Metric::from_tag(0), Some(Metric::L2));
        assert_eq!(Metric::from_tag(1), Some(Metric::Cosine));
        assert_eq!(Metric::from_tag(2), Some(Metric::Dot));
        assert_eq!(Metric::from_tag(9), None);
    }

    #[test]
    fn cosine_and_dot_are_derived_from_the_inner_product() {
        let q = [1.0f32, 0.0, 0.0];
        let r = [0.5f32, 0.5, 0.0];
        assert!((distance(&q, &r, Metric::Cosine) - 0.5).abs() < 1e-6);
        assert!((distance(&q, &r, Metric::Dot) + 0.5).abs() < 1e-6);
    }

    #[test]
    fn gather_reads_the_requested_rows() {
        let data = vec![
            0.0, 0.0, // row 0
            1.0, 0.0, // row 1
            0.0, 1.0, // row 2
        ];
        let query = [1.0f32, 0.0];
        let keys = [2u32, 1, 0];
        let mut out = [0.0f32; 3];
        gather_distances(&data, 2, &keys, &query, Metric::L2, &mut out).unwrap();
        assert_eq!(out, [2.0, 0.0, 1.0]);
    }

    #[test]
    fn gather_rejects_an_out_of_bounds_key() {
        let data = vec![0.0f32; 4];
        let mut out = [0.0f32; 1];
        let err = gather_distances(&data, 2, &[7], &[1.0, 1.0], Metric::L2, &mut out);
        assert_eq!(err, Err(KernelError::KeyOutOfBounds { key: 7, rows: 2 }));
    }

    #[test]
    fn gather_rejects_a_dimension_mismatch() {
        let data = vec![0.0f32; 4];
        let mut out = [0.0f32; 1];
        let err = gather_distances(&data, 2, &[0], &[1.0, 1.0, 1.0], Metric::L2, &mut out);
        assert_eq!(err, Err(KernelError::DimMismatch { query: 3, dim: 2 }));
    }

    #[test]
    fn gather_rejects_a_short_output_buffer() {
        let data = vec![0.0f32; 4];
        let mut out = [0.0f32; 1];
        let err = gather_distances(&data, 2, &[0, 1], &[1.0, 1.0], Metric::L2, &mut out);
        assert_eq!(err, Err(KernelError::OutputLength { out: 1, wanted: 2 }));
    }

    #[test]
    fn scan_covers_every_row() {
        let data = vec![0.0, 0.0, 3.0, 4.0];
        let mut out = [0.0f32; 2];
        scan_distances(&data, 2, &[0.0, 0.0], Metric::L2, &mut out).unwrap();
        assert_eq!(out, [0.0, 25.0]);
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
    fn top_k_agrees_with_a_full_sort() {
        let dists: Vec<f32> = (0..500).map(|i| ((i * 37) % 500) as f32).collect();
        let mut sorted: Vec<(u32, f32)> =
            dists.iter().enumerate().map(|(i, &d)| (i as u32, d)).collect();
        sorted.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap().then(a.0.cmp(&b.0)));
        assert_eq!(top_k(&dists, 10), sorted[..10].to_vec());
    }
}
