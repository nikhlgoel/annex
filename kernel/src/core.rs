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

#[cfg(target_arch = "x86_64")]
use crate::simd::selected_isa;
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

/// Whether the AVX2 form of [`canon_lanes`] runs: the machine has AVX2 and `ANNEX_KERNEL_ISA` did not ask for the
/// scalar kernel (that variable is how a test or a benchmark gets the reference). Decided once.
#[cfg(target_arch = "x86_64")]
fn use_avx2_lanes() -> bool {
    static CHOICE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *CHOICE.get_or_init(|| {
        matches!(selected_isa(), Isa::Avx2 | Isa::Avx512) && is_x86_feature_detected!("avx2")
    })
}

/// The most quads (four rows each) one AVX2 pass computes together.
#[cfg(target_arch = "x86_64")]
const MAX_QUADS: usize = 8;

/// The canonical distances of `ks.len()` rows (at most `4 * H`, more than `4 * (H - 1)`) in one AVX2 pass over `H` quads. A short
/// last quad repeats the last row in its spare lanes, which are dropped. The pass costs in proportion to the quads, not to the
/// rows asked for, so a caller with five rows pays for two quads and a caller with three pays for one.
#[cfg(target_arch = "x86_64")]
fn avx2_block<const H: usize>(
    data: &[f32],
    dim: usize,
    ks: &[u32],
    query: &[f32],
    l2: bool,
    metric: Metric,
    out: &mut [f64],
) {
    let last = ks.len() - 1;
    let rows: [[&[f32]; 4]; H] = std::array::from_fn(|h| {
        std::array::from_fn(|i| {
            let k = ks[(h * 4 + i).min(last)] as usize;
            &data[k * dim..(k + 1) * dim]
        })
    });
    // SAFETY: the caller checked `use_avx2_lanes`, which is true only when AVX2 was detected at run time, and
    // every row and the query have `dim` elements.
    let sums = unsafe { avx2::canon_quads::<H>(rows, query, l2) };
    for (o, &sum) in out.iter_mut().zip(sums.iter().flatten()) {
        *o = finish(sum, metric);
    }
}

/// The AVX2 form of [`canon_lanes`], for `H` quads of four rows at a time.
///
/// Each row is read four floats at a time with a converting load, which widens to f64 without a shuffle, and four
/// rows are transposed as a 4 x 4 block of doubles, so one vector holds the same coordinate of four rows. That
/// vector is added into a vector of four running sums, one lane per row. Each lane is still its own strictly
/// sequential chain: widen, subtract (L2), multiply, add, in index order, each operation rounded as IEEE double
/// precision, with no fused multiply-add. So a lane holds the very bits the scalar chain of that row holds; the arithmetic is
/// the same and only the instruction count is smaller. A quad is the unit of work: the time of a pass is set by how
/// many instructions it issues (widening, shuffles for the transpose, the arithmetic), and those are per quad.
#[cfg(target_arch = "x86_64")]
mod avx2 {
    use std::arch::x86_64::*;

    /// Transpose four rows of four doubles: `out[k]` holds element `k` of every row, row 0 first.
    #[inline]
    #[target_feature(enable = "avx2")]
    fn transpose4(v: [__m256d; 4]) -> [__m256d; 4] {
        let t0 = _mm256_unpacklo_pd(v[0], v[1]);
        let t1 = _mm256_unpackhi_pd(v[0], v[1]);
        let t2 = _mm256_unpacklo_pd(v[2], v[3]);
        let t3 = _mm256_unpackhi_pd(v[2], v[3]);
        [
            _mm256_permute2f128_pd::<0x20>(t0, t2),
            _mm256_permute2f128_pd::<0x20>(t1, t3),
            _mm256_permute2f128_pd::<0x31>(t0, t2),
            _mm256_permute2f128_pd::<0x31>(t1, t3),
        ]
    }

    /// One coordinate of four rows (already f64) against the query's coordinate `qj`, added to the running sums.
    #[inline]
    #[target_feature(enable = "avx2")]
    fn step<const L2: bool>(acc: __m256d, x: __m256d, qj: __m256d) -> __m256d {
        if L2 {
            let t = _mm256_sub_pd(x, qj);
            _mm256_add_pd(acc, _mm256_mul_pd(t, t))
        } else {
            _mm256_add_pd(acc, _mm256_mul_pd(x, qj))
        }
    }

    #[target_feature(enable = "avx2")]
    fn run<const L2: bool, const H: usize>(rows: [[&[f32]; 4]; H], q: &[f32]) -> [[f64; 4]; H] {
        let dim = q.len();
        debug_assert!(rows.iter().flatten().all(|r| r.len() == dim));
        // acc[h]: the sums of the four rows of quad h
        let mut acc = [_mm256_setzero_pd(); H];
        let blocks = dim / 4;
        for b in 0..blocks {
            let j = b * 4;
            let cols: [[__m256d; 4]; H] = std::array::from_fn(|h| {
                // SAFETY: `j + 4 <= dim` and every row has `dim` elements.
                let load =
                    |r: usize| unsafe { _mm256_cvtps_pd(_mm_loadu_ps(rows[h][r].as_ptr().add(j))) };
                transpose4([load(0), load(1), load(2), load(3)])
            });
            for k in 0..4 {
                let qj = _mm256_set1_pd(f64::from(q[j + k]));
                for h in 0..H {
                    acc[h] = step::<L2>(acc[h], cols[h][k], qj);
                }
            }
        }
        for j in blocks * 4..dim {
            let qj = _mm256_set1_pd(f64::from(q[j]));
            for h in 0..H {
                let r = &rows[h];
                let x = _mm256_setr_pd(
                    f64::from(r[0][j]),
                    f64::from(r[1][j]),
                    f64::from(r[2][j]),
                    f64::from(r[3][j]),
                );
                acc[h] = step::<L2>(acc[h], x, qj);
            }
        }
        let mut out = [[0.0f64; 4]; H];
        for (o, v) in out.iter_mut().zip(acc) {
            // SAFETY: `o` holds four f64, room for the four stored.
            unsafe { _mm256_storeu_pd(o.as_mut_ptr(), v) };
        }
        out
    }

    /// The canonical sums of `H` quads of four rows (`l2` picks squared L2 or the inner product).
    ///
    /// # Safety
    /// The CPU must support AVX2, and `q` and every row must have the same length.
    #[target_feature(enable = "avx2")]
    pub unsafe fn canon_quads<const H: usize>(
        rows: [[&[f32]; 4]; H],
        q: &[f32],
        l2: bool,
    ) -> [[f64; 4]; H] {
        if l2 {
            run::<true, H>(rows, q)
        } else {
            run::<false, H>(rows, q)
        }
    }

    #[cfg(test)]
    pub fn transpose_for_test(r: [[f64; 4]; 4]) -> [[f64; 4]; 4] {
        assert!(is_x86_feature_detected!("avx2"));
        // SAFETY: AVX2 was just detected; loads and stores are of four doubles from and to four-double arrays.
        unsafe {
            let loaded: [__m256d; 4] = std::array::from_fn(|i| _mm256_loadu_pd(r[i].as_ptr()));
            let cols = transpose4(loaded);
            let mut out = [[0.0f64; 4]; 4];
            for (o, c) in out.iter_mut().zip(cols) {
                _mm256_storeu_pd(o.as_mut_ptr(), c);
            }
            out
        }
    }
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

pub(crate) fn check_keys(keys: &[u32], rows: usize) -> Result<(), KernelError> {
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
    #[cfg(target_arch = "x86_64")]
    if use_avx2_lanes() {
        // One pass over as many quads as the batch needs (up to `MAX_QUADS`); the time of a pass follows the quads.
        for (ks, slot) in keys.chunks(MAX_QUADS * 4).zip(out.chunks_mut(MAX_QUADS * 4)) {
            match ks.len().div_ceil(4) {
                1 => avx2_block::<1>(data, dim, ks, query, l2, metric, slot),
                2 => avx2_block::<2>(data, dim, ks, query, l2, metric, slot),
                3 => avx2_block::<3>(data, dim, ks, query, l2, metric, slot),
                4 => avx2_block::<4>(data, dim, ks, query, l2, metric, slot),
                5 => avx2_block::<5>(data, dim, ks, query, l2, metric, slot),
                6 => avx2_block::<6>(data, dim, ks, query, l2, metric, slot),
                7 => avx2_block::<7>(data, dim, ks, query, l2, metric, slot),
                _ => avx2_block::<8>(data, dim, ks, query, l2, metric, slot),
            }
        }
        return Ok(());
    }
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

    /// Same bits, or both NaN (a NaN's payload is not part of the contract).
    #[cfg(target_arch = "x86_64")]
    fn same_value(a: f64, b: f64) -> bool {
        a.to_bits() == b.to_bits() || (a.is_nan() && b.is_nan())
    }

    /// The AVX2 sums of `H` quads of four rows against the scalar definition of each row: `(avx2, scalar)` pairs.
    #[cfg(target_arch = "x86_64")]
    fn avx2_against_scalar<const H: usize>(
        data: &[f32],
        d: usize,
        q: &[f32],
        l2: bool,
    ) -> Vec<(f64, f64)> {
        let row = |r: usize| &data[r * d..(r + 1) * d];
        let rows: [[&[f32]; 4]; H] =
            std::array::from_fn(|h| std::array::from_fn(|i| row(h * 4 + i)));
        // SAFETY: the callers check for AVX2, and every row and the query have `d` elements.
        let got = unsafe { avx2::canon_quads::<H>(rows, q, l2) };
        (0..H * 4)
            .map(|r| {
                let want = if l2 { canon_l2(row(r), q) } else { canon_dot(row(r), q) };
                (got[r / 4][r % 4], want)
            })
            .collect()
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn the_avx2_transpose_puts_element_k_of_every_row_in_vector_k() {
        if !is_x86_feature_detected!("avx2") {
            return;
        }
        let m: [[f64; 4]; 4] = std::array::from_fn(|r| std::array::from_fn(|c| (r * 4 + c) as f64));
        let t = avx2::transpose_for_test(m);
        for (k, col) in t.iter().enumerate() {
            for (r, &v) in col.iter().enumerate() {
                assert_eq!(v, m[r][k], "column {k}, row {r}");
            }
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn the_avx2_lanes_equal_the_scalar_chains_bit_for_bit() {
        if !is_x86_feature_detected!("avx2") {
            return;
        }
        for d in (0..=70usize).chain([127, 128, 129, 257, 768]) {
            let data = vec_of(d * LANES * 4, 600 + d as u64);
            let q = vec_of(d, 700 + d as u64);
            for l2 in [true, false] {
                let all = [
                    avx2_against_scalar::<1>(&data, d, &q, l2),
                    avx2_against_scalar::<2>(&data, d, &q, l2),
                    avx2_against_scalar::<3>(&data, d, &q, l2),
                    avx2_against_scalar::<4>(&data, d, &q, l2),
                    avx2_against_scalar::<5>(&data, d, &q, l2),
                    avx2_against_scalar::<8>(&data, d, &q, l2),
                ];
                for (quads, pairs) in [1, 2, 3, 4, 5, 8].iter().zip(&all) {
                    for (r, (got, want)) in pairs.iter().enumerate() {
                        assert_eq!(
                            got.to_bits(),
                            want.to_bits(),
                            "d={d} l2={l2} quads={quads} row={r}"
                        );
                    }
                }
            }
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn the_avx2_lanes_keep_the_scalar_bits_at_the_extremes_of_the_range() {
        if !is_x86_feature_detected!("avx2") {
            return;
        }
        // Differences that round, products near overflow and underflow, subnormals, infinities and NaN.
        let specials = [
            0.0f32,
            -0.0,
            1.0,
            -1.0,
            f32::MAX,
            -f32::MAX,
            f32::MIN_POSITIVE,
            1e-45,
            -1e-45,
            3.0e19,
            1.0e-20,
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::NAN,
            16_777_217.0,
            0.1,
        ];
        let d = 37;
        let pick = |s: &mut u64| {
            *s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            specials[((*s >> 33) % specials.len() as u64) as usize]
        };
        let mut s = 99u64;
        for _ in 0..200 {
            let data: Vec<f32> = (0..d * LANES * 2).map(|_| pick(&mut s)).collect();
            let q: Vec<f32> = (0..d).map(|_| pick(&mut s)).collect();
            for l2 in [true, false] {
                for (g, w) in avx2_against_scalar::<4>(&data, d, &q, l2) {
                    assert!(same_value(g, w), "l2={l2}: {g:e} against {w:e}");
                }
            }
        }
    }

    #[test]
    fn canon_gather_is_the_scalar_definition_at_every_group_size_and_a_real_dimension() {
        let dim = 128;
        let rows = 40;
        let data = vec_of(dim * rows, 21);
        let q = vec_of(dim, 22);
        for metric in [Metric::L2, Metric::Cosine, Metric::Dot] {
            for n in 0..=rows {
                let keys: Vec<u32> = (0..n as u32).map(|i| (i * 7) % rows as u32).collect();
                let mut out = vec![0.0f64; n];
                canon_gather(&data, dim, &keys, &q, metric, &mut out).unwrap();
                for (o, &k) in out.iter().zip(&keys) {
                    let row = &data[k as usize * dim..(k as usize + 1) * dim];
                    assert_eq!(o.to_bits(), canon_distance(&q, row, metric).to_bits(), "n={n}");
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

/// Prototype, measured and not used: a fixed-lane float32 inner product (32 lanes in four AVX2 accumulators, no FMA, a
/// fixed reduction order) against the canonical gather, on the same rows. `cargo test --release micro_f32 -- --ignored --nocapture`.
#[cfg(all(test, target_arch = "x86_64"))]
mod micro_f32 {
    use super::*;
    use std::arch::x86_64::*;
    use std::time::Instant;

    /// The scalar definition: lane `j` of 32 adds `x[i] * q[i]` for every `i = j (mod 32)`, in index order, each product and each
    /// sum rounded as f32; the 32 lanes are then added as ((l0+l1)+(l2+l3))... pairwise in the fixed order below.
    fn lanes_scalar(x: &[f32], q: &[f32]) -> f32 {
        let mut l = [0.0f32; 32];
        for (i, (a, b)) in x.iter().zip(q).enumerate() {
            let p = a * b;
            l[i % 32] += p;
        }
        reduce32(l)
    }
    fn reduce32(l: [f32; 32]) -> f32 {
        // fold 32 -> 16 -> 8 -> 4 -> 2 -> 1 by adding lane j to lane j + half
        let mut v = l.to_vec();
        let mut h = 16;
        while h >= 1 {
            for j in 0..h {
                v[j] += v[j + h];
            }
            h /= 2;
        }
        v[0]
    }

    #[target_feature(enable = "avx2")]
    unsafe fn lanes_avx2(x: &[f32], q: &[f32]) -> f32 {
        let (mut a0, mut a1, mut a2, mut a3) =
            (_mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps());
        let mut i = 0;
        while i + 32 <= x.len() {
            let xp = x.as_ptr().add(i);
            let qp = q.as_ptr().add(i);
            a0 = _mm256_add_ps(a0, _mm256_mul_ps(_mm256_loadu_ps(xp), _mm256_loadu_ps(qp)));
            a1 = _mm256_add_ps(
                a1,
                _mm256_mul_ps(_mm256_loadu_ps(xp.add(8)), _mm256_loadu_ps(qp.add(8))),
            );
            a2 = _mm256_add_ps(
                a2,
                _mm256_mul_ps(_mm256_loadu_ps(xp.add(16)), _mm256_loadu_ps(qp.add(16))),
            );
            a3 = _mm256_add_ps(
                a3,
                _mm256_mul_ps(_mm256_loadu_ps(xp.add(24)), _mm256_loadu_ps(qp.add(24))),
            );
            i += 32;
        }
        // lane j of the 32: accumulator j / 8, lane j % 8. Fold 32 -> 16: a0 + a2, a1 + a3 ; 16 -> 8: (a0+a2) + (a1+a3)
        let s = _mm256_add_ps(_mm256_add_ps(a0, a2), _mm256_add_ps(a1, a3));
        let lo = _mm256_castps256_ps128(s);
        let hi = _mm256_extractf128_ps(s, 1);
        let f4 = _mm_add_ps(lo, hi); // lane j + 4
        let f2 = _mm_add_ps(f4, _mm_movehl_ps(f4, f4)); // lane j + 2
        let f1 = _mm_add_ss(f2, _mm_shuffle_ps(f2, f2, 1)); // lane 0 + lane 1
        _mm_cvtss_f32(f1)
    }

    #[test]
    fn the_avx2_lanes_equal_the_scalar_definition_bit_for_bit() {
        for seed in 0..200u64 {
            let x: Vec<f32> =
                (0..128).map(|i| ((seed * 131 + i * 17) % 1000) as f32 / 331.0 - 1.4).collect();
            let q: Vec<f32> =
                (0..128).map(|i| ((seed * 7 + i * 29) % 997) as f32 / 401.0 - 1.1).collect();
            let a = lanes_scalar(&x, &q);
            let b = unsafe { lanes_avx2(&x, &q) };
            assert_eq!(a.to_bits(), b.to_bits(), "seed {seed}");
        }
    }

    #[test]
    #[ignore]
    fn micro() {
        let (n, dim) = (20_000usize, 128usize);
        let mut s = 7u64;
        let mut next = || {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (s >> 33) as u32
        };
        let data: Vec<f32> = (0..n * dim).map(|_| (next() % 2000) as f32 / 1000.0 - 1.0).collect();
        let q: Vec<f32> = (0..dim).map(|_| (next() % 2000) as f32 / 1000.0 - 1.0).collect();
        for batch in [8usize, 11, 16, 32, 64] {
            let reps = 200_000 / batch;
            let keysets: Vec<Vec<u32>> =
                (0..reps).map(|_| (0..batch).map(|_| next() % n as u32).collect()).collect();
            let mut out = vec![0.0f64; batch];
            let mut best_c = f64::MAX;
            let mut best_f = f64::MAX;
            let mut sink = 0.0f64;
            for _round in 0..5 {
                let t = Instant::now();
                for ks in &keysets {
                    canon_gather(&data, dim, ks, &q, Metric::Cosine, &mut out).unwrap();
                    sink += out[0];
                }
                best_c = best_c.min(t.elapsed().as_nanos() as f64 / (reps * batch) as f64);
                let t = Instant::now();
                for ks in &keysets {
                    for (o, &k) in out.iter_mut().zip(ks) {
                        let r = &data[k as usize * dim..(k as usize + 1) * dim];
                        *o = 1.0 - unsafe { lanes_avx2(r, &q) } as f64;
                    }
                    sink += out[0];
                }
                best_f = best_f.min(t.elapsed().as_nanos() as f64 / (reps * batch) as f64);
            }
            println!("batch {batch:3}: canonical gather {best_c:6.1} ns/distance | fixed-lane f32 {best_f:6.1} ns/distance | {:.2}x  (sink {sink:.1})", best_c / best_f);
        }
    }
}
