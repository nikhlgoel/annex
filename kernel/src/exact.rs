//! The first stage of exact search in one call: the fast distances and, from them, the rows that may be among the `k`
//! nearest.
//!
//! The bound is the one of `annex.kernel`, whose constants `g` and `a` come in from there so that they have one
//! definition, and the rows kept are exactly the rows `annex.kernel._candidates` keeps from the same fast values: a
//! certificate records how many there were and the threshold, so both must not depend on which of the two ran.

use std::collections::BinaryHeap;

use crate::core::{check_keys, KernelError, Metric};
#[cfg(target_arch = "x86_64")]
use crate::simd::x86;
use crate::simd::{fast_dot, fast_l2, Isa};

/// Rows whose fast distances are computed before the selection looks at them.
const BLOCK: usize = 256;

/// What the error bound needs besides the fast values (see `annex.kernel`).
#[derive(Clone, Copy, Debug)]
pub struct Bound {
    pub g: f64,
    pub a: f64,
    /// The canonical norm of the query; unused for L2.
    pub qnorm: f64,
}

/// The rows that may be among the `k` nearest.
#[derive(Debug, PartialEq)]
pub struct Candidates {
    /// Positions among the rows searched (row numbers when there are no keys), ascending.
    pub positions: Vec<u32>,
    /// L2: the largest fast value kept. DOT and COSINE: the k-th smallest upper limit.
    pub threshold: f64,
}

#[derive(PartialEq)]
struct Total(f64);

impl Eq for Total {}

impl PartialOrd for Total {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for Total {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.0.total_cmp(&other.0)
    }
}

/// The `k` smallest values offered. A NaN ranks after every number, as in `numpy.partition`, so it is not kept.
struct Smallest {
    k: usize,
    heap: BinaryHeap<Total>,
}

impl Smallest {
    #[inline]
    fn offer(&mut self, value: f64) {
        if value.is_nan() {
            return;
        }
        if self.heap.len() < self.k {
            self.heap.push(Total(value));
        } else if let Some(mut top) = self.heap.peek_mut() {
            if value < top.0 {
                *top = Total(value);
            }
        }
    }

    /// The `k`-th smallest so far; `None` while fewer than `k` numbers have been offered.
    fn kth(&self) -> Option<f64> {
        self.heap.peek().filter(|_| self.heap.len() == self.k).map(|t| t.0)
    }
}

/// The smallest f32 that is `>= x`, for a positive `x`.
fn round_up_f32(x: f64) -> f32 {
    let y = x as f32;
    if f64::from(y) < x {
        f32::from_bits(y.to_bits() + 1)
    } else {
        y
    }
}

/// The threshold that follows from the `k`-th smallest upper limit. It never decreases when `kth` grows, so the one
/// computed from the rows seen so far is never below the final one.
fn threshold_of(kth: f64, metric: Metric, bound: Bound) -> f64 {
    let Bound { g, a, .. } = bound;
    match metric {
        Metric::L2 => {
            let room = 1.0 + 1.0 / (1u64 << 50) as f64;
            f64::from(round_up_f32((kth * (1.0 + g) + 2.0 * a) / (1.0 - g) * room))
        }
        Metric::Cosine | Metric::Dot => kth,
    }
}

/// `(lower, upper)` limits of one row from its fast value. A row that no bound covers gets a lower limit of minus
/// infinity, which keeps it whatever the threshold is.
#[inline]
fn limits(fast: f32, norm: f64, metric: Metric, bound: Bound) -> (f64, f64) {
    let dist = f64::from(fast);
    let (lower, upper) = if metric == Metric::L2 {
        (dist, dist)
    } else {
        let mut err =
            if norm.is_finite() { bound.g * norm * bound.qnorm + bound.a } else { f64::INFINITY };
        if metric == Metric::Cosine {
            err += (1.0 / (1u64 << 23) as f64) * dist.abs();
        }
        (dist - err, dist + err)
    };
    (if dist.is_finite() { lower } else { f64::NEG_INFINITY }, upper)
}

#[inline(always)]
fn each(data: &[f32], dim: usize, ids: &[u32], out: &mut [f32], distance: impl Fn(&[f32]) -> f32) {
    for (slot, &id) in out.iter_mut().zip(ids) {
        *slot = distance(&data[id as usize * dim..(id as usize + 1) * dim]);
    }
}

/// The loop over a block, compiled once per instruction set so that the distance kernel is inside it and not behind a
/// call and a feature test per row.
///
/// # Safety
/// The CPU must support the instruction set the function is named after.
#[cfg(target_arch = "x86_64")]
macro_rules! fill_x86 {
    ($name:ident, $features:literal, $l2:path, $dot:path) => {
        #[target_feature(enable = $features)]
        unsafe fn $name(
            data: &[f32],
            dim: usize,
            ids: &[u32],
            query: &[f32],
            metric: Metric,
            out: &mut [f32],
        ) {
            // SAFETY: the caller guarantees the features; rows and query have `dim` elements.
            match metric {
                Metric::L2 => each(data, dim, ids, out, |row| unsafe { $l2(query, row) }),
                Metric::Cosine => {
                    each(data, dim, ids, out, |row| 1.0 - unsafe { $dot(query, row) })
                }
                Metric::Dot => each(data, dim, ids, out, |row| -unsafe { $dot(query, row) }),
            }
        }
    };
}

#[cfg(target_arch = "x86_64")]
fill_x86!(fill_avx2, "avx2,fma", x86::l2_avx2, x86::dot_avx2);
#[cfg(target_arch = "x86_64")]
fill_x86!(fill_avx512, "avx512f", x86::l2_avx512, x86::dot_avx512);

/// The fast distances of the rows `ids`, bit for bit those of `fast_gather` with the same `isa`.
fn fill(
    isa: Isa,
    data: &[f32],
    dim: usize,
    ids: &[u32],
    query: &[f32],
    metric: Metric,
    out: &mut [f32],
) {
    match isa {
        #[cfg(target_arch = "x86_64")]
        // SAFETY: the feature check guards the call.
        Isa::Avx512 if isa.is_available() => unsafe {
            fill_avx512(data, dim, ids, query, metric, out)
        },
        #[cfg(target_arch = "x86_64")]
        // SAFETY: as above.
        Isa::Avx2 if isa.is_available() => unsafe { fill_avx2(data, dim, ids, query, metric, out) },
        _ => match metric {
            Metric::L2 => each(data, dim, ids, out, |row| fast_l2(isa, query, row)),
            Metric::Cosine => each(data, dim, ids, out, |row| 1.0 - fast_dot(isa, query, row)),
            Metric::Dot => each(data, dim, ids, out, |row| -fast_dot(isa, query, row)),
        },
    }
}

/// The rows of `data` (those named by `keys`, or all of them) that may be among the `k` nearest to `query`; `None`
/// when the bound rules nothing out and every row is one.
///
/// `norms` holds the canonical norm of every row of `data` that may be searched (`+inf` where unknown) and is read for
/// DOT and COSINE only.
#[allow(clippy::too_many_arguments)]
pub fn candidates(
    isa: Isa,
    data: &[f32],
    dim: usize,
    keys: Option<&[u32]>,
    query: &[f32],
    norms: Option<&[f64]>,
    metric: Metric,
    k: usize,
    bound: Bound,
) -> Result<Option<Candidates>, KernelError> {
    if query.len() != dim {
        return Err(KernelError::DimMismatch { query: query.len(), dim });
    }
    let total = data.len().checked_div(dim).unwrap_or(0);
    let searched = keys.map_or(total, <[u32]>::len);
    let norms = match (metric, norms) {
        (Metric::L2, _) => &[][..],
        (_, Some(norms)) => {
            let covered = norms.len().min(total);
            match keys {
                Some(keys) => check_keys(keys, covered)?,
                None if covered < total => {
                    return Err(KernelError::OutputLength { out: norms.len(), wanted: total })
                }
                None => {}
            }
            norms
        }
        (_, None) => return Err(KernelError::OutputLength { out: 0, wanted: total }),
    };
    if let Some(keys) = keys {
        check_keys(keys, total)?;
    }
    if k == 0 || k > searched {
        return Ok(None);
    }

    let mut smallest = Smallest { k, heap: BinaryHeap::with_capacity(k) };
    // (position, lower limit) of the rows the threshold of their block did not rule out
    let mut kept: Vec<(u32, f64)> = Vec::new();
    let mut sequential = [0u32; BLOCK];
    let mut fast = [0.0f32; BLOCK];
    let mut lower = [0.0f64; BLOCK];
    for start in (0..searched).step_by(BLOCK) {
        let len = BLOCK.min(searched - start);
        let ids = match keys {
            Some(keys) => &keys[start..start + len],
            None => {
                for (i, id) in sequential.iter_mut().enumerate() {
                    *id = (start + i) as u32;
                }
                &sequential[..len]
            }
        };
        fill(isa, data, dim, ids, query, metric, &mut fast[..len]);
        for i in 0..len {
            let norm = if metric == Metric::L2 { 0.0 } else { norms[ids[i] as usize] };
            let (low, up) = limits(fast[i], norm, metric, bound);
            lower[i] = low;
            smallest.offer(up);
        }
        let running = smallest
            .kth()
            .map(|kth| threshold_of(kth, metric, bound))
            .filter(|t| t.is_finite())
            .unwrap_or(f64::INFINITY);
        for (i, &low) in lower[..len].iter().enumerate() {
            if low <= running {
                kept.push(((start + i) as u32, low));
            }
        }
    }
    let threshold = match smallest.kth().map(|kth| threshold_of(kth, metric, bound)) {
        Some(t) if t.is_finite() => t,
        _ => return Ok(None),
    };
    let positions = kept.into_iter().filter(|&(_, low)| low <= threshold).map(|(p, _)| p).collect();
    Ok(Some(Candidates { positions, threshold }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::{fast_gather, row_norms};
    use crate::simd::available_isas;

    /// Small integers, huge values, subnormals, zeros and infinities, so that ties, overflow and underflow occur.
    fn awkward(n: usize, seed: u64) -> Vec<f32> {
        let mut s = seed;
        (0..n)
            .map(|_| {
                s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                let small = ((s >> 40) % 5) as f32 - 2.0;
                match (s >> 17) % 97 {
                    0 => 3.0e38,
                    1 => -3.0e38,
                    2 => 1.0e-42,
                    3 => f32::INFINITY,
                    4..=9 => small * 1.0e19,
                    _ => small,
                }
            })
            .collect()
    }

    /// The definition, as `annex.kernel._candidates` states it: every value first, then the threshold, then the rows.
    fn by_definition(
        fast: &[f32],
        ids: &[u32],
        norms: &[f64],
        metric: Metric,
        k: usize,
        bound: Bound,
    ) -> Option<Candidates> {
        let all: Vec<(f64, f64)> = fast
            .iter()
            .zip(ids)
            .map(|(&f, &id)| limits(f, norms[id as usize], metric, bound))
            .collect();
        let mut uppers: Vec<f64> = all.iter().map(|l| l.1).filter(|u| !u.is_nan()).collect();
        uppers.sort_by(f64::total_cmp);
        let threshold = threshold_of(*uppers.get(k - 1)?, metric, bound);
        threshold.is_finite().then(|| Candidates {
            positions: (0..ids.len() as u32).filter(|&i| all[i as usize].0 <= threshold).collect(),
            threshold,
        })
    }

    #[test]
    fn every_kernel_keeps_the_rows_its_own_fast_values_call_for() {
        let bound = Bound { g: 1.0e-5, a: 1.0e-28, qnorm: 3.0 };
        let mut pruned = 0;
        for (dim, rows) in [(1usize, 700usize), (7, 300), (33, 900), (128, 1100)] {
            for seed in 0..4u64 {
                let mut data = awkward(rows * dim, seed * 31 + dim as u64);
                if seed % 2 == 0 {
                    // no overflow: the bound then rules rows out, and ties stay
                    for v in &mut data {
                        if v.abs() > 1.0e6 || v.is_infinite() {
                            *v = 1.0;
                        }
                    }
                }
                let query: Vec<f32> = data[dim * 3..dim * 4].to_vec();
                let mut norms = vec![0.0f64; rows];
                row_norms(&data, dim, &mut norms).unwrap();
                norms[5] = f64::INFINITY;
                let every: Vec<u32> = (0..rows as u32).collect();
                let some: Vec<u32> = every.iter().copied().filter(|i| i % 3 == 1).collect();
                for isa in available_isas() {
                    for metric in [Metric::L2, Metric::Cosine, Metric::Dot] {
                        for keys in [None, Some(&some[..])] {
                            let ids = keys.unwrap_or(&every);
                            let mut fast = vec![0.0f32; ids.len()];
                            fast_gather(isa, &data, dim, ids, &query, metric, &mut fast).unwrap();
                            for k in [1, 2, 10, 300, ids.len() - 1, ids.len()] {
                                let got = candidates(
                                    isa,
                                    &data,
                                    dim,
                                    keys,
                                    &query,
                                    Some(&norms),
                                    metric,
                                    k,
                                    bound,
                                )
                                .unwrap();
                                let want = by_definition(&fast, ids, &norms, metric, k, bound);
                                pruned += usize::from(
                                    want.as_ref().is_some_and(|c| c.positions.len() < ids.len()),
                                );
                                assert_eq!(
                                    got, want,
                                    "{isa:?} {metric:?} dim={dim} seed={seed} k={k}"
                                );
                            }
                        }
                    }
                }
            }
        }
        assert!(pruned > 100, "{pruned}");
    }

    #[test]
    fn keys_and_norms_out_of_range_are_refused() {
        let data = [0.0f32; 12];
        let q = [0.0f32; 3];
        let bound = Bound { g: 0.0, a: 0.0, qnorm: 0.0 };
        let run = |keys: Option<&[u32]>, norms: Option<&[f64]>, metric| {
            candidates(Isa::Scalar, &data, 3, keys, &q, norms, metric, 1, bound)
        };
        assert!(run(Some(&[4]), None, Metric::L2).is_err());
        assert!(run(Some(&[3]), Some(&[1.0; 3]), Metric::Dot).is_err());
        assert!(run(None, Some(&[1.0; 3]), Metric::Dot).is_err());
        assert!(run(None, None, Metric::Cosine).is_err());
        assert!(run(Some(&[0, 3]), None, Metric::L2).is_ok());
    }

    #[test]
    fn round_up_never_goes_below() {
        for x in [1.0, 1.0 + 1.0e-12, 0.1, 3.0e38, 1.0e-46, 1.0e39] {
            let y = round_up_f32(x);
            assert!(f64::from(y) >= x, "{x}");
        }
        assert_eq!(round_up_f32(1.0), 1.0);
    }
}
