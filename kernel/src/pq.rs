//! Distances by product quantisation: a port of `ProductQuantizer.adc` and `sdc_many` (`annex.index.pq`).
//!
//! Only the lookups and the sums are here. The tables and the codes come from NumPy, whose matrix products differ in
//! their last bits from one BLAS to another: made there, they are the ones the Python graph uses, whatever the machine.
//! What is left is a sum of table entries, rounded to f32 after each sub-space in order, and the same everywhere.

use crate::core::Metric;
use crate::graph::GraphError;

/// Rows summed side by side: each keeps its own chain of additions, whose latency the others hide.
const LANES: usize = 4;

/// What a graph over a product-quantised space reads in place of vectors.
#[derive(Clone, Copy)]
pub struct Pq<'a> {
    /// `m` codes for each row.
    pub codes: &'a [u8],
    pub m: usize,
    /// Centroids of a sub-space.
    pub k: usize,
    /// `(m, k)`: from the vector a walk goes with to each centroid. Empty in a call that makes no walk.
    pub table: &'a [f32],
    /// Set if the codes are all that is kept of a row; if not, two rows are measured by their vectors.
    pub only: Option<CodesOnly<'a>>,
}

#[derive(Clone, Copy)]
pub struct CodesOnly<'a> {
    /// `(m, k, dim / m)`: the centroids.
    pub books: &'a [f32],
    /// `(m, k, k)`: between the centroids of a sub-space. An L2 table need not be symmetric in its last bits.
    pub pairs: &'a [f32],
}

impl<'a> Pq<'a> {
    /// The number of rows there are codes for, if the shapes fit each other and `dim`.
    pub(crate) fn check(&self, dim: usize, walks: bool) -> Result<usize, GraphError> {
        let (m, k) = (self.m, self.k);
        // checked: a product that wraps would let an empty array pass for the right length
        let size = |n: usize| m.checked_mul(k).and_then(|mk| mk.checked_mul(n));
        let fits = m > 0
            && dim.is_multiple_of(m)
            && self.codes.len().is_multiple_of(m)
            && (!walks || (k > 0 && size(1) == Some(self.table.len())))
            && self.only.is_none_or(|o| {
                k > 0 && k.checked_mul(dim) == Some(o.books.len()) && size(k) == Some(o.pairs.len())
            });
        if fits {
            Ok(self.codes.len() / m)
        } else {
            Err(GraphError::Shape("the quantiser's arrays do not fit the graph".into()))
        }
    }

    /// The centroid a code names. `annex` writes none out of range; one from another caller must not panic a thread that
    /// holds the graph's lock.
    #[inline]
    fn centroid(&self, code: u8) -> usize {
        usize::from(code).min(self.k - 1)
    }

    #[inline]
    fn code(&self, key: u32) -> &'a [u8] {
        let s = key as usize * self.m;
        &self.codes[s..s + self.m]
    }

    /// From the vector of `table` to each of `keys` (ADC).
    pub(crate) fn adc(&self, metric: Metric, keys: &[u32], out: &mut [f64]) {
        self.add_up(metric, self.table, |s| s * self.k, keys, out);
    }

    /// From row `a` to each of `keys` (SDC).
    pub(crate) fn sdc(
        &self,
        only: CodesOnly<'_>,
        metric: Metric,
        a: u32,
        keys: &[u32],
        out: &mut [f64],
    ) {
        let code = self.code(a);
        let line = |s: usize| (s * self.k + self.centroid(code[s])) * self.k;
        self.add_up(metric, only.pairs, line, keys, out);
    }

    /// For each of `keys`, the sum of the entries its codes name: one of the `k` at `line(s)` for each sub-space `s`.
    #[inline]
    fn add_up(
        &self,
        metric: Metric,
        table: &[f32],
        line: impl Fn(usize) -> usize,
        keys: &[u32],
        out: &mut [f64],
    ) {
        let base = if metric == Metric::Cosine { 1.0f32 } else { 0.0 };
        for (ks, slots) in keys.chunks(LANES).zip(out.chunks_mut(LANES)) {
            let codes: [&[u8]; LANES] = std::array::from_fn(|i| self.code(ks[i.min(ks.len() - 1)]));
            let mut sums = [0.0f32; LANES];
            for s in 0..self.m {
                let at = line(s);
                let entries = &table[at..at + self.k];
                for (sum, code) in sums.iter_mut().zip(&codes) {
                    *sum += entries[self.centroid(code[s])];
                }
            }
            for (slot, sum) in slots.iter_mut().zip(sums) {
                *slot = f64::from(sum + base);
            }
        }
    }

    /// The vector that the codes of `key` stand for.
    pub(crate) fn decode(&self, only: CodesOnly<'_>, key: u32, dim: usize) -> Vec<f32> {
        let width = dim / self.m;
        let centroid = |(s, &c): (usize, &u8)| {
            let at = (s * self.k + self.centroid(c)) * width;
            &only.books[at..at + width]
        };
        self.code(key).iter().enumerate().flat_map(centroid).copied().collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_sum_is_rounded_to_f32_after_each_sub_space_in_order() {
        // 1 + 2^-24 rounds back to 1 in f32, twice; in f64, or with the small ones first, it would not
        let h = 2.0f32.powi(-24);
        let table = [1.0, 7.0, h, 7.0, h, 7.0];
        let pq = Pq { codes: &[0, 0, 0, 1, 1, 1], m: 3, k: 2, table: &table, only: None };
        let mut out = [0.0; 5];
        pq.adc(Metric::L2, &[0, 1, 0, 1, 0], &mut out);
        assert_eq!(out, [1.0, 21.0, 1.0, 21.0, 1.0]);
        pq.adc(Metric::Cosine, &[0], &mut out[..1]);
        assert_eq!(out[0], 2.0);
    }

    #[test]
    fn a_pair_is_read_in_the_order_it_is_asked_for() {
        let pairs = [0.0, 1.0, 2.0, 0.0]; // one sub-space: 0 to 1 is 1, 1 to 0 is 2
        let only = CodesOnly { books: &[5.0, 6.0], pairs: &pairs };
        let pq = Pq { codes: &[0, 1], m: 1, k: 2, table: &[], only: Some(only) };
        let mut out = [0.0];
        pq.sdc(only, Metric::Dot, 0, &[1], &mut out);
        assert_eq!(out, [1.0]);
        pq.sdc(only, Metric::Dot, 1, &[0], &mut out);
        assert_eq!(out, [2.0]);
        assert_eq!(pq.decode(only, 1, 1), [6.0]);
        assert!(pq.check(1, false).is_ok() && pq.check(1, true).is_err());
    }
}
