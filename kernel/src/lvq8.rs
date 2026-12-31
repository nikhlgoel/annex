//! S5 prototype (limit L43): an 8-bit copy of the rows that lets the layer-0 beam search skip the exact distance of a
//! neighbour it would reject anyway, **without changing a single bit of what the search returns**.
//!
//! Compiled only with the cargo feature `s5` (off by default). The comments here name the step of the error-bound
//! proof that each line implements.
//!
//! # The code of a row
//! A row `x` (f32, `d` values) is stored as `d` bytes `c_i` and four f64 numbers:
//! * `step`, a power of two, and `a = step * L` for an integer `L` with `|L| < 2^52`; the reconstruction is
//!   `x_hat_i = a + step * c_i = step * (L + c_i)`, a value that is **exact** in f64 (an integer below `2^53` times a power
//!   of two), so `x_hat` is a well-defined real vector and nothing about it is rounded;
//! * `eps >= ||x - x_hat||_2`, rounded up (steps B1-B3 of the notes);
//! * `aux`: for L2 a lower bound of `||x_hat||^2`, for cosine and dot an upper bound of `||x||_2`.
//!
//! # The query
//! The query is split as `q = s * k + r` with `s` a power of two and `k` integers with `|k_i| <= K(d)`, so that the
//! integer dot product `KC = sum k_i c_i` cannot overflow an i32 and is **exact in any summation order** (step Q2). Then
//! `q . c = s * KC + r . c` and `r . c <= 255 * sum max(r_i, 0)` because `0 <= c_i <= 255`.
//!
//! # The skip
//! From `KC` and a handful of f64 operations, [`Lvq8::skip`] decides whether the canonical distance
//! ([`crate::core::canon_distance`], a sequential f64 sum) is certainly `>= worst`. Every floating-point step is covered
//! by an explicit allowance: the `gamma_n` factors of the sequential sums, a relative allowance `KAPPA` and an absolute
//! one `TAU` for the per-candidate evaluation, and directed `next_up` / `next_down` after the steps whose rounding
//! direction matters. A NaN or an infinity anywhere makes the comparison false, so it never causes a skip.

use crate::core::Metric;

/// Unit roundoff of f64, `u = 2^-53`.
const U: f64 = 1.0 / 9_007_199_254_740_992.0;
/// `2u = 2^-52`, the spacing of f64 just above 1.
const ULP1: f64 = 2.0 * U;
/// Relative allowance for the rounding of the per-candidate evaluation: `128 u`. The proof needs at most `8 u` (notes,
/// step E); the rest is slack that costs about `1e-14` of relative tightness.
const KAPPA: f64 = 128.0 * U;
/// Absolute allowance for underflow in the per-candidate evaluation (each product can lose at most `2^-1075`).
const TAU: f64 = 1.0e-300;
/// The largest `|L|` accepted, so that `L + c` (with `0 <= c <= 255`) stays an integer below `2^53`, exact in f64.
const L_MAX: f64 = 4_503_599_627_370_496.0; // 2^52

/// Which rounding allowances are applied. Production always uses [`Margins::FULL`]; the others exist so that a test
/// can show that the adversarial data really needs the allowances (the margin test).
#[derive(Clone, Copy, Debug)]
pub struct Margins {
    /// Apply `next_up` / `next_down` after the steps whose rounding direction matters.
    directed: bool,
    /// Apply the `gamma_n` factors of the sequential sums (row code, query, and the canonical distance itself).
    gamma: bool,
    /// Relative allowance of the per-candidate evaluation.
    kappa: f64,
    /// Absolute allowance of the per-candidate evaluation.
    tau: f64,
}

impl Margins {
    /// Every allowance (the only setting the search uses).
    pub const FULL: Margins = Margins { directed: true, gamma: true, kappa: KAPPA, tau: TAU };
    /// No allowance at all: the bound computed in plain round-to-nearest. Unsound; for tests only.
    #[cfg(test)]
    pub(crate) const NONE: Margins =
        Margins { directed: false, gamma: false, kappa: 0.0, tau: 0.0 };
}

#[inline(always)]
fn up(x: f64, m: Margins) -> f64 {
    if m.directed {
        x.next_up()
    } else {
        x
    }
}

#[inline(always)]
fn down(x: f64, m: Margins) -> f64 {
    if m.directed {
        x.next_down()
    } else {
        x
    }
}

/// An upper bound of `v / (1 - u)^k` for a computed `v >= 0` (notes, lemma R): `next_up(v * (1 + (k + 1) 2^-52))`.
#[inline]
fn inflate(v: f64, k: usize, m: Margins) -> f64 {
    if !m.gamma {
        return v;
    }
    up(v * (1.0 + (k as f64 + 1.0) * ULP1), m)
}

/// A lower bound of `v * (1 - u)^k` for a computed `v >= 0` (notes, lemma R): `next_down(v * (1 - (k + 1) 2^-52))`.
#[inline]
fn deflate(v: f64, k: usize, m: Margins) -> f64 {
    if !m.gamma {
        return v;
    }
    down(v * (1.0 - (k as f64 + 1.0) * ULP1), m)
}

/// `2^e` for `-1074 <= e <= 1023`.
fn pow2(e: i32) -> f64 {
    debug_assert!((-1074..=1023).contains(&e));
    if e >= -1022 {
        f64::from_bits(((e + 1023) as u64) << 52)
    } else {
        f64::from_bits(1u64 << (e + 1074))
    }
}

/// The smallest power of two `>= v`, for a finite `v > 0` (infinity if that overflows).
fn pow2_ceil(v: f64) -> f64 {
    debug_assert!(v > 0.0 && v.is_finite());
    let bits = v.to_bits();
    let exp = ((bits >> 52) & 0x7ff) as i32;
    if exp == 0 {
        let mut p = pow2(-1074);
        while p < v {
            p *= 2.0;
        }
        return p;
    }
    if bits & ((1u64 << 52) - 1) == 0 {
        v
    } else if exp + 1 >= 0x7ff {
        f64::INFINITY
    } else {
        f64::from_bits(((exp + 1) as u64) << 52)
    }
}

/// The spacing of f32 at a nonzero f32 `v`: a power of two that divides `v` exactly (`v / ulp` is an integer below `2^24`).
fn f32_ulp(v: f32) -> f64 {
    let exp = ((v.to_bits() >> 23) & 0xff) as i32;
    if exp == 0 {
        pow2(-149)
    } else {
        pow2(exp - 127 - 23)
    }
}

/// The f64 numbers stored with each row's code.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RowParams {
    /// `step * L`, exact.
    pub a: f64,
    /// A power of two.
    pub step: f64,
    /// `>= ||x - x_hat||_2`; infinity for a row that cannot be bounded (it then never skips).
    pub eps: f64,
    /// L2: `<= ||x_hat||^2`. Cosine and dot: `>= ||x||_2`.
    pub aux: f64,
    /// Cosine: `(||x_hat||^2 - ||x||^2) / 2`, for the code walk's estimate only; 0 otherwise. Without it the error of
    /// `1 - q . x_hat` grows with `eps`, not with `eps` times the distance, and reorders near rows.
    pub tilt: f64,
}

/// Counters of a search with the skip.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SkipStats {
    /// Neighbour evaluations the algorithm made (what `distance_calls` counts on layer 0).
    pub evaluations: u64,
    /// Of those, the ones decided by the bound alone: no float32 row read, no canonical distance computed.
    pub skipped: u64,
    /// Evaluations made while the result set was not yet full, where no skip is allowed.
    pub not_full: u64,
}

/// A code whose squared error is above this share of the squared distance is not walked by.
const COARSE: f64 = 0.01;

/// `eps * eps` for the walk's guard, never a subnormal. A row that is stored exactly has an `eps` of about 2e-162, not
/// zero (`next_up` of zero, then of its root), and an x86 core spends over a hundred cycles producing its square: on
/// whole-number data, where every row is exact, that was a quarter of the walk. The floor is below any real error.
#[inline(always)]
fn squared_error(eps: f64) -> f64 {
    let e = eps.max(1e-150);
    e * e
}

/// The 8-bit copy of a matrix, for one metric.
pub struct Lvq8 {
    dim: usize,
    metric: Metric,
    codes: Vec<u8>,
    params: Vec<RowParams>,
    /// False when any value of the matrix is NaN or infinite. Such a matrix never skips at all: one NaN distance
    /// anywhere in a search breaks the argument that the worst result never grows (found by the independent review:
    /// the NaN row enters the result set, the pop then removes a finite maximum, `worst` becomes NaN, and every later
    /// neighbour passes `dd >= NaN == false`, including ones the skip had rightly dropped against the earlier worst).
    all_finite: bool,
}

impl Lvq8 {
    /// Encode every row of a row-major `(rows, dim)` matrix. Rows with a NaN or an infinity get `eps = inf` and never
    /// skip, and a matrix with any such value disables the skip for every row (see the `all_finite` field).
    pub fn build(data: &[f32], dim: usize, metric: Metric) -> Lvq8 {
        Self::build_with(data, dim, metric, Margins::FULL)
    }

    /// [`Lvq8::build`] with chosen allowances (tests only use anything but [`Margins::FULL`]).
    pub(crate) fn build_with(data: &[f32], dim: usize, metric: Metric, m: Margins) -> Lvq8 {
        assert!(dim > 0, "dim must be positive");
        let rows = data.len() / dim;
        let mut codes = vec![0u8; rows * dim];
        let mut params = Vec::with_capacity(rows);
        for (x, code) in data.chunks_exact(dim).zip(codes.chunks_exact_mut(dim)) {
            params.push(encode_row(x, code, metric, m));
        }
        let all_finite = data.iter().all(|v| v.is_finite());
        Lvq8 { dim, metric, codes, params, all_finite }
    }

    /// Encode `row` as row `key`, keeping the copy in step with a matrix that changes one row at a time. Rows between
    /// the last one and `key` are zero rows, as they are in the matrix.
    pub fn set_row(&mut self, key: u32, row: &[f32]) {
        assert_eq!(row.len(), self.dim, "row width");
        let k = key as usize;
        if k >= self.params.len() {
            let mut code = vec![0u8; self.dim];
            let zero = encode_row(&vec![0.0; self.dim], &mut code, self.metric, Margins::FULL);
            self.codes.resize((k + 1) * self.dim, 0); // the code of a zero row is all zeros
            self.params.resize(k + 1, zero);
        }
        let at = k * self.dim;
        self.params[k] =
            encode_row(row, &mut self.codes[at..at + self.dim], self.metric, Margins::FULL);
        self.all_finite &= row.iter().all(|v| v.is_finite()); // never back to true: only a full build knows
    }
    /// Drop what is stored about row `key`: it is never skipped until [`Lvq8::set_row`] encodes it again.
    pub fn forget_row(&mut self, key: u32) {
        let k = key as usize;
        if k < self.params.len() {
            let code = &mut self.codes[k * self.dim..(k + 1) * self.dim];
            code.fill(0); // a NaN row is refused before anything is written to its code
            self.params[k] =
                encode_row(&vec![f32::NAN; self.dim], code, self.metric, Margins::FULL);
        }
    }

    /// The row width.
    pub fn dim(&self) -> usize {
        self.dim
    }
    /// The metric the code was built for.
    pub fn metric(&self) -> Metric {
        self.metric
    }
    /// Rows encoded.
    pub fn rows(&self) -> usize {
        self.params.len()
    }
    /// Whether every value of the encoded matrix is finite; when false, [`Lvq8::skip`] is always false.
    pub fn all_finite(&self) -> bool {
        self.all_finite
    }
    /// Bytes stored per row: the code and the four f64 numbers.
    pub fn bytes_per_row(&self) -> usize {
        self.dim + std::mem::size_of::<RowParams>()
    }
    /// The numbers stored for `key`.
    pub fn params(&self, key: u32) -> RowParams {
        self.params[key as usize]
    }
    /// The code of `key`.
    pub fn code(&self, key: u32) -> &[u8] {
        let s = key as usize * self.dim;
        &self.codes[s..s + self.dim]
    }

    /// Start fetching the code and the numbers of `key` (a hint; no effect on results).
    #[inline]
    pub fn prefetch(&self, key: u32) {
        #[cfg(target_arch = "x86_64")]
        {
            use std::arch::x86_64::{_mm_prefetch, _MM_HINT_T0};
            let k = key as usize;
            if k < self.params.len() {
                let code = self.codes[k * self.dim..].as_ptr();
                let mut off = 0;
                while off < self.dim {
                    // SAFETY: a prefetch is a hint and never faults; the address is inside the code row.
                    unsafe { _mm_prefetch::<_MM_HINT_T0>(code.wrapping_add(off).cast::<i8>()) };
                    off += 64;
                }
                // SAFETY: as above.
                unsafe { _mm_prefetch::<_MM_HINT_T0>((&raw const self.params[k]).cast::<i8>()) };
            }
        }
        #[cfg(target_arch = "aarch64")]
        {
            let k = key as usize;
            if k < self.params.len() {
                let code = self.codes[k * self.dim..].as_ptr();
                for off in (0..self.dim).step_by(64) {
                    prefetch_line(code.wrapping_add(off));
                }
                prefetch_line(&raw const self.params[k]);
            }
        }
        #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
        let _ = key;
    }

    /// Whether [`Lvq8::estimate`] means anything: every row and the query are finite.
    pub fn can_estimate(&self, prep: &QueryPrep) -> bool {
        self.all_finite && prep.ok
    }

    /// An estimate of the canonical distance from the codes alone, for ordering a walk. An exact integer dot product
    /// and a few f64 operations in a fixed order, so every CPU gets the same bits; the answers are rescored.
    #[inline]
    pub fn estimate(&self, prep: &QueryPrep, key: u32) -> f64 {
        let p = &self.params[key as usize];
        let dot = p.a * prep.sq + (p.step * prep.s) * f64::from(dot_codes(&prep.k, self.code(key)));
        match prep.metric {
            Metric::L2 => prep.q2_lo + p.aux - 2.0 * dot,
            Metric::Cosine => 1.0 - dot + p.tilt,
            Metric::Dot => -dot,
        }
    }

    /// What a walk goes by for row `key`: the estimate, or `None` when the code is too coarse beside the distance it
    /// stands for (a row whose values span far more than what sets it apart, such as a latitude beside a longitude, or
    /// a forgotten row, `eps = inf`). The walk then computes that one distance exactly.
    #[inline]
    pub fn walk_estimate(&self, prep: &QueryPrep, key: u32) -> Option<f64> {
        let (est, fine) = self.walk_value(prep, key);
        fine.then_some(est)
    }

    /// [`Lvq8::walk_estimate`] without the branch: the estimate, and whether the walk may go by it.
    #[inline]
    pub fn walk_value(&self, prep: &QueryPrep, key: u32) -> (f64, bool) {
        let p = &self.params[key as usize];
        let est = self.estimate(prep, key);
        // the estimate takes q . x_hat as `a sum q + step s (k . code)`: it leaves out step (r . code), about step * `off`
        let (rows, query) = (squared_error(p.eps), p.step * prep.off);
        let (err, scale) = match prep.metric {
            Metric::L2 => (rows + 2.0 * query, est),
            Metric::Cosine => (rows + 2.0 * query, 2.0 * est), // the squared distance of the unit vectors
            Metric::Dot => (rows + query, p.aux * p.aux),
        };
        (est, err < COARSE * scale) // false for a NaN, a negative estimate and a forgotten row (inf < inf)
    }

    /// Whether the canonical distance from the prepared query to row `key` is certainly `>= thr.worst`, so that the
    /// beam search, which rejects a neighbour when its distance is `>= worst`, would reject it. Never true on a NaN.
    #[inline]
    pub fn skip(&self, prep: &QueryPrep, key: u32, thr: &Threshold) -> bool {
        if !self.all_finite || !prep.ok || !thr.live {
            return false;
        }
        let p = &self.params[key as usize];
        let kc = dot_codes(&prep.k, self.code(key));
        let m = prep.m;
        // Step E: an upper bound `v` of `q . x_hat` (L2), or of the canonical raw dot product (cosine, dot).
        let t1 = p.a * prep.sq;
        let t2 = (p.step * prep.s) * f64::from(kc); // exact: a power of two times an integer below 2^31
        let t3 = p.a.abs() * prep.esq;
        let t4 = p.step * prep.c3;
        match prep.metric {
            Metric::L2 => {
                let sum = ((t1 + t2) + t3) + t4;
                let mag = ((t1.abs() + t2.abs()) + t3) + t4;
                let v = up(sum + (mag * m.kappa + m.tau), m);
                // Step L: a lower bound of ||q - x_hat||^2 = ||q||^2 + ||x_hat||^2 - 2 q . x_hat.
                let base = prep.q2_lo + p.aux;
                let ac = base - 2.0 * v;
                let mag2 = base + 2.0 * v.abs();
                let a_low = down(ac - (mag2 * m.kappa + m.tau), m);
                // Step T: ||q - x_hat|| >= eps + w  =>  ||q - x|| >= w  =>  canonical >= F w^2 >= worst.
                let t = up(p.eps + thr.w, m);
                a_low >= up(t * t, m)
            }
            Metric::Cosine | Metric::Dot => {
                let t5 = p.eps * prep.nq;
                let t6 = p.aux * prep.gnq;
                let sum = ((((t1 + t2) + t3) + t4) + t5) + t6;
                let mag = ((((t1.abs() + t2.abs()) + t3) + t4) + t5) + t6;
                let v = up(sum + (mag * m.kappa + m.tau), m);
                // Step D: the canonical distance is fl(1 - P) or -P with P <= v; rounding is monotone.
                let lb = if prep.metric == Metric::Dot { -v } else { 1.0 - v };
                lb >= thr.worst
            }
        }
    }
}

/// Step B: the code of one row.
fn encode_row(x: &[f32], code: &mut [u8], metric: Metric, m: Margins) -> RowParams {
    let d = x.len();
    let unusable = RowParams {
        a: 0.0,
        step: 1.0,
        eps: f64::INFINITY,
        aux: if metric == Metric::L2 { 0.0 } else { f64::INFINITY },
        tilt: 0.0,
    };
    code.fill(0);
    if x.iter().any(|v| !v.is_finite()) {
        return unusable;
    }
    let lo = x.iter().copied().fold(f32::INFINITY, f32::min);
    let hi = x.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let (lo, hi) = (f64::from(lo), f64::from(hi));
    let range = hi - lo;
    let mut step = if range > 0.0 {
        pow2_ceil(range / 254.0)
    } else if lo == 0.0 {
        1.0
    } else {
        f32_ulp(lo as f32)
    };
    // The rounding of `range` only affects how good the code is, never soundness (eps is measured below), but keep
    // the intended property `lo' + 254 step >= hi` so that no code has to be clamped.
    while range > 0.0 && step * 254.0 < range {
        step *= 2.0;
    }
    let l = (lo / step).floor();
    if l.is_nan() || l.abs() > L_MAX || !step.is_finite() {
        return unusable;
    }
    for (c, &v) in code.iter_mut().zip(x) {
        let t = (f64::from(v) / step - l).round();
        *c = t.clamp(0.0, 255.0) as u8;
    }
    // B1: x_hat_i = step * (L + c_i) is exact (an integer below 2^53 times a power of two, inside the normal range).
    let a = step * l;
    let (mut e2, mut r0, mut x2) = (0.0f64, 0.0f64, 0.0f64);
    for (&c, &v) in code.iter().zip(x) {
        let xh = step * (l + f64::from(c));
        let xv = f64::from(v);
        let e = xv - xh;
        e2 += e * e;
        r0 += xh * xh;
        x2 += xv * xv;
    }
    // B2: ||x - x_hat||^2 <= e2 / (1 - u)^(d + 2) (difference, square, d - 1 additions; no underflow, see notes).
    let eps = up(inflate(e2, d + 2, m).sqrt(), m);
    let aux = match metric {
        // B3: ||x_hat||^2 >= r0 (1 - u)^d (square rounded, d - 1 additions).
        Metric::L2 => deflate(r0, d, m),
        // B4: ||x||^2 <= x2 / (1 - u)^(d - 1) (squares of f32 are exact in f64).
        Metric::Cosine | Metric::Dot => up(inflate(x2, d, m).sqrt(), m),
    };
    let tilt = if metric == Metric::Cosine { 0.5 * (r0 - x2) } else { 0.0 };
    RowParams { a, step, eps, aux, tilt }
}

/// The largest `|k_i|` for `d` dimensions: `d * K * 255 < 2^31`, so the exact sum of `k_i c_i` fits an i32.
fn k_max(d: usize) -> i32 {
    let k = (i32::MAX as usize) / (255 * d.max(1));
    k.min(i16::MAX as usize) as i32
}

/// What the skip needs from a query, computed once per query (step Q of the notes).
pub struct QueryPrep {
    /// False if the query cannot be bounded (non-finite, zero width, dimension too large): then nothing is skipped.
    ok: bool,
    metric: Metric,
    /// `k_i`, the integer part of the split `q = s k + r`.
    k: Vec<i16>,
    /// A power of two.
    s: f64,
    /// `sum q_i` as computed (sequential f64).
    sq: f64,
    /// `>= |sum q_i - sq|`.
    esq: f64,
    /// `>= 255 * sum max(r_i, 0)`.
    c3: f64,
    /// The most `|r . code|` can be, codes being 0 to 255: for the code walk's guard only. No typical-case estimate:
    /// on data in whole steps the rounding errors line up with the codes of the near rows, so they do not cancel.
    off: f64,
    /// L2: `<= ||q||^2`.
    q2_lo: f64,
    /// Cosine, dot: `>= ||q||_2`.
    nq: f64,
    /// Cosine, dot: `>= gamma_(d-1) ||q||_2`, the rounding of the canonical sum per unit of `||x||`.
    gnq: f64,
    /// L2: `F = 1 - (d + 3) 2^-52 <= (1 - u)^(d + 2)`: the canonical sum is at least `F` times the exact distance.
    f_canon: f64,
    m: Margins,
}

/// The per-expansion part of the test: computed once from the current worst distance.
pub struct Threshold {
    live: bool,
    worst: f64,
    /// L2: `w >= sqrt(worst / F)`.
    w: f64,
}

impl QueryPrep {
    /// Prepare a query for [`Lvq8::skip`].
    pub fn new(q: &[f32], metric: Metric) -> QueryPrep {
        Self::with(q, metric, Margins::FULL)
    }

    /// [`QueryPrep::new`] with chosen allowances (tests only use anything but [`Margins::FULL`]).
    pub(crate) fn with(q: &[f32], metric: Metric, m: Margins) -> QueryPrep {
        let d = q.len();
        let kmax = k_max(d);
        let mut p = QueryPrep {
            ok: false,
            metric,
            k: vec![0; d],
            s: 1.0,
            sq: 0.0,
            esq: 0.0,
            c3: 0.0,
            off: 0.0,
            q2_lo: 0.0,
            nq: 0.0,
            gnq: 0.0,
            f_canon: if m.gamma { 1.0 - (d as f64 + 3.0) * ULP1 } else { 1.0 },
            m,
        };
        if d == 0 || kmax < 1 || d as f64 * ULP1 > 0.25 || q.iter().any(|v| !v.is_finite()) {
            return p;
        }
        // Q1: s a power of two with max|q_i| <= K s; k_i = round(q_i / s) (q_i / s is exact), clamped to [-K, K].
        let maxabs = q.iter().fold(0.0f64, |acc, &v| acc.max(f64::from(v).abs()));
        let kf = f64::from(kmax);
        let mut s = if maxabs > 0.0 { pow2_ceil(maxabs / kf) } else { 1.0 };
        while s * kf < maxabs {
            s *= 2.0;
        }
        let (mut sq, mut a1, mut q2, mut rp) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
        let mut rs = 0.0f64;
        for (ki, &v) in p.k.iter_mut().zip(q) {
            let qv = f64::from(v);
            let kv = (qv / s).round().clamp(-kf, kf);
            *ki = kv as i16;
            // Q3: r_i = q_i - s k_i, with s k_i exact; the subtraction is rounded at most once.
            let r = qv - s * kv;
            rp += r.max(0.0);
            rs += r;
            sq += qv;
            a1 += qv.abs();
            q2 += qv * qv;
        }
        p.s = s;
        p.sq = sq;
        // Q4: |sum q - sq| <= gamma_(d-1) sum|q_i| <= d 2^-52 * a1 / (1 - u)^(d-1).
        p.esq = if m.gamma { up(inflate(a1, d, m) * (d as f64 * ULP1), m) } else { 0.0 };
        // Q3: sum max(r_i, 0) <= rp / (1 - u)^d (one rounding per r_i, d - 1 additions of non-negative terms).
        p.c3 = up(255.0 * inflate(rp, d, m), m);
        // codes are not negative: at most the positive part of r, or the negative one, adds up
        p.off = 255.0 * rp.max(rp - rs);
        // Q5: ||q||^2 between q2 (1 - u)^(d-1) and q2 / (1 - u)^(d-1) (squares of f32 are exact in f64).
        p.q2_lo = deflate(q2, d, m);
        p.nq = up(inflate(q2, d, m).sqrt(), m);
        p.gnq = if m.gamma { up(p.nq * (d as f64 * ULP1), m) } else { 0.0 };
        p.ok = true;
        p
    }

    /// The test for a given worst distance of the (full) result set.
    #[inline]
    pub fn threshold(&self, worst: f64) -> Threshold {
        let m = self.m;
        match self.metric {
            Metric::L2 => {
                // Step T: w >= sqrt(worst / F). A negative or non-finite worst switches the skip off.
                let live = worst.is_finite() && worst >= 0.0;
                let w =
                    if live { up(up(worst / self.f_canon, m).sqrt(), m) } else { f64::INFINITY };
                Threshold { live, worst, w }
            }
            Metric::Cosine | Metric::Dot => {
                Threshold { live: worst.is_finite(), worst, w: f64::INFINITY }
            }
        }
    }
}

/// Ask for the cache line at `p` to be fetched: a hint, with no effect on any result. The x86-64 call sites use
/// `_mm_prefetch`; AArch64 has no stable intrinsic for it.
#[cfg(target_arch = "aarch64")]
#[inline]
pub(crate) fn prefetch_line<T>(p: *const T) {
    // SAFETY: `prfm` is a hint: it reads nothing the program can see and never faults, whatever the address is.
    unsafe {
        std::arch::asm!("prfm pldl1keep, [{p}]", p = in(reg) p, options(nostack, readonly, preserves_flags));
    }
}

// ---------------------------------------------------------------------------------------------
// the integer dot product sum k_i c_i
// ---------------------------------------------------------------------------------------------

/// `sum k_i c_i` in wrapping i32 arithmetic. Wrapping addition is associative, and the exact sum fits an i32
/// (`|k_i| <= K(d)`, see [`k_max`]), so every summation order gives the exact value.
#[inline]
pub fn dot_codes(k: &[i16], c: &[u8]) -> i32 {
    debug_assert_eq!(k.len(), c.len());
    #[cfg(target_arch = "x86_64")]
    if use_avx2() {
        // SAFETY: AVX2 is present (checked once at run time); the function reads only within both slices.
        return unsafe { dot_codes_avx2(k, c) };
    }
    dot_codes_scalar(k, c)
}

/// The portable form of [`dot_codes`].
#[inline]
pub fn dot_codes_scalar(k: &[i16], c: &[u8]) -> i32 {
    let mut s = 0i32;
    for (&a, &b) in k.iter().zip(c) {
        s = s.wrapping_add(i32::from(a) * i32::from(b));
    }
    s
}

#[cfg(target_arch = "x86_64")]
fn use_avx2() -> bool {
    static CHOICE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *CHOICE.get_or_init(|| {
        // ``ANNEX_KERNEL_ISA=scalar`` asks for the reference: these codes decide answers in the code walk
        use crate::simd::{selected_isa, Isa};
        matches!(selected_isa(), Isa::Avx2 | Isa::Avx512) && is_x86_feature_detected!("avx2")
    })
}

/// AVX2 form of [`dot_codes`]: 16 codes widened to i16, `vpmaddwd` (pairs summed to i32, at most
/// `2 * 32767 * 255 < 2^31`, so no lane overflows inside the instruction), wrapping i32 lane sums.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn dot_codes_avx2(k: &[i16], c: &[u8]) -> i32 {
    use std::arch::x86_64::*;
    let n = c.len().min(k.len());
    let mut acc = _mm256_setzero_si256();
    let mut i = 0;
    while i + 16 <= n {
        // SAFETY: i + 16 <= n, so 16 bytes of `c` and 16 i16 of `k` are in bounds.
        let (cv, kv) = unsafe {
            (
                _mm256_cvtepu8_epi16(_mm_loadu_si128(c.as_ptr().add(i).cast::<__m128i>())),
                _mm256_loadu_si256(k.as_ptr().add(i).cast::<__m256i>()),
            )
        };
        acc = _mm256_add_epi32(acc, _mm256_madd_epi16(kv, cv));
        i += 16;
    }
    let s4 = _mm_add_epi32(_mm256_castsi256_si128(acc), _mm256_extracti128_si256::<1>(acc));
    let s2 = _mm_add_epi32(s4, _mm_shuffle_epi32::<0b0100_1110>(s4));
    let s1 = _mm_add_epi32(s2, _mm_shuffle_epi32::<0b1011_0001>(s2));
    let mut s = _mm_cvtsi128_si32(s1);
    while i < n {
        s = s.wrapping_add(i32::from(k[i]) * i32::from(c[i]));
        i += 1;
    }
    s
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::canon_distance;

    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }
        /// Uniform in [-1, 1).
        fn unit(&mut self) -> f64 {
            (self.next() >> 11) as f64 / (1u64 << 53) as f64 * 2.0 - 1.0
        }
        fn below(&mut self, n: u64) -> u64 {
            self.next() % n
        }
    }

    const METRICS: [Metric; 3] = [Metric::L2, Metric::Cosine, Metric::Dot];

    /// Rows of every awkward kind, `dim` wide.
    fn adversarial_rows(rng: &mut Rng, dim: usize, count: usize) -> Vec<f32> {
        let mut out = Vec::with_capacity(dim * count);
        for i in 0..count {
            let kind = i % 12;
            for j in 0..dim {
                let u = rng.unit();
                let v: f32 = match kind {
                    0 => u as f32,                               // plain
                    1 => 0.0,                                    // zero row
                    2 => 3.25,                                   // constant row
                    3 => 1.0f32 + f32::EPSILON * (j % 2) as f32, // differ in the last ulp
                    4 => {
                        if j == 0 {
                            (u * 1e30) as f32
                        } else {
                            (u * 1e-30) as f32
                        }
                    } // huge dynamic range
                    5 => (u * 1e18) as f32,                      // very large (squares near 1e36)
                    6 => (u * 1e-40) as f32,                     // subnormal f32
                    7 => (8_388_608 + rng.below(255)) as f32,    // on a grid, eps = 0, large
                    8 => {
                        if j == 0 {
                            1e6
                        } else {
                            (u * 1e-3) as f32
                        }
                    } // one outlier: eps far above the spread
                    9 => (u * 1e-20) as f32,                     // very small
                    10 => -((8_388_608 + rng.below(255)) as f32), // negative grid
                    _ => ((u * 4.0).round() / 4.0) as f32,       // coarse values, many ties
                };
                out.push(v);
            }
        }
        out
    }

    fn adversarial_queries(rng: &mut Rng, dim: usize, rows: &[f32]) -> Vec<Vec<f32>> {
        let mut qs = Vec::new();
        let n = rows.len() / dim;
        for i in 0..n {
            // a row itself, a row nudged by one ulp, and random queries at several scales
            qs.push(rows[i * dim..(i + 1) * dim].to_vec());
            qs.push(rows[i * dim..(i + 1) * dim].iter().map(|v| v.next_up()).collect());
        }
        for scale in [1e-30f64, 1e-3, 1.0, 1e3, 1e18] {
            for _ in 0..4 {
                qs.push((0..dim).map(|_| (rng.unit() * scale) as f32).collect());
            }
        }
        // queries on the grid of their own split (r = 0) near the large grid rows: the bound is then exact in the reals
        for _ in 0..8 {
            qs.push((0..dim).map(|_| (512 * (rng.below(32_767) as i64 - 16_383)) as f32).collect());
        }
        qs.push(vec![0.0; dim]);
        qs
    }

    /// For every pair, a skip at `worst = next_up(canonical)` (the smallest worst the search would accept the row at)
    /// would be unsound. Returns how many such unsound skips there are, and how many pairs skip at `worst = canonical`.
    fn unsound_skips(margins: Margins, dims: &[usize], seed: u64) -> (usize, usize, usize) {
        let mut rng = Rng(seed);
        let (mut bad, mut tight, mut pairs) = (0, 0, 0);
        for &dim in dims {
            let rows = adversarial_rows(&mut rng, dim, 48);
            let queries = adversarial_queries(&mut rng, dim, &rows);
            for metric in METRICS {
                let lvq = Lvq8::build_with(&rows, dim, metric, margins);
                for q in &queries {
                    let prep = QueryPrep::with(q, metric, margins);
                    for key in 0..lvq.rows() as u32 {
                        let x = &rows[key as usize * dim..(key as usize + 1) * dim];
                        let d = canon_distance(q, x, metric);
                        pairs += 1;
                        if lvq.skip(&prep, key, &prep.threshold(d.next_up())) {
                            bad += 1;
                        }
                        if lvq.skip(&prep, key, &prep.threshold(d)) {
                            tight += 1;
                        }
                    }
                }
            }
        }
        (bad, tight, pairs)
    }

    const DIMS: [usize; 7] = [1, 2, 3, 7, 16, 33, 128];

    #[test]
    fn the_bound_never_skips_a_row_the_search_would_accept() {
        let (bad, tight, pairs) = unsound_skips(Margins::FULL, &DIMS, 0x5eed_5eed);
        assert_eq!(bad, 0, "{bad} unsound skips in {pairs} pairs");
        // the data is not trivially unskippable: many pairs are skipped exactly at worst = their own distance
        assert!(tight > pairs / 50, "only {tight} of {pairs} pairs could ever skip");
    }

    #[test]
    fn without_the_rounding_margin_the_bound_is_unsound_on_this_data() {
        // This is what makes the test above meaningful: on the same generators, the bound computed in plain
        // round-to-nearest, with no allowance, does skip rows the search would accept.
        let (bad, _, pairs) = unsound_skips(Margins::NONE, &DIMS, 0x5eed_5eed);
        assert!(bad > 0, "no unsound skip without the margin in {pairs} pairs: the data does not test the margin");
    }

    #[test]
    fn shrinking_the_allowances_is_caught() {
        // Without the gamma factors, the per-candidate allowance alone has to cover everything; shrunk to 8u (from
        // 128u) it no longer does on these generators. (Removing only the gamma factors, or only KAPPA/TAU, is not
        // caught: each covers the other here; the proof needs both.  prints the whole grid.)
        let shrunk = Margins { directed: true, gamma: false, kappa: 8.0 * U, tau: TAU };
        let (bad, _, pairs) = unsound_skips(shrunk, &DIMS, 0x5eed_5eed);
        assert!(bad > 0, "a shrunk allowance went unnoticed in {pairs} pairs");
        let none_but_directed = Margins { directed: true, gamma: false, kappa: 0.0, tau: 0.0 };
        assert!(unsound_skips(none_but_directed, &DIMS, 0x5eed_5eed).0 > 0);
    }

    /// The whole grid of allowance settings against the generators (a record, not a check).
    #[test]
    #[ignore]
    fn explore_margins() {
        for directed in [false, true] {
            for gamma in [false, true] {
                for kf in [0.0, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 128.0] {
                    let m = Margins {
                        directed,
                        gamma,
                        kappa: kf * U,
                        tau: if kf > 0.0 { TAU } else { 0.0 },
                    };
                    let (bad, tight, pairs) = unsound_skips(m, &DIMS, 0x5eed_5eed);
                    let (bad2, _, _) = unsound_skips(m, &DIMS, 0x1234_5678);
                    println!("EXPLORE directed {directed} gamma {gamma} kappa {kf}u: unsound {bad}+{bad2} tight {tight} pairs {pairs}");
                }
            }
        }
    }

    #[test]
    fn the_guard_of_an_exactly_stored_row_is_not_subnormal_arithmetic() {
        let grid: Vec<f32> = vec![0.0, 212.0, 7.0, 3.0];
        let codes = Lvq8::build(&grid, 4, Metric::L2);
        assert!(codes.params[0].eps < 1e-100, "the row is stored exactly");
        assert!(squared_error(codes.params[0].eps).is_normal());
    }

    #[test]
    fn a_walk_never_goes_by_the_code_of_an_unusable_row() {
        let rows: Vec<f32> = vec![1.0, 2.0, f32::INFINITY, 4.0];
        let prep_of = |m| QueryPrep::new(&[1.0_f32, 2.0], m);
        for metric in [Metric::L2, Metric::Cosine, Metric::Dot] {
            let codes = Lvq8::build(&rows, 2, metric);
            assert!(codes.walk_estimate(&prep_of(metric), 1).is_none());
        }
    }

    #[test]
    fn grid_rows_are_encoded_exactly_and_constant_rows_have_no_error() {
        let dim = 16;
        let mut rows: Vec<f32> = (0..dim).map(|j| (8_388_608 + 3 * j) as f32).collect();
        rows.extend(std::iter::repeat_n(-7.5e-3f32, dim));
        rows.extend(std::iter::repeat_n(0.0f32, dim));
        rows.extend(std::iter::repeat_n(f32::from_bits(1), dim)); // the smallest subnormal
        for metric in METRICS {
            let lvq = Lvq8::build(&rows, dim, metric);
            for key in 0..4u32 {
                let p = lvq.params(key);
                assert!(p.eps < 1e-150, "row {key}: eps {}", p.eps);
                assert_eq!(p.step.to_bits() & ((1u64 << 52) - 1), 0, "step is a power of two");
            }
        }
    }

    #[test]
    fn a_row_with_a_nan_or_an_infinity_never_skips_and_neither_does_such_a_query() {
        let dim = 4;
        let rows = [1.0f32, 2.0, f32::NAN, 0.0, 1.0, f32::INFINITY, 0.0, 0.0, 9.0, 9.0, 9.0, 9.0];
        for metric in METRICS {
            let lvq = Lvq8::build(&rows, dim, metric);
            assert!(lvq.params(0).eps.is_infinite() && lvq.params(1).eps.is_infinite());
            let prep = QueryPrep::new(&[0.0, 0.0, 0.0, 0.0], metric);
            for worst in [-1e300, -1.0, 0.0, 1.0] {
                assert!(!lvq.skip(&prep, 0, &prep.threshold(worst)));
                assert!(!lvq.skip(&prep, 1, &prep.threshold(worst)));
            }
            let bad = QueryPrep::new(&[f32::NAN, 0.0, 0.0, 0.0], metric);
            assert!(!lvq.skip(&bad, 2, &bad.threshold(-1e300)));
        }
    }

    #[cfg(target_arch = "aarch64")]
    #[test]
    fn a_prefetch_hint_never_faults_whatever_the_address() {
        let row = [1.0f32; 4];
        prefetch_line(std::ptr::null::<u8>());
        prefetch_line(std::ptr::dangling::<u64>());
        prefetch_line(row.as_ptr().wrapping_add(1 << 30));
        assert_eq!(row, [1.0; 4]);
    }

    #[test]
    fn the_integer_dot_product_is_exact_in_every_form() {
        let mut rng = Rng(42);
        for d in [1usize, 15, 16, 17, 31, 128, 384, 1000, 2048, 8191] {
            let kmax = k_max(d);
            for trial in 0..20 {
                let k: Vec<i16> = (0..d)
                    .map(|_| match trial % 3 {
                        0 => kmax as i16,
                        1 => -(kmax as i16),
                        _ => (rng.below(2 * kmax as u64 + 1) as i64 - kmax as i64) as i16,
                    })
                    .collect();
                let c: Vec<u8> = (0..d)
                    .map(|_| if trial % 2 == 0 { 255 } else { rng.below(256) as u8 })
                    .collect();
                let exact: i64 = k.iter().zip(&c).map(|(&a, &b)| i64::from(a) * i64::from(b)).sum();
                assert!(exact.abs() < 1i64 << 31, "K({d}) lets the sum overflow");
                assert_eq!(i64::from(dot_codes_scalar(&k, &c)), exact);
                assert_eq!(i64::from(dot_codes(&k, &c)), exact);
            }
        }
    }

    #[test]
    fn helpers_round_the_right_way() {
        assert_eq!(pow2_ceil(1.0), 1.0);
        assert_eq!(pow2_ceil(1.0000001), 2.0);
        assert_eq!(pow2_ceil(0.75), 1.0);
        assert_eq!(pow2_ceil(f64::from_bits(3)), f64::from_bits(4));
        assert_eq!(f32_ulp(1.0), f64::from(f32::EPSILON));
        assert_eq!(f32_ulp(f32::from_bits(5)), pow2(-149));
        let m = Margins::FULL;
        for v in [0.0, 1e-310, 1.0, 3.7e200] {
            assert!(inflate(v, 10, m) >= v * (1.0 + 10.0 * U));
            assert!(deflate(v, 10, m) <= v * (1.0 - 10.0 * U));
        }
    }

    #[test]
    fn a_walk_computes_exactly_what_the_code_is_too_coarse_for() {
        // row 0 is plain, row 1 carries one value that dwarfs the rest, row 2 is about to be overwritten
        let data: Vec<f32> = vec![0.1, 0.9, 0.3, 0.7, 1000.0, 0.9, 0.3, 0.7, 0.2, 0.8, 0.4, 0.6];
        let mut codes = Lvq8::build(&data, 4, Metric::L2);
        codes.forget_row(2);
        let q = [0.9f32, 0.1, 0.7, 0.3];
        let prep = QueryPrep::new(&q, Metric::L2);
        assert!(codes.walk_estimate(&prep, 0).is_some());
        assert!(codes.walk_estimate(&prep, 2).is_none(), "a forgotten row has no estimate");
        let near = [999.0f32, 0.9, 0.3, 0.7];
        let prep = QueryPrep::new(&near, Metric::L2);
        assert!(codes.walk_estimate(&prep, 1).is_none(), "a step of 4 cannot tell rows 1 apart");

        // a row that sits on its code grid is stored exactly, but the query's own rounding still moves its estimate
        let grid: Vec<f32> = vec![49.0, 2.5, 48.9, 2.4];
        let codes = Lvq8::build(&grid, 2, Metric::L2);
        let prep = QueryPrep::new(&[48.901_f32, 2.401], Metric::L2);
        assert!(
            codes.walk_estimate(&prep, 0).is_none(),
            "the query's rounding is larger than the distance"
        );
    }

    #[test]
    fn what_a_walk_goes_by_is_within_a_quarter_of_the_distance() {
        let mut seed = 7u64;
        let mut unit = move || {
            seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
            (seed >> 40) as f32 / (1u64 << 24) as f32
        };
        for (dim, step, offset) in
            [(48usize, 1.0f32, 1000.0f32), (32, 0.01, 100.0), (96, 0.1, 1000.0), (64, 1e-3, 0.0)]
        {
            for metric in [Metric::L2, Metric::Cosine] {
                let mut data: Vec<f32> =
                    (0..400 * dim).map(|_| (unit() * 12.0 - 6.0).floor() * step + offset).collect();
                if metric == Metric::Cosine {
                    for row in data.chunks_mut(dim) {
                        let norm = row.iter().map(|&v| f64::from(v).powi(2)).sum::<f64>().sqrt();
                        row.iter_mut().for_each(|v| *v = (f64::from(*v) / norm) as f32);
                    }
                }
                let codes = Lvq8::build(&data, dim, metric);
                for q in data.chunks(dim).take(20) {
                    let prep = QueryPrep::new(q, metric);
                    for (key, row) in data.chunks(dim).enumerate() {
                        let Some(est) = codes.walk_estimate(&prep, key as u32) else { continue };
                        let true_dist = canon_distance(q, row, metric);
                        assert!(
                            (est - true_dist).abs() <= 0.25 * true_dist.abs() + 2e-7,
                            "{metric:?} dim {dim} step {step} row {key}: {est} for {true_dist}"
                        );
                    }
                }
            }
        }
    }
}
