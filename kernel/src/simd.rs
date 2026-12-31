//! Fast f32 kernels with runtime instruction-set dispatch.
//!
//! These compute `sum (a_i - b_i)^2` and `sum a_i * b_i` in f32 with several independent
//! accumulators, in whatever order and with whatever fused multiply-adds the instruction set
//! offers. The result therefore differs between instruction sets in the last bits - by design:
//! callers must treat it as an *estimate* with a known error bound (any summation order and FMA
//! stay within `gamma_{d+2} * sum` for squared distances and `gamma_d * |a| |b|` for inner
//! products) and re-score what survives with the canonical f64 kernels in [`crate::core`].
//!
//! `ANNEX_KERNEL_ISA=scalar|avx2|avx512|neon` forces a specific instruction set (if the machine has
//! it), for benchmarks and tests.

use std::sync::OnceLock;

/// An instruction set a fast kernel is compiled for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Isa {
    /// Portable f32 code, four accumulators.
    Scalar,
    /// x86-64 AVX2 + FMA, 8 lanes x 4 accumulators.
    Avx2,
    /// x86-64 AVX-512F, 16 lanes x 4 accumulators.
    Avx512,
    /// aarch64 NEON, 4 lanes x 4 accumulators.
    Neon,
}

impl Isa {
    /// Lower-case name, as accepted by `ANNEX_KERNEL_ISA`.
    pub fn name(self) -> &'static str {
        match self {
            Isa::Scalar => "scalar",
            Isa::Avx2 => "avx2",
            Isa::Avx512 => "avx512",
            Isa::Neon => "neon",
        }
    }

    /// Parse an `ANNEX_KERNEL_ISA` value.
    pub fn parse(text: &str) -> Option<Self> {
        match text.trim().to_ascii_lowercase().as_str() {
            "scalar" => Some(Isa::Scalar),
            "avx2" => Some(Isa::Avx2),
            "avx512" => Some(Isa::Avx512),
            "neon" => Some(Isa::Neon),
            _ => None,
        }
    }

    /// Whether this machine can run the kernel.
    pub fn is_available(self) -> bool {
        match self {
            Isa::Scalar => true,
            #[cfg(target_arch = "x86_64")]
            Isa::Avx2 => is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma"),
            #[cfg(target_arch = "x86_64")]
            Isa::Avx512 => is_x86_feature_detected!("avx512f"),
            #[cfg(target_arch = "aarch64")]
            Isa::Neon => std::arch::is_aarch64_feature_detected!("neon"),
            #[allow(unreachable_patterns)]
            _ => false,
        }
    }
}

/// Every kernel this machine can run, slowest first (scalar is always present).
pub fn available_isas() -> Vec<Isa> {
    [Isa::Scalar, Isa::Neon, Isa::Avx2, Isa::Avx512]
        .into_iter()
        .filter(|isa| isa.is_available())
        .collect()
}

fn detect() -> Isa {
    let best = available_isas().pop().unwrap_or(Isa::Scalar);
    match std::env::var("ANNEX_KERNEL_ISA").ok().as_deref().and_then(Isa::parse) {
        Some(wanted) if wanted.is_available() => wanted,
        _ => best,
    }
}

/// The kernel used by default: the best the machine has, or the one `ANNEX_KERNEL_ISA` names.
/// Decided once, at first use.
pub fn selected_isa() -> Isa {
    static CHOICE: OnceLock<Isa> = OnceLock::new();
    *CHOICE.get_or_init(detect)
}

/// Fast squared L2 distance with the kernel of `isa`.
///
/// `isa` must be available on this machine (it comes from [`selected_isa`] or
/// [`available_isas`]); an unavailable one falls back to the scalar kernel rather than executing
/// instructions the CPU lacks.
#[inline]
pub fn fast_l2(isa: Isa, a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    match isa {
        #[cfg(target_arch = "x86_64")]
        // SAFETY: the feature check guards the call.
        Isa::Avx512 if isa.is_available() => unsafe { x86::l2_avx512(a, b) },
        #[cfg(target_arch = "x86_64")]
        // SAFETY: as above.
        Isa::Avx2 if isa.is_available() => unsafe { x86::l2_avx2(a, b) },
        #[cfg(target_arch = "aarch64")]
        // SAFETY: as above.
        Isa::Neon if isa.is_available() => unsafe { arm::l2_neon(a, b) },
        _ => l2_scalar(a, b),
    }
}

/// Fast inner product with the kernel of `isa` (same contract as [`fast_l2`]).
#[inline]
pub fn fast_dot(isa: Isa, a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    match isa {
        #[cfg(target_arch = "x86_64")]
        // SAFETY: the feature check guards the call.
        Isa::Avx512 if isa.is_available() => unsafe { x86::dot_avx512(a, b) },
        #[cfg(target_arch = "x86_64")]
        // SAFETY: as above.
        Isa::Avx2 if isa.is_available() => unsafe { x86::dot_avx2(a, b) },
        #[cfg(target_arch = "aarch64")]
        // SAFETY: as above.
        Isa::Neon if isa.is_available() => unsafe { arm::dot_neon(a, b) },
        _ => dot_scalar(a, b),
    }
}

fn l2_scalar(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len();
    let chunks = n / 4;
    let mut s = [0.0f32; 4];
    for i in 0..chunks {
        for (l, acc) in s.iter_mut().enumerate() {
            let d = a[i * 4 + l] - b[i * 4 + l];
            *acc += d * d;
        }
    }
    let mut tail = 0.0f32;
    for i in (chunks * 4)..n {
        let d = a[i] - b[i];
        tail += d * d;
    }
    ((s[0] + s[1]) + (s[2] + s[3])) + tail
}

fn dot_scalar(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len();
    let chunks = n / 4;
    let mut s = [0.0f32; 4];
    for i in 0..chunks {
        for (l, acc) in s.iter_mut().enumerate() {
            *acc += a[i * 4 + l] * b[i * 4 + l];
        }
    }
    let mut tail = 0.0f32;
    for i in (chunks * 4)..n {
        tail += a[i] * b[i];
    }
    ((s[0] + s[1]) + (s[2] + s[3])) + tail
}

#[cfg(target_arch = "x86_64")]
pub(crate) mod x86 {
    use std::arch::x86_64::*;

    /// AVX-512F: 4 x 16 lanes per iteration, then 16 at a time, then one masked load.
    #[target_feature(enable = "avx512f")]
    #[inline]
    pub unsafe fn l2_avx512(a: &[f32], b: &[f32]) -> f32 {
        let n = a.len();
        let (pa, pb) = (a.as_ptr(), b.as_ptr());
        let mut acc = [_mm512_setzero_ps(); 4];
        let mut i = 0;
        while i + 64 <= n {
            for (l, slot) in acc.iter_mut().enumerate() {
                let d = _mm512_sub_ps(
                    _mm512_loadu_ps(pa.add(i + 16 * l)),
                    _mm512_loadu_ps(pb.add(i + 16 * l)),
                );
                *slot = _mm512_fmadd_ps(d, d, *slot);
            }
            i += 64;
        }
        while i + 16 <= n {
            let d = _mm512_sub_ps(_mm512_loadu_ps(pa.add(i)), _mm512_loadu_ps(pb.add(i)));
            acc[0] = _mm512_fmadd_ps(d, d, acc[0]);
            i += 16;
        }
        if i < n {
            let mask = ((1u32 << (n - i)) - 1) as __mmask16;
            let d = _mm512_sub_ps(
                _mm512_maskz_loadu_ps(mask, pa.add(i)),
                _mm512_maskz_loadu_ps(mask, pb.add(i)),
            );
            acc[1] = _mm512_fmadd_ps(d, d, acc[1]);
        }
        let sum = _mm512_add_ps(_mm512_add_ps(acc[0], acc[1]), _mm512_add_ps(acc[2], acc[3]));
        _mm512_reduce_add_ps(sum)
    }

    /// AVX-512F inner product, same shape as [`l2_avx512`].
    #[target_feature(enable = "avx512f")]
    #[inline]
    pub unsafe fn dot_avx512(a: &[f32], b: &[f32]) -> f32 {
        let n = a.len();
        let (pa, pb) = (a.as_ptr(), b.as_ptr());
        let mut acc = [_mm512_setzero_ps(); 4];
        let mut i = 0;
        while i + 64 <= n {
            for (l, slot) in acc.iter_mut().enumerate() {
                *slot = _mm512_fmadd_ps(
                    _mm512_loadu_ps(pa.add(i + 16 * l)),
                    _mm512_loadu_ps(pb.add(i + 16 * l)),
                    *slot,
                );
            }
            i += 64;
        }
        while i + 16 <= n {
            acc[0] =
                _mm512_fmadd_ps(_mm512_loadu_ps(pa.add(i)), _mm512_loadu_ps(pb.add(i)), acc[0]);
            i += 16;
        }
        if i < n {
            let mask = ((1u32 << (n - i)) - 1) as __mmask16;
            acc[1] = _mm512_fmadd_ps(
                _mm512_maskz_loadu_ps(mask, pa.add(i)),
                _mm512_maskz_loadu_ps(mask, pb.add(i)),
                acc[1],
            );
        }
        let sum = _mm512_add_ps(_mm512_add_ps(acc[0], acc[1]), _mm512_add_ps(acc[2], acc[3]));
        _mm512_reduce_add_ps(sum)
    }

    #[target_feature(enable = "avx2,fma")]
    unsafe fn hsum256(v: __m256) -> f32 {
        let lo = _mm256_castps256_ps128(v);
        let hi = _mm256_extractf128_ps::<1>(v);
        let s = _mm_add_ps(lo, hi);
        let s = _mm_add_ps(s, _mm_movehl_ps(s, s));
        let s = _mm_add_ss(s, _mm_shuffle_ps::<1>(s, s));
        _mm_cvtss_f32(s)
    }

    /// AVX2 + FMA: 4 x 8 lanes per iteration, then 8 at a time, then a scalar tail.
    #[target_feature(enable = "avx2,fma")]
    #[inline]
    pub unsafe fn l2_avx2(a: &[f32], b: &[f32]) -> f32 {
        let n = a.len();
        let (pa, pb) = (a.as_ptr(), b.as_ptr());
        let mut acc = [_mm256_setzero_ps(); 4];
        let mut i = 0;
        while i + 32 <= n {
            for (l, slot) in acc.iter_mut().enumerate() {
                let d = _mm256_sub_ps(
                    _mm256_loadu_ps(pa.add(i + 8 * l)),
                    _mm256_loadu_ps(pb.add(i + 8 * l)),
                );
                *slot = _mm256_fmadd_ps(d, d, *slot);
            }
            i += 32;
        }
        while i + 8 <= n {
            let d = _mm256_sub_ps(_mm256_loadu_ps(pa.add(i)), _mm256_loadu_ps(pb.add(i)));
            acc[0] = _mm256_fmadd_ps(d, d, acc[0]);
            i += 8;
        }
        let sum = _mm256_add_ps(_mm256_add_ps(acc[0], acc[1]), _mm256_add_ps(acc[2], acc[3]));
        let mut total = hsum256(sum);
        while i < n {
            let d = *pa.add(i) - *pb.add(i);
            total += d * d;
            i += 1;
        }
        total
    }

    /// AVX2 + FMA inner product, same shape as [`l2_avx2`].
    #[target_feature(enable = "avx2,fma")]
    #[inline]
    pub unsafe fn dot_avx2(a: &[f32], b: &[f32]) -> f32 {
        let n = a.len();
        let (pa, pb) = (a.as_ptr(), b.as_ptr());
        let mut acc = [_mm256_setzero_ps(); 4];
        let mut i = 0;
        while i + 32 <= n {
            for (l, slot) in acc.iter_mut().enumerate() {
                *slot = _mm256_fmadd_ps(
                    _mm256_loadu_ps(pa.add(i + 8 * l)),
                    _mm256_loadu_ps(pb.add(i + 8 * l)),
                    *slot,
                );
            }
            i += 32;
        }
        while i + 8 <= n {
            acc[0] =
                _mm256_fmadd_ps(_mm256_loadu_ps(pa.add(i)), _mm256_loadu_ps(pb.add(i)), acc[0]);
            i += 8;
        }
        let sum = _mm256_add_ps(_mm256_add_ps(acc[0], acc[1]), _mm256_add_ps(acc[2], acc[3]));
        let mut total = hsum256(sum);
        while i < n {
            total += *pa.add(i) * *pb.add(i);
            i += 1;
        }
        total
    }
}

#[cfg(target_arch = "aarch64")]
mod arm {
    use std::arch::aarch64::*;

    /// NEON: 4 x 4 lanes per iteration, then 4 at a time, then a scalar tail.
    #[target_feature(enable = "neon")]
    pub unsafe fn l2_neon(a: &[f32], b: &[f32]) -> f32 {
        let n = a.len();
        let (pa, pb) = (a.as_ptr(), b.as_ptr());
        let mut acc = [vdupq_n_f32(0.0); 4];
        let mut i = 0;
        while i + 16 <= n {
            for (l, slot) in acc.iter_mut().enumerate() {
                let d = vsubq_f32(vld1q_f32(pa.add(i + 4 * l)), vld1q_f32(pb.add(i + 4 * l)));
                *slot = vfmaq_f32(*slot, d, d);
            }
            i += 16;
        }
        while i + 4 <= n {
            let d = vsubq_f32(vld1q_f32(pa.add(i)), vld1q_f32(pb.add(i)));
            acc[0] = vfmaq_f32(acc[0], d, d);
            i += 4;
        }
        let sum = vaddq_f32(vaddq_f32(acc[0], acc[1]), vaddq_f32(acc[2], acc[3]));
        let mut total = vaddvq_f32(sum);
        while i < n {
            let d = *pa.add(i) - *pb.add(i);
            total += d * d;
            i += 1;
        }
        total
    }

    /// NEON inner product, same shape as [`l2_neon`].
    #[target_feature(enable = "neon")]
    pub unsafe fn dot_neon(a: &[f32], b: &[f32]) -> f32 {
        let n = a.len();
        let (pa, pb) = (a.as_ptr(), b.as_ptr());
        let mut acc = [vdupq_n_f32(0.0); 4];
        let mut i = 0;
        while i + 16 <= n {
            for (l, slot) in acc.iter_mut().enumerate() {
                *slot =
                    vfmaq_f32(*slot, vld1q_f32(pa.add(i + 4 * l)), vld1q_f32(pb.add(i + 4 * l)));
            }
            i += 16;
        }
        while i + 4 <= n {
            acc[0] = vfmaq_f32(acc[0], vld1q_f32(pa.add(i)), vld1q_f32(pb.add(i)));
            i += 4;
        }
        let sum = vaddq_f32(vaddq_f32(acc[0], acc[1]), vaddq_f32(acc[2], acc[3]));
        let mut total = vaddvq_f32(sum);
        while i < n {
            total += *pa.add(i) * *pb.add(i);
            i += 1;
        }
        total
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn isa_names_round_trip() {
        for isa in [Isa::Scalar, Isa::Avx2, Isa::Avx512, Isa::Neon] {
            assert_eq!(Isa::parse(isa.name()), Some(isa));
        }
        assert_eq!(Isa::parse(" AVX2 "), Some(Isa::Avx2));
        assert_eq!(Isa::parse("sse9"), None);
    }

    #[test]
    fn scalar_is_always_available_and_listed_first() {
        assert_eq!(available_isas()[0], Isa::Scalar);
    }

    #[test]
    fn every_available_kernel_handles_all_tail_lengths_exactly_on_integers() {
        // small integers: every partial sum is exact in f32, so all kernels must agree exactly
        for isa in available_isas() {
            for n in 0..=70usize {
                let a: Vec<f32> = (0..n).map(|i| (i % 7) as f32 - 3.0).collect();
                let b: Vec<f32> = (0..n).map(|i| (i % 5) as f32 - 2.0).collect();
                let dot: f32 = a.iter().zip(&b).map(|(x, y)| x * y).sum();
                let l2: f32 = a.iter().zip(&b).map(|(x, y)| (x - y) * (x - y)).sum();
                assert_eq!(fast_dot(isa, &a, &b), dot, "{isa:?} dot n={n}");
                assert_eq!(fast_l2(isa, &a, &b), l2, "{isa:?} l2 n={n}");
            }
        }
    }
}
