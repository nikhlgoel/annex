//! End-to-end proof-search prototype (PROVE "V" over "P").
//!
//! Per query: rotate the query; estimate an upper bound tau_hat on the k-th distance from a fixed
//! sample (exact distances, so tau_hat >= true tau); build 4-bit-group lookup tables whose entries are
//! lower bounds rounded DOWN; SIMD first pass over all eligible blocks with saturating u16 sums
//! (saturation can only lower a bound); keep vectors whose bound <= tau_hat; then best-first
//! refinement level by level, ending with canonical exact distances (f64, original space, fixed order).
//! Bounds are computed in the rotated space with widened intervals and a relative guard, so floating
//! point rounding can only make them smaller.
#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;
use std::fs;
use std::io::Write;
use std::time::Instant;

/// Above this spread of vector lengths, native score bounds beat bounds derived from distances.
const IP_NATIVE_CV: f64 = 0.3;
static BOUND_CHECKS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
static BOUND_VIOLATIONS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

struct Data {
    /// derived floating-point guard: absolute widening for data-side rotation error, and multiplicative
    /// factor covering summation rounding and the rotation's orthogonality defect
    w_data: f64, gamma: f64, colnorm: f64, orth: f64, max_dev: f64,
    n: usize, npad: usize, d: usize, g: usize, levels: usize, maxb: usize,
    pass1: Vec<u8>, codes: Vec<u8>, vectors: Vec<f32>, rot: Vec<f64>, mean: Vec<f64>,
    edges: Vec<f64>, bits: Vec<u8>, groups: Vec<i32>,
    /// inner product only: canonical squared norms, their maximum, the upper edges of 16 norm buckets
    /// (by quantile), and gx, the number of dimension groups; g = gx + 1 when pass1 carries each
    /// vector's norm bucket as one more 4-bit group
    norms: Vec<f64>, nmax: f64, nhi: Vec<f64>, gx: usize,
    /// per-dimension range [lo, hi] of the rotated data (range.f64): closes the open outer cells
    /// so inner-product bounds are finite; empty for data prepared before it existed
    lo: Vec<f64>, hi: Vec<f64>,
}

fn read<T: Copy>(path: &str) -> Vec<T> {
    let b = fs::read(path).unwrap_or_else(|e| panic!("{path}: {e}"));
    let n = b.len() / std::mem::size_of::<T>();
    let mut v = Vec::<T>::with_capacity(n);
    unsafe { std::ptr::copy_nonoverlapping(b.as_ptr(), v.as_mut_ptr() as *mut u8, n * std::mem::size_of::<T>()); v.set_len(n); }
    v
}

fn ffield(meta: &str, key: &str) -> f64 {
    let i = meta.find(&format!("\"{key}\": ")).unwrap() + key.len() + 4;
    meta[i..].chars().take_while(|c| c.is_ascii_digit() || "+-.eE".contains(*c)).collect::<String>().parse().unwrap()
}

fn field(meta: &str, key: &str) -> usize {
    let i = meta.find(&format!("\"{key}\": ")).unwrap() + key.len() + 4;
    meta[i..].chars().take_while(|c| c.is_ascii_digit()).collect::<String>().parse().unwrap()
}

impl Data {
    fn load(dir: &str) -> Data {
        let meta = fs::read_to_string(format!("{dir}/meta.json")).unwrap();
        let (gamma, max_dev, colnorm, orth) = (ffield(&meta, "gamma"), ffield(&meta, "max_dev"), ffield(&meta, "colnorm_max"), ffield(&meta, "orth_defect"));
        Data {
            w_data: gamma * max_dev * colnorm, gamma, colnorm, orth, max_dev,
            n: field(&meta, "n"), npad: field(&meta, "npad"), d: field(&meta, "d"), g: field(&meta, "groups"),
            levels: field(&meta, "levels"), maxb: field(&meta, "maxb"),
            pass1: read(&format!("{dir}/pass1.u8")), codes: read(&format!("{dir}/codes.u8")),
            vectors: read(&format!("{dir}/vectors.f32")), rot: read(&format!("{dir}/rotation.f64")),
            mean: read(&format!("{dir}/mean.f64")), edges: read(&format!("{dir}/edges.f64")),
            bits: read(&format!("{dir}/bits.u8")), groups: read(&format!("{dir}/groups.i32")),
            norms: Vec::new(), nmax: 0.0, nhi: Vec::new(), gx: field(&meta, "groups"),
            lo: Vec::new(), hi: Vec::new(),
        }
    }
    /// Inner product: the per-dimension data range written by prep.py, when present.
    fn add_range(&mut self, dir: &str) -> bool {
        let path = format!("{dir}/range.f64");
        if !std::path::Path::new(&path).exists() { return false; }
        let r: Vec<f64> = read(&path);
        if r.len() != 2 * self.d { return false; }
        self.lo = (0..self.d).map(|j| r[2 * j]).collect();
        self.hi = (0..self.d).map(|j| r[2 * j + 1]).collect();
        true
    }
    /// Coefficient of variation of the vectors' lengths (needs add_norms).
    fn norm_cv(&self) -> f64 {
        let n = self.norms.len().max(1) as f64;
        let mean = self.norms.iter().map(|v| v.sqrt()).sum::<f64>() / n;
        let var = self.norms.iter().map(|v| { let t = v.sqrt() - mean; t * t }).sum::<f64>() / n;
        if mean > 0.0 { var.sqrt() / mean } else { 0.0 }
    }
    /// Inner product: canonical squared norms and their maximum.
    fn add_norms(&mut self) {
        self.norms = self.vectors.chunks(self.d).map(|x| dot(x, x)).collect();
        self.nmax = self.norms.iter().fold(0.0, |m: f64, &v| m.max(v));
    }
    /// Inner product: append each vector's norm bucket to pass1 as one more group, so the first pass
    /// can charge a vector for its distance from the largest norm.
    fn add_norm_group(&mut self) {
        let mut sorted = self.norms.clone();
        sorted.sort_by(|a, b| a.partial_cmp(b).unwrap());
        self.nhi = (1..=16).map(|b| sorted[(b * self.n).div_ceil(16).max(1) - 1]).collect();
        let bucket = |i: usize| if i < self.n { self.nhi.partition_point(|&h| h < self.norms[i]) as u8 } else { 15 };
        let (g, nb) = (self.gx, self.npad / 32);
        let mut p = Vec::with_capacity(nb * (g + 1) * 16);
        for b in 0..nb {
            p.extend_from_slice(&self.pass1[b * g * 16..(b + 1) * g * 16]);
            for t in 0..16 { p.push(bucket(b * 32 + t) | (bucket(b * 32 + 16 + t) << 4)); }
        }
        self.pass1 = p;
        self.g = g + 1;
    }
    #[inline] fn edge(&self, j: usize, idx: usize) -> f64 { self.edges[j * ((1 << self.maxb) + 1) + idx] }
    #[inline] fn bits_at(&self, level: usize, j: usize) -> usize { self.bits[level * self.d + j] as usize }
    /// interval of dim j for vector code c (full-resolution cell index) at a level
    #[inline] fn interval(&self, level: usize, j: usize, c: usize) -> (f64, f64) {
        let bmax = self.bits_at(self.levels - 1, j);
        let b = self.bits_at(level, j);
        if b == 0 { return (f64::NEG_INFINITY, f64::INFINITY); }
        let sh = bmax - b;
        let t = c >> sh;
        (self.edge(j, t << sh), self.edge(j, (t + 1) << sh))
    }
}

/// Canonical exact squared distance: f32 inputs widened to f64, summed in index order, no FMA.
#[inline] fn exact(x: &[f32], q: &[f32]) -> f64 {
    let mut s = 0.0f64;
    for i in 0..x.len() { let t = x[i] as f64 - q[i] as f64; s += t * t; }
    s
}

/// Canonical inner product: f32 inputs widened to f64 (products exact), summed in index order.
#[inline] fn dot(x: &[f32], q: &[f32]) -> f64 {
    let mut s = 0.0f64;
    for i in 0..x.len() { s += x[i] as f64 * q[i] as f64; }
    s
}

/// Canonical score key, lower is better: squared L2 distance, or the negated inner product.
#[inline] fn key(x: &[f32], q: &[f32], ip: bool) -> f64 { if ip { -dot(x, q) } else { exact(x, q) } }

/// Relative error of a canonical d-term sum of exact f64 products (exact, dot, norms): gamma_{d+3}
/// with eps = 2u, conservative also for the rounded differences inside exact().
fn canon_gamma(d: usize) -> f64 { let t = (d + 3) as f64 * f64::EPSILON; t / (1.0 - t) }

/// Squared-distance limit for "canonical inner product >= tau_ip" given canonical squared norms nx
/// and nq. In real arithmetic |x-q|^2 = |x|^2 + |q|^2 - 2<x,q>; each canonical sum is within g of
/// its real value (dot within g |x||q|), and exact() within g of the real distance, so any vector
/// with dot >= tau_ip has exact() <= the bracket below times (1 + g). The last term covers this
/// formula's own rounding. Increasing in nx, so the largest norm gives a limit for every vector.
fn l2_limit(nx: f64, nq: f64, tau_ip: f64, g: f64) -> f64 {
    let s = (nx + nq) / (1.0 - g);
    let t = (s - 2.0 * tau_ip + 2.0 * g * (nx * nq).sqrt() / (1.0 - g)) * (1.0 + g);
    t + 16.0 * f64::EPSILON * (s + 2.0 * tau_ip.abs())
}

/// Deliberate fault for testing the checks: PS_FAULT=inflate multiplies every bound by 1.01,
/// inflate:<f> by f. Read once (it sits in the refinement loop).
fn fault() -> f64 {
    static F: std::sync::OnceLock<f64> = std::sync::OnceLock::new();
    *F.get_or_init(|| match std::env::var("PS_FAULT").as_deref() {
        Ok("inflate") => 1.01,
        Ok(v) if v.starts_with("inflate:") => v[8..].parse().expect("PS_FAULT=inflate:<factor>"),
        Ok(v) => panic!("PS_FAULT={v}"),
        Err(_) => 1.0,
    })
}

/// Squared gap from y to [a - w, b + w]; w covers rotation rounding on both sides (derived, not guessed).
#[inline] fn gap2(y: f64, a: f64, b: f64, w: f64) -> f64 {
    let g = if y < a - w { (a - w) - y } else if y > b + w { y - (b + w) } else { 0.0 };
    g * g
}

#[allow(dead_code)]
fn level_lb(d: &Data, level: usize, id: usize, y: &[f64]) -> f64 {
    let c = &d.codes[id * d.d..(id + 1) * d.d];
    let mut s = 0.0;
    for j in 0..d.d { let (a, b) = d.interval(level, j, c[j] as usize); s += gap2(y[j], a, b, 0.0); }
    s * (1.0 - 1e-7)
}

/// First pass with 16-bit table entries (AVX-512BW `vpermw`): 8-bit entries saturate when the
/// rotation concentrates distance in a few dimensions, which destroys pruning (measured: 68%
/// survivors with u8 tables vs ~1% for the float bound).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw")]
unsafe fn pass_blocks(d: &Data, tabs16: &[[u16; 32]], mask: &[u64], b0: usize, b1: usize, thr: u16, out: &mut Vec<(u16, u32)>) -> usize {
    let tabs: Vec<__m512i> = tabs16.iter().map(|t| _mm512_loadu_si512(t.as_ptr() as *const _)).collect();
    let m4 = _mm_set1_epi8(0x0f);
    let thrv = _mm512_set1_epi16(thr as i16);
    let g = d.g;
    let mut scanned = 0;
    for b in b0..b1 {
        let word = (mask[b / 2] >> ((b % 2) * 32)) as u32;
        if word == 0 { continue; } // nothing eligible: the block's bytes are never read
        scanned += 1;
        let base = d.pass1.as_ptr().add(b * g * 16);
        let mut acc = _mm512_setzero_si512();
        for gi in 0..g {
            let c = _mm_loadu_si128(base.add(gi * 16) as *const __m128i);
            let lo = _mm256_cvtepu8_epi16(_mm_and_si128(c, m4));
            let hi = _mm256_cvtepu8_epi16(_mm_and_si128(_mm_srli_epi16(c, 4), m4));
            let idx = _mm512_inserti64x4(_mm512_castsi256_si512(lo), hi, 1);
            acc = _mm512_adds_epu16(acc, _mm512_permutexvar_epi16(idx, *tabs.get_unchecked(gi)));
        }
        let keep = _mm512_cmple_epu16_mask(acc, thrv) & word;
        if keep == 0 { continue; }
        let mut tmp = [0u16; 32];
        _mm512_storeu_si512(tmp.as_mut_ptr() as *mut _, acc);
        emit(&tmp, keep, b, out);
    }
    scanned
}

/// Portable first pass: the same saturating u16 additions, in the same group order, as the SIMD kernel,
/// so it must produce bit-identical sums on every architecture.
fn pass_blocks_scalar(d: &Data, tabs16: &[[u16; 32]], mask: &[u64], b0: usize, b1: usize, thr: u16, out: &mut Vec<(u16, u32)>) -> usize {
    let g = d.g;
    let mut scanned = 0;
    for b in b0..b1 {
        let word = (mask[b / 2] >> ((b % 2) * 32)) as u32;
        if word == 0 { continue; }
        scanned += 1;
        let base = b * g * 16;
        let mut w = word;
        while w != 0 {
            let t = w.trailing_zeros() as usize;
            w &= w - 1;
            let mut acc: u16 = 0;
            for (gi, tab) in tabs16.iter().enumerate().take(g) {
                let byte = d.pass1[base + gi * 16 + (t % 16)];
                let code = if t < 16 { byte & 15 } else { byte >> 4 };
                acc = acc.saturating_add(tab[code as usize]);
            }
            if acc <= thr { out.push((acc, (b * 32 + t) as u32)); }
        }
    }
    scanned
}

/// Splits each 16-entry u16 table into its low and high bytes, for 16-way byte shuffles.
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
fn byte_tables(tabs16: &[[u16; 32]]) -> Vec<([u8; 16], [u8; 16])> {
    tabs16.iter().map(|t| {
        let (mut lo, mut hi) = ([0u8; 16], [0u8; 16]);
        for k in 0..16 { lo[k] = t[k] as u8; hi[k] = (t[k] >> 8) as u8; }
        (lo, hi)
    }).collect()
}

/// Emits the lanes of one block set in `keep` (eligible, and summed bound within the threshold, as
/// found by a SIMD compare), in lane order like the scalar kernel.
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
#[inline] fn emit(tmp: &[u16; 32], keep: u32, b: usize, out: &mut Vec<(u16, u32)>) {
    let mut w = keep;
    while w != 0 {
        let t = w.trailing_zeros() as usize;
        w &= w - 1;
        out.push((tmp[t], (b * 32 + t) as u32));
    }
}

/// Packs the even bits of a byte mask (one bit pair per 16-bit lane) into one bit per lane.
#[cfg(target_arch = "x86_64")]
#[inline] fn lane_bits(m: u32) -> u32 {
    let mut x = m & 0x5555_5555;
    x = (x | (x >> 1)) & 0x3333_3333;
    x = (x | (x >> 2)) & 0x0f0f_0f0f;
    x = (x | (x >> 4)) & 0x00ff_00ff;
    (x | (x >> 8)) & 0x0000_ffff
}

/// AVX2 first pass (no 16-bit permute): two `vpshufb` lookups fetch the low and high bytes of each
/// 16-bit entry; the same saturating adds in the same group order as every other kernel.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn pass_blocks_avx2(d: &Data, tabs16: &[[u16; 32]], mask: &[u64], b0: usize, b1: usize, thr: u16, out: &mut Vec<(u16, u32)>) -> usize {
    let tabs: Vec<(__m128i, __m128i)> = byte_tables(tabs16).iter()
        .map(|(lo, hi)| (_mm_loadu_si128(lo.as_ptr() as *const _), _mm_loadu_si128(hi.as_ptr() as *const _)))
        .collect();
    let m4 = _mm_set1_epi8(0x0f);
    let thrv = _mm256_set1_epi16(thr as i16);
    let g = d.g;
    let mut scanned = 0;
    let within = |a: __m256i| lane_bits(_mm256_movemask_epi8(_mm256_cmpeq_epi16(_mm256_min_epu16(a, thrv), a)) as u32);
    let widen = |l: __m128i, h: __m128i| _mm256_or_si256(_mm256_cvtepu8_epi16(l), _mm256_slli_epi16(_mm256_cvtepu8_epi16(h), 8));
    for b in b0..b1 {
        let word = (mask[b / 2] >> ((b % 2) * 32)) as u32;
        if word == 0 { continue; }
        scanned += 1;
        let base = d.pass1.as_ptr().add(b * g * 16);
        let (mut acc0, mut acc1) = (_mm256_setzero_si256(), _mm256_setzero_si256());
        for gi in 0..g {
            let c = _mm_loadu_si128(base.add(gi * 16) as *const __m128i);
            let (tl, th) = *tabs.get_unchecked(gi);
            let lo = _mm_and_si128(c, m4);
            let hi = _mm_and_si128(_mm_srli_epi16(c, 4), m4);
            acc0 = _mm256_adds_epu16(acc0, widen(_mm_shuffle_epi8(tl, lo), _mm_shuffle_epi8(th, lo)));
            acc1 = _mm256_adds_epu16(acc1, widen(_mm_shuffle_epi8(tl, hi), _mm_shuffle_epi8(th, hi)));
        }
        let keep = (within(acc0) | (within(acc1) << 16)) & word;
        if keep == 0 { continue; }
        let mut tmp = [0u16; 32];
        _mm256_storeu_si256(tmp.as_mut_ptr() as *mut _, acc0);
        _mm256_storeu_si256(tmp.as_mut_ptr().add(16) as *mut _, acc1);
        emit(&tmp, keep, b, out);
    }
    scanned
}

/// NEON first pass (aarch64): `tbl` lookups of the low and high bytes, zipped into u16 lanes, with
/// saturating adds in the same group order as every other kernel.
#[cfg(target_arch = "aarch64")]
unsafe fn pass_blocks_neon(d: &Data, tabs16: &[[u16; 32]], mask: &[u64], b0: usize, b1: usize, thr: u16, out: &mut Vec<(u16, u32)>) -> usize {
    use std::arch::aarch64::*;
    let tabs: Vec<(uint8x16_t, uint8x16_t)> = byte_tables(tabs16).iter()
        .map(|(lo, hi)| (vld1q_u8(lo.as_ptr()), vld1q_u8(hi.as_ptr())))
        .collect();
    let m4 = vdupq_n_u8(0x0f);
    let thrv = vdupq_n_u16(thr);
    let bitv = vld1_u8([1u8, 2, 4, 8, 16, 32, 64, 128].as_ptr());
    let g = d.g;
    let mut scanned = 0;
    for b in b0..b1 {
        let word = (mask[b / 2] >> ((b % 2) * 32)) as u32;
        if word == 0 { continue; }
        scanned += 1;
        let base = d.pass1.as_ptr().add(b * g * 16);
        let mut acc = [vdupq_n_u16(0); 4]; // lanes 0-7, 8-15, 16-23, 24-31
        for gi in 0..g {
            let c = vld1q_u8(base.add(gi * 16));
            let (tl, th) = *tabs.get_unchecked(gi);
            for (half, idx) in [vandq_u8(c, m4), vshrq_n_u8::<4>(c)].into_iter().enumerate() {
                let (l, h) = (vqtbl1q_u8(tl, idx), vqtbl1q_u8(th, idx));
                acc[2 * half] = vqaddq_u16(acc[2 * half], vreinterpretq_u16_u8(vzip1q_u8(l, h)));
                acc[2 * half + 1] = vqaddq_u16(acc[2 * half + 1], vreinterpretq_u16_u8(vzip2q_u8(l, h)));
            }
        }
        let mut keep = 0u32;
        for (k, a) in acc.iter().enumerate() { keep |= (vaddv_u8(vand_u8(vmovn_u16(vcleq_u16(*a, thrv)), bitv)) as u32) << (8 * k); }
        keep &= word;
        if keep == 0 { continue; }
        let mut tmp = [0u16; 32];
        for (k, a) in acc.iter().enumerate() { vst1q_u16(tmp.as_mut_ptr().add(8 * k), *a); }
        emit(&tmp, keep, b, out);
    }
    scanned
}

/// The first-pass kernel for this machine, or the one forced by PS_KERNEL (scalar, avx2, avx512,
/// neon) for testing. PS_SCALAR is kept as a synonym for PS_KERNEL=scalar.
fn kernel_name() -> &'static str {
    let forced = std::env::var("PS_KERNEL").ok().or_else(|| std::env::var("PS_SCALAR").ok().map(|_| "scalar".into()));
    match forced.as_deref() {
        Some("scalar") => return "scalar",
        #[cfg(target_arch = "x86_64")]
        Some("avx2") if is_x86_feature_detected!("avx2") => return "avx2",
        #[cfg(target_arch = "x86_64")]
        Some("avx512") if is_x86_feature_detected!("avx512bw") => return "avx512",
        #[cfg(target_arch = "aarch64")]
        Some("neon") => return "neon",
        Some(other) => panic!("PS_KERNEL={other} is not available on this machine"),
        None => {}
    }
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx512bw") { return "avx512"; }
        if is_x86_feature_detected!("avx2") { return "avx2"; }
    }
    #[cfg(target_arch = "aarch64")]
    { return "neon"; }
    #[allow(unreachable_code)]
    "scalar"
}

fn pass_dispatch(d: &Data, tabs16: &[[u16; 32]], mask: &[u64], b0: usize, b1: usize, thr: u16, out: &mut Vec<(u16, u32)>) -> usize {
    match kernel_name() {
        #[cfg(target_arch = "x86_64")]
        "avx512" => unsafe { pass_blocks(d, tabs16, mask, b0, b1, thr, out) },
        #[cfg(target_arch = "x86_64")]
        "avx2" => unsafe { pass_blocks_avx2(d, tabs16, mask, b0, b1, thr, out) },
        #[cfg(target_arch = "aarch64")]
        "neon" => unsafe { pass_blocks_neon(d, tabs16, mask, b0, b1, thr, out) },
        _ => pass_blocks_scalar(d, tabs16, mask, b0, b1, thr, out),
    }
}

/// Tables of lower bounds in units of `scale`, rounded down and capped: both only lower the bound.
fn build_lut(d: &Data, y: &[f64], tau: f64, w: f64, shrink: f64) -> (Vec<[u16; 32]>, f64) {
    let mut contrib = vec![[0.0f64; 16]; d.gx];
    let mut total_max = 0.0f64;
    for gi in 0..d.gx {
        let mut gmax = 0.0f64;
        for code in 0..16usize {
            let mut s = 0.0; let mut shift = 0;
            for slot in 0..4 {
                let j = d.groups[gi * 4 + slot]; if j < 0 { break; }
                let j = j as usize; let b1 = d.bits_at(0, j);
                let t = (code >> shift) & ((1 << b1) - 1); shift += b1;
                let bmax = d.bits_at(d.levels - 1, j); let sh = bmax - b1;
                s += gap2(y[j], d.edge(j, t << sh), d.edge(j, (t + 1) << sh), w);
            }
            contrib[gi][code] = s * shrink * fault();
            if s.is_finite() { gmax = gmax.max(s); }
        }
        total_max += gmax;
    }
    let scale = if tau.is_finite() && tau > 0.0 { tau / 30000.0 } else { (total_max / 60000.0).max(1e-300) };
    let mut tabs: Vec<[u16; 32]> = (0..d.gx).map(|gi| {
        let mut e = [0u16; 32];
        for code in 0..16 {
            let v = (contrib[gi][code] / scale).floor();
            e[code] = if v >= 65535.0 { 65535 } else if v <= 0.0 { 0 } else { v as u16 };
        }
        e
    }).collect();
    if d.g > d.gx {
        // norm bucket b: at most nmax - nhi[b] <= nmax - |x|^2 <= l2_limit(nmax) - l2_limit(|x|^2),
        // rounded down; with it, every vector that can qualify has a first-pass sum within
        // l2_limit(nmax), the threshold this pass uses
        let mut e = [0u16; 32];
        for (b, &h) in d.nhi.iter().enumerate() {
            let v = ((d.nmax - h) * (1.0 - 8.0 * f64::EPSILON) / scale).floor();
            e[b] = if v >= 65535.0 { 65535 } else if v <= 0.0 { 0 } else { v as u16 };
        }
        tabs.push(e);
    }
    (tabs, scale)
}

fn run_pass(d: &Data, tabs: &[[u16; 32]], mask: &[u64], threads: usize, thr: u16) -> (Vec<(u16, u32)>, usize) {
    let nblocks = d.npad / 32;
    if threads == 1 {
        let mut v = Vec::new();
        let sc = pass_dispatch(d, tabs, mask, 0, nblocks, thr, &mut v);
        return (v, sc);
    }
    let per = nblocks.div_ceil(threads);
    let mut out = Vec::new();
    let mut total = 0;
    std::thread::scope(|s| {
        let hs: Vec<_> = (0..threads).map(|ti| {
            let (b0, b1) = (ti * per, ((ti + 1) * per).min(nblocks));
            s.spawn(move || { let mut v = Vec::new(); let sc = if b0 < b1 { pass_dispatch(d, tabs, mask, b0, b1, thr, &mut v) } else { 0 }; (v, sc) })
        }).collect();
        for h in hs { let (v, sc) = h.join().unwrap(); out.extend(v); total += sc; }
    });
    (out, total)
}

#[allow(dead_code)]
struct Stats { pass1_survivors: usize, blocks: usize, refined: Vec<usize>, exact: usize, t_us: [f64; 4], tau_hat: f64 }

/// What a query asks for: the k best eligible vectors whose score key is <= r2. The key is the
/// squared L2 distance, or with PS_METRIC=ip the negated inner product (lower is better either way).
/// PS_K (default 10; 0 = no limit); PS_RADIUS (squared L2) or PS_MIN_IP (inner product) bound the
/// key. A bound alone means no limit on k.
#[derive(Clone, Copy)]
struct Ask { k: usize, r2: f64, ip: bool }

fn ask() -> Ask {
    let num = |v: &str| std::env::var(v).ok().map(|s| s.parse::<f64>().unwrap_or_else(|_| panic!("{v}")));
    let ip = match std::env::var("PS_METRIC").as_deref() { Ok("ip") => true, Ok("l2") | Err(_) => false, Ok(m) => panic!("PS_METRIC={m}") };
    let r2 = if ip {
        assert!(num("PS_RADIUS").is_none(), "PS_RADIUS is for L2; use PS_MIN_IP");
        num("PS_MIN_IP").map(|m| { assert!(m.is_finite(), "PS_MIN_IP"); -m }).unwrap_or(f64::INFINITY)
    } else {
        assert!(num("PS_MIN_IP").is_none(), "PS_MIN_IP needs PS_METRIC=ip");
        let r = num("PS_RADIUS").unwrap_or(f64::INFINITY);
        assert!(r >= 0.0, "PS_RADIUS must be a squared distance >= 0");
        r
    };
    let k = match std::env::var("PS_K") {
        Ok(s) => match s.parse::<usize>().expect("PS_K") { 0 => usize::MAX, v => v },
        Err(_) => if r2.is_finite() { usize::MAX } else { 10 },
    };
    Ask { k, r2, ip }
}

/// Exact distances for the eligible vectors in lo..hi: the k best within r2, sorted.
fn scan(d: &Data, q: &[f32], mask: &[u64], lo: usize, hi: usize, a: Ask) -> Vec<(f64, u32)> {
    let dd = d.d;
    let mut best: Vec<(f64, u32)> = Vec::new();
    for i in lo..hi {
        if (mask[i / 64] >> (i % 64)) & 1 == 0 { continue; }
        let e = key(&d.vectors[i * dd..(i + 1) * dd], q, a.ip);
        if e > a.r2 { continue; }
        if a.k == usize::MAX { best.push((e, i as u32)); continue; }
        if best.len() < a.k || (e, i as u32) < best[best.len() - 1] {
            let pos = best.partition_point(|x| *x < (e, i as u32));
            best.insert(pos, (e, i as u32));
            best.truncate(a.k);
        }
    }
    best
}

/// Plain canonical scan: exact float64 distance for every eligible vector. Also a proof (nothing is
/// skipped); the baseline the progressive pipeline must beat.
fn plain(d: &Data, q: &[f32], mask: &[u64], threads: usize, a: Ask) -> (Vec<(u32, f64)>, Stats) {
    let t0 = Instant::now();
    let per = d.n.div_ceil(threads);
    let mut all: Vec<(f64, u32)> = Vec::new();
    if threads == 1 { all = scan(d, q, mask, 0, d.n, a); } else { std::thread::scope(|s| {
        let hs: Vec<_> = (0..threads).map(|ti| s.spawn(move || scan(d, q, mask, ti * per, ((ti + 1) * per).min(d.n), a))).collect();
        for h in hs { all.extend(h.join().unwrap()); }
    }); }
    all.sort_by(|a, b| a.partial_cmp(b).unwrap());
    all.truncate(a.k);
    let t = (Instant::now() - t0).as_secs_f64() * 1e6;
    let st = Stats { pass1_survivors: 0, blocks: 0, refined: vec![0; d.levels], exact: d.n, t_us: [0.0, 0.0, t, t], tau_hat: 0.0 };
    (all.into_iter().map(|(dist, id)| (id, dist)).collect(), st)
}

fn search(d: &Data, q: &[f32], mask: &[u64], threads: usize, a: Ask) -> (Vec<(u32, f64)>, Stats) {
    let t0 = Instant::now();
    let dd = d.d;
    let mut y = vec![0.0f64; dd];
    for i in 0..dd { let qi = q[i] as f64 - d.mean[i]; let row = &d.rot[i * dd..(i + 1) * dd]; for j in 0..dd { y[j] += qi * row[j]; } }
    // derived guard: query-side rotation error + data-side error; shrink covers the f64 sums of the
    // bound and of the canonical distance (gamma each) and the rotation's orthogonality defect
    let qdev = (0..dd).map(|i| { let t = q[i] as f64 - d.mean[i]; t * t }).sum::<f64>().sqrt() * (1.0 + 1e-12);
    let w = (d.w_data + d.gamma * qdev * d.colnorm) * (1.0 + 1e-9) + 1e-300;
    let g2 = d.gamma * 2.0 + 4.0 * f64::EPSILON;
    let shrink = (1.0 - g2) * (1.0 - g2) / (1.0 + d.orth) * (1.0 - 4.0 * f64::EPSILON);
    let eligible = |i: usize| (mask[i / 64] >> (i % 64)) & 1 == 1;
    // tau0: k-th exact distance in a fixed stride sample of eligible vectors (>= tau), capped by the
    // radius. A pure range query (no k) fixes tau = r2 and needs neither the sample nor tightening.
    let mut samp: Vec<(f64, u32)> = Vec::new();
    let stride = (d.n / 2048).max(1);
    let mut i = 0;
    while a.k != usize::MAX && i < d.n { if eligible(i) { samp.push((key(&d.vectors[i * dd..(i + 1) * dd], q, a.ip), i as u32)); } i += stride; }
    samp.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap().then(a.1.cmp(&b.1)));
    let kth = |v: &[(f64, u32)]| if v.len() >= a.k { v[a.k - 1].0 } else { f64::INFINITY };
    let tau0 = kth(&samp).min(a.r2);
    // the bounds are on squared distance; lim turns a key threshold into a squared-distance limit
    // (the identity for L2; l2_limit for inner product, with the largest norm when the vector's own
    // norm is not at hand, as in the first pass)
    let (nq, g) = (dot(q, q), canon_gamma(dd));
    let lim = |tk: f64, nx: f64| if a.ip { l2_limit(nx, nq, -tk, g) } else { tk };
    let lim0 = lim(tau0, d.nmax);
    let t1 = Instant::now();
    // one pass over eligible blocks: keep bounds <= tau0 (tau0 >= tau), then exact distances for the
    // M lowest bounds give tau1 >= tau, usually within a few percent of it
    let (tabs, scale) = build_lut(d, &y, lim0, w, shrink);
    let check = std::env::var("PS_CHECK_BOUNDS").is_ok();
    let tab16 = &tabs;
    // bound-level self-check: every bound the engine uses must be <= the canonical exact distance.
    // Applied to every vector whose exact distance this query computes (sample, tightening set and
    // final survivors), which includes the near neighbours where violations would matter.
    let check_bound = |id: usize, ex: f64| {
        use std::sync::atomic::Ordering::Relaxed;
        let (b, t) = (id / 32, id % 32);
        let mut q1: u32 = 0;
        for gi in 0..d.g {
            let byte = d.pass1[b * d.g * 16 + gi * 16 + (t % 16)];
            let code = if t < 16 { byte & 15 } else { byte >> 4 };
            q1 += tab16[gi][code as usize] as u32;
        }
        BOUND_CHECKS.fetch_add(1, Relaxed);
        let slack = if d.g > d.gx { d.nmax - d.norms[id] } else { 0.0 };
        if (q1.min(65535) as f64) * scale * (1.0 - 4.0 * f64::EPSILON) > ex + slack { BOUND_VIOLATIONS.fetch_add(1, Relaxed); }
        let c = &d.codes[id * dd..(id + 1) * dd];
        for level in 1..d.levels {
            let mut s = 0.0;
            for j in 0..dd { let (a, bb) = d.interval(level, j, c[j] as usize); s += gap2(y[j], a, bb, w); }
            BOUND_CHECKS.fetch_add(1, Relaxed);
            if s * shrink * fault() > ex { BOUND_VIOLATIONS.fetch_add(1, Relaxed); }
        }
    };
    let thr0: u16 = if lim0.is_finite() { let t = (lim0 / scale).floor(); if t >= 65534.0 { 65534 } else { t as u16 } } else { 65535 };
    let (mut cand, blocks) = run_pass(d, &tabs, mask, threads, thr0);
    let m = if a.k == usize::MAX { 0 } else { a.k.saturating_mul(2).max(640).min(cand.len()) };
    if m > 0 && m < cand.len() { cand.select_nth_unstable(m - 1); }
    let mut exact_seen: Vec<(f64, u32)> = samp.clone();
    let mut n_exact = 0;
    for &(_, id) in &cand[..m] { exact_seen.push((key(&d.vectors[id as usize * dd..(id as usize + 1) * dd], q, a.ip), id)); n_exact += 1; }
    exact_seen.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap().then(a.1.cmp(&b.1)));
    exact_seen.dedup_by_key(|e| e.1);
    let tau = kth(&exact_seen).min(a.r2);
    let lim1 = lim(tau, d.nmax);
    let thr: u16 = if lim1.is_finite() { let t = (lim1 / scale).floor(); if t >= 65534.0 { 65534 } else { t as u16 } } else { 65535 };
    let mut surv: Vec<u32> = cand.iter().filter(|&&(v, _)| v <= thr).map(|&(_, id)| id).collect();
    let _ = &surv;
    let pass1_survivors = surv.len();
    let t2 = Instant::now();
    // progressive passes over survivor lists
    let mut refined = vec![0usize; d.levels];
    for level in 1..d.levels {
        let mut tables: Vec<Vec<f64>> = Vec::with_capacity(dd);
        let mut shifts = Vec::with_capacity(dd);
        for j in 0..dd {
            let b = d.bits_at(level, j); let bmax = d.bits_at(d.levels - 1, j); let sh = bmax - b;
            let t: Vec<f64> = if b == 0 { vec![0.0] } else { (0..(1usize << b)).map(|c| gap2(y[j], d.edge(j, c << sh), d.edge(j, (c + 1) << sh), w)).collect() };
            tables.push(t); shifts.push(if b == 0 { 8 } else { sh });
        }
        refined[level] = surv.len();
        surv.retain(|&id| {
            let c = &d.codes[id as usize * dd..(id as usize + 1) * dd];
            let mut s = 0.0;
            for j in 0..dd { s += tables[j][(c[j] as usize) >> shifts[j]]; }
            s * shrink * fault() <= if a.ip { lim(tau, d.norms[id as usize]) } else { tau }
        });
    }
    for &id in &surv {
        exact_seen.push((key(&d.vectors[id as usize * dd..(id as usize + 1) * dd], q, a.ip), id));
        n_exact += 1;
    }
    exact_seen.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap().then(a.1.cmp(&b.1)));
    exact_seen.dedup_by_key(|e| e.1);
    if check { for &(ex, id) in &exact_seen { check_bound(id as usize, if a.ip { exact(&d.vectors[id as usize * dd..(id as usize + 1) * dd], q) } else { ex }); } }
    exact_seen.retain(|e| e.0 <= a.r2);
    exact_seen.truncate(a.k);
    if std::env::var("PS_DEBUG").is_ok() && exact_seen.len() == a.k { eprintln!("tau0/tau={:.3} tau1/tau={:.3} m_exact={}", tau0 / exact_seen[a.k - 1].0, tau / exact_seen[a.k - 1].0, n_exact); }
    let t3 = Instant::now();
    let st = Stats { pass1_survivors, blocks, refined, exact: n_exact, t_us: [(t1 - t0).as_secs_f64() * 1e6, (t2 - t1).as_secs_f64() * 1e6, (t3 - t2).as_secs_f64() * 1e6, (t3 - t0).as_secs_f64() * 1e6], tau_hat: tau0 };
    (exact_seen.into_iter().map(|(dist, id)| (id, dist)).collect(), st)
}

/// Upper bound on t * qj over a cell [a, b] of a rotated coordinate, closed by the data range and
/// widened by wd for the data's rotation rounding.
#[inline] fn ub_cell(qj: f64, a: f64, b: f64, lo: f64, hi: f64, wd: f64) -> f64 {
    let (a, b) = (a.max(lo) - wd, b.min(hi) + wd);
    if qj >= 0.0 { qj * b } else { qj * a }
}

/// What native score bounds need for one query (PROVE 4.9): the query in the rotated, uncentred
/// space, <mu, q>, and the slack covering every rounding between the bound sums and the canonical
/// f64 dot product.
struct Native { qt: Vec<f64>, c0: f64, slack: f64, a_sum: f64, wd: f64 }

fn native(d: &Data, q: &[f32]) -> Native {
    let dd = d.d;
    let eps = f64::EPSILON;
    let mut qt = vec![0.0f64; dd];
    for i in 0..dd { let qi = q[i] as f64; let row = &d.rot[i * dd..(i + 1) * dd]; for j in 0..dd { qt[j] += qi * row[j]; } }
    let qn = dot(q, q).sqrt() * (1.0 + 1e-12);
    let c0 = (0..dd).map(|i| d.mean[i] * q[i] as f64).sum::<f64>();
    let mun = d.mean.iter().map(|m| m * m).sum::<f64>().sqrt() * (1.0 + 1e-12);
    let g = canon_gamma(dd);
    let wd = d.w_data * (1.0 + 1e-9);
    // per-coordinate error of the computed qt, as for the rotated query in the L2 guard
    let eq = d.gamma * qn * d.colnorm * (1.0 + 1e-9);
    let span: Vec<f64> = (0..dd).map(|j| d.lo[j].abs().max(d.hi[j].abs()) + wd).collect();
    let a_sum: f64 = (0..dd).map(|j| span[j] * qt[j].abs()).sum();
    let slack = (4.0 * g * a_sum                          // the bound sums and their products
        + span.iter().sum::<f64>() * eq                    // query rotation rounding
        + d.orth * d.max_dev * qn                          // the rotation's orthogonality defect
        + g * d.nmax.sqrt() * qn                           // the canonical dot product's rounding
        + g * mun * qn + 4.0 * eps * c0.abs())             // <mu, q>
        * (1.0 + 1e-9) + 1e-300;
    Native { qt, c0, slack, a_sum, wd }
}

/// Per-dimension score-bound tables for one refinement level, indexed like the distance tables.
fn native_tables(d: &Data, nat: &Native, level: usize) -> (Vec<Vec<f64>>, Vec<usize>) {
    let mut tables = Vec::with_capacity(d.d);
    let mut shifts = Vec::with_capacity(d.d);
    for j in 0..d.d {
        let b = d.bits_at(level, j); let sh = d.bits_at(d.levels - 1, j) - b;
        let t: Vec<f64> = if b == 0 { vec![ub_cell(nat.qt[j], f64::NEG_INFINITY, f64::INFINITY, d.lo[j], d.hi[j], nat.wd)] }
            else { (0..(1usize << b)).map(|c| ub_cell(nat.qt[j], d.edge(j, c << sh), d.edge(j, (c + 1) << sh), d.lo[j], d.hi[j], nat.wd)).collect() };
        tables.push(t); shifts.push(if b == 0 { 8 } else { sh });
    }
    (tables, shifts)
}

/// Whether a vector's score bound at a level can still reach `need` (fault deflates it for tests).
#[inline] fn native_ok(tables: &[Vec<f64>], shifts: &[usize], c: &[u8], nat: &Native, need: f64) -> bool {
    if !need.is_finite() { return true; }
    let mut s = 0.0;
    for j in 0..c.len() { s += tables[j][(c[j] as usize) >> shifts[j]]; }
    let ub = s + nat.c0 + nat.slack - (fault() - 1.0) * nat.a_sum;
    ub >= need - 8.0 * f64::EPSILON * (ub.abs() + need.abs())
}

/// Inner product with native score bounds (PROVE 4.9). In the rotated space
/// <x, q> = sum_j xt_j qt_j + <mu, q>, with xt = R^T (x - mu) and qt = R^T q; each term is at most
/// the cell maximum of t * qt_j. The first pass stores *deficits* (a group's best cell bound minus
/// this cell's), so floors and saturation only lower sums, as for distances. `slack` covers every
/// rounding between these sums and the canonical f64 dot product.
fn search_ip(d: &Data, q: &[f32], mask: &[u64], threads: usize, a: Ask) -> (Vec<(u32, f64)>, Stats) {
    let t0 = Instant::now();
    let dd = d.d;
    let eps = f64::EPSILON;
    let nat = native(d, q);
    let (qt, c0, slack, wd) = (&nat.qt, nat.c0, nat.slack, nat.wd);
    let fault_f = fault();
    let eligible = |i: usize| (mask[i / 64] >> (i % 64)) & 1 == 1;
    let mut samp: Vec<(f64, u32)> = Vec::new();
    let stride = (d.n / 2048).max(1);
    let mut i = 0;
    while a.k != usize::MAX && i < d.n { if eligible(i) { samp.push((key(&d.vectors[i * dd..(i + 1) * dd], q, true), i as u32)); } i += stride; }
    samp.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap().then(a.1.cmp(&b.1)));
    let kth = |v: &[(f64, u32)]| if v.len() >= a.k { v[a.k - 1].0 } else { f64::INFINITY };
    let tau0 = kth(&samp).min(a.r2); // in key space: -score
    // first pass: per-group cell bounds at level 0, their best value and the deficits
    let in_group: Vec<bool> = { let mut v = vec![false; dd]; for gi in 0..d.gx { for slot in 0..4 { let j = d.groups[gi * 4 + slot]; if j >= 0 { v[j as usize] = true; } } } v };
    let free_ub: f64 = (0..dd).filter(|&j| !in_group[j]).map(|j| ub_cell(qt[j], f64::NEG_INFINITY, f64::INFINITY, d.lo[j], d.hi[j], wd)).sum();
    let mut gub = vec![[0.0f64; 16]; d.gx];
    let mut gbest = vec![0.0f64; d.gx];
    for gi in 0..d.gx {
        for code in 0..16usize {
            let (mut s, mut shift) = (0.0, 0);
            for slot in 0..4 {
                let j = d.groups[gi * 4 + slot]; if j < 0 { break; }
                let j = j as usize; let b1 = d.bits_at(0, j);
                let t = (code >> shift) & ((1 << b1) - 1); shift += b1;
                let sh = d.bits_at(d.levels - 1, j) - b1;
                s += ub_cell(qt[j], d.edge(j, t << sh), d.edge(j, (t + 1) << sh), d.lo[j], d.hi[j], wd);
            }
            gub[gi][code] = s;
        }
        gbest[gi] = gub[gi].iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    }
    let best: f64 = gbest.iter().sum::<f64>() + free_ub + c0 + slack;
    let mag: f64 = gbest.iter().map(|v| v.abs()).sum::<f64>() + free_ub.abs() + c0.abs() + slack;
    // deficit budget for a score threshold s: a vector can reach s only if its deficits sum to at
    // most best - s (plus this formula's own rounding)
    let budget = |key_tau: f64| -> f64 { if key_tau.is_finite() { best + key_tau + 8.0 * eps * (mag + key_tau.abs()) } else { f64::INFINITY } };
    let b0 = budget(tau0);
    let dmax: f64 = (0..d.gx).map(|gi| gbest[gi] - gub[gi].iter().cloned().fold(f64::INFINITY, f64::min)).sum();
    let scale = if b0.is_finite() && b0 > 0.0 { b0 / 30000.0 } else { (dmax / 60000.0).max(1e-300) };
    let mut tabs: Vec<[u16; 32]> = (0..d.gx).map(|gi| {
        let mut e = [0u16; 32];
        for code in 0..16 {
            let v = ((gbest[gi] - gub[gi][code]) * (1.0 - 4.0 * eps) * fault_f / scale).floor();
            e[code] = if v >= 65535.0 { 65535 } else if v <= 0.0 { 0 } else { v as u16 };
        }
        e
    }).collect();
    while tabs.len() < d.g { tabs.push([0u16; 32]); } // a norm group, if loaded, adds nothing here
    let thr_of = |bud: f64| -> u16 { if !bud.is_finite() { 65535 } else if bud < 0.0 { 0 } else { let t = (bud / scale * (1.0 + 4.0 * eps)).floor(); if t >= 65534.0 { 65534 } else { t as u16 } } };
    let t1 = Instant::now();
    let (mut cand, blocks) = run_pass(d, &tabs, mask, threads, thr_of(b0));
    let m = if a.k == usize::MAX { 0 } else { a.k.saturating_mul(2).max(640).min(cand.len()) };
    if m > 0 && m < cand.len() { cand.select_nth_unstable(m - 1); }
    let mut exact_seen: Vec<(f64, u32)> = samp.clone();
    let mut n_exact = 0;
    for &(_, id) in &cand[..m] { exact_seen.push((key(&d.vectors[id as usize * dd..(id as usize + 1) * dd], q, true), id)); n_exact += 1; }
    exact_seen.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap().then(a.1.cmp(&b.1)));
    exact_seen.dedup_by_key(|e| e.1);
    let tau = kth(&exact_seen).min(a.r2);
    let thr = thr_of(budget(tau));
    let mut surv: Vec<u32> = cand.iter().filter(|&&(v, _)| v <= thr).map(|&(_, id)| id).collect();
    let pass1_survivors = surv.len();
    let t2 = Instant::now();
    let mut refined = vec![0usize; d.levels];
    let need = -tau; // a vector stays while its score bound reaches this
    for level in 1..d.levels {
        let (tables, shifts) = native_tables(d, &nat, level);
        refined[level] = surv.len();
        surv.retain(|&id| native_ok(&tables, &shifts, &d.codes[id as usize * dd..(id as usize + 1) * dd], &nat, need));
    }
    for &id in &surv {
        exact_seen.push((key(&d.vectors[id as usize * dd..(id as usize + 1) * dd], q, true), id));
        n_exact += 1;
    }
    exact_seen.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap().then(a.1.cmp(&b.1)));
    exact_seen.dedup_by_key(|e| e.1);
    if std::env::var("PS_CHECK_BOUNDS").is_ok() {
        use std::sync::atomic::Ordering::Relaxed;
        for &(k, id) in &exact_seen {
            let (id, score) = (id as usize, -k);
            let (b, t) = (id / 32, id % 32);
            let mut q1: u32 = 0;
            for gi in 0..d.gx {
                let byte = d.pass1[b * d.g * 16 + gi * 16 + (t % 16)];
                q1 += tabs[gi][(if t < 16 { byte & 15 } else { byte >> 4 }) as usize] as u32;
            }
            BOUND_CHECKS.fetch_add(1, Relaxed);
            if best - (q1.min(65535) as f64) * scale * (1.0 - 4.0 * eps) < score { BOUND_VIOLATIONS.fetch_add(1, Relaxed); }
            let c = &d.codes[id * dd..(id + 1) * dd];
            for level in 1..d.levels {
                let mut s = 0.0;
                for j in 0..dd { let (lo, hi) = d.interval(level, j, c[j] as usize); s += ub_cell(qt[j], lo, hi, d.lo[j], d.hi[j], wd); }
                BOUND_CHECKS.fetch_add(1, Relaxed);
                if s + c0 + slack - (fault_f - 1.0) * nat.a_sum < score { BOUND_VIOLATIONS.fetch_add(1, Relaxed); }
            }
        }
    }
    exact_seen.retain(|e| e.0 <= a.r2);
    exact_seen.truncate(a.k);
    let t3 = Instant::now();
    let st = Stats { pass1_survivors, blocks, refined, exact: n_exact, t_us: [(t1 - t0).as_secs_f64() * 1e6, (t2 - t1).as_secs_f64() * 1e6, (t3 - t2).as_secs_f64() * 1e6, (t3 - t0).as_secs_f64() * 1e6], tau_hat: tau0 };
    (exact_seen.into_iter().map(|(dist, id)| (id, dist)).collect(), st)
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let (dir, mask_path, out_path) = (&a[1], &a[2], &a[3]);
    let threads: usize = a.get(4).map(|s| s.parse().unwrap()).unwrap_or(4);
    let a = ask();
    let mut d = Data::load(dir);
    // PS_NORM_GROUP=off measures the first pass without it (the ablation in RESULTS)
    // inner product bounds (PS_IP_BOUNDS): "native" = score bounds (PROVE 4.9), "l2" = bounds
    // derived from distances (4.6-4.7), "auto" (default) = native when vector lengths vary enough
    // (coefficient of variation of |x| >= IP_NATIVE_CV, calibrated by ip_sweep.py, RESULTS R9). Native bounds
    // need the data range (range.f64); without it, "l2" is used.
    if a.ip { d.add_norms(); }
    let ip_bounds = if !a.ip { "l2".to_string() } else {
        let want = std::env::var("PS_IP_BOUNDS").unwrap_or_else(|_| "auto".into());
        assert!(["auto", "native", "l2"].contains(&want.as_str()), "PS_IP_BOUNDS={want}");
        let native = want == "native" || (want == "auto" && d.norm_cv() >= IP_NATIVE_CV);
        if native && d.add_range(dir) { "native".into() } else { "l2".into() }
    };
    let ip_bounds = ip_bounds.as_str();
    if a.ip && ip_bounds != "native" && std::env::var("PS_NORM_GROUP").as_deref() != Ok("off") { d.add_norm_group(); }
    let queries: Vec<f32> = read(&format!("{dir}/queries.f32"));
    let nq = queries.len() / d.d;
    let mask: Vec<u64> = if mask_path == "all" {
        let mut m = vec![0u64; d.npad / 64 + 1];
        for i in 0..d.n { m[i / 64] |= 1 << (i % 64); }
        m
    } else { read(mask_path) };
    let mut f = fs::File::create(out_path).unwrap();
    let mut lat = Vec::new();
    let (mut sum_surv, mut sum_exact, mut sum_blocks, mut sum_res) = (0usize, 0usize, 0usize, 0usize);
    let mut sum_ref = vec![0usize; d.levels];
    let mut stage = [0.0f64; 4];
    for qi in 0..nq {
        let q = &queries[qi * d.d..(qi + 1) * d.d];
        let (res, st) = if std::env::var("PS_MODE").as_deref() == Ok("plain") { plain(&d, q, &mask, threads, a) } else if ip_bounds == "native" { search_ip(&d, q, &mask, threads, a) } else { search(&d, q, &mask, threads, a) };
        write!(f, "{}", res.len()).unwrap();
        let hex = std::env::var("PS_HEX").is_ok();
        for &(id, k) in &res { let dist = if a.ip { -k } else { k }; if hex { write!(f, " {} {:016x}", id, dist.to_bits()).unwrap(); } else { write!(f, " {} {:.17e}", id, dist).unwrap(); } }
        if hex { write!(f, " | surv {} refined {:?} exact {}", st.pass1_survivors, st.refined, st.exact).unwrap(); }
        writeln!(f).unwrap();
        lat.push(st.t_us[3]);
        sum_surv += st.pass1_survivors; sum_exact += st.exact; sum_blocks += st.blocks; sum_res += res.len();
        for l in 0..d.levels { sum_ref[l] += st.refined[l]; }
        for s in 0..4 { stage[s] += st.t_us[s]; }
    }
    if std::env::var("PS_CHECK_BOUNDS").is_ok() { eprintln!("bound self-check: {} violations / {} bounds checked", BOUND_VIOLATIONS.load(std::sync::atomic::Ordering::Relaxed), BOUND_CHECKS.load(std::sync::atomic::Ordering::Relaxed)); }
    lat.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let nqf = nq as f64;
    let lb = d.bits.chunks(d.d).map(|r| r.iter().map(|&x| x as usize).sum::<usize>()).collect::<Vec<_>>();
    let mut bytes = sum_blocks as f64 / nqf * (d.g * 16) as f64;
    for l in 1..d.levels { bytes += sum_ref[l] as f64 / nqf * (lb[l] - lb[l - 1]) as f64 / 8.0; }
    bytes += sum_exact as f64 / nqf * (4 * d.d) as f64;
    println!("{{\"kernel\":\"{}\",\"metric\":\"{}\",\"ip_bounds\":\"{}\",\"k\":{},\"radius\":{},\"results\":{:.1},\"n\":{},\"d\":{},\"threads\":{},\"queries\":{},\"p50_ms\":{:.3},\"p99_ms\":{:.3},\"mean_ms\":{:.3},\"setup_ms\":{:.3},\"pass1_tighten_ms\":{:.3},\"refine_exact_ms\":{:.3},\"pass1_survivors\":{:.1},\"refined\":{:?},\"exact\":{:.1},\"bytes_per_query\":{:.0},\"float32_scan_bytes\":{}}}",
        kernel_name(), if a.ip { "ip" } else { "l2" }, ip_bounds, if a.k == usize::MAX { 0 } else { a.k }, if a.r2.is_finite() { format!("{:e}", a.r2) } else { "null".into() }, sum_res as f64 / nq as f64, d.n, d.d, threads, nq, lat[nq / 2] / 1e3, lat[((nq as f64) * 0.99) as usize].max(lat[nq - 1].min(lat[((nq as f64) * 0.99) as usize])) / 1e3,
        stage[3] / nqf / 1e3, stage[0] / nqf / 1e3, stage[1] / nqf / 1e3, stage[2] / nqf / 1e3,
        sum_surv as f64 / nqf, sum_ref.iter().map(|&x| x as f64 / nqf).collect::<Vec<_>>(), sum_exact as f64 / nqf, bytes, d.n * d.d * 4);
}
