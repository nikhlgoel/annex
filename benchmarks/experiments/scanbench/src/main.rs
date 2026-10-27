//! H5: throughput of the first-pass lower-bound scan (2 bits/dim, d=128) with SIMD table lookups.
//! Layout (fastscan-style): blocks of 32 vectors; per group of 2 dims (4-bit code) 16 bytes per block,
//! byte j = code(vector j) | code(vector j+16) << 4.  LUT: 16 u8 per group (bounds rounded down).
use std::arch::x86_64::*;
use std::time::Instant;

const D: usize = 128;
const G: usize = D / 2; // groups of 2 dims x 2 bits = 4-bit codes
const BLOCK: usize = 32;

fn scalar(codes: &[u8], lut: &[[u8; 16]], nblocks: usize, out: &mut [u16]) {
    for b in 0..nblocks {
        let base = b * G * 16;
        for j in 0..32 {
            let mut s: u32 = 0;
            for g in 0..G {
                let byte = codes[base + g * 16 + (j % 16)];
                let c = if j < 16 { byte & 15 } else { byte >> 4 };
                s += lut[g][c as usize] as u32;
            }
            out[b * 32 + j] = s as u16;
        }
    }
}

#[target_feature(enable = "avx2")]
unsafe fn avx2(codes: &[u8], lut2: &[__m256i], nblocks: usize, out: &mut [u16]) {
    let mask = _mm256_set1_epi8(0x0f);
    let lo16 = _mm256_set1_epi16(0x00ff);
    for b in 0..nblocks {
        let base = codes.as_ptr().add(b * G * 16);
        // accumulators: [vectors 0..15 | 16..31] x [even | odd bytes]
        let (mut a_lo_e, mut a_lo_o, mut a_hi_e, mut a_hi_o) =
            (_mm256_setzero_si256(), _mm256_setzero_si256(), _mm256_setzero_si256(), _mm256_setzero_si256());
        let mut g = 0;
        while g < G {
            // two groups per 256-bit register: lane0 = group g, lane1 = group g+1
            let c = _mm256_loadu_si256(base.add(g * 16) as *const __m256i);
            let t = *lut2.get_unchecked(g / 2);
            let lo = _mm256_shuffle_epi8(t, _mm256_and_si256(c, mask));
            let hi = _mm256_shuffle_epi8(t, _mm256_and_si256(_mm256_srli_epi16(c, 4), mask));
            a_lo_e = _mm256_add_epi16(a_lo_e, _mm256_and_si256(lo, lo16));
            a_lo_o = _mm256_add_epi16(a_lo_o, _mm256_srli_epi16(lo, 8));
            a_hi_e = _mm256_add_epi16(a_hi_e, _mm256_and_si256(hi, lo16));
            a_hi_o = _mm256_add_epi16(a_hi_o, _mm256_srli_epi16(hi, 8));
            g += 2;
        }
        // fold lane1 (group g+1 sums) into lane0
        let f = |v: __m256i| _mm_add_epi16(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
        let (le, lo_, he, ho) = (f(a_lo_e), f(a_lo_o), f(a_hi_e), f(a_hi_o));
        // interleave even/odd back to vector order
        let o = out.as_mut_ptr().add(b * 32);
        _mm_storeu_si128(o as *mut __m128i, _mm_unpacklo_epi16(le, lo_));
        _mm_storeu_si128(o.add(8) as *mut __m128i, _mm_unpackhi_epi16(le, lo_));
        _mm_storeu_si128(o.add(16) as *mut __m128i, _mm_unpacklo_epi16(he, ho));
        _mm_storeu_si128(o.add(24) as *mut __m128i, _mm_unpackhi_epi16(he, ho));
    }
}

/// AVX-512BW, QB queries per pass: the codes are loaded once and looked up in QB tables.
#[target_feature(enable = "avx512f,avx512bw")]
unsafe fn avx512_batch<const QB: usize>(codes: &[u8], lut4: &[[__m512i; QB]], nblocks: usize, out: &mut [Vec<u16>]) {
    let mask = _mm512_set1_epi8(0x0f);
    let lo16 = _mm512_set1_epi16(0x00ff);
    for b in 0..nblocks {
        let base = codes.as_ptr().add(b * G * 16);
        let mut acc = [[_mm512_setzero_si512(); 4]; QB];
        let mut g = 0;
        while g < G {
            let c = _mm512_loadu_si512(base.add(g * 16) as *const _);
            let cl = _mm512_and_si512(c, mask);
            let ch = _mm512_and_si512(_mm512_srli_epi16(c, 4), mask);
            let t = lut4.get_unchecked(g / 4);
            for q in 0..QB {
                let lo = _mm512_shuffle_epi8(t[q], cl);
                let hi = _mm512_shuffle_epi8(t[q], ch);
                acc[q][0] = _mm512_add_epi16(acc[q][0], _mm512_and_si512(lo, lo16));
                acc[q][1] = _mm512_add_epi16(acc[q][1], _mm512_srli_epi16(lo, 8));
                acc[q][2] = _mm512_add_epi16(acc[q][2], _mm512_and_si512(hi, lo16));
                acc[q][3] = _mm512_add_epi16(acc[q][3], _mm512_srli_epi16(hi, 8));
            }
            g += 4;
        }
        for q in 0..QB {
            let f = |v: __m512i| {
                let a = _mm_add_epi16(_mm512_extracti32x4_epi32(v, 0), _mm512_extracti32x4_epi32(v, 1));
                let b2 = _mm_add_epi16(_mm512_extracti32x4_epi32(v, 2), _mm512_extracti32x4_epi32(v, 3));
                _mm_add_epi16(a, b2)
            };
            let (le, lo_, he, ho) = (f(acc[q][0]), f(acc[q][1]), f(acc[q][2]), f(acc[q][3]));
            let o = out[q].as_mut_ptr().add(b * 32);
            _mm_storeu_si128(o as *mut __m128i, _mm_unpacklo_epi16(le, lo_));
            _mm_storeu_si128(o.add(8) as *mut __m128i, _mm_unpackhi_epi16(le, lo_));
            _mm_storeu_si128(o.add(16) as *mut __m128i, _mm_unpacklo_epi16(he, ho));
            _mm_storeu_si128(o.add(24) as *mut __m128i, _mm_unpackhi_epi16(he, ho));
        }
    }
}

fn bench_batch<const QB: usize>(codes: &[u8], lut: &[[u8; 16]], nblocks: usize, threads: usize, reference: &[u16]) {
    let lut4: Vec<[__m512i; QB]> = (0..G / 4).map(|i| {
        let mut regs = [unsafe { _mm512_setzero_si512() }; QB];
        for (q, r) in regs.iter_mut().enumerate() {
            let mut bytes = [0u8; 64];
            for lane in 0..4 { for e in 0..16 { bytes[lane * 16 + e] = lut[4 * i + lane][e].wrapping_add(q as u8 * 0); } }
            *r = unsafe { _mm512_loadu_si512(bytes.as_ptr() as *const _) };
        }
        regs
    }).collect();
    let mut outs: Vec<Vec<u16>> = (0..QB).map(|_| vec![0u16; nblocks * 32]).collect();
    unsafe { avx512_batch::<QB>(codes, &lut4, nblocks.min(1000), &mut outs) };
    let m = nblocks.min(1000) * 32;
    assert_eq!(&outs[0][..m], &reference[..m], "AVX-512 batch kernel disagrees with scalar");
    let reps = 10;
    let t = Instant::now();
    for _ in 0..reps {
        let per = nblocks.div_ceil(threads);
        let lut4 = &lut4;
        std::thread::scope(|s| {
            for ti in 0..threads {
                let start = ti * per; let end = ((ti + 1) * per).min(nblocks);
                if start >= end { continue; }
                let codes = &codes[start * G * 16..];
                s.spawn(move || {
                    let mut o: Vec<Vec<u16>> = (0..QB).map(|_| vec![0u16; (end - start) * 32]).collect();
                    unsafe { avx512_batch::<QB>(codes, lut4, end - start, &mut o) };
                    std::hint::black_box(&o);
                });
            }
        });
    }
    let secs = t.elapsed().as_secs_f64() / reps as f64;
    println!("  AVX-512 batch of {:>2} queries, {} threads: {:.3} ms per pass = {:.3} ms per query, {:.0} M vector-queries/s",
        QB, threads, secs * 1e3, secs * 1e3 / QB as f64, (nblocks * 32 * QB) as f64 / secs / 1e6);
}

fn main() {
    let n: usize = std::env::args().nth(1).map(|s| s.parse().unwrap()).unwrap_or(1_000_000);
    let threads: usize = std::env::args().nth(2).map(|s| s.parse().unwrap()).unwrap_or(1);
    let nblocks = n / BLOCK;
    let mut seed: u64 = 42;
    let mut rnd = || { seed ^= seed << 13; seed ^= seed >> 7; seed ^= seed << 17; seed };
    let codes: Vec<u8> = (0..nblocks * G * 16).map(|_| rnd() as u8).collect();
    let lut: Vec<[u8; 16]> = (0..G).map(|_| { let mut t = [0u8; 16]; for v in t.iter_mut() { *v = (rnd() % 120) as u8; } t }).collect();
    let lut2: Vec<__m256i> = (0..G / 2).map(|i| unsafe {
        _mm256_set_m128i(_mm_loadu_si128(lut[2 * i + 1].as_ptr() as *const __m128i), _mm_loadu_si128(lut[2 * i].as_ptr() as *const __m128i))
    }).collect();

    // correctness against scalar on a prefix
    let check = 1000.min(nblocks);
    let (mut a, mut b) = (vec![0u16; check * 32], vec![0u16; check * 32]);
    scalar(&codes, &lut, check, &mut a);
    unsafe { avx2(&codes, &lut2, check, &mut b) };
    assert_eq!(a, b, "SIMD kernel disagrees with scalar");

    let mut out = vec![0u16; nblocks * 32];
    let reps = 20;
    let t = Instant::now();
    for _ in 0..reps {
        if threads == 1 {
            unsafe { avx2(&codes, &lut2, nblocks, &mut out) };
        } else {
            let per = nblocks.div_ceil(threads);
            std::thread::scope(|s| {
                for (ti, chunk) in out.chunks_mut(per * 32).enumerate() {
                    let codes = &codes[ti * per * G * 16..];
                    let lut2 = &lut2;
                    let nb = chunk.len() / 32;
                    s.spawn(move || unsafe { avx2(codes, lut2, nb, chunk) });
                }
            });
        }
    }
    let secs = t.elapsed().as_secs_f64() / reps as f64;
    if std::env::args().nth(3).as_deref() == Some("batch") {
        let mut reference = vec![0u16; nblocks.min(1000) * 32];
        scalar(&codes, &lut, nblocks.min(1000), &mut reference);
        bench_batch::<1>(&codes, &lut, nblocks, threads, &reference);
        bench_batch::<4>(&codes, &lut, nblocks, threads, &reference);
        bench_batch::<8>(&codes, &lut, nblocks, threads, &reference);
        bench_batch::<16>(&codes, &lut, nblocks, threads, &reference);
    }
    let checksum: u64 = out.iter().map(|&x| x as u64).sum();
    let bytes = (nblocks * G * 16) as f64;
    println!(
        "n={} threads={} : {:.3} ms per full pass, {:.0} M vectors/s, {:.1} GB/s of codes (checksum {})",
        nblocks * 32, threads, secs * 1e3, (nblocks * 32) as f64 / secs / 1e6, bytes / secs / 1e9, checksum % 1000
    );
}
