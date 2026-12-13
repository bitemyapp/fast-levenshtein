// The carries are the high bits of ~Ph and Mh from the previous block.
// Storing ~Ph makes the zero carry at the top of the matrix represent +1.
macro_rules! kernel {
    ($lanes:literal, $v:ty, $($target:meta)?) => {
        const LANES: usize = $lanes;
        type Vector = $v;

        #[inline(always)]
        unsafe fn flat(eq: Vector, p: &mut Vector, m: &mut Vector) {
            let xv = or(eq, *m);
            let xh = or(xor(add(and(eq, *p), *p), *p), eq);
            let ps = left(and_not(*m, or(xh, *p)));
            let ms = left(and(*p, xh));
            *p = update(xv, ms, ps);
            *m = and_not(ps, xv);
        }

        #[inline(always)]
        unsafe fn block(eq: Vector, p: &mut Vector, m: &mut Vector, cp: &mut Vector, cm: &mut Vector) {
            let e = or(eq, right(*cm));
            let xv = or(eq, *m);
            let xh = or(xor(add(and(e, *p), *p), *p), e);
            let ph = and_not(*m, or(xh, *p));
            let mh = and(*p, xh);
            let ps = shift_in(ph, *cp);
            let ms = shift_in(mh, *cm);
            *p = update(xv, ms, ps);
            *m = and_not(ps, xv);
            *cp = ph;
            *cm = mh;
        }

        #[inline(always)]
        unsafe fn column<const H: usize>(row: *const [u64; LANES], p: &mut [Vector], m: &mut [Vector]) {
            let mut cp = load(&[0; LANES]);
            let mut cm = cp;
            let height = if H == 0 { p.len() } else { H };
            for h in 0..height {
                block(load(&*row.add(h)), p.get_unchecked_mut(h), m.get_unchecked_mut(h), &mut cp, &mut cm);
            }
        }

        #[inline(always)]
        unsafe fn finish(p: &[Vector], m: &[Vector], live: &[[u64; LANES]]) -> [i64; LANES] {
            let mut delta = [0; LANES];
            for ((&p, &m), &live) in p.iter().zip(m).zip(live) {
                let p = store(p);
                let m = store(m);
                for lane in 0..LANES {
                    delta[lane] += (p[lane] & live[lane]).count_ones() as i64
                        - (m[lane] & live[lane]).count_ones() as i64;
                }
            }
            delta
        }

        #[inline(always)]
        unsafe fn fixed<const H: usize>(batch: &Batch<LANES>, text: &[u8]) -> [i64; LANES] {
            let mut p = [load(&[u64::MAX; LANES]); H];
            let mut m = [load(&[0; LANES]); H];
            let table = batch.masks.as_ptr();
            if H == 1 {
                for &byte in text {
                    flat(load(&*table.add(byte as usize)), &mut p[0], &mut m[0]);
                }
            } else {
                // Interleave adjacent columns to expose independent carry work.
                let mut pairs = text.chunks_exact(2);
                for pair in &mut pairs {
                    let a = table.add(pair[0] as usize * H);
                    let b = table.add(pair[1] as usize * H);
                    let mut ap = load(&[0; LANES]);
                    let mut am = ap;
                    let mut bp = ap;
                    let mut bm = ap;
                    block(load(&*a), &mut p[0], &mut m[0], &mut ap, &mut am);
                    for h in 1..H {
                        block(load(&*a.add(h)), &mut p[h], &mut m[h], &mut ap, &mut am);
                        block(load(&*b.add(h - 1)), &mut p[h - 1], &mut m[h - 1], &mut bp, &mut bm);
                    }
                    block(load(&*b.add(H - 1)), &mut p[H - 1], &mut m[H - 1], &mut bp, &mut bm);
                }
                if let [byte] = pairs.remainder() {
                    column::<H>(table.add(*byte as usize * H), &mut p, &mut m);
                }
            }
            finish(&p, &m, &batch.live)
        }

        #[inline(always)]
        unsafe fn strip<const H: usize>(
            batch: &Batch<LANES>,
            text: &[u8],
            first: usize,
            positive: &mut [[u64; LANES]],
            negative: &mut [[u64; LANES]],
        ) -> [i64; LANES] {
            let mut p = [load(&[u64::MAX; LANES]); H];
            let mut m = [load(&[0; LANES]); H];
            let table = batch.masks.as_ptr().add(first);
            let last = first + H == batch.height;
            let mut j = 0;
            while j + 1 < text.len() {
                let a = table.add(*text.get_unchecked(j) as usize * batch.height);
                let b = table.add(*text.get_unchecked(j + 1) as usize * batch.height);
                let (mut ap, mut am, mut bp, mut bm) = (
                    load(positive.get_unchecked(j)),
                    load(negative.get_unchecked(j)),
                    load(positive.get_unchecked(j + 1)),
                    load(negative.get_unchecked(j + 1)),
                );
                block(load(&*a), &mut p[0], &mut m[0], &mut ap, &mut am);
                for h in 1..H {
                    block(load(&*a.add(h)), &mut p[h], &mut m[h], &mut ap, &mut am);
                    block(load(&*b.add(h - 1)), &mut p[h - 1], &mut m[h - 1], &mut bp, &mut bm);
                }
                block(load(&*b.add(H - 1)), &mut p[H - 1], &mut m[H - 1], &mut bp, &mut bm);
                if !last {
                    *positive.get_unchecked_mut(j) = store(ap);
                    *negative.get_unchecked_mut(j) = store(am);
                    *positive.get_unchecked_mut(j + 1) = store(bp);
                    *negative.get_unchecked_mut(j + 1) = store(bm);
                }
                j += 2;
            }
            if j < text.len() {
                let row = table.add(*text.get_unchecked(j) as usize * batch.height);
                let mut cp = load(positive.get_unchecked(j));
                let mut cm = load(negative.get_unchecked(j));
                for h in 0..H {
                    block(load(&*row.add(h)), &mut p[h], &mut m[h], &mut cp, &mut cm);
                }
                if !last {
                    *positive.get_unchecked_mut(j) = store(cp);
                    *negative.get_unchecked_mut(j) = store(cm);
                }
            }
            finish(&p, &m, &batch.live[first..first + H])
        }

        $(#[$target])?
        pub(crate) unsafe fn run(
            batch: &Batch<LANES>,
            text: &[u8],
            positive: &mut Vec<[u64; LANES]>,
            negative: &mut Vec<[u64; LANES]>,
        ) -> [i64; LANES] {
            match batch.height {
                1 => fixed::<1>(batch, text),
                2 => fixed::<2>(batch, text),
                3 => fixed::<3>(batch, text),
                4 => fixed::<4>(batch, text),
                5 => fixed::<5>(batch, text),
                6 => fixed::<6>(batch, text),
                7 => fixed::<7>(batch, text),
                height if LANES == 4 || LANES == 8 => {
                    positive.resize(text.len(), [0; LANES]);
                    negative.resize(text.len(), [0; LANES]);
                    positive.fill([0; LANES]);
                    negative.fill([0; LANES]);
                    let mut delta = [0; LANES];
                    for first in (0..height).step_by(4) {
                        let result = match height - first {
                            1 => strip::<1>(batch, text, first, positive, negative),
                            2 => strip::<2>(batch, text, first, positive, negative),
                            3 => strip::<3>(batch, text, first, positive, negative),
                            _ => strip::<4>(batch, text, first, positive, negative),
                        };
                        for lane in 0..LANES {
                            delta[lane] += result[lane];
                        }
                    }
                    delta
                }
                height => {
                    positive.resize(height, [0; LANES]);
                    negative.resize(height, [0; LANES]);
                    positive.fill([u64::MAX; LANES]);
                    negative.fill([0; LANES]);
                    // These architectures permit unaligned table loads, but
                    // Vector references still require Vector alignment. Use
                    // unaligned loads and stores for heap-backed state.
                    let table = batch.masks.as_ptr();
                    for &byte in text {
                        let row = table.add(byte as usize * height);
                        let mut cp = load(&[0; LANES]);
                        let mut cm = cp;
                        for h in 0..height {
                            let p = positive.get_unchecked_mut(h);
                            let m = negative.get_unchecked_mut(h);
                            let mut pv = load(p);
                            let mut mv = load(m);
                            block(load(&*row.add(h)), &mut pv, &mut mv, &mut cp, &mut cm);
                            *p = store(pv);
                            *m = store(mv);
                        }
                    }
                    let mut delta = [0; LANES];
                    for ((p, m), live) in positive.iter().zip(negative.iter()).zip(&batch.live) {
                        for lane in 0..LANES {
                            delta[lane] += (p[lane] & live[lane]).count_ones() as i64
                                - (m[lane] & live[lane]).count_ones() as i64;
                        }
                    }
                    delta
                }
            }
        }
    };
}

// Mh is a subset of ~Ph, even after the carry shift. That removes one
// AND from the usual bitwise select.
macro_rules! common {
    () => {
        #[inline(always)]
        unsafe fn update(xv: Vector, ms: Vector, ps: Vector) -> Vector {
            or(ms, and_not(xv, ps))
        }
        #[inline(always)]
        unsafe fn shift_in(hi: Vector, lo: Vector) -> Vector {
            or(left(hi), right(lo))
        }
    };
}

pub(crate) mod scalar {
    use crate::Batch;
    kernel!(1, u64,);
    common!();
    #[inline(always)]
    unsafe fn load(x: &[u64; 1]) -> u64 {
        x[0]
    }
    #[inline(always)]
    unsafe fn store(x: u64) -> [u64; 1] {
        [x]
    }
    #[inline(always)]
    unsafe fn or(a: u64, b: u64) -> u64 {
        a | b
    }
    #[inline(always)]
    unsafe fn xor(a: u64, b: u64) -> u64 {
        a ^ b
    }
    #[inline(always)]
    unsafe fn and(a: u64, b: u64) -> u64 {
        a & b
    }
    #[inline(always)]
    unsafe fn and_not(a: u64, b: u64) -> u64 {
        !a & b
    }
    #[inline(always)]
    unsafe fn add(a: u64, b: u64) -> u64 {
        a.wrapping_add(b)
    }
    #[inline(always)]
    unsafe fn left(a: u64) -> u64 {
        a << 1
    }
    #[inline(always)]
    unsafe fn right(a: u64) -> u64 {
        a >> 63
    }
}

#[cfg(target_arch = "x86_64")]
pub(crate) mod avx2 {
    use crate::Batch;
    use std::arch::x86_64::*;
    kernel!(4, __m256i, target_feature(enable = "avx2"));
    common!();
    #[inline(always)]
    unsafe fn load(x: &[u64; 4]) -> Vector {
        _mm256_loadu_si256(x.as_ptr().cast())
    }
    #[inline(always)]
    unsafe fn store(x: Vector) -> [u64; 4] {
        std::mem::transmute(x)
    }
    #[inline(always)]
    unsafe fn or(a: Vector, b: Vector) -> Vector {
        _mm256_or_si256(a, b)
    }
    #[inline(always)]
    unsafe fn xor(a: Vector, b: Vector) -> Vector {
        _mm256_xor_si256(a, b)
    }
    #[inline(always)]
    unsafe fn and(a: Vector, b: Vector) -> Vector {
        _mm256_and_si256(a, b)
    }
    #[inline(always)]
    unsafe fn and_not(a: Vector, b: Vector) -> Vector {
        _mm256_andnot_si256(a, b)
    }
    #[inline(always)]
    unsafe fn add(a: Vector, b: Vector) -> Vector {
        _mm256_add_epi64(a, b)
    }
    #[inline(always)]
    unsafe fn left(a: Vector) -> Vector {
        _mm256_add_epi64(a, a)
    }
    #[inline(always)]
    unsafe fn right(a: Vector) -> Vector {
        _mm256_srli_epi64::<63>(a)
    }
}

#[cfg(target_arch = "x86_64")]
pub(crate) mod avx512 {
    use crate::Batch;
    use std::arch::x86_64::*;
    kernel!(8, __m512i, target_feature(enable = "avx512f,avx512vbmi2"));
    #[inline(always)]
    unsafe fn load(x: &[u64; 8]) -> Vector {
        _mm512_loadu_si512(x.as_ptr().cast())
    }
    #[inline(always)]
    unsafe fn store(x: Vector) -> [u64; 8] {
        std::mem::transmute(x)
    }
    #[inline(always)]
    unsafe fn or(a: Vector, b: Vector) -> Vector {
        _mm512_or_si512(a, b)
    }
    #[inline(always)]
    unsafe fn xor(a: Vector, b: Vector) -> Vector {
        _mm512_xor_si512(a, b)
    }
    #[inline(always)]
    unsafe fn and(a: Vector, b: Vector) -> Vector {
        _mm512_and_si512(a, b)
    }
    #[inline(always)]
    unsafe fn and_not(a: Vector, b: Vector) -> Vector {
        _mm512_andnot_si512(a, b)
    }
    #[inline(always)]
    unsafe fn add(a: Vector, b: Vector) -> Vector {
        _mm512_add_epi64(a, b)
    }
    #[inline(always)]
    unsafe fn left(a: Vector) -> Vector {
        _mm512_add_epi64(a, a)
    }
    #[inline(always)]
    unsafe fn right(a: Vector) -> Vector {
        _mm512_srli_epi64::<63>(a)
    }
    #[inline(always)]
    unsafe fn update(xv: Vector, ms: Vector, ps: Vector) -> Vector {
        _mm512_ternarylogic_epi64::<0xca>(xv, ms, ps)
    }
    #[inline(always)]
    unsafe fn shift_in(hi: Vector, lo: Vector) -> Vector {
        _mm512_shldi_epi64::<1>(hi, lo)
    }
}

#[cfg(target_arch = "aarch64")]
pub(crate) mod neon {
    use crate::Batch;
    use std::arch::aarch64::*;
    kernel!(2, uint64x2_t, target_feature(enable = "neon"));
    #[inline(always)]
    unsafe fn load(x: &[u64; 2]) -> Vector {
        vld1q_u64(x.as_ptr())
    }
    #[inline(always)]
    unsafe fn store(x: Vector) -> [u64; 2] {
        std::mem::transmute(x)
    }
    #[inline(always)]
    unsafe fn or(a: Vector, b: Vector) -> Vector {
        vorrq_u64(a, b)
    }
    #[inline(always)]
    unsafe fn xor(a: Vector, b: Vector) -> Vector {
        veorq_u64(a, b)
    }
    #[inline(always)]
    unsafe fn and(a: Vector, b: Vector) -> Vector {
        vandq_u64(a, b)
    }
    #[inline(always)]
    unsafe fn and_not(a: Vector, b: Vector) -> Vector {
        vbicq_u64(b, a)
    }
    #[inline(always)]
    unsafe fn add(a: Vector, b: Vector) -> Vector {
        vaddq_u64(a, b)
    }
    #[inline(always)]
    unsafe fn left(a: Vector) -> Vector {
        vshlq_n_u64::<1>(a)
    }
    #[inline(always)]
    unsafe fn right(a: Vector) -> Vector {
        vshrq_n_u64::<63>(a)
    }
    #[inline(always)]
    unsafe fn update(xv: Vector, ms: Vector, ps: Vector) -> Vector {
        vbslq_u64(xv, ms, ps)
    }
    #[inline(always)]
    unsafe fn shift_in(hi: Vector, lo: Vector) -> Vector {
        vsriq_n_u64::<63>(left(hi), lo)
    }
}

/// Sweep 128-bit pattern blocks across the text. Only two bits per text
/// column cross a block boundary, so a single pair needs no SIMD padding.
pub(crate) fn single_long(batch: &crate::Batch<1>, text: &[u8], carries: &mut Vec<u8>) -> usize {
    carries.resize(text.len(), 0);
    carries.fill(0);
    let mut distance = text.len() as i64;
    let mut masks = [0u128; 256];
    let alphabet_len = batch.masks.len() / batch.height;
    for (pair, live) in batch.live.chunks(2).enumerate() {
        let block = pair * 2;
        let has_upper = live.len() == 2;
        for (id, mask) in masks[..alphabet_len].iter_mut().enumerate() {
            let row = id * batch.height;
            let low = batch.masks[row + block][0] as u128;
            let high = if has_upper {
                batch.masks[row + block + 1][0] as u128
            } else {
                0
            };
            *mask = low | (high << 64);
        }
        let mut p = u128::MAX;
        let mut m = 0u128;
        for (&byte, carry) in text.iter().zip(carries.iter_mut()) {
            let eq = masks[byte as usize];
            let incoming = *carry as u128;
            let e = eq | (incoming >> 1);
            let xv = eq | m;
            let xh = (((e & p).wrapping_add(p)) ^ p) | e;
            let ph = (xh | p) & !m;
            let mh = p & xh;
            let ps = (ph << 1) | (incoming & 1);
            p = ((mh << 1) | (incoming >> 1)) | (!xv & ps);
            m = xv & !ps;
            *carry = ((ph >> 127) | ((mh >> 127) << 1)) as u8;
        }
        let mask = live[0][0] as u128 | ((live.get(1).map_or(0, |row| row[0]) as u128) << 64);
        distance += (p & mask).count_ones() as i64 - (m & mask).count_ones() as i64;
    }
    distance as usize
}

#[cfg(target_arch = "x86_64")]
pub(crate) mod short_avx2 {
    use crate::{put, Word};
    use std::arch::x86_64::*;
    use std::ffi::c_long;
    use std::mem::MaybeUninit;

    macro_rules! short_kernel {
        ($name:ident, $lane:ty, $lanes:literal, $add:ident) => {
            #[inline(always)]
            unsafe fn $name<const K: usize>(
                words: &[Word<'_>],
                texts: &[Vec<u8>],
                alphabet_len: usize,
                start: usize,
                end: usize,
                out: &mut [MaybeUninit<c_long>],
                rows: &[usize],
            ) {
                let mut table = vec![[[0 as $lane; $lanes]; K]; alphabet_len];
                let mut live = [[0 as $lane; $lanes]; K];
                for (lane, word) in texts[start..end].iter().enumerate() {
                    let group = lane / $lanes;
                    let slot = lane % $lanes;
                    live[group][slot] = <$lane>::MAX >> (<$lane>::BITS as usize - word.len());
                    for (bit, &byte) in word.iter().enumerate() {
                        table[byte as usize][group][slot] |= 1 << bit;
                    }
                }

                for t in start + 1..words.len() {
                    let text = &words[t];
                    let mut p = [_mm256_set1_epi64x(-1); K];
                    let mut m = [_mm256_setzero_si256(); K];
                    for &byte in &texts[t] {
                        let masks = &table[byte as usize];
                        for k in 0..K {
                            let eq = _mm256_loadu_si256(masks[k].as_ptr().cast());
                            let xv = _mm256_or_si256(eq, m[k]);
                            let xh = _mm256_or_si256(
                                _mm256_xor_si256($add(_mm256_and_si256(eq, p[k]), p[k]), p[k]),
                                eq,
                            );
                            let ph = _mm256_andnot_si256(m[k], _mm256_or_si256(xh, p[k]));
                            let mh = _mm256_and_si256(p[k], xh);
                            let ps = $add(ph, ph);
                            let ms = $add(mh, mh);
                            p[k] = _mm256_or_si256(ms, _mm256_andnot_si256(xv, ps));
                            m[k] = _mm256_andnot_si256(ps, xv);
                        }
                    }
                    for k in 0..(t.min(end) - start).div_ceil($lanes) {
                        let p: [$lane; $lanes] = std::mem::transmute(p[k]);
                        let m: [$lane; $lanes] = std::mem::transmute(m[k]);
                        let begin = start + k * $lanes;
                        let limit = (begin + $lanes).min(t.min(end));
                        for (lane, pattern) in words[begin..limit].iter().enumerate() {
                            let distance = text.bytes.len()
                                + (p[lane] & live[k][lane]).count_ones() as usize
                                - (m[lane] & live[k][lane]).count_ones() as usize;
                            put(out, rows, pattern.index, text.index, distance);
                        }
                    }
                }
            }
        };
    }

    short_kernel!(short8, u8, 32, _mm256_add_epi8);
    short_kernel!(short16, u16, 16, _mm256_add_epi16);
    short_kernel!(short32, u32, 8, _mm256_add_epi32);
    short_kernel!(short64, u64, 4, _mm256_add_epi64);

    #[target_feature(enable = "avx2")]
    pub(crate) unsafe fn run(
        words: &[Word<'_>],
        texts: &[Vec<u8>],
        alphabet_len: usize,
        first_nonempty: usize,
        out: &mut [MaybeUninit<c_long>],
        rows: &[usize],
    ) -> usize {
        let after_short = words.partition_point(|word| word.bytes.len() <= 64);
        let mut end = after_short.min(words.len().saturating_sub(1));
        // Pad wider vectors with the next-shorter patterns before moving to
        // smaller lane widths. This avoids paying for a partly empty vector
        // on both sides of a width boundary.
        macro_rules! process {
            ($name:ident, $cutoff:literal, $lanes:literal) => {
                let cutoff = words.partition_point(|word| word.bytes.len() <= $cutoff);
                let vectors = end.saturating_sub(cutoff).div_ceil($lanes);
                let start = end.saturating_sub(vectors * $lanes).max(first_nonempty);
                while end > start {
                    let begin = end.saturating_sub($lanes * 4).max(start);
                    match (end - begin).div_ceil($lanes) {
                        1 => $name::<1>(words, texts, alphabet_len, begin, end, out, rows),
                        2 => $name::<2>(words, texts, alphabet_len, begin, end, out, rows),
                        3 => $name::<3>(words, texts, alphabet_len, begin, end, out, rows),
                        _ => $name::<4>(words, texts, alphabet_len, begin, end, out, rows),
                    }
                    end = begin;
                }
            };
        }
        process!(short64, 32, 4);
        process!(short32, 16, 8);
        process!(short16, 8, 16);
        process!(short8, 0, 32);
        after_short
    }
}
