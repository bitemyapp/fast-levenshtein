use std::ffi::c_long;
use std::mem::MaybeUninit;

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

/// Runs strings of at most 64 bytes through one 64-bit word. For a handful of
/// them, this takes less time than setting up anything faster.
pub(crate) fn tiny(strings: &[&[u8]], out: &mut [MaybeUninit<c_long>]) {
    let mut masks = [0u64; 256];
    let mut slots = out.iter_mut();
    for (i, pattern) in strings.iter().enumerate() {
        for (bit, &byte) in pattern.iter().enumerate() {
            masks[byte as usize] |= 1 << bit;
        }
        let live = u64::MAX.checked_shr(64 - pattern.len() as u32).unwrap_or(0);
        let step = |(p, m): (u64, u64), byte: u8| {
            let eq = masks[byte as usize];
            let xv = eq | m;
            let xh = ((eq & p).wrapping_add(p) ^ p) | eq;
            let ps = ((m | !(xh | p)) << 1) | 1;
            let ms = (p & xh) << 1;
            (ms | !(xv | ps), ps & xv)
        };
        let mut put = |text: &[u8], (p, m): (u64, u64)| {
            let (more, fewer) = ((p & live).count_ones(), (m & live).count_ones());
            let distance = text.len() + more as usize - fewer as usize;
            slots.next().unwrap().write(distance as c_long);
        };
        // Two texts at a time, because one spends most of it waiting for the
        // results of the previous column.
        let start = (u64::MAX, 0);
        let (pairs, last) = strings[i + 1..].as_chunks();
        for &[a, b] in pairs {
            let (mut a_state, mut b_state) = (start, start);
            for (&x, &y) in a.iter().zip(b) {
                a_state = step(a_state, x);
                b_state = step(b_state, y);
            }
            let both = a.len().min(b.len());
            put(
                a,
                a[both..].iter().fold(a_state, |state, &x| step(state, x)),
            );
            put(
                b,
                b[both..].iter().fold(b_state, |state, &y| step(state, y)),
            );
        }
        for text in last {
            put(text, text.iter().fold(start, |state, &x| step(state, x)));
        }
        for &byte in *pattern {
            masks[byte as usize] = 0;
        }
    }
}
