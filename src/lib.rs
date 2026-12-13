//! Exact Levenshtein distances over bytes, in packed upper-triangle order.
//!
//! Each SIMD lane holds the Myers state of a different pattern. Pattern
//! tables can be reused across text strings. Very long, unpaired patterns
//! use a 128-bit kernel that carries only two bits per text column.

use std::ffi::{c_char, c_int, c_long, c_void, CStr};
use std::mem::{size_of, MaybeUninit};
use std::ptr;

mod kernels;

#[derive(Clone, Copy)]
struct Word<'a> {
    bytes: &'a [u8],
    index: usize,
}

impl Word<'_> {
    fn blocks(&self) -> usize {
        self.bytes.len().div_ceil(64)
    }
}

fn pair_count(n: usize) -> Option<usize> {
    let odd_factor = if n % 2 == 0 { n.saturating_sub(1) } else { n };
    (n / 2).checked_mul(odd_factor)
}

fn row_offset(index: usize, count: usize, pairs: usize) -> usize {
    pairs - pair_count(count - index).unwrap()
}

fn put(out: &mut [MaybeUninit<c_long>], rows: &[usize], a: usize, b: usize, d: usize) {
    let (first, second) = (a.min(b), a.max(b));
    out[rows[first] + second - first - 1].write(d as c_long);
}

struct Batch<const LANES: usize> {
    // Indexed by [compressed byte][block][lane].
    masks: Vec<[u64; LANES]>,
    live: Vec<[u64; LANES]>,
    height: usize,
}

impl<const LANES: usize> Batch<LANES> {
    fn new(patterns: &[Word<'_>], alphabet: &[usize; 256], alphabet_len: usize) -> Self {
        let height = patterns.last().unwrap().blocks();
        let mut masks = vec![[0; LANES]; alphabet_len * height];
        let mut live = vec![[0; LANES]; height];
        for (lane, pattern) in patterns.iter().enumerate() {
            for (block, bytes) in pattern.bytes.chunks(64).enumerate() {
                live[block][lane] = u64::MAX >> (64 - bytes.len());
                for (bit, &byte) in bytes.iter().enumerate() {
                    masks[alphabet[byte as usize] * height + block][lane] |= 1 << bit;
                }
            }
        }
        Self {
            masks,
            live,
            height,
        }
    }
}

type Kernel<const LANES: usize> =
    unsafe fn(&Batch<LANES>, &[u8], &mut Vec<[u64; LANES]>, &mut Vec<[u64; LANES]>) -> [i64; LANES];

fn compute<const LANES: usize>(
    words: &[Word<'_>],
    texts: &[Vec<u8>],
    alphabet: &[usize; 256],
    alphabet_len: usize,
    out: &mut [MaybeUninit<c_long>],
    rows: &[usize],
    run: Kernel<LANES>,
) {
    let mut positive = Vec::new();
    let mut negative = Vec::new();
    let first_nonempty = words.partition_point(|word| word.bytes.is_empty());
    for i in 0..first_nonempty {
        for text in &words[i + 1..] {
            put(out, rows, words[i].index, text.index, text.bytes.len());
        }
    }

    #[allow(unused_mut)]
    let mut start = first_nonempty;
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2") {
        // SAFETY: AVX2 availability was checked above.
        start = unsafe {
            kernels::short_avx2::run(words, texts, alphabet_len, first_nonempty, out, rows)
        };
    }
    let mut carries = Vec::new();
    let limit = words.len() - 1;
    let tail_length = words[limit].bytes.len();
    let tail_start = words.partition_point(|word| word.bytes.len() < tail_length);
    let tail_count = words.len() - tail_start;
    // A circular assignment fills lanes on equal-length pairs that would
    // otherwise occupy the partially filled diagonal of the triangle.
    let balanced = LANES >= 4
        && tail_length > 64
        && tail_count > LANES + LANES / 2
        && tail_count <= 2 * LANES + 1;
    let end_patterns = if balanced { tail_start } else { limit };
    while start < end_patterns {
        let height = words[start].blocks();
        // Keep similar heights together so a single unusually long pattern
        // cannot inflate the work of the other lanes.
        let mut end = start + 1;
        while end < end_patterns
            && end - start < LANES
            && (words[end].blocks() == height || (height > 1 && words[end].blocks() <= height + 2))
        {
            end += 1;
        }
        let patterns = &words[start..end];
        if patterns.len() == 1 && height > 16 {
            let pattern = &patterns[0];
            let batch = Batch::<1>::new(patterns, alphabet, alphabet_len);
            for (text, ids) in words[start + 1..].iter().zip(&texts[start + 1..]) {
                let distance = kernels::single_long(&batch, ids, &mut carries);
                put(out, rows, pattern.index, text.index, distance);
            }
            start = end;
            continue;
        }
        let batch = Batch::<LANES>::new(patterns, alphabet, alphabet_len);
        for t in start + 1..words.len() {
            let text = &words[t];
            // SAFETY: compute is called with a kernel supported by this CPU.
            let delta = unsafe { run(&batch, &texts[t], &mut positive, &mut negative) };
            for (lane, pattern) in patterns[..(t.min(end) - start)].iter().enumerate() {
                put(
                    out,
                    rows,
                    pattern.index,
                    text.index,
                    (text.bytes.len() as i64 + delta[lane]) as usize,
                );
            }
        }
        start = end;
    }
    if balanced {
        let tail = &words[tail_start..];
        let mut patterns = Vec::with_capacity(LANES);
        for (t, text) in tail.iter().enumerate() {
            let count =
                (tail_count - 1) / 2 + usize::from(tail_count % 2 == 0 && t < tail_count / 2);
            patterns.clear();
            patterns.extend((1..=count).map(|step| tail[(t + step) % tail_count]));
            let batch = Batch::<LANES>::new(&patterns, alphabet, alphabet_len);
            // SAFETY: compute is called with a kernel supported by this CPU.
            let delta =
                unsafe { run(&batch, &texts[tail_start + t], &mut positive, &mut negative) };
            for (lane, pattern) in patterns.iter().enumerate() {
                put(
                    out,
                    rows,
                    pattern.index,
                    text.index,
                    (text.bytes.len() as i64 + delta[lane]) as usize,
                );
            }
        }
    }
}

fn fill(input: &[&[u8]], out: &mut [MaybeUninit<c_long>]) {
    let count = input.len();
    if out.is_empty() {
        return;
    }
    let mut words: Vec<_> = input
        .iter()
        .enumerate()
        .map(|(index, &bytes)| Word { bytes, index })
        .collect();
    words.sort_unstable_by_key(|word| (word.bytes.len(), word.index));

    let mut alphabet = [usize::MAX; 256];
    let mut alphabet_len = 0;
    let texts: Vec<Vec<u8>> = words
        .iter()
        .map(|word| {
            word.bytes
                .iter()
                .map(|&byte| {
                    let id = &mut alphabet[byte as usize];
                    if *id == usize::MAX {
                        *id = alphabet_len;
                        alphabet_len += 1;
                    }
                    *id as u8
                })
                .collect()
        })
        .collect();
    let rows: Vec<_> = (0..count)
        .map(|index| row_offset(index, count, out.len()))
        .collect();

    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx512f")
            && std::arch::is_x86_feature_detected!("avx512vbmi2")
        {
            compute(
                &words,
                &texts,
                &alphabet,
                alphabet_len,
                out,
                &rows,
                kernels::avx512::run,
            );
            return;
        }
        if std::arch::is_x86_feature_detected!("avx2") {
            compute(
                &words,
                &texts,
                &alphabet,
                alphabet_len,
                out,
                &rows,
                kernels::avx2::run,
            );
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    if std::arch::is_aarch64_feature_detected!("neon") {
        compute(
            &words,
            &texts,
            &alphabet,
            alphabet_len,
            out,
            &rows,
            kernels::neon::run,
        );
        return;
    }
    compute(
        &words,
        &texts,
        &alphabet,
        alphabet_len,
        out,
        &rows,
        kernels::scalar::run,
    );
}

/// Returns `d(0,1), d(0,2), ..., d(1,2), ...`. Embedded NULs are ordinary bytes.
///
/// Panics if the output size or input lengths are not representable.
pub fn all_pairs(input: &[&[u8]]) -> Vec<c_long> {
    let pairs = pair_count(input.len()).expect("too many pairs");
    assert!(input.iter().all(|word| word.len() <= c_long::MAX as usize));
    let mut out = Vec::with_capacity(pairs);
    fill(input, &mut out.spare_capacity_mut()[..pairs]);
    // SAFETY: fill writes each packed upper-triangle slot exactly once.
    unsafe { out.set_len(pairs) };
    out
}

#[repr(C)]
pub struct DistancesResult {
    pub distances: *mut c_long,
    pub count: c_int,
}

unsafe extern "C" {
    fn malloc(size: usize) -> *mut c_void;
    fn free(pointer: *mut c_void);
}

/// C benchmark entry point. The caller owns both allocations and frees them
/// using C's `free`. Returns null for invalid sizes or allocation failure
/// in either of the two returned allocations.
///
/// # Safety
/// For a positive count, `words` must point to that many readable pointers
/// to immutable NUL-terminated strings, valid for the duration of the call.
#[no_mangle]
pub unsafe extern "C" fn distances(
    words: *const *const c_char,
    word_count: c_int,
) -> *mut DistancesResult {
    let Ok(count) = usize::try_from(word_count) else {
        return ptr::null_mut();
    };
    let Some(pairs) = pair_count(count) else {
        return ptr::null_mut();
    };
    let Ok(result_count) = c_int::try_from(pairs) else {
        return ptr::null_mut();
    };
    let Some(bytes) = pairs.max(1).checked_mul(size_of::<c_long>()) else {
        return ptr::null_mut();
    };
    if bytes > isize::MAX as usize || (count > 0 && words.is_null()) {
        return ptr::null_mut();
    }
    let mut input = Vec::with_capacity(count);
    for i in 0..count {
        let word = *words.add(i);
        if word.is_null() {
            return ptr::null_mut();
        }
        let word = CStr::from_ptr(word).to_bytes();
        if word.len() > c_long::MAX as usize {
            return ptr::null_mut();
        }
        input.push(word);
    }

    let result = malloc(size_of::<DistancesResult>()).cast::<DistancesResult>();
    if result.is_null() {
        return result;
    }
    let output = malloc(bytes).cast::<MaybeUninit<c_long>>();
    if output.is_null() {
        free(result.cast());
        return ptr::null_mut();
    }
    fill(&input, std::slice::from_raw_parts_mut(output, pairs));
    result.write(DistancesResult {
        distances: output.cast(),
        count: result_count,
    });
    result
}
