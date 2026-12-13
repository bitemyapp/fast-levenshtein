//! Exact Levenshtein distances over bytes, in packed upper-triangle order.
//!
//! Every kernel uses the Myers bit-vector recurrence, with its state held
//! for many patterns at once in SIMD lanes. Pattern tables are reused across
//! text strings. The x86-64 kernels are in `x86`, the rest in `kernels`.

use std::ffi::{c_char, c_int, c_long, c_void, CStr};
use std::mem::{size_of, MaybeUninit};
use std::ptr;

mod kernels;
#[cfg(target_arch = "x86_64")]
mod x86;

/// The strings sorted by length, with bytes renumbered to be contiguous.
struct Input<'a> {
    texts: Vec<&'a [u8]>,
    /// Position of each text in the caller's order.
    index: Vec<usize>,
    /// Number of distinct bytes. Every text byte is below it.
    alphabet: usize,
}

/// The packed upper triangle being filled in.
struct Matrix<'a> {
    out: &'a mut [MaybeUninit<c_long>],
    /// `out[base[i] + j]` is the distance of `i` and `j`, for `i < j`.
    base: Vec<usize>,
}

impl<'a> Matrix<'a> {
    fn new(count: usize, out: &'a mut [MaybeUninit<c_long>]) -> Self {
        let base = (0..count)
            .map(|i| {
                let start = out.len() - pair_count(count - i).unwrap();
                start.wrapping_sub(i + 1)
            })
            .collect();
        Self { out, base }
    }

    #[inline(always)]
    fn put(&mut self, a: usize, b: usize, distance: usize) {
        let slot = if a < b {
            self.base[a].wrapping_add(b)
        } else {
            self.base[b].wrapping_add(a)
        };
        self.out[slot].write(distance as c_long);
    }
}

fn pair_count(n: usize) -> Option<usize> {
    let odd_factor = if n.is_multiple_of(2) {
        n.saturating_sub(1)
    } else {
        n
    };
    (n / 2).checked_mul(odd_factor)
}

struct Batch<const LANES: usize> {
    // Indexed by [compressed byte][block][lane].
    masks: Vec<[u64; LANES]>,
    live: Vec<[u64; LANES]>,
    height: usize,
}

impl<const LANES: usize> Batch<LANES> {
    fn new(patterns: &[&[u8]], alphabet: usize) -> Self {
        let height = patterns.last().unwrap().len().div_ceil(64);
        let mut masks = vec![[0; LANES]; alphabet * height];
        let mut live = vec![[0; LANES]; height];
        for (lane, pattern) in patterns.iter().enumerate() {
            for (block, ids) in pattern.chunks(64).enumerate() {
                live[block][lane] = u64::MAX >> (64 - ids.len());
                for (bit, &id) in ids.iter().enumerate() {
                    masks[id as usize * height + block][lane] |= 1 << bit;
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

/// Fills the matrix with a kernel that takes one pattern per lane.
fn compute<const LANES: usize>(input: &Input<'_>, out: &mut Matrix<'_>, run: Kernel<LANES>) {
    let Input { texts, index, .. } = input;
    let mut positive = Vec::new();
    let mut negative = Vec::new();
    let mut carries = Vec::new();
    let first_nonempty = texts.partition_point(|text| text.is_empty());
    for i in 0..first_nonempty {
        for t in i + 1..texts.len() {
            out.put(index[i], index[t], texts[t].len());
        }
    }

    let mut start = first_nonempty;
    let limit = texts.len() - 1;
    while start < limit {
        let blocks = |i: usize| texts[i].len().div_ceil(64);
        let height = blocks(start);
        // Keep similar heights together so a single unusually long pattern
        // cannot inflate the work of the other lanes.
        let mut end = start + 1;
        while end < limit
            && end - start < LANES
            && (blocks(end) == height || (height > 1 && blocks(end) <= height + 2))
        {
            end += 1;
        }
        let patterns = &texts[start..end];
        if patterns.len() == 1 && height > 16 {
            let batch = Batch::<1>::new(patterns, input.alphabet);
            for t in start + 1..texts.len() {
                let distance = kernels::single_long(&batch, texts[t], &mut carries);
                out.put(index[start], index[t], distance);
            }
            start = end;
            continue;
        }
        let batch = Batch::<LANES>::new(patterns, input.alphabet);
        for t in start + 1..texts.len() {
            // SAFETY: compute is called with a kernel supported by this CPU.
            let delta = unsafe { run(&batch, texts[t], &mut positive, &mut negative) };
            for (lane, &pattern) in index[start..t.min(end)].iter().enumerate() {
                let distance = (texts[t].len() as i64 + delta[lane]) as usize;
                out.put(pattern, index[t], distance);
            }
        }
        start = end;
    }
}

/// Instruction sets with a kernel of their own.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Isa {
    #[cfg(target_arch = "x86_64")]
    Avx512,
    #[cfg(target_arch = "x86_64")]
    Avx2,
    #[cfg(target_arch = "aarch64")]
    Neon,
    Scalar,
}

impl Isa {
    /// Fastest first.
    const ALL: &'static [Isa] = &[
        #[cfg(target_arch = "x86_64")]
        Isa::Avx512,
        #[cfg(target_arch = "x86_64")]
        Isa::Avx2,
        #[cfg(target_arch = "aarch64")]
        Isa::Neon,
        Isa::Scalar,
    ];

    fn supported(self) -> bool {
        match self {
            #[cfg(target_arch = "x86_64")]
            Isa::Avx512 => x86::has_avx512(),
            #[cfg(target_arch = "x86_64")]
            Isa::Avx2 => x86::has_avx2(),
            #[cfg(target_arch = "aarch64")]
            Isa::Neon => std::arch::is_aarch64_feature_detected!("neon"),
            Isa::Scalar => true,
        }
    }

    fn best() -> Isa {
        *Isa::ALL.iter().find(|isa| isa.supported()).unwrap()
    }
}

/// Picks the fastest method for the input.
fn solve(strings: &[&[u8]], out: &mut [MaybeUninit<c_long>]) {
    let bytes: usize = strings.iter().map(|string| string.len()).sum();
    // Every pair costs about as much as a few more columns.
    let columns = (bytes / 2)
        .saturating_add(2 * strings.len())
        .saturating_mul(strings.len());
    if columns <= TINY_COLUMNS && strings.iter().all(|string| string.len() <= 64) {
        kernels::tiny(strings, out);
    } else {
        fill(Isa::best(), strings, out);
    }
}

/// Total text columns up to which a scalar loop beats the setup of `fill`.
const TINY_COLUMNS: usize = 140;

fn fill(isa: Isa, strings: &[&[u8]], out: &mut [MaybeUninit<c_long>]) {
    assert!(isa.supported());
    if out.is_empty() {
        return;
    }
    let mut order: Vec<_> = strings
        .iter()
        .enumerate()
        .map(|(index, string)| (string.len(), index))
        .collect();
    order.sort_unstable();

    let mut ids = [None; 256];
    let mut alphabet = 0;
    let mut bytes = Vec::with_capacity(order.iter().map(|&(length, _)| length).sum());
    for &(_, index) in &order {
        bytes.extend(strings[index].iter().map(|&byte| {
            *ids[byte as usize].get_or_insert_with(|| {
                alphabet += 1;
                (alphabet - 1) as u8
            })
        }));
    }
    let mut rest = bytes.as_slice();
    let texts = order
        .iter()
        .map(|&(length, _)| {
            let (text, after) = rest.split_at(length);
            rest = after;
            text
        })
        .collect();
    let input = Input {
        texts,
        index: order.iter().map(|&(_, index)| index).collect(),
        alphabet,
    };
    let mut out = Matrix::new(strings.len(), out);
    match isa {
        // SAFETY: the instruction set is supported, as asserted above.
        #[cfg(target_arch = "x86_64")]
        Isa::Avx512 => unsafe { x86::avx512(&input, &mut out) },
        // SAFETY: as above.
        #[cfg(target_arch = "x86_64")]
        Isa::Avx2 => unsafe { x86::avx2(&input, &mut out) },
        #[cfg(target_arch = "aarch64")]
        Isa::Neon => compute(&input, &mut out, kernels::neon::run),
        Isa::Scalar => compute(&input, &mut out, kernels::scalar::run),
    }
}

/// Returns `d(0,1), d(0,2), ..., d(1,2), ...`. Embedded NULs are ordinary bytes.
///
/// Panics if the output size or input lengths are not representable.
pub fn all_pairs(input: &[&[u8]]) -> Vec<c_long> {
    let pairs = pair_count(input.len()).expect("too many pairs");
    assert!(input.iter().all(|word| word.len() <= c_long::MAX as usize));
    let mut out = Vec::with_capacity(pairs);
    solve(input, &mut out.spare_capacity_mut()[..pairs]);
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
    solve(&input, std::slice::from_raw_parts_mut(output, pairs));
    result.write(DistancesResult {
        distances: output.cast(),
        count: result_count,
    });
    result
}

#[cfg(test)]
mod tests {
    use super::*;

    fn reference(a: &[u8], b: &[u8]) -> c_long {
        let mut row: Vec<_> = (0..=a.len() as c_long).collect();
        for &y in b {
            let mut diagonal = row[0];
            row[0] += 1;
            for (j, &x) in a.iter().enumerate() {
                let substituted = diagonal + c_long::from(x != y);
                diagonal = row[j + 1];
                row[j + 1] = substituted.min(diagonal + 1).min(row[j] + 1);
            }
        }
        row[a.len()]
    }

    struct Random(u64);

    impl Random {
        fn below(&mut self, limit: usize) -> usize {
            self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1);
            (self.0 >> 33) as usize % limit
        }

        /// Half of the strings are edited copies of earlier ones, so that
        /// small distances and long matching runs are covered too.
        fn strings(&mut self, lengths: &[usize], alphabet: usize) -> Vec<Vec<u8>> {
            let mut strings: Vec<Vec<u8>> = Vec::new();
            for &length in lengths {
                let mut string: Vec<u8> = match strings.len() {
                    count @ 1.. if self.below(2) == 0 => strings[self.below(count)].clone(),
                    _ => Vec::new(),
                };
                string.truncate(length);
                while string.len() < length {
                    string.push((self.below(alphabet) * 7) as u8);
                }
                for _ in 0..self.below(4).min(length) {
                    let from = self.below(length);
                    let byte = string.remove(from);
                    string.insert(self.below(length), byte);
                }
                strings.push(string);
            }
            strings
        }
    }

    /// Checks every kernel this machine supports.
    fn check(strings: &[Vec<u8>]) {
        let strings: Vec<_> = strings.iter().map(Vec::as_slice).collect();
        let mut expected = Vec::new();
        for (i, a) in strings.iter().enumerate() {
            expected.extend(strings[i + 1..].iter().map(|b| reference(a, b)));
        }
        for &isa in Isa::ALL.iter().filter(|isa| isa.supported()) {
            // A slot that is never written keeps a distance no pair can have.
            let mut actual = vec![MaybeUninit::new(-1); expected.len()];
            fill(isa, &strings, &mut actual);
            // SAFETY: every element was initialized above.
            let actual: Vec<_> = actual.iter().map(|d| unsafe { d.assume_init() }).collect();
            let lengths: Vec<_> = strings.iter().map(|s| s.len()).collect();
            assert!(
                actual == expected,
                "{isa:?} is wrong for lengths {lengths:?}"
            );
        }
        if strings.iter().all(|s| s.len() <= 64) {
            let mut actual = vec![MaybeUninit::new(-1); expected.len()];
            kernels::tiny(&strings, &mut actual);
            // SAFETY: every element was initialized above.
            let actual: Vec<_> = actual.iter().map(|d| unsafe { d.assume_init() }).collect();
            assert!(actual == expected, "tiny is wrong");
        }
    }

    #[test]
    fn every_short_length() {
        let mut random = Random(1);
        let lengths: Vec<_> = (0..=64).chain(0..=64).chain(60..=70).collect();
        for alphabet in [1, 2, 5, 256] {
            check(&random.strings(&lengths, alphabet));
        }
    }

    #[test]
    fn every_number_of_short_strings() {
        let mut random = Random(2);
        for count in 0..80 {
            for longest in [8, 16, 32, 64, 65, 200] {
                let lengths: Vec<_> = (0..count).map(|_| random.below(longest + 1)).collect();
                check(&random.strings(&lengths, 4));
            }
        }
    }

    #[test]
    fn every_number_of_blocks() {
        let mut random = Random(3);
        for blocks in 1..=40 {
            for length in [blocks * 64 - 63, blocks * 64 - 1, blocks * 64] {
                check(&random.strings(&[length, length + 1, length + 130], 3));
            }
        }
        for length in [3000, 4096, 6145] {
            check(&random.strings(&[length, 2 * length], 9));
        }
    }

    #[test]
    fn mixed_long_strings() {
        let mut random = Random(4);
        for count in 1..40 {
            let widest = [70, 300, 1500][count % 3];
            let lengths: Vec<_> = (0..count).map(|_| 60 + random.below(widest)).collect();
            check(&random.strings(&lengths, 20));
        }
    }

    #[test]
    fn equal_long_lengths() {
        let mut random = Random(5);
        for count in 2..=20 {
            for length in [65, 128, 750] {
                let mut lengths = vec![length; count];
                lengths.extend([3, 64, 90, 40, 0]);
                check(&random.strings(&lengths, 26));
            }
        }
    }
}
