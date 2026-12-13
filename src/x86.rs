//! AVX2 and AVX-512 kernels, written once over the [`Simd`] trait.
//!
//! All of them advance the Myers recurrence by one text byte per step, and
//! differ in what shares a vector:
//!
//! - [`flat`] holds many patterns of at most 64 bytes.
//! - [`strip`] holds one longer pattern per lane, several blocks tall.
//! - [`pair`] spreads the blocks of a single pattern across the lanes.
//!
//! `strip` and `pair` are pipelined: each block row works one text column
//! behind the row below it, so no two steps of a tick depend on each other.
//!
//! A carry is the high bit of `!Ph` or `Mh` from the block below. Storing
//! `!Ph` makes the zero carry at the top of the matrix represent +1.

// `unroll` compares against every count from 0 up.
#![allow(clippy::absurd_extreme_comparisons)]

use crate::{Input, Matrix};
use std::arch::x86_64::*;
use std::hint::black_box;
use std::mem::MaybeUninit;
use std::ops::Range;

/// Text columns are counted in `usize`; costs are in tenths of a cycle.
type Cost = u64;

/// Short patterns that fit this many lanes are run against all texts at once.
const ONE_BATCH_LANES: usize = 32;

/// Cost for each pass of reading and writing carries in memory.
const CARRY_COST: Cost = 25;

trait Simd {
    type V: Copy;
    /// 64-bit lanes per vector.
    const LANES: usize;
    /// Vectors per pass over a text in `flat`.
    const FLAT: usize;
    /// Texts to run side by side by vectors per pass in `flat`, and by rows in
    /// `strip`. One text leaves a narrow pass waiting on its own results.
    const FLAT_TEXTS: [usize; 9];
    const STRIP_TEXTS: [usize; 6];
    /// Cost of one text column by rows per pass in `strip`, and by vectors
    /// per pass in `pair`. Measured on Zen 5.
    const ROW_COST: [Cost; 9];
    const PAIR_COST: [Cost; 9];
    /// As `ROW_COST`, for batches of up to 5 rows in all, with `STRIP_TEXTS`.
    const NARROW_COST: [Cost; 6];

    unsafe fn load(from: *const u64) -> Self::V;
    unsafe fn store(to: *mut u64, v: Self::V);
    unsafe fn splat(x: u64) -> Self::V;
    unsafe fn and(a: Self::V, b: Self::V) -> Self::V;
    unsafe fn or(a: Self::V, b: Self::V) -> Self::V;
    /// `!a & b`
    unsafe fn and_not(a: Self::V, b: Self::V) -> Self::V;
    unsafe fn add<const BITS: usize>(a: Self::V, b: Self::V) -> Self::V;
    unsafe fn sub<const BITS: usize>(a: Self::V, b: Self::V) -> Self::V;
    unsafe fn popcount<const BITS: usize>(v: Self::V) -> Self::V;
    /// `v >> 63`
    unsafe fn top(v: Self::V) -> Self::V;
    /// `(hi << 1) | (lo >> 63)`
    unsafe fn shift_in(hi: Self::V, lo: Self::V) -> Self::V;
    /// `(sum ^ p) | eq`
    unsafe fn xor_or(sum: Self::V, p: Self::V, eq: Self::V) -> Self::V;
    /// `(xh | p) & !m`
    unsafe fn or_and_not(xh: Self::V, p: Self::V, m: Self::V) -> Self::V;
    /// `ms | (!xv & ps)`. `ms` and `ps` never clash, so this is a select.
    unsafe fn update(xv: Self::V, ms: Self::V, ps: Self::V) -> Self::V;
    /// `mask ? a : b`
    unsafe fn select(mask: Self::V, a: Self::V, b: Self::V) -> Self::V;
    /// Moves each lane of `v` up by one and fills lane 0 from the last lane of `below`.
    unsafe fn lanes_up(v: Self::V, below: Self::V) -> Self::V;
    unsafe fn store_last_lane(to: *mut u64, v: Self::V);
    /// The high bit of each lane.
    unsafe fn high_bits(v: Self::V) -> u8;
    /// Inverse of `high_bits`. The other bits of each lane are unspecified.
    unsafe fn from_high_bits(bits: u8, table: *const HighBits) -> Self::V;
    /// Bit `i` is set if `bytes[i]` is `byte`.
    unsafe fn matches(bytes: &[u8; 64], byte: u8) -> u64;
    /// Lane `i` is `table[offsets[-i] + i]`.
    unsafe fn diagonal(table: *const u64, offsets: *const u32) -> Self::V;

    // The kernels, compiled for the instruction set. There is one function for
    // each size of state, because an unoptimized build gives every variable in
    // a function its own stack space.

    /// Runs a batch of short patterns against texts from `texts.start`, at
    /// least up to `texts.end`. Returns the next text.
    unsafe fn short_texts<const BITS: usize, const K: usize>(
        solver: &mut Solver<'_, '_>,
        patterns: Range<usize>,
        texts: Range<usize>,
        texts_end: usize,
        stride: usize,
        live: &Words,
    ) -> usize;
    /// Runs packed patterns against every text from `first_text` on.
    unsafe fn packed_texts<const K: usize>(
        solver: &mut Solver<'_, '_>,
        places: &[Place],
        tops: &Words,
        first_text: usize,
    );
    /// Runs the first `H` rows of the loaded batch against some texts.
    unsafe fn narrow_texts<const H: usize>(
        solver: &mut Solver<'_, '_>,
        patterns: &[usize],
        stride: usize,
        texts: Range<usize>,
    );
    /// Runs `H` rows for one text and adds the result to `deltas`.
    unsafe fn strip_pass<const H: usize, const ALONE: bool>(
        table: *const u64,
        live: *const u64,
        offsets: &[u32],
        carry: *mut [u8; 2],
        deltas: &mut Line,
    );
    /// Runs `R` vectors of a pair and adds the result to `deltas`.
    unsafe fn pair_pass<const R: usize, const ALONE: bool>(
        table: *const u64,
        live: *const u64,
        offsets: *const u32,
        columns: usize,
        carry: (*mut u64, *mut u64),
        deltas: &mut Line,
    );
}

macro_rules! kernels {
    ($features:literal) => {
        #[target_feature(enable = $features)]
        unsafe fn short_texts<const BITS: usize, const K: usize>(
            solver: &mut Solver<'_, '_>,
            patterns: Range<usize>,
            texts: Range<usize>,
            texts_end: usize,
            stride: usize,
            live: &Words,
        ) -> usize {
            let mut t = texts.start;
            while t < texts.end {
                side_by_side!(Self::FLAT_TEXTS[K], texts_end - t, T => {
                    solver.short_texts::<Self, BITS, K, T>(patterns.clone(), t, stride, live);
                    t += T;
                });
            }
            t
        }
        #[target_feature(enable = $features)]
        unsafe fn packed_texts<const K: usize>(
            solver: &mut Solver<'_, '_>,
            places: &[Place],
            tops: &Words,
            first_text: usize,
        ) {
            let mut t = first_text;
            while t < solver.texts.len() {
                side_by_side!(Self::FLAT_TEXTS[K], solver.texts.len() - t, T => {
                    solver.packed_texts::<Self, K, T>(places, tops, t);
                    t += T;
                });
            }
        }
        #[target_feature(enable = $features)]
        unsafe fn narrow_texts<const H: usize>(
            solver: &mut Solver<'_, '_>,
            patterns: &[usize],
            stride: usize,
            texts: Range<usize>,
        ) {
            let mut t = texts.start;
            while t < texts.end {
                side_by_side!(Self::STRIP_TEXTS[H], texts.end - t, T => {
                    solver.narrow_texts::<Self, H, T>(patterns, stride, t);
                    t += T;
                });
            }
        }
        #[target_feature(enable = $features)]
        unsafe fn strip_pass<const H: usize, const ALONE: bool>(
            table: *const u64,
            live: *const u64,
            offsets: &[u32],
            carry: *mut [u8; 2],
            deltas: &mut Line,
        ) {
            let [state] = strip::<Self, H, 1, ALONE>(table, &[offsets], carry);
            add_deltas::<Self, H>(&state.p, &state.m, live, deltas);
        }
        #[target_feature(enable = $features)]
        unsafe fn pair_pass<const R: usize, const ALONE: bool>(
            table: *const u64,
            live: *const u64,
            offsets: *const u32,
            columns: usize,
            carry: (*mut u64, *mut u64),
            deltas: &mut Line,
        ) {
            let (p, m) = pair::<Self, R, ALONE>(table, offsets, columns, carry);
            add_deltas::<Self, R>(&p, &m, live, deltas);
        }
    };
}

#[derive(Clone, Copy)]
#[repr(C, align(64))]
struct Line([u64; 8]);

/// Reusable memory aligned to cache lines, so that no vector load splits one.
#[derive(Default)]
struct Scratch(Vec<Line>);

impl Scratch {
    fn zeroed(&mut self, len: usize) -> &mut [u64] {
        self.0.clear();
        self.at_least(len)
    }

    fn as_ptr(&self) -> *const u64 {
        self.0.as_ptr().cast()
    }

    /// Contents are unspecified.
    fn at_least(&mut self, len: usize) -> &mut [u64] {
        let lines = len.div_ceil(8);
        if self.0.len() < lines {
            self.0.resize(lines, Line([0; 8]));
        }
        // SAFETY: a Line is eight u64s without padding.
        unsafe { std::slice::from_raw_parts_mut(self.0.as_mut_ptr().cast(), len) }
    }
}

/// Runs `$body` for every `$i` below `$n` (at most 8), from the top down.
/// The optimizer gives up on unrolling the taller loops by itself.
macro_rules! unroll {
    ($i:ident in $n:ident, $body:block) => {
        unroll!(@ $i $n $body 7 6 5 4 3 2 1 0)
    };
    (@ $i:ident $n:ident $body:block $($value:literal)*) => {
        $(if $n > $value {
            const $i: usize = $value;
            $body
        })*
    };
}

/// One text column of one block. Returns the carries for the block above.
#[inline(always)]
unsafe fn step<S: Simd>(
    eq: S::V,
    p: &mut S::V,
    m: &mut S::V,
    below_p: S::V,
    below_m: S::V,
) -> (S::V, S::V) {
    let e = S::or(eq, S::top(below_m));
    let xv = S::or(eq, *m);
    let xh = S::xor_or(S::add::<64>(S::and(e, *p), *p), *p, e);
    let ph = S::or_and_not(xh, *p, *m);
    let mh = S::and(*p, xh);
    let ps = S::shift_in(ph, below_p);
    let ms = S::shift_in(mh, below_m);
    *p = S::update(xv, ms, ps);
    *m = S::and_not(ps, xv);
    (ph, mh)
}

/// Vertical deltas of `K` vectors of short patterns, after part of a text.
struct Flat<S: Simd, const K: usize> {
    p: [S::V; K],
    m: [S::V; K],
}

impl<S: Simd, const K: usize> Clone for Flat<S, K> {
    #[inline(always)]
    fn clone(&self) -> Self {
        *self
    }
}

impl<S: Simd, const K: usize> Copy for Flat<S, K> {}

impl<S: Simd, const K: usize> Flat<S, K> {
    /// Advances over one text byte, with patterns that fit in lanes of `BITS`
    /// bits. If `PACKED`, a lane holds several patterns and `top` marks the
    /// last bit of each: no addition or shift may cross it.
    #[inline(always)]
    unsafe fn step<const BITS: usize, const PACKED: bool>(
        &mut self,
        row: *const u64,
        top: &[S::V; K],
    ) {
        unroll!(I in K, {
            let (p, m) = (self.p[I], self.m[I]);
            let eq = S::load(row.add(I * S::LANES));
            let xv = S::or(eq, m);
            let (low, stop) = if PACKED {
                (S::and_not(top[I], p), S::or(top[I], m))
            } else {
                (p, m)
            };
            let xh = S::xor_or(S::add::<BITS>(S::and(eq, low), low), low, eq);
            let ph = S::or_and_not(xh, p, stop);
            let mh = S::and(low, xh);
            let ps = S::add::<BITS>(ph, ph);
            let ms = S::add::<BITS>(mh, mh);
            self.p[I] = S::update(xv, ms, ps);
            self.m[I] = S::and_not(ps, xv);
        });
    }
}

/// Runs `T` texts side by side, shortest first, over the first `K` vectors of
/// a table with rows of `stride` words.
#[inline(always)]
unsafe fn flat<S: Simd, const BITS: usize, const PACKED: bool, const K: usize, const T: usize>(
    table: *const u64,
    stride: usize,
    top: *const u64,
    texts: &[&[u8]],
) -> [Flat<S, K>; T] {
    let mut tops = [S::splat(0); K];
    if PACKED {
        unroll!(I in K, { tops[I] = S::load(top.add(I * S::LANES)) });
    }
    let mut states = [Flat::<S, K> {
        p: [S::splat(!0); K],
        m: [S::splat(0); K],
    }; T];
    let mut column = 0;
    unroll!(LATER in T, {
        let ended = T - 1 - LATER;
        while column < texts[ended].len() {
            unroll!(I in T, {
                if I >= ended {
                    let id = *texts.get_unchecked(I).get_unchecked(column);
                    states[I].step::<BITS, PACKED>(table.add(id as usize * stride), &tops);
                }
            });
            column += 1;
        }
    });
    states
}

/// State of `H` block rows of one longer pattern per lane.
struct Strip<S: Simd, const H: usize> {
    p: [S::V; H],
    m: [S::V; H],
    carry_p: [S::V; H],
    carry_m: [S::V; H],
}

impl<S: Simd, const H: usize> Clone for Strip<S, H> {
    #[inline(always)]
    fn clone(&self) -> Self {
        *self
    }
}

impl<S: Simd, const H: usize> Copy for Strip<S, H> {}

impl<S: Simd, const H: usize> Strip<S, H> {
    /// Advances row `h` over column `t - h`. `EDGE` skips columns outside the text.
    #[inline(always)]
    unsafe fn tick<const EDGE: bool, const ALONE: bool>(
        &mut self,
        table: *const u64,
        offsets: &[u32],
        carry: *mut [u8; 2],
        high_bits: *const HighBits,
        t: usize,
    ) {
        // Top down, so that each row reads the carry its lower neighbour
        // produced on the previous tick.
        unroll!(I in H, {
            if !EDGE || (I <= t && t - I < offsets.len()) {
                let (below_p, below_m) = if I > 0 {
                    (self.carry_p[I - 1], self.carry_m[I - 1])
                } else if ALONE {
                    (S::splat(0), S::splat(0))
                } else {
                    let [p, m] = *carry.add(t);
                    (S::from_high_bits(p, high_bits), S::from_high_bits(m, high_bits))
                };
                let row = table.add(*offsets.get_unchecked(t - I) as usize);
                let eq = S::load(row.add(I * S::LANES));
                (self.carry_p[I], self.carry_m[I]) =
                    step::<S>(eq, &mut self.p[I], &mut self.m[I], below_p, below_m);
            }
        });
        if !ALONE && (!EDGE || t >= H - 1) {
            *carry.add(t + 1 - H) = [
                S::high_bits(self.carry_p[H - 1]),
                S::high_bits(self.carry_m[H - 1]),
            ];
        }
    }
}

/// Runs `T` texts side by side, shortest first, over `H` block rows. The
/// texts are given as table offsets, and have at least `H` columns each.
/// A strip that is not `ALONE` has other rows above or below, and passes the
/// high bits of each column's horizontal deltas on through `carry`.
#[inline(always)]
unsafe fn strip<S: Simd, const H: usize, const T: usize, const ALONE: bool>(
    table: *const u64,
    texts: &[&[u32]; T],
    carry: *mut [u8; 2],
) -> [Strip<S, H>; T] {
    // A load waits for a recent store if the last 12 bits of their addresses
    // match. The kernel spills registers to the stack, which starts at a random
    // position. A constant elsewhere in memory, read for every column, would
    // make the kernel up to 1.5 times slower in some processes and not in
    // others. A copy in the same stack frame keeps its distance.
    let mut high_bits = MaybeUninit::uninit();
    if S::LANES == 4 && !ALONE {
        high_bits.write(HIGH_BITS);
    }
    let high_bits = black_box(high_bits.as_ptr());
    let mut states = [Strip::<S, H> {
        p: [S::splat(!0); H],
        m: [S::splat(0); H],
        carry_p: [S::splat(0); H],
        carry_m: [S::splat(0); H],
    }; T];
    unroll!(I in T, {
        for t in 0..H - 1 {
            states[I].tick::<true, ALONE>(table, texts[I], carry, high_bits, t);
        }
    });
    let mut t = H - 1;
    unroll!(LATER in T, {
        let ended = T - 1 - LATER;
        while t < texts[ended].len() {
            unroll!(I in T, {
                if I >= ended {
                    states[I].tick::<false, ALONE>(table, texts[I], carry, high_bits, t);
                }
            });
            t += 1;
        }
    });
    unroll!(I in T, {
        for t in texts[I].len()..texts[I].len() + H - 1 {
            states[I].tick::<true, ALONE>(table, texts[I], carry, high_bits, t);
        }
    });
    states
}

/// Runs `R` vectors of consecutive blocks of a single pattern. `offsets` and
/// both carries point at column 0 and are padded by `R` vectors on each side.
/// Padded offsets select an all-zero table row, which together with a zero
/// horizontal delta leaves a lane in its initial state.
#[inline(always)]
unsafe fn pair<S: Simd, const R: usize, const ALONE: bool>(
    table: *const u64,
    offsets: *const u32,
    columns: usize,
    carry: (*mut u64, *mut u64),
) -> ([S::V; R], [S::V; R]) {
    let lanes = R * S::LANES;
    let mut state = Pair::<S, R> {
        p: [S::splat(!0); R],
        m: [S::splat(0); R],
        carry_p: [S::splat(!0); R],
        carry_m: [S::splat(0); R],
    };
    for t in 0..columns {
        state.tick::<false, ALONE>(table, offsets, carry, t, std::ptr::null());
    }
    // Lane g finishes at tick columns + g, and must keep its state after that.
    let mut unfinished = [0; 2 * 8 * 8];
    unfinished[lanes..2 * lanes].fill(!0);
    for done in 1..lanes {
        let mask = unfinished.as_ptr().add(lanes - done);
        state.tick::<true, ALONE>(table, offsets, carry, columns + done - 1, mask);
    }
    (state.p, state.m)
}

struct Pair<S: Simd, const R: usize> {
    p: [S::V; R],
    m: [S::V; R],
    carry_p: [S::V; R],
    carry_m: [S::V; R],
}

impl<S: Simd, const R: usize> Pair<S, R> {
    #[inline(always)]
    unsafe fn tick<const EDGE: bool, const ALONE: bool>(
        &mut self,
        table: *const u64,
        offsets: *const u32,
        carry: (*mut u64, *mut u64),
        t: usize,
        unfinished: *const u64,
    ) {
        unroll!(I in R, {
            let (below_p, below_m) = if I > 0 {
                (self.carry_p[I - 1], self.carry_m[I - 1])
            } else if ALONE {
                (S::splat(0), S::splat(0))
            } else {
                let at = t as isize - (S::LANES as isize - 1);
                (S::load(carry.0.offset(at)), S::load(carry.1.offset(at)))
            };
            let below_p = S::lanes_up(self.carry_p[I], below_p);
            let below_m = S::lanes_up(self.carry_m[I], below_m);
            let eq = S::diagonal(
                table.add(I * S::LANES),
                offsets.offset(t as isize - (I * S::LANES) as isize),
            );
            let (p, m) = (self.p[I], self.m[I]);
            (self.carry_p[I], self.carry_m[I]) =
                step::<S>(eq, &mut self.p[I], &mut self.m[I], below_p, below_m);
            if EDGE {
                let mask = S::load(unfinished.add(I * S::LANES));
                self.p[I] = S::select(mask, self.p[I], p);
                self.m[I] = S::select(mask, self.m[I], m);
            }
        });
        if !ALONE {
            let at = t as isize - (R * S::LANES) as isize + 1;
            S::store_last_lane(carry.0.offset(at), self.carry_p[R - 1]);
            S::store_last_lane(carry.1.offset(at), self.carry_m[R - 1]);
        }
    }
}

/// `popcount(p & live) - popcount(m & live)` in each lane.
#[inline(always)]
unsafe fn delta<S: Simd, const BITS: usize>(p: S::V, m: S::V, live: S::V) -> S::V {
    S::sub::<BITS>(
        S::popcount::<BITS>(S::and(p, live)),
        S::popcount::<BITS>(S::and(m, live)),
    )
}

/// Adds `popcount(p & live) - popcount(m & live)` over all vectors.
#[inline(always)]
unsafe fn add_deltas<S: Simd, const N: usize>(
    p: &[S::V; N],
    m: &[S::V; N],
    live: *const u64,
    deltas: &mut Line,
) {
    let deltas = deltas.0.as_mut_ptr();
    let mut total = S::load(deltas);
    for i in 0..N {
        let live = S::load(live.add(i * S::LANES));
        total = S::add::<64>(total, delta::<S, 64>(p[i], m[i], live));
    }
    S::store(deltas, total);
}

/// Marks where each symbol occurs in up to 64 symbols: sets bit `shift + i`
/// of the symbol's word, which is `stride` words from that of the next symbol.
#[inline(always)]
unsafe fn add_matches<S: Simd>(
    table: &mut [u64],
    alphabet: usize,
    stride: usize,
    ids: &[u8],
    shift: usize,
) {
    if alphabet <= ids.len() {
        // Compare with every symbol. Byte by byte, the same few words would
        // be updated over and over, each time waiting for the last update.
        let mut block = [u8::MAX; 64];
        block[..ids.len()].copy_from_slice(ids);
        for id in 0..alphabet {
            *table.get_unchecked_mut(id * stride) |= S::matches(&block, id as u8) << shift;
        }
    } else {
        for (bit, &id) in ids.iter().enumerate() {
            *table.get_unchecked_mut(id as usize * stride) |= 1 << (shift + bit);
        }
    }
}

/// Calls `$body` with a constant equal to `$value`, which must be 1 to 8.
macro_rules! with_const {
    ($value:expr, $name:ident => $body:expr) => {
        match $value {
            1 => {
                const $name: usize = 1;
                $body
            }
            2 => {
                const $name: usize = 2;
                $body
            }
            3 => {
                const $name: usize = 3;
                $body
            }
            4 => {
                const $name: usize = 4;
                $body
            }
            5 => {
                const $name: usize = 5;
                $body
            }
            6 => {
                const $name: usize = 6;
                $body
            }
            7 => {
                const $name: usize = 7;
                $body
            }
            8 => {
                const $name: usize = 8;
                $body
            }
            _ => unreachable!(),
        }
    };
}

/// Calls `$body` with a constant number of texts to run next: `$most`, after
/// 1 or 2 at a time have brought `$left` to a multiple of it. The shortest
/// texts come first, so a small group takes the least time there. `$most` must
/// be a constant, to drop the other cases.
macro_rules! side_by_side {
    ($most:expr, $left:expr, $name:ident => $body:expr) => {
        let extra = $left % $most;
        if $most == 4 && extra == 0 {
            const $name: usize = 4;
            $body
        } else if $most == 3 && extra == 0 {
            const $name: usize = 3;
            $body
        } else if $most >= 2 && extra % 2 == 0 {
            const $name: usize = 2;
            $body
        } else {
            const $name: usize = 1;
            $body
        }
    };
}

/// Splits `total` into `count` nearly equal passes, as (start, size).
fn split(total: usize, count: usize) -> impl Iterator<Item = (usize, usize)> {
    (0..count).map(move |i| {
        let start = i * total / count;
        (start, (i + 1) * total / count - start)
    })
}

/// The cheapest number of passes over `total` rows or vectors, with its cost.
fn passes(total: usize, costs: &[Cost; 9]) -> (Cost, usize) {
    let fewest = total.div_ceil(8);
    (fewest..=total.min(2 * fewest))
        .map(|count| {
            let carry = if count > 1 { CARRY_COST } else { 0 };
            (
                split(total, count)
                    .map(|(_, size)| costs[size] + carry)
                    .sum(),
                count,
            )
        })
        .min()
        .unwrap()
}

/// The cost of the first texts after the start of a batch, which need only
/// the patterns before them.
#[derive(Default)]
struct Diagonal {
    cost: Cost,
    texts: usize,
    /// How many of the texts are cheaper as separate pairs.
    pairs: usize,
    pair_costs: Cost,
}

impl Diagonal {
    /// Adds a text, given the costs of the pattern before it.
    fn add(&mut self, (strip, pair): (Cost, Cost), length: usize) {
        self.pair_costs += pair;
        if self.pairs == self.texts && self.pair_costs < strip {
            self.pairs += 1;
            self.cost += self.pair_costs * length as Cost;
        } else {
            self.cost += strip * length as Cost;
        }
        self.texts += 1;
    }
}

/// Where a short pattern sits in the vectors of a batch.
#[derive(Clone, Copy)]
struct Place {
    pattern: usize,
    lane: usize,
    live: u64,
}

struct Solver<'a, 'b> {
    /// Sorted by length.
    texts: &'a [&'a [u8]],
    index: &'a [usize],
    alphabet: usize,
    out: &'a mut Matrix<'b>,
    table: Scratch,
    pair_table: Scratch,
    carry: Scratch,
    offsets: Vec<u32>,
}

impl Solver<'_, '_> {
    #[inline(always)]
    unsafe fn run<S: Simd>(&mut self) {
        let texts = self.texts;
        let empty = texts.partition_point(|text| text.is_empty());
        let short = texts.partition_point(|text| text.len() <= 64);
        for i in 0..empty {
            for (text, &index) in texts.iter().zip(self.index).skip(i + 1) {
                self.out.put(self.index[i], index, text.len());
            }
        }
        let last = texts.len() - 1;
        if empty < short && short < last && last - empty <= S::LANES {
            let rows = texts[last - 1].len().div_ceil(64);
            if rows <= 6 {
                // One vector holds all patterns. Let the short ones ride along.
                self.short_batch::<S, 64>(empty, short, short);
                let patterns: Vec<_> = (empty..last).collect();
                self.load_batch::<S>(&patterns, rows);
                self.batch::<S>(&patterns, rows, short..texts.len());
                return;
            }
        }
        if empty < short {
            self.short_patterns::<S>(empty, short);
        }
        if short < texts.len() {
            self.long_patterns::<S>(short);
        }
    }

    /// Runs the patterns of 1 to 64 bytes against everything after them.
    #[inline(always)]
    unsafe fn short_patterns<S: Simd>(&mut self, first: usize, end: usize) {
        let texts = self.texts;
        // A single batch covers the short and the long texts together.
        let one_batch = ONE_BATCH_LANES;
        let width = texts[end - 1].len().next_power_of_two().max(8);
        if (end - first) * width <= one_batch * 64 {
            return match width {
                8 => self.short_batch::<S, 8>(first, end, texts.len()),
                16 => self.short_batch::<S, 16>(first, end, texts.len()),
                32 => self.short_batch::<S, 32>(first, end, texts.len()),
                _ => self.short_batch::<S, 64>(first, end, texts.len()),
            };
        }
        // Otherwise, patterns of different lengths can still share lanes.
        // Every short pattern is needed for every long text, so this is best
        // for those texts in any case.
        let any_long = end < texts.len();
        let bytes: usize = texts[first..end].iter().map(|text| text.len()).sum();
        if any_long || bytes <= one_batch * 64 {
            let (places, lanes) = self.pack(first, end);
            let all = lanes <= one_batch;
            let vectors = lanes.div_ceil(S::LANES);
            for (start, count) in split(vectors, vectors.div_ceil(S::FLAT)) {
                let lanes = start * S::LANES..(start + count) * S::LANES;
                let first_text = if all { first } else { end };
                with_const!(count, K => self.packed_batch::<S, K>(&places, lanes, first_text));
            }
            if all {
                return;
            }
        }
        // Pad wider lanes with the next shorter patterns before moving to a
        // narrower width, to avoid a partly empty vector on both sides.
        let mut last = end - 1;
        last = self.short_batches::<S, 64>(first, last, end);
        last = self.short_batches::<S, 32>(first, last, end);
        last = self.short_batches::<S, 16>(first, last, end);
        self.short_batches::<S, 8>(first, last, end);
    }

    /// Runs patterns before `end` that need lanes of `BITS` against the texts
    /// after them. Returns the new end.
    #[inline(always)]
    unsafe fn short_batches<S: Simd, const BITS: usize>(
        &mut self,
        first: usize,
        mut end: usize,
        texts_end: usize,
    ) -> usize {
        let lanes = S::LANES * 64 / BITS;
        let cutoff = if BITS == 8 { 0 } else { BITS / 2 };
        let cutoff = self.texts.partition_point(|text| text.len() <= cutoff);
        let vectors = end.saturating_sub(cutoff).div_ceil(lanes);
        let start = end.saturating_sub(vectors * lanes).max(first);
        while end > start {
            let begin = end.saturating_sub(lanes * S::FLAT).max(start);
            self.short_batch::<S, BITS>(begin, end, texts_end);
            end = begin;
        }
        end
    }

    /// Runs patterns in lanes of `BITS` against the texts after them.
    #[inline(always)]
    unsafe fn short_batch<S: Simd, const BITS: usize>(
        &mut self,
        start: usize,
        end: usize,
        texts_end: usize,
    ) {
        let per_word = 64 / BITS;
        let per_vector = S::LANES * per_word;
        let stride = (end - start).div_ceil(per_vector) * S::LANES;
        let table = self.table.zeroed(self.alphabet * stride);
        let mut live = Words([0; 64]);
        for (lane, pattern) in self.texts[start..end].iter().enumerate() {
            let shift = lane % per_word * BITS;
            live.0[lane / per_word] |= (u64::MAX >> (64 - pattern.len())) << shift;
            let table = &mut table[lane / per_word..];
            add_matches::<S>(table, self.alphabet, stride, pattern, shift);
        }
        // Only the patterns before a text are needed. Texts run in groups of
        // up to 4, so look 3 ahead.
        let mut t = start + 1;
        while t < texts_end {
            let last = (t + 3).min(texts_end - 1).min(end);
            let vectors = (last - start).div_ceil(per_vector);
            let held = start + vectors * per_vector;
            let until = if held >= end.min(texts_end - 1) {
                texts_end
            } else {
                held - 2
            };
            t = with_const!(vectors, K => {
                S::short_texts::<BITS, K>(self, start..end, t..until, texts_end, stride, &live)
            });
        }
    }

    #[inline(always)]
    unsafe fn short_texts<S: Simd, const BITS: usize, const K: usize, const T: usize>(
        &mut self,
        patterns: Range<usize>,
        t: usize,
        stride: usize,
        live: &Words,
    ) {
        let table = self.table.as_ptr();
        let texts = &self.texts[t..t + T];
        let states = flat::<S, BITS, false, K, T>(table, stride, std::ptr::null(), texts);
        for (t, state) in (t..).zip(&states) {
            let mut deltas = Words([0; 64]);
            for k in 0..K {
                let live = S::load(live.0.as_ptr().add(k * S::LANES));
                let delta = delta::<S, BITS>(state.p[k], state.m[k], live);
                S::store(deltas.0.as_mut_ptr().add(k * S::LANES), delta);
            }
            let deltas = deltas.0.as_ptr();
            let (index, length) = (self.index[t], self.texts[t].len());
            for (lane, &pattern) in self.index[patterns.start..t.min(patterns.end)]
                .iter()
                .enumerate()
            {
                let delta = match BITS {
                    8 => *deltas.cast::<i8>().add(lane) as isize,
                    16 => *deltas.cast::<i16>().add(lane) as isize,
                    32 => *deltas.cast::<i32>().add(lane) as isize,
                    _ => *deltas.cast::<i64>().add(lane) as isize,
                };
                self.out
                    .put(pattern, index, length.wrapping_add_signed(delta));
            }
        }
    }

    /// Packs short patterns into as few lanes as possible. Returns their
    /// places in pattern order, and the number of lanes.
    fn pack(&self, first: usize, end: usize) -> (Vec<Place>, usize) {
        const NONE: usize = usize::MAX;
        // Best fit, longest first. Lanes with n bits left form a list that
        // starts at open[n] and continues through `next`.
        let mut open = [NONE; 64];
        let mut next = Vec::with_capacity(end - first);
        let mut places: Vec<_> = (first..end)
            .rev()
            .map(|pattern| {
                let length = self.texts[pattern].len();
                let (room, lane) = match (length..64).find(|&room| open[room] != NONE) {
                    Some(room) => (room, open[room]),
                    None => {
                        next.push(NONE);
                        (64, next.len() - 1)
                    }
                };
                if room < 64 {
                    open[room] = next[lane];
                }
                next[lane] = std::mem::replace(&mut open[room - length], lane);
                Place {
                    pattern,
                    lane,
                    live: (u64::MAX >> (64 - length)) << (64 - room),
                }
            })
            .collect();
        places.reverse();
        (places, next.len())
    }

    /// Runs some of the packed lanes against every text from `first_text` on.
    #[inline(always)]
    unsafe fn packed_batch<S: Simd, const K: usize>(
        &mut self,
        places: &[Place],
        lanes: Range<usize>,
        first_text: usize,
    ) {
        let stride = K * S::LANES;
        let table = self.table.zeroed(self.alphabet * stride);
        let mut tops = Words([0; 64]);
        let mut batch = Vec::with_capacity(places.len());
        for &place in places.iter().filter(|place| lanes.contains(&place.lane)) {
            let lane = place.lane - lanes.start;
            tops.0[lane] |= 1 << (63 - place.live.leading_zeros());
            let shift = place.live.trailing_zeros() as usize;
            let ids = self.texts[place.pattern];
            add_matches::<S>(&mut table[lane..], self.alphabet, stride, ids, shift);
            batch.push(Place { lane, ..place });
        }
        S::packed_texts::<K>(self, &batch, &tops, first_text);
    }

    #[inline(always)]
    unsafe fn packed_texts<S: Simd, const K: usize, const T: usize>(
        &mut self,
        batch: &[Place],
        tops: &Words,
        t: usize,
    ) {
        let table = self.table.as_ptr();
        let (stride, tops) = (K * S::LANES, tops.0.as_ptr());
        let states = flat::<S, 64, true, K, T>(table, stride, tops, &self.texts[t..t + T]);
        for (t, state) in (t..).zip(&states) {
            let (mut p, mut m) = (Words([0; 64]), Words([0; 64]));
            for k in 0..K {
                S::store(p.0.as_mut_ptr().add(k * S::LANES), state.p[k]);
                S::store(m.0.as_mut_ptr().add(k * S::LANES), state.m[k]);
            }
            let (index, length) = (self.index[t], self.texts[t].len());
            for place in batch.iter().take_while(|place| place.pattern < t) {
                let (p, m) = (p.0[place.lane % 64], m.0[place.lane % 64]);
                let distance = length + (p & place.live).count_ones() as usize
                    - (m & place.live).count_ones() as usize;
                self.out.put(self.index[place.pattern], index, distance);
            }
        }
    }

    /// Runs the patterns over 64 bytes against everything after them.
    #[inline(always)]
    unsafe fn long_patterns<S: Simd>(&mut self, first: usize) {
        let texts = self.texts;
        let count = texts.len();
        let longest = texts[count - 1].len();
        let tail = first + texts[first..].partition_point(|text| text.len() < longest);
        let circular = self.prefer_circular::<S>(count - tail, longest);
        let end = if circular { tail } else { count - 1 };

        // The cost of a text column for each pattern, as the tallest of a
        // batch and as a pair.
        let costs: Vec<_> = texts[..end]
            .iter()
            .map(|text| {
                let rows = text.len().div_ceil(64);
                (strip_cost::<S>(rows), pair_cost::<S>(rows))
            })
            .collect();

        // Choose batches of neighbouring lengths that minimize the total cost.
        // `best` has the cost from a pattern on, and the size of its batch.
        let mut best = vec![(0, 0); end + 1];
        let mut columns: Cost = texts[end..].iter().map(|text| text.len() as Cost).sum();
        for i in (first..end).rev() {
            let mut choice = (Cost::MAX, 0);
            let mut diagonal = Diagonal::default();
            let mut after = columns;
            for next in i + 1..=end.min(i + S::LANES) {
                let (mut cost, pair) = costs[next - 1];
                if next == i + 1 {
                    cost = cost.min(pair);
                }
                let rows = texts[next - 1].len().div_ceil(64);
                let table = (self.alphabet * rows * S::LANES) as Cost;
                let total = diagonal.cost + table + cost * after + best[next].0;
                choice = choice.min((total, next - i));
                diagonal.add(costs[next - 1], texts[next].len());
                after -= texts[next].len() as Cost;
            }
            best[i] = choice;
            columns += texts[i].len() as Cost;
        }

        let mut start = first;
        while start < end {
            let next = start + best[start].1;
            let mut diagonal = Diagonal::default();
            for t in start + 1..=next {
                diagonal.add(costs[t - 1], texts[t].len());
            }
            // With few patterns to fill the lanes, pairs are cheaper.
            let batch_from = if next == start + 1 && diagonal.pairs == 1 {
                count
            } else {
                start + 1 + diagonal.pairs
            };
            for pattern in start..next.min(batch_from - 1) {
                self.pairs::<S>(pattern, pattern + 1..batch_from);
            }
            if batch_from < count {
                let patterns: Vec<_> = (start..next).collect();
                let rows = texts[next - 1].len().div_ceil(64);
                self.load_batch::<S>(&patterns, rows);
                self.batch::<S>(&patterns, rows, batch_from..count);
            }
            start = next;
        }
        if circular {
            self.circular::<S>(tail);
        }
    }

    /// Whether `circular` beats batches of neighbours for a group at the end.
    fn prefer_circular<S: Simd>(&self, group: usize, length: usize) -> bool {
        let rows = length.div_ceil(64);
        let pass = strip_cost::<S>(rows) * length as Cost;
        let table = 6 * (self.alphabet * rows * S::LANES) as Cost;
        let batches: usize = (1..group).rev().step_by(S::LANES).sum();
        let circular = group * (group / 2).div_ceil(S::LANES);
        circular as Cost * (pass + table) < batches as Cost * pass
    }

    /// Runs a group of equal lengths at the end of the input. Each text takes
    /// the half of the group that follows it, wrapping around. This fills
    /// lanes that neighbours leave empty, but needs a new table for each text.
    #[inline(always)]
    unsafe fn circular<S: Simd>(&mut self, first: usize) {
        let group = self.texts.len() - first;
        let rows = self.texts[first].len().div_ceil(64);
        // Every pattern is in many of the tables, so prepare its column once.
        let size = self.alphabet * rows;
        check_offsets(size * S::LANES);
        let mut masks = vec![0u64; group * size];
        for (masks, text) in masks.chunks_mut(size).zip(&self.texts[first..]) {
            for (block, ids) in text.chunks(64).enumerate() {
                add_matches::<S>(&mut masks[block..], self.alphabet, rows, ids, 0);
            }
        }
        for t in 0..group {
            let half = (group - 1) / 2 + usize::from(group.is_multiple_of(2) && t < group / 2);
            let others: Vec<_> = (1..=half).map(|step| (t + step) % group).collect();
            for others in others.chunks(S::LANES) {
                let table = self.table.at_least((size + rows) * S::LANES);
                for (lane, &other) in others.iter().enumerate() {
                    let masks = &masks[other * size..][..size];
                    for (slot, &mask) in masks.iter().enumerate() {
                        *table.get_unchecked_mut(slot * S::LANES + lane) = mask;
                    }
                    for (block, ids) in self.texts[first + other].chunks(64).enumerate() {
                        table[(size + block) * S::LANES + lane] = u64::MAX >> (64 - ids.len());
                    }
                }
                let patterns: Vec<_> = others.iter().map(|other| first + other).collect();
                self.batch::<S>(&patterns, rows, first + t..first + t + 1);
            }
        }
    }

    /// Fills the table with one pattern per lane, followed by the live bits.
    #[inline(always)]
    unsafe fn load_batch<S: Simd>(&mut self, patterns: &[usize], rows: usize) {
        let stride = rows * S::LANES;
        check_offsets(self.alphabet * stride);
        let table = self.table.zeroed((self.alphabet + 1) * stride);
        let (table, live) = table.split_at_mut(self.alphabet * stride);
        for (lane, &pattern) in patterns.iter().enumerate() {
            for (block, ids) in self.texts[pattern].chunks(64).enumerate() {
                let slot = block * S::LANES + lane;
                live[slot] = u64::MAX >> (64 - ids.len());
                add_matches::<S>(&mut table[slot..], self.alphabet, stride, ids, 0);
            }
        }
    }

    /// Runs the loaded batch against some texts. `patterns` may go past the
    /// first texts if it is a run of neighbours.
    #[inline(always)]
    unsafe fn batch<S: Simd>(&mut self, patterns: &[usize], rows: usize, texts: Range<usize>) {
        let stride = rows * S::LANES;
        let mut t = texts.start;
        while t < texts.end {
            // The patterns before a text decide how many rows it needs.
            let needed = self.rows_before(patterns, t);
            let mut until = t + 1;
            if t > patterns[patterns.len() - 1] {
                until = texts.end;
            }
            while until < texts.end && self.rows_before(patterns, until) == needed {
                until += 1;
            }
            let texts = t..until;
            match needed {
                1 => S::narrow_texts::<1>(self, patterns, stride, texts),
                2 => S::narrow_texts::<2>(self, patterns, stride, texts),
                3 => S::narrow_texts::<3>(self, patterns, stride, texts),
                4 => S::narrow_texts::<4>(self, patterns, stride, texts),
                5 => S::narrow_texts::<5>(self, patterns, stride, texts),
                _ => self.tall_texts::<S>(patterns, stride, needed, texts),
            }
            t = until;
        }
    }

    fn rows_before(&self, patterns: &[usize], t: usize) -> usize {
        let before = patterns.iter().take_while(|&&pattern| pattern != t);
        self.texts[*before.last().unwrap()].len().div_ceil(64)
    }

    /// Runs `T` texts side by side in a single pass over all `H` rows.
    #[inline(always)]
    unsafe fn narrow_texts<S: Simd, const H: usize, const T: usize>(
        &mut self,
        patterns: &[usize],
        stride: usize,
        t: usize,
    ) {
        self.load_offsets(t..t + T, stride);
        let mut rest = self.offsets.as_slice();
        let mut offsets = [rest; T];
        for (i, offsets) in offsets.iter_mut().enumerate() {
            (*offsets, rest) = rest.split_at(self.texts[t + i].len());
        }
        let table = self.table.as_ptr();
        let live = table.add(self.alphabet * stride);
        let states = strip::<S, H, T, true>(table, &offsets, std::ptr::null_mut());
        for (t, state) in (t..).zip(&states) {
            let mut deltas = Line([0; 8]);
            add_deltas::<S, H>(&state.p, &state.m, live, &mut deltas);
            self.put_batch(patterns, t, &deltas);
        }
    }

    /// Runs one text after the other, in several passes over the rows if
    /// that is cheaper.
    #[inline(always)]
    unsafe fn tall_texts<S: Simd>(
        &mut self,
        patterns: &[usize],
        stride: usize,
        rows: usize,
        texts: Range<usize>,
    ) {
        let count = passes(rows, &S::ROW_COST).1;
        for t in texts {
            self.load_offsets(t..t + 1, stride);
            let table = self.table.as_ptr();
            let live = table.add(self.alphabet * stride);
            let mut deltas = Line([0; 8]);
            if count == 1 {
                with_const!(rows, H => {
                    let none = std::ptr::null_mut();
                    S::strip_pass::<H, true>(table, live, &self.offsets, none, &mut deltas)
                });
            } else {
                // Nothing is carried into the first row.
                let carry = self.carry.zeroed(self.offsets.len().div_ceil(4));
                let carry = carry.as_mut_ptr().cast();
                for (row, height) in split(rows, count) {
                    let offset = row * S::LANES;
                    let (table, live) = (table.add(offset), live.add(offset));
                    with_const!(height, H => {
                        S::strip_pass::<H, false>(table, live, &self.offsets, carry, &mut deltas)
                    });
                }
            }
            self.put_batch(patterns, t, &deltas);
        }
    }

    /// Looks up the table rows of some texts.
    #[inline(always)]
    fn load_offsets(&mut self, texts: Range<usize>, stride: usize) {
        self.offsets.clear();
        for text in &self.texts[texts] {
            let offsets = text.iter().map(|&id| id as u32 * stride as u32);
            self.offsets.extend(offsets);
        }
    }

    #[inline(always)]
    fn put_batch(&mut self, patterns: &[usize], t: usize, deltas: &Line) {
        let (index, length) = (self.index[t], self.texts[t].len());
        for (&pattern, &delta) in patterns.iter().zip(&deltas.0) {
            if pattern == t {
                break;
            }
            let distance = length.wrapping_add(delta as usize);
            self.out.put(self.index[pattern], index, distance);
        }
    }

    /// Runs one pattern against each of the given texts.
    #[inline(always)]
    unsafe fn pairs<S: Simd>(&mut self, pattern: usize, texts: Range<usize>) {
        let ids = self.texts[pattern];
        let vectors = ids.len().div_ceil(64 * S::LANES);
        let stride = vectors * S::LANES;
        // The row after the alphabet stays zero for the padding, then live bits.
        let table = self.pair_table.zeroed((self.alphabet + 2) * stride);
        for (block, ids) in ids.chunks(64).enumerate() {
            table[(self.alphabet + 1) * stride + block] = u64::MAX >> (64 - ids.len());
            add_matches::<S>(&mut table[block..], self.alphabet, stride, ids, 0);
        }
        let table = self.pair_table.as_ptr();
        let live = table.add((self.alphabet + 1) * stride);
        let passes = passes(vectors, &S::PAIR_COST).1;
        let pad = 8 * S::LANES;
        for t in texts {
            let text = self.texts[t];
            let padding = check_offsets(self.alphabet * stride);
            self.offsets.clear();
            self.offsets.resize(pad, padding);
            let offsets = text.iter().map(|&id| id as u32 * stride as u32);
            self.offsets.extend(offsets);
            self.offsets.resize(text.len() + 2 * pad, padding);
            let offsets = self.offsets.as_ptr().add(pad);
            let length = text.len() + 2 * pad;
            let mut carry = (std::ptr::null_mut(), std::ptr::null_mut());
            if passes > 1 {
                // Nothing is carried into the first vector.
                let column = self.carry.zeroed(2 * length).as_mut_ptr().add(pad);
                carry = (column, column.add(length));
            }
            let mut deltas = Line([0; 8]);
            for (start, count) in split(vectors, passes) {
                let offset = start * S::LANES;
                let (table, live) = (table.add(offset), live.add(offset));
                with_const!(count, R => {
                    if passes == 1 {
                        S::pair_pass::<R, true>(table, live, offsets, text.len(), carry, &mut deltas)
                    } else {
                        S::pair_pass::<R, false>(table, live, offsets, text.len(), carry, &mut deltas)
                    }
                });
            }
            let delta = deltas
                .0
                .iter()
                .fold(0, |sum: u64, &lane| sum.wrapping_add(lane));
            let distance = text.len().wrapping_add(delta as usize);
            self.out.put(self.index[pattern], self.index[t], distance);
        }
    }
}

/// Table offsets are stored in 32 bits. A table that overflows them would
/// take more than 32 GiB.
#[inline(always)]
fn check_offsets(offset: usize) -> u32 {
    u32::try_from(offset).expect("strings are too long")
}

#[repr(C, align(64))]
struct Words([u64; 64]);

fn strip_cost<S: Simd>(rows: usize) -> Cost {
    if rows <= 5 {
        S::NARROW_COST[rows]
    } else {
        passes(rows, &S::ROW_COST).0
    }
}

fn pair_cost<S: Simd>(rows: usize) -> Cost {
    passes(rows.div_ceil(S::LANES), &S::PAIR_COST).0
}

fn solver<'a, 'b>(input: &'a Input<'a>, out: &'a mut Matrix<'b>) -> Solver<'a, 'b> {
    Solver {
        texts: &input.texts,
        index: &input.index,
        alphabet: input.alphabet,
        out,
        table: Scratch::default(),
        pair_table: Scratch::default(),
        carry: Scratch::default(),
        offsets: Vec::new(),
    }
}

struct Avx2;

/// `Avx2::from_high_bits` of every four-bit mask.
const HIGH_BITS: HighBits = {
    let mut table = [[0; 4]; 16];
    let mut bits = 0;
    while bits < 64 {
        table[bits / 4][bits % 4] = ((bits as u64 / 4) >> (bits % 4)) << 63;
        bits += 1;
    }
    HighBits(table)
};

#[repr(C, align(64))]
struct HighBits([[u64; 4]; 16]);

impl Avx2 {
    #[inline(always)]
    unsafe fn bytes_popcount(v: __m256i) -> __m256i {
        let counts = _mm256_setr_epi8(
            0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4, 0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2,
            3, 3, 4,
        );
        let nibble = _mm256_set1_epi8(15);
        let low = _mm256_and_si256(v, nibble);
        let high = _mm256_and_si256(_mm256_srli_epi16::<4>(v), nibble);
        _mm256_add_epi8(
            _mm256_shuffle_epi8(counts, low),
            _mm256_shuffle_epi8(counts, high),
        )
    }
}

impl Simd for Avx2 {
    kernels!("avx2,bmi1,bmi2,popcnt");
    type V = __m256i;
    const LANES: usize = 4;
    const FLAT: usize = 8;
    const FLAT_TEXTS: [usize; 9] = [0, 4, 4, 3, 2, 2, 2, 1, 1];
    const STRIP_TEXTS: [usize; 6] = [0, 4, 4, 2, 2, 2];
    const NARROW_COST: [Cost; 6] = [0, 49, 94, 152, 206, 266];
    const ROW_COST: [Cost; 9] = [0, 184, 206, 208, 230, 274, 332, 377, 433];
    const PAIR_COST: [Cost; 9] = [0, 222, 233, 297, 379, 444, 521, 610, 702];

    #[inline(always)]
    unsafe fn load(from: *const u64) -> __m256i {
        _mm256_loadu_si256(from.cast())
    }
    #[inline(always)]
    unsafe fn store(to: *mut u64, v: __m256i) {
        _mm256_storeu_si256(to.cast(), v)
    }
    #[inline(always)]
    unsafe fn splat(x: u64) -> __m256i {
        _mm256_set1_epi64x(x as i64)
    }
    #[inline(always)]
    unsafe fn and(a: __m256i, b: __m256i) -> __m256i {
        _mm256_and_si256(a, b)
    }
    #[inline(always)]
    unsafe fn or(a: __m256i, b: __m256i) -> __m256i {
        _mm256_or_si256(a, b)
    }
    #[inline(always)]
    unsafe fn and_not(a: __m256i, b: __m256i) -> __m256i {
        _mm256_andnot_si256(a, b)
    }
    #[inline(always)]
    unsafe fn add<const BITS: usize>(a: __m256i, b: __m256i) -> __m256i {
        match BITS {
            8 => _mm256_add_epi8(a, b),
            16 => _mm256_add_epi16(a, b),
            32 => _mm256_add_epi32(a, b),
            _ => _mm256_add_epi64(a, b),
        }
    }
    #[inline(always)]
    unsafe fn sub<const BITS: usize>(a: __m256i, b: __m256i) -> __m256i {
        match BITS {
            8 => _mm256_sub_epi8(a, b),
            16 => _mm256_sub_epi16(a, b),
            32 => _mm256_sub_epi32(a, b),
            _ => _mm256_sub_epi64(a, b),
        }
    }
    #[inline(always)]
    unsafe fn popcount<const BITS: usize>(v: __m256i) -> __m256i {
        let bytes = Self::bytes_popcount(v);
        match BITS {
            8 => bytes,
            16 => _mm256_maddubs_epi16(bytes, _mm256_set1_epi8(1)),
            32 => _mm256_madd_epi16(
                _mm256_maddubs_epi16(bytes, _mm256_set1_epi8(1)),
                _mm256_set1_epi16(1),
            ),
            _ => _mm256_sad_epu8(bytes, _mm256_setzero_si256()),
        }
    }
    #[inline(always)]
    unsafe fn top(v: __m256i) -> __m256i {
        _mm256_srli_epi64::<63>(v)
    }
    #[inline(always)]
    unsafe fn shift_in(hi: __m256i, lo: __m256i) -> __m256i {
        _mm256_or_si256(_mm256_add_epi64(hi, hi), _mm256_srli_epi64::<63>(lo))
    }
    #[inline(always)]
    unsafe fn xor_or(sum: __m256i, p: __m256i, eq: __m256i) -> __m256i {
        _mm256_or_si256(_mm256_xor_si256(sum, p), eq)
    }
    #[inline(always)]
    unsafe fn or_and_not(xh: __m256i, p: __m256i, m: __m256i) -> __m256i {
        _mm256_andnot_si256(m, _mm256_or_si256(xh, p))
    }
    #[inline(always)]
    unsafe fn update(xv: __m256i, ms: __m256i, ps: __m256i) -> __m256i {
        _mm256_or_si256(ms, _mm256_andnot_si256(xv, ps))
    }
    #[inline(always)]
    unsafe fn select(mask: __m256i, a: __m256i, b: __m256i) -> __m256i {
        _mm256_blendv_epi8(b, a, mask)
    }
    #[inline(always)]
    unsafe fn lanes_up(v: __m256i, below: __m256i) -> __m256i {
        _mm256_alignr_epi8::<8>(v, _mm256_permute2x128_si256::<0x21>(below, v))
    }
    #[inline(always)]
    unsafe fn store_last_lane(to: *mut u64, v: __m256i) {
        _mm_storeh_pd(
            to.cast(),
            _mm_castsi128_pd(_mm256_extracti128_si256::<1>(v)),
        )
    }
    #[inline(always)]
    unsafe fn high_bits(v: __m256i) -> u8 {
        _mm256_movemask_pd(_mm256_castsi256_pd(v)) as u8
    }
    #[inline(always)]
    unsafe fn from_high_bits(bits: u8, table: *const HighBits) -> __m256i {
        Self::load(table.cast::<u64>().add(bits as usize * 4))
    }
    #[inline(always)]
    unsafe fn matches(bytes: &[u8; 64], byte: u8) -> u64 {
        let byte = _mm256_set1_epi8(byte as i8);
        let half = |at: usize| {
            let bytes = _mm256_loadu_si256(bytes.as_ptr().add(at).cast());
            _mm256_movemask_epi8(_mm256_cmpeq_epi8(bytes, byte)) as u32 as u64
        };
        half(0) | half(32) << 32
    }
    #[inline(always)]
    unsafe fn diagonal(table: *const u64, offsets: *const u32) -> __m256i {
        let row = |lane: usize| table.add(*offsets.sub(lane) as usize);
        let v = Self::load(row(0));
        let v = _mm256_blend_epi32::<0x0c>(v, Self::load(row(1)));
        let v = _mm256_blend_epi32::<0x30>(v, Self::load(row(2)));
        _mm256_blend_epi32::<0xc0>(v, Self::load(row(3)))
    }
}

struct Avx512;

impl Simd for Avx512 {
    kernels!("avx2,bmi1,bmi2,popcnt,avx512f,avx512bw,avx512dq,avx512vl,avx512vbmi2,avx512bitalg,avx512vpopcntdq");
    type V = __m512i;
    const LANES: usize = 8;
    const FLAT: usize = 6;
    const FLAT_TEXTS: [usize; 9] = [0, 4, 4, 3, 2, 2, 2, 1, 1];
    const STRIP_TEXTS: [usize; 6] = [0, 4, 4, 3, 2, 2];
    const NARROW_COST: [Cost; 6] = [0, 39, 64, 99, 135, 177];
    const ROW_COST: [Cost; 9] = [0, 139, 145, 151, 172, 192, 214, 243, 278];
    const PAIR_COST: [Cost; 9] = [0, 190, 208, 265, 332, 428, 512, 643, 766];

    #[inline(always)]
    unsafe fn load(from: *const u64) -> __m512i {
        _mm512_loadu_si512(from.cast())
    }
    #[inline(always)]
    unsafe fn store(to: *mut u64, v: __m512i) {
        _mm512_storeu_si512(to.cast(), v)
    }
    #[inline(always)]
    unsafe fn splat(x: u64) -> __m512i {
        _mm512_set1_epi64(x as i64)
    }
    #[inline(always)]
    unsafe fn and(a: __m512i, b: __m512i) -> __m512i {
        _mm512_and_si512(a, b)
    }
    #[inline(always)]
    unsafe fn or(a: __m512i, b: __m512i) -> __m512i {
        _mm512_or_si512(a, b)
    }
    #[inline(always)]
    unsafe fn and_not(a: __m512i, b: __m512i) -> __m512i {
        _mm512_andnot_si512(a, b)
    }
    #[inline(always)]
    unsafe fn add<const BITS: usize>(a: __m512i, b: __m512i) -> __m512i {
        match BITS {
            8 => _mm512_add_epi8(a, b),
            16 => _mm512_add_epi16(a, b),
            32 => _mm512_add_epi32(a, b),
            _ => _mm512_add_epi64(a, b),
        }
    }
    #[inline(always)]
    unsafe fn sub<const BITS: usize>(a: __m512i, b: __m512i) -> __m512i {
        match BITS {
            8 => _mm512_sub_epi8(a, b),
            16 => _mm512_sub_epi16(a, b),
            32 => _mm512_sub_epi32(a, b),
            _ => _mm512_sub_epi64(a, b),
        }
    }
    #[inline(always)]
    unsafe fn popcount<const BITS: usize>(v: __m512i) -> __m512i {
        match BITS {
            8 => _mm512_popcnt_epi8(v),
            16 => _mm512_popcnt_epi16(v),
            32 => _mm512_popcnt_epi32(v),
            _ => _mm512_popcnt_epi64(v),
        }
    }
    #[inline(always)]
    unsafe fn top(v: __m512i) -> __m512i {
        _mm512_srli_epi64::<63>(v)
    }
    #[inline(always)]
    unsafe fn shift_in(hi: __m512i, lo: __m512i) -> __m512i {
        _mm512_shldi_epi64::<1>(hi, lo)
    }
    #[inline(always)]
    unsafe fn xor_or(sum: __m512i, p: __m512i, eq: __m512i) -> __m512i {
        _mm512_ternarylogic_epi64::<0xbe>(sum, p, eq)
    }
    #[inline(always)]
    unsafe fn or_and_not(xh: __m512i, p: __m512i, m: __m512i) -> __m512i {
        _mm512_ternarylogic_epi64::<0x54>(xh, p, m)
    }
    #[inline(always)]
    unsafe fn update(xv: __m512i, ms: __m512i, ps: __m512i) -> __m512i {
        _mm512_ternarylogic_epi64::<0xca>(xv, ms, ps)
    }
    #[inline(always)]
    unsafe fn select(mask: __m512i, a: __m512i, b: __m512i) -> __m512i {
        _mm512_ternarylogic_epi64::<0xca>(mask, a, b)
    }
    #[inline(always)]
    unsafe fn lanes_up(v: __m512i, below: __m512i) -> __m512i {
        _mm512_alignr_epi64::<7>(v, below)
    }
    #[inline(always)]
    unsafe fn store_last_lane(to: *mut u64, v: __m512i) {
        _mm_storeh_pd(
            to.cast(),
            _mm_castsi128_pd(_mm512_extracti32x4_epi32::<3>(v)),
        )
    }
    #[inline(always)]
    unsafe fn high_bits(v: __m512i) -> u8 {
        _mm512_movepi64_mask(v)
    }
    #[inline(always)]
    unsafe fn from_high_bits(bits: u8, _: *const HighBits) -> __m512i {
        _mm512_movm_epi64(bits)
    }
    #[inline(always)]
    unsafe fn matches(bytes: &[u8; 64], byte: u8) -> u64 {
        let bytes = _mm512_loadu_si512(bytes.as_ptr().cast());
        _mm512_cmpeq_epi8_mask(bytes, _mm512_set1_epi8(byte as i8))
    }
    #[inline(always)]
    unsafe fn diagonal(table: *const u64, offsets: *const u32) -> __m512i {
        let row = |lane: usize| table.add(*offsets.sub(lane) as usize).cast::<i64>();
        let v = _mm512_loadu_si512(row(0).cast());
        let v = _mm512_mask_loadu_epi64(v, 0x02, row(1));
        let v = _mm512_mask_loadu_epi64(v, 0x04, row(2));
        let v = _mm512_mask_loadu_epi64(v, 0x08, row(3));
        let v = _mm512_mask_loadu_epi64(v, 0x10, row(4));
        let v = _mm512_mask_loadu_epi64(v, 0x20, row(5));
        let v = _mm512_mask_loadu_epi64(v, 0x40, row(6));
        _mm512_mask_loadu_epi64(v, 0x80, row(7))
    }
}

pub(crate) fn has_avx2() -> bool {
    is_x86_feature_detected!("avx2")
        && is_x86_feature_detected!("bmi1")
        && is_x86_feature_detected!("bmi2")
        && is_x86_feature_detected!("popcnt")
}

pub(crate) fn has_avx512() -> bool {
    has_avx2()
        && is_x86_feature_detected!("avx512f")
        && is_x86_feature_detected!("avx512bw")
        && is_x86_feature_detected!("avx512dq")
        && is_x86_feature_detected!("avx512vl")
        && is_x86_feature_detected!("avx512vbmi2")
        && is_x86_feature_detected!("avx512bitalg")
        && is_x86_feature_detected!("avx512vpopcntdq")
}

/// # Safety
/// `has_avx2` must hold.
#[target_feature(enable = "avx2,bmi1,bmi2,popcnt")]
pub(crate) unsafe fn avx2(input: &Input<'_>, out: &mut Matrix<'_>) {
    solver(input, out).run::<Avx2>()
}

/// # Safety
/// `has_avx512` must hold.
#[target_feature(
    enable = "avx2,bmi1,bmi2,popcnt,avx512f,avx512bw,avx512dq,avx512vl,avx512vbmi2,avx512bitalg,avx512vpopcntdq"
)]
pub(crate) unsafe fn avx512(input: &Input<'_>, out: &mut Matrix<'_>) {
    solver(input, out).run::<Avx512>()
}
