# All-pairs byte Levenshtein in Rust

This crate returns exact Levenshtein distances in the gist’s packed upper-triangle order, `d(0,1), d(0,2), …, d(1,2), …`. It provides a Rust API and a C-callable static library with the gist’s `distances` ABI. [Original C++ gist](https://gist.github.com/can1357/e3ed79b1e56221e1588f693117c8c3c9)

```rust
use fast_levenshtein::all_pairs;

let words: &[&[u8]] = &[b"kitten", b"sitting", b""];
assert_eq!(all_pairs(words), vec![3, 6, 7]);
```

Build with `cargo build --release` and run the tests with `cargo test --release`. The crate has no dependencies. C and C++ callers can use the upstream `levenshtein.h` and link `target/release/libfast_levenshtein.a`. The C entry point reads NUL-terminated strings. The caller frees both the distance array and the result struct with C’s `free`. The Rust API accepts arbitrary bytes, including embedded NULs.

The implementation uses the Myers bit-vector recurrence, with many patterns sharing each vector. Words up to 64 bytes get 8-, 16-, 32- or 64-bit lanes, or are packed several to a lane. Longer words get one lane each, and each step handles several of their 64-byte blocks, each one text byte behind the block below it. Where too few words are left to fill the lanes, the blocks of a single word are spread across them instead. Match tables are reused across texts, and several texts run side by side when one alone would leave the CPU waiting. The choice between these uses costs measured on Zen 5. They affect only speed, but may not be the best for other CPUs.

The kernels are chosen at run time, so a build needs no CPU flags. On x86-64 they use AVX-512 (F, BW, DQ, VL, VBMI2, BITALG and VPOPCNTDQ) or AVX2 with BMI1, BMI2 and POPCNT. AArch64 uses NEON, and everything else a scalar fallback. The NEON and scalar kernels are simpler, and have not been tuned in the same way.

## Reproduce the comparison on Linux

From the crate directory, fetch the exact C++ and corpus revisions used in the comparison.

```sh
mkdir -p target/comparison
upstream=https://raw.githubusercontent.com/bddicken/languages/48fce55eef1aab3d88cbc969ae0824d6fca31fcc/levenshtein
gist=https://gist.githubusercontent.com/can1357/e3ed79b1e56221e1588f693117c8c3c9/raw/e0ee2081299ee3ba486e0239f078d4aa9ae0a866

curl -fsSL "$gist/levenshtein_vec.cpp" -o target/comparison/baseline.cpp
curl -fsSL "$upstream/c/levenshtein.h" -o target/comparison/levenshtein.h
curl -fsSL "$upstream/levenshtein-words.txt" -o target/comparison/levenshtein-words.txt
curl -fsSL "$upstream/input.txt" -o target/comparison/input.txt

RUSTFLAGS="-C target-cpu=native" cargo build --release
clang++ -std=c++17 -O3 -march=native -Ddistances=cpp_distances \
  -c target/comparison/baseline.cpp -o target/comparison/baseline.o
clang++ -std=c++17 -O3 -march=native bench.cpp target/comparison/baseline.o \
  target/release/libfast_levenshtein.a -ldl -lpthread -lm -o target/comparison/compare

target/comparison/compare target/comparison/levenshtein-words.txt 350
target/comparison/compare target/comparison/input.txt 25
target/comparison/compare short 35
target/comparison/compare long 10
```

To compare against a C++ baseline with four 64-bit lanes per vector instead of eight, add `-DLANES=4` when compiling `baseline.cpp`. The driver verifies every result before timing. It reports the median of 11 samples per implementation, alternates which implementation runs first, and includes allocation and deallocation. Use `taskset -c CPU` to pin the process to an available logical CPU. The synthetic workloads contain 512 words of 4–64 bytes and 128 words of 65–1024 bytes, respectively.

## Measured results

All times are median microseconds per complete call, on one core of an AMD Ryzen Threadripper PRO 9985WX (Zen 5) with Clang 23.1.5 and Rust 1.98.0-nightly (2026-07-02). Each figure is the median of 15 runs, in shuffled order with the other builds. The whole set was repeated on a second core, where every speedup was within 0.01 of the one shown.

With AVX-512, both sides compiled for the native CPU:

| Input | Pairs | Gist | Rust | Speedup | Gist with `LANES=4` | Rust | Speedup |
|---|---:|---:|---:|---:|---:|---:|---:|
| Upstream 72-word corpus | 2,556 | 172.90 | 114.46 | 1.51× | 294.74 | 114.55 | 2.57× |
| Upstream two long strings | 1 | 1,083.74 | 195.16 | 5.55× | 1,066.39 | 192.45 | 5.54× |
| Synthetic short | 130,816 | 1,033.74 | 380.61 | 2.72× | 1,569.43 | 385.64 | 4.07× |
| Synthetic long | 8,128 | 6,299.86 | 3,725.67 | 1.69× | 11,698.72 | 3,724.59 | 3.14× |

With AVX2 only, on the same CPU. The gist was compiled with `-march=x86-64-v3`, and Rust without CPU flags and with its AVX-512 kernels turned off in the source:

| Input | Pairs | Gist | Rust | Speedup | Gist with `LANES=4` | Rust | Speedup |
|---|---:|---:|---:|---:|---:|---:|---:|
| Upstream 72-word corpus | 2,556 | 348.59 | 227.06 | 1.54× | 449.72 | 227.90 | 1.97× |
| Upstream two long strings | 1 | 2,272.11 | 415.30 | 5.47× | 1,360.42 | 417.38 | 3.26× |
| Synthetic short | 130,816 | 1,924.60 | 799.91 | 2.41× | 3,044.70 | 794.28 | 3.83× |
| Synthetic long | 8,128 | 13,939.47 | 10,305.15 | 1.35× | 15,704.40 | 10,316.00 | 1.52× |

A Rust build without CPU flags, using AVX-512 through run-time dispatch, was 1.47×, 5.37×, 2.67× and 1.66× as fast as the gist compiled for the native CPU. The gist compiled with Clang 19.1.7 gave the same results as with Clang 23.1.5 to within 2%.

The full ordered outputs matched every C++ build. The tests compare every kernel the CPU supports with a separate dynamic-programming implementation. They pass on this CPU, and for AArch64 under emulation. No other x86-64 CPU and no AArch64 hardware has been measured with this version.

## License

Licensed under either of the [Apache License, Version 2.0](LICENSE-APACHE) or the [MIT license](LICENSE-MIT), at your option.
