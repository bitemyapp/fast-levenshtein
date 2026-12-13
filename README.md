# All-pairs byte Levenshtein in Rust

This crate returns exact Levenshtein distances in the gist’s packed upper-triangle order, `d(0,1), d(0,2), …, d(1,2), …`. It provides a Rust API and a C-callable static library with the gist’s `distances` ABI. [Original C++ gist](https://gist.github.com/can1357/e3ed79b1e56221e1588f693117c8c3c9)

```rust
use fast_levenshtein::all_pairs;

let words: &[&[u8]] = &[b"kitten", b"sitting", b""];
assert_eq!(all_pairs(words), vec![3, 6, 7]);
```

Build with `cargo build --release` and run the tests with `cargo test --release`. The crate has no dependencies. C and C++ callers can use the upstream `levenshtein.h` and link `target/release/libfast_levenshtein.a`. The C entry point reads NUL-terminated strings. The caller frees both the distance array and the result struct with C’s `free`. The Rust API accepts arbitrary bytes, including embedded NULs.

The implementation uses the Myers bit-vector recurrence. On AVX2, words up to 64 bytes are packed into 8-, 16-, 32- or 64-bit lanes. Longer patterns share prepacked match tables across texts, and multi-block SIMD sweeps handle several rows at a time. A single long pattern uses 128-bit blocks and stores two carry bits per text column. Runtime dispatch uses AVX2 or AVX-512 with VBMI2 on x86-64, NEON on AArch64, and a scalar fallback. Single-block words currently use the AVX2 kernel even on AVX-512 systems.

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

To compare against a C++ baseline with four 64-bit lanes per vector, add `-DLANES=4` when compiling `baseline.cpp` on AVX2. The driver verifies every result before timing. It reports the median of 11 samples per implementation, alternates which implementation runs first, and includes allocation and deallocation. Use `taskset -c CPU` to pin the process to an available logical CPU. The synthetic workloads contain 512 words of 4–64 bytes and 128 words of 65–1024 bytes, respectively.

## Measured results

Single logical CPU on an AMD EPYC 7763 with AVX2, Clang 19.1.7 and Rust 1.100.1. All times are median microseconds per complete call. Each C++ build was measured in a separate run alongside Rust.

| Input | Pairs | Gist | Rust | Speedup | Gist with `LANES=4` | Rust | Speedup |
|---|---:|---:|---:|---:|---:|---:|---:|
| Upstream 72-word corpus | 2,556 | 557.94 | 528.21 | 1.06× | 646.97 | 534.40 | 1.21× |
| Upstream two long strings | 1 | 3,771.81 | 2,143.73 | 1.76× | 2,090.55 | 2,307.52 | 0.91× |
| Synthetic short | 130,816 | 3,219.89 | 1,964.65 | 1.64× | 3,867.42 | 1,997.10 | 1.94× |
| Synthetic long | 8,128 | 25,828.61 | 24,469.56 | 1.06× | 26,768.01 | 23,717.34 | 1.13× |

The full ordered outputs matched both C++ builds. A separate dynamic-programming oracle passed on native AVX2, emulated x86-64 scalar and emulated AArch64 NEON. The AVX-512 kernel passed the same oracle on an AMD Ryzen Threadripper PRO 9985WX; it has not been benchmarked.

## License

Licensed under either of the [Apache License, Version 2.0](LICENSE-APACHE) or the [MIT license](LICENSE-MIT), at your option.
