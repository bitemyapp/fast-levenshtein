// Link this driver with the gist (compiled with -Ddistances=cpp_distances)
// and the Rust static library. See README for the build commands.
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <random>
#include <string>
#include <vector>

extern "C" {
struct distances_result_t {
    long* distances;
    int count;
};
distances_result_t* distances(char**, int);
distances_result_t* cpp_distances(char**, int);
}

using Kernel = distances_result_t* (*)(char**, int);

void release(distances_result_t* output) {
    std::free(output->distances);
    std::free(output);
}

std::vector<std::string> synthetic(const std::string& kind) {
    std::mt19937 rng(417);
    std::vector<std::string> words(kind == "short" ? 512 : 128);
    for (auto& word : words) {
        const int length = kind == "short" ? 4 + rng() % 61 : 65 + rng() % 960;
        word.resize(length);
        for (char& byte : word) byte = 'a' + rng() % 26;
    }
    return words;
}

int main(int argc, char** argv) {
    if (argc != 3) {
        std::cerr << "Usage: compare FILE|short|long CALLS_PER_SAMPLE\n";
        return 2;
    }
    const std::string source = argv[1];
    int calls = std::stoi(argv[2]);
    if (calls < 1) return 2;
    std::vector<std::string> storage;
    if (source == "short" || source == "long") {
        storage = synthetic(source);
    } else {
        std::ifstream file(source, std::ios::binary);
        if (!file) return 2;
        for (std::string line; std::getline(file, line);) {
            if (!line.empty() && line.back() == '\r') line.pop_back();
            storage.push_back(line);
        }
    }
    std::vector<char*> words;
    for (auto& word : storage) words.push_back(word.data());

    auto* cpp = cpp_distances(words.data(), words.size());
    auto* rust = distances(words.data(), words.size());
    if (!cpp || !rust || cpp->count != rust->count ||
        !std::equal(cpp->distances, cpp->distances + cpp->count, rust->distances)) {
        std::cerr << "Output mismatch for " << source << '\n';
        return 1;
    }
    int count = rust->count;
    release(cpp);
    release(rust);

    auto measure = [&](Kernel kernel) {
        const auto start = std::chrono::steady_clock::now();
        for (int i = 0; i < calls; ++i) release(kernel(words.data(), words.size()));
        const auto elapsed = std::chrono::steady_clock::now() - start;
        return std::chrono::duration<double, std::micro>(elapsed).count() / calls;
    };
    std::vector<double> cpp_samples, rust_samples;
    measure(cpp_distances);
    measure(distances);
    for (int trial = 0; trial < 11; ++trial) {
        if (trial % 2 == 0) {
            cpp_samples.push_back(measure(cpp_distances));
            rust_samples.push_back(measure(distances));
        } else {
            rust_samples.push_back(measure(distances));
            cpp_samples.push_back(measure(cpp_distances));
        }
    }
    std::sort(cpp_samples.begin(), cpp_samples.end());
    std::sort(rust_samples.begin(), rust_samples.end());
    std::cout << std::fixed << std::setprecision(2) << source << " (" << count << " pairs)"
              << "  C++ " << cpp_samples[5] << " us"
              << "  Rust " << rust_samples[5] << " us"
              << "  speedup " << cpp_samples[5] / rust_samples[5] << "x\n";
}
