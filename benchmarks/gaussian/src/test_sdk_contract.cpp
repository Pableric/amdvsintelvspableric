extern "C" {
#include "sobol.h"
}

#include <immintrin.h>

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <stdexcept>

int main() {
    if (!__builtin_cpu_supports("avx512f") || !__builtin_cpu_supports("avx512dq") ||
        !__builtin_cpu_supports("avx512bw") || !__builtin_cpu_supports("avx512vl")) {
        std::cout << "sdk_contract=skipped reason=avx512_unavailable\n";
        return 77;
    }
    constexpr std::uint64_t blocks = 3;
    constexpr std::size_t block_bytes = SOBOL_BLOCK_SIZE * sizeof(float);
    constexpr std::size_t bytes = blocks * block_bytes;
    void* baseline_raw = nullptr;
    void* dynamic_raw = nullptr;
    void* repeated_raw = nullptr;
    void* steady_raw = nullptr;
    if (posix_memalign(&baseline_raw, 64, bytes) != 0 ||
        posix_memalign(&dynamic_raw, 64, bytes) != 0 ||
        posix_memalign(&repeated_raw, 64, bytes) != 0 ||
        posix_memalign(&steady_raw, 64, block_bytes) != 0) {
        throw std::runtime_error("posix_memalign failed");
    }
    auto* baseline = static_cast<float*>(baseline_raw);
    auto* dynamic = static_cast<float*>(dynamic_raw);
    auto* repeated = static_cast<float*>(repeated_raw);
    auto* steady = static_cast<float*>(steady_raw);

    if (generate_sobol(nullptr, blocks) != -1 ||
        generate_sobol(baseline, 0) != -1 ||
        generate_sobol_dynamic(nullptr, blocks) != -1 ||
        generate_sobol_dynamic(dynamic, 0) != -1 ||
        generate_sobol(baseline, blocks) != 0 ||
        generate_sobol_dynamic(dynamic, blocks) != 0) {
        throw std::runtime_error("SDK return-value contract mismatch");
    }
    _mm_sfence();
    if (std::memcmp(baseline, dynamic, block_bytes) != 0) {
        throw std::runtime_error("baseline/dynamic prefix differs");
    }
    if (std::memcmp(baseline + SOBOL_BLOCK_SIZE,
                    dynamic + SOBOL_BLOCK_SIZE,
                    bytes - block_bytes) == 0) {
        throw std::runtime_error("baseline/dynamic steady regions unexpectedly identical");
    }
    if (generate_sobol(repeated, blocks) != 0) {
        throw std::runtime_error("baseline repeat failed");
    }
    _mm_sfence();
    if (std::memcmp(baseline, repeated, bytes) != 0) {
        throw std::runtime_error("baseline is not deterministic");
    }
    if (generate_sobol_steady_baseline(steady, 1) != 0) {
        throw std::runtime_error("steady baseline failed");
    }
    _mm_sfence();
    if (std::memcmp(steady, baseline + SOBOL_BLOCK_SIZE, block_bytes) != 0) {
        throw std::runtime_error("steady baseline does not start at index 8192");
    }
    if (generate_sobol_steady_dynamic(steady, 1) != 0) {
        throw std::runtime_error("steady dynamic failed");
    }
    _mm_sfence();
    if (std::memcmp(steady, dynamic + SOBOL_BLOCK_SIZE, block_bytes) != 0) {
        throw std::runtime_error("steady dynamic does not start at index 8192");
    }

    std::free(baseline_raw);
    std::free(dynamic_raw);
    std::free(repeated_raw);
    std::free(steady_raw);
    std::cout << "sdk_contract=pass blocks=" << blocks
              << " prefix_bit_identical=true"
              << " deterministic=true"
              << " steady_entry_points_match_production_offset=true\n";
    return 0;
}
