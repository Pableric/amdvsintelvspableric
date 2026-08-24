#pragma once

#include <cstdint>

namespace clean_gaussian {

constexpr std::uint32_t kBlockSize = 8192;
constexpr std::uint32_t kMaxBlocks = 1U << 19;

enum class StoreMode {
    cached,
    streaming,
    automatic,
};

// Builds the public-mathematics interpolation tables. Call outside timing.
void prepare();
void prepare_blocks(std::uint64_t num_blocks);
void prepare_quadratic_blocks(std::uint64_t num_blocks);

bool avx512_supported();

// Generates a native block permutation of the ordinary dimension-1 Sobol set.
// The first point is Phi^-1(0) = -infinity, as required by the unskipped set.
int generate(float* output, std::uint64_t num_blocks, StoreMode mode);

// Generates the same complete point set, but interleaves groups of eight
// blocks at 16-value vector granularity to create one contiguous store stream.
int generate_interleaved(float* output, std::uint64_t num_blocks, StoreMode mode);

// Same interleaved contract with sixteen block offsets reused per coefficient
// load. Exposed separately so hardware can select the better tile empirically.
int generate_interleaved16(float* output, std::uint64_t num_blocks, StoreMode mode);

// Final register-resident candidate: twenty-four offsets plus four coefficient
// vectors and one result vector occupy 29 of AVX-512's 32 ZMM registers.
int generate_interleaved24(float* output, std::uint64_t num_blocks, StoreMode mode);

// Two-FMA quadratic central transform with 32 high-accuracy strata per tail,
// emitted in the same 24-block vector-interleaved style.
int generate_quadratic_interleaved24(float* output,
                                     std::uint64_t num_blocks,
                                     StoreMode mode);

// Correctness hook: generate one block at an arbitrary public Sobol block index.
int generate_block(float* output, std::uint32_t block_index, StoreMode mode);

}  // namespace clean_gaussian
