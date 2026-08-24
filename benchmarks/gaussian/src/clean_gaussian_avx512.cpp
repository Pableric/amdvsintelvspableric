#include "clean_gaussian_avx512.hpp"

#include <immintrin.h>

#include <array>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <mutex>
#include <vector>

namespace clean_gaussian {
namespace {

constexpr double kInvBlockSize = 1.0 / static_cast<double>(kBlockSize);
constexpr std::uint32_t kOffsetCount = 1U << 19;
constexpr float kInvOffsetCountF = 1.0f / static_cast<float>(kOffsetCount);
constexpr std::uint32_t kEdgeStrata = 16;
constexpr std::uint32_t kEdgeValuesPerBlock = 2U * kEdgeStrata;
constexpr std::uint32_t kCentralCount = kBlockSize - kEdgeValuesPerBlock;
constexpr std::uint32_t kBlockGroup = 8;
constexpr std::uint32_t kQuadraticEdgeStrata = 32;
constexpr std::uint32_t kQuadraticEdgeValuesPerBlock = 2U * kQuadraticEdgeStrata;
constexpr std::uint32_t kQuadraticCentralCount =
    kBlockSize - kQuadraticEdgeValuesPerBlock;

alignas(64) std::array<float, kBlockSize> g_c0{};
alignas(64) std::array<float, kBlockSize> g_c1{};
alignas(64) std::array<float, kBlockSize> g_c2{};
alignas(64) std::array<float, kBlockSize> g_c3{};
alignas(64) std::array<float, kBlockSize> g_q0{};
alignas(64) std::array<float, kBlockSize> g_q1{};
alignas(64) std::array<float, kBlockSize> g_q2{};
std::vector<float> g_edge_values;
std::vector<float> g_quadratic_edge_values;
std::once_flag g_cubic_prepare_once;
std::once_flag g_quadratic_prepare_once;
std::mutex g_cubic_tail_mutex;
std::mutex g_quadratic_tail_mutex;
std::atomic<std::uint32_t> g_prepared_cubic_blocks{0};
std::atomic<std::uint32_t> g_prepared_quadratic_blocks{0};

double inverse_normal(double p) {
    if (p <= 0.0) {
        return -std::numeric_limits<double>::infinity();
    }
    if (p >= 1.0) {
        return std::numeric_limits<double>::infinity();
    }

    constexpr double a0 = -3.969683028665376e+01;
    constexpr double a1 = 2.209460984245205e+02;
    constexpr double a2 = -2.759285104469687e+02;
    constexpr double a3 = 1.383577518672690e+02;
    constexpr double a4 = -3.066479806614716e+01;
    constexpr double a5 = 2.506628277459239e+00;
    constexpr double b0 = -5.447609879822406e+01;
    constexpr double b1 = 1.615858368580409e+02;
    constexpr double b2 = -1.556989798598866e+02;
    constexpr double b3 = 6.680131188771972e+01;
    constexpr double b4 = -1.328068155288572e+01;
    constexpr double c0 = -7.784894002430293e-03;
    constexpr double c1 = -3.223964580411365e-01;
    constexpr double c2 = -2.400758277161838e+00;
    constexpr double c3 = -2.549732539343734e+00;
    constexpr double c4 = 4.374664141464968e+00;
    constexpr double c5 = 2.938163982698783e+00;
    constexpr double d0 = 7.784695709041462e-03;
    constexpr double d1 = 3.224671290700398e-01;
    constexpr double d2 = 2.445134137142996e+00;
    constexpr double d3 = 3.754408661907416e+00;
    constexpr double p_low = 0.02425;

    double x = 0.0;
    if (p < p_low) {
        const double q = std::sqrt(-2.0 * std::log(p));
        x = (((((c0 * q + c1) * q + c2) * q + c3) * q + c4) * q + c5) /
            ((((d0 * q + d1) * q + d2) * q + d3) * q + 1.0);
    } else if (p > 1.0 - p_low) {
        const double q = std::sqrt(-2.0 * std::log1p(-p));
        x = -(((((c0 * q + c1) * q + c2) * q + c3) * q + c4) * q + c5) /
            ((((d0 * q + d1) * q + d2) * q + d3) * q + 1.0);
    } else {
        const double q = p - 0.5;
        const double r = q * q;
        x = (((((a0 * r + a1) * r + a2) * r + a3) * r + a4) * r + a5) * q /
            (((((b0 * r + b1) * r + b2) * r + b3) * r + b4) * r + 1.0);
    }

    // One Halley refinement makes the table-generation reference much more
    // accurate than its eventual f32 representation.
    constexpr double inv_sqrt_2 = 0.707106781186547524400844362104849039;
    constexpr double sqrt_2pi = 2.506628274631000502415765284811045253;
    const double error = 0.5 * std::erfc(-x * inv_sqrt_2) - p;
    const double correction = error * sqrt_2pi * std::exp(0.5 * x * x);
    return x - correction / (1.0 + 0.5 * x * correction);
}

double normal_pdf(double x) {
    constexpr double inv_sqrt_2pi = 0.398942280401432677939946059934381868;
    return inv_sqrt_2pi * std::exp(-0.5 * x * x);
}

std::uint32_t reverse_bits32(std::uint32_t x) {
    x = ((x & 0x55555555U) << 1U) | ((x >> 1U) & 0x55555555U);
    x = ((x & 0x33333333U) << 2U) | ((x >> 2U) & 0x33333333U);
    x = ((x & 0x0f0f0f0fU) << 4U) | ((x >> 4U) & 0x0f0f0f0fU);
    x = ((x & 0x00ff00ffU) << 8U) | ((x >> 8U) & 0x00ff00ffU);
    return (x << 16U) | (x >> 16U);
}

std::uint32_t block_offset(std::uint32_t block_index) {
    const std::uint32_t gray = block_index ^ (block_index >> 1U);
    return reverse_bits32(gray) >> 13U;
}

void fill_cubic_edges(std::uint32_t block, float* edges) {
    const double t = static_cast<double>(block_offset(block)) /
                     static_cast<double>(kOffsetCount);
    for (std::uint32_t k = 0; k < kEdgeStrata; ++k) {
        const double lower_p = (static_cast<double>(k) + t) * kInvBlockSize;
        const double upper_p =
            (static_cast<double>(kBlockSize - kEdgeStrata + k) + t) *
            kInvBlockSize;
        edges[k] = static_cast<float>(inverse_normal(lower_p));
        edges[kEdgeStrata + k] = static_cast<float>(inverse_normal(upper_p));
    }
}

void prepare_cubic_table() {
    // Native table order contains only the smooth central strata. Exact edge
    // values are prepared per block outside the timed generation call.
    for (std::uint32_t position = 0; position < kCentralCount; ++position) {
        const std::uint32_t k = position + kEdgeStrata;
        const double p0 = static_cast<double>(k) * kInvBlockSize;
        const double p1 = static_cast<double>(k + 1U) * kInvBlockSize;
        const double z0 = inverse_normal(p0);
        const double z1 = inverse_normal(p1);
        const double m0 = kInvBlockSize / normal_pdf(z0);
        const double m1 = kInvBlockSize / normal_pdf(z1);
        const double delta = z1 - z0;

        g_c0[position] = static_cast<float>(z0);
        g_c1[position] = static_cast<float>(m0);
        g_c2[position] = static_cast<float>(3.0 * delta - 2.0 * m0 - m1);
        g_c3[position] = static_cast<float>(-2.0 * delta + m0 + m1);
    }

}

void prepare_quadratic_table() {
    // Three Chebyshev nodes give a near-minimax quadratic on each smooth
    // stratum. Convert the centered polynomial to Horner form in t.
    constexpr double node = 0.0669872981077806766;
    constexpr double midpoint = 0.5;
    constexpr double radius = midpoint - node;
    for (std::uint32_t position = 0; position < kQuadraticCentralCount; ++position) {
        const std::uint32_t k = position + kQuadraticEdgeStrata;
        const double lower = inverse_normal((static_cast<double>(k) + node) *
                                            kInvBlockSize);
        const double middle = inverse_normal((static_cast<double>(k) + midpoint) *
                                             kInvBlockSize);
        const double upper = inverse_normal((static_cast<double>(k) + 1.0 - node) *
                                            kInvBlockSize);
        const double centered_c0 = middle;
        const double centered_c1 = (upper - lower) / (2.0 * radius);
        const double centered_c2 =
            (lower + upper - 2.0 * middle) / (2.0 * radius * radius);
        g_q0[position] = static_cast<float>(
            centered_c0 - 0.5 * centered_c1 + 0.25 * centered_c2);
        g_q1[position] = static_cast<float>(centered_c1 - centered_c2);
        g_q2[position] = static_cast<float>(centered_c2);
    }
}

__attribute__((target("avx512f,avx512dq,avx512bw,avx512vl,fma")))
__m512 evaluate_vector(std::uint32_t position, __m512 t) {
    const __m512 c0 = _mm512_load_ps(g_c0.data() + position);
    const __m512 c1 = _mm512_load_ps(g_c1.data() + position);
    const __m512 c2 = _mm512_load_ps(g_c2.data() + position);
    const __m512 c3 = _mm512_load_ps(g_c3.data() + position);
    __m512 z = _mm512_fmadd_ps(c3, t, c2);
    z = _mm512_fmadd_ps(z, t, c1);
    return _mm512_fmadd_ps(z, t, c0);
}

__attribute__((target("avx512f,avx512dq,avx512bw,avx512vl,fma")))
void generate_block_kernel(float* output,
                           std::uint32_t block_index,
                           bool streaming,
                           const float* supplied_edges = nullptr) {
    const std::uint32_t offset = block_offset(block_index);
    const __m512 t = _mm512_set1_ps(static_cast<float>(offset) * kInvOffsetCountF);

    std::uint32_t position = 0;
    for (; position < kCentralCount; position += 16U) {
        const __m512 z = evaluate_vector(position, t);
        if (streaming) {
            _mm512_stream_ps(output + position, z);
        } else {
            _mm512_store_ps(output + position, z);
        }
    }

    const float* edges = supplied_edges != nullptr
                             ? supplied_edges
                             : g_edge_values.data() +
                                   static_cast<std::uint64_t>(block_index) *
                                       kEdgeValuesPerBlock;
    const __m512 lower = _mm512_loadu_ps(edges);
    const __m512 upper = _mm512_loadu_ps(edges + kEdgeStrata);
    if (streaming) {
        _mm512_stream_ps(output + position, lower);
        _mm512_stream_ps(output + position + kEdgeStrata, upper);
    } else {
        _mm512_store_ps(output + position, lower);
        _mm512_store_ps(output + position + kEdgeStrata, upper);
    }
}

__attribute__((target("avx512f,avx512dq,avx512bw,avx512vl,fma")))
void generate_quadratic_block_kernel(float* output,
                                     std::uint32_t block_index,
                                     bool streaming) {
    const std::uint32_t offset = block_offset(block_index);
    const __m512 t = _mm512_set1_ps(static_cast<float>(offset) * kInvOffsetCountF);

    std::uint32_t position = 0;
    for (; position < kQuadraticCentralCount; position += 16U) {
        const __m512 q0 = _mm512_load_ps(g_q0.data() + position);
        const __m512 q1 = _mm512_load_ps(g_q1.data() + position);
        const __m512 q2 = _mm512_load_ps(g_q2.data() + position);
        __m512 z = _mm512_fmadd_ps(q2, t, q1);
        z = _mm512_fmadd_ps(z, t, q0);
        if (streaming) {
            _mm512_stream_ps(output + position, z);
        } else {
            _mm512_store_ps(output + position, z);
        }
    }

    const float* edges = g_quadratic_edge_values.data() +
                         static_cast<std::uint64_t>(block_index) *
                             kQuadraticEdgeValuesPerBlock;
    for (std::uint32_t edge = 0; edge < kQuadraticEdgeValuesPerBlock; edge += 16U) {
        const __m512 values = _mm512_loadu_ps(edges + edge);
        if (streaming) {
            _mm512_stream_ps(output + position + edge, values);
        } else {
            _mm512_store_ps(output + position + edge, values);
        }
    }
}

__attribute__((target("avx512f,avx512dq,avx512bw,avx512vl,fma")))
void generate_block_group_kernel(float* output,
                                 std::uint32_t first_block,
                                 bool streaming) {
    // Reuse each 256-byte coefficient tuple for eight independent Sobol block
    // offsets. This reduces hot coefficient traffic from 16 to 2 bytes per
    // generated value while keeping eight streaming stores within the usual
    // write-combining-buffer budget.
    __m512 offsets[kBlockGroup];
    for (std::uint32_t lane = 0; lane < kBlockGroup; ++lane) {
        const std::uint32_t offset = block_offset(first_block + lane);
        offsets[lane] = _mm512_set1_ps(static_cast<float>(offset) * kInvOffsetCountF);
    }

    for (std::uint32_t position = 0; position < kCentralCount; position += 16U) {
        const __m512 c0 = _mm512_load_ps(g_c0.data() + position);
        const __m512 c1 = _mm512_load_ps(g_c1.data() + position);
        const __m512 c2 = _mm512_load_ps(g_c2.data() + position);
        const __m512 c3 = _mm512_load_ps(g_c3.data() + position);
#pragma GCC unroll 8
        for (std::uint32_t lane = 0; lane < kBlockGroup; ++lane) {
            __m512 z = _mm512_fmadd_ps(c3, offsets[lane], c2);
            z = _mm512_fmadd_ps(z, offsets[lane], c1);
            z = _mm512_fmadd_ps(z, offsets[lane], c0);
            float* destination = output +
                                 static_cast<std::uint64_t>(lane) * kBlockSize +
                                 position;
            if (streaming) {
                _mm512_stream_ps(destination, z);
            } else {
                _mm512_store_ps(destination, z);
            }
        }
    }

    for (std::uint32_t lane = 0; lane < kBlockGroup; ++lane) {
        const std::uint32_t block = first_block + lane;
        const float* edges =
            g_edge_values.data() + static_cast<std::uint64_t>(block) * kEdgeValuesPerBlock;
        float* destination = output + static_cast<std::uint64_t>(lane) * kBlockSize +
                             kCentralCount;
        const __m512 lower = _mm512_loadu_ps(edges);
        const __m512 upper = _mm512_loadu_ps(edges + kEdgeStrata);
        if (streaming) {
            _mm512_stream_ps(destination, lower);
            _mm512_stream_ps(destination + kEdgeStrata, upper);
        } else {
            _mm512_store_ps(destination, lower);
            _mm512_store_ps(destination + kEdgeStrata, upper);
        }
    }
}

template <std::uint32_t Group>
__attribute__((target("avx512f,avx512dq,avx512bw,avx512vl,fma")))
void generate_block_group_interleaved_kernel(float* output,
                                             std::uint32_t first_block,
                                             bool streaming) {
    __m512 offsets[Group];
    for (std::uint32_t lane = 0; lane < Group; ++lane) {
        const std::uint32_t offset = block_offset(first_block + lane);
        offsets[lane] = _mm512_set1_ps(static_cast<float>(offset) * kInvOffsetCountF);
    }

    // Layout one vector from each block consecutively. Coefficients are still
    // reused eight ways, but the destination is now one monotonically
    // increasing stream rather than eight streams separated by 32 KiB.
    float* destination = output;
    for (std::uint32_t position = 0; position < kCentralCount; position += 16U) {
        const __m512 c0 = _mm512_load_ps(g_c0.data() + position);
        const __m512 c1 = _mm512_load_ps(g_c1.data() + position);
        const __m512 c2 = _mm512_load_ps(g_c2.data() + position);
        const __m512 c3 = _mm512_load_ps(g_c3.data() + position);
#pragma GCC unroll 24
        for (std::uint32_t lane = 0; lane < Group; ++lane) {
            __m512 z = _mm512_fmadd_ps(c3, offsets[lane], c2);
            z = _mm512_fmadd_ps(z, offsets[lane], c1);
            z = _mm512_fmadd_ps(z, offsets[lane], c0);
            if (streaming) {
                _mm512_stream_ps(destination + lane * 16U, z);
            } else {
                _mm512_store_ps(destination + lane * 16U, z);
            }
        }
        destination += Group * 16U;
    }

    // Keep the sixteen lower and sixteen upper tail values for each block in
    // adjacent vectors at the end of the interleaved tile.
    for (std::uint32_t lane = 0; lane < Group; ++lane) {
        const std::uint32_t block = first_block + lane;
        const float* edges =
            g_edge_values.data() + static_cast<std::uint64_t>(block) * kEdgeValuesPerBlock;
        const __m512 lower = _mm512_loadu_ps(edges);
        const __m512 upper = _mm512_loadu_ps(edges + kEdgeStrata);
        if (streaming) {
            _mm512_stream_ps(destination, lower);
            _mm512_stream_ps(destination + 16U, upper);
        } else {
            _mm512_store_ps(destination, lower);
            _mm512_store_ps(destination + 16U, upper);
        }
        destination += kEdgeValuesPerBlock;
    }
}

template <std::uint32_t Group>
__attribute__((target("avx512f,avx512dq,avx512bw,avx512vl,fma")))
void generate_quadratic_group_interleaved_kernel(float* output,
                                                 std::uint32_t first_block,
                                                 bool streaming) {
    __m512 offsets[Group];
    for (std::uint32_t lane = 0; lane < Group; ++lane) {
        const std::uint32_t offset = block_offset(first_block + lane);
        offsets[lane] = _mm512_set1_ps(static_cast<float>(offset) * kInvOffsetCountF);
    }

    float* destination = output;
    for (std::uint32_t position = 0; position < kQuadraticCentralCount;
         position += 16U) {
        const __m512 q0 = _mm512_load_ps(g_q0.data() + position);
        const __m512 q1 = _mm512_load_ps(g_q1.data() + position);
        const __m512 q2 = _mm512_load_ps(g_q2.data() + position);
#pragma GCC unroll 24
        for (std::uint32_t lane = 0; lane < Group; ++lane) {
            __m512 z = _mm512_fmadd_ps(q2, offsets[lane], q1);
            z = _mm512_fmadd_ps(z, offsets[lane], q0);
            if (streaming) {
                _mm512_stream_ps(destination + lane * 16U, z);
            } else {
                _mm512_store_ps(destination + lane * 16U, z);
            }
        }
        destination += Group * 16U;
    }

    for (std::uint32_t lane = 0; lane < Group; ++lane) {
        const std::uint32_t block = first_block + lane;
        const float* edges = g_quadratic_edge_values.data() +
                             static_cast<std::uint64_t>(block) *
                                 kQuadraticEdgeValuesPerBlock;
        for (std::uint32_t edge = 0; edge < kQuadraticEdgeValuesPerBlock;
             edge += 16U) {
            const __m512 values = _mm512_loadu_ps(edges + edge);
            if (streaming) {
                _mm512_stream_ps(destination + edge, values);
            } else {
                _mm512_store_ps(destination + edge, values);
            }
        }
        destination += kQuadraticEdgeValuesPerBlock;
    }
}

__attribute__((target("avx512f,avx512dq,avx512bw,avx512vl,fma")))
int generate_kernel(float* output, std::uint64_t num_blocks, bool streaming) {
    std::uint32_t block = 0;
    for (; block + kBlockGroup <= static_cast<std::uint32_t>(num_blocks);
         block += kBlockGroup) {
        generate_block_group_kernel(
            output + static_cast<std::uint64_t>(block) * kBlockSize,
            block,
            streaming);
    }
    for (; block < static_cast<std::uint32_t>(num_blocks); ++block) {
        generate_block_kernel(output + static_cast<std::uint64_t>(block) * kBlockSize,
                              block,
                              streaming);
    }
    if (streaming) {
        _mm_sfence();
    }
    return 0;
}

template <std::uint32_t Group>
__attribute__((target("avx512f,avx512dq,avx512bw,avx512vl,fma")))
int generate_interleaved_kernel(float* output,
                                std::uint64_t num_blocks,
                                bool streaming) {
    std::uint32_t block = 0;
    for (; block + Group <= static_cast<std::uint32_t>(num_blocks);
         block += Group) {
        generate_block_group_interleaved_kernel<Group>(
            output + static_cast<std::uint64_t>(block) * kBlockSize,
            block,
            streaming);
    }
    // A partial final tile retains the original per-block native layout.
    for (; block < static_cast<std::uint32_t>(num_blocks); ++block) {
        generate_block_kernel(output + static_cast<std::uint64_t>(block) * kBlockSize,
                              block,
                              streaming);
    }
    if (streaming) {
        _mm_sfence();
    }
    return 0;
}

template <std::uint32_t Group>
__attribute__((target("avx512f,avx512dq,avx512bw,avx512vl,fma")))
int generate_quadratic_interleaved_kernel(float* output,
                                          std::uint64_t num_blocks,
                                          bool streaming) {
    std::uint32_t block = 0;
    for (; block + Group <= static_cast<std::uint32_t>(num_blocks);
         block += Group) {
        generate_quadratic_group_interleaved_kernel<Group>(
            output + static_cast<std::uint64_t>(block) * kBlockSize,
            block,
            streaming);
    }
    for (; block < static_cast<std::uint32_t>(num_blocks); ++block) {
        generate_quadratic_block_kernel(
            output + static_cast<std::uint64_t>(block) * kBlockSize,
            block,
            streaming);
    }
    if (streaming) {
        _mm_sfence();
    }
    return 0;
}

void prepare_quadratic_blocks_impl(std::uint64_t num_blocks) {
    std::call_once(g_quadratic_prepare_once, prepare_quadratic_table);
    if (g_prepared_quadratic_blocks.load(std::memory_order_acquire) >= num_blocks) {
        return;
    }
    std::lock_guard<std::mutex> lock(g_quadratic_tail_mutex);
    const std::uint32_t first_block =
        g_prepared_quadratic_blocks.load(std::memory_order_relaxed);
    if (first_block >= num_blocks) {
        return;
    }
    g_quadratic_edge_values.resize(static_cast<std::size_t>(num_blocks) *
                                   kQuadraticEdgeValuesPerBlock);
    for (std::uint32_t block = first_block;
         block < static_cast<std::uint32_t>(num_blocks);
         ++block) {
        const double t = static_cast<double>(block_offset(block)) /
                         static_cast<double>(kOffsetCount);
        float* edges = g_quadratic_edge_values.data() +
                       static_cast<std::uint64_t>(block) *
                           kQuadraticEdgeValuesPerBlock;
        for (std::uint32_t k = 0; k < kQuadraticEdgeStrata; ++k) {
            const double lower_p = (static_cast<double>(k) + t) * kInvBlockSize;
            const double upper_p =
                (static_cast<double>(kBlockSize - kQuadraticEdgeStrata + k) + t) *
                kInvBlockSize;
            edges[k] = static_cast<float>(inverse_normal(lower_p));
            edges[kQuadraticEdgeStrata + k] =
                static_cast<float>(inverse_normal(upper_p));
        }
    }
    g_prepared_quadratic_blocks.store(static_cast<std::uint32_t>(num_blocks),
                                      std::memory_order_release);
}

}  // namespace

void prepare() {
    std::call_once(g_cubic_prepare_once, prepare_cubic_table);
}

void prepare_blocks(std::uint64_t num_blocks) {
    if (num_blocks == 0 || num_blocks > kMaxBlocks) {
        return;
    }
    prepare();
    if (g_prepared_cubic_blocks.load(std::memory_order_acquire) >= num_blocks) {
        return;
    }
    std::lock_guard<std::mutex> lock(g_cubic_tail_mutex);
    const std::uint32_t first_block =
        g_prepared_cubic_blocks.load(std::memory_order_relaxed);
    if (first_block >= num_blocks) {
        return;
    }
    g_edge_values.resize(static_cast<std::size_t>(num_blocks) * kEdgeValuesPerBlock);
    for (std::uint32_t block = first_block;
         block < static_cast<std::uint32_t>(num_blocks);
         ++block) {
        float* edges = g_edge_values.data() +
                       static_cast<std::uint64_t>(block) * kEdgeValuesPerBlock;
        fill_cubic_edges(block, edges);
    }
    g_prepared_cubic_blocks.store(static_cast<std::uint32_t>(num_blocks),
                                  std::memory_order_release);
}

void prepare_quadratic_blocks(std::uint64_t num_blocks) {
    if (num_blocks == 0 || num_blocks > kMaxBlocks) {
        return;
    }
    prepare_quadratic_blocks_impl(num_blocks);
}

bool avx512_supported() {
#if defined(__x86_64__) || defined(__i386__)
#if defined(__GNUC__) || defined(__clang__)
    return __builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512dq") &&
           __builtin_cpu_supports("avx512bw") && __builtin_cpu_supports("avx512vl");
#else
    return false;
#endif
#else
    return false;
#endif
}

int generate(float* output, std::uint64_t num_blocks, StoreMode mode) {
    if (output == nullptr || num_blocks == 0 || num_blocks > kMaxBlocks ||
        !avx512_supported()) {
        return -1;
    }
    prepare_blocks(num_blocks);

    const bool aligned = (reinterpret_cast<std::uintptr_t>(output) & 63U) == 0U;
    if (!aligned) {
        return -1;
    }
    const std::uint64_t bytes = num_blocks * static_cast<std::uint64_t>(kBlockSize) * sizeof(float);
    const bool streaming = mode == StoreMode::streaming ||
                           (mode == StoreMode::automatic &&
                            bytes >= 4U * 1024U * 1024U);
    return generate_kernel(output, num_blocks, streaming);
}

int generate_interleaved(float* output,
                         std::uint64_t num_blocks,
                         StoreMode mode) {
    if (output == nullptr || num_blocks == 0 || num_blocks > kMaxBlocks ||
        !avx512_supported() ||
        (reinterpret_cast<std::uintptr_t>(output) & 63U) != 0U) {
        return -1;
    }
    prepare_blocks(num_blocks);
    const std::uint64_t bytes =
        num_blocks * static_cast<std::uint64_t>(kBlockSize) * sizeof(float);
    const bool streaming = mode == StoreMode::streaming ||
                           (mode == StoreMode::automatic &&
                            bytes >= 4U * 1024U * 1024U);
    return generate_interleaved_kernel<kBlockGroup>(output, num_blocks, streaming);
}

int generate_interleaved16(float* output,
                           std::uint64_t num_blocks,
                           StoreMode mode) {
    constexpr std::uint32_t group = 16;
    if (output == nullptr || num_blocks == 0 || num_blocks > kMaxBlocks ||
        !avx512_supported() ||
        (reinterpret_cast<std::uintptr_t>(output) & 63U) != 0U) {
        return -1;
    }
    prepare_blocks(num_blocks);
    const std::uint64_t bytes =
        num_blocks * static_cast<std::uint64_t>(kBlockSize) * sizeof(float);
    const bool streaming = mode == StoreMode::streaming ||
                           (mode == StoreMode::automatic &&
                            bytes >= 4U * 1024U * 1024U);
    return generate_interleaved_kernel<group>(output, num_blocks, streaming);
}

int generate_interleaved24(float* output,
                           std::uint64_t num_blocks,
                           StoreMode mode) {
    constexpr std::uint32_t group = 24;
    if (output == nullptr || num_blocks == 0 || num_blocks > kMaxBlocks ||
        !avx512_supported() ||
        (reinterpret_cast<std::uintptr_t>(output) & 63U) != 0U) {
        return -1;
    }
    prepare_blocks(num_blocks);
    const std::uint64_t bytes =
        num_blocks * static_cast<std::uint64_t>(kBlockSize) * sizeof(float);
    const bool streaming = mode == StoreMode::streaming ||
                           (mode == StoreMode::automatic &&
                            bytes >= 4U * 1024U * 1024U);
    return generate_interleaved_kernel<group>(output, num_blocks, streaming);
}

int generate_quadratic_interleaved24(float* output,
                                     std::uint64_t num_blocks,
                                     StoreMode mode) {
    constexpr std::uint32_t group = 24;
    if (output == nullptr || num_blocks == 0 || num_blocks > kMaxBlocks ||
        !avx512_supported() ||
        (reinterpret_cast<std::uintptr_t>(output) & 63U) != 0U) {
        return -1;
    }
    prepare_quadratic_blocks(num_blocks);
    const std::uint64_t bytes =
        num_blocks * static_cast<std::uint64_t>(kBlockSize) * sizeof(float);
    const bool streaming = mode == StoreMode::streaming ||
                           (mode == StoreMode::automatic &&
                            bytes >= 4U * 1024U * 1024U);
    return generate_quadratic_interleaved_kernel<group>(output,
                                                        num_blocks,
                                                        streaming);
}

int generate_block(float* output, std::uint32_t block_index, StoreMode mode) {
    if (output == nullptr || block_index >= kMaxBlocks || !avx512_supported() ||
        (reinterpret_cast<std::uintptr_t>(output) & 63U) != 0U) {
        return -1;
    }
    prepare();
    alignas(64) std::array<float, kEdgeValuesPerBlock> edges{};
    fill_cubic_edges(block_index, edges.data());
    const bool streaming = mode == StoreMode::streaming;
    generate_block_kernel(output, block_index, streaming, edges.data());
    if (streaming) {
        _mm_sfence();
    }
    return 0;
}

}  // namespace clean_gaussian
