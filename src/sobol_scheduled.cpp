#include "sobol_scheduled.hpp"

#include <bit>
#include <climits>
#include <cstdint>
#include <immintrin.h>
#include <stdexcept>

namespace scheduled_sobol {
namespace {

constexpr float pow_2_31_inv = 1.0f / 2147483648.0f;
constexpr double pow_2_32_inv = 1.0 / 4294967296.0;

template <bool Streaming>
inline void store_ps(float *output, __m256 value)
{
    if constexpr (Streaming)
        _mm256_stream_ps(output, value);
    else
        _mm256_storeu_ps(output, value);
}

template <bool Streaming>
inline void emit_ps(__m256i base, const uint32_t *mask, float *output)
{
    const __m256i integer =
        _mm256_xor_si256(base, _mm256_load_si256(
                                   reinterpret_cast<const __m256i *>(mask)));
    const __m256 value = _mm256_mul_ps(
        _mm256_cvtepi32_ps(_mm256_srli_epi32(integer, 1)),
        _mm256_set1_ps(pow_2_31_inv));
    store_ps<Streaming>(output, value);
}

inline __m256d u32x4_to_unit_pd(__m128i input)
{
    const __m256i magic_integer =
        _mm256_set1_epi64x(INT64_C(0x4330000000000000));
    const __m256d magic_double = _mm256_set1_pd(4503599627370496.0);
    const __m256i bits =
        _mm256_or_si256(_mm256_cvtepu32_epi64(input), magic_integer);
    return _mm256_mul_pd(
        _mm256_sub_pd(_mm256_castsi256_pd(bits), magic_double),
        _mm256_set1_pd(pow_2_32_inv));
}

template <bool Streaming>
inline void store_pd(double *output, __m256d value)
{
    if constexpr (Streaming)
        _mm256_stream_pd(output, value);
    else
        _mm256_storeu_pd(output, value);
}

template <bool Streaming>
inline void emit_pd(__m256i base, const uint32_t *mask, double *output)
{
    const __m256i integer =
        _mm256_xor_si256(base, _mm256_load_si256(
                                   reinterpret_cast<const __m256i *>(mask)));
    store_pd<Streaming>(output,
                        u32x4_to_unit_pd(_mm256_castsi256_si128(integer)));
    store_pd<Streaming>(output + 4,
                        u32x4_to_unit_pd(_mm256_extracti128_si256(integer, 1)));
}

} // namespace

std::array<uint32_t, 32> first_coordinate_directions()
{
    std::array<uint32_t, 32> directions{};
    for (uint32_t i = 0; i < directions.size(); ++i)
        directions[i] = UINT32_C(1) << (31u - i);
    return directions;
}

std::array<uint32_t, 32> make_directions(const direction_spec &spec)
{
    if (spec.degree == 0 || spec.degree > 31 ||
        spec.initial.size() != spec.degree)
        throw std::invalid_argument("invalid Sobol direction specification");

    const uint32_t encoded_polynomial =
        1u | (spec.coefficient << 1u) | (1u << spec.degree);
    std::array<uint32_t, 32> m{};
    for (uint32_t i = 0; i < spec.degree; ++i)
        m[i] = spec.initial[i];

    for (uint32_t i = spec.degree; i < m.size(); ++i) {
        uint32_t value = m[i - spec.degree] ^
                         (m[i - spec.degree] << spec.degree);
        for (uint32_t k = 1; k < spec.degree; ++k) {
            const uint32_t coefficient =
                (encoded_polynomial >> (spec.degree - k)) & 1u;
            if (coefficient != 0)
                value ^= m[i - k] << k;
        }
        m[i] = value;
    }

    std::array<uint32_t, 32> directions{};
    for (uint32_t i = 0; i < directions.size(); ++i)
        directions[i] = m[i] << (31u - i);
    return directions;
}

generator::generator(const std::array<uint32_t, 32> &directions)
    : directions_(directions)
{
    // For every 2^8-aligned block, increments 1..255 have the same ctz
    // pattern. Precompute x_1..x_255 relative to an all-zero block base; any
    // real block is then just broadcast(base) XOR schedule. Increment 256 is
    // the sole block-dependent boundary and is patched into the final lane.
    uint32_t value = 0;
    for (uint32_t r = 1; r < block_size; ++r) {
        value ^= directions_[std::countr_zero(r)];
        schedule_[r - 1u] = value;
    }
    // The final lane is the next block's base and is patched at runtime.
    schedule_[block_size - 1u] = 0;
}

void generator::advance()
{
    ++index_;
    state_ ^= directions_[std::countr_zero(static_cast<uint32_t>(index_))];
}

template <bool Streaming>
void generator::generate_blocks(float *&output, uint64_t &count)
{
    float *out = output;
    uint64_t remaining = count;
    while (remaining >= block_size &&
           index_ <= UINT32_MAX - block_size) {
        const uint32_t block_number = static_cast<uint32_t>(index_ >> block_bits);
        // x_(q+1)B = x_qB XOR x_(B-1) XOR V[ctz((q+1)B)].
        const uint32_t boundary_direction =
            block_bits + std::countr_zero(block_number + 1u);
        const uint32_t next_state =
            state_ ^ schedule_[block_size - 2u] ^
            directions_[boundary_direction];
        const __m256i base = _mm256_set1_epi32(static_cast<int>(state_));

        uint32_t offset = 0;
        for (; offset + 32u <= block_size - 8u; offset += 32u) {
            emit_ps<Streaming>(base, schedule_.data() + offset,
                               out + offset);
            emit_ps<Streaming>(base, schedule_.data() + offset + 8u,
                               out + offset + 8u);
            emit_ps<Streaming>(base, schedule_.data() + offset + 16u,
                               out + offset + 16u);
            emit_ps<Streaming>(base, schedule_.data() + offset + 24u,
                               out + offset + 24u);
        }
        for (; offset < block_size - 8u; offset += 8u)
            emit_ps<Streaming>(base, schedule_.data() + offset,
                               out + offset);

        __m256i last = _mm256_xor_si256(
            base, _mm256_load_si256(reinterpret_cast<const __m256i *>(
                      schedule_.data() + block_size - 8u)));
        last = _mm256_blend_epi32(
            last, _mm256_set1_epi32(static_cast<int>(next_state)), 0x80);
        const __m256 last_value = _mm256_mul_ps(
            _mm256_cvtepi32_ps(_mm256_srli_epi32(last, 1)),
            _mm256_set1_ps(pow_2_31_inv));
        store_ps<Streaming>(out + block_size - 8u, last_value);

        state_ = next_state;
        index_ += block_size;
        out += block_size;
        remaining -= block_size;
    }
    output = out;
    count = remaining;
    if constexpr (Streaming)
        _mm_sfence();
}

template <bool Streaming>
void generator::generate_blocks(double *&output, uint64_t &count)
{
    double *out = output;
    uint64_t remaining = count;
    while (remaining >= block_size &&
           index_ <= UINT32_MAX - block_size) {
        const uint32_t block_number = static_cast<uint32_t>(index_ >> block_bits);
        // x_(q+1)B = x_qB XOR x_(B-1) XOR V[ctz((q+1)B)].
        const uint32_t boundary_direction =
            block_bits + std::countr_zero(block_number + 1u);
        const uint32_t next_state =
            state_ ^ schedule_[block_size - 2u] ^
            directions_[boundary_direction];
        const __m256i base = _mm256_set1_epi32(static_cast<int>(state_));

        uint32_t offset = 0;
        for (; offset + 32u <= block_size - 8u; offset += 32u) {
            emit_pd<Streaming>(base, schedule_.data() + offset,
                               out + offset);
            emit_pd<Streaming>(base, schedule_.data() + offset + 8u,
                               out + offset + 8u);
            emit_pd<Streaming>(base, schedule_.data() + offset + 16u,
                               out + offset + 16u);
            emit_pd<Streaming>(base, schedule_.data() + offset + 24u,
                               out + offset + 24u);
        }
        for (; offset < block_size - 8u; offset += 8u)
            emit_pd<Streaming>(base, schedule_.data() + offset,
                               out + offset);

        __m256i last = _mm256_xor_si256(
            base, _mm256_load_si256(reinterpret_cast<const __m256i *>(
                      schedule_.data() + block_size - 8u)));
        last = _mm256_blend_epi32(
            last, _mm256_set1_epi32(static_cast<int>(next_state)), 0x80);
        store_pd<Streaming>(
            out + block_size - 8u,
            u32x4_to_unit_pd(_mm256_castsi256_si128(last)));
        store_pd<Streaming>(
            out + block_size - 4u,
            u32x4_to_unit_pd(_mm256_extracti128_si256(last, 1)));

        state_ = next_state;
        index_ += block_size;
        out += block_size;
        remaining -= block_size;
    }
    output = out;
    count = remaining;
    if constexpr (Streaming)
        _mm_sfence();
}

bool generator::generate(float *output, uint64_t count)
{
    if (count > UINT32_MAX - index_)
        return false;

    while (count != 0 && (index_ & (block_size - 1u)) != 0) {
        advance();
        *output++ = static_cast<float>(state_ >> 1) * pow_2_31_inv;
        --count;
    }

    const bool streaming =
        (reinterpret_cast<uintptr_t>(output) & 31u) == 0 &&
        count * sizeof(float) >= UINT64_C(65536);
    if (streaming)
        generate_blocks<true>(output, count);
    else
        generate_blocks<false>(output, count);

    while (count != 0) {
        advance();
        *output++ = static_cast<float>(state_ >> 1) * pow_2_31_inv;
        --count;
    }
    return true;
}

bool generator::generate(double *output, uint64_t count)
{
    if (count > UINT32_MAX - index_)
        return false;

    while (count != 0 && (index_ & (block_size - 1u)) != 0) {
        advance();
        *output++ = static_cast<double>(state_) * pow_2_32_inv;
        --count;
    }

    const bool streaming =
        (reinterpret_cast<uintptr_t>(output) & 31u) == 0 &&
        count * sizeof(double) >= UINT64_C(65536);
    if (streaming)
        generate_blocks<true>(output, count);
    else
        generate_blocks<false>(output, count);

    while (count != 0) {
        advance();
        *output++ = static_cast<double>(state_) * pow_2_32_inv;
        --count;
    }
    return true;
}

template void generator::generate_blocks<false>(float *&, uint64_t &);
template void generator::generate_blocks<true>(float *&, uint64_t &);
template void generator::generate_blocks<false>(double *&, uint64_t &);
template void generator::generate_blocks<true>(double *&, uint64_t &);

} // namespace scheduled_sobol
