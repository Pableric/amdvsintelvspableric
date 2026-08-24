#include "clean_gaussian_avx512.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <limits>
#include <set>
#include <stdexcept>

namespace {

constexpr std::uint32_t kOffsetCount = 1U << 19;
constexpr std::uint32_t kEdgeStrata = 16;
constexpr std::uint32_t kCentralCount =
    clean_gaussian::kBlockSize - 2U * kEdgeStrata;
constexpr std::uint32_t kQuadraticEdgeStrata = 32;
constexpr std::uint32_t kQuadraticCentralCount =
    clean_gaussian::kBlockSize - 2U * kQuadraticEdgeStrata;

std::uint32_t reverse_bits32(std::uint32_t x) {
    x = ((x & 0x55555555U) << 1U) | ((x >> 1U) & 0x55555555U);
    x = ((x & 0x33333333U) << 2U) | ((x >> 2U) & 0x33333333U);
    x = ((x & 0x0f0f0f0fU) << 4U) | ((x >> 4U) & 0x0f0f0f0fU);
    x = ((x & 0x00ff00ffU) << 8U) | ((x >> 8U) & 0x00ff00ffU);
    return (x << 16U) | (x >> 16U);
}

std::uint32_t block_offset(std::uint32_t block) {
    return reverse_bits32(block ^ (block >> 1U)) >> 13U;
}

double reference_quantile(double p) {
    if (p <= 0.0) {
        return -std::numeric_limits<double>::infinity();
    }
    if (p >= 1.0) {
        return std::numeric_limits<double>::infinity();
    }
    constexpr double inv_sqrt_2 = 0.707106781186547524400844362104849039;
    double low = -9.0;
    double high = 9.0;
    for (int iteration = 0; iteration < 80; ++iteration) {
        const double middle = 0.5 * (low + high);
        const double cdf = 0.5 * std::erfc(-middle * inv_sqrt_2);
        if (cdf < p) {
            low = middle;
        } else {
            high = middle;
        }
    }
    return 0.5 * (low + high);
}

std::uint32_t ordered_float_bits(float value) {
    std::uint32_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    return (bits & 0x80000000U) != 0U ? ~bits : bits | 0x80000000U;
}

std::uint32_t ulp_distance(float left, float right) {
    const std::uint32_t a = ordered_float_bits(left);
    const std::uint32_t b = ordered_float_bits(right);
    return a > b ? a - b : b - a;
}

std::uint64_t hash_block(const float* values) {
    std::uint64_t hash = 1469598103934665603ULL;
    for (std::uint32_t i = 0; i < clean_gaussian::kBlockSize; ++i) {
        std::uint32_t bits = 0;
        std::memcpy(&bits, values + i, sizeof(bits));
        hash ^= bits;
        hash *= 1099511628211ULL;
    }
    return hash;
}

}  // namespace

int main() {
    try {
        if (!clean_gaussian::avx512_supported()) {
            std::cout << "clean_gaussian_correctness=skipped reason=avx512_unavailable\n";
            return 77;
        }

        void* cached_raw = nullptr;
        void* streaming_raw = nullptr;
        void* batch_cached_raw = nullptr;
        void* batch_streaming_raw = nullptr;
        void* interleaved_cached_raw = nullptr;
        void* interleaved_streaming_raw = nullptr;
        void* native16_raw = nullptr;
        void* interleaved16_cached_raw = nullptr;
        void* interleaved16_streaming_raw = nullptr;
        void* native24_raw = nullptr;
        void* interleaved24_cached_raw = nullptr;
        void* interleaved24_streaming_raw = nullptr;
        void* quadratic24_cached_raw = nullptr;
        void* quadratic24_streaming_raw = nullptr;
        const std::size_t bytes = clean_gaussian::kBlockSize * sizeof(float);
        if (posix_memalign(&cached_raw, 64, bytes) != 0 ||
            posix_memalign(&streaming_raw, 64, bytes) != 0 ||
            posix_memalign(&batch_cached_raw, 64, 8U * bytes) != 0 ||
            posix_memalign(&batch_streaming_raw, 64, 8U * bytes) != 0 ||
            posix_memalign(&interleaved_cached_raw, 64, 8U * bytes) != 0 ||
            posix_memalign(&interleaved_streaming_raw, 64, 8U * bytes) != 0 ||
            posix_memalign(&native16_raw, 64, 16U * bytes) != 0 ||
            posix_memalign(&interleaved16_cached_raw, 64, 16U * bytes) != 0 ||
            posix_memalign(&interleaved16_streaming_raw, 64, 16U * bytes) != 0 ||
            posix_memalign(&native24_raw, 64, 24U * bytes) != 0 ||
            posix_memalign(&interleaved24_cached_raw, 64, 24U * bytes) != 0 ||
            posix_memalign(&interleaved24_streaming_raw, 64, 24U * bytes) != 0 ||
            posix_memalign(&quadratic24_cached_raw, 64, 25U * bytes) != 0 ||
            posix_memalign(&quadratic24_streaming_raw, 64, 25U * bytes) != 0) {
            throw std::runtime_error("posix_memalign failed");
        }
        auto* cached = static_cast<float*>(cached_raw);
        auto* streaming = static_cast<float*>(streaming_raw);
        auto* batch_cached = static_cast<float*>(batch_cached_raw);
        auto* batch_streaming = static_cast<float*>(batch_streaming_raw);
        auto* interleaved_cached = static_cast<float*>(interleaved_cached_raw);
        auto* interleaved_streaming = static_cast<float*>(interleaved_streaming_raw);
        auto* native16 = static_cast<float*>(native16_raw);
        auto* interleaved16_cached = static_cast<float*>(interleaved16_cached_raw);
        auto* interleaved16_streaming = static_cast<float*>(interleaved16_streaming_raw);
        auto* native24 = static_cast<float*>(native24_raw);
        auto* interleaved24_cached = static_cast<float*>(interleaved24_cached_raw);
        auto* interleaved24_streaming = static_cast<float*>(interleaved24_streaming_raw);
        auto* quadratic24_cached = static_cast<float*>(quadratic24_cached_raw);
        auto* quadratic24_streaming = static_cast<float*>(quadratic24_streaming_raw);

        if (clean_gaussian::generate(
                batch_cached, 8U, clean_gaussian::StoreMode::cached) != 0 ||
            clean_gaussian::generate(
                batch_streaming, 8U, clean_gaussian::StoreMode::streaming) != 0 ||
            std::memcmp(batch_cached, batch_streaming, 8U * bytes) != 0) {
            throw std::runtime_error("eight-block cached/streaming generation mismatch");
        }
        if (clean_gaussian::generate_interleaved(
                interleaved_cached, 8U, clean_gaussian::StoreMode::cached) != 0 ||
            clean_gaussian::generate_interleaved(
                interleaved_streaming, 8U, clean_gaussian::StoreMode::streaming) != 0 ||
            std::memcmp(interleaved_cached, interleaved_streaming, 8U * bytes) != 0) {
            throw std::runtime_error("interleaved cached/streaming generation mismatch");
        }
        for (std::uint32_t position = 0; position < kCentralCount; position += 16U) {
            for (std::uint32_t block = 0; block < 8U; ++block) {
                const float* native = batch_cached +
                                      static_cast<std::uint64_t>(block) *
                                          clean_gaussian::kBlockSize +
                                      position;
                const float* interleaved = interleaved_cached +
                                           (static_cast<std::uint64_t>(position / 16U) * 8U +
                                            block) *
                                               16U;
                if (std::memcmp(native, interleaved, 16U * sizeof(float)) != 0) {
                    throw std::runtime_error("interleaved central permutation mismatch");
                }
            }
        }
        for (std::uint32_t block = 0; block < 8U; ++block) {
            const float* native = batch_cached +
                                  static_cast<std::uint64_t>(block) *
                                      clean_gaussian::kBlockSize +
                                  kCentralCount;
            const float* interleaved = interleaved_cached +
                                       static_cast<std::uint64_t>(kCentralCount) * 8U +
                                       block * 2U * kEdgeStrata;
            if (std::memcmp(native, interleaved, 2U * kEdgeStrata * sizeof(float)) != 0) {
                throw std::runtime_error("interleaved tail permutation mismatch");
            }
        }

        if (clean_gaussian::generate(
                native16, 16U, clean_gaussian::StoreMode::cached) != 0 ||
            clean_gaussian::generate_interleaved16(
                interleaved16_cached, 16U, clean_gaussian::StoreMode::cached) != 0 ||
            clean_gaussian::generate_interleaved16(
                interleaved16_streaming, 16U, clean_gaussian::StoreMode::streaming) != 0 ||
            std::memcmp(interleaved16_cached,
                        interleaved16_streaming,
                        16U * bytes) != 0) {
            throw std::runtime_error("interleaved16 cached/streaming generation mismatch");
        }
        for (std::uint32_t position = 0; position < kCentralCount; position += 16U) {
            for (std::uint32_t block = 0; block < 16U; ++block) {
                const float* native = native16 +
                                      static_cast<std::uint64_t>(block) *
                                          clean_gaussian::kBlockSize +
                                      position;
                const float* interleaved = interleaved16_cached +
                                           (static_cast<std::uint64_t>(position / 16U) * 16U +
                                            block) *
                                               16U;
                if (std::memcmp(native, interleaved, 16U * sizeof(float)) != 0) {
                    throw std::runtime_error("interleaved16 central permutation mismatch");
                }
            }
        }
        for (std::uint32_t block = 0; block < 16U; ++block) {
            const float* native = native16 +
                                  static_cast<std::uint64_t>(block) *
                                      clean_gaussian::kBlockSize +
                                  kCentralCount;
            const float* interleaved = interleaved16_cached +
                                       static_cast<std::uint64_t>(kCentralCount) * 16U +
                                       block * 2U * kEdgeStrata;
            if (std::memcmp(native, interleaved, 2U * kEdgeStrata * sizeof(float)) != 0) {
                throw std::runtime_error("interleaved16 tail permutation mismatch");
            }
        }

        if (clean_gaussian::generate(
                native24, 24U, clean_gaussian::StoreMode::cached) != 0 ||
            clean_gaussian::generate_interleaved24(
                interleaved24_cached, 24U, clean_gaussian::StoreMode::cached) != 0 ||
            clean_gaussian::generate_interleaved24(
                interleaved24_streaming, 24U, clean_gaussian::StoreMode::streaming) != 0 ||
            std::memcmp(interleaved24_cached,
                        interleaved24_streaming,
                        24U * bytes) != 0) {
            throw std::runtime_error("interleaved24 cached/streaming generation mismatch");
        }
        for (std::uint32_t position = 0; position < kCentralCount; position += 16U) {
            for (std::uint32_t block = 0; block < 24U; ++block) {
                const float* native = native24 +
                                      static_cast<std::uint64_t>(block) *
                                          clean_gaussian::kBlockSize +
                                      position;
                const float* interleaved = interleaved24_cached +
                                           (static_cast<std::uint64_t>(position / 16U) * 24U +
                                            block) *
                                               16U;
                if (std::memcmp(native, interleaved, 16U * sizeof(float)) != 0) {
                    throw std::runtime_error("interleaved24 central permutation mismatch");
                }
            }
        }
        for (std::uint32_t block = 0; block < 24U; ++block) {
            const float* native = native24 +
                                  static_cast<std::uint64_t>(block) *
                                      clean_gaussian::kBlockSize +
                                  kCentralCount;
            const float* interleaved = interleaved24_cached +
                                       static_cast<std::uint64_t>(kCentralCount) * 24U +
                                       block * 2U * kEdgeStrata;
            if (std::memcmp(native, interleaved, 2U * kEdgeStrata * sizeof(float)) != 0) {
                throw std::runtime_error("interleaved24 tail permutation mismatch");
            }
        }

        if (clean_gaussian::generate_quadratic_interleaved24(
                quadratic24_cached, 25U, clean_gaussian::StoreMode::cached) != 0 ||
            clean_gaussian::generate_quadratic_interleaved24(
                quadratic24_streaming, 25U, clean_gaussian::StoreMode::streaming) != 0 ||
            std::memcmp(quadratic24_cached,
                        quadratic24_streaming,
                        25U * bytes) != 0) {
            throw std::runtime_error(
                "quadratic interleaved24 cached/streaming generation mismatch");
        }

        std::uint32_t quadratic_maximum_ulp_away_from_zero = 0;
        double quadratic_maximum_absolute_error = 0.0;
        std::uint32_t quadratic_worst_block = 0;
        std::uint32_t quadratic_worst_stratum = 0;
        float quadratic_worst_actual = 0.0f;
        float quadratic_worst_reference = 0.0f;
        std::uint64_t quadratic_checked = 0;
        const std::array<std::uint32_t, 9> quadratic_blocks = {
            0U, 1U, 2U, 3U, 4U, 5U, 6U, 7U, 24U,
        };
        for (const std::uint32_t block : quadratic_blocks) {
            const double t = static_cast<double>(block_offset(block)) /
                             static_cast<double>(kOffsetCount);
            for (std::uint32_t k = 0; k < clean_gaussian::kBlockSize; ++k) {
                std::uint64_t index = 0;
                const bool central = k >= kQuadraticEdgeStrata &&
                                     k < clean_gaussian::kBlockSize -
                                             kQuadraticEdgeStrata;
                if (block == 24U) {
                    index = static_cast<std::uint64_t>(block) *
                            clean_gaussian::kBlockSize;
                    index += central
                                 ? k - kQuadraticEdgeStrata
                                 : kQuadraticCentralCount +
                                       (k < kQuadraticEdgeStrata
                                            ? k
                                            : kQuadraticEdgeStrata + k -
                                                  (clean_gaussian::kBlockSize -
                                                   kQuadraticEdgeStrata));
                } else if (central) {
                    const std::uint32_t position = k - kQuadraticEdgeStrata;
                    index = (static_cast<std::uint64_t>(position / 16U) * 24U +
                             block) *
                                16U +
                            position % 16U;
                } else {
                    index = static_cast<std::uint64_t>(kQuadraticCentralCount) * 24U +
                            static_cast<std::uint64_t>(block) *
                                (2U * kQuadraticEdgeStrata);
                    index += k < kQuadraticEdgeStrata
                                 ? k
                                 : kQuadraticEdgeStrata +
                                       k - (clean_gaussian::kBlockSize -
                                            kQuadraticEdgeStrata);
                }
                const double p = (static_cast<double>(k) + t) /
                                 static_cast<double>(clean_gaussian::kBlockSize);
                const float reference = static_cast<float>(reference_quantile(p));
                const float actual = quadratic24_cached[index];
                if (std::isinf(reference) || std::isinf(actual)) {
                    if (!(std::isinf(reference) && std::isinf(actual) &&
                          std::signbit(reference) == std::signbit(actual))) {
                        throw std::runtime_error("quadratic infinite endpoint mismatch");
                    }
                } else {
                    const std::uint32_t ulp = ulp_distance(actual, reference);
                    if (std::abs(reference) >= 1.0e-4f) {
                        quadratic_maximum_ulp_away_from_zero =
                            std::max(quadratic_maximum_ulp_away_from_zero, ulp);
                    }
                    const double absolute_error =
                        std::abs(static_cast<double>(actual) - reference);
                    if (absolute_error > quadratic_maximum_absolute_error) {
                        quadratic_maximum_absolute_error = absolute_error;
                        quadratic_worst_block = block;
                        quadratic_worst_stratum = k;
                        quadratic_worst_actual = actual;
                        quadratic_worst_reference = reference;
                    }
                }
                ++quadratic_checked;
            }
        }

        const std::array<std::uint32_t, 8> blocks = {
            0U, 1U, 2U, 3U, 5U, 7U, 10U, 31U,
        };
        std::set<std::uint64_t> hashes;
        std::uint32_t maximum_ulp_away_from_zero = 0;
        double maximum_absolute_error = 0.0;
        std::uint32_t worst_block = 0;
        std::uint32_t worst_position = 0;
        float worst_actual = 0.0f;
        float worst_reference = 0.0f;
        std::uint64_t checked = 0;

        for (const std::uint32_t block : blocks) {
            // Verify the decomposition independently from the generator using
            // the ordinary Sobol definition x_n = reverse_bits(gray(n)).
            std::array<bool, clean_gaussian::kBlockSize> seen_strata{};
            const std::uint32_t expected_offset = block_offset(block);
            for (std::uint32_t j = 0; j < clean_gaussian::kBlockSize; ++j) {
                const std::uint32_t n = block * clean_gaussian::kBlockSize + j;
                const std::uint32_t bits = reverse_bits32(n ^ (n >> 1U));
                const std::uint32_t stratum = bits >> 19U;
                const std::uint32_t offset = bits & (kOffsetCount - 1U);
                if (offset != expected_offset || seen_strata[stratum]) {
                    throw std::runtime_error("Sobol block decomposition mismatch");
                }
                seen_strata[stratum] = true;
            }
            if (!std::all_of(seen_strata.begin(), seen_strata.end(),
                             [](bool seen) { return seen; })) {
                throw std::runtime_error("Sobol block does not cover every stratum");
            }

            if (clean_gaussian::generate_block(
                    cached, block, clean_gaussian::StoreMode::cached) != 0 ||
                clean_gaussian::generate_block(
                    streaming, block, clean_gaussian::StoreMode::streaming) != 0) {
                throw std::runtime_error("generation failed");
            }
            if (std::memcmp(cached, streaming, bytes) != 0) {
                throw std::runtime_error("cached and streaming output differ");
            }
            if (block < 8U &&
                std::memcmp(cached,
                            batch_cached + static_cast<std::uint64_t>(block) *
                                               clean_gaussian::kBlockSize,
                            bytes) != 0) {
                throw std::runtime_error("single-block and grouped output differ");
            }
            if (!hashes.insert(hash_block(cached)).second) {
                throw std::runtime_error("duplicate generated block");
            }

            const std::uint32_t offset = expected_offset;
            const double t = static_cast<double>(offset) / static_cast<double>(kOffsetCount);
            for (std::uint32_t position = 0; position < clean_gaussian::kBlockSize; ++position) {
                std::uint32_t k = 0;
                if (position < kCentralCount) {
                    k = position + kEdgeStrata;
                } else if (position < kCentralCount + kEdgeStrata) {
                    k = position - kCentralCount;
                } else {
                    k = clean_gaussian::kBlockSize - kEdgeStrata +
                        position - (kCentralCount + kEdgeStrata);
                }
                const double p = (static_cast<double>(k) + t) /
                                 static_cast<double>(clean_gaussian::kBlockSize);
                const float reference = static_cast<float>(reference_quantile(p));
                const float actual = cached[position];
                if (std::isinf(reference) || std::isinf(actual)) {
                    if (!(std::isinf(reference) && std::isinf(actual) &&
                          std::signbit(reference) == std::signbit(actual))) {
                        throw std::runtime_error("infinite endpoint mismatch");
                    }
                } else {
                    const std::uint32_t ulp = ulp_distance(actual, reference);
                    if (std::abs(reference) >= 1.0e-4f) {
                        maximum_ulp_away_from_zero =
                            std::max(maximum_ulp_away_from_zero, ulp);
                    }
                    const double absolute_error =
                        std::abs(static_cast<double>(actual) - reference);
                    if (absolute_error > maximum_absolute_error) {
                        maximum_absolute_error = absolute_error;
                        worst_block = block;
                        worst_position = position;
                        worst_actual = actual;
                        worst_reference = reference;
                    }
                }
                ++checked;
            }
        }

        std::cout << std::setprecision(10)
                  << "clean_gaussian_correctness=pass"
                  << " blocks=" << blocks.size()
                  << " values_checked=" << checked
                  << " unique_block_hashes=" << hashes.size()
                  << " max_ulp_abs_ge_1e-4=" << maximum_ulp_away_from_zero
                  << " max_abs_error=" << maximum_absolute_error
                  << " worst_block=" << worst_block
                  << " worst_position=" << worst_position
                  << " worst_actual=" << worst_actual
                  << " worst_reference=" << worst_reference
                  << " quadratic_values_checked=" << quadratic_checked
                  << " quadratic_max_ulp_abs_ge_1e-4="
                  << quadratic_maximum_ulp_away_from_zero
                  << " quadratic_max_abs_error=" << quadratic_maximum_absolute_error
                  << " quadratic_worst_block=" << quadratic_worst_block
                  << " quadratic_worst_stratum=" << quadratic_worst_stratum
                  << " quadratic_worst_actual=" << quadratic_worst_actual
                  << " quadratic_worst_reference=" << quadratic_worst_reference << "\n";

        std::free(cached_raw);
        std::free(streaming_raw);
        std::free(batch_cached_raw);
        std::free(batch_streaming_raw);
        std::free(interleaved_cached_raw);
        std::free(interleaved_streaming_raw);
        std::free(native16_raw);
        std::free(interleaved16_cached_raw);
        std::free(interleaved16_streaming_raw);
        std::free(native24_raw);
        std::free(interleaved24_cached_raw);
        std::free(interleaved24_streaming_raw);
        std::free(quadratic24_cached_raw);
        std::free(quadratic24_streaming_raw);
        return maximum_ulp_away_from_zero <= 4U && maximum_absolute_error <= 3.0e-7 &&
                       quadratic_maximum_ulp_away_from_zero <= 4U &&
                       quadratic_maximum_absolute_error <= 3.0e-7
                   ? 0
                   : 1;
    } catch (const std::exception& error) {
        std::cerr << "error: " << error.what() << "\n";
        return 1;
    }
}
