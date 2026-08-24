#include "clean_gaussian_avx512.hpp"

#include <mpfr.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <vector>

namespace {

constexpr std::uint32_t kOffsetCount = 1U << 19;
constexpr std::uint32_t kEdgeStrata = 32;
constexpr std::uint32_t kCentralCount = clean_gaussian::kBlockSize - 2U * kEdgeStrata;
constexpr std::uint32_t kGroup = 24;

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

std::uint32_t block_for_offset(std::uint32_t offset) {
    std::uint32_t gray = reverse_bits32(offset) >> 13U;
    std::uint32_t block = 0;
    for (; gray != 0U; gray >>= 1U) {
        block ^= gray;
    }
    return block;
}

double double_seed(double p) {
    if (p <= 0.0) {
        return -std::numeric_limits<double>::infinity();
    }
    double low = -9.0;
    double high = 9.0;
    constexpr double inv_sqrt_2 = 0.707106781186547524400844362104849039;
    for (int iteration = 0; iteration < 96; ++iteration) {
        const double middle = 0.5 * (low + high);
        if (0.5 * std::erfc(-middle * inv_sqrt_2) < p) {
            low = middle;
        } else {
            high = middle;
        }
    }
    return 0.5 * (low + high);
}

float mpfr_quantile(std::uint32_t stratum, std::uint32_t offset) {
    const std::uint64_t numerator =
        static_cast<std::uint64_t>(stratum) * kOffsetCount + offset;
    if (numerator == 0U) {
        return -std::numeric_limits<float>::infinity();
    }

    constexpr mpfr_prec_t precision = 256;
    mpfr_t p, x, cdf, pdf, temporary, sqrt_two, sqrt_two_pi, correction;
    mpfr_inits2(precision,
                p,
                x,
                cdf,
                pdf,
                temporary,
                sqrt_two,
                sqrt_two_pi,
                correction,
                static_cast<mpfr_ptr>(nullptr));

    mpfr_set_ui(p, numerator, MPFR_RNDN);
    mpfr_div_2ui(p, p, 32U, MPFR_RNDN);
    mpfr_set_d(x, double_seed(std::ldexp(static_cast<double>(numerator), -32)), MPFR_RNDN);

    mpfr_set_ui(sqrt_two, 2U, MPFR_RNDN);
    mpfr_sqrt(sqrt_two, sqrt_two, MPFR_RNDN);
    mpfr_const_pi(sqrt_two_pi, MPFR_RNDN);
    mpfr_mul_ui(sqrt_two_pi, sqrt_two_pi, 2U, MPFR_RNDN);
    mpfr_sqrt(sqrt_two_pi, sqrt_two_pi, MPFR_RNDN);

    for (int iteration = 0; iteration < 8; ++iteration) {
        // cdf = erfc(-x/sqrt(2))/2
        mpfr_neg(temporary, x, MPFR_RNDN);
        mpfr_div(temporary, temporary, sqrt_two, MPFR_RNDN);
        mpfr_erfc(cdf, temporary, MPFR_RNDN);
        mpfr_div_2ui(cdf, cdf, 1U, MPFR_RNDN);

        // pdf = exp(-x*x/2)/sqrt(2*pi)
        mpfr_mul(temporary, x, x, MPFR_RNDN);
        mpfr_neg(temporary, temporary, MPFR_RNDN);
        mpfr_div_2ui(temporary, temporary, 1U, MPFR_RNDN);
        mpfr_exp(pdf, temporary, MPFR_RNDN);
        mpfr_div(pdf, pdf, sqrt_two_pi, MPFR_RNDN);

        mpfr_sub(correction, cdf, p, MPFR_RNDN);
        mpfr_div(correction, correction, pdf, MPFR_RNDN);
        mpfr_sub(x, x, correction, MPFR_RNDN);
    }

    const float result = mpfr_get_flt(x, MPFR_RNDN);
    mpfr_clears(p,
                x,
                cdf,
                pdf,
                temporary,
                sqrt_two,
                sqrt_two_pi,
                correction,
                static_cast<mpfr_ptr>(nullptr));
    return result;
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

std::uint64_t output_index(std::uint32_t block, std::uint32_t stratum) {
    if (stratum >= kEdgeStrata &&
        stratum < clean_gaussian::kBlockSize - kEdgeStrata) {
        const std::uint32_t position = stratum - kEdgeStrata;
        return (static_cast<std::uint64_t>(position / 16U) * kGroup + block) * 16U +
               position % 16U;
    }
    std::uint64_t index = static_cast<std::uint64_t>(kCentralCount) * kGroup +
                          static_cast<std::uint64_t>(block) * 2U * kEdgeStrata;
    return index + (stratum < kEdgeStrata
                        ? stratum
                        : kEdgeStrata + stratum -
                              (clean_gaussian::kBlockSize - kEdgeStrata));
}

std::uint32_t cubic_output_index(std::uint32_t stratum) {
    constexpr std::uint32_t cubic_edge_strata = 16;
    constexpr std::uint32_t cubic_central_count =
        clean_gaussian::kBlockSize - 2U * cubic_edge_strata;
    if (stratum >= cubic_edge_strata &&
        stratum < clean_gaussian::kBlockSize - cubic_edge_strata) {
        return stratum - cubic_edge_strata;
    }
    return cubic_central_count +
           (stratum < cubic_edge_strata
                ? stratum
                : cubic_edge_strata + stratum -
                      (clean_gaussian::kBlockSize - cubic_edge_strata));
}

}  // namespace

int main() {
    if (!clean_gaussian::avx512_supported()) {
        std::cout << "clean_gaussian_mpfr=skipped reason=avx512_unavailable\n";
        return 77;
    }

    void* raw = nullptr;
    const std::size_t bytes = static_cast<std::size_t>(kGroup) *
                              clean_gaussian::kBlockSize * sizeof(float);
    if (posix_memalign(&raw, 64, bytes) != 0) {
        throw std::runtime_error("posix_memalign failed");
    }
    auto* output = static_cast<float*>(raw);
    if (clean_gaussian::generate_quadratic_interleaved24(
            output, kGroup, clean_gaussian::StoreMode::cached) != 0) {
        std::free(raw);
        throw std::runtime_error("quadratic generation failed");
    }

    std::vector<std::uint32_t> strata;
    for (std::uint32_t k = 0; k < 64U; ++k) {
        strata.push_back(k);
        strata.push_back(clean_gaussian::kBlockSize - 1U - k);
    }
    for (std::uint32_t k = 64U; k < clean_gaussian::kBlockSize - 64U; k += 97U) {
        strata.push_back(k);
    }
    strata.insert(strata.end(), {4094U, 4095U, 4096U, 4097U});
    std::sort(strata.begin(), strata.end());
    strata.erase(std::unique(strata.begin(), strata.end()), strata.end());

    std::uint32_t maximum_ulp_away_from_zero = 0;
    double maximum_absolute_error = 0.0;
    std::uint32_t worst_block = 0;
    std::uint32_t worst_stratum = 0;
    float worst_actual = 0.0f;
    float worst_reference = 0.0f;
    std::uint64_t checked = 0;
    for (std::uint32_t block = 0; block < kGroup; ++block) {
        const std::uint32_t offset = block_offset(block);
        for (const std::uint32_t stratum : strata) {
            const float reference = mpfr_quantile(stratum, offset);
            const float actual = output[output_index(block, stratum)];
            if (std::isinf(reference) || std::isinf(actual)) {
                if (!(std::isinf(reference) && std::isinf(actual) &&
                      std::signbit(reference) == std::signbit(actual))) {
                    std::free(raw);
                    throw std::runtime_error("MPFR endpoint mismatch");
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
                    worst_stratum = stratum;
                    worst_actual = actual;
                    worst_reference = reference;
                }
            }
            ++checked;
        }
    }

    const bool quadratic_pass = maximum_ulp_away_from_zero <= 2U &&
                                maximum_absolute_error <= 3.0e-7;
    std::cout << std::setprecision(10)
              << "clean_gaussian_quadratic_mpfr="
              << (quadratic_pass ? "pass" : "fail")
              << " precision_bits=256"
              << " values_checked=" << checked
              << " max_ulp_abs_ge_1e-4=" << maximum_ulp_away_from_zero
              << " max_abs_error=" << maximum_absolute_error
              << " worst_block=" << worst_block
              << " worst_stratum=" << worst_stratum
              << " worst_actual=" << worst_actual
              << " worst_reference=" << worst_reference << '\n';

    // Audit the winning cubic at exact integer probabilities. These offsets
    // explicitly include j=0, 1, 2, 2^32-2, and 2^32-1, the midpoint, and
    // both immediate neighbors of the midpoint and maximum 19-bit offsets.
    const std::vector<std::uint32_t> offsets = {
        0U,
        1U,
        2U,
        3U,
        15U,
        16U,
        17U,
        (kOffsetCount / 2U) - 2U,
        (kOffsetCount / 2U) - 1U,
        kOffsetCount / 2U,
        (kOffsetCount / 2U) + 1U,
        0x12345U,
        0x54321U,
        kOffsetCount - 3U,
        kOffsetCount - 2U,
        kOffsetCount - 1U,
    };
    std::vector<std::uint32_t> cubic_strata;
    for (std::uint32_t k = 0; k < 48U; ++k) {
        cubic_strata.push_back(k);
        cubic_strata.push_back(clean_gaussian::kBlockSize - 1U - k);
    }
    for (std::uint32_t k = 48U; k < clean_gaussian::kBlockSize - 48U; k += 97U) {
        cubic_strata.push_back(k);
    }
    cubic_strata.insert(cubic_strata.end(), {4094U, 4095U, 4096U, 4097U});
    std::sort(cubic_strata.begin(), cubic_strata.end());
    cubic_strata.erase(std::unique(cubic_strata.begin(), cubic_strata.end()),
                       cubic_strata.end());

    std::uint32_t cubic_maximum_ulp_away_from_zero = 0;
    double cubic_maximum_absolute_error = 0.0;
    std::uint32_t cubic_worst_offset = 0;
    std::uint32_t cubic_worst_stratum = 0;
    float cubic_worst_actual = 0.0f;
    float cubic_worst_reference = 0.0f;
    std::uint64_t cubic_checked = 0;
    for (const std::uint32_t offset : offsets) {
        const std::uint32_t block = block_for_offset(offset);
        if (block_offset(block) != offset ||
            clean_gaussian::generate_block(
                output, block, clean_gaussian::StoreMode::cached) != 0) {
            std::free(raw);
            throw std::runtime_error("cubic extreme-offset generation failed");
        }
        for (const std::uint32_t stratum : cubic_strata) {
            const float reference = mpfr_quantile(stratum, offset);
            const float actual = output[cubic_output_index(stratum)];
            if (std::isinf(reference) || std::isinf(actual)) {
                if (!(std::isinf(reference) && std::isinf(actual) &&
                      std::signbit(reference) == std::signbit(actual))) {
                    std::free(raw);
                    throw std::runtime_error("cubic MPFR endpoint mismatch");
                }
            } else {
                const std::uint32_t ulp = ulp_distance(actual, reference);
                if (std::abs(reference) >= 1.0e-4f) {
                    cubic_maximum_ulp_away_from_zero =
                        std::max(cubic_maximum_ulp_away_from_zero, ulp);
                }
                const double absolute_error =
                    std::abs(static_cast<double>(actual) - reference);
                if (absolute_error > cubic_maximum_absolute_error) {
                    cubic_maximum_absolute_error = absolute_error;
                    cubic_worst_offset = offset;
                    cubic_worst_stratum = stratum;
                    cubic_worst_actual = actual;
                    cubic_worst_reference = reference;
                }
            }
            ++cubic_checked;
        }
    }

    std::free(raw);
    const bool cubic_pass = cubic_maximum_ulp_away_from_zero <= 2U &&
                            cubic_maximum_absolute_error <= 3.0e-7;
    std::cout << std::setprecision(10)
              << "clean_gaussian_cubic_mpfr=" << (cubic_pass ? "pass" : "fail")
              << " precision_bits=256"
              << " exact_integer_probability=true"
              << " offsets_checked=" << offsets.size()
              << " values_checked=" << cubic_checked
              << " max_ulp_abs_ge_1e-4=" << cubic_maximum_ulp_away_from_zero
              << " max_abs_error=" << cubic_maximum_absolute_error
              << " worst_offset=" << cubic_worst_offset
              << " worst_stratum=" << cubic_worst_stratum
              << " worst_actual=" << cubic_worst_actual
              << " worst_reference=" << cubic_worst_reference << '\n';
    return quadratic_pass && cubic_pass ? 0 : 1;
}
