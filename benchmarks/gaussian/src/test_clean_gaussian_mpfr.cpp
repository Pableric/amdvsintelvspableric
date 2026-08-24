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

    std::free(raw);
    std::cout << std::setprecision(10)
              << "clean_gaussian_mpfr="
              << (maximum_ulp_away_from_zero <= 2U &&
                          maximum_absolute_error <= 3.0e-7
                      ? "pass"
                      : "fail")
              << " precision_bits=256"
              << " values_checked=" << checked
              << " max_ulp_abs_ge_1e-4=" << maximum_ulp_away_from_zero
              << " max_abs_error=" << maximum_absolute_error
              << " worst_block=" << worst_block
              << " worst_stratum=" << worst_stratum
              << " worst_actual=" << worst_actual
              << " worst_reference=" << worst_reference << '\n';
    return maximum_ulp_away_from_zero <= 2U && maximum_absolute_error <= 3.0e-7
               ? 0
               : 1;
}
