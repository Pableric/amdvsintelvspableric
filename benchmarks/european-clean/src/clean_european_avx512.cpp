#include "clean_european_avx512.hpp"

#include <immintrin.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>

namespace clean_european {
namespace {

constexpr double kInvBlockSize = 1.0 / static_cast<double>(kBlockSize);
constexpr std::uint32_t kOffsetCount = 1U << 19;
constexpr float kInvOffsetCountF = 1.0f / static_cast<float>(kOffsetCount);
constexpr std::uint32_t kEdgeStrata = 16;
constexpr std::uint32_t kEdgeValuesPerBlock = 2U * kEdgeStrata;
constexpr std::uint32_t kCentralCount = kBlockSize - kEdgeValuesPerBlock;
constexpr std::uint32_t kNoBoundary = std::numeric_limits<std::uint32_t>::max();

double inverse_normal(double p) {
  if (p <= 0.0)
    return -std::numeric_limits<double>::infinity();
  if (p >= 1.0)
    return std::numeric_limits<double>::infinity();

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

  double x;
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

double normal_cdf(double x) {
  constexpr double inv_sqrt_2 = 0.707106781186547524400844362104849039;
  return 0.5 * std::erfc(-x * inv_sqrt_2);
}

long double inverse_normal_long_double(long double p) {
  if (p <= 0.0L)
    return -std::numeric_limits<long double>::infinity();
  if (p >= 1.0L)
    return std::numeric_limits<long double>::infinity();

  long double x =
      static_cast<long double>(inverse_normal(static_cast<double>(p)));
  constexpr long double inv_sqrt_2 =
      0.70710678118654752440084436210484903928483593768847L;
  constexpr long double inv_sqrt_2pi =
      0.39894228040143267793994605993438186847585863116493L;
  for (int iteration = 0; iteration < 3; ++iteration) {
    const long double error = 0.5L * std::erfc(-x * inv_sqrt_2) - p;
    const long double pdf = inv_sqrt_2pi * std::exp(-0.5L * x * x);
    const long double correction = error / pdf;
    x -= correction / (1.0L + 0.5L * x * correction);
  }
  return x;
}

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

void validate_contract(const Contract &contract) {
  if (!(contract.s0 > 0.0f) || !(contract.strike > 0.0f) ||
      !(contract.sigma >= 0.0f) || !(contract.maturity >= 0.0f) ||
      !std::isfinite(contract.s0) || !std::isfinite(contract.strike) ||
      !std::isfinite(contract.rate) || !std::isfinite(contract.sigma) ||
      !std::isfinite(contract.maturity) || contract.blocks == 0U ||
      contract.blocks > kMaxBlocks) {
    throw std::invalid_argument("invalid European contract");
  }
}

} // namespace

class alignas(64) PreparedContract {
public:
  Contract contract{};
  double discount = 1.0;
  double drift = 0.0;
  double volatility = 0.0;
  std::uint32_t boundary_stratum = kNoBoundary;
  alignas(64) std::array<float, kCentralCount> c0{};
  alignas(64) std::array<float, kCentralCount> c1{};
  alignas(64) std::array<float, kCentralCount> c2{};
  alignas(64) std::array<float, kCentralCount> c3{};
  std::vector<float> edge_values;
  std::vector<float> boundary_values;

  double payoff(double p) const {
    double stock;
    if (volatility == 0.0) {
      stock = static_cast<double>(contract.s0) * std::exp(drift);
    } else if (p <= 0.0) {
      stock = 0.0;
    } else {
      stock = static_cast<double>(contract.s0) *
              std::exp(drift + volatility * inverse_normal(p));
    }
    const double intrinsic = contract.type == OptionType::call
                                 ? stock - contract.strike
                                 : contract.strike - stock;
    return discount * std::max(intrinsic, 0.0);
  }

  double payoff_t_derivative(double p) const {
    if (volatility == 0.0 || p <= 0.0 || p >= 1.0)
      return 0.0;
    const double z = inverse_normal(p);
    const double stock =
        static_cast<double>(contract.s0) * std::exp(drift + volatility * z);
    const double signed_intrinsic = contract.type == OptionType::call
                                        ? stock - contract.strike
                                        : contract.strike - stock;
    if (!(signed_intrinsic > 0.0))
      return 0.0;
    const double sign = contract.type == OptionType::call ? 1.0 : -1.0;
    return sign * discount * stock * volatility * kInvBlockSize / normal_pdf(z);
  }
};

std::shared_ptr<const PreparedContract> prepare(const Contract &contract) {
  validate_contract(contract);
  auto prepared = std::make_shared<PreparedContract>();
  prepared->contract = contract;
  prepared->discount =
      std::exp(-static_cast<double>(contract.rate) * contract.maturity);
  prepared->drift =
      (static_cast<double>(contract.rate) -
       0.5 * static_cast<double>(contract.sigma) * contract.sigma) *
      contract.maturity;
  prepared->volatility = static_cast<double>(contract.sigma) *
                         std::sqrt(static_cast<double>(contract.maturity));

  if (prepared->volatility > 0.0) {
    const double threshold_z =
        (std::log(static_cast<double>(contract.strike) / contract.s0) -
         prepared->drift) /
        prepared->volatility;
    const double threshold_p = normal_cdf(threshold_z);
    if (threshold_p > 0.0 && threshold_p < 1.0) {
      const std::uint32_t stratum = static_cast<std::uint32_t>(
          std::floor(threshold_p * static_cast<double>(kBlockSize)));
      if (stratum >= kEdgeStrata && stratum < kBlockSize - kEdgeStrata) {
        prepared->boundary_stratum = stratum;
      }
    }
  }

  for (std::uint32_t position = 0; position < kCentralCount; ++position) {
    const std::uint32_t k = position + kEdgeStrata;
    if (k == prepared->boundary_stratum) {
      continue;
    }
    const double p0 = static_cast<double>(k) * kInvBlockSize;
    const double p1 = static_cast<double>(k + 1U) * kInvBlockSize;
    const double y0 = prepared->payoff(p0);
    const double y1 = prepared->payoff(p1);
    const double m0 = prepared->payoff_t_derivative(p0);
    const double m1 = prepared->payoff_t_derivative(p1);
    const double delta = y1 - y0;
    prepared->c0[position] = static_cast<float>(y0);
    prepared->c1[position] = static_cast<float>(m0);
    prepared->c2[position] = static_cast<float>(3.0 * delta - 2.0 * m0 - m1);
    prepared->c3[position] = static_cast<float>(-2.0 * delta + m0 + m1);
  }

  prepared->edge_values.resize(static_cast<std::size_t>(contract.blocks) *
                               kEdgeValuesPerBlock);
  if (prepared->boundary_stratum != kNoBoundary) {
    prepared->boundary_values.resize(static_cast<std::size_t>(contract.blocks));
  }
  for (std::uint32_t block = 0;
       block < static_cast<std::uint32_t>(contract.blocks); ++block) {
    const double t = static_cast<double>(block_offset(block)) /
                     static_cast<double>(kOffsetCount);
    float *edges = prepared->edge_values.data() +
                   static_cast<std::uint64_t>(block) * kEdgeValuesPerBlock;
    for (std::uint32_t k = 0; k < kEdgeStrata; ++k) {
      edges[k] = static_cast<float>(
          prepared->payoff((static_cast<double>(k) + t) * kInvBlockSize));
      edges[kEdgeStrata + k] = static_cast<float>(prepared->payoff(
          (static_cast<double>(kBlockSize - kEdgeStrata + k) + t) *
          kInvBlockSize));
    }
    if (prepared->boundary_stratum != kNoBoundary) {
      prepared->boundary_values[block] = static_cast<float>(prepared->payoff(
          (static_cast<double>(prepared->boundary_stratum) + t) *
          kInvBlockSize));
    }
  }
  return prepared;
}

namespace {

template <std::uint32_t Group>
__attribute__((target("avx512f,avx512dq,avx512bw,avx512vl,fma"))) double
price_group_kernel(const PreparedContract &prepared,
                   std::uint32_t first_block) {
  __m512 offsets[Group];
  __m512 sums[Group];
  for (std::uint32_t lane = 0; lane < Group; ++lane) {
    offsets[lane] =
        _mm512_set1_ps(static_cast<float>(block_offset(first_block + lane)) *
                       kInvOffsetCountF);
    sums[lane] = _mm512_setzero_ps();
  }

  for (std::uint32_t position = 0; position < kCentralCount; position += 16U) {
    const __m512 c0 = _mm512_load_ps(prepared.c0.data() + position);
    const __m512 c1 = _mm512_load_ps(prepared.c1.data() + position);
    const __m512 c2 = _mm512_load_ps(prepared.c2.data() + position);
    const __m512 c3 = _mm512_load_ps(prepared.c3.data() + position);
#pragma GCC unroll 12
    for (std::uint32_t lane = 0; lane < Group; ++lane) {
      __m512 payoff = _mm512_fmadd_ps(c3, offsets[lane], c2);
      payoff = _mm512_fmadd_ps(payoff, offsets[lane], c1);
      payoff = _mm512_fmadd_ps(payoff, offsets[lane], c0);
      sums[lane] = _mm512_add_ps(sums[lane], payoff);
    }
  }

  double total = 0.0;
  for (std::uint32_t lane = 0; lane < Group; ++lane) {
    const std::uint32_t block = first_block + lane;
    const float *edges =
        prepared.edge_values.data() +
        static_cast<std::uint64_t>(block) * kEdgeValuesPerBlock;
    sums[lane] = _mm512_add_ps(sums[lane], _mm512_loadu_ps(edges));
    sums[lane] =
        _mm512_add_ps(sums[lane], _mm512_loadu_ps(edges + kEdgeStrata));
    total += static_cast<double>(_mm512_reduce_add_ps(sums[lane]));
    if (prepared.boundary_stratum != kNoBoundary) {
      total += prepared.boundary_values[block];
    }
  }
  return total;
}

template <std::uint32_t Group>
__attribute__((target("avx512f,avx512dq,avx512bw,avx512vl,fma"))) Result
price_kernel(const PreparedContract &prepared) {
  double payoff_sum = 0.0;
  std::uint32_t block = 0;
  for (; block + Group <= static_cast<std::uint32_t>(prepared.contract.blocks);
       block += Group) {
    payoff_sum += price_group_kernel<Group>(prepared, block);
  }
  for (; block < static_cast<std::uint32_t>(prepared.contract.blocks);
       ++block) {
    payoff_sum += price_group_kernel<1>(prepared, block);
  }
  const std::uint64_t samples = prepared.contract.blocks * kBlockSize;
  return {payoff_sum / static_cast<double>(samples), payoff_sum, samples};
}

} // namespace

bool avx512_supported() {
#if defined(__x86_64__) || defined(__i386__)
#if defined(__GNUC__) || defined(__clang__)
  return __builtin_cpu_supports("avx512f") &&
         __builtin_cpu_supports("avx512dq") &&
         __builtin_cpu_supports("avx512bw") &&
         __builtin_cpu_supports("avx512vl");
#else
  return false;
#endif
#else
  return false;
#endif
}

Result price_group8(const PreparedContract &prepared) {
  if (!avx512_supported())
    throw std::runtime_error("AVX-512 unavailable");
  return price_kernel<8>(prepared);
}

Result price_group12(const PreparedContract &prepared) {
  if (!avx512_supported())
    throw std::runtime_error("AVX-512 unavailable");
  return price_kernel<12>(prepared);
}

Result scalar_reference(const Contract &contract) {
  validate_contract(contract);
  const double discount =
      std::exp(-static_cast<double>(contract.rate) * contract.maturity);
  const double drift =
      (static_cast<double>(contract.rate) -
       0.5 * static_cast<double>(contract.sigma) * contract.sigma) *
      contract.maturity;
  const double volatility = static_cast<double>(contract.sigma) *
                            std::sqrt(static_cast<double>(contract.maturity));
  double sum = 0.0;
  for (std::uint32_t block = 0;
       block < static_cast<std::uint32_t>(contract.blocks); ++block) {
    const double t = static_cast<double>(block_offset(block)) /
                     static_cast<double>(kOffsetCount);
    for (std::uint32_t k = 0; k < kBlockSize; ++k) {
      const double p = (static_cast<double>(k) + t) * kInvBlockSize;
      double stock;
      if (volatility == 0.0) {
        stock = static_cast<double>(contract.s0) * std::exp(drift);
      } else if (p <= 0.0) {
        stock = 0.0;
      } else {
        stock = static_cast<double>(contract.s0) *
                std::exp(drift + volatility * inverse_normal(p));
      }
      const double intrinsic = contract.type == OptionType::call
                                   ? stock - contract.strike
                                   : contract.strike - stock;
      sum += discount * std::max(intrinsic, 0.0);
    }
  }
  const std::uint64_t samples = contract.blocks * kBlockSize;
  return {sum / static_cast<double>(samples), sum, samples};
}

ReferencePair high_precision_reference_pair(const Contract &contract,
                                            std::uint64_t shift) {
  validate_contract(contract);
  const std::uint64_t samples = contract.blocks * kBlockSize;
  constexpr std::uint64_t sobol_period = std::uint64_t{1} << 32U;
  if (shift > sobol_period || samples > sobol_period - shift) {
    throw std::invalid_argument("reference range exceeds the D1 Sobol period");
  }

  const long double s0 = contract.s0;
  const long double strike = contract.strike;
  const long double rate = contract.rate;
  const long double sigma = contract.sigma;
  const long double maturity = contract.maturity;
  const long double discount = std::exp(-rate * maturity);
  const long double drift = (rate - 0.5L * sigma * sigma) * maturity;
  const long double volatility = sigma * std::sqrt(maturity);
  constexpr long double inv_two32 = 1.0L / 4294967296.0L;

  long double sum = 0.0L;
  long double compensation = 0.0L;
  long double prefix_shift = 0.0L;
  long double prefix_samples = 0.0L;
  const std::uint64_t end = samples + shift;
  for (std::uint64_t index = 0; index < end; ++index) {
    if (index == shift)
      prefix_shift = sum + compensation;
    if (index == samples)
      prefix_samples = sum + compensation;

    const std::uint32_t sobol_integer =
        reverse_bits32(static_cast<std::uint32_t>(index) ^
                       (static_cast<std::uint32_t>(index) >> 1U));
    const long double p = static_cast<long double>(sobol_integer) * inv_two32;
    long double stock;
    if (volatility == 0.0L) {
      stock = s0 * std::exp(drift);
    } else if (p == 0.0L) {
      stock = 0.0L;
    } else {
      stock = s0 * std::exp(drift + volatility * inverse_normal_long_double(p));
    }
    const long double intrinsic =
        contract.type == OptionType::call ? stock - strike : strike - stock;
    const long double payoff = discount * std::max(intrinsic, 0.0L);

    const long double next = sum + payoff;
    if (std::abs(sum) >= std::abs(payoff)) {
      compensation += (sum - next) + payoff;
    } else {
      compensation += (payoff - next) + sum;
    }
    sum = next;
  }
  const long double prefix_end = sum + compensation;
  if (samples == end)
    prefix_samples = prefix_end;
  const long double clean_sum = prefix_samples;
  const long double shifted_sum = prefix_end - prefix_shift;
  return {{static_cast<double>(clean_sum / samples),
           static_cast<double>(clean_sum), samples},
          {static_cast<double>(shifted_sum / samples),
           static_cast<double>(shifted_sum), samples}};
}

double black_scholes(const Contract &contract) {
  validate_contract(contract);
  const double s0 = contract.s0;
  const double strike = contract.strike;
  const double rate = contract.rate;
  const double maturity = contract.maturity;
  const double sigma = contract.sigma;
  const double discount = std::exp(-rate * maturity);
  const double volatility = sigma * std::sqrt(maturity);
  if (volatility == 0.0) {
    const double stock = s0 * std::exp(rate * maturity);
    const double intrinsic =
        contract.type == OptionType::call ? stock - strike : strike - stock;
    return discount * std::max(intrinsic, 0.0);
  }
  const double d1 =
      (std::log(s0 / strike) + (rate + 0.5 * sigma * sigma) * maturity) /
      volatility;
  const double d2 = d1 - volatility;
  if (contract.type == OptionType::call) {
    return s0 * normal_cdf(d1) - strike * discount * normal_cdf(d2);
  }
  return strike * discount * normal_cdf(-d2) - s0 * normal_cdf(-d1);
}

} // namespace clean_european
