#include "clean_european_avx512.hpp"
#include "european_pricer.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using Clock = std::chrono::steady_clock;

volatile double price_sink = 0.0;

struct Measurement {
  double seconds;
  double price;
  double batch_seconds;
  std::uint64_t calls;
};

double median(std::vector<double> values) {
  std::sort(values.begin(), values.end());
  const std::size_t middle = values.size() / 2U;
  if ((values.size() & 1U) != 0U)
    return values[middle];
  return 0.5 * (values[middle - 1U] + values[middle]);
}

template <class Function> Measurement measure(Function &&function) {
  const auto start = Clock::now();
  const double price = function();
  const auto stop = Clock::now();
  price_sink = price;
  const double seconds = std::chrono::duration<double>(stop - start).count();
  return {seconds, price, seconds, 1U};
}

template <class Function>
Measurement measure_batch(Function &&function, std::uint64_t calls) {
  double price = 0.0;
  const auto start = Clock::now();
  for (std::uint64_t call = 0; call < calls; ++call) {
    price = function();
  }
  const auto stop = Clock::now();
  price_sink = price;
  const double batch_seconds =
      std::chrono::duration<double>(stop - start).count();
  return {batch_seconds / static_cast<double>(calls), price, batch_seconds,
          calls};
}

template <class Function>
std::uint64_t calibrate_calls(Function &&function, double first_seconds,
                              double target_seconds) {
  constexpr std::uint64_t kMaximumCalls = 100000000U;
  const double safe_seconds = std::max(first_seconds, 1.0e-9);
  std::uint64_t calls =
      static_cast<std::uint64_t>(std::ceil(target_seconds / safe_seconds));
  calls = std::clamp<std::uint64_t>(calls, 1U, kMaximumCalls);
  const Measurement probe = measure_batch(function, calls);
  if (probe.batch_seconds < 0.8 * target_seconds) {
    const double scaled = std::ceil(static_cast<double>(calls) *
                                    target_seconds / probe.batch_seconds);
    calls = static_cast<std::uint64_t>(std::min<double>(scaled, kMaximumCalls));
  }
  return calls;
}

std::uint64_t parse_positive(const char *text, const char *name) {
  char *end = nullptr;
  const unsigned long long value = std::strtoull(text, &end, 10);
  if (text == end || *end != '\0' || value == 0U) {
    throw std::invalid_argument(std::string(name) + " must be positive");
  }
  return static_cast<std::uint64_t>(value);
}

void add_sample(const char *name, const Measurement &measurement,
                std::uint64_t samples, std::vector<double> &times) {
  times.push_back(measurement.seconds);
  std::cout << "RAW name=" << name << " calls=" << measurement.calls
            << " batch_seconds=" << measurement.batch_seconds
            << " seconds=" << measurement.seconds << " gvalues_per_s="
            << (static_cast<double>(samples) / measurement.seconds / 1.0e9)
            << " price=" << measurement.price << '\n';
}

void print_summary(const char *name, const std::vector<double> &times,
                   std::uint64_t samples, double price, double reference,
                   double analytic) {
  const double seconds = median(times);
  std::cout << "SUMMARY name=" << name << " observations=" << times.size()
            << " median_seconds=" << seconds << " gvalues_per_s="
            << (static_cast<double>(samples) / seconds / 1.0e9)
            << " ns_per_value="
            << (seconds * 1.0e9 / static_cast<double>(samples))
            << " price=" << price
            << " abs_error_vs_same_points=" << std::abs(price - reference)
            << " abs_error_vs_black_scholes=" << std::abs(price - analytic)
            << '\n';
}

} // namespace

int main(int argc, char **argv) {
  try {
    const std::uint64_t blocks =
        argc > 1 ? parse_positive(argv[1], "blocks") : 12207U;
    const std::uint64_t warmups =
        argc > 2 ? parse_positive(argv[2], "warmups") : 3U;
    const std::uint64_t quartets =
        argc > 3 ? parse_positive(argv[3], "quartets") : 15U;
    const std::uint64_t target_ms =
        argc > 4 ? parse_positive(argv[4], "target_ms") : 20U;
    if (argc > 5) {
      std::cerr << "usage: " << argv[0]
                << " [blocks=12207] [warmups=3] [quartets=15] [target_ms=20]\n";
      return 2;
    }
    if (blocks > clean_european::kMaxBlocks) {
      throw std::invalid_argument("blocks exceeds 2^19");
    }
    if (!clean_european::avx512_supported()) {
      std::cerr << "AVX-512 is required\n";
      return 77;
    }

    const clean_european::Contract clean_request{
        100.0f,
        100.0f,
        0.05f,
        0.2f,
        1.0f,
        blocks,
        clean_european::OptionType::call};
    const european_price_request_t sdk_request{
        100.0f, 100.0f, 0.05f,         0.2f,
        1.0f,   blocks, EUROPEAN_CALL, EUROPEAN_MODE_ORDERED_D1_MIN_FMA};
    const std::uint64_t samples = blocks * clean_european::kBlockSize;

    const auto clean_setup_start = Clock::now();
    const auto clean_prepared = clean_european::prepare(clean_request);
    const auto clean_setup_stop = Clock::now();
    const double clean_setup_seconds =
        std::chrono::duration<double>(clean_setup_stop - clean_setup_start)
            .count();

    european_prepared_contract_t *sdk_prepared = nullptr;
    const auto sdk_setup_start = Clock::now();
    const int setup_status = european_prepare(&sdk_request, &sdk_prepared);
    const auto sdk_setup_stop = Clock::now();
    if (setup_status != 0 || sdk_prepared == nullptr) {
      throw std::runtime_error("european_prepare failed: " +
                               std::to_string(setup_status));
    }
    const double sdk_setup_seconds =
        std::chrono::duration<double>(sdk_setup_stop - sdk_setup_start).count();

    const auto run_clean = [&]() {
      return clean_european::price_group12(*clean_prepared).price;
    };
    const auto run_sdk = [&]() {
      european_price_result_t result{};
      const int status =
          european_price_prepared_points(sdk_prepared, samples, &result);
      if (status != 0) {
        throw std::runtime_error("european_price_prepared_points failed: " +
                                 std::to_string(status));
      }
      return result.price;
    };

    const Measurement clean_first = measure(run_clean);
    const Measurement sdk_first = measure(run_sdk);
    for (std::uint64_t i = 0; i < warmups; ++i) {
      if ((i & 1U) == 0U) {
        (void)run_clean();
        (void)run_sdk();
      } else {
        (void)run_sdk();
        (void)run_clean();
      }
    }
    const double target_seconds = static_cast<double>(target_ms) * 1.0e-3;
    const std::uint64_t clean_calls =
        calibrate_calls(run_clean, clean_first.seconds, target_seconds);
    const std::uint64_t sdk_calls =
        calibrate_calls(run_sdk, sdk_first.seconds, target_seconds);

    std::cout << std::setprecision(17);
    std::cout << "CONTROLLED_RUN blocks=" << blocks << " values=" << samples
              << " warmups=" << warmups << " quartets=" << quartets
              << " target_ms=" << target_ms
              << " clean_batch_calls=" << clean_calls
              << " sdk_batch_calls=" << sdk_calls
              << " order=alternating_ABBA mode=sdk_ordered_d1_min_fma\n";
    std::cout << "SETUP name=clean_group12 seconds=" << clean_setup_seconds
              << " first_generation_seconds=" << clean_first.seconds
              << " first_total_seconds="
              << (clean_setup_seconds + clean_first.seconds) << '\n';
    std::cout << "SETUP name=pableric_sdk_mode9 seconds=" << sdk_setup_seconds
              << " first_generation_seconds=" << sdk_first.seconds
              << " first_total_seconds="
              << (sdk_setup_seconds + sdk_first.seconds) << '\n';

    std::vector<double> clean_times;
    std::vector<double> sdk_times;
    clean_times.reserve(static_cast<std::size_t>(quartets * 2U));
    sdk_times.reserve(static_cast<std::size_t>(quartets * 2U));
    double clean_price = clean_first.price;
    double sdk_price = sdk_first.price;
    for (std::uint64_t quartet = 0; quartet < quartets; ++quartet) {
      std::cout << "QUARTET index=" << quartet << '\n';
      if ((quartet & 1U) == 0U) {
        const Measurement a0 = measure_batch(run_clean, clean_calls);
        const Measurement b0 = measure_batch(run_sdk, sdk_calls);
        const Measurement b1 = measure_batch(run_sdk, sdk_calls);
        const Measurement a1 = measure_batch(run_clean, clean_calls);
        clean_price = a1.price;
        sdk_price = b1.price;
        add_sample("clean_group12", a0, samples, clean_times);
        add_sample("pableric_sdk_mode9", b0, samples, sdk_times);
        add_sample("pableric_sdk_mode9", b1, samples, sdk_times);
        add_sample("clean_group12", a1, samples, clean_times);
      } else {
        const Measurement b0 = measure_batch(run_sdk, sdk_calls);
        const Measurement a0 = measure_batch(run_clean, clean_calls);
        const Measurement a1 = measure_batch(run_clean, clean_calls);
        const Measurement b1 = measure_batch(run_sdk, sdk_calls);
        clean_price = a1.price;
        sdk_price = b1.price;
        add_sample("pableric_sdk_mode9", b0, samples, sdk_times);
        add_sample("clean_group12", a0, samples, clean_times);
        add_sample("clean_group12", a1, samples, clean_times);
        add_sample("pableric_sdk_mode9", b1, samples, sdk_times);
      }
    }

    const auto reference_start = Clock::now();
    const clean_european::ReferencePair references =
        clean_european::high_precision_reference_pair(
            clean_request, clean_european::kBlockSize);
    const auto reference_stop = Clock::now();
    const double reference_seconds =
        std::chrono::duration<double>(reference_stop - reference_start).count();
    const double analytic = clean_european::black_scholes(clean_request);
    std::cout << "REFERENCE precision=long_double_erfc_exp_compensated"
              << " clean_start_index=0 sdk_start_index=8192 seconds="
              << reference_seconds << " clean_price=" << references.clean.price
              << " sdk_price=" << references.shifted.price << '\n';
    print_summary("clean_group12", clean_times, samples, clean_price,
                  references.clean.price, analytic);
    print_summary("pableric_sdk_mode9", sdk_times, samples, sdk_price,
                  references.shifted.price, analytic);
    const double clean_median = median(clean_times);
    const double sdk_median = median(sdk_times);
    std::cout << "COMPARE clean_vs_sdk_speedup=" << (sdk_median / clean_median)
              << " clean_gvalues_per_s="
              << (static_cast<double>(samples) / clean_median / 1.0e9)
              << " sdk_gvalues_per_s="
              << (static_cast<double>(samples) / sdk_median / 1.0e9)
              << " price_difference_different_point_sets="
              << std::abs(clean_price - sdk_price) << '\n';
    european_prepared_destroy(sdk_prepared);
    return price_sink == -1.0 ? 1 : 0;
  } catch (const std::exception &error) {
    std::cerr << "error: " << error.what() << '\n';
    return 1;
  }
}
