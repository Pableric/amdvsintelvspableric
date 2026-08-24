#pragma once

#include <cstdint>
#include <memory>

namespace clean_european {

constexpr std::uint32_t kBlockSize = 8192;
constexpr std::uint32_t kMaxBlocks = 1U << 19;

enum class OptionType {
  call,
  put,
};

struct Contract {
  float s0;
  float strike;
  float rate;
  float sigma;
  float maturity;
  std::uint64_t blocks;
  OptionType type;
};

struct Result {
  double price;
  double payoff_sum;
  std::uint64_t samples;
};

struct ReferencePair {
  Result clean;
  Result shifted;
};

class PreparedContract;

bool avx512_supported();

std::shared_ptr<const PreparedContract> prepare(const Contract &contract);
Result price_group8(const PreparedContract &prepared);
Result price_group12(const PreparedContract &prepared);

// Independent slow reference over the identical dimension-one Sobol point set.
Result scalar_reference(const Contract &contract);
ReferencePair high_precision_reference_pair(const Contract &contract,
                                            std::uint64_t shift);
double black_scholes(const Contract &contract);

} // namespace clean_european
