#include "clean_european_avx512.hpp"

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <vector>

int main() {
  using clean_european::Contract;
  using clean_european::OptionType;
  if (!clean_european::avx512_supported()) {
    std::cout
        << "clean_european_correctness=skipped reason=avx512_unavailable\n";
    return 77;
  }

  const std::vector<Contract> contracts = {
      {100.0f, 100.0f, 0.05f, 0.20f, 1.00f, 17U, OptionType::call},
      {100.0f, 100.0f, 0.05f, 0.20f, 1.00f, 17U, OptionType::put},
      {100.0f, 140.0f, 0.05f, 0.20f, 1.00f, 17U, OptionType::call},
      {100.0f, 140.0f, 0.05f, 0.20f, 1.00f, 17U, OptionType::put},
      {100.0f, 60.0f, 0.05f, 0.20f, 1.00f, 17U, OptionType::call},
      {100.0f, 60.0f, 0.05f, 0.20f, 1.00f, 17U, OptionType::put},
      {100.0f, 100.0f, 0.05f, 0.20f, 0.05f, 17U, OptionType::call},
      {100.0f, 100.0f, 0.05f, 0.20f, 3.00f, 17U, OptionType::call},
      {100.0f, 100.0f, 0.05f, 0.00f, 1.00f, 17U, OptionType::call},
  };

  double worst_reference_error = 0.0;
  double worst_group_difference = 0.0;
  for (const Contract &contract : contracts) {
    const clean_european::Result reference =
        clean_european::scalar_reference(contract);
    const std::shared_ptr<const clean_european::PreparedContract> prepared =
        clean_european::prepare(contract);
    const clean_european::Result group8 =
        clean_european::price_group8(*prepared);
    const clean_european::Result group12 =
        clean_european::price_group12(*prepared);
    const double reference_error = std::abs(group12.price - reference.price);
    const double group_difference = std::abs(group12.price - group8.price);
    worst_reference_error = std::max(worst_reference_error, reference_error);
    worst_group_difference = std::max(worst_group_difference, group_difference);
    if (reference_error > 3.0e-5 || group_difference > 1.0e-12 ||
        group12.samples != reference.samples) {
      std::cerr << std::setprecision(12) << "mismatch type="
                << (contract.type == OptionType::call ? "call" : "put")
                << " strike=" << contract.strike
                << " maturity=" << contract.maturity
                << " sigma=" << contract.sigma
                << " reference=" << reference.price
                << " group12=" << group12.price << " error=" << reference_error
                << " group_difference=" << group_difference << '\n';
      throw std::runtime_error("clean European result mismatch");
    }
  }

  std::cout << std::setprecision(12) << "clean_european_correctness=pass"
            << " contracts=" << contracts.size()
            << " worst_error_vs_same_points=" << worst_reference_error
            << " worst_group8_group12_difference=" << worst_group_difference
            << '\n';
  return 0;
}
