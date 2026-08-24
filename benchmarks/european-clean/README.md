# Clean-room fused European pricer

This experiment prices a dimension-one European call or put without writing a
Sobol, Gaussian, stock-price, or payoff array. It is independent code built
from public mathematics and the public SDK interface. The Pableric library is
used only as a black box by the optional comparison executable.

The prepared clean kernel splits each 8,192-point Sobol block into:

- 8,160 central strata evaluated by a direct-payoff cubic (three AVX-512 FMAs);
- 32 exact tail values per block;
- at most one exact strike-kink value per block.

Twelve blocks share each coefficient load. All intermediate values and sums
remain in ZMM registers and only the final scalar price is returned.

## Correctness build

```bash
cmake -S benchmarks/european-clean \
  -B benchmarks/european-clean/build \
  -DCMAKE_BUILD_TYPE=Release
cmake --build benchmarks/european-clean/build -j
ctest --test-dir benchmarks/european-clean/build --output-on-failure
```

The native test requires AVX-512 and otherwise reports `Skipped`. Intel SDE can
perform a correctness-only run on another x86-64 processor:

```bash
/opt/intel-sde/sde64 -spr -- \
  benchmarks/european-clean/build/test_clean_european
```

## Controlled SDK comparison

Clone the public SDK if it is not already present:

```bash
git clone https://github.com/Pableric/european-option-pricer-sdk.git \
  third_party/european-option-pricer-sdk
```

Configure both implementations into the same executable:

```bash
cmake -S benchmarks/european-clean \
  -B benchmarks/european-clean/build \
  -DCMAKE_BUILD_TYPE=Release \
  -DPABLERIC_EUROPEAN_SDK_ROOT="$PWD/third_party/european-option-pricer-sdk"
cmake --build benchmarks/european-clean/build -j
```

Run approximately 100 million values, with three warmups, fifteen ABBA
quartets, and automatically calibrated 20 ms inner batches. Everything is
printed to stdout:

```bash
./benchmarks/european-clean/build/bench_clean_vs_sdk 12207 3 15
```

The same calibrated harness can measure a two-block (16,384-value) price
without reducing the observation to sub-microsecond clock noise:

```bash
./benchmarks/european-clean/build/bench_clean_vs_sdk 2 3 15 20
```

For a controlled native result, bind the command to one permitted CPU and its
NUMA node externally. The harness itself does not guess which CPUs the VM
allows.

`clean_vs_sdk_speedup` is greater than one when the clean kernel is faster.
Preparation, first generation, every raw ABBA sample, median throughput,
Black-Scholes error, and the price difference are reported separately.

SDE is suitable for instruction and correctness analysis, not wall-clock
performance.
