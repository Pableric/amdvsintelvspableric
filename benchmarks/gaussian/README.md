# Gaussian SDK vs oneMKL vs AMD OpenRNG

This benchmark measures nine single-threaded `float` Gaussian paths:

- Independent clean-room AVX-512 Sobol Gaussian, cached stores
- Independent clean-room AVX-512 Sobol Gaussian, streaming stores
- Independent clean-room AVX-512 Sobol Gaussian, interleaved streaming stores
- Independent clean-room AVX-512 Sobol Gaussian, 16-block interleaved stores
- Independent clean-room AVX-512 Sobol Gaussian, 24-block interleaved stores
- Independent clean-room AVX-512 Sobol Gaussian, quadratic 24-block interleaved stores
- Pableric `generate_sobol` (dimension 1, native 8192-value blocks, AVX-512)
- Intel oneMKL Sobol + Gaussian ICDF (dimension 1)
- AMD OpenRNG Sobol + Gaussian ICDF (dimension 1)

It also reports AMD OpenRNG's optimized AVX2 Box-Muller 2 path using a
2-dimensional Sobol stream. That row is useful as a transform-speed reference,
but it is not a coordinatewise dimension-1 ICDF result and must not be presented
as an apples-to-apples SDK comparison.

The timed region includes output stores and excludes checksums. Every SDK call
is followed by `_mm_sfence()` inside the timed region because the supplied
assembly returns without fencing its non-temporal stores. Intel and AMD
are loaded through separate `dlopen` handles because both libraries export the
same VSL symbol names but assign different numeric IDs to the Sobol BRNG.

## Independent AVX-512 design

`clean_avx512_cached` and `clean_avx512_streaming` are based only on the public
dimension-1 Sobol definition and the public normal CDF. They do not use AMD
OpenRNG as a base, and no implementation details were taken from or recovered
from Pableric's binary.

For an 8192-value block, ordinary dimension-1 Sobol places exactly one point in
each of 8192 equal strata. The block contributes one shared 19-bit offset. The
hot loop broadcasts that offset, evaluates precomputed cubic Hermite
coefficients with three AVX-512 FMAs, and writes 16 f32 Gaussian values at a
time. Eight Sobol blocks are tiled together so each coefficient vector is
loaded once and reused for eight distinct block offsets. The numerically
sensitive outer 16 strata on each side are prepared with a high-accuracy scalar
inverse CDF outside the generation timer. The reported `setup_seconds` makes
that one-time cost visible.

Output is a native permutation within each block, not the original index order.
The cached path is intended for output that remains cache-resident; the
streaming path uses non-temporal stores for large output. Both produce
bit-identical values.

`clean_avx512_streaming_interleaved` is an additional performance candidate.
For every complete group of eight blocks, it interleaves one 16-value vector
from each block. This preserves the exact point set and coefficient reuse while
turning eight 32-KiB-strided non-temporal streams into one contiguous stream.
Its layout is a different documented permutation and is suitable only when the
consumer is insensitive to point order.

`clean_avx512_streaming_interleaved16` applies the same contiguous layout to a
sixteen-block tile. It halves coefficient traffic relative to the eight-block
candidate and is kept as a separate row because the larger live-register set
and loop body can help or hurt depending on the microarchitecture.

`clean_avx512_streaming_interleaved24` is the largest candidate that keeps the
offsets, coefficients, and result in the architectural ZMM register file. It
uses 29 of 32 ZMM registers and is retained separately for native measurement.

`clean_avx512_quadratic_interleaved24` reduces the smooth central transform
from three FMAs to two. Three Chebyshev-node samples define one quadratic per
stratum. The outer 32 strata on each side use high-accuracy setup-time values;
the other 8128 values per block stay in the two-FMA vector loop. It emits the
same point set in a separately documented permutation and keeps the cubic B24
row as the production-accuracy performance control.

## Requirements

- Linux x86-64 host with AVX-512F for native SDK execution
- CMake 3.18 or newer and a C++17 compiler
- Intel oneMKL (`MKLROOT`)
- AMD OpenRNG LP64 build (`OPENRNG_ROOT`)
- Matching AOCL-LibM installation (`AOCL_ROOT`)
- MPFR and GMP development files for the optional 256-bit oracle test

Pableric's SDK is an evaluation-only closed binary. Keep any repository that
contains `lib/libsobol_gaussian.so` private unless the owner grants permission
otherwise.

## Configure and build

```sh
source /opt/intel/oneapi/setvars.sh
export OPENRNG_ROOT=/path/to/openrng/install
export AOCL_ROOT=/path/to/aocl/gcc/ST

cmake -S benchmarks/gaussian -B benchmarks/gaussian/build \
  -DCMAKE_BUILD_TYPE=Release \
  -DMKL_ROOT="$MKLROOT" \
  -DOPENRNG_ROOT="$OPENRNG_ROOT" \
  -DAOCL_ROOT="$AOCL_ROOT"
cmake --build benchmarks/gaussian/build -j
```

The AOCL build of OpenRNG depends on `libalm.so`. Add its directory before
running so the dynamic loader can resolve it:

```sh
export LD_LIBRARY_PATH="$AOCL_ROOT/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
```

## AWS run

Start with a smoke test:

```sh
./benchmarks/gaussian/build/bench_gaussian_all \
  --blocks 1 --warmup 1 --iterations 2 --mode all --no-ram
```

The showdown is an exploratory throughput view. Use the controlled harness
below for claims involving the SDK: it provides balanced ordering, completed
store timing, raw observations, confidence intervals, and first-call costs.

## Controlled Pableric comparison

The authenticated SDK artifact provides production baseline and dynamic
functions plus benchmark-only steady entry points. The controlled harness uses
one 64-byte-aligned, first-touched allocation for both sides of each repeated
comparison and executes `_mm_sfence()` before stopping every timer.

Install `numactl`, build, and run:

```sh
sudo apt install numactl

BLOCKS=12207 WARMUP=3 QUARTETS=15 FRESH_QUARTETS=7 \
  ./benchmarks/gaussian/scripts/run_controlled.sh | tee gaussian-controlled-raw.txt

python3 ./benchmarks/gaussian/scripts/analyze_controlled.py \
  < gaussian-controlled-raw.txt
```

The script chooses the first CPU allowed by the current cgroup and binds both
execution and allocation to that CPU's NUMA node. Override its choice with
`CPU_ID=N NUMA_NODE=N` when required.

It reports three semantic levels:

1. `clean_interleaved24` against the SDK's steady baseline and dynamic entry
   points: permutation-insensitive reusable-kernel throughput.
2. `clean_block_streaming` against the production baseline and dynamic entry
   points: stable contiguous public blocks. The internal permutations remain
   different and are explicitly not described as identical layouts.
3. Fresh-process production calls: clean table construction plus B24 generation
   versus each SDK's first invocation, including natural code/table page faults.
   Allocation and first-touch remain outside the timer for every implementation.

The SDK exposes non-temporal stores only. Accordingly, controlled cross-library
rows are NT-versus-NT; no cached SDK result is fabricated. The clean cached row
remains available separately in `bench_gaussian_all` as a consumer-policy study.

Repeated trials alternate `ABBA`, then `BAAB`, and emit every sample as a `RAW`
record. Summaries use per-quartet time ratios and a deterministic 10,000-resample
bootstrap confidence interval for their median. Fresh-process observations are
preceded by `FRESH_ORDER` records and summarized by `analyze_controlled.py`.

When Linux permits `perf_event_open`, each raw observation also contains cycles,
instructions, IPC, cache misses, branches, and branch misses. A value of `-1`
means the host's performance-counter policy denied access. Model-specific
Sapphire Rapids memory-controller counters require a separate privileged
`perf stat` collection and are not inferred from portable cache events.

The supplied SDK binary reports GCC 16.2.1, whereas the initial AWS harness was
built with GCC 15.2.0. Rebuilding the closed implementation with the harness
toolchain requires its owner to provide or build a matching binary; the harness
cannot perform that rebuild from the evaluation artifact alone.

Then run block-aligned sizes close to 64K, 128K, 1M, 10M, and 100M values:

```sh
for blocks in 8 16 122 1221 12207; do
  ./benchmarks/gaussian/build/bench_gaussian_all \
    --blocks "$blocks" --threads 1 --warmup 3 --iterations 10 \
    --mode all --csv "gaussian-${blocks}-blocks.csv"
done
```

Those sizes contain 65,536; 131,072; 999,424; 10,002,432; and 99,999,744
values respectively. Fixed multiples of 8192 are required by the SDK ABI.

Use CPU pinning on the AWS instance if available, for example:

```sh
taskset -c 2 ./benchmarks/gaussian/build/bench_gaussian_all \
  --blocks 12207 --threads 1 --warmup 3 --iterations 10 \
  --mode all --csv gaussian-100m.csv
```

The directly comparable coordinatewise-ICDF rows are:

```text
clean_avx512_cached
clean_avx512_streaming
clean_avx512_streaming_interleaved
clean_avx512_streaming_interleaved16
clean_avx512_streaming_interleaved24
clean_avx512_quadratic_interleaved24
sdk_generate_sobol
mkl_vsl_sobol_gaussian_icdf
openrng_sobol_gaussian_icdf
```

`openrng_sobol_gaussian_boxmuller2` is deliberately labelled separately.

For the focused Pableric comparison, skip Intel, AMD, the cached path, and the
native streaming control, and suppress detailed diagnostic blocks:

```sh
./benchmarks/gaussian/build/bench_gaussian_all \
  --blocks 12207 --threads 1 --warmup 3 --iterations 9 \
  --mode showdown --compact
```

## Building AMD OpenRNG

OpenRNG 5.3.2 can be built against an installed AOCL-LibM as follows:

```sh
git clone --branch 5.3.2 https://github.com/amd/openrng.git
cd openrng
export AOCL_ROOT=/path/to/aocl/gcc/ST
cmake -S . -B build/release -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_C_COMPILER=gcc -DCMAKE_CXX_COMPILER=g++ \
  -DOPENRNG_INTERFACE=lp64 -DAOCL_OPENRNG_BUILD=ON \
  -DAOCL_ROOT="$AOCL_ROOT" -DCMAKE_INSTALL_LIBDIR=lib \
  -DCMAKE_INSTALL_PREFIX="$PWD/install"
cmake --build build/release --target install -j
export OPENRNG_ROOT="$PWD/install"
```

## Validation

On a non-AVX-512 development host, the AMD and Intel modes can still be tested
separately:

```sh
ctest --test-dir benchmarks/gaussian/build --output-on-failure
```

The SDK path was smoke-tested under Intel SDE's Skylake-X model. SDE timings are
emulation timings and must never be reported as performance results.

The clean generator correctness test checks the Sobol/Gray-code decomposition,
all 8192 strata in eight non-adjacent blocks, block uniqueness, cached/streaming
bit identity, infinities at the unskipped endpoint, and f32 error against an
independent bisection reference. It is skipped automatically on hosts without
AVX-512 and can be run through Intel SDE during development. When MPFR and GMP
headers are installed, `clean_gaussian_mpfr` additionally constructs each
probability from its exact integer numerator at 256-bit precision. It audits the
winning cubic at sixteen deliberately extreme 19-bit offsets, explicitly
including the inputs whose complete numerators are 0, 1, 2, `2^32-2`, and
`2^32-1`. This remains a sampled audit, not an analytic proof over all `2^32`
inputs.
