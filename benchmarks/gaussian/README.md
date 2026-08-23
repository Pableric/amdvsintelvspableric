# Gaussian SDK vs oneMKL vs AMD OpenRNG

This benchmark measures three single-threaded `float` Gaussian generators:

- Pableric `generate_sobol` (dimension 1, native 8192-value blocks, AVX-512)
- Intel oneMKL Sobol + Gaussian ICDF (dimension 1)
- AMD OpenRNG Sobol + Gaussian ICDF (dimension 1)

It also reports AMD OpenRNG's optimized AVX2 Box-Muller 2 path using a
2-dimensional Sobol stream. That row is useful as a transform-speed reference,
but it is not a coordinatewise dimension-1 ICDF result and must not be presented
as an apples-to-apples SDK comparison.

The timed region includes output stores and excludes checksums. Intel and AMD
are loaded through separate `dlopen` handles because both libraries export the
same VSL symbol names but assign different numeric IDs to the Sobol BRNG.

## Requirements

- Linux x86-64 host with AVX-512F for native SDK execution
- CMake 3.18 or newer and a C++17 compiler
- Intel oneMKL (`MKLROOT`)
- AMD OpenRNG LP64 build (`OPENRNG_ROOT`)
- Matching AOCL-LibM installation (`AOCL_ROOT`)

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

The fair headline comparison is:

```text
sdk_generate_sobol
mkl_vsl_sobol_gaussian_icdf
openrng_sobol_gaussian_icdf
```

`openrng_sobol_gaussian_boxmuller2` is deliberately labelled separately.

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
