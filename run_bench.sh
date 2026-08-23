#!/usr/bin/env bash
set -euo pipefail

script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
cd "$script_dir"

mkdir -p results
result_file="${RESULT_FILE:-results/sobol_$(date +%Y%m%d_%H%M%S).csv}"
bench_cpu="${BENCH_CPU:-0}"
declare -a command_prefix=()

if command -v taskset >/dev/null 2>&1; then
    command_prefix=(taskset -c "$bench_cpu")
fi

export MKL_NUM_THREADS=1
export OMP_NUM_THREADS=1

declare -a binaries=()
[[ -x bin/sobol_bench_intel ]] && binaries+=(bin/sobol_bench_intel)
[[ -x bin/sobol_bench_amd ]] && binaries+=(bin/sobol_bench_amd)
[[ -x bin/sobol_bench_openrng ]] && binaries+=(bin/sobol_bench_openrng)
[[ -x bin/sobol_scheduled_bench ]] && binaries+=(bin/sobol_scheduled_bench)
[[ -x bin/sobol_bench_pableric ]] && binaries+=(bin/sobol_bench_pableric)
if [[ "${INCLUDE_NAG:-0}" == 1 && -x bin/sobol_bench_nag ]]; then
    binaries+=(bin/sobol_bench_nag)
fi

if ((${#binaries[@]} == 0)); then
    echo "No benchmark binaries found. Run 'make all'." >&2
    exit 1
fi

echo "Writing CSV to $result_file (CPU $bench_cpu)" >&2
: > "$result_file"
first=1
for binary in "${binaries[@]}"; do
    declare -a header_option=()
    if ((first == 0)); then
        header_option=(--no-header)
    fi
    "${command_prefix[@]}" "./$binary" "${header_option[@]}" "$@" | tee -a "$result_file"
    first=0
done
