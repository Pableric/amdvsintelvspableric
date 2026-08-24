#!/usr/bin/env bash
set -euo pipefail

root_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)
binary="$root_dir/benchmarks/gaussian/build/bench_gaussian_controlled"
blocks=${BLOCKS:-12207}
warmup=${WARMUP:-3}
quartets=${QUARTETS:-15}
fresh_quartets=${FRESH_QUARTETS:-7}

if [[ ! -x "$binary" ]]; then
    echo "error: build $binary first" >&2
    exit 1
fi
if ! command -v numactl >/dev/null 2>&1; then
    echo "error: numactl is required (sudo apt install numactl)" >&2
    exit 1
fi

allowed=$(awk -F: '$1 == "Cpus_allowed_list" {gsub(/[[:space:]]/, "", $2); print $2}' /proc/self/status)
first_range=${allowed%%,*}
auto_cpu=${first_range%%-*}
cpu=${CPU_ID:-$auto_cpu}
node_path=""
for candidate in /sys/devices/system/cpu/cpu"$cpu"/node*; do
    if [[ -d "$candidate" ]]; then
        node_path=$candidate
        break
    fi
done
auto_node=${node_path##*node}
if [[ -z "$node_path" ]]; then
    auto_node=0
fi
node=${NUMA_NODE:-$auto_node}

run_bound() {
    numactl --physcpubind="$cpu" --membind="$node" "$binary" "$@"
}

run_pair() {
    local level=$1
    local left=$2
    local right=$3
    echo "PAIR level=$level a=$left b=$right"
    run_bound --blocks "$blocks" --warmup "$warmup" --quartets "$quartets" \
        --a "$left" --b "$right"
}

run_fresh_pair() {
    local peer=$1
    local label=$2
    for ((quartet = 0; quartet < fresh_quartets; ++quartet)); do
        if ((quartet % 2 == 0)); then
            order=(clean_interleaved24 "$peer" "$peer" clean_interleaved24)
        else
            order=("$peer" clean_interleaved24 clean_interleaved24 "$peer")
        fi
        for position in 0 1 2 3; do
            variant=${order[$position]}
            echo "FRESH_ORDER pair=$label quartet=$quartet position=$position variant=$variant"
            run_bound --blocks "$blocks" --single "$variant"
        done
    done
}

echo "CONTROLLED_RUN blocks=$blocks warmup=$warmup quartets=$quartets fresh_quartets=$fresh_quartets cpu=$cpu node=$node cpus_allowed=$allowed"

# Level 1: permutation-insensitive steady-state kernels.
run_pair interleaved clean_interleaved24 sdk_steady_baseline
run_pair interleaved clean_interleaved24 sdk_steady_dynamic
run_pair interleaved sdk_steady_baseline sdk_steady_dynamic

# Level 2: stable, contiguous public blocks (internal permutations differ).
run_pair block_major clean_block_streaming sdk_baseline
run_pair block_major clean_block_streaming sdk_dynamic
run_pair block_major sdk_baseline sdk_dynamic

# Level 3: every observation is a fresh process. Allocation and first-touch are
# outside timing; clean table setup and each library's first invoked pages are inside.
run_fresh_pair sdk_baseline clean_vs_sdk_baseline
run_fresh_pair sdk_dynamic clean_vs_sdk_dynamic

