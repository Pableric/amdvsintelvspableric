#!/usr/bin/env python3
"""Summarize fresh-process ABBA samples emitted by run_controlled.sh."""

import math
import random
import statistics
import sys
from collections import defaultdict


def fields(line):
    result = {}
    for token in line.split()[1:]:
        if "=" in token:
            key, value = token.split("=", 1)
            result[key] = value
    return result


def bootstrap_median(values, iterations=10000):
    rng = random.Random(0x8192)
    estimates = []
    for _ in range(iterations):
        estimates.append(statistics.median(rng.choice(values) for _ in values))
    estimates.sort()
    return estimates[249], estimates[9749]


orders = []
samples = defaultdict(lambda: defaultdict(dict))
pending = None
for raw_line in sys.stdin:
    line = raw_line.strip()
    if line.startswith("FRESH_ORDER "):
        pending = fields(line)
        orders.append(pending)
    elif pending is not None and line.startswith("RAW phase=first_end_to_end "):
        sample = fields(line)
        pair = pending["pair"]
        quartet = int(pending["quartet"])
        position = int(pending["position"])
        if sample["variant"] != pending["variant"]:
            raise SystemExit("variant/order mismatch in input")
        samples[pair][quartet][position] = (
            sample["variant"],
            float(sample["total_seconds"]),
            float(sample["setup_seconds"]),
            float(sample["generation_seconds"]),
        )
        pending = None

if not samples:
    raise SystemExit("no fresh-process samples found on stdin")

for pair, quartets in sorted(samples.items()):
    ratios = []
    all_values = defaultdict(list)
    setup_values = defaultdict(list)
    generation_values = defaultdict(list)
    for quartet, positions in sorted(quartets.items()):
        if set(positions) != {0, 1, 2, 3}:
            raise SystemExit(f"incomplete quartet: {pair} {quartet}")
        grouped = defaultdict(list)
        for variant, total, setup, generation in positions.values():
            grouped[variant].append(total)
            all_values[variant].append(total)
            setup_values[variant].append(setup)
            generation_values[variant].append(generation)
        if set(grouped) != {"clean_interleaved24", pair.removeprefix("clean_vs_")}:
            raise SystemExit(f"unexpected variants: {pair} {sorted(grouped)}")
        clean = statistics.mean(grouped["clean_interleaved24"])
        peer_name = pair.removeprefix("clean_vs_")
        peer = statistics.mean(grouped[peer_name])
        ratios.append(peer / clean)

    low, high = bootstrap_median(ratios)
    peer_name = pair.removeprefix("clean_vs_")
    print(
        "FRESH_SUMMARY"
        f" pair={pair} quartets={len(ratios)}"
        f" clean_median_total_seconds={statistics.median(all_values['clean_interleaved24']):.17g}"
        f" clean_median_setup_seconds={statistics.median(setup_values['clean_interleaved24']):.17g}"
        f" clean_median_generation_seconds={statistics.median(generation_values['clean_interleaved24']):.17g}"
        f" peer={peer_name}"
        f" peer_median_total_seconds={statistics.median(all_values[peer_name]):.17g}"
        f" peer_median_generation_seconds={statistics.median(generation_values[peer_name]):.17g}"
        f" clean_vs_peer_speedup={statistics.median(ratios):.17g}"
        f" speedup_ci95_low={low:.17g} speedup_ci95_high={high:.17g}"
    )

