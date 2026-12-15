#!/usr/bin/env python3
"""Recompute the supplement's reading-quality estimates from archived episodes."""

import argparse
import csv
import hashlib
import math
import statistics
from collections import defaultdict
from pathlib import Path


EVIDENCE = Path(__file__).resolve().parents[1] / "data" / "reading_quality_episodes.csv"
SOURCE_SHA256 = "d3fc79258bfcde2ded53786c7bd4f44754bfcebe9589eb4337e5c961e58815a3"
GROUPS = ("N", "R_ref", "R_sigma08", "R_rho08")
METRICS = ("return_raw", "measurements")
KEYS = ("repeat", "episode", "env_seed")
FIELDS = KEYS + tuple(f"{group}_{metric}" for group in GROUPS for metric in METRICS)
MODEL_COUNT = 5
EPISODES_PER_MODEL = 200
MAX_READS = 5
T95_DF4 = 2.7764451051977987


def project_source(source):
    """Select the supplement's four conditions and check scenario matching."""
    if hashlib.sha256(source.read_bytes()).hexdigest() != SOURCE_SHA256:
        raise ValueError("Source CSV SHA-256 differs from the original formal episode log.")
    pairs, groups_seen = {}, defaultdict(set)
    with source.open(newline="", encoding="utf-8") as handle:
        for original in csv.DictReader(handle):
            group = original["group"]
            if group not in GROUPS:
                continue
            key = int(original["repeat"]), int(original["episode"])
            pair = pairs.setdefault(key, {field: original[field] for field in KEYS})
            if (
                original["phase"] != "formal"
                or pair["env_seed"] != original["env_seed"]
                or group in groups_seen[key]
            ):
                raise ValueError(f"Invalid source pairing for {key}, {group}.")
            groups_seen[key].add(group)
            pair.update({f"{group}_{metric}": original[metric] for metric in METRICS})
    if any(groups != set(GROUPS) for groups in groups_seen.values()):
        raise ValueError("Source contains incomplete paired scenarios.")
    return [pairs[key] for key in sorted(pairs)]


def read_evidence(path):
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if tuple(reader.fieldnames or ()) != FIELDS:
            raise ValueError("Unexpected archived evidence columns.")
        return list(reader)


def summarize(rows):
    higher_noise_gaps, correlated_gaps = defaultdict(list), defaultdict(list)
    reads = defaultdict(list)
    seen_pairs, seen_seeds = set(), set()
    for row in rows:
        model, episode, seed = (int(row[key]) for key in KEYS)
        pair = model, episode
        if pair in seen_pairs or seed in seen_seeds:
            raise ValueError(f"Repeated paired scenario or seed at {pair}.")
        seen_pairs.add(pair)
        seen_seeds.add(seed)
        returns = {group: float(row[f"{group}_return_raw"]) for group in GROUPS}
        if not all(math.isfinite(value) for value in returns.values()):
            raise ValueError(f"Non-finite return at {pair}.")
        for group in GROUPS:
            count = int(row[f"{group}_measurements"])
            if not 0 <= count <= (0 if group == "N" else MAX_READS):
                raise ValueError(f"Invalid read count at {pair}, {group}.")
            reads[group].append(count)
        higher_noise_gaps[model].append(returns["R_sigma08"] - returns["R_ref"])
        correlated_gaps[model].append(returns["R_rho08"] - returns["N"])

    expected = {(model, episode) for model in range(MODEL_COUNT)
                for episode in range(EPISODES_PER_MODEL)}
    if seen_pairs != expected:
        raise ValueError("Expected 200 matched scenarios for each of five checkpoints.")
    return higher_noise_gaps, correlated_gaps, {group: statistics.mean(reads[group])
                                               for group in GROUPS}


def verify_contrast(label, paired_gaps, expected):
    model_means = [statistics.mean(paired_gaps[model]) for model in range(MODEL_COUNT)]
    estimate = statistics.mean(model_means)
    half_width = T95_DF4 * statistics.stdev(model_means) / math.sqrt(MODEL_COUNT)
    values = estimate, estimate - half_width, estimate + half_width
    if tuple(f"{value:.2f}" for value in values) != expected:
        raise ValueError(f"{label} does not match the supplement: {values}.")
    print(f"{label}: {values[0]:+.3f} [{values[1]:+.3f}, {values[2]:+.3f}] steps/episode")
    print("  Checkpoint means:", ", ".join(f"{value:+.3f}" for value in model_means))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-episodes", type=Path,
                        help="Also verify the archived projection against the original formal episode CSV.")
    args = parser.parse_args()
    rows = read_evidence(EVIDENCE)
    if args.source_episodes and rows != project_source(args.source_episodes):
        raise ValueError("Archive differs from the original formal episode rows.")

    higher_noise, correlated, mean_reads = summarize(rows)
    print(f"Verified {len(rows):,} matched scenarios across {MODEL_COUNT} frozen checkpoints.")
    verify_contrast("R_sigma08 − R_ref", higher_noise, ("-45.00", "-77.63", "-12.37"))
    verify_contrast("R_rho08 − N", correlated, ("33.36", "14.84", "51.87"))
    read_values = (mean_reads["R_ref"], mean_reads["R_sigma08"],
                   mean_reads["R_rho08"] - mean_reads["N"])
    if tuple(f"{value:.3f}" for value in read_values) != ("2.913", "2.883", "2.851"):
        raise ValueError(f"Read counts do not match the supplement: {read_values}.")
    print(f"Reads/episode: R_ref {read_values[0]:.3f}, R_sigma08 {read_values[1]:.3f}, "
          f"R_rho08 − N {read_values[2]:.3f}")


if __name__ == "__main__":
    main()
