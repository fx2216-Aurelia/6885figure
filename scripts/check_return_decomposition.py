#!/usr/bin/env python3
"""Verify the timing decomposition of the saved R-minus-N return contrast."""

import argparse
import csv
import gzip
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean

from reproduce_evidence import t_interval


ROOT = Path(__file__).resolve().parents[1]
RUN_ID = "20261213T1800_r_vs_n_formal"
RUN = Path("part2_stepcount/s3a_same_step_measurement/outputs") / RUN_ID
SOURCE_HASHES = {
    "formal_steps.csv.gz": "6c9b12356b7cf93c0a272c44e07407f4dc2a85c163a7bc4663119a3a737b71e4",
    "paired_episode_comparisons.csv": "42a127906e3c8d1d739f34a43d15d590136c460054f8bbc4cdad4da8204842ab",
}
EVIDENCE = ROOT / "data" / "return_decomposition_pairs.csv"
MANIFEST = ROOT / "data" / "return_decomposition_sources.json"
PAIRED = ROOT / "data" / "paired_episode_evidence.csv"
KEY = ("repeat", "scenario", "env_seed")
ARMS = ("R", "N")
FIELDS = KEY + (
    "steps_R", "steps_N", "overlap_steps", "overlap_return_R", "overlap_return_N",
    "suffix_return_R", "suffix_return_N",
)
EXPECTED = {
    "overlap": (69.738, 55.463, 84.013),
    "suffix": (40.702, 2.338, 79.066),
    "total": (110.440, 63.298, 157.582),
}


def digest(path):
    with path.open("rb") as f:
        sha = hashlib.sha256()
        for block in iter(lambda: f.read(1 << 20), b""):
            sha.update(block)
    return sha.hexdigest()


def key(row, episode_col="scenario"):
    return int(row["repeat"]), int(row[episode_col]), int(row["env_seed"])


def online_evidence():
    with PAIRED.open(newline="") as f:
        rows = [row for row in csv.DictReader(f) if row["contrast"] == "R_minus_N"]
    pairs = {key(row): row for row in rows}
    if len(rows) != 1000 or len(pairs) != 1000:
        raise ValueError("Expected 1,000 distinct online R/N pairs")
    if any((row["run_id"], row["method_a"], row["method_b"]) != (RUN_ID, *ARMS)
           for row in rows):
        raise ValueError("Online R/N run or arm labels differ")
    return pairs


def close(actual, expected, description):
    if not math.isclose(actual, expected, rel_tol=1e-12, abs_tol=1e-9):
        raise ValueError(f"{description}: {actual} differs from {expected}")


def extract(repository):
    run = repository / RUN
    for file, expected in SOURCE_HASHES.items():
        if digest(run / file) != expected:
            raise ValueError(f"Source hash mismatch: {run / file}")
    trails = defaultdict(dict)
    with gzip.open(run / "formal_steps.csv.gz", "rt", newline="") as f:
        for row in csv.DictReader(f):
            arm = row["group"]
            step = int(row["decision_index"])
            if arm not in ARMS or step != int(row["step"]):
                raise ValueError("Unexpected arm or decision index")
            trail = trails[key(row, "episode"), arm]
            if step in trail:
                raise ValueError("Duplicate step in a policy run")
            reward = float(row["reward_raw"])
            if not math.isfinite(reward):
                raise ValueError("Non-finite reward in source step log")
            trail[step] = reward

    pairs = online_evidence()
    records = []
    seen = set()
    with (run / "paired_episode_comparisons.csv").open(newline="") as f:
        for row in csv.DictReader(f):
            pair = key(row, "episode")
            if pair in seen:
                raise ValueError(f"Duplicate source pair: {pair}")
            seen.add(pair)
            online = pairs[pair]
            trails_by_arm = {arm: trails.pop((pair, arm)) for arm in ARMS}
            lengths = {arm: int(row[f"{arm}_steps"]) for arm in ARMS}
            overlap = min(lengths.values())
            record = dict(zip(KEY, pair))
            record["overlap_steps"] = overlap
            for arm, letter in zip(ARMS, "ab"):
                length = lengths[arm]
                trail = trails_by_arm[arm]
                if set(trail) != set(range(length)) or length != int(online[f"steps_{letter}"]):
                    raise ValueError(f"Step lengths do not reconcile: {pair} {arm}")
                shared = math.fsum(trail[i] for i in range(overlap))
                suffix = math.fsum(trail[i] for i in range(overlap, length))
                close(shared + suffix, float(row[f"{arm}_return_raw"]), f"{pair} {arm}")
                close(shared + suffix, float(online[f"return_{letter}"]), f"{pair} online {arm}")
                record.update({f"steps_{arm}": length, f"overlap_return_{arm}": shared,
                               f"suffix_return_{arm}": suffix})
            records.append(record)
    if seen != set(pairs) or trails:
        raise ValueError("Source step log and independent paired evidence differ in coverage")

    with EVIDENCE.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(sorted(records, key=lambda row: key(row)))
    manifest = {
        "source_run": RUN.as_posix(),
        "source_files_sha256": SOURCE_HASHES,
        "paired_reference_file": PAIRED.relative_to(ROOT).as_posix(),
        "paired_reference_sha256": digest(PAIRED),
        "evidence_file": EVIDENCE.relative_to(ROOT).as_posix(),
        "evidence_sha256": digest(EVIDENCE),
    }
    MANIFEST.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


def validate():
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    if digest(EVIDENCE) != manifest["evidence_sha256"] or digest(PAIRED) != manifest["paired_reference_sha256"]:
        raise ValueError("Bundled evidence differs from its recorded hash")

    pairs = online_evidence()
    repeats = defaultdict(list)
    longer = {arm: 0 for arm in ARMS}
    equal = 0
    with EVIDENCE.open(newline="") as f:
        for row in csv.DictReader(f):
            pair = key(row)
            online = pairs.pop(pair)
            lengths = {arm: int(row[f"steps_{arm}"]) for arm in ARMS}
            overlap_steps = int(row["overlap_steps"])
            if overlap_steps != min(lengths.values()) or not 0 < overlap_steps <= max(lengths.values()) <= 51:
                raise ValueError(f"Invalid overlapping episode length: {pair}")
            split = {}
            for arm, letter in zip(ARMS, "ab"):
                shared = float(row[f"overlap_return_{arm}"])
                suffix = float(row[f"suffix_return_{arm}"])
                if lengths[arm] != int(online[f"steps_{letter}"]):
                    raise ValueError(f"Episode length differs from archived paired evidence: {pair} {arm}")
                if not (math.isfinite(shared) and math.isfinite(suffix)):
                    raise ValueError(f"Non-finite return component: {pair} {arm}")
                if lengths[arm] == overlap_steps:
                    close(suffix, 0.0, f"{pair} {arm} is missing a suffix")
                close(shared + suffix, float(online[f"return_{letter}"]), f"{pair} online {arm}")
                split[arm] = shared, suffix
            total = float(online["return_a"]) - float(online["return_b"])
            shared_diff, suffix_diff = (r - n for r, n in zip(split["R"], split["N"]))
            close(shared_diff + suffix_diff, total, f"{pair} online R-minus-N")
            repeats[pair[0]].append((shared_diff, suffix_diff, total, lengths["R"], lengths["N"]))
            if lengths["R"] == lengths["N"]:
                equal += 1
            else:
                longer[max(lengths, key=lengths.get)] += 1
    if pairs or sorted(repeats) != list(range(5)) or any(len(rows) != 200 for rows in repeats.values()):
        raise ValueError("Expected exactly 200 paired scenarios per model and complete reference coverage")

    by_model = [tuple(mean(col) for col in zip(*repeats[i])) for i in range(5)]
    for name, col in zip(("overlap", "suffix", "total"), zip(*by_model)):
        stats = t_interval(list(col))
        if any(abs(actual - expected) > 0.00051 for actual, expected in zip(stats, EXPECTED[name])):
            raise ValueError(f"Unexpected estimate or interval for {name}: {stats}")
        print(f"{name:>8}: {stats[0]:+.3f} [{stats[1]:+.3f}, {stats[2]:+.3f}]")
    print(f"Mean decisions: R {mean(row[3] for row in by_model):.3f}, "
          f"N {mean(row[4] for row in by_model):.3f}; "
          f"R longer {longer['R']}, N longer {longer['N']}, equal {equal}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--extract-from", type=Path, metavar="REPOSITORY",
                        help="Rebuild the compact table from the audited source run")
    args = parser.parse_args()
    if args.extract_from is not None:
        extract(args.extract_from)
    validate()
