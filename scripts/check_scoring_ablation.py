#!/usr/bin/env python3
"""Verify the three-arm, tailored-candidate scoring ablation."""

import argparse
import csv
import hashlib
import json
import statistics
from collections import defaultdict
from pathlib import Path

from reproduce_evidence import t_interval

REPORT_ROOT = Path(__file__).resolve().parents[1]
DATA = REPORT_ROOT / "data" / "scoring_ablation_episodes.csv"
META = REPORT_ROOT / "data" / "scoring_ablation_sources.json"
SOURCE = Path("part2_stepcount/s3a_same_step_measurement/outputs/"
              "20261213T1315_vcustom_r_v_formal/formal_episodes.csv")
COLUMNS = ("group", "repeat", "episode", "env_seed", "return_raw", "measurements", "q_score_calls")
GROUPS = ("R", "V", "V_custom")


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prepare(repository):
    source = repository / SOURCE
    with source.open(newline="") as data:
        rows = [{col: row[col] for col in COLUMNS} for row in csv.DictReader(data)]
    with DATA.open("w", newline="") as data:
        writer = csv.DictWriter(data, COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    META.write_text(json.dumps({"source": str(SOURCE), "source_sha256": sha256(source),
                                "evidence_sha256": sha256(DATA)}, indent=2) + "\n")


def validate():
    manifest = json.loads(META.read_text())
    if manifest["evidence_sha256"] != sha256(DATA):
        raise ValueError("Evidence digest did not match")
    with DATA.open(newline="") as data:
        episodes = defaultdict(dict)
        calls = defaultdict(list)
        for row in csv.DictReader(data):
            model, scenario = int(row["repeat"]), int(row["episode"])
            group = row["group"]
            if group in episodes[model, scenario]:
                raise ValueError("Duplicate group per scenario")
            episodes[model, scenario][group] = row
            calls[group].append(int(row["q_score_calls"]))
    if len(episodes) != 1000 or any(set(pair) != set(GROUPS) for pair in episodes.values()):
        raise ValueError("Expected three policies in each of 1,000 paired scenarios")
    return_by_model, read_diffs = defaultdict(list), []
    for (model, _), pair in episodes.items():
        if len({row["env_seed"] for row in pair.values()}) != 1:
            raise ValueError("Mismatched seeds")
        restricted, unrestricted = pair["V_custom"], pair["V"]
        return_by_model[model].append(float(restricted["return_raw"]) - float(unrestricted["return_raw"]))
        read_diffs.append(int(restricted["measurements"]) - int(unrestricted["measurements"]))
    if sorted(return_by_model) != list(range(5)) or any(len(rows) != 200 for rows in return_by_model.values()):
        raise ValueError("Unexpected model/scenario counts")
    contrast = t_interval([statistics.mean(values) for values in return_by_model.values()])
    if any(abs(value - target) > .00051 for value, target in zip(contrast, (13.249, 2.711, 23.786))):
        raise ValueError("Return contrast did not match the audited report")
    reads = statistics.mean(read_diffs)
    if abs(reads - .017) > .00051:
        raise ValueError("Average use difference did not match the audited report")
    print("V_custom - V return:", ", ".join(f"{value:.3f}" for value in contrast))
    print(f"V_custom - V reads per episode: {reads:+.3f}")
    print("Hypothetical Q-score calls per episode:",
          json.dumps({group: statistics.mean(calls[group]) for group in GROUPS}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--extract-from", type=Path, help="Refresh compact evidence from the original checkout")
    args = parser.parse_args()
    if args.extract_from is not None:
        prepare(args.extract_from)
    validate()
