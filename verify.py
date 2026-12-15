#!/usr/bin/env python3
"""Verify the v6 evidence with Python 3.9+ and no third-party dependencies."""
import csv
import hashlib
import subprocess
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CHECKS = (
    ("reproduce_evidence.py", "--check-only"),
    ("check_scoring_ablation.py",),
    ("check_gate_agreement.py",),
    ("check_suffix_bound.py",),
    ("check_return_decomposition.py",),
    ("check_reading_quality.py",),
    ("plot_tradeoffs.py", "--check-only"),
    ("plot_mechanism.py", "--check-only"),
    ("check_value_gate.py",),
)


def verify_inputs():
    sums = ROOT / "SHA256SUMS"
    if sums.exists():
        checked = set()
        for line in sums.read_text(encoding="utf-8").splitlines():
            digest, name = line.split("  ", 1)
            if not name.startswith("data/"):
                continue
            path = ROOT / name
            if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
                raise ValueError("Evidence checksum mismatch: " + name)
            checked.add(path)
        if checked != {p for p in (ROOT / "data").rglob("*") if p.is_file() and not p.name.startswith(".")}:
            raise ValueError("Mismatch in the list of evidence files.")
        print("Compact evidence hashes verified:", len(checked), flush=True)
    counts = Counter()
    with (ROOT / "data/02_action_transitions.csv").open(newline="", encoding="utf-8") as stream:
        for r in csv.DictReader(stream):
            counts[int(r["before_action"]), int(r["after_action"])] += int(r["queries"])
    if (sum(counts.values()) != 3006 or
            sum(v for (a,b),v in counts.items() if a != b) != 864 or
            [counts[k] for k in [(2,3),(3,2),(2,0),(3,0)]] != [347,269,166,82]):
        raise ValueError("Action transitions do not match Supplementary Figure S1.")
    print("Action transitions verified: 616 retargeted and 248 switched to wait.", flush=True)


def main():
    verify_inputs()
    for index, (name, *args) in enumerate(CHECKS, 1):
        print(f"\n[{index}/{len(CHECKS)}] {name}", flush=True)
        subprocess.run([sys.executable, "-E", "-s", "-B", str(ROOT / "scripts" / name), *args],
                       cwd=ROOT, check=True)
    print("\nAll nine offline checks passed.")


if __name__ == "__main__":
    main()
