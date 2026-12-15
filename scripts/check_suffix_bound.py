#!/usr/bin/env python3
"""Bound R minus tailored-only uncertainty on the 1,000 saved batch-1 pairs.

Run without arguments to use the portable evidence. With --research-zip, also
reconstruct the gate records and the six R rows from the frozen raw logs.
This script never evaluates a DQN or simulates the unobserved continuation.
"""

import argparse
import csv
import gzip
import io
import json
from collections import Counter
from decimal import Decimal as D, ROUND_CEILING, ROUND_FLOOR
from pathlib import Path
from zipfile import ZipFile

import check_gate_agreement as gate


DATA = gate.DATA
SUFFIX = DATA / "gate_suffix_evidence.csv"
META = DATA / "gate_suffix_sources.json"
FIELDS = ("repeat", "episode", "env_seed", "decision_index", "P_before_measure",
          "P_prime", "obs_H", "obs_D", "true_context_for_diagnostics",
          "proposed_action_raw_P", "executed_action", "measurement_taken",
          "budget_before", "budget_after", "reward_raw", "terminated")
TARGET = {(3, 73): 48, (3, 119): 50}  # zero-based (model, scenario) -> first difference


def require(condition, message):
    if not condition:
        raise ValueError(message)


def rows(data):
    return csv.DictReader(io.StringIO(data.decode("utf-8")))


def paired_returns():
    manifest = json.loads((DATA / "evidence_sources.json").read_bytes())
    raw = (DATA / "paired_episode_evidence.csv").read_bytes()
    gate.verified(raw, manifest["included_csv_sha256"], "paired returns")
    pairs = {}
    for r in rows(raw):
        if r["contrast"] == "R_minus_N":
            key = int(r["repeat"]), int(r["scenario"])
            require(key not in pairs and (r["method_a"], r["method_b"]) == ("R", "N"),
                    "Invalid batch-1 pair")
            pairs[key] = r
    require(set(pairs) == {(i, j) for i in range(5) for j in range(200)}, "Incomplete pairs")
    effect = sum(D(r["return_a"]) - D(r["return_b"]) for r in pairs.values()) / len(pairs)
    return pairs, effect


def first_differences(data, pairs):
    """Check every eligible decision, including those before a differing query."""
    gate.verified(data, gate.MANIFEST["uncompressed_csv_sha256"], "candidate records")
    used, first = Counter(), {}
    for r in rows(data):
        if r["study"] != "R-N":
            continue
        model, episode = key = int(r["model"]), int(r["episode"])
        p, t, a = float(r["pre_read_p"]), int(r["t"]), int(r["gate_action"])
        threshold = gate.THRESHOLDS[model]
        read = int(r["read"])
        require(1 <= t <= 50 and used[key] < int(r["cap"]) == 5, "Ineligible candidate")
        require(({2: p, 3: 1 - p}[a] > threshold) == read, "R query mismatch")
        if (min(p, 1 - p) > threshold) != read:
            require(read == 1, "Unexpected direction of disagreement")
            first.setdefault(key, (t, 5 - used[key], r["pre_read_p"], a))
        used[key] += read
    require(used == Counter({k: int(r["reads_a"]) for k, r in pairs.items()}),
            "Candidate totals disagree with episode evidence")
    require({k: v[0] for k, v in first.items()} == TARGET, "Unexpected first disagreement")
    return first


def extract(archive, meta, candidates):
    """Check sources, then select decisions 48–50 in each affected R episode."""
    cfg = gate.verified(archive.read(meta["path"]), meta["sha256"], "S3A parameters")
    require(json.loads(cfg)["env"]["kwargs_without_sigma"] == meta["parameters"],
            "S3A parameters changed")
    # Also checks the simulator source, original configurations and full step hashes.
    require(gate.extract_candidates(archive) == candidates, "Candidate reconstruction failed")
    source = gate.MANIFEST["sources"]["R-N"]
    output = io.StringIO(newline="")
    writer = csv.DictWriter(output, fieldnames=FIELDS, lineterminator="\n", extrasaction="ignore")
    writer.writeheader()
    used = Counter()
    with gzip.open(io.BytesIO(archive.read(source["steps"])), "rt", encoding="utf-8") as stream:
        for r in csv.DictReader(stream):
            key = int(r["repeat"]), int(r["episode"])
            if key not in TARGET or r["method"] != source["method"]:
                continue
            r["budget_before"] = 5 - used[key]
            used[key] += int(r["measurement_taken"] == "True")
            r["budget_after"] = 5 - used[key]
            if int(r["decision_index"]) >= 48:
                writer.writerow(r)
    return output.getvalue().encode("utf-8")


def audited_rows(raw, first, pairs):
    observed = {}
    for r in rows(raw):
        key = int(r["repeat"]), int(r["episode"])
        t = int(r["decision_index"])
        require((key, t) not in observed and r["env_seed"] == pairs[key]["env_seed"],
                "Duplicate or mismatched scenario")
        observed[key, t] = r
    require(set(observed) == {(k, t) for k in first for t in range(48, 51)}, "Incomplete suffix")
    for key, decision in first.items():
        t = decision[0]
        r = observed[key, t]
        require((t, int(r["budget_before"]), r["P_before_measure"],
                 int(r["proposed_action_raw_P"])) == decision, "Candidate and suffix differ")
        require((r["measurement_taken"], r["true_context_for_diagnostics"],
                 r["proposed_action_raw_P"], r["executed_action"]) == ("True", "1", "2", "3"),
                "Expected an incorrect proposal corrected by the read")
        end = observed[key, 50]
        require(end["terminated"] == "True" and D(end["reward_raw"]) == 0, "Terminal reward")
        print(f"Model {key[0]}, episode {key[1]}, t={t}: action 2 -> 3, "
              f"budget {r['budget_before']} -> {r['budget_after']}, reward {r['reward_raw']}")
    return observed


def outward(lo, hi, precision):
    unit = D(precision)
    return f"[{lo.quantize(unit, rounding=ROUND_FLOOR)}, {hi.quantize(unit, rounding=ROUND_CEILING)}]"


def bound(records, parameters, n, effect):
    k = (3, 73)
    start, later = records[k, 48], records[k, 49]
    p = parameters
    require(p["n_version"] == 0 and p["max_episode_length"] == 50 and
            p["µs"] == [0.1, 0.1] and 0 == p["ρ3"] <= p["ρ1"] <= p["ρ2"],
            "Unexpected reward or horizon assumptions")
    base, step_h, bonus = (D(str(x)) for x in (p["µs"][1], p["εh"], p["ρ2"]))
    # The recorded state features are float32. Allow an upward margin larger
    # than one unit of float32 rounding on [0, 1] when checking disengagement.
    d_upper = D(start["obs_D"]) + D("0.0000001") + 2 * D(str(p["εd"]))
    require(d_upper < D("0.81") < D(str(p["D_threshold"])), "Exit before t=50 possible")
    require(later["executed_action"] == "0" and D(later["reward_raw"]) == base,
            "R must wait at t=49")
    # Both policies send at t=48. H_49 is identical, and the unqueried
    # action 2 misses context 1. Derive z from the raw reward, never rounded H.
    z = D(start["reward_raw"]) - base
    penalty = step_h * bonus
    require(z > penalty == 10, "Unexpected habituation or clipping at the next message")
    # U_T can wait or send at t=49. Its largest possible bonus is z - penalty.
    # The second episode differs only at terminal t=50, when neither earns reward.
    low, high = penalty / n, z / n
    print(f"D after at most two further mismatches < 0.81, checked upper value {d_upper}")
    print(f"t=48: R bonus z = {z}, U_T reward = {base}. At t=49: R waits, "
          f"U_T reward in [{base}, {base + z - penalty}].")
    print(f"Episode 73 R - U_T in [{penalty}, {z}]. Episode 119 difference = 0.")
    print(f"Mean R - N = {effect} from {n} archived pairs")
    print("Mean R - U_T in", outward(low, high, "0.00001"))
    print("Mean U_T - N in", outward(effect - high, effect - low, "0.0001"))
    print("Deterministic bounds on these shared scenarios with unchanged thresholds and free reads.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--research-zip", type=Path, help="Also verify against the original logs")
    args = parser.parse_args()
    meta = json.loads(META.read_bytes())
    pairs, effect = paired_returns()
    candidates = gzip.decompress(gate.CANDIDATES.read_bytes())
    first = first_differences(candidates, pairs)
    if args.research_zip:
        with ZipFile(args.research_zip) as archive:
            raw = extract(archive, meta, candidates)
    else:
        raw = SUFFIX.read_bytes()
    gate.verified(raw, meta["included_csv_sha256"], SUFFIX.name)
    if args.research_zip and SUFFIX.exists():
        require(raw == SUFFIX.read_bytes(), "Bundled suffix differs from source")
    bound(audited_rows(raw, first, pairs), meta["parameters"], len(pairs), effect)
    if args.research_zip and not SUFFIX.exists():
        with SUFFIX.open("xb") as out:
            out.write(raw)


if __name__ == "__main__":
    main()
