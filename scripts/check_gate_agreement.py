#!/usr/bin/env python3
"""Check pointwise gate agreement on archived R histories and two secondary analyses."""

import argparse
import csv
import gzip
import hashlib
import io
import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from reproduce_evidence import t_interval


DATA = Path(__file__).resolve().parents[1] / "data"
CANDIDATES = DATA / "gate_candidates.csv.gz"
MANIFEST = json.loads((DATA / "gate_sources.json").read_text(encoding="utf-8"))
THRESHOLDS = MANIFEST["thresholds_by_model"]
FIELDS = ("study", "cap", "model", "episode", "t", "gate_action", "pre_read_p", "read")


def verified(data, expected, name):
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError(f"Checksum mismatch for {name}")
    return data


def extract_candidates(archive):
    """Reconstruct eligibility before the query from every step in the logged R arm."""
    simulator = MANIFEST["simulator"]
    if simulator["path"] in archive.namelist():
        verified(archive.read(simulator["path"]), simulator["sha256"], simulator["path"])
    else:
        # The public log archive carries the pinned upstream checksum list.
        member = "part2_stepcount/upstream/SHA256SUMS"
        entries = {path: sha for sha, path in (line.split(None, 1)
                   for line in archive.read(member).decode("utf-8").splitlines())}
        if entries.get("StepCountJITAI/envs.py") != simulator["sha256"]:
            raise ValueError("Upstream simulator digest differs from the recorded revision")
        print("Verified pinned simulator digest in manifest. Source is obtained separately.")
    output = io.StringIO(newline="")
    writer = csv.writer(output, lineterminator="\n")
    writer.writerow(FIELDS)
    for study, source in MANIFEST["sources"].items():
        path = source["steps"]
        compressed = verified(archive.read(path), source["steps_sha256"], path)
        config_path = source["config"]
        config = json.loads(verified(archive.read(config_path), source["config_sha256"], config_path))
        independent = study == "R-N"
        if independent:
            gate = config["groups"]["R"]
            thresholds = gate["thresholds_model_0_to_4"]
        else:
            thresholds = config["methods"]["R_Fixed95"]["thresholds"]
        if thresholds != THRESHOLDS:
            raise ValueError(f"Frozen thresholds differ in {config_path}")

        used = Counter()
        next_t = Counter()
        with gzip.open(io.BytesIO(compressed), "rt", encoding="utf-8", newline="") as stream:
            for row in csv.DictReader(stream):
                if row["method"] != source["method"]:
                    continue
                model = int(row["repeat"])
                if independent:
                    cap = gate["measurement_cap_per_episode"]
                    episode, t = int(row["episode"]), int(row["decision_index"])
                    proposal = int(row["proposed_action_raw_P"])
                    probability = row["P_before_measure"]
                    reward = float(row["reward_raw"])
                    if not 0 <= reward <= 200.1 or (t == 50 and reward != 0):
                        raise ValueError("Raw reward conflicts with the R-N simulator assumptions")
                else:
                    cap = int(row["budget"])
                    episode, t = int(row["scene_index"]), int(row["decision_t"])
                    proposal = int(row["gate_diagnostic_action"])
                    # P_policy_input can already include the second read.
                    probability = row["obs_u"]
                key = (cap, model, episode)
                if next_t[key] != t:
                    raise ValueError(f"Missing or duplicate step at {study} {key} t={t}")
                next_t[key] += 1
                read = {"True": 1, "False": 0}[row["measurement_taken"]]
                eligible = t >= 1 and used[key] < cap and proposal in (2, 3)
                if eligible:
                    writer.writerow((study, cap, model, episode, t, proposal, probability, read))
                elif read:
                    raise ValueError(f"Ineligible query at {study} {key} t={t}")
                used[key] += read
                if not independent and int(row["measurement_count_after"]) != used[key]:
                    raise ValueError(f"Read count mismatch at {key} t={t}")
        if len(next_t) != source["episodes"]:
            raise ValueError(f"Unexpected episode count for {study}")
    return output.getvalue().encode("utf-8")


def agreement(data):
    verified(data, MANIFEST["uncompressed_csv_sha256"], CANDIDATES.name)
    counts = defaultdict(Counter)
    disagreements = []
    primary_episodes = set()
    for row in csv.DictReader(io.StringIO(data.decode("utf-8"))):
        if row["study"] == "R-N":
            primary_episodes.add((int(row["model"]), int(row["episode"])))
        threshold = THRESHOLDS[int(row["model"])]
        p = float(row["pre_read_p"])
        risk = {2: p, 3: 1 - p}[int(row["gate_action"])]
        uncertainty = min(p, 1 - p)
        observed = int(row["read"])
        if (risk > threshold) != observed:
            raise ValueError(f"Failed to reconstruct original query at {row}")
        alternative = uncertainty > threshold
        count = counts[row["study"], int(row["cap"])]
        count["eligible"] += 1
        count["risk_reads"] += observed
        count["uncertainty_reads"] += alternative
        count["proposal_opposes_modal_context"] += risk > uncertainty
        count["reads_at_t50"] += int(row["t"]) == 50 and observed
        count["different"] += observed != alternative
        if observed != alternative:
            disagreements.append((row["study"], int(row["model"]), int(row["episode"]), int(row["t"])))
            print("Disagreement:", row)
    if disagreements != [("R-N", 3, 73, 48), ("R-N", 3, 119, 50)]:
        raise ValueError("The recorded disagreement locations did not reproduce")
    primary = counts["R-N", 5]
    if primary["proposal_opposes_modal_context"] != 115 or primary["reads_at_t50"] != 45:
        raise ValueError("Unexpected proposal or final-decision count")
    print("Pointwise decisions on observed R histories, using the same frozen threshold:")
    for (study, cap), count in counts.items():
        print(f"{study} cap={cap}", dict(count))
    if primary_episodes != {(i, j) for i in range(5) for j in range(200)}:
        raise ValueError("The candidate export must cover all 1,000 primary episodes")
    # With deterministic policies and common innovations the histories coincide
    # until the first different query. Terminal t=50 pays zero and reads are free.
    first_difference = {}
    for study, model, episode, t in disagreements:
        if study == "R-N":
            first_difference.setdefault((model, episode), t)
    reward_slots = sum(50 - t for t in first_difference.values())
    bound = reward_slots * 200.1 / len(primary_episodes)
    print(f"R vs U_T finite-sample absolute mean return bound on the R-N evaluation batch: "
          f"{reward_slots} x 200.1 / {len(primary_episodes)} = {bound:.4f}")


def three_arm_contrast():
    data = (DATA / "scoring_ablation_episodes.csv").read_bytes()
    manifest = json.loads((DATA / "scoring_ablation_sources.json").read_text())
    verified(data, manifest["evidence_sha256"], "scoring ablation")
    pairs = defaultdict(dict)
    for row in csv.DictReader(io.StringIO(data.decode("utf-8"))):
        pairs[int(row["repeat"]), row["env_seed"]][row["group"]] = float(row["return_raw"])
    by_model = defaultdict(list)
    for (model, _), arms in pairs.items():
        by_model[model].append(arms["R"] - arms["V"])
    if len(pairs) != 1000 or any(len(by_model[i]) != 200 for i in range(5)):
        raise ValueError("Expected 200 matched scenes per model in the three-arm study")
    estimate, low, high = t_interval([mean(by_model[i]) for i in range(5)])
    print(f"Three-arm study R - V: {estimate:+.4f} [{low:.4f}, {high:.4f}]")


def single_read_gains():
    data = (DATA / "mechanism_selected_snapshots.csv").read_bytes()
    manifest = json.loads((DATA / "mechanism_source_manifest.json").read_text())
    verified(data, manifest["included_csv_sha256"], "mechanism snapshots")
    pools = defaultdict(list)
    for row in csv.DictReader(io.StringIO(data.decode("utf-8"))):
        key = (row["group"], int(row["repeat"]), int(row["pool"]))
        pools[key].append(float(row["measure_minus_skip"]))
    if len(pools) != 75 or any(len(values) != 3 for values in pools.values()):
        raise ValueError("Expected three selections per rule in each of 25 pools")
    for rule in "ABC":
        models = [mean(mean(pools[rule, i, j]) for j in range(5)) for i in range(5)]
        print(f"One-read gain {rule}: {mean(models):+.4f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--research-zip", type=Path, help="Rebuild the compact CSV from the research ZIP")
    args = parser.parse_args()
    if args.research_zip:
        with ZipFile(args.research_zip) as archive:
            data = extract_candidates(archive)
    else:
        data = gzip.decompress(CANDIDATES.read_bytes())
    agreement(data)
    three_arm_contrast()
    single_read_gains()
    if args.research_zip:
        with TemporaryDirectory(dir=DATA) as tmp:
            candidate = Path(tmp) / CANDIDATES.name
            candidate.write_bytes(gzip.compress(data, mtime=0))
            candidate.replace(CANDIDATES)


if __name__ == "__main__":
    main()
