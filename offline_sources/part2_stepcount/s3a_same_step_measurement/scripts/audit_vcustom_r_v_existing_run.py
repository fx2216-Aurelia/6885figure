#!/usr/bin/env python3
"""Linear-time audit of already-written V_custom/R/V formal CSVs; runs no policies."""
import argparse, csv, gzip, json, math
from collections import defaultdict
from pathlib import Path

GROUPS = ("V_custom", "R", "V")
PAIRS = (("V_custom", "R"), ("V_custom", "V"), ("V", "R"))
T95_DF4 = 2.7764451051977987

def read_csv(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))

def mean(xs): return sum(xs) / len(xs)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir", type=Path)
    args = ap.parse_args()
    out = args.run_dir.resolve()
    ep_path, step_path, pair_path = out/"formal_episodes.csv", out/"formal_steps.csv.gz", out/"paired_episode_comparisons.csv"
    if not all(p.is_file() for p in (ep_path, step_path, pair_path)):
        raise SystemExit("formal CSV missing; refusing to infer or rerun")
    episodes, pairs = read_csv(ep_path), read_csv(pair_path)
    step_reward, step_measure, step_keys, step_row_count = defaultdict(float), defaultdict(int), set(), 0
    with gzip.open(step_path, "rt", newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            step_row_count += 1
            key = (int(row["repeat"]), int(row["episode"]), row["group"])
            step_keys.add(key)
            step_reward[key] += float(row["reward_raw"])
            step_measure[key] += int(row["measurement_taken"].lower() == "true")
    ep_keys = {(int(r["repeat"]), int(r["episode"]), r["group"]) for r in episodes}
    row_reconcile = all(
        abs(step_reward[k] - float(r["return_raw"])) < 1e-8 and step_measure[k] == int(r["measurements"])
        for r in episodes for k in [(int(r["repeat"]), int(r["episode"]), r["group"])])
    pair_keys = {(int(r["repeat"]), int(r["episode"])) for r in pairs}
    unique_episodes = {(int(r["repeat"]), int(r["episode"])) for r in episodes}
    complete_groups = all(sum(r["group"] == g for r in episodes) == 1000 for g in GROUPS)
    expected_all = {(rep, ep, g) for rep in range(5) for ep in range(200) for g in GROUPS}
    checks = {
        "formal_episode_rows_3000": len(episodes) == 3000,
        "formal_pair_rows_1000": len(pairs) == 1000,
        "all_five_repeats_and_200_episodes_present": unique_episodes == {(rep, ep) for rep in range(5) for ep in range(200)},
        "exactly_three_groups_per_episode": ep_keys == expected_all and complete_groups,
        "step_reward_and_measurement_reconcile": row_reconcile and step_keys == ep_keys,
        "paired_keys_match_episode_keys": pair_keys == unique_episodes,
        "protection_record_passed": (lambda d: not d["changed"] and not d["missing"] and d["git_index_unchanged"] and d["staged_patch_unchanged"])(json.load(open(out/"protection_after.json", encoding="utf-8"))),
        "no_training_or_model_updates": json.load(open(out/"runtime_manifest.json", encoding="utf-8"))["training_steps"] == 0 and json.load(open(out/"runtime_manifest.json", encoding="utf-8"))["model_updates"] == 0,
    }
    result = {"status": "passed" if all(checks.values()) else "failed", "method": "single-pass keyed reconciliation from existing CSVs; no model loading, policy execution, or simulation", "counts": {"episodes":len(episodes), "unique_episode_pairs":len(unique_episodes), "step_keys":len(step_keys), "steps":sum(step_measure.values()), "paired_rows":len(pairs)}, "checks":checks, "pairwise_model_level_ci_recomputed_from_saved_pair_csv":{}}
    for a,b in PAIRS:
        diffs=[]
        for rep in range(5):
            vals=[float(r[f"{a}_return_raw"])-float(r[f"{b}_return_raw"]) for r in pairs if int(r["repeat"])==rep]
            if len(vals)!=200: checks[f"{a}-{b}_repeat_{rep}_has_200_pairs"]=False
            diffs.append(mean(vals))
        m=mean(diffs); sd=math.sqrt(sum((x-m)**2 for x in diffs)/4)
        result["pairwise_model_level_ci_recomputed_from_saved_pair_csv"][f"{a}-{b}"]={"per_repeat_mean_differences":diffs,"mean":m,"ci95":[m-T95_DF4*sd/math.sqrt(5),m+T95_DF4*sd/math.sqrt(5)]}
    result["status"] = "passed" if all(checks.values()) else "failed"
    result["counts"] = {"episodes":len(episodes), "unique_episode_pairs":len(unique_episodes), "step_keys":len(step_keys), "step_rows":step_row_count, "measurement_events":sum(step_measure.values()), "paired_rows":len(pairs)}
    path=out/"recovery_audit_linear_v2.json"
    if path.exists(): raise SystemExit(f"refusing to overwrite {path}")
    path.write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(result,ensure_ascii=False,indent=2))
    if result["status"] != "passed": raise SystemExit(1)

if __name__ == "__main__": main()
