#!/usr/bin/env python3
"""Audit the measurement-value prototype from archived simulation records.

This offline check starts with the two returns in each paired future and with
logged formal decisions. It does not load the DQNs or resimulate trajectories.
Requires only the Python 3.9+ standard library.
"""

import csv
import gzip
import hashlib
import json
import math
from collections import Counter, defaultdict
from itertools import groupby
from pathlib import Path
from statistics import fmean, pstdev, stdev

DATA = Path(__file__).resolve().parents[1] / "data" / "value_gate"
R, VALUE, ABLATION = "Dynamic_R", "Value_gate", "Value_gate_no_action"
METHODS = (R, VALUE, ABLATION)
MODELS = range(5)
HORIZON = 51
T975_DF4 = 2.7764451051977987


def require(condition, message):
    if not condition:
        raise ValueError(message)


def close(actual, expected, label):
    if not math.isclose(float(actual), float(expected), rel_tol=1e-12, abs_tol=1e-8):
        raise ValueError(f"{label}: {actual} differs from {expected}")


def read_json(name):
    return json.loads((DATA / name).read_text(encoding="utf-8"))


def read_rows(name):
    opener = gzip.open if name.endswith(".gz") else open
    with opener(DATA / name, "rt", newline="", encoding="utf-8") as stream:
        yield from csv.DictReader(stream)


def indexed(rows, key):
    result = {}
    for row in rows:
        k = key(row)
        require(k not in result, f"Duplicate record {k}")
        result[k] = row
    return result


def check_sources():
    manifest = read_json("provenance.json")
    hashes = manifest["files_sha256"]
    for name, digest in hashes.items():
        require(hashlib.sha256((DATA / name).read_bytes()).hexdigest() == digest,
                f"SHA-256 mismatch for {name}")
    audit = read_json("labels_independent_audit.json")
    require(audit["status"] == "passed" and audit["labels_sha256"] == hashes["training_labels.csv"]
            and audit["pairs_sha256"] == hashes["label_future_pairs.csv.gz"], "Label audit mismatch")
    config = read_json("CONFIG_EXECUTION_FROZEN.json")
    require(config["scope"]["budget_per_episode"] == 1 and config["scope"]["rho_true"] == 0.4
            and config["threshold_selection"]["tolerance_per_episode"] == 0.1
            and config["snapshot_label_generation"]["snapshot_t"] == [5, 25, 45],
            "Unexpected frozen design")
    return config, manifest


def sign(x):
    return (x > 0) - (x < 0)


def centered_ranks(values):
    # Midranks handle tied estimates, including three exact zeros in batch A.
    return [sum(y < x for y in values) + (values.count(x) - len(values)) / 2
            for x in values]


def spearman(pairs):
    x, y = map(centered_ranks, map(list, zip(*pairs)))
    return math.fsum(a*b for a, b in zip(x, y)) / math.sqrt(sum(a*a for a in x) * sum(b*b for b in y))


def snapshot(row):
    return int(row["repeat"]), int(row["episode"]), int(row.get("snapshot_t", row.get("decision_t")))


def check_labels(manifest):
    train = indexed(read_rows("training_labels.csv"), snapshot)
    diag = indexed(read_rows("label_noise_diagnostic.csv"), snapshot)
    require((len(train), len(diag)) == (529, 60), "Incorrect snapshot counts")
    for r in MODELS:
        fit_eps = {e for m, e, _ in train if m == r}
        holdout = {e for m, e, _ in diag if m == r}
        require(len(fit_eps) == 36 and len(holdout) == 4 and fit_eps | holdout == set(range(40)),
                f"Expected a whole-trajectory split in model {r}")

    batches = defaultdict(dict)
    hashes = {}
    for row in read_rows("label_future_pairs.csv.gz"):
        key = r, e, t = snapshot(row)
        batch, j = row["diagnostic_batch"], int(row["future_index"])
        labels = train if batch == "fit" else diag
        require(key in labels and row["fit_eligible"] == str(batch == "fit"), f"Bad split at {key}")
        require(row["snapshot_id"] == f"r{r}-e{e}-t{t}" and row["snapshot_slot"] == labels[key]["snapshot_slot"]
                and hashes.setdefault(key, row["snapshot_sha256"]) == row["snapshot_sha256"],
                f"Inconsistent snapshot metadata at {key}")
        require(j not in batches[key, batch] and 0 <= j < 16, f"Bad future index at {key}")
        delta = float(row["measure_return"]) - float(row["skip_return"])
        close(delta, row["delta_G"], key)
        batches[key, batch][j] = delta
        a, b = int(row["measure_steps"]), int(row["skip_steps"])
        later = json.loads(row["skip_times"])
        require(0 < min(a, b) <= max(a, b) <= HORIZON - t
                and min(a, b) == int(row["shared_exogenous_prefix_steps"])
                and int(row["shared_exogenous_mismatches"]) == 0, f"Branch pairing error at {key}")
        require(json.loads(row["measure_times"]) == [t] and int(row["measure_measurement_count"]) == 1
                and len(later) == int(row["skip_measurement_count"]) <= 1
                and all(t < u < t + b for u in later), f"Branch quota error at {key}")
    expected = {(k, "fit") for k in train} | {(k, b) for k in diag for b in ("A", "B")}
    require(set(batches) == expected and all(len(v) == 16 for v in batches.values())
            and len(set(hashes.values())) == 589, "Incomplete labels or repeated snapshot hashes")

    times = Counter()
    for (r, e, t), row in {**train, **diag}.items():
        slot = row["snapshot_slot"]
        require(t == {"early": 1 + e % 5, "middle": 25, "late": 45}[slot], "Unexpected snapshot time")
        times[str(t)] += 1
    require(times == manifest["timing_discrepancy"]["snapshot_counts_by_t"]
            and sum(times[str(t)] for t in range(1, 5)) == 160, "Timing discrepancy changed")
    print("Snapshot timing differs from the frozen plan (5, 25, 45). Observed counts by t",
          dict(sorted(times.items(), key=lambda x: int(x[0]))), "with 160 early snapshots off plan.")

    fit_signs = Counter()
    for key, row in train.items():
        values = list(batches[key, "fit"].values())
        require(row["snapshot_sha256"] == hashes[key] and row["diagnostic_only"] == "False"
                and int(row["n_futures"]) == 16, f"Bad training metadata at {key}")
        close(fmean(values), row["label_delta_G_mean"], key)
        close(stdev(values), row["label_delta_G_sd"], key)
        fit_signs[sign(fmean(values))] += 1
    require(fit_signs == {-1: 314, 0: 38, 1: 177}, "Training label signs changed")
    print("529 fit snapshots (8,464 paired futures). Training signs −/0/+ = 314/38/177.")

    by_model = defaultdict(list)
    signs = Counter()
    for key, row in diag.items():
        means = []
        for batch in ("A", "B"):
            values = list(batches[key, batch].values())
            means.append(fmean(values))
            close(means[-1], row[f"label_{batch}_mean"], key)
            close(stdev(values) / math.sqrt(len(values)), row[f"label_{batch}_mcse"], key)
            require(sign(means[-1]) == int(row[f"sign_{batch}"]), f"Incorrect diagnostic sign at {key}")
        a, b = map(sign, means)
        require(int(row["sign_agree"]) == int(a == b), f"Incorrect sign agreement at {key}")
        signs[a, b] += 1
        by_model[key[0]].append(means)
    require(signs == {(-1, -1): 28, (1, 1): 4, (-1, 1): 12, (1, -1): 13, (0, -1): 3},
            "Diagnostic sign counts changed")
    ranks = indexed(read_rows("label_noise_rank_stability.csv"), lambda x: int(x["repeat"]))
    correlations = []
    for r in MODELS:
        pairs = by_model[r]
        require(len(pairs) == int(ranks[r]["diagnostic_snapshots"]) == 12, f"Holdout size for model {r}")
        close(fmean(sign(a) == sign(b) for a, b in pairs), ranks[r]["sign_agreement"], r)
        correlations.append(spearman(pairs))
        close(correlations[-1], ranks[r]["spearman_label_rank"], r)
    print("60 holdout snapshots (1,920 paired futures). Signs agree on 32/60 (28 −/−, 4 +/+),"
          " 25 opposite, 3 zero vs negative.")
    print("Within-model Spearman correlations", ", ".join(f"{v:+.6f}" for v in correlations))
    return train


def features(model, raw, action):
    z = [(x - mu) / sd for x, mu, sd in zip(raw, model["mean"], model["scale"])]
    indicators = [int(model["with_action"] and action == i) for i in range(4)]
    return [1.0, *z, *indicators, *(raw[0] * x for x in indicators)]


def predict(model, x):
    return math.fsum(c * v for c, v in zip(model["coef"], x))


def check_fits(train, manifest):
    fits = read_json("fitted_regressors_postaudit.json")
    digest = manifest["files_sha256"]["labels_independent_audit.json"]
    require(fits["fit_after_label_audit"] and fits["label_audit_sha256"] == digest, "Wrong fit source")
    models = indexed(fits["models"], lambda m: (m["repeat"], m["method"]))
    candidates = {}
    for (r, method), model in models.items():
        rows = [x for (m, _, _), x in train.items() if m == r]
        require(model["labels_audit_sha256"] == digest and model["with_action"] == (method == VALUE)
                and model["lambda"] == 1.0 and len(model["coef"]) == 13
                and len(rows) == model["n_snapshots"] == len(model["training_ids"])
                and {x["snapshot_id"] for x in rows} == set(model["training_ids"]), f"Fit metadata {r}/{method}")
        raw = [[float(x[k]) for k in ("P", "H", "D", "tau")] for x in rows]
        for j, col in enumerate(zip(*raw)):
            close(fmean(col), model["mean"][j], "Fit mean")
            close(pstdev(col) or 1.0, model["scale"][j], "Fit scale")
        design = [features(model, values, int(x["a0"])) for x, values in zip(rows, raw)]
        scores = [predict(model, x) for x in design]
        residuals = [y - float(x["label_delta_G_mean"]) for y, x in zip(scores, rows)]
        # A stationary point is the unique ridge solution. The intercept is unpenalized.
        for j, col in enumerate(zip(*design)):
            gradient = math.fsum(v * err for v, err in zip(col, residuals))
            close(gradient, -model["coef"][j] if j else 0.0, f"Ridge equation {r}/{method}/{j}")

        scores.sort()
        grid = {-math.inf, 0.0, math.inf}
        for q in (0.1, 0.25, 0.5, 0.75, 0.9, 1.0):
            position = q * (len(scores) - 1)
            lo, hi = math.floor(position), math.ceil(position)
            grid.add(scores[lo] + (position - lo) * (scores[hi] - scores[lo]))
        candidates[r, method] = sorted(grid)
    require(set(models) == {(r, m) for r in MODELS for m in (VALUE, ABLATION)}, "Missing models")
    return models, candidates


def episode_key(row):
    return int(row["repeat"]), int(row["episode"]), row["method"]


def check_development(candidates):
    groups = defaultdict(lambda: defaultdict(dict))
    seeds = {}
    for row in read_rows("development_candidate_episodes_postaudit.csv"):
        r, e, m = episode_key(row)
        threshold = float(row["threshold"]) if m != R else None
        group = groups[r, m][threshold]
        require(row["phase"] == "development" and e not in group and int(row["measurements"]) in (0, 1)
                and seeds.setdefault((r, e), row["env_seed"]) == row["env_seed"], "Bad development pairing")
        group[e] = row
    require(set(groups) == {(r, m) for r in MODELS for m in METHODS}
            and len(set(seeds.values())) == 150 and all(set(g) == set(range(30))
            for grid in groups.values() for g in grid.values()), "Incomplete development groups")
    frozen = indexed(read_rows("thresholds_frozen_postaudit.csv"), lambda x: (int(x["repeat"]), x["method"]))
    require(set(frozen) == set(candidates), "Incomplete threshold list")
    chosen = {}
    for key, row in frozen.items():
        grid = groups[key]
        require(len(grid) == len(candidates[key]) == int(row["candidate_count"]) == 9, "Bad candidate count")
        for a, b in zip(sorted(grid), candidates[key]):
            close(a, b, "Training quantile threshold")
        target = fmean(int(x["measurements"]) for x in groups[key[0], R][None].values())
        eligible = []
        for threshold, records in grid.items():
            use = fmean(int(x["measurements"]) for x in records.values())
            gap = abs(use - target)
            if gap <= 0.10 + 1e-12:
                ret = fmean(float(x["return_raw"]) for x in records.values())
                eligible.append((-ret, gap, use, -threshold))
        require(eligible and row["status"] == "within_tolerance", f"No matching threshold for {key}")
        _, gap, use, neg_th = min(eligible)
        for field, val in (("threshold", -neg_th), ("dynamic_R_target_use", target),
                           ("development_use", use), ("use_gap", gap)):
            close(val, row[field], field)
        chosen[key] = -neg_th
    print("Verified all 10 ridge solutions and frozen thresholds from 2,850 development episodes.")
    for m in (VALUE, ABLATION):
        print(" ", m, "thresholds", ", ".join(f"{chosen[r, m]:+.6f}" for r in MODELS))
    return chosen, set(seeds.values())


def gate_decision(row, r, method, t, remaining, dynamic, models, thresholds):
    """Recompute the gate using only the pre-measurement observation and logged DQN proposals."""
    p = float(row["obs_u"])
    proposal = int(row["original_gate_proposal_diagnostic"])
    risk = {2: p, 3: 1.0 - p}.get(proposal)
    theta, alpha, beta = (dynamic[name + "_by_model"][r] for name in ("theta", "alpha", "beta"))
    cutoff = min(1, max(0, theta + alpha - beta * (remaining - (HORIZON - t) / HORIZON)))
    close(cutoff, row["dynamic_R_threshold"], "Dynamic R threshold")
    if risk is not None:
        close(risk, row["dynamic_R_risk"], "Dynamic R risk")
    legal = t >= 1 and remaining > 0
    take = legal and risk is not None and risk > cutoff
    require(str(take) == row["dynamic_R_candidate"], "Incorrect Dynamic R proposal")
    if method == R:
        require(not row["value_threshold"] and not row["value_score_delta_G"], "Unexpected R score")
        return take
    model, threshold = models[r, method], thresholds[r, method]
    raw = [p, float(row["obs_H"]), float(row["obs_D"]), float(row["obs_tau"])]
    score = predict(model, features(model, raw, int(row["fixed95_no_measure_action_a0"])))
    close(threshold, row["value_threshold"], "Formal threshold")
    close(score, row["value_score_delta_G"], "Formal ridge score")
    return legal and score > threshold


def check_formal(dynamic, models, thresholds, development_seeds):
    episodes = indexed(read_rows("formal_episodes_postaudit.csv"), episode_key)
    require(set(episodes) == {(r, e, m) for r in MODELS for e in range(50) for m in METHODS},
            "Incomplete three-way formal pairs")
    seen, seeds, contexts, innovations = set(), {}, {}, {}
    n_steps = 0
    for key, rows in groupby(read_rows("formal_steps_postaudit.csv.gz"), episode_key):
        r, e, m = key
        ep = episodes[key]
        require(key not in seen and ep["phase"] == "formal"
                and seeds.setdefault((r, e), ep["env_seed"]) == ep["env_seed"], f"Formal pairing at {key}")
        seen.add(key)
        if m != R:
            close(ep["threshold"], thresholds[r, m], "Formal episode threshold")
        rewards, times, messages = [], [], 0
        for t, row in enumerate(rows):
            require(row["phase"] == "formal" and row["condition"] == "P_medium_noise"
                    and int(row["step"]) == int(row["decision_t"]) == t < HORIZON
                    and row["env_seed"] == ep["env_seed"], f"Formal step order or seed at {key}/{t}")
            context = row["diag_true_C"], row["diag_P"]
            require(contexts.setdefault((r, e, t), context) == context
                    and context == (row["C_diagnostic_only"], row["P_source"])
                    and row["obs_u"] == row["P_policy_before"], f"Shared inputs at {key}/{t}")
            remaining = 1 - len(times)
            take = gate_decision(row, r, m, t, remaining, dynamic, models, thresholds)
            require(row["measurement_taken"] == str(take) and int(row["remaining_before"]) == remaining,
                    f"Measurement decision at {key}/{t}")
            if take:
                times.append(t)
                innovation = row["measurement_z_seed"], row["measurement_z"]
                require(all(innovation) and innovations.setdefault((r, e, t), innovation) == innovation,
                        f"Shared measurement innovation at {key}/{t}")
            else:
                require(row["action"] == row["fixed95_no_measure_action_a0"], f"Unexpected action at {key}/{t}")
            require(int(row["measurement_count_after"]) == len(times) and row["action"] == row["executed_action"],
                    f"Quota or action error at {key}/{t}")
            rewards.append(float(row["reward_raw"]))
            messages += int(row["action"]) != 0
        n = len(rewards)
        n_steps += n
        require(n == int(ep["steps"]) and int(ep["measurements"]) == len(times) <= 1
                and json.loads(ep["measurement_times"]) == times and messages == int(ep["messages"])
                and row["termination_reasons"] == ep["termination_reasons"]
                and ep["strict_early_exit"] == str("disengagement" in ep["termination_reasons"] and n < HORIZON),
                f"Formal episode reconciliation at {key}")
        close(math.fsum(rewards), ep["return_raw"], key)
        close(100 * messages / n, ep["messages_per_100_actual_decisions"], key)
    require(seen == set(episodes) and n_steps == 37028 and len(set(seeds.values())) == 250
            and not (set(seeds.values()) & development_seeds), "Incomplete or overlapping formal scenes")
    print("Verified 250 paired scenarios, 750 episodes and 37,028 decisions. Development seeds are disjoint.")
    return episodes


def timing(a, b):
    left, right = (json.loads(x["measurement_times"]) for x in (a, b))
    if left and right:
        return "same" if left == right else "earlier" if left < right else "later"
    return "Value only" if left else "other only" if right else "neither"


def summarize(episodes):
    reference = read_json("independent_recompute.json")
    for method in METHODS:
        rows = [x for (_, _, m), x in episodes.items() if m == method]
        metrics = {
            "mean_return": fmean(float(x["return_raw"]) for x in rows),
            "measurements_per_episode": fmean(int(x["measurements"]) for x in rows),
            "messages_per_episode": fmean(int(x["messages"]) for x in rows),
            "messages_per_100_decisions": fmean(float(x["messages_per_100_actual_decisions"]) for x in rows),
            "mean_steps": fmean(int(x["steps"]) for x in rows),
            "strict_early_exit_rate": fmean(x["strict_early_exit"] == "True" for x in rows),
        }
        for k, v in metrics.items():
            close(v, reference["methods"][method][k], method + " " + k)
        print(f"{method} mean return {metrics['mean_return']:.3f}, "
              f"measurements/episode {metrics['measurements_per_episode']:.3f}, "
              f"strict early exits {metrics['strict_early_exit_rate']:.1%}")

    contrasts = (
        (R, "R", "primary_value_minus_dynamic_R", (-26.128, -89.878, 37.622), [93, 91, 60, 2, 4]),
        (ABLATION, "no_action", "secondary_value_minus_no_action", (8.179, -9.255, 25.612), [87, 47, 101, 11, 4]),
    )
    for method, suffix, refkey, expected, timing_counts in contrasts:
        differences, use, times = [], [], Counter()
        for r in MODELS:
            pairs = [(episodes[r, e, VALUE], episodes[r, e, method]) for e in range(50)]
            differences.append(fmean(float(a["return_raw"]) - float(b["return_raw"]) for a, b in pairs))
            use.append(fmean(int(a["measurements"]) - int(b["measurements"]) for a, b in pairs))
            times.update(timing(a, b) for a, b in pairs)
            model = reference["per_model"][r]
            close(differences[-1], model["value_minus_" + suffix], f"Model {r} paired return")
            close(use[-1], model["value_measurement_delta_vs_" + suffix], f"Model {r} paired use")
        categories = ("same", "earlier", "later", "Value only", "other only")
        require(times == dict(zip(categories, timing_counts)), "Measurement timing differences changed")
        estimate = fmean(differences)
        radius = T975_DF4 * stdev(differences) / math.sqrt(len(differences))
        interval = (estimate, estimate - radius, estimate + radius)
        for value, field in zip(interval, ("mean", "ci95_low", "ci95_high")):
            close(value, reference[refkey][field], refkey)
        require(tuple(round(x, 3) for x in interval) == expected, "Published interval differs")
        positives = sum(d > 0 for d in differences)
        matched = sum(abs(u) <= 0.10 + 1e-12 for u in use)
        print(f"Value_gate − {method} {estimate:+.3f} [{interval[1]:+.3f}, {interval[2]:+.3f}]"
              f" (descriptive paired 95% t interval, df=4), {positives}/5 positive, {matched}/5 usage matched")
        print("  Model return differences", ", ".join(f"{d:+.3f}" for d in differences))
        print("  Model use differences", ", ".join(f"{u:+.3f}" for u in use))
        print("  Measurement timing", ", ".join(f"{key} {times[key]}" for key in categories))
        if method == R:
            passed = estimate >= 10 and interval[1] > 0 and positives >= 4 and matched >= 4
            require(not passed and positives == 1 and matched == 5, "Primary engineering screen changed")
            print("  Primary engineering screen failed. Only the measurement-use criterion passed.")


def main():
    config, manifest = check_sources()
    train = check_labels(manifest)
    models, candidates = check_fits(train, manifest)
    thresholds, development_seeds = check_development(candidates)
    episodes = check_formal(config["dynamic_R"], models, thresholds, development_seeds)
    summarize(episodes)


if __name__ == "__main__":
    main()
