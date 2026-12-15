#!/usr/bin/env python3
"""Recompute and plot the audited same-budget snapshot selection experiment."""

import argparse
import csv
import gzip
import hashlib
import json
import math
import os
import statistics
import tempfile
from collections import Counter, defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "mechanism_selected_snapshots.csv"
MANIFEST = ROOT / "data" / "mechanism_source_manifest.json"
RUN_ID = "20261214T1205_r_selection_mechanism_formal"
T95_DF4 = 2.7764451051977987
GROUPS = dict(zip(("A_any_snapshot_random", "B_custom_random", "C_custom_risk_ranked"), "ABC"))
CORRECTIONS = ("wrong_to_correct", "wrong_to_wait", "correct_to_wrong")
CONTRASTS = (("C", "B"), ("B", "A"), ("C", "A"))
EXPECTED = ((1.307, -14.663, 17.276), (-3.459, -18.014, 11.097), (-2.152, -24.392, 20.088))
FIELDS = ("repeat", "pool", "group", "snapshot_id", "target_t", "gate_action", "controller_action", "simulated_context",
          "gate_risk", "futures", "measure_minus_skip", *CORRECTIONS)


def read_csv(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def export(run):
    if run.name != RUN_ID:
        raise ValueError(f"Use the audited run {RUN_ID}")
    audit = json.loads((run / "formal_independent_audit.json").read_text(encoding="utf-8"))
    if not audit["all_checks_passed"]:
        raise ValueError("Source replay audit did not pass")
    frozen_seeds = run / "seed_manifest_frozen.csv.gz"
    seed_audit = json.loads((run / "seed_audit_prerun.json").read_text(encoding="utf-8"))
    seed_records = read_csv(frozen_seeds)
    values = {int(row["seed"]) for row in seed_records}
    if len(values) != len(seed_records) or len(values) != 14415 or seed_audit["historical_overlap_after"] != 0:
        raise ValueError("Source frozen seed audit differs from the delivered record")
    old_known_collisions = {2030441859: 2929160066, 1800208434: 3418634655}
    replacements = {row["old_seed"]: row["new_seed"] for row in seed_audit["collision_replacements"]}
    for old, new in old_known_collisions.items():
        if old in values or new not in values or replacements[old] != new:
            raise ValueError("Source frozen manifest does not reflect known seed replacements")
    snapshots = {row["snapshot_id"]: row for row in read_csv(run / "snapshot_incremental_returns.csv")}
    if len(snapshots) != 196:
        raise ValueError("Unexpected number of union snapshots")
    pairs = defaultdict(dict)
    for row in read_csv(run / "branch_results.csv"):
        key = (row["snapshot_id"], int(row["future_index"]))
        if row["branch"] in pairs[key]:
            raise ValueError(f"Duplicate replay row for {key}")
        pairs[key][row["branch"]] = row
    replay = defaultdict(list)
    for (snapshot_id, future), arms in pairs.items():
        snapshot = snapshots[snapshot_id]
        measure, skip = arms["measure"], arms["skip"]
        if (len(arms) != 2 or measure["seed_tuple_sha256"] != skip["seed_tuple_sha256"]
                or int(skip["first_actual_action"]) != int(snapshot["controller_reference_action"])):
            raise ValueError(f"Mismatched replay branches at {snapshot_id}, future {future}")
        baseline, changed = int(skip["first_actual_action"]), int(measure["first_actual_action"])
        right = int(snapshot["true_C_diagnostic_only"]) + 2
        wrong = baseline in (2, 3) and baseline != right
        gain = float(measure["return_raw_from_t"]) - float(skip["return_raw_from_t"])
        replay[snapshot_id].append((gain, wrong and changed == right, wrong and changed == 0,
                                   baseline == right and changed in (2, 3) and changed != right))

    rows = []
    for snapshot_id, snapshot in snapshots.items():
        futures = replay[snapshot_id]
        gain = statistics.mean(row[0] for row in futures)
        if len(futures) != 20 or abs(gain - float(snapshot["measure_minus_skip_mean_return"])) > 1e-9:
            raise ValueError(f"Snapshot gain does not reconcile at {snapshot_id}")
        corrections = [sum(row[i] for row in futures) for i in range(1, 4)]
        for membership in snapshot["selected_by"].split("|"):
            rows.append(dict(zip(FIELDS, (snapshot["repeat"], snapshot["pool"], GROUPS[membership], snapshot_id,
                                          snapshot["target_t"], snapshot["gate_action"], snapshot["controller_reference_action"],
                                          snapshot["true_C_diagnostic_only"], snapshot["gate_risk"], len(futures), gain,
                                          *corrections))))
    rows.sort(key=lambda row: (int(row["repeat"]), int(row["pool"]), row["group"], row["snapshot_id"]))
    with DATA.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    sources = ("snapshot_incremental_returns.csv", "branch_results.csv", "per_pool_results.csv", "per_model_results.csv",
               "formal_independent_audit.json", "seed_audit_prerun.json", "seed_manifest_frozen.csv.gz")
    manifest = {"run_id": RUN_ID, "included_csv_sha256": sha256(DATA),
                "source_sha256": {name: sha256(run / name) for name in sources},
                "unique_snapshots": len(snapshots), "branch_pairs": len(pairs), "selected_memberships": len(rows),
                "frozen_seeds": len(values), "frozen_seed_replacements": len(replacements),
                "known_collision_replacements_verified": old_known_collisions,
                "overlap_with_audited_history": seed_audit["historical_overlap_after"],
                "historical_read_failures": seed_audit["history_read_failures"]}
    MANIFEST.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


def analyze(rows):
    groups = defaultdict(list)
    action_counts = {group: Counter() for group in "ABC"}
    diag = {group: Counter() for group in "ABC"}
    for row in rows:
        group = row["group"]
        key = (int(row["repeat"]), int(row["pool"]), group)
        groups[key].append(row)
        action, right = int(row["controller_action"]), int(row["simulated_context"]) + 2
        category = {0: "wait", 1: "general"}.get(action, "correct" if action == right else "wrong")
        action_counts[group][category] += 1
        diag[group]["gate_controller_agree"] += action == int(row["gate_action"])
        diag[group]["futures"] += int(row["futures"])
        if category in ("wrong", "correct"):
            diag[group][f"initial_{category}_futures"] += int(row["futures"])
        for name in CORRECTIONS:
            diag[group][name] += int(row[name])
    if len(rows) != 225 or len(groups) != 75 or any(len({row["snapshot_id"] for row in selected}) != 3
                                                     for selected in groups.values()):
        raise ValueError("Expected three unique selected snapshots per group in all 25 pools")
    effects = []
    for (a, b), expected in zip(CONTRASTS, EXPECTED):
        model_deltas = []
        for repeat in range(5):
            within = []
            for pool in range(5):
                first, second = [statistics.mean(float(row["measure_minus_skip"]) for row in groups[repeat, pool, group])
                                 for group in (a, b)]
                within.append(first - second)
            model_deltas.append(statistics.mean(within))
        mean = statistics.mean(model_deltas)
        half = T95_DF4 * statistics.stdev(model_deltas) / math.sqrt(5)
        lo, hi = mean - half, mean + half
        if any(abs(actual - reported) > .00051 for actual, reported in zip((mean, lo, hi), expected)):
            raise ValueError(f"Recomputed contrast {a}−{b} differs from report")
        effects.append({"contrast": f"{a}−{b}", "models": model_deltas, "mean": mean, "lo": lo, "hi": hi})
    return {"effects": effects, "controller_action_counts": action_counts, "correction_diagnostics": diag}


def plot(summary, output):
    os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "neurosync-figure-cache"))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    ink, slate, grid = "#15232D", "#54636E", "#DDE4E8"
    navy, blue, green, rust = "#244B6A", "#64869D", "#3B8C86", "#BD693C"
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "text.color": ink,
                         "axes.labelcolor": ink, "axes.edgecolor": slate, "xtick.color": ink,
                         "ytick.color": ink, "pdf.fonttype": 42, "axes.linewidth": .55,
                         "xtick.major.size": 2.5, "xtick.major.width": .55, "ytick.major.size": 0})
    fig, (left, right) = plt.subplots(1, 2, figsize=(6.75, 2.74), gridspec_kw={"width_ratios": (1.04, 1)})
    fig.subplots_adjust(left=.105, right=.968, top=.748, bottom=.285, wspace=.32)
    fig.text(.028, .950, "A", fontweight="bold", color=navy, fontsize=10)
    fig.text(.068, .950, "One-read value by selection rule", fontweight="bold", fontsize=10)
    fig.text(.508, .950, "B", fontweight="bold", color=navy, fontsize=10)
    fig.text(.548, .950, "What the controller proposed", fontweight="bold", fontsize=10)
    for ax in (left, right):
        for edge in ("top", "right", "left"):
            ax.spines[edge].set_visible(False)
        ax.set_ylim(-.50, 2.60)
        ax.set_yticks((2, 1, 0))
        ax.tick_params(axis="y", pad=5)
        ax.set_axisbelow(True)
        ax.grid(axis="x", color=grid, linewidth=.55)

    left.set_xlim(-29, 29)
    left.set_xticks((-25, -15, -5, 0, 5, 15, 25))
    left.set_yticklabels(("C − B", "B − A", "C − A"))
    left.set_xlabel("Difference in simulated suffix steps", labelpad=5)
    left.axvline(0, color=slate, linewidth=.75, linestyle=(0, (2.5, 2)), zorder=2)
    for y, effect in zip((2, 1, 0), summary["effects"]):
        mean = effect["mean"]
        left.scatter(effect["models"], [y - .16 + j * .035 for j in range(5)], s=12, color=blue,
                     alpha=.74, linewidth=0, zorder=4)
        left.errorbar(mean, y + .18, xerr=[[mean - effect["lo"]], [effect["hi"] - mean]],
                      fmt="D", markersize=4.1, markerfacecolor="white", markeredgewidth=1.0, capsize=2.5,
                      linewidth=1.05, color=navy, zorder=5)
        left.text(mean + .34, y + .40, f"{mean:+.2f}", va="center", ha="left", color=navy,
                  fontweight="medium", fontsize=7.25)

    right.set_xlim(0, 79)
    right.set_xticks((0, 15, 30, 45, 60, 75))
    right.set_yticklabels(("A", "B", "C"))
    right.set_xlabel("Selected snapshots (75 per rule)", labelpad=5)
    segments = (("wait", blue, "Wait"), ("correct", green, "Correct tailored"), ("wrong", rust, "Wrong tailored"))
    for y, group in zip((2, 1, 0), "ABC"):
        counts = summary["controller_action_counts"][group]
        if counts["general"] or sum(counts.values()) != 75:
            raise ValueError("Unexpected controller action support in snapshot panel")
        start = 0
        for kind, color, _ in segments:
            n = counts[kind]
            right.barh(y, n, height=.47, left=start, color=color, zorder=3)
            right.text(start + n / 2 if n >= 7 else start + n + .8, y, str(n), va="center",
                       ha="center" if n >= 7 else "left", color="white" if n >= 7 else ink, fontsize=7.3)
            start += n
    fig.legend(handles=[Patch(facecolor=color, label=label) for _, color, label in segments], loc="upper right",
               bbox_to_anchor=(.970, .891), ncol=3, frameon=False, fontsize=7.0, handlelength=1, columnspacing=1)
    fig.legend(handles=[plt.Line2D([0], [0], marker="o", linestyle="none", markersize=3.7, color=blue,
                                  label="Frozen-model mean"),
                        plt.Line2D([0], [0], marker="D", markerfacecolor="white", color=navy, markersize=3.5,
                                  linewidth=1, label="Mean and descriptive 95% CI")],
               loc="upper left", bbox_to_anchor=(.063, .891), ncol=2, frameon=False, fontsize=7.0,
               handlelength=1.15, columnspacing=.8)
    fig.text(.028, .085, "A  Random across reached points     B  Random among tailored gate proposals"
             "     C  Highest-risk tailored proposals", fontsize=7.05, color=slate)
    fig.text(.028, .038, "Effects average pools within each model. Panel B uses the reminder controller's separate"
             " pre-read action and the simulated context.", fontsize=7.05, color=slate)
    fig.savefig(output, metadata={"Title": "Same-budget decomposition of reading selection"})
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--extract-from", type=Path, help="Refresh compact evidence from the original audited run directory")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "figures")
    parser.add_argument("--check-only", action="store_true", help="Verify the evidence and print statistics without plotting")
    args = parser.parse_args()
    if args.extract_from:
        export(args.extract_from.resolve())
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    if sha256(DATA) != manifest["included_csv_sha256"]:
        raise ValueError("Included mechanism CSV does not match its recorded checksum")
    summary = analyze(read_csv(DATA))
    payload = json.dumps(summary, indent=2) + "\n"
    print(payload, end="")
    if not args.check_only:
        args.out_dir.mkdir(parents=True, exist_ok=True)
        plot(summary, args.out_dir / "mechanism.pdf")
        (args.out_dir / "mechanism_recomputed_summary.json").write_text(payload, encoding="utf-8")


if __name__ == "__main__":
    main()
