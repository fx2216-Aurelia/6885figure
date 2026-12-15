#!/usr/bin/env python3
"""Validate paired evidence, recompute report statistics, and plot vector PDFs."""

import argparse
import csv
import hashlib
import json
import math
import os
import statistics
import tempfile
from collections import defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT / "data" / "paired_episode_evidence.csv"
MANIFEST = ROOT / "data" / "evidence_sources.json"
RUN_BASE = Path("part2_stepcount/s3a_same_step_measurement/outputs")
T95_DF4 = 2.7764451051977987

SELECTION = (
    ("R_minus_N", "R − N", "20261213T1800_r_vs_n_formal", "R", "N"),
    ("V_minus_U", "V − U", "20261213T0855_nfuv_matched_use_retry2", "V", "U"),
    ("R_minus_V", "R − V", "20261213T1015_vr_full_episode", "R", "V"),
    ("Vcustom_minus_R", r"$V_{\mathrm{custom}}$ − R", "20261213T1315_vcustom_r_v_formal", "V_custom", "R"),
)
BUDGET_RUN = "20261213T231613_cross_budget_aomdp_karine_retry1"
BUDGET_CONTRAST = "AOMDP_minus_R"
BUDGET_METHODS = ("AOMDP_inspired_Fixed95", "R_Fixed95")
KARINE_CONTRAST = "R_minus_Karine"
KARINE_METHODS = ("R_Fixed95", "Karine_style_PHD_Dueling_DQN")
BUDGETS = (1, 3, 5)
EXPECTED = {
    ("R_minus_N", 5): (110.440, 63.298, 157.582),
    ("V_minus_U", 5): (72.156, 39.835, 104.477),
    ("R_minus_V", 5): (13.191, 4.948, 21.433),
    ("Vcustom_minus_R", 5): (1.400, -11.333, 14.133),
    (BUDGET_CONTRAST, 1): (3.071, -17.866, 24.007),
    (BUDGET_CONTRAST, 3): (0.061, -23.096, 23.217),
    (BUDGET_CONTRAST, 5): (11.046, -21.029, 43.121),
    (BUDGET_CONTRAST, "mean_1_3"): (1.566, -16.104, 19.236),
    (KARINE_CONTRAST, 3): (220.910, 80.808, 361.012),
}
CORRECTION_COLS = ("correction_wrong_custom_to_correct", "correction_wrong_custom_to_wait",
                   "correction_correct_custom_to_wrong")
FIELDS = ("contrast", "run_id", "budget", "repeat", "scenario", "env_seed",
          "method_a", "method_b", "return_a", "return_b", "reads_a", "reads_b",
          "messages_a", "messages_b", "steps_a", "steps_b", "strict_early_exit_a", "strict_early_exit_b",
          *CORRECTION_COLS)


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def load_csv(path):
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def export_pairs(source_root, run_id, contrast, method_names, cross_budget, cap_only=None):
    source = source_root / RUN_BASE / run_id / "formal_episodes.csv"
    paired = defaultdict(dict)
    for row in load_csv(source):
        method = row["method" if cross_budget else "group"]
        if method not in method_names:
            continue
        if cross_budget and row["budget"] == "all":
            if method != KARINE_METHODS[1] or cap_only is None:
                raise ValueError(f"Unexpected unbudgeted comparison episode in {run_id}")
            budget = cap_only
        else:
            budget = int(row["budget"]) if cross_budget else 5
        if cap_only is not None and budget != cap_only:
            continue
        repeat = int(row["repeat"])
        scenario = int(row["scene_index" if cross_budget else "episode"])
        slot = paired[budget, repeat, scenario]
        if method in slot:
            raise ValueError(f"Duplicate source episode for {run_id}, {method}, {budget}, {repeat}, {scenario}")
        slot[method] = row
    result = []
    for (budget, repeat, scenario), slots in sorted(paired.items()):
        if set(slots) != set(method_names):
            raise ValueError(f"Missing paired episode in {run_id}, {budget}, {repeat}, {scenario}")
        first, second = (slots[method] for method in method_names)
        seed_col = "scene_seed" if cross_budget else "env_seed"
        if first[seed_col] != second[seed_col]:
            raise ValueError(f"Unmatched environment seed for {run_id}, {budget}, {repeat}, {scenario}")
        result.append(dict(zip(FIELDS, (contrast, run_id, budget, repeat, scenario, first[seed_col],
                                        *method_names, first["return_raw"], second["return_raw"],
                                        first["measurements"], second["measurements"],
                                        first["messages"], second["messages"], first["steps"], second["steps"],
                                        first["strict_early_exit"], second["strict_early_exit"],
                                        *(first[key] if contrast == "R_minus_N" else "" for key in CORRECTION_COLS)))))
    source_record = {"episode_csv": str(source.relative_to(source_root)),
                     "sha256": sha256(source), "paired_rows": len(result),
                     "methods_a_b": list(method_names)}
    return result, source_record


def export_evidence(source_root):
    all_rows = []
    sources = {}
    specifications = [(run, key, (first, second), False, None) for key, _, run, first, second in SELECTION]
    specifications.extend(((BUDGET_RUN, BUDGET_CONTRAST, BUDGET_METHODS, True, None),
                           (BUDGET_RUN, KARINE_CONTRAST, KARINE_METHODS, True, 3)))
    for run, key, methods, cross_budget, cap_only in specifications:
        rows, source_record = export_pairs(source_root, run, key, methods, cross_budget, cap_only)
        all_rows.extend(rows)
        sources[key] = source_record
    EVIDENCE.parent.mkdir(parents=True, exist_ok=True)
    with EVIDENCE.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(all_rows)
    MANIFEST.write_text(json.dumps({"included_csv_sha256": sha256(EVIDENCE), "sources": sources},
                                    indent=2) + "\n", encoding="utf-8")


def t_interval(model_values):
    if len(model_values) != 5:
        raise ValueError("Expected five model-level estimates")
    mean = statistics.mean(model_values)
    radius = T95_DF4 * statistics.stdev(model_values) / math.sqrt(5)
    return mean, mean - radius, mean + radius


def summarize(rows):
    by_model = defaultdict(list)
    seen = set()
    by_scene_budget = {}
    specs = {key: (run, first, second) for key, _, run, first, second in SELECTION}
    specs[BUDGET_CONTRAST] = (BUDGET_RUN, *BUDGET_METHODS)
    specs[KARINE_CONTRAST] = (BUDGET_RUN, *KARINE_METHODS)
    for row in rows:
        contrast = row["contrast"]
        budget, model, scenario, seed = (int(row[key]) for key in ("budget", "repeat", "scenario", "env_seed"))
        identity = (contrast, budget, model, scenario)
        if identity in seen or (row["run_id"], row["method_a"], row["method_b"]) != specs[contrast]:
            raise ValueError(f"Inconsistent evidence row {identity}")
        if contrast in (BUDGET_CONTRAST, KARINE_CONTRAST):
            known_seed = by_scene_budget.setdefault((model, scenario), seed)
            if known_seed != seed:
                raise ValueError(f"Unpaired budget scenarios for {model}, {scenario}")
        seen.add(identity)
        first, second = float(row["return_a"]), float(row["return_b"])
        reads = int(row["reads_a"]), int(row["reads_b"])
        if not all(math.isfinite(value) for value in (first, second)) or any(n < 0 or n > budget for n in reads):
            raise ValueError(f"Invalid return or read count in {identity}")
        by_model[contrast, budget, model].append((first - second, *reads))

    summary = {}
    main_key = (BUDGET_CONTRAST, "mean_1_3")
    for key in EXPECTED:
        if key == main_key:
            continue
        contrast, budget = key
        n_scenarios = 100 if contrast in (BUDGET_CONTRAST, KARINE_CONTRAST) else 200
        episode_values = [by_model[contrast, budget, model] for model in range(5)]
        if any(len(values) != n_scenarios for values in episode_values):
            raise ValueError(f"Unexpected paired episode count for {key}")
        model_means = [tuple(statistics.mean(metric) for metric in zip(*values)) for values in episode_values]
        mean, lo, hi = t_interval([value[0] for value in model_means])
        match_scope = {"V_minus_U": 4, "R_minus_V": 4, "Vcustom_minus_R": 5}
        matched = sum(abs(value[1] - value[2]) <= .25 + 1e-12 for value in model_means)
        if contrast in match_scope and matched != match_scope[contrast]:
            raise ValueError(f"Use-match count differs from the formal report for {contrast}")
        summary[key] = {"mean": mean, "lo": lo, "hi": hi, "models": 5,
                        "paired_scenarios": 5 * n_scenarios, "model_means": [value[0] for value in model_means],
                        "reads_a": statistics.mean(value[1] for value in model_means),
                        "reads_b": statistics.mean(value[2] for value in model_means),
                        "use_matched_models": matched if contrast in match_scope else ""}
    if len(by_model) != (len(EXPECTED) - 1) * 5:
        raise ValueError("Unexpected contrast, budget, or model entries")
    lower_caps = [summary[BUDGET_CONTRAST, budget] for budget in (1, 3)]
    model_means = [statistics.mean(pair) for pair in zip(*(item["model_means"] for item in lower_caps))]
    mean, lo, hi = t_interval(model_means)
    summary[main_key] = {"mean": mean, "lo": lo, "hi": hi, "models": 5, "paired_scenarios": 500,
                         "model_means": model_means,
                         "reads_a": statistics.mean(item["reads_a"] for item in lower_caps),
                         "reads_b": statistics.mean(item["reads_b"] for item in lower_caps),
                         "use_matched_models": ""}
    for key, expected in EXPECTED.items():
        actual = tuple(summary[key][field] for field in ("mean", "lo", "hi"))
        if any(abs(value - target) > 0.00051 for value, target in zip(actual, expected)):
            raise ValueError(f"Recomputed contrast {key} differs from the formal report: {actual}")
    return summary


def summarize_r_vs_n(rows):
    rn = [row for row in rows if row["contrast"] == "R_minus_N"]
    metrics = {}
    for name, side in (("R", "a"), ("N", "b")):
        messages = sum(int(row[f"messages_{side}"]) for row in rn)
        steps = sum(int(row[f"steps_{side}"]) for row in rn)
        exits = sum(row[f"strict_early_exit_{side}"].lower() == "true" for row in rn)
        reads = sum(int(row[f"reads_{side}"]) for row in rn)
        metrics[name] = {"episodes": len(rn), "total_extra_reads": reads, "total_messages": messages,
                         "total_decisions": steps, "strict_early_exit_count": exits,
                         "messages_per_episode": messages / len(rn),
                         "messages_per_100_decisions": 100 * messages / steps,
                         "strict_early_exit_rate": exits / len(rn)}
    metrics["R"].update({key: sum(int(row[key]) for row in rn) for key in CORRECTION_COLS})
    expected = ((32240, 50711, 10, 3006), (31699, 49767, 44, 0))
    fields = ("total_messages", "total_decisions", "strict_early_exit_count", "total_extra_reads")
    if any(tuple(metrics[name][key] for key in fields) != target for name, target in zip(("R", "N"), expected)):
        raise ValueError("R vs N episode metrics differ from the formal report")
    if [metrics["R"][key] for key in CORRECTION_COLS] != [562, 138, 54]:
        raise ValueError("R vs N correction counts differ from the formal report")
    return metrics


def summarize_read_cost(rows):
    """Revalue the cap-1/3 trajectories with a hypothetical cost per query."""
    low_caps = defaultdict(list)
    for row in rows:
        cap = int(row["budget"])
        if row["contrast"] == BUDGET_CONTRAST and cap in (1, 3):
            low_caps[int(row["repeat"]), cap].append(
                (float(row["return_a"]) - float(row["return_b"]),
                 int(row["reads_a"]) - int(row["reads_b"]))
            )
    effects = {}
    for cost, expected in ((0, 1.566), (5, .216), (10, -1.134)):
        model_values = [
            statistics.mean(statistics.mean(ret - cost * n for ret, n in low_caps[model, cap])
                            for cap in (1, 3))
            for model in range(5)
        ]
        mean, lo, hi = t_interval(model_values)
        if abs(mean - expected) > .00051 or not lo < 0 < hi:
            raise ValueError(f"Read-cost sensitivity differs from the formal report at cost {cost}")
        effects[cost] = {"mean": mean, "lo": lo, "hi": hi}
    return effects


def write_summary(out_dir, summary):
    columns = ("contrast", "budget", "models", "paired_scenarios", "mean", "lo", "hi", "reads_a", "reads_b",
               "use_matched_models")
    with (out_dir / "recomputed_contrasts.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, lineterminator="\n")
        writer.writeheader()
        for (contrast, budget), values in summary.items():
            writer.writerow({"contrast": contrast, "budget": budget,
                             **{key: values[key] for key in columns[2:]}})


def plot(out_dir, summary):
    os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "neurosync-figure-cache"))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    ink, muted, light = "#15232D", "#54636E", "#DDE4E8"
    teal, navy, rust = "#087E81", "#244B6A", "#AF592D"
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "text.color": ink,
                         "axes.labelcolor": ink, "axes.edgecolor": muted, "xtick.color": ink,
                         "ytick.color": ink, "pdf.fonttype": 42, "ps.fonttype": 42,
                         "axes.linewidth": .55, "xtick.major.size": 2.5, "xtick.major.width": .55,
                         "ytick.major.size": 0, "savefig.facecolor": "white"})

    def clean(ax):
        for name in ("top", "right", "left"):
            ax.spines[name].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis="x", color=light, linewidth=.55)
        ax.tick_params(axis="y", pad=6)

    def interval(ax, y, effect, color, filled=True):
        center = effect["mean"]
        ax.errorbar(center, y, xerr=[[center - effect["lo"]], [effect["hi"] - center]],
                    marker="o", markersize=4.3, markerfacecolor=color if filled else "white",
                    markeredgecolor=color, markeredgewidth=.85, color=color, linewidth=1.2,
                    capsize=2, zorder=4)

    fig, ax = plt.subplots(figsize=(3.25, 2.42))
    fig.subplots_adjust(left=.330, right=.983, top=.89, bottom=.285)
    ax.set_xlim(-25, 169)
    ax.set_ylim(-.52, 3.63)
    ax.set_xticks((-25, 0, 50, 100, 150))
    ax.set_yticks((3, 2, 1, 0), [f"{name}  [{i}]" for i, (_, name, *_rest) in enumerate(SELECTION, 1)])
    ax.set_xlabel("Simulated step difference per episode", labelpad=4, fontsize=7.5)
    clean(ax)
    ax.axvline(0, color=muted, linewidth=.8, linestyle=(0, (2.5, 2.1)), zorder=2)
    for y, (key, *_rest) in zip((3, 2, 1, 0), SELECTION):
        effect = summary[key, 5]
        excludes_zero = effect["lo"] > 0 or effect["hi"] < 0
        color = teal if excludes_zero else navy
        interval(ax, y, effect, color, filled=excludes_zero)
        ax.text(effect["mean"], y + .23, f"{effect['mean']:+.1f}", color=color,
                fontsize=7.3, fontweight="medium", ha="center", va="bottom")
    fig.text(.025, .96, "Paired differences by experiment", fontsize=9, fontweight="bold", va="top")
    fig.text(.025, .081, "[1–4] Separate test batches. Each has five frozen models.", fontsize=6.65, color=muted)
    fig.text(.025, .036, "Bars show descriptive 95% paired t intervals.", fontsize=6.65, color=muted)
    fig.savefig(out_dir / "selection_effects.pdf", metadata={"Title": "Paired acquisition comparisons"})
    plt.close(fig)

    fig, (left, right) = plt.subplots(1, 2, figsize=(6.75, 2.62), gridspec_kw={"width_ratios": [1.05, 1]})
    fig.subplots_adjust(left=.102, right=.965, top=.80, bottom=.25, wspace=.30)
    positions = (2, 1, 0)
    left.set_title("AOMDP-inspired minus R + Fixed95", loc="left", fontsize=9, fontweight="bold", pad=7)
    right.set_title("Actual extra reads", loc="left", fontsize=9, fontweight="bold", pad=7)
    left.set_xlim(-32, 48)
    left.set_xticks((-30, -20, -10, 0, 10, 20, 30, 40))
    left.set_xlabel("Difference in simulated steps per episode", labelpad=4, fontsize=8)
    left.set_ylabel("Read cap", labelpad=4, fontsize=8)
    left.set_yticks(positions, [str(budget) for budget in BUDGETS])
    right.set_xlim(0, 5.3)
    right.set_xticks(range(6))
    right.set_yticks(positions, [str(budget) for budget in BUDGETS])
    right.tick_params(labelleft=False)
    right.set_xlabel("Mean extra reads per episode", labelpad=4, fontsize=8)
    for ax in (left, right):
        ax.set_ylim(-.53, 2.52)
        clean(ax)
    left.axvline(0, color=muted, linewidth=.8, linestyle=(0, (2.5, 2.1)), zorder=2)
    for y, budget in zip(positions, BUDGETS):
        effect = summary[BUDGET_CONTRAST, budget]
        interval(left, y, effect, navy, filled=False)
        left.text(effect["mean"], y + .245, f"{effect['mean']:+.2f}", va="center", ha="center",
                  color=navy, fontsize=8, fontweight="medium")
        right.vlines(budget, y - .26, y + .23, color=muted, linewidth=1, linestyle=(0, (1.8, 1.3)), zorder=2)
        right.plot([effect["reads_b"], effect["reads_a"]], [y - .11, y + .11], color=light, linewidth=1, zorder=2)
        right.scatter(effect["reads_b"], y - .11, s=19, color=teal, marker="o", zorder=5)
        right.scatter(effect["reads_a"], y + .11, s=21, color=rust, marker="D", zorder=5)
        right.text(effect["reads_b"] - .10, y - .11, f"{effect['reads_b']:.2f}", va="center", ha="right",
                   color=teal, fontsize=7)
        right.text(effect["reads_a"] + .10, y + .11, f"{effect['reads_a']:.2f}", va="center", ha="left",
                   color=rust, fontsize=7, bbox={"facecolor": "white", "edgecolor": "none", "pad": .25})
    handles = [Line2D([0], [0], marker="o", color="none", markerfacecolor=teal, markeredgecolor=teal,
                      markersize=4.5, label="R + Fixed95"),
               Line2D([0], [0], marker="D", color="none", markerfacecolor=rust, markeredgecolor=rust,
                      markersize=4.4, label="AOMDP-inspired"),
               Line2D([0], [0], color=muted, linestyle=(0, (1.8, 1.3)), linewidth=1, label="Read cap")]
    fig.legend(handles=handles, loc="upper right", bbox_to_anchor=(.968, .996), ncol=3, frameon=False,
               handlelength=1.15, columnspacing=1.08, fontsize=7.2)
    main = summary[BUDGET_CONTRAST, "mean_1_3"]
    fig.text(.030, .065,
             "Primary (caps 1 and 3, equal weight): "
             f"{main['mean']:+.2f} [{main['lo']:.2f}, +{main['hi']:.2f}]. "
             "Bars show descriptive 95% paired t intervals across five models.", fontsize=7.25, color=muted)
    fig.savefig(out_dir / "budget_effects.pdf", metadata={"Title": "Reward and read use across sensing budgets"})
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--extract-from", type=Path, help="Refresh compact evidence from the original repository root")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "figures", help="Output directory for PDFs and statistics")
    parser.add_argument("--check-only", action="store_true", help="Validate and print statistics without writing PDFs or CSV")
    args = parser.parse_args()
    if args.extract_from:
        export_evidence(args.extract_from.resolve())
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    if sha256(EVIDENCE) != manifest["included_csv_sha256"]:
        raise ValueError("Included evidence CSV does not match its recorded checksum")
    rows = load_csv(EVIDENCE)
    summary = summarize(rows)
    rn_metrics = summarize_r_vs_n(rows)
    cost_sensitivity = summarize_read_cost(rows)
    for (contrast, budget), values in summary.items():
        print(f"{contrast}, cap {budget}: {values['mean']:+.3f} [{values['lo']:.3f}, {values['hi']:.3f}]; "
              f"mean reads {values['reads_a']:.3f} / {values['reads_b']:.3f}")
    if not args.check_only:
        args.out_dir.mkdir(parents=True, exist_ok=True)
        write_summary(args.out_dir, summary)
        (args.out_dir / "recomputed_r_vs_n_metrics.json").write_text(json.dumps(rn_metrics, indent=2) + "\n",
                                                                    encoding="utf-8")
        (args.out_dir / "recomputed_read_cost.json").write_text(json.dumps(cost_sensitivity, indent=2) + "\n",
                                                                encoding="utf-8")
        plot(args.out_dir, summary)
    print(f"R vs N auxiliary metrics: {json.dumps(rn_metrics)}")
    print(f"Read-cost sensitivity: {json.dumps(cost_sensitivity)}")


if __name__ == "__main__":
    main()
