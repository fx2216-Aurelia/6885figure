#!/usr/bin/env python3
"""Plot held-out return and read use from the archived model-level summaries."""

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


NAVY = "#1D3F66"
TEAL = "#12877B"
AMBER = "#C8792A"
GRAY = "#5E6B78"
GRID = "#E3E8EC"
T95 = 2.7764451051977987  # Two-sided Student-t critical value, 4 degrees of freedom.
CAPS = (1, 3, 5)
MODELS = set(range(5))


def read_table(path, setting, key_type):
    table = {}
    with path.open(newline="") as file:
        for row in csv.DictReader(file):
            key = key_type(row[setting]), int(row["model"])
            if key in table:
                raise ValueError(f"Duplicate setting/model {key} in {path.name}.")
            table[key] = row
    return table


def values_from(table, settings, field):
    columns = []
    for setting in settings:
        present = {model for level, model in table if level == setting}
        if present != MODELS:
            raise ValueError(f"Expected model indices 0–4 at {setting}; got {sorted(present)}.")
        columns.append([float(table[setting, model][field]) for model in sorted(MODELS)])
    return np.asarray(columns).T


def interval(values):
    mean = values.mean(axis=0)
    half_width = T95 * values.std(axis=0, ddof=1) / np.sqrt(len(MODELS))
    return mean, half_width


def mark_models(axis, x, values, color, jitter):
    offsets = np.linspace(-jitter, jitter, len(MODELS))
    axis.scatter(np.asarray(x)[None, :] + offsets[:, None], values, s=7, color=color,
                 alpha=.37, edgecolors="none", zorder=2)


def series(axis, x, values, color, marker="o", jitter=None, label=None):
    mean, half_width = interval(values)
    axis.fill_between(x, mean - half_width, mean + half_width, color=color, alpha=.15,
                      linewidth=0, zorder=1)
    if jitter is not None:
        mark_models(axis, x, values, color, jitter)
    axis.plot(x, mean, color=color, linewidth=1.45, marker=marker, markersize=4.3,
              markeredgecolor="white", markeredgewidth=.55, zorder=3, label=label)
    return mean


def draw(quality_path, budget_path, output):
    quality = read_table(quality_path, "condition", str)
    budget = read_table(budget_path, "cap", int)
    noise = values_from(quality, ("R_ref", "R_sigma06", "R_sigma08"), "delta_return")
    correlation = values_from(quality, ("R_ref", "R_rho05", "R_rho08"), "delta_return")
    paired = values_from(budget, CAPS, "delta_return")
    used_risk = values_from(budget, CAPS, "risk_reads")
    used_planner = values_from(budget, CAPS, "planner_reads")

    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Nimbus Roman", "Nimbus Roman No9 L",
                       "STIXGeneral", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": 7.5,
        "axes.titlesize": 8.4,
        "axes.labelsize": 7.6,
        "axes.linewidth": .6,
        "axes.edgecolor": "#333333",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "xtick.labelsize": 7.2,
        "ytick.labelsize": 7.2,
        "xtick.major.size": 2.5,
        "ytick.major.size": 2.5,
        "xtick.major.width": .6,
        "ytick.major.width": .6,
        "legend.frameon": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "savefig.facecolor": "white",
    })
    fig, axes = plt.subplots(1, 4, figsize=(6.75, 1.96))
    fig.subplots_adjust(left=.078, right=.984, bottom=.229, top=.854, wspace=.66)
    a, b, c, d = axes

    for axis in axes:
        axis.set_axisbelow(True)
        axis.grid(axis="y", color=GRID, linewidth=.5)
    for axis in (a, b, c):
        axis.axhline(0, color=GRAY, linewidth=.68, linestyle="--", zorder=1)
    for axis in (a, b):
        axis.set_ylim(-8, 154)
        axis.set_yticks([0, 50, 100, 150])

    noise_x = [.4, .6, .8]
    correlation_x = [0, .5, .8]
    means_noise = series(a, noise_x, noise, NAVY, jitter=.006)
    means_correlation = series(b, correlation_x, correlation, NAVY, jitter=.012)
    a.set_xticks(noise_x)
    b.set_xticks(correlation_x, ["0", "0.5", "0.8"])
    a.set_title(r"(a) Noise ($\rho=0$)", loc="left", pad=5)
    b.set_title(r"(b) Correlation ($\sigma_2=0.4$)", loc="left", pad=5)
    a.set_xlabel(r"Second-read noise SD $\sigma_2$")
    b.set_xlabel(r"Read-error correlation $\rho$")
    a.set_ylabel("Gain vs. no query (steps/episode)")
    for axis, x, mean, position in (
        (a, noise_x, means_noise, 0),
        (a, noise_x, means_noise, -1),
        (b, correlation_x, means_correlation, -1),
    ):
        first = position == 0
        axis.annotate(f"{mean[position]:.1f}", (x[position], mean[position]),
                      xytext=(4 if first else -3, 8), textcoords="offset points",
                      ha="left" if first else "right", color=NAVY, fontsize=7)

    mean, half_width = interval(paired)
    mark_models(c, CAPS, paired, TEAL, .08)
    c.errorbar(CAPS, mean, yerr=half_width, fmt="D", color=TEAL, markersize=4,
               markeredgecolor="white", markeredgewidth=.45, elinewidth=1.05,
               capsize=2.4, capthick=.9, zorder=3)
    c.set_ylim(-30, 61)
    c.set_yticks([-25, 0, 25, 50])
    c.set_ylabel("Return gap (steps/episode)")
    c.set_title("(c) Planner vs. risk gate", loc="left", pad=5)
    for axis in (c, d):
        axis.set_xlim(.63, 5.37)
        axis.set_xticks(CAPS)
        axis.set_xlabel("Extra-read cap")

    d.plot([.65, 5.35], [.65, 5.35], linestyle="--", color=GRAY, linewidth=.68)
    series(d, CAPS, used_planner, AMBER, marker="s", label="Planner")
    series(d, CAPS, used_risk, NAVY, label="Risk gate")
    d.set_yticks([0, 1, 2, 3, 4, 5])
    d.set_ylim(0, 5.55)
    d.set_title("(d) Actual read use", loc="left", pad=5)
    d.set_ylabel("Reads per episode")
    d.legend(loc="lower right", fontsize=6.65, handlelength=1.3, borderaxespad=.45)

    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output)
    plt.close(fig)
    for cap, estimate, radius in zip(CAPS, mean, half_width):
        print(f"cap={cap}: {estimate:+.3f} [{estimate - radius:+.3f}, {estimate + radius:+.3f}]")


def main():
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=root / "data")
    parser.add_argument("--output", type=Path, default=root / "figures" / "fig3_quality_budget.pdf")
    args = parser.parse_args()
    draw(args.data_dir / "reading_quality_by_model.csv",
         args.data_dir / "budget_tradeoff_by_model.csv", args.output)


if __name__ == "__main__":
    main()
