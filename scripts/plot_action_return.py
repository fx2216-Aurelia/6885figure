#!/usr/bin/env python3
"""Render the paper's action distribution and paired return figures from archived CSVs.

Usage: python scripts/plot_action_return.py [--data-dir data] [--out-dir figures]
Requires Matplotlib, NumPy, pandas and SciPy. No simulation is run.
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
import pandas as pd
from scipy import stats


NAVY, TEAL, GREY, GRID = "#1D3F66", "#12877B", "#5E6B78", "#E0E7EC"
ACTION_CODES = (0, 2, 3)
ACTION_COLOURS = ("#8A96A3", "#2F6DB5", "#1E9A8A")
BIN_LABELS = (
    r"$p<0.2$",
    r"$0.2\leq p<0.4$",
    r"$0.4\leq p<0.6$",
    r"$0.6\leq p<0.8$",
    r"$p\geq0.8$",
)
PLOT_STYLE = {
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Nimbus Roman", "STIXGeneral", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 8,
    "axes.titlesize": 8,
    "axes.labelsize": 8,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "legend.fontsize": 7,
    "axes.linewidth": .6,
    "axes.edgecolor": "#333333",
    "xtick.major.width": .6,
    "ytick.major.width": .6,
    "xtick.major.size": 2.5,
    "ytick.major.size": 2.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "legend.frameon": False,
    "pdf.fonttype": 42,
    "savefig.facecolor": "white",
}


def save_pdf(fig, path):
    fig.savefig(path, metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)


def plot_actions(transitions, path):
    if not set(transitions[["before_action", "after_action"]].to_numpy().ravel()) <= set(ACTION_CODES):
        raise ValueError("Queried decisions contain an action missing from the plot.")

    fig, axes = plt.subplots(2, 5, figsize=(6.75, 2.60), sharex=True, sharey=True)
    fig.subplots_adjust(left=.082, right=.996, bottom=.143, top=.80, hspace=.34, wspace=.13)
    for j, label in enumerate(BIN_LABELS):
        table = transitions.loc[transitions.probability_bin == j]
        n = table.queries.sum()
        if n <= 0:
            raise ValueError(f"No queried decisions for bin {j}.")

        moved = table.loc[table.before_action != table.after_action]
        changed = [100 * moved.loc[moved.after_action == a, "queries"].sum() / n for a in ACTION_CODES]
        for row, field in enumerate(("before_action", "after_action")):
            ax = axes[row, j]
            heights = [100 * table.loc[table[field] == a, "queries"].sum() / n for a in ACTION_CODES]
            ax.bar(range(3), heights, .70, color=ACTION_COLOURS, edgecolor="white", lw=.4, zorder=2)
            if row == 1:
                ax.bar(range(3), changed, .70, color="none", edgecolor="#222222", lw=0, hatch="/////", zorder=3)
            for x, value in enumerate(heights):
                if value >= .5:
                    ax.text(x, value + 2.5, f"{value:.0f}", ha="center", va="bottom", fontsize=6)
            if row == 0:
                ax.set_title(label + rf" ($n={n:,}$)", pad=3, fontsize=8)
            ax.set_xticks(range(3), ["Wait", "T0", "T1"])
            ax.set_ylim(0, 112)
            ax.set_yticks([0, 50, 100])
            ax.grid(axis="y", color=GRID, lw=.5)
            ax.set_axisbelow(True)
            if j == 0:
                ax.set_ylabel(("Proposed\nbefore read (%)", "Executed\nafter read (%)")[row], fontsize=8)

    legend = [
        Patch(facecolor=color, label=label)
        for color, label in zip(ACTION_COLOURS, ("Wait", "Tailor to context 0 (T0)", "Tailor to context 1 (T1)"))
    ]
    legend.append(Patch(facecolor="white", edgecolor="#222222", hatch="/////", lw=.4, label="Changed to this action"))
    fig.legend(handles=legend, loc="upper center", ncol=4, bbox_to_anchor=(.54, .997),
               fontsize=7.4, handlelength=1.2, columnspacing=1.30)
    fig.text(.54, .024, r"Risk gate (R), queried decisions only, grouped by posterior $p$ before the read",
             ha="center", va="bottom", fontsize=8)
    save_pdf(fig, path)


def plot_interval(ax, t, by_model, color, label=None, show_individual=False):
    values = by_model.to_numpy()
    n = len(values)
    mean = values.mean(axis=0)
    half_width = stats.t.ppf(.975, n - 1) * values.std(axis=0, ddof=1) / np.sqrt(n)
    ax.fill_between(t, mean - half_width, mean + half_width, color=color, alpha=.15, linewidth=0, zorder=1)
    if show_individual:
        ax.plot(t, values.T, color=color, alpha=.21, linewidth=.45, zorder=2)
    ax.plot(t, mean, color=color, linewidth=1.5, label=label, zorder=3)
    return mean


def plot_return(cumulative, decomposition, path):
    steps = cumulative.assign(
        running_R=100 * cumulative.R_scenarios_reaching_t / cumulative.paired_scenarios,
        running_N=100 * cumulative.N_scenarios_reaching_t / cumulative.paired_scenarios,
    )
    returns = steps.pivot(index="model", columns="decision_index", values="mean_paired_cumulative_difference_R_minus_N")
    if returns.shape != (5, 51) or not np.array_equal(returns.columns.to_numpy(), np.arange(51)):
        raise ValueError("The archived return series must contain five models and all decision indices.")
    t = returns.columns.to_numpy()
    split = decomposition.assign(
        overlap=decomposition.overlap_return_R - decomposition.overlap_return_N,
        suffix=decomposition.suffix_return_R - decomposition.suffix_return_N,
    ).groupby("repeat")[["overlap", "suffix"]].mean()
    if not np.allclose(split.sum(axis=1).to_numpy(), returns.iloc[:, -1].to_numpy()):
        raise ValueError("The return decomposition does not sum to the paired return.")

    fig, (ax, bx) = plt.subplots(1, 2, figsize=(3.25, 1.90), gridspec_kw={"width_ratios": [1.33, 1]})
    fig.subplots_adjust(left=.138, right=.965, bottom=.218, top=.865, wspace=.61)
    mean_return = plot_interval(ax, t, returns, NAVY, show_individual=True)
    end = mean_return[-1]
    overlap, suffix = split.mean()
    ax.set_title("(a) Return gap", loc="left", fontsize=8, pad=3)
    ax.set_xlabel(r"Decision index $t$", fontsize=7.5)
    ax.set_ylabel(r"Cumulative R $-$ N (simulated steps)", fontsize=7.2, labelpad=2)
    ax.set(xlim=(0, 54), ylim=(0, 173), xticks=[0, 25, 50], yticks=[0, 50, 100, 150])
    ax.plot([52, 52], [4, overlap - 2], color=NAVY, linewidth=2.0, solid_capstyle="round", zorder=4)
    ax.plot([52, 52], [overlap + 2, end - 2], color=TEAL, linewidth=2.0, solid_capstyle="round", zorder=4)
    ax.text(49, end + 5, f"{end:.1f}", color=NAVY, ha="right", va="bottom", fontsize=7, fontweight="bold")
    ax.text(2, 151, f"Both running: {overlap:.1f}", color=NAVY, va="top", fontsize=6.5)
    ax.text(2, 136, f"After one ends: {suffix:.1f}", color=TEAL, va="top", fontsize=6.5)

    for group, color, label in (("N", GREY, "No query (N)"), ("R", NAVY, "Risk gate (R)")):
        running = steps.pivot(index="model", columns="decision_index", values=f"running_{group}")
        plot_interval(bx, t, running, color, label=label)
    bx.set_title("(b) Still running", loc="left", fontsize=8, pad=3)
    bx.set_xlabel(r"Decision index $t$", fontsize=7.5)
    bx.set_ylabel("Episodes running (%)", fontsize=7.2, labelpad=2)
    bx.set(xlim=(0, 50), ylim=(90, 100.6), xticks=[0, 25, 50], yticks=[90, 95, 100])
    bx.legend(loc="lower left", fontsize=6.1, handlelength=1.1, borderaxespad=.2, handletextpad=.35)
    for axes in (ax, bx):
        axes.grid(color=GRID, linewidth=.5)
        axes.set_axisbelow(True)

    save_pdf(fig, path)


def main():
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=root / "data")
    parser.add_argument("--out-dir", type=Path, default=root / "figures")
    args = parser.parse_args()

    plt.rcParams.update(PLOT_STYLE)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    plot_actions(pd.read_csv(args.data_dir / "02_action_transitions.csv"), args.out_dir / "fig4_actions_by_p.pdf")
    plot_return(
        pd.read_csv(args.data_dir / "cumulative_return_by_model.csv"),
        pd.read_csv(args.data_dir / "return_decomposition_pairs.csv"),
        args.out_dir / "fig5_return_gap.pdf",
    )


if __name__ == "__main__":
    main()
