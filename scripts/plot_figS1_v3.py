#!/usr/bin/env python3
"""Figure S1 (single-query decomposition), v3: ICML paper style.

Usage: python plot_figS1_v3.py <paper_root> <out_dir>
Reuses the audited loader/aggregation in scripts/plot_mechanism.py (same CSV,
same checksum check, same model-level 95% t intervals). No new experiments.
"""
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch, FancyBboxPatch
from matplotlib.lines import Line2D

ROOT, OUT = Path(sys.argv[1]), Path(sys.argv[2])
OUT.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(ROOT / "scripts"))
import plot_mechanism as pm  # noqa: E402

import json  # noqa: E402
manifest = json.loads(pm.MANIFEST.read_text(encoding="utf-8"))
assert pm.sha256(pm.DATA) == manifest["included_csv_sha256"], "mechanism CSV checksum mismatch"
S = pm.analyze(pm.read_csv(pm.DATA))

# palette shared with the v2 figures
NAVY, TEAL, AMBER = "#1D3F66", "#12877B", "#C8792A"
INK, GREY, LIGHT, GRID, BAND = "#1B2733", "#5E6B78", "#AEB8C2", "#E3E8EC", "#F3F6F8"
WAIT, RIGHT, WRONG = "#9AA6B2", "#12877B", "#C0504D"
MODEL_COL = ("#1D3F66", "#2F6DB5", "#12877B", "#7E5A9B", "#C8792A")

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["STIXGeneral", "DejaVu Serif"],
    "mathtext.fontset": "stix", "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8,
    "xtick.labelsize": 7, "ytick.labelsize": 7.5, "legend.fontsize": 7,
    "axes.linewidth": .6, "axes.edgecolor": "#333333", "xtick.major.width": .6, "ytick.major.width": .6,
    "xtick.major.size": 2.5, "ytick.major.size": 0, "xtick.direction": "out",
    "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False,
    "legend.frameon": False, "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.facecolor": "white",
    "text.color": INK, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK,
})

fig = plt.figure(figsize=(6.75, 2.45))
gs = fig.add_gridspec(1, 2, width_ratios=(1.18, 1), wspace=.55, left=.105, right=.985, top=.80, bottom=.19)
ax, bx = fig.add_subplot(gs[0]), fig.add_subplot(gs[1])

# ---------------- (a) forest plot of paired contrasts ----------------
rows = (2, 1, 0)
names = {"C−B": ("C − B", "risk vs. random, tailored"),
         "B−A": ("B − A", "tailored vs. all points"),
         "C−A": ("C − A", "risk-tailored vs. all points")}
ax.set_xlim(-30, 30)
ax.set_ylim(-.62, 2.62)
for y in rows:
    if y % 2 == 0:
        ax.axhspan(y - .5, y + .5, color=BAND, lw=0, zorder=0)
ax.axvline(0, color=GREY, lw=.7, ls=(0, (3, 2)), zorder=1)
ax.set_xticks((-30, -20, -10, 0, 10, 20, 30))
ax.xaxis.grid(True, color=GRID, lw=.5)
ax.set_axisbelow(True)
offs = np.linspace(-.15, .15, 5)
for y, eff in zip(rows, S["effects"]):
    m, lo, hi = eff["mean"], eff["lo"], eff["hi"]
    # CI as a soft capsule + crisp whisker
    ax.plot([lo, hi], [y, y], color=NAVY, lw=6.5, alpha=.13, solid_capstyle="round", zorder=2)
    ax.plot([lo, hi], [y, y], color=NAVY, lw=1.0, zorder=3)
    for xe in (lo, hi):
        ax.plot([xe, xe], [y - .07, y + .07], color=NAVY, lw=1.0, zorder=3)
    for k, v in enumerate(eff["models"]):
        ax.scatter(v, y + offs[k] - .0, s=13, color=MODEL_COL[k], alpha=.85, lw=.4, ec="white", zorder=4)
    ax.scatter(m, y, s=34, marker="D", color="white", ec=NAVY, lw=1.1, zorder=5)
    ax.text(31.5, y + .1, f"{m:+.2f}".replace("-", "−"), ha="left", va="center", fontsize=7.5,
            color=NAVY, fontweight="bold", clip_on=False)
    ax.text(31.5, y - .17, f"[{lo:.1f}, {hi:.1f}]".replace("-", "−"), ha="left", va="center",
            fontsize=6.4, color=GREY, clip_on=False)
ax.set_yticks(rows)
ax.set_yticklabels([names[e["contrast"]][0] for e in S["effects"]], fontsize=8)
for y, e in zip(rows, S["effects"]):
    ax.text(-31.2, y - .25, names[e["contrast"]][1], ha="right", va="center", fontsize=6.1,
            color=GREY, clip_on=False, style="italic")
for lab in ax.get_yticklabels():
    lab.set_y(lab.get_position()[1])
ax.tick_params(axis="y", pad=4)
ax.yaxis.set_tick_params(labelsize=8)
plt.setp(ax.get_yticklabels(), va="bottom")
ax.set_xlabel("Gain from one extra read (simulated suffix steps)", labelpad=3)
ax.text(-1, -.56, "← first rule worse", ha="right", va="bottom", fontsize=6.2, color=GREY)
ax.text(1, -.56, "first rule better →", ha="left", va="bottom", fontsize=6.2, color=GREY)
ax.set_title(r"$\bf{(a)}$  Paired difference in one-read value", loc="left", x=-.30, pad=17)
ax.text(31.5, 2.52, "mean\n95% CI", ha="left", va="bottom", fontsize=6.1, color=GREY, clip_on=False,
        linespacing=1.0)
h = [Line2D([0], [0], marker="o", ls="none", ms=3.6, mfc=c, mec="white", mew=.4) for c in MODEL_COL]
h += [Line2D([0], [0], marker="D", ls="-", lw=1, color=NAVY, mfc="white", ms=3.6)]
leg = ax.legend(h, ["", "", "", "", "Models 1–5", "Mean, 95% t-CI (m = 5)"], ncol=6, loc="lower left",
                bbox_to_anchor=(-.30, 1.0), handlelength=.9, handletextpad=.3, columnspacing=.25,
                borderaxespad=.1, fontsize=6.6)

# ---------------- (b) controller action at selected snapshots ----------------
labels = (("A", "random, any point"), ("B", "random, tailored"),
          ("C", "top risk, tailored"))
segs = (("wait", WAIT, "Wait", None), ("correct", RIGHT, "Correct tailored", None),
        ("wrong", WRONG, "Wrong tailored", "////"))
bx.set_xlim(0, 75)
bx.set_ylim(-.62, 2.62)
bx.set_xticks((0, 15, 30, 45, 60, 75))
bx.xaxis.grid(True, color=GRID, lw=.5)
bx.set_axisbelow(True)
for y, (g, desc) in zip(rows, labels):
    c = S["controller_action_counts"][g]
    assert not c.get("general") and sum(c.values()) == 75
    start = 0
    for key, col, _, hatch in segs:
        n = c.get(key, 0)
        bx.barh(y, n, left=start, height=.52, color=col, ec="white", lw=.8, hatch=hatch, zorder=3)
        if n >= 8:
            pct = 100 * n / 75
            bx.text(start + n / 2, y + .03, f"{n}", ha="center", va="center", color="white",
                    fontsize=7.6, fontweight="bold", zorder=4)
        start += n
    nw = c.get("wrong", 0)
    bx.text(76.2, y, f"{nw}", ha="left", va="center", fontsize=7.2, color=WRONG, fontweight="bold",
            clip_on=False)
    tr = bx.get_yaxis_transform()
    bx.text(-.035, y + .08, g, transform=tr, ha="right", va="center", fontsize=8.5, fontweight="bold", color=INK)
    bx.text(-.035, y - .22, desc, transform=tr, ha="right", va="center", fontsize=6.1, color=GREY, style="italic")
bx.set_yticks([])
bx.set_xlabel("Selected snapshots (75 per rule)", labelpad=3)
bx.set_title(r"$\bf{(b)}$  Controller action before the read", loc="left", x=-.42, pad=17)
bx.legend(handles=[Patch(fc=col, ec="white", hatch=h_, label=l) for _, col, l, h_ in segs], ncol=3,
          loc="lower left", bbox_to_anchor=(-.42, 1.0), handlelength=1.1, handletextpad=.4,
          columnspacing=.9, borderaxespad=.1, fontsize=6.6)

for name in ("figS1_single_query_v3",):
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight", pad_inches=.03)
    fig.savefig(OUT / f"{name}.png", dpi=400, bbox_inches="tight", pad_inches=.03)
print(json.dumps({e["contrast"]: [round(e["mean"], 3), round(e["lo"], 3), round(e["hi"], 3)] for e in S["effects"]}))
print(json.dumps(S["controller_action_counts"]))
