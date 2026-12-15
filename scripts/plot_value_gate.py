#!/usr/bin/env python3
"""Regenerate Figure S2 from the held-out label pairs and formal episodes."""
import csv
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FixedFormatter, NullLocator

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "value_gate"
OUT = ROOT / "figures" / "figS2_value_gate.pdf"
NAVY, TEAL, AMBER = "#1D3F66", "#118579", "#B55B1C"
INK, GREY, LIGHT, GRID = "#192836", "#526373", "#F0F4F7", "#DCE3E8"
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["STIXGeneral", "DejaVu Serif"],
    "mathtext.fontset": "stix", "font.size": 8.1, "axes.titlesize": 9.2,
    "axes.labelsize": 8.1, "xtick.labelsize": 7.4, "ytick.labelsize": 7.6,
    "axes.edgecolor": GREY, "axes.linewidth": .6, "xtick.major.width": .6,
    "ytick.major.width": .6, "xtick.major.size": 2.6, "ytick.major.size": 2.6,
    "axes.spines.top": False, "axes.spines.right": False,
    "text.color": INK, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK,
    "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.facecolor": "white",
})


def read(filename):
    with (DATA / filename).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def ranks(values):
    """Give ties their mean rank."""
    return np.array([(v > values).sum() + .5 * (v == values).sum() for v in values])


def estimates():
    diag = read("label_noise_diagnostic.csv")
    a, b = np.array([[float(r["label_A_mean"]), float(r["label_B_mean"])] for r in diag]).T
    rho = []
    for m in range(5):
        mask = np.array([int(r["repeat"]) == m for r in diag])
        assert mask.sum() == 12
        rho.append(np.corrcoef(ranks(a[mask]), ranks(b[mask]))[0, 1])
    paired = defaultdict(dict)
    for r in read("formal_episodes_postaudit.csv"):
        key = (int(r["repeat"]), r["episode"], r["env_seed"])
        paired[key][r["method"]] = float(r["return_raw"])
    assert len(paired) == 250 and all(len(v) == 3 for v in paired.values())
    dif = [mean(v["Value_gate"] - v["Dynamic_R"] for k,v in paired.items()
                if k[0] == i) for i in range(5)]
    return a, b, rho, dif


def signed(x, digits):
    return f"{x:+.{digits}f}".replace("-", "−")


def main():
    a, b, rho, dif = estimates()
    center = mean(dif)
    half = 2.776445105197799 * stdev(dif) / np.sqrt(5)
    fig = plt.figure(figsize=(6.72, 1.99))
    ax = fig.add_axes([.068, .193, .228, .721])
    bx = fig.add_axes([.384, .193, .220, .721])
    cx = fig.add_axes([.696, .193, .290, .721])
    for h, text in zip([ax,bx,cx], ["(a) Label reproducibility", "(b) Rank stability",
                                     "(c) Policy performance"]):
        h.set_title(text, loc="center", pad=3.1, fontweight="bold")
    # Linear near zero, with the same continuous asinh transformation on both axes.
    for setscale, axis in ((ax.set_xscale, ax.xaxis), (ax.set_yscale, ax.yaxis)):
        setscale("asinh", linear_width=6.0)
        axis.set_major_locator(FixedLocator([-100,-20,0,20,100]))
        axis.set_major_formatter(FixedFormatter(["−100","−20","0","20","100"]))
        axis.set_minor_locator(NullLocator())
    ax.set_xlim(-158,158)
    ax.set_ylim(-158,158)
    ax.plot([-158,158],[-158,158],ls=(0,(2.5,2)),color=GREY,lw=.75,zorder=1)
    ax.axvline(0,lw=.65,color=GREY)
    ax.axhline(0,lw=.65,color=GREY)
    ax.grid(color=GRID,lw=.4,zorder=0)
    ax.set_axisbelow(True)
    same, opposite, zero = np.sign(a)==np.sign(b), a*b<0, (a*b==0)&(a!=b)
    assert tuple(map(np.sum,(same,opposite,zero))) == (32,25,3)
    ax.scatter(a[same],b[same],s=13,facecolors=TEAL,edgecolors="white",linewidth=.32,alpha=.86,zorder=3)
    ax.scatter(a[opposite],b[opposite],s=13,facecolors="none",edgecolors=AMBER,linewidth=.73,zorder=4)
    ax.scatter(a[zero],b[zero],s=16,color=NAVY,marker="x",linewidth=.9,zorder=5)
    ax.set_xlabel("Batch A (steps)",labelpad=1.4)
    ax.set_ylabel("Batch B (steps)",labelpad=1.0)
    for h in (bx,cx):
        h.set_ylim(5.78,-.56)
        h.set_axisbelow(True)
        h.spines["left"].set_visible(False)
        h.tick_params(axis="y",length=0,pad=3)
        h.set_yticks(range(6), [f"M{i}" for i in range(5)] + (["Mean"] if h==cx else [""]))
        h.grid(axis="x",color=GRID,lw=.52)
        for j in [0,2,4]:
            h.axhspan(j-.5,j+.5,color=LIGHT,lw=0,zorder=-2)
        h.axvline(0,color=GREY,lw=.8,zorder=1)
    bx.set_xlim(-1.03,1.03)
    bx.set_xticks([-1,-.5,0,.5,1],["−1","−.5","0",".5","1"])
    for j,x in enumerate(rho):
        bx.plot([0,x],[j,j],color=TEAL,lw=1.7,solid_capstyle="butt",zorder=2)
        bx.scatter([x],[j],marker="o",s=20,c=TEAL,lw=.45,edgecolors="white",zorder=4)
        bx.text(-.94 if x>=0 else .94,j,signed(x,2),ha="left" if x>=0 else "right",
                va="center",color=INK,fontsize=7.5)
    bx.text(0,5.09,"12 snapshots per model",ha="center",va="center",fontsize=7.2,color=GREY,
            bbox=dict(facecolor="white",edgecolor="none",pad=.7))
    bx.set_xlabel(r"Spearman $\rho_s$",labelpad=1.4)
    cx.set_xlim(-133,66)
    cx.set_xticks([-120,-80,-40,0,40])
    for j,x in enumerate(dif):
        cx.plot([0,x],[j,j],color=NAVY,lw=1.6,solid_capstyle="butt",zorder=2)
        cx.scatter([x],[j],s=20,c=NAVY,edgecolors="white",lw=.45,zorder=3)
        cx.text(61,j,signed(x,1),ha="right",va="center",fontsize=7.5)
    cx.errorbar(center,5.12,xerr=half,marker="D",ms=4.6,markerfacecolor="white",
                markeredgewidth=1.1,color=NAVY,lw=1.05,capsize=2.6,zorder=5)
    cx.set_xlabel("Value gate − dynamic R (steps)",labelpad=1.4)
    fig.savefig(OUT, metadata={"CreationDate":None, "Title":"Reliability of counterfactual acquisition values"})
    plt.close(fig)
    print("Rank correlations",np.round(rho,3),"Paired effects",np.round(dif,3))
    print(f"Mean {center:.3f}, descriptive interval [{center-half:.3f}, {center+half:.3f}]")


if __name__ == "__main__":
    main()
