"""Supplemental Figure S26: diversity and differentiation relative to inversion frequency.

Remake of the submitted S26 (same data, same encodings) in the style of the paper's ferromic figures: Arial, recurrent
orange and single-event green as in Fig. 2C, violins with dark points and a black median bar as in Fig. 2C, panel
letters as in Fig. 2. Output 2048 x 1024 px.

Input: data/s26_per_inversion.tsv, one row per inversion locus (frozen from the revision's per-inversion table):
  n_inv, n_dir   haplotypes of each orientation among the analysed unrelated adults
  pi_inv, pi_dir nucleotide diversity within each orientation
  fst, Fw        Hudson's FST with equal weights, and frequency-weighted FST (1 - (x pi_inv + (1 - x) pi_dir) / Dxy)
  x_S6           inverted-allele frequency of Table S6 (data/inv_properties.tsv), kept for reference only
Panel A uses the inverted frequency in the analysed haplotypes, n_inv / (n_inv + n_dir), as the legend states.

Gray curves: expected pi_inv / pi_dir at equilibrium with gene flux (Charlesworth 2023, eqs 5a-5c), for 4N phi = 0,
1, 5, 20; at 4N phi = 0 the closed form reduces to x(1 + 2(1 - x)) / ((1 - x)(1 + 2x)).

    python stats/supp_fig_s26.py [--out results/supp_fig_s26/Supplemental_Fig_S26]
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT = REPO_ROOT / "data" / "s26_per_inversion.tsv"
DEFAULT_OUT = REPO_ROOT / "results" / "supp_fig_s26" / "Supplemental_Fig_S26"

RECURRENT = "#f28a3c"      # Fig. 2C recurrent
SINGLE = "#3f7f32"         # Fig. 2C single-event
COL = {"recurrent": RECURRENT, "single": SINGLE}
CURVE = "#555555"
REF = "#bbbbbb"


def equilibrium_ratio(x: np.ndarray, rho: float) -> np.ndarray:
    """Expected pi_inverted / pi_direct at equilibrium (Charlesworth 2023, eqs 5a-5c); x = inverted frequency."""
    y = 1 - x
    if rho == 0:
        return x * (1 + 2 * y) / (y * (1 + 2 * x))
    t11 = (x * (1 + 2 * y) + rho * x * y) / (1 + rho * x * y)
    t22 = (y * (1 + 2 * x) + rho * x * y) / (1 + rho * x * y)
    return t11 / t22


def logit(p):
    return np.log(p / (1 - p))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    a = ap.parse_args()

    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 13, "axes.linewidth": 1.0, "axes.spines.top": False, "axes.spines.right": False,
        "pdf.fonttype": 42, "ps.fonttype": 42, "mathtext.default": "regular",
    })
    d = pd.read_csv(a.input, sep="\t")
    c = d[(d.n_dir >= 2) & (d.n_inv >= 2)].copy()
    c["x"] = c.n_inv / (c.n_inv + c.n_dir)
    c["minor_n"] = np.minimum(c.n_inv, c.n_dir)
    c["chrX"] = c.chrom == "chrX"

    fig, (ax, bx) = plt.subplots(1, 2, figsize=(10.24, 5.12), dpi=200, gridspec_kw=dict(width_ratios=[1.7, 1]))

    # ---- A: pi_inverted / pi_direct against inverted frequency (logit axis), equilibrium curves
    ylo, yhi = 0.003, 30
    xx = np.linspace(logit(0.015), logit(0.985), 400)
    p = 1 / (1 + np.exp(-xx))
    eq_handles = [Line2D([], [], color="none", label="Equilibrium:")]
    for rho, ls in ((0, (0, (1, 1.2))), (1, (0, (3.5, 1.5))), (5, (0, (6, 1.5, 1.5, 1.5))), (20, "-")):
        ax.plot(xx, equilibrium_ratio(p, rho), color=CURVE, lw=1.1, ls=ls, zorder=1)
        eq_handles.append(Line2D([], [], color=CURVE, lw=1.1, ls=ls, label=r"$4N\varphi$ = %g" % rho))
    ax.axhline(1, color=REF, lw=0.8, zorder=0)
    size = lambda n: 8 + 2.2 * np.asarray(n)
    ok = (c.pi_inv > 0) & (c.pi_dir > 0)
    for cl in ("single", "recurrent"):
        g = c[ok & (c.cls == cl)]
        for on_x in (False, True):
            h = g[g.chrX == on_x]
            if len(h):
                ax.scatter(logit(h.x), h.pi_inv / h.pi_dir, s=size(h.minor_n),
                           facecolor="white" if on_x else COL[cl], edgecolor=COL[cl] if on_x else "#222222",
                           lw=1.2 if on_x else 0.5, alpha=0.95, zorder=3)
    for cond, yv, lab in (((c.pi_inv == 0) & (c.pi_dir > 0), ylo * 1.3, r"$\pi_{inverted}$ = 0"),
                          ((c.pi_dir == 0) & (c.pi_inv > 0), yhi / 1.3, r"$\pi_{direct}$ = 0")):
        z = c[cond]
        for cl in ("single", "recurrent"):
            h = z[z.cls == cl]
            if len(h):
                ax.scatter(logit(h.x), [yv] * len(h), marker="v" if yv < 1 else "^", s=size(h.minor_n),
                           facecolor=COL[cl], edgecolor="#222222", lw=0.5, zorder=3, clip_on=False)
        if len(z):
            if yv > 1:
                ax.annotate("%s (n = %d)" % (lab, len(z)), (logit(z.x.min()), yv), xytext=(-7, 0),
                            textcoords="offset points", va="center", ha="right", fontsize=11)
            else:
                ax.annotate("%s (n = %d)" % (lab, len(z)), (logit(z.x.max()), yv), xytext=(7, 0),
                            textcoords="offset points", va="center", fontsize=11)
    ax.set_yscale("log")
    ax.set_ylim(ylo, yhi)
    ax.set_yticks([0.01, 0.1, 1, 10])
    ax.set_yticklabels(["0.01", "0.1", "1", "10"])
    ticks = [0.02, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.98]
    ax.set_xticks([logit(v) for v in ticks])
    ax.set_xticklabels(["%g" % v for v in ticks])
    ax.set_xlim(logit(0.015), logit(0.985))
    ax.set_xlabel("Inverted arrangement frequency")
    ax.set_ylabel(r"$\pi_{inverted}$ / $\pi_{direct}$")
    cls_handles = [Line2D([], [], ls="", marker="o", ms=7, mfc=SINGLE, mec="#222222", mew=0.5, label="Single-event"),
                   Line2D([], [], ls="", marker="o", ms=7, mfc=RECURRENT, mec="#222222", mew=0.5, label="Recurrent"),
                   Line2D([], [], ls="", marker="o", ms=7, mfc="white", mec=RECURRENT, mew=1.2, label="Recurrent, Chr X")]
    size_handles = [Line2D([], [], ls="", marker="o", ms=np.sqrt(size(n)), mfc="#888888", mec="#222222", mew=0.5,
                           label="%d" % n) for n in (2, 10, 40)]
    l1 = ax.legend(handles=cls_handles, frameon=False, fontsize=11, loc="lower left", bbox_to_anchor=(0.0, 1.10), ncol=3,
                   handletextpad=0.2, borderaxespad=0.0, columnspacing=1.2)
    ax.add_artist(l1)
    l2 = ax.legend(handles=eq_handles, frameon=False, fontsize=11, loc="lower left", bbox_to_anchor=(0.0, 1.01), ncol=5,
                   handlelength=1.8, borderaxespad=0.0, columnspacing=0.6, handletextpad=0.3)
    ax.add_artist(l2)
    ax.legend(handles=size_handles, frameon=False, fontsize=11, loc="upper left", ncol=3, columnspacing=0.6,
              handletextpad=0.1, title="Rarer-arrangement haplotypes", title_fontsize=11, borderaxespad=0.4)

    # ---- B: Hudson's FST, equal and frequency weights, violins as Fig. 2C
    f = d[d.fst.notna()]
    rng = np.random.default_rng(5)
    pos = {("fst", "recurrent"): 0, ("fst", "single"): 1, ("Fw", "recurrent"): 2.5, ("Fw", "single"): 3.5}
    for (stat, cl), xp in pos.items():
        g = f[f.cls == cl]
        v = g[stat].to_numpy(float)
        parts = bx.violinplot([v], positions=[xp], widths=0.8, showextrema=False)
        for body in parts["bodies"]:
            body.set_facecolor(COL[cl])
            body.set_edgecolor("#555555")
            body.set_alpha(0.8)
        on_x = (g.chrom == "chrX").to_numpy()
        xj = xp + rng.uniform(-0.12, 0.12, len(g))
        bx.scatter(xj[~on_x], v[~on_x], s=14, color="#222222", alpha=0.85, edgecolor="none", zorder=3)
        bx.scatter(xj[on_x], v[on_x], s=16, facecolor="white", edgecolor="#222222", lw=1.0, zorder=3)
        med = float(np.median(v))
        bx.plot([xp - 0.28, xp + 0.28], [med, med], color="black", lw=1.8, zorder=4)
        bx.text(xp, 1.06, "%.3f" % med, ha="center", fontsize=11)
    bx.axhline(0, color=REF, lw=0.8, zorder=0)
    bx.set_xticks([0, 1, 2.5, 3.5])
    bx.set_xticklabels(["Recurrent", "Single-\nevent", "Recurrent", "Single-\nevent"], fontsize=11)
    bx.text(0.5, -0.22, "Equal weights", ha="center", va="top", transform=bx.get_xaxis_transform(), fontsize=13)
    bx.text(3.0, -0.22, "Frequency weights", ha="center", va="top", transform=bx.get_xaxis_transform(), fontsize=13)
    bx.set_ylabel(r"Hudson's $F_{ST}$")
    bx.set_ylim(-1.0, 1.12)
    bx.set_yticks([-1, -0.5, 0, 0.5, 1])

    for axis, letter, dx in ((ax, "A", -0.09), (bx, "B", -0.2)):
        axis.text(dx, 1.19, letter, transform=axis.transAxes, fontsize=22, va="bottom", ha="left")
    fig.tight_layout(w_pad=2.0)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(a.out.with_suffix(".pdf"), bbox_inches=None)
    fig.savefig(a.out.with_suffix(".png"), dpi=200, bbox_inches=None)
    print(a.out.with_suffix(".png"))
    both0 = c[(c.pi_inv == 0) & (c.pi_dir == 0)]
    print("panel A: %d eligible (recurrent %d, single %d, chrX %d); not drawn (pi 0 in both): %s"
          % (len(c), (c.cls == "recurrent").sum(), (c.cls == "single").sum(), c.chrX.sum(), both0.locus.tolist()))
    print("panel B: %d inversions (recurrent %d, single %d)" % (len(f), (f.cls == "recurrent").sum(), (f.cls == "single").sum()))
    for s in ("fst", "Fw"):
        for k in ("recurrent", "single"):
            print("  %s %s median %.4f" % (s, k, f[f.cls == k][s].median()))


if __name__ == "__main__":
    main()
