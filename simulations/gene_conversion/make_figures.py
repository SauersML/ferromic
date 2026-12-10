#!/usr/bin/env python3
"""Figures for the gene-conversion flux model, in the paper's style (repository
figures, not numbered supplementary figures; S5-S6 are the frozen round-1 files
in ../refsim).

  gene_conversion_model.{png,pdf}  the model: genomes pair at random;
      homokaryotypic meioses cross over, heterokaryotypic meioses do not cross
      over inside the inversion but copy short gene-conversion tracts from the
      partner.
  gene_conversion_fpr.{png,pdf}    single-event false-positive rate
      of the recurrence classifier against the conversion rate, by inversion age
      (colour, Fig. 1G's palette) and recombination rate (line style), with
      population-clustered 95% intervals, from flux_table.json.
  gene_conversion_caption.txt      a description of the FPR figure with numbers from the
                                   table (repository documentation, not paper text).

usage: make_figures.py [--table flux_table.json] [--outdir .]
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, REPO)
from stats._figstyle import DIRECT, INVERTED, NEUTRAL, apply as apply_style  # noqa: E402

DEPTHS = ["old", "young", "recent", "very_recent"]
RHOS = [0.0, 1e-8, 1e-6]
RATES = [1e-6, 6e-6, 1e-5, 1.4e-5, 1e-4]
# Fig. 1G's own age palette and names, as in the earlier gene-flux figure.
DEPTH_COLOR = {"old": "#2f5f9f", "young": "#d9b13c", "recent": "#8c8c8c", "very_recent": "#a4413a"}
DEPTH_LABEL = {"old": "Old", "young": "Young", "recent": "Recent", "very_recent": "Very recent"}
KYA = {"old": 500, "young": 250, "recent": 100, "very_recent": 50}
RHO_STYLE = {0.0: "-", 1e-8: "--", 1e-6: ":"}
RATE_LABEL = {1e-6: "$10^{-6}$", 6e-6: "$6{\\times}10^{-6}$", 1e-5: "$10^{-5}$",
              1.4e-5: "$1.4{\\times}10^{-5}$", 1e-4: "$10^{-4}$"}


def _pow10(v):
    return "0" if v == 0 else f"$10^{{{round(math.log10(v))}}}$"


def fig_fpr(J, path):
    """One panel per recombination rate; colour = inversion age (Fig. 1G palette).
    The five rates are drawn as ordered, evenly spaced categories (they are not
    evenly spaced on a log scale, and 1e-5 and 1.4e-5 would collide)."""
    apply_style()
    fig, axes = plt.subplots(1, 3, figsize=(10.0, 3.9), sharey=True)
    off = {d: 0.11 * (i - 1.5) for i, d in enumerate(DEPTHS)}
    ymax = 0.0
    for ax, r in zip(axes, RHOS):
        for d in DEPTHS:
            xs, ys, lo, hi = [], [], [], []
            for i, g in enumerate(RATES):
                c = J["cell"][f"{g:g}|{d}|{r:g}"]
                p = c["k"] / c["n"]
                xs.append(i + off[d])
                ys.append(p)
                lo.append(p - c["ci"][0])
                hi.append(c["ci"][1] - p)
                ymax = max(ymax, c["ci"][1])
            ax.errorbar(xs, ys, yerr=[lo, hi], fmt="none", ecolor=_lighter(DEPTH_COLOR[d], 0.35),
                        elinewidth=1.0, capsize=0, zorder=1)
            ax.plot(xs, ys, color=DEPTH_COLOR[d], marker="o", markersize=4.5, linewidth=1.8, zorder=3)
        ax.axhline(0.05, color=NEUTRAL, linestyle=(0, (1, 2)), linewidth=0.9, zorder=0)
        ax.set_xticks(range(len(RATES)))
        ax.set_xticklabels([RATE_LABEL[g] for g in RATES])
        ax.set_xlim(-0.5, len(RATES) - 0.5)
        ax.set_title("recombination rate " + _pow10(r))
    axes[0].text(0.5, 0.053, "5%", color=NEUTRAL, fontsize=8, va="bottom", ha="center")  # in the gap between rate groups
    axes[0].set_ylim(-0.005, ymax * 1.05)
    axes[0].set_ylabel("single-event false-positive rate")
    axes[1].set_xlabel("gene-conversion rate g (per site per heterokaryotypic meiosis; evenly spaced, not to scale)")
    age = [Line2D([], [], color=DEPTH_COLOR[d], marker="o", linewidth=2, label=f"{DEPTH_LABEL[d]} ({KYA[d]} kya)") for d in DEPTHS]
    fig.legend(handles=age, title="Inversion age", loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    _save(fig, path)


def _chrom(ax, x, y, w, h, segs, inv_span=None):
    """A chromosome as a rounded bar; segs = [(x0, x1, colour)] in [0, 1] of the bar."""
    outline = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.012",
                             facecolor="none", edgecolor="#333333", linewidth=0.9)
    ax.add_patch(outline)
    for x0, x1, col in segs:
        seg = Rectangle((x + x0 * w, y), (x1 - x0) * w, h, facecolor=col, edgecolor="none", zorder=1)
        ax.add_patch(seg)
        seg.set_clip_path(outline)
    outline.set_zorder(2)
    if inv_span:
        a, b = inv_span
        ax.plot([x + a * w, x + a * w], [y - 0.012, y + h + 0.012], color="#333333", linewidth=0.8)
        ax.plot([x + b * w, x + b * w], [y - 0.012, y + h + 0.012], color="#333333", linewidth=0.8)


def _lighter(hexcol, f=0.45):
    r, g, b = (int(hexcol[i:i + 2], 16) for i in (1, 3, 5))
    return "#%02x%02x%02x" % tuple(round(c + (255 - c) * f) for c in (r, g, b))


def fig_model(path):
    apply_style()
    fig, ax = plt.subplots(figsize=(9.0, 3.9))
    ax.set_xlim(0, 1)
    ax.set_ylim(0.08, 1.02)
    ax.axis("off")
    w, h = 0.24, 0.05
    inv = (0.2, 0.8)                     # the inverted segment within the drawn chromosome
    cols = [(0.04, "Direct × direct", DIRECT, DIRECT),
            (0.37, "Inverted × inverted", INVERTED, INVERTED),
            (0.70, "Inverted × direct", INVERTED, DIRECT)]
    for x, title, c1, c2 in cols:
        ax.text(x + w / 2, 0.98, title, ha="center", va="center", fontsize=10)
        _chrom(ax, x, 0.78, w, h, [(0, 1, c1)], inv)
        _chrom(ax, x, 0.68, w, h, [(0, 1, _lighter(c2) if c1 == c2 else c2)], inv)
        ax.add_patch(FancyArrowPatch((x + w / 2, 0.62), (x + w / 2, 0.40), arrowstyle="-|>",
                                     mutation_scale=12, color="#444444", linewidth=1.0))
    # homokaryotypes: a crossover inside the inversion, recombinant gamete
    for x, _t, c1, _c2 in cols[:2]:
        xo = x + 0.55 * w
        ax.plot([xo - 0.012, xo + 0.012], [0.775, 0.735], color="#222222", linewidth=1.4)
        ax.plot([xo - 0.012, xo + 0.012], [0.735, 0.775], color="#222222", linewidth=1.4)
        ax.text(x + w / 2 + 0.01, 0.51, "crossover", ha="left", va="center", fontsize=9)
        _chrom(ax, x, 0.30, w, h, [(0, 0.55, c1), (0.55, 1, _lighter(c1))], inv)
    # heterokaryotype: no crossover inside the inversion; a short tract copied from the partner
    x = cols[2][0]
    t0, t1 = 0.42, 0.47
    ax.add_patch(Rectangle((x + t0 * w, 0.68), (t1 - t0) * w, h, facecolor="none",
                           edgecolor="#222222", linewidth=1.0, linestyle=(0, (2, 1))))
    ax.add_patch(FancyArrowPatch((x + (t0 + t1) / 2 * w, 0.735), (x + (t0 + t1) / 2 * w, 0.775),
                                 arrowstyle="-|>", mutation_scale=8, color="#222222", linewidth=1.0))
    ax.text(x + w / 2 + 0.01, 0.51, "no crossover;\ngene conversion", ha="left", va="center", fontsize=9)
    _chrom(ax, x, 0.30, w, h, [(0, 1, INVERTED), (t0, t1, DIRECT)], inv)
    ax.annotate("tract copied from the\ndirect partner (mean 0.43 kb)", xy=(x + (t0 + t1) / 2 * w, 0.30),
                xytext=(x + w / 2, 0.15), ha="center", va="center", fontsize=9,
                arrowprops=dict(arrowstyle="-", color="#444444", linewidth=0.8))
    ax.annotate("", xy=(cols[0][0] + inv[0] * w, 0.865), xytext=(cols[0][0] + inv[1] * w, 0.865),
                arrowprops=dict(arrowstyle="<->", color="#444444", linewidth=0.8))
    ax.text(cols[0][0] + w / 2, 0.88, "inversion", ha="center", va="bottom", fontsize=8.5)
    _save(fig, path)


def _save(fig, path):
    fig.savefig(path)
    stem, ext = os.path.splitext(path)
    if ext.lower() != ".pdf":
        fig.savefig(stem + ".pdf")
    plt.close(fig)
    print("wrote", path)


def caption(J):
    st = J["stratum"]

    def sig2(v):
        """Two significant figures, halves rounded up (9/1440 = 0.625% -> 0.63%), trailing zeros kept."""
        from decimal import ROUND_HALF_UP, Decimal
        d = Decimal(repr(v))
        if d == 0:
            return "0"
        q = Decimal(1).scaleb(d.adjusted() - 1)
        return str(d.quantize(q, rounding=ROUND_HALF_UP))

    def pct(e):
        return (f"{sig2(100 * e['k'] / e['n'])}% (95% C.I.: {sig2(100 * e['ci'][0])}–"
                f"{sig2(100 * e['ci'][1])}%)")
    allc = "all 72 depth × ρ × x cells"
    lit = st[f"1.4e-05|{allc}"]
    top = st[f"0.0001|{allc}"]
    return (
        "Panels are recombination rates (per bp per generation); color indicates divergence time. The five conversion "
        "rates are drawn at evenly spaced positions, not to scale. "
        "Gene conversion is simulated forward in time: tracts (Palsson et al. 2025 length distribution) are copied "
        "between orientations only in heterokaryotypic meioses, at per-site conversion probability g per "
        "heterokaryotypic meiosis; 6 × 10^{-6} and 1.4 × 10^{-5} are published human rates. Each point is 120 loci "
        "from 20 independent simulated populations, each sampled at inversion frequencies of 0.01, 0.02, 0.05, 0.1, "
        "0.25, and 0.5. Error bars are 95% intervals clustered by population. "
        f"At g = 1.4 × 10^{{-5}} the overall false-positive rate is {pct(lit)}; "
        f"at the highest rate, g = 10^{{-4}}, it is {pct(top)}."
    )


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--table", default=os.path.join(HERE, "flux_table.json"))
    ap.add_argument("--outdir", default=HERE)
    a = ap.parse_args(argv)
    J = json.load(open(a.table))
    fig_model(os.path.join(a.outdir, "gene_conversion_model.png"))
    fig_fpr(J, os.path.join(a.outdir, "gene_conversion_fpr.png"))
    with open(os.path.join(a.outdir, "gene_conversion_caption.txt"), "w") as fh:
        fh.write(caption(J) + "\n")
    print(caption(J))


if __name__ == "__main__":
    main()
