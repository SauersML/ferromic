#!/usr/bin/env python3
"""Build the gene-conversion simulation sweep, Supplemental Table S22, from
gc_rows.csv.gz. (The file names keep the table's earlier number, S23.)

The paper's copy of the table is the Table S22 sheet of the supplementary
workbook, which stats/generate_tables.py lays out with frame() from the
committed table_s23_cells.json and table_s23_legend.txt.

Layout (approved G4): rows = inversion age x recombination rate (12), then pooled
over the four ages for each recombination rate (3), then pooled over ages and
recombination rates (1); columns = gene-conversion rate (1e-6, 6e-6, 1e-5,
1.4e-5, 1e-4); each cell "k/n, % [lo-hi]" = loci called recurrent / simulated
loci, percent, 95% interval.

Intervals: Korn & Graubard (1998) design-based Clopper-Pearson, clusters =
simulated populations (the 6 loci sampled from one population share its
genealogy), strata = the cells pooled over. Effective n = p(1-p)/v (linearized
cluster-robust variance), capped at n, and n when p is 0 or 1; degrees-of-freedom
adjustment n (z / t_df)^2 with df = clusters - strata. This is the computation of
the validation run's analysis/tableS23_kg.py; `--check` compares against its
tableS23_kg.json cell by cell.

The legend is the paper's: pass it with --legend FILE (written after nothing
else into the title cell); without it the title cell is "Table S22.".

usage: make_table_s23.py OUT_XLSX [--rows gc_rows.csv.gz] [--legend FILE]
                         [--cells-json table_s23_cells.json] [--check tableS23_kg.json]
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import fpr_table  # noqa: E402

RATES = [1e-6, 6e-6, 1e-5, 1.4e-5, 1e-4]
RHOS = [0.0, 1e-8, 1e-6]
AGES = ["very_recent", "recent", "young", "old"]
KYA = {"very_recent": 50, "recent": 100, "young": 250, "old": 500}
RATE_LABEL = {1e-6: "1×10-6", 6e-6: "6×10-6", 1e-5: "1×10-5", 1.4e-5: "1.4×10-5", 1e-4: "1×10-4"}
RHO_LABEL = {0.0: "0", 1e-8: "1×10-8", 1e-6: "1×10-6"}


def kg(sub, strat_cols):
    """Korn-Graubard clustered Clopper-Pearson 95% interval for one cell (percent)."""
    from scipy import stats
    K = int(sub.call_recurrent.sum())
    N = len(sub)
    p = K / N
    g = sub.groupby(strat_cols + ["pop_root"]).call_recurrent.agg(["sum", "count"]).reset_index()
    nclus = len(g)
    nstrata = g.groupby(strat_cols).ngroups if strat_cols else 1
    dfree = nclus - nstrata
    if K in (0, N):
        neff = N
    else:
        v = 0.0
        for _, s in (g.groupby(strat_cols) if strat_cols else [(None, g)]):
            z = s["sum"].values - p * s["count"].values
            C = len(z)
            if C > 1:
                v += C / (C - 1) * ((z - z.mean()) ** 2).sum()
        neff = min(N, p * (1 - p) / (v / (N * N)))
    nd = neff * (stats.norm.ppf(0.975) / stats.t.ppf(0.975, dfree)) ** 2
    x = p * nd
    lo = 0.0 if x == 0 else stats.beta.ppf(0.025, x, nd - x + 1)
    hi = stats.beta.ppf(0.975, x + 1, nd - x)
    return dict(k=K, n=N, pct=100 * K / N, lo=100 * lo, hi=100 * hi, clusters=nclus, neff=nd)


def cells(df):
    """[{age, rho, cells: [per rate]}] in table row order (same structure as tableS23_kg.json)."""
    def sel(**c):
        return df[np.logical_and.reduce([df[k] == v for k, v in c.items()])]
    out = []
    for a in AGES:
        for r in RHOS:
            out.append(dict(age=KYA[a], rho=r, cells=[kg(sel(depth=a, rho=r, g=g), []) for g in RATES]))
    for r in RHOS:
        out.append(dict(age="all", rho=r, cells=[kg(sel(rho=r, g=g), ["depth"]) for g in RATES]))
    out.append(dict(age="all", rho="all", cells=[kg(sel(g=g), ["depth", "rho"]) for g in RATES]))
    return out


def fmt(c):
    return f"{c['k']}/{c['n']:,}, {c['pct']:.1f}% [{c['lo']:.1f}–{c['hi']:.1f}]"


def frame(rows):
    out = []
    for o in rows:
        age = "all four ages" if o["age"] == "all" else o["age"]
        rho = "all three rates" if o["rho"] == "all" else RHO_LABEL[o["rho"]]
        out.append([age, rho] + [fmt(c) for c in o["cells"]])
    return pd.DataFrame(out, columns=["Inversion age (kya)", "Recombination rate (per bp per generation)"]
                        + [RATE_LABEL[g] for g in RATES])


def write(out, table, legend=None):
    title = legend.strip() if legend else "Table S22."
    with pd.ExcelWriter(out, engine="xlsxwriter") as xw:
        table.to_excel(xw, sheet_name="Table S22", index=False, startrow=1)
        xw.sheets["Table S22"].write(0, 0, title)


def compare(mine, ref):
    """(numbers compared, differing beyond 1e-9 relative, largest abs diff) over every numeric field."""
    n = bad = 0
    mx = 0.0
    if len(mine) != len(ref):
        return 0, len(ref), math.inf
    for a, b in zip(mine, ref):
        if (a["age"], a["rho"]) != (b["age"], b["rho"]) or len(a["cells"]) != len(b["cells"]):
            return n, bad + 1, math.inf
        for ca, cb in zip(a["cells"], b["cells"]):
            for k in ("k", "n", "pct", "lo", "hi", "clusters", "neff"):
                n += 1
                d = abs(float(ca[k]) - float(cb[k]))
                mx = max(mx, d)
                bad += d > 1e-9 * max(1.0, abs(float(cb[k])))
    return n, bad, mx


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("out")
    ap.add_argument("--rows", default=os.path.join(HERE, "gc_rows.csv.gz"))
    ap.add_argument("--legend", default=None, help="text file holding the paper's Table S22 legend")
    ap.add_argument("--cells-json", default=None, help="write the computed cells here")
    ap.add_argument("--check", default=None, help="validation run's tableS23_kg.json to compare against")
    a = ap.parse_args(argv)
    rows = cells(fpr_table.load_rows([a.rows]))
    if a.cells_json:
        with open(a.cells_json, "w") as fh:
            json.dump(rows, fh, indent=1)
            fh.write("\n")
    if a.check:
        n, bad, mx = compare(rows, json.load(open(a.check)))
        print(f"check vs {os.path.basename(a.check)}: {n} numbers, {bad} differing, largest abs diff {mx:g}")
        if bad:
            sys.exit(1)
    legend = open(a.legend, encoding="utf-8").read() if a.legend else None
    table = frame(rows)
    write(a.out, table, legend)
    print(f"wrote {a.out}: {len(table)} rows x {len(RATES)} rates")


if __name__ == "__main__":
    main()
