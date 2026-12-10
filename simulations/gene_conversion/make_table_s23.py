#!/usr/bin/env python3
"""Build Supplemental_Table_S23.xlsx (the gene-conversion simulation sweep) from
flux_table.json.

Sheets:
  'Table S23'                rate x inversion age x recombination rate (60 rows,
                             120 loci from 20 populations each), then pooled rows
                             per rate x recombination rate and per rate (20 rows);
                             95% intervals clustered by population.
  'Per inversion frequency'  rate x age x recombination rate x frequency
                             (360 rows, 20 loci each, one per population; Wilson).

The table's legend is the paper's, not this repository's: pass it with --legend
FILE and it is written into the title cell after "Table S23."; without it the
title cell is just "Table S23.".

usage: make_table_s23.py OUT_XLSX [--table flux_table.json] [--legend FILE]
"""
from __future__ import annotations

import argparse
import json
import os

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
RATES = [1e-6, 6e-6, 1e-5, 1.4e-5, 1e-4]
DEPTHS = ["very_recent", "recent", "young", "old"]
KYA = {"very_recent": 50, "recent": 100, "young": 250, "old": 500}
RHOS = [0.0, 1e-8, 1e-6]
XS = [0.01, 0.02, 0.05, 0.1, 0.25, 0.5]

MAIN_COLUMNS = ["Gene-conversion rate (per site per heterokaryotypic meiosis)", "Inversion age (kya)",
                "Recombination rate (per bp per generation)", "Simulated populations", "Simulated loci",
                "Loci called recurrent", "Proportion called recurrent", "Lower 95% CI", "Upper 95% CI"]
X_COLUMNS = ["Gene-conversion rate (per site per heterokaryotypic meiosis)", "Inversion age (kya)",
             "Recombination rate (per bp per generation)", "Inversion frequency", "Simulated loci",
             "Loci called recurrent", "Proportion called recurrent", "Lower 95% CI", "Upper 95% CI"]


def frames(J):
    rows = []
    for g in RATES:
        for d in DEPTHS:
            for r in RHOS:
                c = J["cell"][f"{g:g}|{d}|{r:g}"]
                rows.append([g, KYA[d], r, c["populations"], c["n"], c["k"], c["k"] / c["n"], c["ci"][0], c["ci"][1]])
    for g in RATES:
        for r in [*RHOS, None]:
            key = f"{g:g}|rho={'all (summary)' if r is None else format(r, 'g')}"
            c = J["rate_rho"][key]
            rows.append([g, "all", "all" if r is None else r, c["populations"], c["n"], c["k"], c["k"] / c["n"],
                         c["ci"][0], c["ci"][1]])
    main = pd.DataFrame(rows, columns=MAIN_COLUMNS)
    xrows = []
    for g in RATES:
        for d in DEPTHS:
            for r in RHOS:
                for x in XS:
                    c = J["x_cell"][f"{g:g}|{d}|{r:g}|{x:g}"]
                    xrows.append([g, KYA[d], r, x, c["n"], c["k"], c["k"] / c["n"], c["ci"][0], c["ci"][1]])
    return main, pd.DataFrame(xrows, columns=X_COLUMNS)


def write(out, main, per_x, legend=None):
    title = "Table S23." + (" " + legend.strip() if legend else "")
    with pd.ExcelWriter(out, engine="xlsxwriter") as xw:
        for name, df in (("Table S23", main), ("Per inversion frequency", per_x)):
            df.to_excel(xw, sheet_name=name, index=False, startrow=1)
            xw.sheets[name].write(0, 0, title)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("out")
    ap.add_argument("--table", default=os.path.join(HERE, "flux_table.json"))
    ap.add_argument("--legend", default=None, help="text file holding the paper's Table S23 legend")
    a = ap.parse_args(argv)
    J = json.load(open(a.table))
    m, x = frames(J)
    legend = open(a.legend, encoding="utf-8").read() if a.legend else None
    write(a.out, m, x, legend)
    print(f"wrote {a.out}: {len(m)} rows (Table S23), {len(x)} rows (per inversion frequency)")


if __name__ == "__main__":
    main()
