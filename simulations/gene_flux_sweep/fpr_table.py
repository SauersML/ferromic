#!/usr/bin/env python3
"""Count, per cell, how often the recurrence classifier calls a simulated locus
recurrent: the false-positive rate (FPR) for single-event loci and the power for
recurrent loci, at gene flux 0, 1e-8, 1e-7, 1e-6, 1e-5 and 1e-4 per lineage per
generation. These counts are Supplemental Table S23.

Inputs (CSV, any number of shards each):
  --orig  the Table S5 gene-flux grid, flux 0..1e-6, authors' seeds
          (../refsim/run_grid.py --task gene_flux, or flux_sweep.py --task orig)
  --ext   flux 1e-5 and 1e-4, new seeds (flux_sweep.py --task ext)
Rows with an error (no classifier call) are dropped; a locus is identified by
(scenario, seed), and a later row for the same locus replaces an earlier one.
Only ext rows at flux 1e-5 or 1e-4 are used.

Writes OUTDIR/flux_table.md (k/n, % and Wilson 95% interval per depth x rho,
pooled over the six inversion frequencies x, and per depth x rho x x; one pooled
line per flux) and OUTDIR/flux_table.json (the per-cell counts that
make_table_s23.py reads). Prints the cells whose replicate count is not 20.

usage: fpr_table.py --orig A.csv [B.csv ...] --ext C.csv [D.csv ...] [--outdir DIR]
"""
import argparse
import csv
import json
import math
import os

DEPTHS = ["very_recent", "recent", "young", "old"]
RHOS = ["0.0", "1e-08", "1e-06"]
MS = ["0.0", "1e-08", "1e-07", "1e-06", "1e-05", "0.0001"]
EXT_MS = (1e-5, 1e-4)


def wilson(k, n, z=1.959964):
    if n == 0:
        return float("nan"), float("nan")
    p = k / n; d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d; h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def fmt(k, n):
    if n == 0:
        return "—"
    lo, hi = wilson(k, n)
    return f"{k}/{n} {100*k/n:.1f}% [{100*lo:.1f}–{100*hi:.1f}]"


def mkey(v):
    return repr(float(v))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--orig", nargs="+", required=True)
    ap.add_argument("--ext", nargs="+", required=True)
    ap.add_argument("--outdir", default=".")
    a = ap.parse_args(argv)

    rows = {}
    for f in a.orig:
        for r in csv.DictReader(open(f)):
            if not r.get("error"):
                rows[(r["scenario"], r["seed"])] = r
    for f in a.ext:
        for r in csv.DictReader(open(f)):
            if r.get("task", "ext") == "ext" and not r["error"] and float(r["m_flux"]) in EXT_MS:
                rows[(r["scenario"], r["seed"])] = r
    cell = {}
    for r in rows.values():
        k = (r["scenario"], r["depth"], repr(float(r["rho"])), mkey(r["m_flux"]), repr(float(r["inv_freq"])))
        c = cell.setdefault(k, [0, 0]); c[0] += int(r["call_recurrent"]); c[1] += 1
    XS = sorted({k[4] for k in cell}, key=float)
    MSk = [mkey(m) for m in MS]
    RHk = [repr(float(x)) for x in RHOS]

    def agg(sc, m, depth=None, rho=None, x=None):
        k = n = 0
        for (s, d, rh, mm, xx), (a_, b_) in cell.items():
            if s == sc and mm == m and (depth is None or d == depth) and (rho is None or rh == rho) and (x is None or xx == x):
                k += a_; n += b_
        return k, n

    L = ["# Gene-flux sweep: classifier FPR and power by flux (Supplemental Table S23)", "",
         "Model: ../refsim/refsim.py, unchanged (200 kb locus, P_I = N_A/100, 240 haplotypes, 6 inversion frequencies x). "
         "m = 0–1e-6: the Table S5 gene-flux grid (../refsim/run_grid.py --task gene_flux) with its own seeds. "
         "m = 1e-5, 1e-4: flux_sweep.py --task ext, seeds 31,000,000 + cell·20 + rep. "
         "Call = Fitch ≥ 2 on the IQ-TREE tree. k/n, % and Wilson 95% CI. 20 replicates per depth × ρ × x cell.", ""]
    summary = {}
    for sc, name in (("single", "Single-event false-recurrent rate (FPR)"), ("recurrent", "Recurrent detection rate (power)")):
        L += [f"## {name} by depth × ρ (pooled over the 6 x; n = 120 per cell)", "",
              "| depth | ρ | " + " | ".join(f"m={m}" for m in MS) + " |", "|---|---|" + "---|" * len(MS)]
        for d in DEPTHS:
            for rh, rl in zip(RHk, RHOS):
                L.append(f"| {d} | {rl} | " + " | ".join(fmt(*agg(sc, m, d, rh)) for m in MSk) + " |")
        L += ["", "**Pooled over all 72 cells (summary line only; not the headline):** " +
              "; ".join(f"m={m}: {fmt(*agg(sc, mk))}" for m, mk in zip(MS, MSk)), ""]
        summary[sc] = {m: agg(sc, mk) for m, mk in zip(MS, MSk)}
        L += [f"### {name} per depth × ρ × x (n = 20 per cell)", "",
              "| depth | ρ | x | " + " | ".join(f"m={m}" for m in MS) + " |", "|---|---|---|" + "---|" * len(MS)]
        for d in DEPTHS:
            for rh, rl in zip(RHk, RHOS):
                for x in XS:
                    L.append(f"| {d} | {rl} | {x} | " + " | ".join(fmt(*agg(sc, m, d, rh, x)) for m in MSk) + " |")
        L.append("")
    os.makedirs(a.outdir, exist_ok=True)
    open(os.path.join(a.outdir, "flux_table.md"), "w").write("\n".join(L))
    json.dump({"cells": {"|".join(k): v for k, v in cell.items()}, "pooled": summary},
              open(os.path.join(a.outdir, "flux_table.json"), "w"), indent=0)
    inc = [(k, v[1]) for k, v in cell.items() if v[1] != 20]
    print("cells", len(cell), "incomplete", len(inc), inc[:10])
    for sc in summary:
        print(sc, {m: summary[sc][m] for m in MS})


if __name__ == "__main__":
    main()
