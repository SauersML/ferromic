#!/usr/bin/env python3
"""The gene-conversion flux table: classifier false-recurrent rate (FPR) of
single-event inversions by conversion rate, inversion age, recombination rate
and inverted-allele frequency, from gc_run.py rows.

Unit of independence. The 6 frequencies of a replicate are sampled from ONE
forward population, so a (g, age, rho) cell holds 120 loci from 20 independent
populations. Confidence intervals are population-clustered: Kish-adjusted
Wilson with effective n = n / design effect, the design effect being the
cell's cluster-robust estimate (populations as clusters, stratified by
age x rho), floored at the pooled design effect of all rows (which is also what
a cell with no calls gets); this ``ci`` is the interval reported everywhere.
``ci_conservative`` (name kept from the validation run's tables) has no floor:
a cell with no calls treats each population as one trial, which is wider, but a
cell with calls uses its own design effect alone and can be NARROWER than ``ci``. Per-frequency cells (20 loci, one per
population) are independent, so their CI is plain Wilson.

Truth columns: ``true2`` = the TRUE midpoint tree needs >= 2 arrangement
changes (Fitch), i.e. real between-arrangement discordance in the simulated
genealogy; ``wmean`` = span-weighted mean true Fitch count.

usage: fpr_table.py ROWS.csv[.gz] [...] [--out-json flux_table.json] [--out-md flux_table.md]
"""
from __future__ import annotations

import argparse
import json
import math
import sys

import numpy as np
import pandas as pd

DEPTHS = ["very_recent", "recent", "young", "old"]
KYA = {"very_recent": 50, "recent": 100, "young": 250, "old": 500}
RHOS = [0.0, 1e-8, 1e-6]
XS = [0.01, 0.02, 0.05, 0.1, 0.25, 0.5]
RATES = [1e-6, 6e-6, 1e-5, 1.4e-5, 1e-4]
RN = {1e-6: "1e-6", 6e-6: "6e-6", 1e-5: "1e-5", 1.4e-5: "1.4e-5", 1e-4: "1e-4"}
LIT = (6e-6, 1.4e-5)


def wilson(k, n, z=1.959964):
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def cluster_ci(kn_by_stratum, deff_floor=None):
    """Population-clustered 95% CI of a pooled proportion; kn_by_stratum maps
    stratum -> [(k, n) per population]. Returns (lo, hi, n_populations, deff)."""
    K = sum(k for v in kn_by_stratum.values() for k, _ in v)
    N = sum(n for v in kn_by_stratum.values() for _, n in v)
    npop = sum(len(v) for v in kn_by_stratum.values())
    if N == 0:
        return float("nan"), float("nan"), npop, float("nan")
    p = K / N
    if K == 0 or K == N:
        deff = N / npop if deff_floor is None else deff_floor
    else:
        v = 0.0
        for st in kn_by_stratum.values():
            a = np.array(st, float)
            z = a[:, 0] - p * a[:, 1]
            C = len(a)
            if C > 1:
                v += C / (C - 1) * ((z - z.mean()) ** 2).sum()
        v /= N * N
        deff = max(1.0 if deff_floor is None else deff_floor, v / (p * (1 - p) / N))
    neff = N / deff
    lo, hi = wilson(p * neff, neff)
    return lo, hi, npop, deff


def strata(df, col="call_recurrent", by=("depth", "rho")):
    out = {}
    for key, g in df.groupby(list(by) + ["pop_root"]):
        out.setdefault(key[:-1], []).append((int(g[col].sum()), len(g)))
    return out


def pooled_deff(df, col):
    st = {}
    for key, g in df.groupby(["g", "depth", "rho", "pop_root"]):
        st.setdefault(key[:3], []).append((int(g[col].sum()), len(g)))
    return cluster_ci(st)[3]


def load_rows(paths):
    df = pd.concat([pd.read_csv(p) for p in paths], ignore_index=True)
    if "arm" in df.columns:                      # validation-run files: keep the heterokaryotype arm
        df = df[df.arm == "R"].copy()
    if df["error"].notna().any() and (df["error"].fillna("") != "").any():
        bad = df[df["error"].fillna("") != ""]
        sys.exit(f"{len(bad)} rows carry an error, e.g. pop_root {bad.pop_root.iloc[0]}: {bad.error.iloc[0]}")
    df = df.drop_duplicates("locus_root", keep="first")
    # one canonical order, so means are summed in the same order whatever the input files' order
    df = df.sort_values(["popcell", "rep", "inv_freq"], kind="mergesort").reset_index(drop=True)
    df["true2"] = (df.true_pars_mid >= 2).astype(int)
    return df


def build(df):
    floor = {c: pooled_deff(df, c) for c in ("call_recurrent", "true2")}
    J = {"pooled_deff": floor, "n_rows": int(len(df)), "n_populations": int(df.pop_root.nunique())}

    def sel(g=None, depth=None, rho=None, x=None):
        d = df
        if g is not None:
            d = d[np.isclose(d.g, g, rtol=1e-6, atol=0)]
        if depth is not None:
            d = d[d.depth == depth]
        if rho is not None:
            d = d[d.rho == rho]
        if x is not None:
            d = d[np.isclose(d.inv_freq, x)]
        return d

    def rec(d, col="call_recurrent"):
        st = strata(d, col)
        lo, hi, npop, deff = cluster_ci(st, floor[col])
        lo0, hi0, _, _ = cluster_ci(st)
        return dict(k=int(d[col].sum()), n=int(len(d)), populations=npop, ci=[lo, hi], deff=deff,
                    ci_conservative=[lo0, hi0])

    def truth(d):
        dd = d[d.true2 == 1]
        return dict(true2=[int(d.true2.sum()), int(len(d))], call=[int(d.call_recurrent.sum()), int(len(d))],
                    wmean=float(d.true_pars_wmean.mean()), ntrees=float(d.n_trees.mean()),
                    call_given_true2=[int(dd.call_recurrent.sum()), int(len(dd))])

    cells, xcells, rate_rho, stratum, tr, tr_rho = {}, {}, {}, {}, {}, {}
    for g in RATES:
        if not len(sel(g)):
            continue
        for d in DEPTHS:
            for r in RHOS:
                cells[f"{g:g}|{d}|{r:g}"] = rec(sel(g, d, r))
                for x in XS:
                    dx = sel(g, d, r, x)
                    k, n = int(dx.call_recurrent.sum()), int(len(dx))
                    xcells[f"{g:g}|{d}|{r:g}|{x:g}"] = dict(k=k, n=n, ci=list(wilson(k, n)),
                                                             true2=int(dx.true2.sum()))
        for r in RHOS:
            rate_rho[f"{g:g}|rho={r:g}"] = rec(sel(g, rho=r))
            tr_rho[f"{g:g}|{r:g}"] = truth(sel(g, rho=r))
        rate_rho[f"{g:g}|rho=all (summary)"] = rec(sel(g))
        labs = ([("all 72 depth × ρ × x cells", None, None)]
                + [(f"ρ = {r:g} (4 depths)", None, r) for r in RHOS]
                + [(f"{d} ({KYA[d]} kya, 3 ρ)", d, None) for d in DEPTHS])
        for lab, d, r in labs:
            stratum[f"{g:g}|{lab}"] = rec(sel(g, d, r))
        tr[f"{g:g}"] = truth(sel(g))
    J.update(cell=cells, x_cell=xcells, rate_rho=rate_rho, stratum=stratum, truth=tr, truth_rho=tr_rho)
    return J


def fmt(e):
    k, n = e["k"], e["n"]
    if n == 0:
        return "—"
    lo, hi = e["ci"]
    return f"{k}/{n} {100 * k / n:.1f}% [{100 * lo:.1f}–{100 * hi:.1f}]"


def markdown(J):
    rates = [g for g in RATES if f"{g:g}" in J["truth"]]
    fl = J["pooled_deff"]
    L = ["# Gene-conversion flux table: classifier FPR for single-event inversions", "",
         "Exchange between arrangements = gene-conversion tracts (Palsson 2025 tract law) copied only in "
         "heterokaryotypic meioses, at per-site conversion probability g per heterokaryotypic meiosis "
         "(simulations/gene_conversion/fwd_gc.py). 6e-6 and 1.4e-5 are the literature human rates. "
         f"{J['n_rows']} loci from {J['n_populations']} independent forward populations; each "
         "age × ρ cell is 20 populations × 6 inverted-allele frequencies = 120 loci.", "",
         "Cells: k/n loci called recurrent (FPR), 95% CI clustered by population (Kish-adjusted Wilson, "
         f"design effect floored at the pooled value: calls {fl['call_recurrent']:.2f}, truth {fl['true2']:.2f}).", ""]
    L += ["## FPR by rate and stratum", "",
          "| stratum | " + " | ".join(f"g = {RN[g]}" for g in rates) + " |",
          "|---|" + "---|" * len(rates)]
    for lab in ["all 72 depth × ρ × x cells"] + [f"ρ = {r:g} (4 depths)" for r in RHOS] \
            + [f"{d} ({KYA[d]} kya, 3 ρ)" for d in DEPTHS]:
        L.append(f"| {lab} | " + " | ".join(fmt(J["stratum"][f"{g:g}|{lab}"]) for g in rates) + " |")
    L += ["", "## FPR by age × ρ (120 loci = 20 populations per cell)", "",
          "| age | ρ | " + " | ".join(f"g = {RN[g]}" for g in rates) + " |",
          "|---|---|" + "---|" * len(rates)]
    for d in DEPTHS:
        for r in RHOS:
            L.append(f"| {d} ({KYA[d]} kya) | {r:g} | "
                     + " | ".join(fmt(J["cell"][f"{g:g}|{d}|{r:g}"]) for g in rates) + " |")
    L += ["", "## Truth and calls by rate (pooled over age, ρ and x)", "",
          "| g | true midpoint Fitch ≥ 2 | span-weighted true Fitch | FPR | calls given discordant true midpoint tree |",
          "|---|---|---|---|---|"]
    for g in rates:
        t = J["truth"][f"{g:g}"]
        L.append(f"| {RN[g]} | {t['true2'][0]}/{t['true2'][1]} | {t['wmean']:.3f} | {t['call'][0]}/{t['call'][1]} | "
                 f"{t['call_given_true2'][0]}/{t['call_given_true2'][1]} |")
    L += ["", "## Per inverted-allele frequency (20 loci per cell, one per population; k/n called recurrent)", "",
          "| age | ρ | x | " + " | ".join(f"g = {RN[g]}" for g in rates) + " |",
          "|---|---|---|" + "---|" * len(rates)]
    for d in DEPTHS:
        for r in RHOS:
            for x in XS:
                L.append(f"| {d} | {r:g} | {x:g} | " + " | ".join(
                    "{k}/{n}".format(**J["x_cell"][f"{g:g}|{d}|{r:g}|{x:g}"]) for g in rates) + " |")
    return "\n".join(L) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("rows", nargs="+")
    ap.add_argument("--out-json", default=None)
    ap.add_argument("--out-md", default=None)
    a = ap.parse_args(argv)
    J = build(load_rows(a.rows))
    if a.out_json:
        with open(a.out_json, "w") as fh:
            json.dump(J, fh, indent=1, sort_keys=True)
            fh.write("\n")
    md = markdown(J)
    if a.out_md:
        open(a.out_md, "w").write(md)
    else:
        print(md)


if __name__ == "__main__":
    main()
