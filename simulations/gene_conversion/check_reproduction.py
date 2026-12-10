#!/usr/bin/env python3
"""Reproduction check for the gene-conversion flux table against the 9-10 Dec
2026 validation run (gc_fpr), cell by cell. Each comparison reports the number
of differing entries and the largest absolute difference.

  resim   populations re-simulated now with gc_run.py (a stratified sample:
          every rate x age x rho cell) vs the committed rows for the same
          populations: identity fields, classifier output (n_sites,
          tree_n_events, call_recurrent), true-genealogy statistics (Fitch
          counts, local trees, pi, dxy) and seeds; must be bit-identical and
          cover every cell of the grid.
  rows    the committed rows (--new) vs the validation run's own CSVs (--ref).
  table   fpr_table.build() on the committed rows vs on the validation rows:
          every numeric leaf (k, n, populations, CIs, design effects, truth).
  report  (with --ref-tables) the committed table vs the validation run's own
          tables.json, for every heterokaryotype-arm entry it holds (keys
          TR|g|age|rho, T2|R|g|rho=..., T1|R|g|stratum, T5|R|g, T6|R|g|rho);
          allows 1e-12 relative for float summation order.

usage: check_reproduction.py --new gc_rows.csv.gz --ref VAL/gc*_s*.csv [--resim R1.csv ...]
                             [--ref-tables VAL/tables.json] [--out reproduction.json]
Exit status 0 iff every comparison has zero differing entries.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fpr_table  # noqa: E402

ID_FIELDS = ["depth", "rho", "g", "inv_freq", "rep", "popcell", "pop_root", "gens", "n_inv_hap", "n_dir_hap"]
OUT_FIELDS = ["n_sites", "tree_n_events", "call_recurrent", "true_pars_mid", "true_pars_wmean", "n_trees",
              "pi_inv", "pi_dir", "dxy", "iqtree_seed", "sample_seed", "mutation_seed"]


def _diff(a, b):
    """(differs, abs difference or None for non-numeric)."""
    try:
        fa, fb = float(a), float(b)
    except (TypeError, ValueError):
        return (str(a) != str(b)), None
    if math.isnan(fa) and math.isnan(fb):
        return False, 0.0
    if math.isnan(fa) or math.isnan(fb):
        return True, math.inf
    return fa != fb, abs(fa - fb)


def compare_rows(new, ref):
    n = new.set_index("locus_root")
    r = ref.set_index("locus_root")
    missing = sorted(set(r.index) - set(n.index))
    extra = sorted(set(n.index) - set(r.index))
    common = sorted(set(r.index) & set(n.index))
    per_field = {}
    rows_differing = set()
    for f in ID_FIELDS + OUT_FIELDS:
        cnt, mx = 0, 0.0
        for lr, a, b in zip(common, n.loc[common, f].tolist(), r.loc[common, f].tolist()):
            d, ad = _diff(a, b)
            if d:
                cnt += 1
                rows_differing.add(lr)
            if ad is not None:
                mx = max(mx, ad)
        per_field[f] = dict(differing=cnt, max_abs_diff=mx)
    return dict(n_new=len(n), n_ref=len(r), matched=len(common), missing_in_new=len(missing),
                extra_in_new=len(extra), rows_differing=len(rows_differing),
                max_abs_diff=max(v["max_abs_diff"] for v in per_field.values()), per_field=per_field,
                first_missing=missing[:5], first_differing=sorted(rows_differing)[:5])


def leaves(obj, prefix=""):
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield from leaves(v, f"{prefix}/{k}" if prefix else str(k))
    elif isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            yield from leaves(v, f"{prefix}[{i}]")
    else:
        yield prefix, obj


def compare_trees(a, b, rtol=0.0):
    """Differing = beyond relative tolerance rtol (0 = bit-exact); bit-level differences are counted apart."""
    la, lb = dict(leaves(a)), dict(leaves(b))
    keys = sorted(set(la) | set(lb))
    cnt, exact, mx, first = 0, 0, 0.0, []
    only = [k for k in keys if (k in la) != (k in lb)]
    for k in keys:
        if k not in la or k not in lb:
            continue
        d, ad = _diff(la[k], lb[k])
        exact += int(d)
        if d and ad is not None and not math.isinf(ad) and ad <= rtol * max(abs(float(la[k])), abs(float(lb[k]))):
            d = False
        if d:
            cnt += 1
            if len(first) < 5:
                first.append([k, la[k], lb[k]])
        if ad is not None and not math.isinf(ad):
            mx = max(mx, ad)
    return dict(entries=len(keys) - len(only), differing=cnt, not_bit_identical=exact, rtol=rtol,
                keys_only_in_one=len(only),
                max_abs_diff=mx, first_differing=first, first_only=only[:5])


def map_validation_tables(T):
    """The validation run's tables.json heterokaryotype-arm entries, under fpr_table.build()'s keys."""
    out = {}
    for k, v in T.items():
        p = k.split("|")
        if p[0] == "TR":                                  # TR|g|depth|rho
            out[f"cell/{p[1]}|{p[2]}|{p[3]}"] = v
        elif p[0] == "T2" and p[1] == "R":                # T2|R|g|rho=...
            out[f"rate_rho/{p[2]}|{p[3]}"] = v
        elif p[0] == "T1" and p[1] == "R":                # T1|R|g|label
            out[f"stratum/{p[2]}|{p[3]}"] = v
        elif p[0] == "T5" and p[1] == "R":                # T5|R|g
            out[f"truth/{p[2]}"] = {kk: vv for kk, vv in v.items()}
        elif p[0] == "T6" and p[1] == "R":                # T6|R|g|rho
            out[f"truth_rho/{p[2]}|{p[3]}"] = v
    return out


def compare_validation_tables(J, T):
    want = map_validation_tables(T)
    got = {}
    for key, v in want.items():
        sect, sub = key.split("/", 1)
        e = J[sect].get(sub)
        got[key] = None if e is None else {kk: e[kk] for kk in v if kk in e}
    # the validation run averaged the same values in another order: allow 1e-12 relative (float rounding)
    res = compare_trees(got, want, rtol=1e-12)
    res["validation_entries"] = len(want)
    res["absent_in_new"] = sorted(k for k, v in got.items() if v is None)[:5]
    return res


def resim_coverage(resim):
    """Populations re-simulated per (g, age, rho) cell, over the full grid's cells."""
    import gc_run
    cells = {(g, d, r) for _, d, r, g in gc_run.popcells()}
    have = resim.groupby(["g", "depth", "rho"]).pop_root.nunique()
    per = {f"{g:g}|{d}|{r:g}": int(have.get((g, d, r), 0)) for g, d, r in sorted(cells)}
    return dict(populations=int(resim.pop_root.nunique()), loci=int(len(resim)),
                cells=len(cells), cells_covered=sum(v > 0 for v in per.values()),
                min_per_cell=min(per.values()), per_cell=per)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--new", nargs="+", required=True, help="committed rows (gc_rows.csv.gz)")
    ap.add_argument("--ref", nargs="+", required=True, help="validation run per-locus CSVs")
    ap.add_argument("--resim", nargs="+", default=None, help="rows re-simulated now with gc_run.py")
    ap.add_argument("--ref-tables", default=None)
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    new, ref = fpr_table.load_rows(a.new), fpr_table.load_rows(a.ref)
    rep = {}
    if a.resim:
        rs = fpr_table.load_rows(a.resim)
        rep["resim"] = compare_rows(rs, new[new.pop_root.isin(set(rs.pop_root))])
        rep["resim"]["coverage"] = resim_coverage(rs)
    rep["rows"] = compare_rows(new, ref)
    Jn, Jr = fpr_table.build(new), fpr_table.build(ref)
    rep["table"] = compare_trees(Jn, Jr)
    if a.ref_tables:
        rep["report"] = compare_validation_tables(Jn, json.load(open(a.ref_tables)))

    def rows_ok(r):
        return r["rows_differing"] == 0 and r["missing_in_new"] == 0 and r["extra_in_new"] == 0
    ok = (rows_ok(rep["rows"])
          and ("resim" not in rep or (rows_ok(rep["resim"])
                                      and rep["resim"]["coverage"]["cells_covered"] == rep["resim"]["coverage"]["cells"]))
          and rep["table"]["differing"] == 0 and rep["table"]["keys_only_in_one"] == 0
          and ("report" not in rep or (rep["report"]["differing"] == 0 and rep["report"]["keys_only_in_one"] == 0)))
    rep["ok"] = ok
    if "resim" in rep:
        r, c = rep["resim"], rep["resim"]["coverage"]
        print(f"resim:  {c['populations']} populations re-simulated ({c['loci']} loci), {c['cells_covered']}/{c['cells']} "
              f"rate x age x rho cells, >= {c['min_per_cell']} per cell; {r['matched']}/{r['n_ref']} loci matched, "
              f"{r['rows_differing']} differing, largest abs diff {r['max_abs_diff']:g}")
    r = rep["rows"]
    print(f"rows:   {r['matched']}/{r['n_ref']} loci matched, {r['missing_in_new']} missing, {r['extra_in_new']} extra, "
          f"{r['rows_differing']} differing, largest abs diff {r['max_abs_diff']:g}")
    t = rep["table"]
    print(f"table:  {t['entries']} entries, {t['differing']} differing, {t['keys_only_in_one']} unmatched keys, "
          f"largest abs diff {t['max_abs_diff']:g}")
    if "report" in rep:
        t = rep["report"]
        print(f"report: {t['validation_entries']} validation-run table entries ({t['entries']} numbers), "
              f"{t['differing']} differing beyond 1e-12 relative ({t['not_bit_identical']} not bit-identical), "
              f"{t['keys_only_in_one']} unmatched, largest abs diff {t['max_abs_diff']:g}")
    print("REPRODUCED" if ok else "NOT REPRODUCED")
    if a.out:
        with open(a.out, "w") as fh:
            json.dump(rep, fh, indent=1, sort_keys=True, default=float)
            fh.write("\n")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
