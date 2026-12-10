#!/usr/bin/env python3
"""Gene-conversion grid: classifier false-recurrent rate (FPR) for single-event
inversions when the arrangements exchange sequence only by gene-conversion
tracts in heterokaryotypes (fwd_gc.py).

Grid: 4 inversion ages x 3 recombination rates x 5 conversion rates
g in {1e-6, 6e-6, 1e-5, 1.4e-5, 1e-4} x 20 replicate populations; each
population is sampled at the 6 inverted-allele frequencies x (240 haplotypes),
so a (g, age, rho) cell is 20 independent populations = 120 loci. g is the
per-site conversion probability per heterokaryotypic meiosis; 6e-6 (Williams
2015 5.9e-6, Halldorsson 2016 7.0e-6) and 1.4e-5 (Palsson 2025 including long
maternal tracts) are the literature human rates.

Classifier: the unchanged reference stages, exactly as for every other
recurrence simulation in this repository (refsim.mapping_hap_SV ->
write_fasta -> run_iqtree -> min_mutations; 0 segregating sites -> 1 event;
call = Fitch >= 2).

Seeds. Population root 41,000,000 + popcell*20 + rep; locus root
42,000,000 + (popcell*6 + xi)*20 + rep. ``popcell`` is the cell's index in the
enumeration of the 9-10 Dec 2026 validation run (gc_fpr), which also held two
validation-only arms; those cells are not run here, but their indices are
kept so every seed below is the one that run used and the table reproduces it
exactly (check_reproduction.py). Concretely: the 36 cells at g = 1e-6, 1e-5,
1e-4 are popcells 0-35 (age, then rho, then g, in the orders below), and the
24 cells at the literature rates 6e-6, 1.4e-5 are popcells 78-101.

usage: gc_run.py --shard K --nshards N --procs P --out OUT.csv [--list]
       [--rates 1e-6,6e-6,...] [--limit N] [--skip-done A.csv,B.csv]
Needs REFSIM_DIR (default ../refsim) and IQTREE_BIN as for refsim.py.
"""
from __future__ import annotations

import argparse
import csv
import itertools
import os
import shutil
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.environ.get("REFSIM_DIR", os.path.join(os.path.dirname(HERE), "refsim")))

DEPTHS = ["very_recent", "recent", "young", "old"]
T_INV = {"old": 500_000, "young": 250_000, "recent": 100_000, "very_recent": 50_000}
RHOS = [0.0, 1e-8, 1e-6]
FREQS = [0.01, 0.02, 0.05, 0.10, 0.25, 0.50]
REPS = 20
SAMPLE_HAP = 240
GC_RATES = [1e-6, 1e-5, 1e-4]
LIT_RATES = [6e-6, 1.4e-5]
RATES = sorted(GC_RATES + LIT_RATES)
LIT_POPCELL0 = 78          # first literature-rate popcell in the validation run's enumeration
POP_SEED0 = 41_000_000
LOCUS_SEED0 = 42_000_000
# CPU-s per locus (classifier) and per 1,000 forward generations, measured in the validation run
IQ_S = {0.0: 20.0, 1e-8: 155.0, 1e-6: 530.0}
FWD_S = {0.0: 1.5, 1e-8: 1.5, 1e-6: 10.0}


def popcells():
    """[(popcell, depth, rho, g)] for every cell of the grid, with the validation run's indices."""
    cells = [(pc, d, rho, g) for pc, ((d, rho), g) in
             enumerate(itertools.product(itertools.product(DEPTHS, RHOS), GC_RATES))]
    cells += [(LIT_POPCELL0 + i, d, rho, g) for i, ((d, rho), g) in
              enumerate(itertools.product(itertools.product(DEPTHS, RHOS), LIT_RATES))]
    return cells


def units(rates=None):
    """One unit = one forward population and its 6 sampled loci. Ordered by
    descending cost so shards dealt round-robin are balanced."""
    out = []
    for pc, d, rho, g in popcells():
        if rates is not None and not any(abs(g - r) <= 1e-12 * r for r in rates):
            continue
        for r in range(REPS):
            gens = T_INV[d] // 25
            cost = gens / 1000 * FWD_S[rho] + len(FREQS) * IQ_S[rho]
            out.append(dict(depth=d, rho=rho, g=g, rep=r, popcell=pc,
                            pop_root=POP_SEED0 + pc * REPS + r,
                            locus_roots=[LOCUS_SEED0 + (pc * len(FREQS) + xi) * REPS + r
                                         for xi in range(len(FREQS))],
                            cost=cost))
    out.sort(key=lambda u: (-u["cost"], u["popcell"], u["rep"]))
    return out


def fitch_tree(tree, is_inv):
    """Fitch count of the arrangement trait on one tskit tree (all roots)."""
    state = {}
    cost = 0
    for u in tree.nodes(order="postorder"):
        if tree.is_sample(u) and tree.num_children(u) == 0:
            state[u] = 2 if is_inv[u] else 1
            continue
        kids = [state[c] for c in tree.children(u)]
        if not kids:
            continue
        s = kids[0]
        for k in kids[1:]:
            if s & k:
                s &= k
            else:
                s |= k
                cost += 1
        state[u] = s
    return cost


def popgen(mts, n_inv_hap):
    """Diversity, divergence and the TRUE genealogy's Fitch counts (midpoint
    tree and span-weighted mean over the locus)."""
    samples = list(mts.samples())
    inv, dirr = samples[:n_inv_hap], samples[n_inv_hap:]
    is_inv = {u: (i < n_inv_hap) for i, u in enumerate(samples)}
    out = {}
    out["pi_inv"] = float(mts.diversity([inv], mode="site")[0]) if len(inv) >= 2 else float("nan")
    out["pi_dir"] = float(mts.diversity([dirr], mode="site")[0])
    out["dxy"] = float(mts.divergence([inv, dirr], mode="site"))
    L = mts.sequence_length
    out["true_pars_mid"] = fitch_tree(mts.at(L / 2), is_inv)
    tot = 0.0
    for tr in mts.trees():
        tot += fitch_tree(tr, is_inv) * tr.span
    out["true_pars_wmean"] = tot / L
    out["n_trees"] = mts.num_trees
    return out


_BACKBONE = None
_SCRATCH = None


def _init(scratch):
    global _BACKBONE, _SCRATCH
    import refsim
    _BACKBONE = refsim.load_reference()
    _SCRATCH = scratch


def run_unit(u):
    import refsim
    import fwd_gc
    rows = []
    t0 = time.time()
    base = dict(depth=u["depth"], rho=u["rho"], g=u["g"], rep=u["rep"],
                popcell=u["popcell"], pop_root=u["pop_root"])
    try:
        pop_seed = fwd_gc.streams(u["pop_root"])[0]
        pop = fwd_gc.forward_population(T_INV[u["depth"]], u["rho"], u["g"], pop_seed)
        fwd_s = time.time() - t0
    except Exception as exc:  # noqa: BLE001
        return [dict(base, error="forward: " + repr(exc)[:280], fwd_secs=round(time.time() - t0, 1))]
    for x, lroot in zip(FREQS, u["locus_roots"]):
        t1 = time.time()
        row = dict(base, inv_freq=x, locus_root=lroot, fwd_secs=round(fwd_s, 1), gens=pop["gens"])
        workdir = tempfile.mkdtemp(prefix="gc_", dir=_SCRATCH)
        try:
            mts, sample_ids, meta = fwd_gc.sample_locus(pop, SAMPLE_HAP, x, lroot)
            row.update(n_inv_hap=2 * meta["n_inv_sample"], n_dir_hap=2 * meta["n_direct_sample"],
                       iqtree_seed=meta["iqtree_seed"], sample_seed=meta["sample_seed"],
                       mutation_seed=meta["mutation_seed"])
            row.update(popgen(mts, 2 * meta["n_inv_sample"]))
            mapping = refsim.mapping_hap_SV(sample_ids)
            aln = os.path.join(workdir, "locus.fa")
            n_sites = refsim.write_fasta(aln, mts, sample_ids, _BACKBONE)
            if n_sites == 0:
                n_events = 1                    # run_grid.py convention
            else:
                tf = refsim.run_iqtree(aln, os.path.join(workdir, "locus"), seed=meta["iqtree_seed"])
                n_events = int(refsim.min_mutations(tf, mapping))
            row.update(n_sites=n_sites, tree_n_events=n_events, call_recurrent=int(n_events >= 2),
                       error="")
        except Exception as exc:  # noqa: BLE001
            row.update(error=repr(exc)[:300])
        finally:
            shutil.rmtree(workdir, ignore_errors=True)
        row["cls_secs"] = round(time.time() - t1, 1)
        rows.append(row)
    return rows


FIELDS = ["depth", "rho", "g", "inv_freq", "rep", "popcell", "pop_root", "locus_root",
          "gens", "n_inv_hap", "n_dir_hap", "n_sites", "tree_n_events", "call_recurrent",
          "true_pars_mid", "true_pars_wmean", "n_trees", "pi_inv", "pi_dir", "dxy",
          "iqtree_seed", "sample_seed", "mutation_seed", "fwd_secs", "cls_secs", "host", "error"]


def _floats(s):
    return [float(v) for v in s.split(",")] if s else None


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--procs", type=int, default=8)
    ap.add_argument("--rates", default=None, help="comma-separated subset of conversion rates")
    ap.add_argument("--pop-roots", default=None, help="comma-separated population roots to run (spot checks)")
    ap.add_argument("--limit", type=int, default=None, help="run only the first N units of this shard")
    ap.add_argument("--skip-done", default=None, help="csv(s): skip units whose 6 rows exist without error")
    ap.add_argument("--scratch", default=os.environ.get("TMPDIR", "/tmp"))
    ap.add_argument("--out")
    ap.add_argument("--list", action="store_true")
    a = ap.parse_args(argv)
    us = units(_floats(a.rates))
    if a.pop_roots:
        keep = {int(v) for v in a.pop_roots.split(",")}
        us = [u for u in us if u["pop_root"] in keep]
    if a.list:
        tot = sum(u["cost"] for u in us)
        print(f"{len(us)} units, est {tot / 3600:.1f} CPU-h")
        for k in range(a.nshards):
            mine = us[k::a.nshards]
            print(k, len(mine), round(sum(u["cost"] for u in mine) / 3600, 1))
        return
    if a.skip_done:
        done = {}
        for p in a.skip_done.split(","):
            if os.path.exists(p):
                for r in csv.DictReader(open(p)):
                    if not r.get("error"):
                        done[r["pop_root"]] = done.get(r["pop_root"], 0) + 1
        us = [u for u in us if done.get(str(u["pop_root"]), 0) < len(FREQS)]
    mine = us[a.shard::a.nshards]
    if a.limit is not None:
        mine = mine[:a.limit]
    host = os.uname().nodename
    print(f"[gc shard {a.shard}/{a.nshards}] {len(mine)} units on {host}, {a.procs} procs, "
          f"est {sum(u['cost'] for u in mine) / 3600:.1f} CPU-h", flush=True)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    os.makedirs(a.scratch, exist_ok=True)
    new = not os.path.exists(a.out)
    fh = open(a.out, "a", newline="")
    w = csv.DictWriter(fh, fieldnames=FIELDS, extrasaction="ignore")
    if new:
        w.writeheader()
    t0 = time.time()
    from multiprocessing import get_context
    with get_context("spawn").Pool(a.procs, initializer=_init, initargs=(a.scratch,),
                                   maxtasksperchild=4) as pool:
        for i, rows in enumerate(pool.imap_unordered(run_unit, mine, chunksize=1)):
            for row in rows:
                row["host"] = host
                w.writerow(row)
            fh.flush()
            print(f"  {i + 1}/{len(mine)} {rows[0]['depth']} rho={rows[0]['rho']} "
                  f"g={rows[0]['g']} rep={rows[0]['rep']} calls={[r.get('call_recurrent') for r in rows]} "
                  f"{time.time() - t0:.0f}s", flush=True)
    fh.close()
    print(f"done {len(mine)} units in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
