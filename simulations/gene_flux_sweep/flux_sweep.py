#!/usr/bin/env python3
"""Gene-flux sweep of the recurrence classifier (Reviewer 1, round 2).

Supplemental Table S23 (flux 0 to 1e-4 per lineage per generation) is built
from two runs plus two small scripts in this directory:

  1. flux 0, 1e-8, 1e-7, 1e-6: the Table S5 gene-flux grid with its own seeds,
     run with the unchanged driver (11,520 loci):
         python ../refsim/run_grid.py --task gene_flux --out out/orig.csv
  2. flux 1e-5, 1e-4: the same design with new seeds (this script, task ext;
     5,760 loci):
         python flux_sweep.py --task ext --flux 1e-5,1e-4 --out out/ext.csv
  3. python fpr_table.py --orig out/orig.csv --ext out/ext.csv --outdir out
     (k/n and Wilson 95% intervals per class x flux x age x rho [x frequency];
     writes out/flux_table.md and out/flux_table.json)
  4. python make_table_s23.py out/flux_table.json Supplemental_Table_S23.xlsx

Both drivers take --shard K --nshards N (pass every shard's CSV to step 3) and
--procs, and need ../refsim/requirements.txt and IQ-TREE (iqtree2 on PATH, or
IQTREE_BIN). The published counts were computed with msprime 1.4.2, tskit 1.0.4
and IQ-TREE 2.1.2 on x86-64 Linux; msprime output differs on arm64 macOS for
some loci, so counts from other platforms can differ locus by locus.

Wraps the authors' own pipeline, ferromic simulations/refsim/refsim.py
(SauersML/ferromic @ 0aa57692c4f49c676a790757aa25d930191c7b34), unchanged:
the same msprime demographies, the same VCF-equivalent alignment, the same
IQ-TREE call (-m MFPMERGE -keep-ident -o CMP_CMP_0 -seed SEED) and the same
Fitch count on the orientation trait (recurrent iff count >= 2).

Tasks (one locus = one grid row; seeds are fixed by the grid, never by the shard):

  orig     the authors' gene_flux grid (run_grid.build_grid('gene_flux')),
           their seeds, filtered by --flux etc. Used to check that this setup
           reproduces Table S5.
  ext      the same design (single + recurrent, 4 depths, 3 rho, 6 x, 20 reps)
           at flux 1e-5, 1e-4, 1e-3 per lineage per generation (and 1e-6 for a
           fresh-seed baseline). Seeds 31,000,000 + cell*20 + rep.
  freq     corrected single-event model (R1 point 2): the inverted class starts
           as ONE haplotype at t_inv and grows to x*N_a today (the authors'
           demography_growth), the direct class is N_a(1-x(t)), and flux is
           count-balanced: an inverted lineage moves to direct at phi(1-x(t)),
           a direct lineage to inverted at phi*x(t). Seeds 32,000,000 + ...
  ongoing  R1's ongoing low-rate re-creation model: inverted class x*N_a and
           direct class (1-x)*N_a held at constant size, whole-block exchange
           (re-creation of the inverted or the direct arrangement on the other
           background) at per-lineage rate phi(1-x) (inv->dir) and phi*x
           (dir->inv) backwards in time, i.e. Charlesworth (2023)'s panmictic
           model with rho_CW = 4 N_a phi. origin = 'eq' (no first event: the
           equilibrium) or a first-origin time in years at which the inverted
           class is a single haplotype (all inverted lineages left coalesce
           there) and before which all lineages are in one ancestral population. Seeds 33,000,000 + ...

Per locus, besides the classifier call, writes tskit summary statistics on the
sampled haplotypes (site mode, per bp): pi_inv, pi_dir, dxy, Hudson FST
(1 - mean(pi_inv, pi_dir)/dxy), the frequency-weighted FST of Charlesworth
(2023) eq 5f, and true_pars_mid = Fitch count of the orientation trait on the
TRUE msprime tree at the locus midpoint (true_pars_wmean: span-weighted mean
over all marginal trees).

--stats-only skips IQ-TREE (classifier columns empty); used for the
many-replicate diversity/divergence comparison with theory.
"""
from __future__ import annotations

import argparse
import csv
import itertools
import math
import os
import shutil
import sys
import tempfile
import time

REFSIM_DIR = os.environ.get("REFSIM_DIR") or os.path.join(
    os.path.dirname(os.path.abspath(__file__)), os.pardir, "refsim")
sys.path.insert(0, REFSIM_DIR)
import refsim  # noqa: E402

N_A = refsim.N_A
GEN = refsim.GENERATION_TIME
DEPTHS = ["old", "young", "recent", "very_recent"]
RHOS = [0.0, 1e-8, 1e-6]
FREQS = [0.01, 0.02, 0.05, 0.10, 0.25, 0.50]
REPS = 20
SAMPLE_HAP = 240
M_WITHIN = 1e-8

EXT_FLUX = [1e-6, 1e-5, 1e-4, 1e-3]
EXT_SEED0 = 31_000_000
FREQ_FLUX = [0.0, 1e-6, 1e-5, 1e-4, 1e-3]
FREQ_SEED0 = 32_000_000
# Flux values at the paper's own scale: 4 N_a m = 1 and 5 (N_a = 6000); 1e-3
# (4 N_a m = 24) stands in for ~20. Separate seed bases so that the seeds of
# the cells above never change.
SCALED_FLUX = [1 / 24000, 5 / 24000]
EXT2_SEED0 = 34_000_000
FREQ2_SEED0 = 35_000_000
ONG_ORIGINS = ["eq", 250_000, 50_000]
ONG_RHOS = [0.0, 1e-8]
ONG_PHI = [1e-6, 1e-5, 1e-4, 1e-3]
ONG_FREQS = [0.05, 0.10, 0.25, 0.50]
ONG_SEED0 = 33_000_000


# ---------------------------------------------------------------------------
# New demographies
# ---------------------------------------------------------------------------
def demography_freq_balanced(t_inv_years, x0, phi, n_steps=64):
    """refsim.demography_growth (one founder -> x0*N_a) with balanced flux."""
    import msprime

    t_gen = t_inv_years / GEN
    alpha = refsim.growth_rate(t_inv_years, x0)
    de = msprime.Demography()
    de.add_population(name="P_I", initial_size=N_A * x0, growth_rate=alpha)
    de.add_population(name="P_D", initial_size=N_A * (1.0 - x0))
    de.add_population(name="P00", initial_size=N_A)
    if phi > 0:
        de.set_migration_rate(source="P_I", dest="P_D", rate=phi * (1 - x0))
        de.set_migration_rate(source="P_D", dest="P_I", rate=phi * x0)
    for i in range(1, n_steps):
        t = t_gen * i / n_steps
        x = x0 * math.exp(-alpha * t)
        de.add_population_parameters_change(
            time=t, population="P_D", initial_size=N_A * (1.0 - x))
        if phi > 0:
            de.add_migration_rate_change(time=t, source="P_I", dest="P_D",
                                         rate=phi * (1 - x))
            de.add_migration_rate_change(time=t, source="P_D", dest="P_I",
                                         rate=phi * x)
    de.add_population_split(time=t_gen, derived=["P_I", "P_D"], ancestral="P00")
    de.sort_events()
    return de


def demography_ongoing(x0, phi, origin_years):
    import msprime

    de = msprime.Demography()
    de.add_population(name="P_I", initial_size=N_A * x0)
    de.add_population(name="P_D", initial_size=N_A * (1.0 - x0))
    de.set_migration_rate(source="P_I", dest="P_D", rate=phi * (1 - x0))
    de.set_migration_rate(source="P_D", dest="P_I", rate=phi * x0)
    if origin_years != "eq":
        # First origin is ONE haplotype: every inverted lineage still separate
        # just below the origin coalesces there (instantaneous bottleneck of
        # effectively infinite strength), then the classes merge into P00.
        t_o = float(origin_years) / GEN
        de.add_population(name="P00", initial_size=N_A)
        de.add_instantaneous_bottleneck(time=t_o - 1e-6, population="P_I",
                                        strength=1e12)
        de.add_population_split(time=t_o, derived=["P_I", "P_D"], ancestral="P00")
    de.sort_events()
    return de


def simulate(job):
    """Return (mts, sample_ids, meta) for any task's row."""
    import msprime

    sc = job["scenario"]
    if sc in ("single", "recurrent"):
        t = refsim.TIME_DEPTHS[job["depth"]]
        return refsim.simulate(sc, t["t01_23"], t["t0_1"], t["t2_3"],
                               job["sample_size"], job["inv_freq"], job["rho"],
                               job.get("m_const", M_WITHIN), job["seed"],
                               m_flux=job["m_flux"], t_inv_years=t.get("t_inv"))
    # sample split identical to refsim.simulate
    n = job["sample_size"]
    num_inv = int(n * job["inv_freq"])
    nI = round(num_inv / 2)
    nD = round((n - num_inv) / 2)
    if sc == "single_freq":
        t = refsim.TIME_DEPTHS[job["depth"]]
        de = demography_freq_balanced(t["t_inv"], job["inv_freq"], job["m_flux"])
    elif sc == "ongoing":
        de = demography_ongoing(job["inv_freq"], job["m_flux"], job["origin"])
    else:
        raise ValueError(sc)
    sample_ids = (["I0%s_I0%s" % (i, i) for i in range(nI)]
                  + ["D1%s_D1%s" % (i, i) for i in range(nD)])
    ts = msprime.sim_ancestry(
        samples=[msprime.SampleSet(nI, population="P_I", ploidy=2),
                 msprime.SampleSet(nD, population="P_D", ploidy=2)],
        demography=de, sequence_length=refsim.SEQ_LENGTH,
        recombination_rate=job["rho"], random_seed=job["seed"])
    mts = msprime.sim_mutations(ts, rate=refsim.MU, random_seed=job["seed"])
    return mts, sample_ids, dict(frac_admix_i="", frac_admix_d="",
                                 n_inv_sample=nI, n_direct_sample=nD)


# ---------------------------------------------------------------------------
# Truth and summary statistics
# ---------------------------------------------------------------------------
def fitch_tree(tree, is_inv):
    """Fitch count of a binary trait on one tskit tree (all roots)."""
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
    samples = list(mts.samples())
    inv, dirr = samples[:n_inv_hap], samples[n_inv_hap:]
    is_inv = {u: (i < n_inv_hap) for i, u in enumerate(samples)}
    out = {}
    if len(inv) >= 2:
        out["pi_inv"] = float(mts.diversity([inv], mode="site")[0])
    else:
        out["pi_inv"] = float("nan")
    out["pi_dir"] = float(mts.diversity([dirr], mode="site")[0])
    out["dxy"] = float(mts.divergence([inv, dirr], mode="site"))
    L = mts.sequence_length
    mid = mts.at(L / 2)
    out["true_pars_mid"] = fitch_tree(mid, is_inv)
    tot = 0.0
    for tr in mts.trees():
        tot += fitch_tree(tr, is_inv) * tr.span
    out["true_pars_wmean"] = tot / L
    out["n_trees"] = mts.num_trees
    return out


# ---------------------------------------------------------------------------
# Grids
# ---------------------------------------------------------------------------
def build_grid(task):
    rows = []
    if task == "orig":
        sys.path.insert(0, os.path.dirname(refsim.__file__))
        import run_grid
        for j in run_grid.build_grid("gene_flux"):
            j = dict(j)
            j["task"] = "orig"
            rows.append(j)
        return rows
    if task == "ext":
        cells = list(itertools.product(["single", "recurrent"], DEPTHS, RHOS,
                                       EXT_FLUX, FREQS))
        for r in range(REPS):
            for c, (sc, d, rho, m, f) in enumerate(cells):
                rows.append(dict(task=task, scenario=sc, depth=d, rho=rho,
                                 m_flux=m, inv_freq=f, sample_size=SAMPLE_HAP,
                                 seed=EXT_SEED0 + c * REPS + r))
    elif task == "ext2":
        cells = list(itertools.product(["single", "recurrent"], DEPTHS, RHOS,
                                       SCALED_FLUX, FREQS))
        for r in range(REPS):
            for c, (sc, d, rho, m, f) in enumerate(cells):
                rows.append(dict(task="ext", scenario=sc, depth=d, rho=rho,
                                 m_flux=m, inv_freq=f, sample_size=SAMPLE_HAP,
                                 seed=EXT2_SEED0 + c * REPS + r))
    elif task == "freq2":
        cells = list(itertools.product(DEPTHS, RHOS, SCALED_FLUX, FREQS))
        for r in range(REPS):
            for c, (d, rho, m, f) in enumerate(cells):
                rows.append(dict(task="freq", scenario="single_freq", depth=d,
                                 rho=rho, m_flux=m, inv_freq=f,
                                 sample_size=SAMPLE_HAP,
                                 seed=FREQ2_SEED0 + c * REPS + r))
    elif task == "prio":
        return build_prio()
    elif task == "freq":
        cells = list(itertools.product(DEPTHS, RHOS, FREQ_FLUX, FREQS))
        for r in range(REPS):
            for c, (d, rho, m, f) in enumerate(cells):
                rows.append(dict(task=task, scenario="single_freq", depth=d,
                                 rho=rho, m_flux=m, inv_freq=f,
                                 sample_size=SAMPLE_HAP,
                                 seed=FREQ_SEED0 + c * REPS + r))
    elif task == "ongoing":
        cells = list(itertools.product(ONG_ORIGINS, ONG_RHOS, ONG_PHI, ONG_FREQS))
        for r in range(1000):            # stats-only runs use many more reps
            for c, (o, rho, m, f) in enumerate(cells):
                rows.append(dict(task=task, scenario="ongoing", origin=o,
                                 depth="", rho=rho, m_flux=m, inv_freq=f,
                                 sample_size=SAMPLE_HAP,
                                 seed=ONG_SEED0 + c * 1000 + r, rep=r))
    else:
        raise ValueError(task)
    return rows


def _sel(rows, sc=None, ms=None, rhos=None, maxrep=None):
    out = []
    for j in rows:
        if sc and j["scenario"] != sc:
            continue
        if ms is not None and not any(abs(j["m_flux"] - m) < 1e-15 for m in ms):
            continue
        if rhos is not None and j["rho"] not in rhos:
            continue
        if maxrep is not None and j.get("rep", 0) >= maxrep:
            continue
        out.append(j)
    return out


def build_prio():
    """All remaining work in one list, highest priority first:
    P1 single-event FPR at 1e-5, 1e-4; P2 single at 4N_a m = 1, 5 and 1e-3;
    P3 balanced frequency-consistent single model at the same flux values
    (rho 1e-8); P4 recurrent power at 1e-5, 1e-4, 1e-3; P5 rerun of the
    authors' m = 1e-6 single-event seeds; P6 ongoing-model trees (rho 1e-8);
    P7 balanced model at rho 0; P8 recurrent at 4N_a m = 1, 5.
    Each group keeps its grid order (replicate outer), so partial results are
    spread evenly over cells."""
    ext, ext2 = build_grid("ext"), build_grid("ext2")
    fq, fq2 = build_grid("freq"), build_grid("freq2")
    ong = build_grid("ongoing")
    orig = build_grid("orig")
    S = SCALED_FLUX
    if os.environ.get("R1_PRIO_ORDER", "v2") == "v1":
        groups = [
            _sel(ext, "single", [1e-5, 1e-4]),
            _sel(ext2, "single") + _sel(ext, "single", [1e-3]),
            _sel(fq2, rhos=[1e-8]) + _sel(fq, ms=[0.0, 1e-5, 1e-4, 1e-3], rhos=[1e-8]),
            _sel(ext, "recurrent", [1e-5, 1e-4, 1e-3]),
            _sel(orig, "single", [1e-6]),
            _sel(ong, rhos=[1e-8], maxrep=REPS),
            _sel(fq2, rhos=[0.0]) + _sel(fq, ms=[0.0, 1e-5, 1e-4, 1e-3], rhos=[0.0]),
            _sel(ext2, "recurrent"),
        ]
    else:
        # v2: the ext table (single AND recurrent at 1e-5, 1e-4) first; 1e-3
        # moved last. Same jobs and seeds, order only.
        groups = [
            _sel(ext, "single", [1e-5, 1e-4]),
            _sel(ext, "recurrent", [1e-5, 1e-4]),
            _sel(ext2, "single"),
            _sel(fq2, rhos=[1e-8]) + _sel(fq, ms=[0.0, 1e-5, 1e-4, 1e-3], rhos=[1e-8]),
            _sel(orig, "single", [1e-6]),
            _sel(ong, rhos=[1e-8], maxrep=REPS),
            _sel(fq2, rhos=[0.0]) + _sel(fq, ms=[0.0, 1e-5, 1e-4, 1e-3], rhos=[0.0]),
            _sel(ext2, "recurrent"),
            _sel(ext, "single", [1e-3]) + _sel(ext, "recurrent", [1e-3]),
        ]
    rows = []
    for g, grp in enumerate(groups, 1):
        for j in grp:
            j = dict(j)
            j["prio"] = g
            rows.append(j)
    return rows


# ---------------------------------------------------------------------------
# Worker
# ---------------------------------------------------------------------------
_BACKBONE = None
_SCRATCH = None
_STATS_ONLY = False


def _init(scratch, stats_only):
    global _BACKBONE, _SCRATCH, _STATS_ONLY
    _BACKBONE = refsim.load_reference()
    _SCRATCH = scratch
    _STATS_ONLY = stats_only


def run_one(job):
    t0 = time.time()
    row = dict(job)
    workdir = tempfile.mkdtemp(prefix="r1sim_", dir=_SCRATCH)
    try:
        mts, sample_ids, meta = simulate(job)
        row.update(frac_admix_i=meta["frac_admix_i"],
                   frac_admix_d=meta["frac_admix_d"],
                   n_inv_hap=2 * meta["n_inv_sample"],
                   n_dir_hap=2 * meta["n_direct_sample"])
        row.update(popgen(mts, 2 * meta["n_inv_sample"]))
        if _STATS_ONLY:
            row.update(n_sites="", tree_n_events="", call_recurrent="")
        else:
            mapping = refsim.mapping_hap_SV(sample_ids)
            aln = os.path.join(workdir, "locus.fa")
            n_sites = refsim.write_fasta(aln, mts, sample_ids, _BACKBONE)
            if n_sites == 0:
                n_events = 1                    # run_grid.py convention
            else:
                tf = refsim.run_iqtree(aln, os.path.join(workdir, "locus"),
                                       seed=job["seed"])
                n_events = int(refsim.min_mutations(tf, mapping))
            row.update(n_sites=n_sites, tree_n_events=n_events,
                       call_recurrent=int(n_events >= 2))
        row.update(secs=round(time.time() - t0, 1), error="")
    except Exception as exc:  # noqa: BLE001
        row.update(error=repr(exc)[:300], secs=round(time.time() - t0, 1))
    finally:
        shutil.rmtree(workdir, ignore_errors=True)
    return row


FIELDS = ["task", "prio", "scenario", "origin", "depth", "rho", "m_flux", "inv_freq",
          "sample_size", "seed", "rep", "m_const", "frac_admix_i", "frac_admix_d",
          "n_inv_hap", "n_dir_hap", "n_sites", "tree_n_events", "call_recurrent",
          "true_pars_mid", "true_pars_wmean", "n_trees", "pi_inv", "pi_dir",
          "dxy", "secs", "error"]


def _floats(s):
    return [float(v) for v in s.split(",")] if s else None


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True,
                    choices=["orig", "ext", "ext2", "freq", "freq2", "ongoing", "prio"])
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--procs", type=int, default=8)
    ap.add_argument("--flux", default=None)
    ap.add_argument("--scenarios", default=None)
    ap.add_argument("--depths", default=None)
    ap.add_argument("--rhos", default=None)
    ap.add_argument("--freqs", default=None)
    ap.add_argument("--origins", default=None)
    ap.add_argument("--max-rep", type=int, default=None,
                    help="ongoing: use reps < this (default 20, or 1000 with --stats-only)")
    ap.add_argument("--stats-only", action="store_true")
    ap.add_argument("--skip-done", default=None,
                    help="csv(s), comma-separated: skip seeds+cells already done")
    ap.add_argument("--scratch", default=os.environ.get("TMPDIR", "/tmp"))
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)

    grid = build_grid(a.task)
    if a.task == "ongoing":
        mr = a.max_rep or (1000 if a.stats_only else REPS)
        grid = [j for j in grid if j["rep"] < mr]
    keep = []
    for j in grid:
        if a.flux and not any(abs(j["m_flux"] - m) < 1e-30 for m in _floats(a.flux)):
            continue
        if a.rhos and not any(abs(j["rho"] - m) < 1e-30 for m in _floats(a.rhos)):
            continue
        if a.freqs and not any(abs(j["inv_freq"] - m) < 1e-12 for m in _floats(a.freqs)):
            continue
        if a.scenarios and j["scenario"] not in a.scenarios.split(","):
            continue
        if a.depths and j["depth"] not in a.depths.split(","):
            continue
        if a.origins and str(j.get("origin")) not in a.origins.split(","):
            continue
        keep.append(j)
    if a.skip_done:
        done = set()
        for p in a.skip_done.split(","):
            if os.path.exists(p):
                for r in csv.DictReader(open(p)):
                    if not r.get("error"):
                        done.add((r["scenario"], r["seed"], r.get("call_recurrent", "") == ""))
        keep = [j for j in keep
                if (j["scenario"], str(j["seed"]), a.stats_only) not in done]
    mine = [j for i, j in enumerate(keep) if i % a.nshards == a.shard]
    print(f"[{a.task} shard {a.shard}/{a.nshards}] {len(mine)} loci, "
          f"{a.procs} procs, stats_only={a.stats_only}", flush=True)

    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    os.makedirs(a.scratch, exist_ok=True)
    new = not os.path.exists(a.out)
    fh = open(a.out, "a", newline="")
    w = csv.DictWriter(fh, fieldnames=FIELDS, extrasaction="ignore")
    if new:
        w.writeheader()
    t0 = time.time()
    from multiprocessing import Pool
    with Pool(a.procs, initializer=_init, initargs=(a.scratch, a.stats_only)) as pool:
        for i, row in enumerate(pool.imap_unordered(run_one, mine, chunksize=1)):
            w.writerow(row)
            fh.flush()
            if (i + 1) % 25 == 0 or i + 1 == len(mine):
                el = time.time() - t0
                print(f"  {i + 1}/{len(mine)} {el:.0f}s", flush=True)
    fh.close()
    print(f"done {len(mine)} in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
