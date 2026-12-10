#!/usr/bin/env python3
"""Build gc_rows.csv.gz from the 9-10 Dec 2026 validation run's per-locus CSVs
(gc_s*.csv, gclit_s*.csv): the heterokaryotype-arm ("R") rows, values copied
as text (no float round trip), sorted by (popcell, rep, x), and
provenance.json recording every source file's sha256.

Why not re-simulate: the grid costs ~530 CPU-hours. Instead
check_reproduction.py re-runs a stratified sample of populations (every
rate x age x rho cell) with gc_run.py and requires those rows to be
bit-identical to the imported ones.

usage: import_validation_rows.py VALIDATION_DIR [--out-dir .]
       VALIDATION_DIR holds data_final/{gc_s*,gclit_s*}.csv and data_final/MANIFEST.sha256
"""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import io
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gc_run  # noqa: E402


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("validation_dir")
    ap.add_argument("--out-dir", default=os.path.dirname(os.path.abspath(__file__)))
    a = ap.parse_args(argv)
    dd = os.path.join(a.validation_dir, "data_final")
    manifest = {}
    for line in open(os.path.join(dd, "MANIFEST.sha256")):
        h, p = line.split()
        manifest[os.path.basename(p)] = h
    names = sorted((n for n in os.listdir(dd) if n.endswith(".csv") and n.startswith(("gc_s", "gclit_s"))),
                   key=lambda n: (n.startswith("gclit"), int(n.split("_s")[1][:-4])))
    rows, sources = [], []
    for n in names:
        p = os.path.join(dd, n)
        h = sha256(p)
        if manifest.get(n) != h:
            sys.exit(f"{n}: sha256 {h} does not match the run's MANIFEST ({manifest.get(n)})")
        k = 0
        for r in csv.DictReader(open(p, newline="")):
            if r["arm"] == "R":
                if r["error"]:
                    sys.exit(f"{n}: error row {r['locus_root']}")
                rows.append({f: r[f] for f in gc_run.FIELDS})
                k += 1
        sources.append(dict(file=n, sha256=h, r_rows=k))
    want = {lr for u in gc_run.units() for lr in u["locus_roots"]}
    got = [int(r["locus_root"]) for r in rows]
    if len(got) != len(set(got)) or set(got) != want:
        sys.exit(f"rows do not cover the grid exactly: {len(got)} rows, {len(set(got))} distinct, "
                 f"{len(want - set(got))} missing, {len(set(got) - want)} extra")
    rows.sort(key=lambda r: (int(r["popcell"]), int(r["rep"]), float(r["inv_freq"])))
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=gc_run.FIELDS, lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    out = os.path.join(a.out_dir, "gc_rows.csv.gz")
    with open(out, "wb") as raw, gzip.GzipFile(fileobj=raw, mode="wb", mtime=0, filename="") as gz:
        gz.write(buf.getvalue().encode())
    prov = dict(
        description="Per-locus rows of the gene-conversion grid, imported from the 9-10 Dec 2026 validation run "
                    "(heterokaryotype arm R only; its validation-only arms M and W are not imported).",
        engine="fwd_gc.py sha256 b08a83eacc5c6a22d85dec36be63df3ffdc388e008cadfc4cb8a2551884830a0 (validation run); "
               "this directory's fwd_gc.py is that engine minus arms M and W, identical draws for R",
        driver="gc_run.py sha256 59694cdc046c4f3860351a6fc432dbe013c1774eb8d54c92a626c7c66ac3083e (literature-rate "
               "shards) and gc_run_v1.py 9537c731259017e9 (original-rate shards), identical units for R",
        classifier="refsim.py sha256 d091e67f29eb5e406457a6dc77e79d61bdb908cac669f166c211d1dfec880543 "
                   "(= simulations/refsim/refsim.py at pre-gc-cutover-1210), IQ-TREE 2.1.2",
        environment="Python 3.12.3, numpy 2.5.5, msprime 1.4.2, tskit 1.0.4; run on cluster CPU nodes 9 Dec 2026",
        n_rows=len(rows), n_populations=len({r["pop_root"] for r in rows}),
        gc_rows_sha256=sha256(out), sources=sources)
    with open(os.path.join(a.out_dir, "provenance.json"), "w") as fh:
        json.dump(prov, fh, indent=1)
        fh.write("\n")
    print(f"{len(rows)} rows from {len(sources)} files -> {out}")


if __name__ == "__main__":
    main()
