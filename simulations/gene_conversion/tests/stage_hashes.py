"""Print a hash of each stage of the golden populations, to find the first stage
that differs between platforms: python stage_hashes.py"""
import hashlib
import os
import platform
import sys

import msprime
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import fwd_gc as ft  # noqa: E402


def digest(*arrays):
    h = hashlib.sha256()
    for a in arrays:
        h.update(np.ascontiguousarray(a).tobytes())
    return h.hexdigest()[:12]


def stages(rho, g):
    out, draws, gametes, anc = [], [], [], []
    sim, meioses, make = msprime.sim_ancestry, ft.draw_meioses, ft.make_gametes

    def sim_(**kw):
        ts = sim(**kw)
        t = ts.tables
        anc.append(("ancestral seed", kw["random_seed"]))
        anc.append(("ancestral edges", digest(t.edges.left, t.edges.right, t.edges.parent, t.edges.child)))
        anc.append(("ancestral times", digest(t.nodes.time)))
        anc.append(("ancestral counts", (t.nodes.num_rows, t.edges.num_rows, float(t.nodes.time.sum()))))
        return ts

    def meioses_(*a):
        r = meioses(*a)
        draws.append(digest(*r))
        return r

    def make_(*a, **kw):
        r = make(*a, **kw)
        gametes.append((digest(*r), len(r[0])))
        return r

    msprime.sim_ancestry, ft.draw_meioses, ft.make_gametes = sim_, meioses_, make_
    try:
        pop = ft.forward_population(40 * ft.GEN, rho, g, pop_seed=4242, n_inv=40, n_dir=400, simplify_every=17)
    finally:
        msprime.sim_ancestry, ft.draw_meioses, ft.make_gametes = sim, meioses, make
    t = pop["tables"]
    out += anc
    for i, (d, m) in enumerate(zip(draws, gametes), 1):
        out.append((f"generation {i:2d}", (d, *m)))
    out += [("final edges", digest(t.edges.left, t.edges.right, t.edges.parent, t.edges.child)),
            ("final edge coordinates", digest(np.sort(t.edges.left), np.sort(t.edges.right))),
            ("final counts", (t.nodes.num_rows, t.edges.num_rows)),
            ("final times", digest(t.nodes.time)), ("final ids", digest(pop["cur"]))]
    return out


if __name__ == "__main__":
    print(platform.platform(), platform.machine(), platform.libc_ver(), np.__version__, msprime.__version__)
    print("tract law", digest(ft.COMP_CDF, ft.COMP_R, ft.COMP_P), repr(ft.TRACT_MEAN))
    for key in ((0.0, 1e-2), (1e-6, 1e-3)):
        for name, value in stages(*key):
            print(key, name, value)
