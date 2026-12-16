"""Engine tests for fwd_gc.py: the 9 Dec 2026 V1 fixtures (segments, tract law,
seed streams, per-generation structure, labels and refsim schema) and the V2
exchange accounting (per-site coverage per recipient class), restricted to the
one model (tracts only in heterokaryotypes). No IQ-TREE needed."""
import hashlib
import math
import os
import sys
import tempfile

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
GC_DIR = os.path.dirname(HERE)
REFSIM_DIR = os.path.join(os.path.dirname(GC_DIR), "refsim")
sys.path.insert(0, GC_DIR)
import fwd_gc as ft  # noqa: E402


def union_len(iv):
    iv = sorted((a, b) for a, b in iv if b > a)
    tot, cur_a, cur_b = 0, None, None
    for a, b in iv:
        if cur_b is None or a > cur_b:
            if cur_b is not None:
                tot += cur_b - cur_a
            cur_a, cur_b = a, b
        else:
            cur_b = max(cur_b, b)
    if cur_b is not None:
        tot += cur_b - cur_a
    return tot


def test_segments():
    seg = ft.segments
    assert seg(1, 2, [], [], 100) == [[0, 100, 1]]
    assert seg(1, 2, [40], [], 100) == [[0, 40, 1], [40, 100, 2]]
    assert seg(1, 2, [70, 30], [], 100) == [[0, 30, 1], [30, 70, 2], [70, 100, 1]]
    assert seg(1, 2, [], [(10, 20, 9)], 100) == [[0, 10, 1], [10, 20, 9], [20, 100, 1]]
    assert seg(1, 2, [], [(0, 5, 9)], 100) == [[0, 5, 9], [5, 100, 1]]
    assert seg(1, 2, [], [(95, 100, 9)], 100) == [[0, 95, 1], [95, 100, 9]]
    assert seg(1, 2, [], [(0, 100, 9)], 100) == [[0, 100, 9]]
    assert seg(1, 2, [50], [(40, 60, 9)], 100) == [[0, 40, 1], [40, 60, 9], [60, 100, 2]]
    assert seg(1, 2, [], [(10, 30, 9), (20, 40, 9)], 100) == [[0, 10, 1], [10, 40, 9], [40, 100, 1]]
    assert seg(1, 2, [], [(10, 20, 9), (20, 30, 9)], 100) == [[0, 10, 1], [10, 30, 9], [30, 100, 1]]
    assert seg(1, 2, [], [(10, 30, 8), (20, 40, 9)], 100) == [[0, 10, 1], [10, 20, 8], [20, 40, 9], [40, 100, 1]]
    assert seg(1, 2, [50, 50], [], 100) == [[0, 100, 1]]


def test_tract_law_matches_palsson():
    """Per sex, short (components 1-2) and extended group means and the extended
    share reproduce Palsson 2025's printed values; sampled mean matches the exact law."""
    w, r, p, mu = ft.COMP_W, ft.COMP_R, ft.COMP_P, ft.COMP_MU
    assert abs(w.sum() - 1) < 1e-12
    assert np.allclose(r * (1 - p) / p, mu)
    npat = len(ft.PALSSON_PAT)
    for sl, want in ((slice(0, npat), (123, 7.2, 1.14)), (slice(npat, None), (102, 9.1, 6.89))):
        ws, ms = w[sl] / w[sl].sum(), mu[sl]
        sh = np.arange(len(ws)) < 2
        assert abs((ws[sh] * ms[sh]).sum() / ws[sh].sum() - want[0]) < 1.0
        assert abs((ws[~sh] * ms[~sh]).sum() / ws[~sh].sum() / 1000 - want[1]) < 0.05
        assert abs(100 * ws[~sh].sum() - want[2]) < 0.02
    assert abs(ft.TRACT_MEAN - 429.40) < 0.01
    x = ft.tract_lengths(np.random.default_rng([20261209, 1]), 400_000)
    sd = math.sqrt((w * (mu ** 2 + r * (1 - p) / p ** 2)).sum() - ft.TRACT_MEAN ** 2)
    assert x.min() >= 0
    assert abs((x.mean() - ft.TRACT_MEAN) / (sd / math.sqrt(len(x)))) < 4


def test_streams():
    a, b, c = ft.streams(36_000_000), ft.streams(36_000_000), ft.streams(36_000_001)
    assert len(set(a)) == 4 and a == b and a != c


@pytest.mark.parametrize("rho", [0.0, 1e-6])
@pytest.mark.parametrize("g", [0.0, 1e-4, 1e-2])
def test_generation_structure(rho, g):
    """Each child's edges tile [0, L); every parent is the child's parent or its
    meiotic partner; event-free children are one edge from the parent; donor bp
    equals the union of the clipped raw tracts; heterokaryotypes never cross over
    and homokaryotypes never convert."""
    n_inv, n_dir, Lx = 120, 12_000, ft.L
    is_inv = np.zeros(n_inv + n_dir, bool)
    is_inv[:n_inv] = True
    rng = np.random.default_rng([20261203, int(rho > 0), int(g * 1e6)])
    for _ in range(4):
        par, partner, nx, nt = ft.draw_meioses(rng, is_inv, n_inv, n_dir, rho, g, Lx)
        het = is_inv[partner] != is_inv[par]
        assert nx[het].sum() == 0
        assert nt[~het].sum() == 0
        assert (is_inv[par] == is_inv[np.arange(len(par))]).all()      # parent of own arrangement
        cap = []
        l, r, p, c = ft.make_gametes(rng, par, partner, nx, nt, Lx, capture=cap)
        o = np.lexsort((l, c))
        l, r, p, c = l[o], r[o], p[o], c[o]
        n = len(par)
        first = np.r_[True, c[1:] != c[:-1]]
        last = np.r_[c[1:] != c[:-1], True]
        assert (l[first] == 0).all() and (r[last] == Lx).all()
        cont = ~first
        assert (l[cont] == r[np.nonzero(cont)[0] - 1]).all()
        assert (r > l).all() and len(np.unique(c)) == n
        assert ((p == par[c]) | (p == partner[c])).all()
        simple = (nx == 0) & (nt == 0)
        cnt = np.bincount(c, minlength=n)
        assert ((cnt == 1) | ~simple).all() and (p[simple[c]] == par[c][simple[c]]).all()
        don_bp = np.bincount(c, weights=np.where(p == partner[c], r - l, 0), minlength=n)
        raw = {}
        for ch, a, ln, a2, b2, d in cap:
            raw.setdefault(ch, []).append((a2, b2))
        for ch in np.nonzero(nt > 0)[0]:
            assert don_bp[ch] == union_len(raw.get(int(ch), []))


def test_coverage_accounting():
    """Per-site converted coverage per recipient class = h_c (1 - exp(-g)),
    h_I = n_dir/(n-1), h_D = n_inv/(n-1) (the chance the meiotic partner is of the
    other arrangement): V2's 'R tract g=1e-2' config at 100 generations, |z| < 4."""
    n_inv, n_dir, Lx, g, G = 120, 12_000, ft.L, 1e-2, 100
    n = n_inv + n_dir
    is_inv = np.zeros(n, bool)
    is_inv[:n_inv] = True
    rng = np.random.default_rng([20261203, 2, 4])
    cov = np.zeros((G, 2))
    for k in range(G):
        par, partner, nx, nt = ft.draw_meioses(rng, is_inv, n_inv, n_dir, 0.0, g, Lx)
        l, r, p, c = ft.make_gametes(rng, par, partner, nx, nt, Lx)
        don = p == partner[c]
        bp = np.bincount(c[don], weights=(r - l)[don], minlength=n)
        cov[k] = bp[:n_inv].sum() / (n_inv * Lx), bp[n_inv:].sum() / (n_dir * Lx)
    for cl, h in ((0, n_dir / (n - 1)), (1, n_inv / (n - 1))):
        exp_cov = h * (1 - math.exp(-g))
        z = (cov[:, cl].mean() - exp_cov) / (cov[:, cl].std(ddof=1) / math.sqrt(G))
        assert abs(z) < 4, (cl, cov[:, cl].mean(), exp_cov, z)


def test_labels_and_refsim_schema():
    """Current-generation and sampled nodes carry the arrangement labels, and a
    sampled locus has refsim's sample ids, mapping and FASTA layout."""
    pytest.importorskip("Bio")
    sys.path.insert(0, REFSIM_DIR)
    import refsim
    pop = ft.forward_population(20 * ft.GEN, 1e-8, 1e-2, pop_seed=12345, n_inv=12, n_dir=100, simplify_every=7)
    popcol = pop["tables"].nodes.population[pop["cur"]]
    assert (popcol[:12] == ft.POP_INV).all() and (popcol[12:] == ft.POP_DIR).all()
    pop = ft.forward_population(20 * ft.GEN, 0.0, 1e-4, pop_seed=777)
    bb = refsim.load_reference()
    for x in (0.01, 0.1, 0.5):
        mts, ids, meta = ft.sample_locus(pop, 240, x, 36_000_123)
        sp = mts.tables.nodes.population[mts.samples()]
        ni = 2 * meta["n_inv_sample"]
        assert (sp[:ni] == ft.POP_INV).all() and (sp[ni:] == ft.POP_DIR).all()
        r_mts, r_ids, _ = refsim.simulate("single", 0, 0, 0, 240, x, 1e-8, 1e-8, 9_000_001, t_inv_years=100_000)
        assert ids == r_ids
        assert refsim.mapping_hap_SV(ids) == refsim.mapping_hap_SV(r_ids)
        d = tempfile.mkdtemp()
        refsim.write_fasta(d + "/f.fa", mts, ids, bb)
        refsim.write_fasta(d + "/r.fa", r_mts, r_ids, bb)

        def recs(pth):
            names, lens = [], []
            for line in open(pth):
                if line.startswith(">"):
                    names.append(line[1:].strip())
                else:
                    lens.append(len(line.strip()))
            return names, lens
        fn, fl = recs(d + "/f.fa")
        rn, rl = recs(d + "/r.fa")
        assert fn == rn and fl == rl and fn[0] == "CMP_CMP_0" and set(fl) == {ft.L}
        assert all(k in meta for k in ("iqtree_seed", "sample_seed", "mutation_seed"))


# A small population's genealogy; pins every random draw of the engine (a change
# here means the committed flux table no longer reproduces from its seeds). The
# sha256 covers the edge table and final node ids. Node times are compared with a
# tolerance: their last bits depend on the platform's math library. Computed where
# the 9 Dec validation engine's (arm R) hash, which included the times, reproduces.
GOLDEN = {
    (0.0, 1e-2): ("48b10e8f8a8e020b49ac273f28de8039ebf4f19db458fc55726c8761174df94d", 93387.65952204535),
    (1e-6, 1e-3): ("a8a87e58f92a0ae23edd453f6ca5d59bd1dde9f9c2c29154d7c0cd6a97f2adcc", 130929396.73865512),
}


@pytest.mark.parametrize("key", sorted(GOLDEN))
def test_golden_population(key):
    digest, time_sum = GOLDEN[key]
    pop = ft.forward_population(40 * ft.GEN, *key, pop_seed=4242, n_inv=40, n_dir=400, simplify_every=17)
    t = pop["tables"]
    h = hashlib.sha256()
    for arr in (t.edges.left, t.edges.right, t.edges.parent, t.edges.child, pop["cur"]):
        h.update(np.ascontiguousarray(arr).tobytes())
    assert h.hexdigest() == digest
    assert float(t.nodes.time.sum()) == pytest.approx(time_sum, rel=1e-9)
