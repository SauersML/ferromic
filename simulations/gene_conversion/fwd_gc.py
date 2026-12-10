#!/usr/bin/env python3
"""Forward (Wright-Fisher, tree-sequence-recording) simulation of a single-event
inversion with gene conversion between arrangements: the one flux model.

Model. A locus of L = 200 kb in a population of 120 inverted and 12,000 direct
genomes (the reference single-event model's class sizes; N_A = 6000 diploids)
evolves forward from the inversion's origin for T = t_inv / 25 generations,
starting from an msprime ancestral pool. Each generation genomes pair at random
into meioses. Homokaryotypic meioses (both partners the same arrangement)
recombine at rate rho per bp. Heterokaryotypic meioses (one inverted, one
direct partner) never cross over inside the inversion; instead the gamete takes
gene-conversion tracts from its partner, at per-site conversion probability g
per heterokaryotypic meiosis. There is no other exchange between arrangements:
no whole-segment migration (that would be a re-inversion, not a false-positive
model).

Provenance. This is the engine validated on 9-10 Dec 2026 (gc_fpr fwd_gc.py,
sha256 b08a83ea..., arm "R"; checked against msprime on true genealogies), with
the validation-only arms removed: the msprime-convention tract arm ("M") and
the whole-locus arm ("W"). Removing them changes no random draw of arm R, so
every R population and locus reproduces bit for bit from the same seeds
(check_reproduction.py).

Tract law (Palsson et al. 2025 Nature 639:700, doi:10.1038/s41586-024-08450-5,
Supplementary Information Table S4 "NCO LENGTH DISTRIBUTION RESULTS", page 39;
the main text, "Length distributions", says the components are negative
binomials): a mixture of the 4 paternal and 5 maternal negative-binomial
components, each with the printed mean and sigma (NB size r = mean^2/(sigma^2 -
mean), p = r/(r + mean); lengths in bp on {0, 1, ...}). Sexes are pooled by NCO
count per meiosis (105.0 paternal, 81.6 maternal; main text), i.e. the law of a
random tract in a random gamete. Component weights within a sex = printed
percent NCOs, renormalized to sum to 1. The pooled law has mean 429.40 bp;
short group (components 1-2) mean 113.9 bp, extended group mean 8.76 kb at
3.65% of tracts (74% of converted bp). Per sex it reproduces the main-text
group means (pat 122.7 bp / 7.21 kb at 1.13%; mat 101.8 bp / 9.09 kb at 6.89%).

Edges: tract starts are uniform on [-PAD, L) with PAD = 400 kb at initiation
rate g/E[len] per bp; draws that do not reach the locus are dropped, the rest
clipped to [0, L). Every site is then covered by Poisson(g') tracts with
g'/g - 1 < 3e-10 (tail of the law beyond 400 kb).

``sample_locus`` returns ``(mts, sample_ids, meta)`` like
``refsim.simulate``, so the classifier stage is the unchanged reference
pipeline (simulations/refsim/refsim.py).
"""
import math

import numpy as np

N_A = 6000
MU = 1.25e-8
GEN = 25
L = 200_000
POP_INV, POP_DIR = 1, 2

# Palsson 2025 Table S4: (percent NCOs, mean bp, sigma bp); components 3-5 are printed in kb.
PALSSON_PAT = [(87.77, 91.0, 16.6), (11.09, 374.0, 325.0), (0.89, 2900.0, 2900.0), (0.24, 23200.0, 21600.0)]
PALSSON_MAT = [(77.22, 48.0, 8.8), (15.89, 363.0, 358.0), (5.26, 2600.0, 2600.0), (1.06, 17400.0, 7400.0),
               (0.57, 53500.0, 23700.0)]
NCO_PAT, NCO_MAT = 105.0, 81.6        # NCOs per paternal / maternal meiosis (main text)
PAD = 400_000


def _components():
    w, r, p, mu = [], [], [], []
    for tab, n in ((PALSSON_PAT, NCO_PAT), (PALSSON_MAT, NCO_MAT)):
        tot = sum(t[0] for t in tab)
        for pc, m, sd in tab:
            rr = m * m / (sd * sd - m)
            w.append(n / (NCO_PAT + NCO_MAT) * pc / tot)
            r.append(rr)
            p.append(rr / (rr + m))
            mu.append(m)
    w = np.array(w)
    return w / w.sum(), np.array(r), np.array(p), np.array(mu)


COMP_W, COMP_R, COMP_P, COMP_MU = _components()
COMP_CDF = np.cumsum(COMP_W)
COMP_CDF[-1] = 1.0


def tract_mean():
    """Exact mean of the pooled NB mixture (each NB has mean r(1-p)/p = printed mean)."""
    return float((COMP_W * COMP_R * (1 - COMP_P) / COMP_P).sum())


TRACT_MEAN = tract_mean()
TRACT_MAX = PAD          # name kept: starts are drawn on [-TRACT_MAX, L)


def tract_lengths(rng, n):
    comp = np.searchsorted(COMP_CDF, rng.random(n), side="right")
    return rng.negative_binomial(COMP_R[comp], COMP_P[comp]).astype(np.int64)


def streams(seed):
    """Independent integer seeds for population, sample, mutation, classifier."""
    ss = np.random.SeedSequence(int(seed))
    return [int(s.generate_state(1, dtype=np.uint32)[0]) % (2**31 - 2) + 1
            for s in ss.spawn(4)]


def segments(p, xo_partner, xo_pos, tracts, length):
    """[left, right, parent] pieces for one gamete: start on p, switch to
    xo_partner at each crossover, then overlay tracts (a, b, donor) in order.
    Parents are indices into the current generation."""
    bounds = [0] + sorted(xo_pos) + [length]
    segs = []
    cur = p
    for i in range(len(bounds) - 1):
        if bounds[i + 1] > bounds[i]:
            segs.append([bounds[i], bounds[i + 1], cur])
        cur = xo_partner if cur == p else p
    for a, b, d in tracts:
        new = []
        for l, r, par in segs:
            if r <= a or l >= b:
                new.append([l, r, par])
                continue
            if l < a:
                new.append([l, a, par])
            new.append([max(l, a), min(r, b), d])
            if r > b:
                new.append([b, r, par])
        segs = new
    merged = []
    for s in segs:
        if merged and merged[-1][2] == s[2] and merged[-1][1] == s[0]:
            merged[-1][1] = s[1]
        else:
            merged.append(s)
    return merged


def draw_meioses(rng, is_inv, n_inv, n_dir, rho, g, length):
    """Per child genome: parent, meiotic partner, crossover count, tract count.

    Genomes pair at random (a random permutation, consecutive entries are
    partners); each child copies a random parent of its own arrangement and
    that parent's partner. Homokaryotypic meioses get Poisson(rho * L)
    crossovers and no tracts; heterokaryotypic meioses get no crossovers and
    Poisson((g / E[len]) * (L + PAD)) tract initiations, copied from the
    partner. Indices refer to the current generation."""
    n_tot = n_inv + n_dir
    class_lo = np.where(is_inv, 0, n_inv)
    class_n = np.where(is_inv, n_inv, n_dir)
    par = class_lo + (rng.random(n_tot) * class_n).astype(np.int64)
    order = rng.permutation(n_tot)
    mate = np.empty(n_tot, dtype=np.int64)
    mate[order[0::2]] = order[1::2]
    mate[order[1::2]] = order[0::2]
    partner = mate[par]
    hetero = is_inv[partner] != is_inv[par]
    lam_xo = rho * length
    n_xo = np.where(~hetero, rng.poisson(lam_xo, n_tot), 0) if lam_xo > 0 else np.zeros(n_tot, np.int64)
    lam_tr = (g / TRACT_MEAN) * (length + TRACT_MAX)
    n_tr = np.where(hetero, rng.poisson(lam_tr, n_tot), 0) if lam_tr > 0 else np.zeros(n_tot, np.int64)
    return par, partner, n_xo, n_tr


def make_gametes(rng, par, partner, n_xo, n_tr, length, capture=None):
    """Edges for every child genome as arrays (left, right, parent_index,
    child_index); parent_index indexes the current generation.

    If ``capture`` is a list, every raw tract draw is appended to it as
    (child, start, length, clipped_left, clipped_right, donor) BEFORE clipping
    and merging, so tests can compare raw draws with the returned edges.

    All raw tracts are drawn up front (vectorized), clipped, and those that
    miss the locus are dropped before the per-child paths are chosen; a child
    with exactly one tract in the locus and no crossover is built vectorized
    ([0,a) parent, [a,b) partner, [b,L) parent). Same law as building every
    child through ``segments``. The partner is both the crossover mate (in
    homokaryotypes) and the tract donor (in heterokaryotypes)."""
    n_tot = len(par)
    xo_mate = donor = partner
    tr_child = np.repeat(np.arange(n_tot), n_tr)
    if len(tr_child):
        lens = tract_lengths(rng, len(tr_child))
        starts = rng.integers(-TRACT_MAX, length, len(tr_child))
        a2 = np.maximum(starts, 0)
        b2 = np.minimum(starts + lens, length)
        if capture is not None:
            capture.extend(zip(tr_child.tolist(), starts.tolist(), lens.tolist(), a2.tolist(),
                               b2.tolist(), donor[tr_child].tolist()))
        keep = b2 > a2
        tr_child, a2, b2 = tr_child[keep], a2[keep], b2[keep]
    else:
        a2 = b2 = np.zeros(0, np.int64)
    n_eff = np.bincount(tr_child, minlength=n_tot)
    simple = (n_xo == 0) & (n_eff == 0)
    one_xo = (n_xo == 1) & (n_eff == 0)
    one_tr = (n_xo == 0) & (n_eff == 1)
    src = par
    s_idx = np.nonzero(simple)[0]
    o_idx = np.nonzero(one_xo)[0]
    xpos = rng.integers(1, length, len(o_idx)).astype(float)
    lefts = [np.zeros(len(s_idx)), np.zeros(len(o_idx)), xpos]
    rights = [np.full(len(s_idx), float(length)), xpos, np.full(len(o_idx), float(length))]
    parents = [src[s_idx], par[o_idx], xo_mate[o_idx]]
    childs = [s_idx, o_idx, o_idx]
    # one tract, no crossover (vectorized)
    first_tr = np.searchsorted(tr_child, np.arange(n_tot), side="left")
    t_idx = np.nonzero(one_tr)[0]
    if len(t_idx):
        ta = a2[first_tr[t_idx]].astype(float)
        tb = b2[first_tr[t_idx]].astype(float)
        lm = ta > 0
        rm = tb < length
        lefts += [np.zeros(lm.sum()), ta, tb[rm]]
        rights += [ta[lm], tb, np.full(rm.sum(), float(length))]
        parents += [par[t_idx][lm], donor[t_idx], par[t_idx][rm]]
        childs += [t_idx[lm], t_idx, t_idx[rm]]
    L_l, L_r, L_p, L_c = [], [], [], []
    for i in np.nonzero(~(simple | one_xo | one_tr))[0]:
        xs = rng.integers(1, length, n_xo[i]).tolist()
        j0 = first_tr[i]
        tr = [(int(a2[j]), int(b2[j]), int(donor[i])) for j in range(j0, j0 + n_eff[i])]
        for l, r, pi in segments(int(par[i]), int(xo_mate[i]), xs, tr, length):
            L_l.append(l); L_r.append(r); L_p.append(pi); L_c.append(int(i))
    lefts.append(np.array(L_l, float)); rights.append(np.array(L_r, float))
    parents.append(np.array(L_p, np.int64)); childs.append(np.array(L_c, np.int64))
    return (np.concatenate(lefts), np.concatenate(rights),
            np.concatenate(parents), np.concatenate(childs))


def forward_population(t_inv_years, rho, g, pop_seed, n_inv=120, n_dir=12_000,
                       simplify_every=500, length=L, final_simplify=True):
    """Ancestral msprime pool, then T forward generations with fixed class
    sizes. Returns dict(tables, cur, n_inv, n_dir, gens)."""
    import msprime
    import tskit

    rng = np.random.default_rng(pop_seed)
    T = int(round(t_inv_years / GEN))
    n_tot = n_inv + n_dir
    assert n_tot % 2 == 0
    anc_seed = int(rng.integers(1, 2**31 - 1))
    ts0 = msprime.sim_ancestry(samples=n_tot // 2, population_size=N_A,
                               sequence_length=length, recombination_rate=rho,
                               random_seed=anc_seed)
    tables = ts0.dump_tables()
    tables.nodes.time = tables.nodes.time + T
    flags = tables.nodes.flags
    flags[:] = 0
    tables.nodes.flags = flags
    for nm in ("INV", "DIR"):          # population 1 = INV, 2 = DIR (founders stay in 0)
        tables.populations.add_row(metadata={"name": nm, "description": nm + " class (forward)"})
    assert tables.populations.num_rows == 3
    perm = rng.permutation(n_tot)
    cur = ts0.samples()[perm].astype(np.int32)      # [0:n_inv) = I, rest = D
    is_inv = np.zeros(n_tot, dtype=bool)
    is_inv[:n_inv] = True
    popcol = np.where(is_inv, POP_INV, POP_DIR).astype(np.int32)
    for k in range(1, T + 1):
        par, partner, n_xo, n_tr = draw_meioses(rng, is_inv, n_inv, n_dir, rho, g, length)
        left, right, pidx, cidx = make_gametes(rng, par, partner, n_xo, n_tr, length)
        child_nodes = tables.nodes.num_rows + np.arange(n_tot, dtype=np.int32)
        tables.nodes.append_columns(flags=np.zeros(n_tot, np.uint32),
                                    time=np.full(n_tot, float(T - k)), population=popcol)
        tables.edges.append_columns(left=left, right=right,
                                    parent=cur[pidx].astype(np.int32),
                                    child=child_nodes[cidx].astype(np.int32))
        cur = child_nodes
        if k % simplify_every == 0 or (k == T and final_simplify):
            tables.sort()
            node_map = tables.simplify(samples=cur, keep_unary=False, filter_populations=False)
            cur = node_map[cur].astype(np.int32)
    return dict(tables=tables, cur=cur, n_inv=n_inv, n_dir=n_dir, gens=T,
                g=g, rho=rho, founders=ts0.samples()[perm],
                founder_is_inv=is_inv.copy())


def sample_locus(popres, sample_size, inv_freq, locus_seed):
    """Sample as refsim.simulate (num_inv = int(240 x), diploid rounding,
    I samples first), add mutations. Returns mts, sample_ids, meta; meta
    carries the classifier (IQ-TREE) seed from its own stream."""
    import msprime

    s_pop, s_samp, s_mut, s_cls = streams(locus_seed)   # s_pop unused here
    rng = np.random.default_rng(s_samp)
    n_inv, n_dir, cur = popres["n_inv"], popres["n_dir"], popres["cur"]
    num_inv = int(sample_size * inv_freq)
    n_inv_dip = round(num_inv / 2)
    n_dir_dip = round((sample_size - num_inv) / 2)
    pick_i = rng.choice(n_inv, 2 * n_inv_dip, replace=False)
    pick_d = n_inv + rng.choice(n_dir, 2 * n_dir_dip, replace=False)
    samples = np.concatenate([cur[pick_i], cur[pick_d]]).astype(np.int32)
    tables = popres["tables"].copy()
    tables.sort()
    tables.simplify(samples=samples, keep_unary=False, filter_populations=False)
    ts = tables.tree_sequence()
    mts = msprime.sim_mutations(ts, rate=MU, random_seed=s_mut)
    sample_ids = (["I0%s_I0%s" % (i, i) for i in range(n_inv_dip)]
                  + ["D1%s_D1%s" % (i, i) for i in range(n_dir_dip)])
    meta = dict(frac_admix_i=1.0, frac_admix_d=0.0, n_inv_sample=n_inv_dip,
                n_direct_sample=n_dir_dip, iqtree_seed=s_cls, sample_seed=s_samp,
                mutation_seed=s_mut, gens=popres["gens"], g=popres["g"],
                n_inv_class=n_inv, n_dir_class=n_dir)
    return mts, sample_ids, meta


def simulate_tract(t_inv_years, sample_size, inv_freq, rho, g, seed, n_inv=120,
                   n_dir=12_000, simplify_every=500):
    """One locus with its own population (pop stream of ``seed``)."""
    pop_seed = streams(seed)[0]
    popres = forward_population(t_inv_years, rho, g, pop_seed, n_inv=n_inv, n_dir=n_dir,
                                simplify_every=simplify_every)
    return sample_locus(popres, sample_size, inv_freq, seed)
