"""Regression tests for stats/recurrence_architecture_controls.py.

Focus: pooled SNP density must count the UNION of unique segregating positions
across orientations, not seg0 + seg1 (audit BUG #12). A position segregating in
BOTH orientations was previously counted twice, inflating the background
covariate with the cross-orientation sharing that co-varies with the process
under test.
"""

import numpy as np

from stats.recurrence_architecture_controls import union_segregating_from_tracks


# np.nan marks an uncallable base; a finite value > 0 marks a segregating base.
NA = np.nan


def test_union_excludes_double_counting_of_shared_positions():
    """Positions 0 and 1 segregate in both groups (shared); position 2
    segregates only in group0; position 3 only in group1. The union is 4 unique
    segregating positions, whereas seg0+seg1 = 3 + 3 = 6 double-counts the two
    shared sites."""
    g0 = [0.5, 0.5, 0.5, 0.0]
    g1 = [0.5, 0.5, 0.0, 0.5]
    seg0 = 3
    seg1 = 3
    assert union_segregating_from_tracks(g0, g1) == 4
    assert seg0 + seg1 == 6  # the previous (buggy) pooled count


def test_union_equals_sum_when_no_sharing():
    """With disjoint segregating positions the union equals the sum (no
    double-counting to correct)."""
    g0 = [0.5, 0.0, 0.0]
    g1 = [0.0, 0.5, 0.5]
    assert union_segregating_from_tracks(g0, g1) == 3  # == seg0(1) + seg1(2)


def test_uncallable_and_zero_bases_are_not_segregating():
    """NaN (uncallable) and exactly-zero (callable monomorphic) bases never
    count toward the segregating union."""
    g0 = [NA, 0.0, 0.5, NA]
    g1 = [0.0, NA, 0.0, NA]
    # Only position 2 (group0 pi>0) segregates.
    assert union_segregating_from_tracks(g0, g1) == 1


def test_position_segregating_in_one_group_when_other_uncallable():
    """A position segregating in group1 still counts once even if group0 is
    uncallable (NaN) there."""
    g0 = [NA, NA]
    g1 = [0.5, 0.0]
    assert union_segregating_from_tracks(g0, g1) == 1


def test_length_mismatch_raises():
    try:
        union_segregating_from_tracks([0.5], [0.5, 0.5])
    except ValueError:
        return
    raise AssertionError("expected ValueError on mismatched track lengths")


# ---------------------------------------------------------------------------
# Allele-frequency covariate: must be the Table S6 inverted-allele frequency x
# at every locus (it was 1 - x at 25 of 62 when run from the repo root, which
# holds a stale inv_properties.tsv). Reproduces the corrected Table S10 rows.
# ---------------------------------------------------------------------------

import os

import pandas as pd

from stats import recurrence_architecture_controls as rac

_EXPECTED_P = {
    # (frequency scale, outcome, conditioning level index) -> p
    ("linear", "Delta-log pi interaction (ratio)", 1): 0.0062,
    ("linear", "Delta-log pi interaction (ratio)", 2): 0.0246,
    ("linear", "Hudson FST (Recurrent - Single)", 1): 0.0014,
    ("linear", "Hudson FST (Recurrent - Single)", 2): 0.0034,
    ("logit", "Delta-log pi interaction (ratio)", 1): 0.0298,
    ("logit", "Delta-log pi interaction (ratio)", 2): 0.0742,
    ("logit", "Hudson FST (Recurrent - Single)", 1): 0.0018,
    ("logit", "Hudson FST (Recurrent - Single)", 2): 0.0042,
}


def _loci_from_repo_root():
    here = os.getcwd()
    os.chdir(os.path.dirname(rac.DATA_DIR))  # the CI working directory
    try:
        return rac.load_loci()
    finally:
        os.chdir(here)


def test_af_covariate_is_table_s6_frequency():
    loci = _loci_from_repo_root()
    s6 = pd.read_csv(os.path.join(rac.DATA_DIR, "inv_properties.tsv"), sep="\t")
    s6["key"] = (s6["Chromosome"].map(rac._standardize_chr) + ":"
                 + s6["Start"].astype(str) + "-" + s6["End"].astype(str))
    x = loci[["Start", "End", "chr_std", "inv_af"]].assign(
        key=lambda d: d.chr_std + ":" + d.Start.astype(str) + "-" + d.End.astype(str)
    ).merge(s6[["key", "Inverted_AF"]], on="key")
    assert len(loci) == 62 and len(x) == 62
    assert (x.inv_af - pd.to_numeric(x.Inverted_AF)).abs().max() < 1e-9


def test_corrected_table_s10_p_values():
    loci = _loci_from_repo_root()
    eps = rac.choose_floor(np.r_[loci["pi_direct"].to_numpy(float),
                                 loci["pi_inverted"].to_numpy(float)])
    loci["z_lnsize"] = rac._zscore(np.log(loci["size_kbp"].clip(lower=1e-6)))
    loci["z_snpden"] = rac._zscore(np.log1p(loci["snp_density"]))
    loci["z_cdsden"] = rac._zscore(np.log1p(loci["cds_density"]))
    loci["z_recomb"] = rac._zscore(np.log1p(loci["recomb_cM_per_Mb_flank"]))
    loci["z_arm"] = rac._zscore(loci["rel_arm_position"])
    covs = ["z_lnsize", "z_af", "z_snpden", "z_cdsden"]
    covs_ext = covs + ["z_recomb", "z_arm"]
    af = loci["inv_af"].astype(float)
    for scale, z in (("linear", af), ("logit", np.log(af / (1 - af)))):
        loci["z_af"] = rac._zscore(z)
        summ = rac.build_crt_summary(loci, eps, covs, covs_ext)
        for outcome, grp in summ.groupby("outcome", sort=False):
            for level, (_, row) in enumerate(grp.iterrows()):
                key = (scale, outcome, level)
                if key in _EXPECTED_P:
                    assert round(row.p, 4) == _EXPECTED_P[key], (key, row.p)
