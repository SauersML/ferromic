# Reproducing the analyses

Everything except the All of Us PheWAS runs in GitHub Actions from committed
inputs, and commits its outputs back. Nothing needs a local machine or a cluster.

## What runs where

| Workflow | What it regenerates | Trigger |
|---|---|---|
| `revision_analyses.yml` | every table added or corrected for the revision (below) | push to `stats/**`, or manual |
| `gene_conversion.yml` | the gene-conversion engine and flux-table tests (`simulations/gene_conversion/tests`) | push to `simulations/gene_conversion/**` or `simulations/refsim/refsim.py` |
| `recurrence.yml` | the `recurrence/` reproduction and QC tests, with IQ-TREE installed | push to `recurrence/**` |
| `replicate_manuscript_statistics.yml` | the main statistics report and CDS tables | push to `stats/**` or `data/**` |
| `generate_supplementary_tables.yml` | `supplementary_tables.xlsx` | push |
| `run_analysis.yml`, `analysis_pipeline.yml`, `manual_run_vcf.yml` | π / F<sub>ST</sub> / per-site tracks from the VCFs | manual |
| `combine_paml.yml` | the PAML clade-model results | manual |
| `fixed.yml` | fixed-difference outputs | manual |

## Revision analyses, by reviewer comment

| Comment | Script | Output |
|---|---|---|
| R1 — circularity of the recurrence calls | `stats/recurrence_sd_architecture.py` | `data/recurrence_sd_{calls,summary}.tsv` |
| R1 — 4-fold degenerate diversity | `stats/four_fold_pi.py --from-table`, `stats/four_fold_pi_correlations.py` | `data/four_fold_pi_{tests,correlations}.tsv` |
| R1 — π<sub>N</sub>/π<sub>S</sub> | `stats/pin_pis.py --from-table` | `data/pin_pis_tests.tsv` |
| R1 — classifier FPR under exchange between arrangements | `simulations/gene_conversion/` (gene-conversion tracts in heterokaryotypes, g = 10<sup>-6</sup> to 10<sup>-4</sup> incl. the literature rates 6×10<sup>-6</sup>, 1.4×10<sup>-5</sup>; see its README) | Supplemental Table S23 (`simulations/gene_conversion/Supplemental_Table_S23.xlsx`, built by `make_table_s23.py` from `gc_rows.csv.gz`); `reproduction.json` |
| R2 #1 — CDS conservation inference | `stats/robust_cds_reanalysis.py`, `stats/cds_conservation_calibration.py` | `data/robust_cds_reanalysis_*`, `data/cds_conservation_calibration.tsv` |
| R2 #2 — extreme clade-model ω | `stats/paml_extreme_omega_check.py` | `data/paml_extreme_omega_check.tsv` |
| R2 #3 — external PheWAS replication | `stats/finngen_replication.py` | `data/finngen_replication.tsv` |
| R2 #5 — why 93 of 292 | `stats/table_s5_exclusion_reasons.py` | `data/table_s5_exclusion_reasons.tsv` |
| R2 #9 — AGES beyond one tagging SNP | `stats/ages_multi_tag_snps.py` | `data/ages_multi_tag_snps.tsv` |
| R2 #11 — consistent inversion naming | `stats/generate_tables.py` | canonical `inversion` column in every locus-bearing sheet |
| R3 #2 — robustness of the classifier to exchange between arrangements | `simulations/gene_conversion/` (same grid as the R1 row, up to g = 10<sup>-4</sup>) | `simulations/gene_conversion/flux_table.{json,md}`, Table S23 |
| per-gene power context | `stats/cds_haplotype_counts.py` | `data/cds_haplotype_counts.tsv` |
| expression evidence at the loci | `stats/inversion_eqtl_lookup.py` | `data/inversion_eqtl.tsv` |
| number reconciliations | `stats/decay_spearman_variants.py`, `stats/imputation_threshold_summary.py` | `data/decay_spearman_variants.tsv`, `data/imputation_threshold_summary.tsv` |

`stats/RELEASED_NUMBERS_NOTE.md` records, for every number where the manuscript
and the repository disagreed, which one the committed code produces and why.

## Guards

`revision_analyses.yml` will fail rather than quietly rewrite the record if:

* **any analysis input is still chimp-polarized.** The June 2026 polarization
  cutover was reverted on 2026-07-01 but left its regenerated outputs behind; that
  is what made the PAML ω directions contradict the manuscript for a month. The
  guard checks the last commit touching each input against the polarization commit
  list.
* **a headline number moves.** SD agreement 0.7957, SD interaction p = 0.000356,
  93 of 292 analysed, and FDFT1 / BLK ω in the inverted / direct clade respectively.
* **a tracked gzip stops decompressing** (checked before the simulation commit).
  A CI text-fixer once rewrote three committed `.csv.gz` files as if they were
  text; `fixer.yml` now refuses to touch binaries and verifies afterwards.

## Verification standard

Regeneration is deterministic, but not bit-identical across platforms: the linear
algebra underneath the GLMs differs at roughly 1e-9 between BLAS implementations
(macOS ARM vs the Linux CI runners). Measured over a full regeneration of every
table, the largest relative change in any number is **8.2e-12**, with no
non-numeric differences — so a diff larger than that is real drift, not noise.

Six tables regenerate **byte-identical** (`table_s5_exclusion_reasons`,
`cds_haplotype_counts`, `paml_extreme_omega_check`, `four_fold_pi_correlations`,
`imputation_threshold_summary`, `decay_spearman_variants`); they do no floating-point
model fitting.

The one place that noise ever mattered was exact permutation tests, where "at
least as extreme" is a threshold comparison and a statistic on the boundary can
fall either side. That produced a genuine 7/128 → 8/128 disagreement between
platforms. Tolerances in `robust_cds_reanalysis.py` are now scaled to the
statistic rather than absolute, so ties resolve identically everywhere — and
resolve inclusively, which is the conservative choice for an exact test.

## What is not reproducible here

* **The All of Us PheWAS.** Individual-level data live in the AoU Researcher
  Workbench and cannot be exported. The imputation model, the tagging SNPs and
  every downstream summary are committed; the association step is not runnable
  outside the workbench.

  Concretely, these nine scripts write committed `data/` files but are in no
  workflow because each needs AoU or other uncommitted input — verified by running
  every one of them from a clean checkout:
  `PGS_control_plot.py`, `chr17_inversion_tag_correlation.py`, `family_forest.py`,
  `forest.py`, `manhattan_phe.py`, `overall_AF_scatterplot.py`,
  `phewas_ext_replicate.py`, `pop_dosage_plot.py`.
  They are the complete list: an audit of all 94 scripts under `stats/` and `cds/`
  found exactly eleven that produce committed data without a workflow, and the
  other two (`divergence_da_dxy_by_type.py`, `divergence_edge_decay.py`) did run
  from committed inputs and are now wired in.
* **The per-CDS PHYLIP alignments** (`phy_outputs.zip`, 1.2 GB) are too large for
  the tree. They are a checksum-pinned release asset; fetch them with
  `python scripts/fetch_manuscript_sources.py --source cds_phylip_alignments --output-dir data`.
  Without them, run `four_fold_pi.py` and `pin_pis.py` with `--from-table`, which
  regenerates the downstream tests exactly from the committed per-inversion tables.
