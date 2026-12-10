# simulations/refsim

Reference recurrence pipeline (`refsim.py`, a port of hsiehphLab/inversionSimulation) and its grid driver (`run_grid.py`: tasks `replicate`, `growth`, `rgrowth`, `trainset`). There is no migration between orientations; exchange between arrangements is gene conversion in heterokaryotypes, in `../gene_conversion`.

Frozen round-1 outputs: Table S5 (`gene_flux_summary.tsv`) and Figures S5–S6 (`gene_flux_model.{png,pdf}`, `gene_flux_fpr_power.{png,pdf}`, caption `gene_flux_caption.txt`) are the submitted whole-segment gene-flux sweep (0 to 1×10⁻⁶ per lineage per generation). Their generating code (`run_grid.py --task gene_flux`, `make_report.py`, `make_demography_fig.py` with `m_flux`) lives at git tag `pre-gc-cutover-1210`. `no_flux_results.csv` is the m = 0 cells of that grid, read by two scripts in `stats/`.
