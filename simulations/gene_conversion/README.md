# Gene conversion between arrangements: classifier false-recurrent rate

The one model of sequence exchange between inverted and direct haplotypes used
by the recurrence simulations: **gene-conversion tracts copied only in
heterokaryotypic meioses**. Whole-segment exchange between arrangements (the
earlier symmetric-migration "gene flux" model) is not used: moving a whole
inverted segment onto a direct background is a re-inversion, not a source of
false recurrence calls. Git history keeps that model (`simulations/gene_flux_sweep/`,
refsim's `m_flux`, removed after 279bb542).

## Model (`fwd_gc.py`)

Forward Wright–Fisher simulation with tree-sequence recording of a 200 kb
single-event inversion: 120 inverted and 12,000 direct genomes (N_A = 6000),
started from an msprime ancestral pool at the inversion's age
(50, 100, 250 or 500 kya; 25-year generations). Each generation genomes pair at
random:

* homokaryotypic meioses recombine at ρ per bp (0, 1e-8 or 1e-6);
* heterokaryotypic meioses never cross over inside the inversion and convert
  each site from the partner with probability g (per-site conversion
  probability per heterokaryotypic meiosis);
* tract lengths follow Palsson et al. 2025 (Nature 639:700, Supplementary
  Table S4): the 4 paternal + 5 maternal negative-binomial components, sexes
  pooled by NCOs per meiosis; mean 429.4 bp, 3.65% of tracts in the extended
  (kb-scale) group carrying 74% of converted bp. Tracts start uniformly on
  [−400 kb, L) and are clipped to the locus.

Samples of 240 haplotypes at inverted-allele frequency x go through the
unchanged reference classifier (`../refsim/refsim.py`: IQ-TREE ML tree, Fitch
count of arrangement changes, recurrent iff ≥ 2).

Validation (9–10 Dec 2026, done on the engine before the validation-only arms
were removed; numbers below are from that run):
* structural fixtures and exchange accounting: `tests/test_engine.py`
  (tiling, parents, no crossover in heterokaryotypes, no conversion in
  homokaryotypes, donor bp = union of clipped tracts, coverage per recipient
  class, tract law vs Palsson's printed group means);
* against msprime on true genealogies: a twin of the engine with whole-locus
  exchange at msprime's per-lineage convention matched msprime symmetric
  migration (P(true midpoint tree Fitch ≥ 2) 16.6% vs 16.8% at m = 1e-5, 400
  forward vs 1,500 msprime replicates), and a tract arm at msprime's
  per-lineage convention matched msprime's true discordance in all 12
  age × ρ cells (18.4% vs 17.9% at 1e-5, 75.3% vs 76.0% at 1e-4; Σz² = 30.4 on
  24 df). Those arms changed no random draw of the model kept here
  (`tests/test_engine.py::test_golden_population` pins the draws).

## Grid and table

`gc_run.py`: g ∈ {1e-6, 6e-6, 1e-5, 1.4e-5, 1e-4} × 4 ages × 3 ρ × 20
independent forward populations, each sampled at x ∈ {0.01, 0.02, 0.05, 0.10,
0.25, 0.50}: 1,200 populations, 7,200 loci. 6e-6 (Williams 2015 5.9e-6,
Halldorsson 2016 7.0e-6) and 1.4e-5 (Palsson 2025 including long maternal
tracts) are the literature human rates. The 6 loci of a replicate share one
population, so the unit of independence is the population (20 per cell), and
`fpr_table.py` clusters its confidence intervals by population.

| file | what |
|---|---|
| `gc_rows.csv.gz` | every locus: seeds, classifier output, true-genealogy Fitch counts, π, d<sub>xy</sub> |
| `provenance.json` | where the rows come from: the validation run's per-locus files and their sha256, engine/driver/classifier hashes, environment |
| `flux_table.json`, `flux_table.md` | FPR by rate × stratum, by age × ρ, by x; truth columns |
| `reproduction.json` | `check_reproduction.py`: re-simulated sample vs committed rows, committed rows and table vs the validation run |
| `resim/` | the re-simulated sample's rows (gc_run.py output) |
| `make_table_s23.py`, `table_s23_cells.json`, `table_s23_legend.txt` | Supplemental Table S22 (numbered S23 before the renumbering; the file names keep S23): rows age × ρ, then pooled rows; columns the five rates; cells k/n, %, Korn–Graubard clustered Clopper–Pearson 95% interval, computed from `gc_rows.csv.gz` (identical to the validation run's tableS23_kg.json, `--check`). The legend file is the approved paper legend (G4 v3), verbatim apart from the table number. The paper's copy is the Table S22 sheet of the supplementary workbook (`stats/generate_tables.py` reads the cells and legend files) |
| `gene_conversion_model.{png,pdf}`, `gene_conversion_fpr.{png,pdf}`, `gene_conversion_caption.txt` | model diagram and FPR figure (`make_figures.py`); repository figures and description, not numbered supplementary figures or paper text |

The rows are the validation run's own (`import_validation_rows.py`, values
copied as text), not a second full run (~530 CPU-hours). What makes them this
code's output is the re-simulation check: 131 of the 1,200 populations (at
least 2 in every rate × age × ρ cell, plus every population with a recurrent
call) were re-run with `gc_run.py` from the same seeds and must match the
committed rows bit for bit, every field.

## Reproduce

```
# ~530 CPU-hours (rho = 1e-6 loci dominate: ~530 CPU-s of IQ-TREE each); shard on a cluster
REFSIM_DIR=../refsim IQTREE_BIN=/path/to/iqtree2 \
  python gc_run.py --shard K --nshards N --procs P --out out/gc_sK.csv
python gc_run.py --list --nshards N          # units and CPU-hours per shard
python import_validation_rows.py VALIDATION        # or: use your own out/gc_s*.csv as rows
python fpr_table.py gc_rows.csv.gz --out-json flux_table.json --out-md flux_table.md
python check_reproduction.py --new gc_rows.csv.gz --ref VALIDATION/data_final/gc*_s*.csv \
    --resim resim/*.csv --ref-tables VALIDATION/analysis/tables.json --out reproduction.json
python make_figures.py                        # model diagram, FPR figure
python make_table_s23.py /tmp/table_s22.xlsx --legend table_s23_legend.txt --cells-json table_s23_cells.json
pytest tests -q                               # engine + table tests, seconds, no IQ-TREE
```

Seeds: population root 41,000,000 + popcell·20 + rep, locus root
42,000,000 + (popcell·6 + xi)·20 + rep, with the validation run's popcell
numbering (see `gc_run.py`), so the rows reproduce that run bit for bit. The
committed rows were generated with IQ-TREE 2.1.2, numpy 2.5.5, msprime 1.4.2,
tskit 1.0.4 (Python 3.12); the engine's draws are identical under the pinned
`../refsim/requirements.txt` (numpy 2.4.6).
