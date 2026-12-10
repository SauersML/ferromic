#!/usr/bin/env python3
"""Audit the port against the latest resolved public source."""

from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path

import refsim


HERE = Path(__file__).resolve().parent
LEDGER = HERE / "source_model_manifest.json"


def public_source_checks(root: Path, ledger: dict) -> None:
    source = (root / ledger["generator"]).read_text(encoding="utf-8")
    compact = re.sub(r"\s+", "", source)
    required = (
        "N_a=6000",
        "frac_admixI=random.randint(0,10)/10",
        "frac_admixD=random.randint(0,10)/10",
        'ancestral=["P1_I","P2_I"]',
        'ancestral=["P0_D","P3_D"]',
    )
    missing = [token for token in required if token not in compact]
    if missing:
        raise SystemExit(f"public recurrent source changed; missing {missing}")

    manifest_path = root / ledger["manifest"]
    with manifest_path.open(newline="") as handle:
        rows = list(csv.DictReader(handle, delimiter="\t"))
    observed = {
        (int(row["sampleHaploSize"]), float(row["inv_freq"]),
         float(row["rho"]), float(row["mig_const"]))
        for row in rows
    }
    expected = {
        (ledger["sample_haplotypes"], frequency, rho,
         ledger["within_orientation_migration"])
        for frequency in ledger["inversion_frequencies"]
        for rho in ledger["recombination_rates"]
    }
    if len(rows) != 18 or observed != expected:
        raise SystemExit("public model_manifest.young.tbl differs from the 18-row grid")
    if (root / "inputFiles" / "model_manifest.young.test.tbl").exists():
        raise SystemExit("unexpected test manifest in the public repository")


def public_single_checks(root: Path, ledger: dict) -> None:
    source = (root / ledger["generator"]).read_text(encoding="utf-8")
    compact = re.sub(r"\s+", "", source)
    required = (
        "N_a=6000",
        'add_population(name="pop0",initial_size=N_a)',
        'add_population(name="pop1",initial_size=N_a/100)',
        'add_population_split(time=Tsp_p0_p1,derived=["pop1"],ancestral="pop0")',
    )
    missing = [token for token in required if token not in compact]
    if missing:
        raise SystemExit(f"public single-event source changed; missing {missing}")


def structural_checks(single_ledger: dict) -> None:
    depth = refsim.TIME_DEPTHS["young"]
    recurrent = refsim.demography(
        depth["t01_23"], depth["t0_1"], depth["t2_3"], 1e-8, 0.3, 0.7
    )
    sizes = {population.name: population.initial_size
             for population in recurrent.populations}
    expected_sizes = {
        "P_I": 600, "P_D": 6000, "P0_D": 60, "P1_I": 600,
        "P2_I": 600, "P3_D": 6000, "Pa_I": 600, "Pa_D": 6000,
        "P00": 6000,
    }
    if sizes != expected_sizes:
        raise SystemExit(f"recurrent effective sizes differ: {sizes}")

    single = refsim.demography_single(depth["t_inv"])
    single_sizes = {population.name: population.initial_size
                    for population in single.populations}
    expected_single = {
        "P_I": single_ledger["inverted_effective_size"],
        "P_D": single_ledger["direct_effective_size"],
        "P00": single_ledger["ancestral_effective_size"],
    }
    if single_sizes != expected_single:
        raise SystemExit(f"single-event effective sizes differ: {single_sizes}")
    expected_fraction = single_ledger["child_fraction_of_parent"]
    if (refsim.SINGLE_INV_FRACTION != expected_fraction or
            expected_single["P_I"] != expected_single["P00"] * expected_fraction):
        raise SystemExit(
            "the single-event grid no longer uses upstream's published inverted "
            f"deme size (N_a/100); it uses {refsim.SINGLE_INV_FRACTION!r}."
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream-root", type=Path, required=True)
    args = parser.parse_args()
    ledger = json.loads(LEDGER.read_text(encoding="utf-8"))
    public_source_checks(args.upstream_root, ledger["public_recurrent"])
    public_single_checks(args.upstream_root, ledger["public_single_event"])
    structural_checks(ledger["public_single_event"])
    print("Verified public recurrent source, public N_a/100 single-event model, "
          "and unconstrained sampling grid.")


if __name__ == "__main__":
    main()
