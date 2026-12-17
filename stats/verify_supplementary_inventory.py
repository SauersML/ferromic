#!/usr/bin/env python3
"""Verify and export the final supplementary figure/table inventory.

This checks only repository metadata and the table generator. It never opens,
edits, or generates a manuscript document.
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

from supplementary_inventory import (
    FINAL_SUPPLEMENTARY_FIGURES,
    FINAL_SUPPLEMENTARY_TABLE_ORDER,
    ORIGINAL_FIGURE_TO_FINAL,
    RESPONSE_ONLY_FIGURE_TITLES,
    SEPARATE_SUPPLEMENTARY_TABLES,
)


def verify_inventory() -> None:
    figure_numbers = [figure.number for figure in FINAL_SUPPLEMENTARY_FIGURES]
    if figure_numbers != list(range(1, 24)):
        raise RuntimeError(
            f"Figure inventory must be exactly S1-S23; observed {figure_numbers}."
        )
    figure_keys = [figure.key for figure in FINAL_SUPPLEMENTARY_FIGURES]
    if len(figure_keys) != len(set(figure_keys)):
        raise RuntimeError("Supplementary figure keys are not unique.")
    for figure in FINAL_SUPPLEMENTARY_FIGURES:
        if figure.source.startswith("original Figure"):
            if figure.original_number is None or figure.asset or figure.caption:
                raise RuntimeError(
                    f"Original Figure S{figure.number} has revision-asset metadata."
                )
        elif figure.source == "revision figure":
            if figure.original_number is not None or not figure.asset or not figure.caption:
                raise RuntimeError(
                    f"Revision Figure S{figure.number} lacks an asset or caption."
                )
        else:
            raise RuntimeError(
                f"Unknown source class for Figure S{figure.number}: {figure.source!r}"
            )
    expected_old_map = {
        1: 1,
        2: 2,
        3: 3,
        4: 4,
        5: 12,
        6: 13,
        7: 14,
        8: 15,
        9: 17,
        10: 19,
        13: 23,
    }
    if ORIGINAL_FIGURE_TO_FINAL != expected_old_map:
        raise RuntimeError(
            "Original-to-final supplementary figure mapping is incorrect: "
            f"{ORIGINAL_FIGURE_TO_FINAL!r}."
        )
    if len(FINAL_SUPPLEMENTARY_TABLE_ORDER) != 22:
        raise RuntimeError("Workbook table inventory must be exactly S1-S22.")
    if FINAL_SUPPLEMENTARY_TABLE_ORDER[21] != "Gene-conversion simulation sweep":
        raise RuntimeError("Table S22 must be the gene-conversion simulation sweep.")
    if SEPARATE_SUPPLEMENTARY_TABLES:
        raise RuntimeError(
            "Every supplementary table is in the workbook; no table ships separately."
        )
    titles = list(FINAL_SUPPLEMENTARY_TABLE_ORDER) + [t.title for t in SEPARATE_SUPPLEMENTARY_TABLES]
    if len(titles) != len(set(titles)):
        raise RuntimeError("Supplementary table titles are not unique.")


def write_inventory(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, delimiter="\t", lineterminator="\n")
        writer.writerow(("type", "number", "title", "source_or_key"))
        for figure in FINAL_SUPPLEMENTARY_FIGURES:
            writer.writerow(
                ("Figure", f"S{figure.number}", figure.title, figure.source)
            )
        for number, title in enumerate(FINAL_SUPPLEMENTARY_TABLE_ORDER, start=1):
            writer.writerow(
                ("Table", f"S{number}", title, "stats/generate_tables.py")
            )
        for table in SEPARATE_SUPPLEMENTARY_TABLES:
            writer.writerow(("Table", f"S{table.number}", table.title, table.source))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write-tsv", type=Path)
    args = parser.parse_args()
    try:
        verify_inventory()
        if args.write_tsv:
            write_inventory(args.write_tsv)
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    print(
        "Verified final supplementary inventory: 23 figures and 22 tables "
        "(S1-S22, all in the workbook); "
        "original Figures S11 and S12 are replaced by the regenerated Figures S20 and S21."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
