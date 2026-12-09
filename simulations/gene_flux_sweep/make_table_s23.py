#!/usr/bin/env python3
"""Build Supplemental_Table_S23.xlsx from the per-cell counts that fpr_table.py
writes (flux_table.json). Layout follows Supplemental Table S5.

Sheets: 'Table S23' (locus class x gene flux x inversion age x recombination
rate, 120 loci each), 'Per inversion frequency' (the same, split by inversion
frequency, 20 loci each) and 'Information' (column definitions). Wilson 95%
intervals, z = 1.959964, as in Table S5.

The legend in cell A1 comes from --legend, a text file whose first line is the
title and whose remaining lines are the legend body; without it A1 holds only
the title "Table S23.".

usage: make_table_s23.py FLUX_TABLE_JSON OUT_XLSX [--legend FILE]
"""
import argparse
import json
import math

import openpyxl
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side

AGE = {"very_recent": 50, "recent": 100, "young": 250, "old": 500}
RHOS = [0.0, 1e-08, 1e-06]
MS = [0.0, 1e-08, 1e-07, 1e-06, 1e-05, 0.0001]
CLS = [("recurrent", "recurrent", "Power"), ("single", "single-event", "False-positive rate")]
# The one cell short of 20 replicates in the published run (IQ-TREE failed on
# one locus); the notes below are written only when the counts show it.
SHORT_CELL = ("single", "very_recent", 0.0, 0.0, 0.01)


def wilson(k, n, z=1.959964):
    p = k / n; d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d; h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def num(v):
    return int(v) if float(v) == int(v) and v == 0 else v


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("flux_table_json")
    ap.add_argument("out_xlsx")
    ap.add_argument("--legend", default=None)
    a = ap.parse_args(argv)

    cells = json.load(open(a.flux_table_json))["cells"]
    if a.legend:
        leg = open(a.legend).read().strip().splitlines()
        TITLE, BODY = leg[0].strip(), " ".join(l.strip() for l in leg[1:] if l.strip())
    else:
        TITLE, BODY = "Table S23.", ""
    A1 = f"{TITLE} {BODY}".strip()
    XS = sorted({float(k.split("|")[4]) for k in cells})

    def get(sc, depth, rho, m, x=None):
        k = n = 0
        for key, (kk, nn) in cells.items():
            s, d, rh, mm, xx = key.split("|")
            if s == sc and d == depth and float(rh) == rho and float(mm) == m and (x is None or float(xx) == x):
                k += kk; n += nn
        return k, n

    short = get(SHORT_CELL[0], SHORT_CELL[1], SHORT_CELL[2], SHORT_CELL[3], SHORT_CELL[4])[1] == 19

    BOLD, NORM = Font(name="Calibri", size=11, bold=True), Font(name="Calibri", size=11)
    wb = openpyxl.Workbook()
    specs = [("Table S23", False), ("Per inversion frequency", True)]
    total_rows = {}
    for idx, (title, per_x) in enumerate(specs):
        ws = wb.active if idx == 0 else wb.create_sheet(title)
        ws.title = title
        hdr = ["Simulated locus class", "Gene flux (per lineage per generation)", "Inversion age (kya)",
               "Recombination rate (per bp per generation)"] + (["Inversion frequency"] if per_x else []) + \
              ["Simulated loci", "Loci called recurrent", "Proportion called recurrent", "Lower 95% CI", "Upper 95% CI", "Performance metric"]
        ws.merge_cells(start_row=1, start_column=1, end_row=1, end_column=len(hdr))
        if per_x:
            A1x = A1 + " This sheet splits each row by inversion frequency (20 simulated loci each)."
            if short:
                A1x += " The 50 kya, no-recombination, no-gene-flux single-event row at frequency 0.01 has 19."
        ws["A1"] = A1x if per_x else A1
        ws["A1"].alignment = Alignment(wrap_text=True, horizontal="left", vertical="top"); ws["A1"].font = NORM
        for j, h in enumerate(hdr, 1):
            c = ws.cell(2, j, h); c.font = BOLD
        r = 3
        for sc, lab, metric in CLS:
            for m in MS:
                for depth in ("very_recent", "recent", "young", "old"):
                    for rho in RHOS:
                        for x in (XS if per_x else [None]):
                            k, n = get(sc, depth, rho, m, x)
                            lo, hi = wilson(k, n)
                            vals = [lab, num(m), AGE[depth], num(rho)] + ([x] if per_x else []) + [n, k, k / n, lo, hi, metric]
                            for j, v in enumerate(vals, 1):
                                ws.cell(r, j, v).font = NORM
                            r += 1
        total_rows[title] = r - 3
        ws.column_dimensions["A"].width = 9.140625
    inf = wb.create_sheet("Information")
    inf["A1"] = TITLE.rstrip(".").replace("Table S23. ", "Table S23: ")
    inf["A1"].font = Font(name="Calibri", size=14, bold=True); inf["A1"].border = Border(bottom=Side(style="thin"))
    inf.merge_cells("A2:B2"); inf["A2"] = BODY; inf["A2"].alignment = Alignment(wrap_text=True); inf["A2"].font = NORM
    grey = PatternFill("solid", fgColor="FFEEEEEE")
    defs = [("Column", "Definition"),
            ("Simulated locus class", "Simulated locus class: single-event or recurrent."),
            ("Performance metric", "Metric reported: false-positive rate for single-event loci, power for recurrent loci."),
            ("Gene flux (per lineage per generation)", "Gene flux between orientations, per lineage per generation."),
            ("Inversion age (kya)", "Age of the inversion in the simulation, in thousands of years (50, 100, 250 or 500)."),
            ("Recombination rate (per bp per generation)", "Recombination rate used in the simulation, per base pair per generation."),
            ("Inversion frequency", "Frequency of the inverted orientation in the sample (sheet 'Per inversion frequency' only)."),
            ("Simulated loci", "Simulated loci in this row."),
            ("Loci called recurrent", "Loci called recurrent by the reference classifier."),
            ("Proportion called recurrent", "Proportion of loci called recurrent (false-positive rate for single-event loci, power for recurrent loci)."),
            ("Lower 95% CI", "Lower bound of the Wilson 95% interval."),
            ("Upper 95% CI", "Upper bound of the Wilson 95% interval.")]
    if short:
        defs.append(("Note", "One single-event row (inversion age 50 kya, recombination rate 0, gene flux 0) has 119 loci: "
                             "one simulated locus failed in the tree-building step (IQ-TREE 2.1.2) and has no call."))
    for i, (ca_, cb_) in enumerate(defs, 3):
        ca, cb = inf.cell(i, 1, ca_), inf.cell(i, 2, cb_)
        for c in (ca, cb):
            c.alignment = Alignment(wrap_text=True); c.font = BOLD if (i == 3 or c is ca) else NORM
            if i == 3 or c is ca:
                c.fill = grey
    inf.column_dimensions["A"].width = 32.7109375; inf.column_dimensions["B"].width = 120.7109375
    wb.save(a.out_xlsx)
    print(total_rows)


if __name__ == "__main__":
    main()
