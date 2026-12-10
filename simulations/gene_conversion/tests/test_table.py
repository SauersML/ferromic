"""The committed flux table is what fpr_table.py computes from the committed
rows, the rows cover exactly the grid gc_run.py enumerates, and the seed
enumeration is the validation run's."""
import json
import os
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
GC_DIR = os.path.dirname(HERE)
sys.path.insert(0, GC_DIR)
import check_reproduction  # noqa: E402
import fpr_table  # noqa: E402
import gc_run  # noqa: E402

ROWS = os.path.join(GC_DIR, "gc_rows.csv.gz")
TABLE = os.path.join(GC_DIR, "flux_table.json")


def test_seed_enumeration():
    us = gc_run.units()
    assert len(us) == 1200 and len({u["pop_root"] for u in us}) == 1200
    by = {(u["depth"], u["rho"], u["g"], u["rep"]): u for u in us}
    # popcells 0-35 = (age, rho, g) over the 3 original rates; literature rates from popcell 78
    u = by[("very_recent", 0.0, 1e-6, 3)]
    assert u["popcell"] == 0 and u["pop_root"] == 41_000_003
    assert u["locus_roots"] == [42_000_000 + xi * 20 + 3 for xi in range(6)]
    assert by[("old", 1e-6, 1e-4, 0)]["popcell"] == 35
    assert by[("very_recent", 0.0, 6e-6, 0)]["popcell"] == 78
    assert by[("very_recent", 0.0, 1.4e-5, 17)]["pop_root"] == 41_001_597
    assert by[("old", 1e-6, 1.4e-5, 19)]["pop_root"] == 41_000_000 + 101 * 20 + 19


@pytest.mark.skipif(not os.path.exists(ROWS), reason="rows not generated")
def test_rows_cover_grid():
    df = fpr_table.load_rows([ROWS])
    want = {lr for u in gc_run.units() for lr in u["locus_roots"]}
    assert set(df.locus_root) == want and len(df) == 7200


@pytest.mark.skipif(not os.path.exists(ROWS), reason="rows not generated")
def test_table_regenerates():
    J = fpr_table.build(fpr_table.load_rows([ROWS]))
    J = json.loads(json.dumps(J, sort_keys=True))
    res = check_reproduction.compare_trees(J, json.load(open(TABLE)))
    assert res["differing"] == 0 and res["keys_only_in_one"] == 0, res


RESIM = sorted(os.path.join(GC_DIR, "resim", f) for f in os.listdir(os.path.join(GC_DIR, "resim"))
               if f.endswith(".csv")) if os.path.isdir(os.path.join(GC_DIR, "resim")) else []


@pytest.mark.skipif(not RESIM or not os.path.exists(ROWS), reason="no re-simulated sample")
def test_resimulated_sample_matches_rows():
    """The populations re-simulated with gc_run.py match the committed rows bit for bit
    and cover every rate x age x rho cell."""
    rows = fpr_table.load_rows([ROWS])
    rs = fpr_table.load_rows(RESIM)
    res = check_reproduction.compare_rows(rs, rows[rows.pop_root.isin(set(rs.pop_root))])
    assert res["rows_differing"] == 0 and res["missing_in_new"] == 0 and res["extra_in_new"] == 0, res
    cov = check_reproduction.resim_coverage(rs)
    assert cov["cells_covered"] == cov["cells"] == 60, cov


def test_table_s23_builds(tmp_path):
    """Table S23 cells recompute from the committed rows to the committed cells, and the xlsx builds."""
    pytest.importorskip("xlsxwriter")
    pytest.importorskip("scipy")
    import make_table_s23
    rows = make_table_s23.cells(fpr_table.load_rows([ROWS]))
    ref = json.load(open(os.path.join(GC_DIR, "table_s23_cells.json")))
    n, bad, mx = make_table_s23.compare(rows, ref)
    assert n == 560 and bad == 0, (n, bad, mx)
    assert len(rows) == 16 and rows[-1]["cells"][-1]["k"] == 9 and rows[-1]["cells"][-1]["n"] == 1440
    out = tmp_path / "s23.xlsx"
    make_table_s23.write(out, make_table_s23.frame(rows), "Table S23.")
    assert out.stat().st_size > 0
