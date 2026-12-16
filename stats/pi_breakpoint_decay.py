#!/usr/bin/env python3
"""Corrected internal diversity (pi) breakpoint-decay analysis with inversions as the unit.

Replaces the naive bin-level Spearman test over 50 aggregated 2 kbp bins
(whose p-value is anti-conservative because spatial autocorrelation across
adjacent 2 kbp windows is preserved by averaging across inversions, and
because direct/inverted tracks from the same inversion are strongly coupled,
Pearson r = 0.73).

For overall (36 consensus inversions, 60 tracks) and each of the four
recurrence x orientation subgroups, this script computes two properly calibrated
inversion-level tests that also remove baseline-pi x inversion-length dropout
confounding:

1. Within-inversion fixed-effects regression (pi ~ dist_kb + FE) with
   CR1 inversion-clustered standard errors and Student-t(df = G - 1) inference
   (matching Stata xtreg, fe vce(cluster inv) / R fixest::feols).
   For overall, we fit both the primary equal-inversion-weight specification
   (averaging paired tracks within each inversion first) and a track-FE
   sensitivity specification clustered by inversion.
2. Inversion-level reversal randomization of the within-track centered pooled
   mean curve (Spearman rho vs distance over 2 kbp bins with >= 5 tracks;
   exact enumeration of all 2^G flips when G <= 12, else 20,000 draws,
   flipping paired tracks of each inversion together over their covered bins).

Inputs:
  data/per_site_diversity_output.falsta.gz
  data/inv_properties.tsv
Output:
  data/pi_breakpoint_decay.tsv
"""
from __future__ import annotations

import argparse
import csv
import gzip
import math
import re
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_FALSTA = ROOT / "data" / "per_site_diversity_output.falsta.gz"
DEFAULT_PROPS = ROOT / "data" / "inv_properties.tsv"
DEFAULT_OUT = ROOT / "data" / "pi_breakpoint_decay.tsv"

BIN_SIZE = 2_000
MAX_DIST = 100_000
N_BINS = MAX_DIST // BIN_SIZE  # 50
MIN_TRACKS_PER_BIN = 5
HEADER_RE = re.compile(
    r"^>filtered_pi_chr_(?P<chrom>.+)_start_(?P<start>\d+)_end_(?P<end>\d+)_group_(?P<grp>[01])$"
)


# ---------------------------------------------------------------------------
# Exact Student-t survival function & rank helpers (stdlib + numpy only)
# ---------------------------------------------------------------------------

def _betacf(a: float, b: float, x: float) -> float:
    max_iter = 200
    eps = 3.0e-15
    fpmin = 1.0e-300
    qab = a + b
    qap = a + 1.0
    qam = a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < fpmin:
        d = fpmin
    d = 1.0 / d
    h = d
    for m in range(1, max_iter + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < eps:
            break
    return h


def _betainc_reg(a: float, b: float, x: float) -> float:
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    bt = math.exp(
        math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)
        + a * math.log(x) + b * math.log(1.0 - x)
    )
    if x < (a + 1.0) / (a + b + 2.0):
        return bt * _betacf(a, b, x) / a
    return 1.0 - bt * _betacf(b, a, 1.0 - x) / b


def t_two_sided_p(t_stat: float, df: int) -> float:
    x = df / (df + t_stat * t_stat)
    return _betainc_reg(0.5 * df, 0.5, x)


def t_one_sided_upper_p(t_stat: float, df: int) -> float:
    p2 = t_two_sided_p(t_stat, df)
    return 0.5 * p2 if t_stat >= 0.0 else 1.0 - 0.5 * p2


def t_crit_95(df: int) -> float:
    lo, hi = 1.95, 15.0
    while t_two_sided_p(hi, df) > 0.05:
        hi *= 2.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if t_two_sided_p(mid, df) > 0.05:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def rankdata(a: np.ndarray) -> np.ndarray:
    a = np.asarray(a, dtype=float)
    order = np.argsort(a)
    ranks = np.empty(a.size, dtype=float)
    i = 0
    while i < a.size:
        j = i
        while j + 1 < a.size and a[order[j + 1]] == a[order[i]]:
            j += 1
        ranks[order[i : j + 1]] = 0.5 * (i + j) + 1.0
        i = j + 1
    return ranks


def spearman_rho(x: np.ndarray, y: np.ndarray) -> float:
    m = np.isfinite(x) & np.isfinite(y)
    xv, yv = x[m], y[m]
    if xv.size < 3 or np.std(xv) == 0.0 or np.std(yv) == 0.0:
        return float("nan")
    rx = rankdata(xv)
    ry = rankdata(yv)
    rx -= rx.mean()
    ry -= ry.mean()
    return float(np.dot(rx, ry) / math.sqrt(float(np.dot(rx, rx) * np.dot(ry, ry))))


# ---------------------------------------------------------------------------
# Data loading (exact match to stats/decay_spearman_variants.py)
# ---------------------------------------------------------------------------

def load_consensus(props_path: Path) -> dict[tuple[str, int, int], int]:
    keep: dict[tuple[str, int, int], int] = {}
    with props_path.open(newline="", encoding="utf-8") as fh:
        for r in csv.DictReader(fh, delimiter="\t"):
            status = (r.get("0_single_1_recur_consensus") or "").strip()
            if status in ("0", "1"):
                chrom = str(r["Chromosome"]).replace("chr", "")
                keep[(chrom, int(float(r["Start"])), int(float(r["End"])))] = int(status)
    return keep


def load_series(falsta_path: Path, consensus: dict[tuple[str, int, int], int]) -> list[dict]:
    out = []
    with gzip.open(falsta_path, "rt", encoding="utf-8") as fh:
        while True:
            header = fh.readline()
            if not header:
                break
            values_line = fh.readline()
            if not values_line:
                break
            m = HEADER_RE.match(header.strip())
            if not m:
                continue
            chrom = m.group("chrom")
            start, end = int(m.group("start")), int(m.group("end"))
            if end - start + 1 <= MAX_DIST:
                continue
            key = (chrom, start, end)
            if key not in consensus:
                continue
            v = np.fromstring(values_line.strip(), sep=",")
            if v.size == 0:
                continue
            idx = np.arange(v.size)
            dist = np.minimum(idx, v.size - 1 - idx)
            keep = dist < MAX_DIST
            if not keep.any():
                continue
            bin_id = (dist[keep] // BIN_SIZE).astype(int)
            vals = v[keep]
            means = np.full(N_BINS, np.nan, dtype=float)
            for b in range(N_BINS):
                sel = vals[bin_id == b]
                sel = sel[np.isfinite(sel)]
                if sel.size:
                    means[b] = float(sel.mean())
            out.append(
                {
                    "locus": f"chr{chrom}:{start}-{end}",
                    "status": consensus[key],
                    "group": int(m.group("grp")),
                    "mean": means,
                    "n_covered": int(np.sum(np.isfinite(means))),
                }
            )
    return out


# ---------------------------------------------------------------------------
# Method 1: Within-inversion FE regression with CR1 inversion-clustered SEs
# ---------------------------------------------------------------------------

def fit_within_fe_clustered(
    tracks: list[dict], *, average_within_inversion: bool = True
) -> dict[str, float]:
    """Fit pi_{u,b} = alpha_u + beta * dist_kb_b + e_{u,b}, clustered by inversion.

    When average_within_inversion=True, tracks belonging to the same inversion
    are averaged per bin first so every inversion carries equal weight.
    When False, each track has its own fixed effect alpha_{i,g} and score
    contributions are summed within each inversion cluster i.
    """
    dist_kb = np.arange(N_BINS, dtype=float) * (BIN_SIZE / 1_000.0)
    by_inv: dict[str, list[np.ndarray]] = {}
    for tr in tracks:
        by_inv.setdefault(tr["locus"], []).append(tr["mean"])
    loci = sorted(by_inv.keys())
    G = len(loci)

    # Build within-FE units (each unit demeaned; clustered by locus)
    units_by_cluster: list[list[tuple[np.ndarray, np.ndarray]]] = []
    n_obs = 0
    n_fe = 0
    for loc in loci:
        arrs = by_inv[loc]
        cluster_units: list[tuple[np.ndarray, np.ndarray]] = []
        if average_within_inversion:
            stacked = np.vstack(arrs)
            # Safe nanmean without warnings on all-NaN columns
            valid_cols = np.any(np.isfinite(stacked), axis=0)
            y_avg = np.full(N_BINS, np.nan, dtype=float)
            if np.any(valid_cols):
                y_avg[valid_cols] = np.nanmean(stacked[:, valid_cols], axis=0)
            m = np.isfinite(y_avg)
            x_u, y_u = dist_kb[m], y_avg[m]
            cluster_units.append((x_u - x_u.mean(), y_u - y_u.mean()))
            n_obs += int(x_u.size)
            n_fe += 1
        else:
            for arr in arrs:
                m = np.isfinite(arr)
                x_u, y_u = dist_kb[m], arr[m]
                cluster_units.append((x_u - x_u.mean(), y_u - y_u.mean()))
                n_obs += int(x_u.size)
                n_fe += 1
        units_by_cluster.append(cluster_units)

    num = 0.0
    den = 0.0
    for cluster_units in units_by_cluster:
        for xc, yc in cluster_units:
            num += float(np.dot(xc, yc))
            den += float(np.dot(xc, xc))
    beta = num / den

    meat = 0.0
    for cluster_units in units_by_cluster:
        u_g = 0.0
        for xc, yc in cluster_units:
            e = yc - beta * xc
            u_g += float(np.dot(xc, e))
        meat += u_g * u_g

    # CR1 finite-sample adjustment: (G / (G - 1)) * ((N - 1) / (N - K))
    # where K = n_fe + 1 (fixed effects + slope)
    dof_factor = (G / (G - 1.0)) * ((n_obs - 1.0) / (n_obs - n_fe - 1.0))
    se = math.sqrt(dof_factor * meat) / den
    df = G - 1
    t_stat = beta / se
    t_crit = t_crit_95(df)

    return {
        "n_inversions": float(G),
        "n_tracks": float(len(tracks)),
        "n_obs": float(n_obs),
        "estimate": beta,
        "se": se,
        "ci95_low": beta - t_crit * se,
        "ci95_high": beta + t_crit * se,
        "stat": t_stat,
        "df": float(df),
        "p_two_sided": t_two_sided_p(t_stat, df),
        "p_one_sided_rise": t_one_sided_upper_p(t_stat, df),
        "null_mean": float("nan"),
        "null_sd": float("nan"),
        "n_perm": 0.0,
    }


# ---------------------------------------------------------------------------
# Method 2: Centered inversion-level reversal randomization
# ---------------------------------------------------------------------------

def centered_reversal_test(
    tracks: list[dict], *, n_perm: int, seed: int
) -> dict[str, float]:
    """Center each track by its covered-bin mean, pool per bin, and test Spearman rho
    by reversing each inversion's covered bins (all tracks of an inversion together).
    """
    dist_kb = np.arange(N_BINS, dtype=float) * (BIN_SIZE / 1_000.0)
    mat = np.vstack([tr["mean"] for tr in tracks])
    cov_lens = [tr["n_covered"] for tr in tracks]
    # Within-track centering over covered bins
    mat_cent = mat - np.nanmean(mat, axis=1, keepdims=True)

    # Precompute flipped version of every track (reversing only covered bins 0..L-1)
    mat_flip = mat_cent.copy()
    for i, L in enumerate(cov_lens):
        mat_flip[i, :L] = mat_cent[i, :L][::-1]

    # Group track indices by inversion
    by_inv: dict[str, list[int]] = {}
    for i, tr in enumerate(tracks):
        by_inv.setdefault(tr["locus"], []).append(i)
    loci = sorted(by_inv.keys())
    G = len(loci)

    # Pre-sum within each inversion for fast vectorized reversal!
    # Notice: each bin's pooled mean is sum_i sum_{t in i} y_t(b) / counts(b),
    # and counts(b) is IDENTICAL under covered-bin reversal!
    counts = np.sum(np.isfinite(mat_cent), axis=0)
    valid_bins = counts >= MIN_TRACKS_PER_BIN
    inv_orig = np.zeros((G, N_BINS), dtype=float)
    inv_rev = np.zeros((G, N_BINS), dtype=float)
    for gi, loc in enumerate(loci):
        idxs = by_inv[loc]
        inv_orig[gi] = np.nansum(mat_cent[idxs], axis=0)
        inv_rev[gi] = np.nansum(mat_flip[idxs], axis=0)

    obs_curve = np.where(valid_bins, inv_orig.sum(axis=0) / np.maximum(counts, 1), np.nan)
    obs_rho = spearman_rho(dist_kb, obs_curve)

    # Fast rank correlation over valid_bins
    dist_valid = dist_kb[valid_bins]
    rx = rankdata(dist_valid)
    rx -= rx.mean()
    rx_norm = math.sqrt(float(np.dot(rx, rx)))
    inv_orig_v = inv_orig[:, valid_bins]
    inv_rev_v = inv_rev[:, valid_bins]
    counts_v = counts[valid_bins].astype(float)

    def rho_for_curve(curve_v: np.ndarray) -> float:
        ry = rankdata(curve_v)
        ry -= ry.mean()
        denom = rx_norm * math.sqrt(float(np.dot(ry, ry)))
        return float(np.dot(rx, ry) / denom) if denom > 0.0 else float("nan")

    # Exact enumeration when G <= 12 (e.g., single-event inverted G = 8 -> 256 flips)
    if G <= 12:
        n_draws = 1 << G
        null_rhos = np.empty(n_draws, dtype=float)
        for mask in range(n_draws):
            bits = np.array([(mask >> g) & 1 for g in range(G)], dtype=bool)
            s = np.where(bits[:, None], inv_rev_v, inv_orig_v).sum(axis=0) / counts_v
            null_rhos[mask] = rho_for_curve(s)
        p_two = float(np.mean(np.abs(null_rhos) >= abs(obs_rho) - 1e-12))
        p_one = float(np.mean(null_rhos >= obs_rho - 1e-12))
        exact = True
    else:
        rng = np.random.default_rng(seed)
        n_draws = n_perm
        null_rhos = np.empty(n_draws, dtype=float)
        # Summed curves: orig_sum + bits @ (rev - orig)
        base_sum = inv_orig_v.sum(axis=0)
        diff_mat = inv_rev_v - inv_orig_v
        batch = 2_000
        done = 0
        while done < n_draws:
            b = min(batch, n_draws - done)
            flips = rng.integers(0, 2, size=(b, G), dtype=np.int8).astype(float)
            curves = (base_sum[None, :] + flips @ diff_mat) / counts_v[None, :]
            for k in range(b):
                null_rhos[done + k] = rho_for_curve(curves[k])
            done += b
        c_two = int(np.sum(np.abs(null_rhos) >= abs(obs_rho) - 1e-12))
        c_one = int(np.sum(null_rhos >= obs_rho - 1e-12))
        p_two = (1 + c_two) / (1 + n_draws)
        p_one = (1 + c_one) / (1 + n_draws)
        exact = False

    return {
        "n_inversions": float(G),
        "n_tracks": float(len(tracks)),
        "n_obs": float(int(np.sum(valid_bins))),
        "estimate": obs_rho,
        "se": float(np.std(null_rhos, ddof=1)),
        "ci95_low": float("nan"),
        "ci95_high": float("nan"),
        "stat": obs_rho,
        "df": float("nan"),
        "p_two_sided": p_two,
        "p_one_sided_rise": p_one,
        "null_mean": float(np.mean(null_rhos)),
        "null_sd": float(np.std(null_rhos, ddof=1)),
        "n_perm": float(n_draws),
        "exact_enum": 1.0 if exact else 0.0,
    }


def _fmt(val: float) -> str:
    if not math.isfinite(val):
        return "NA"
    return f"{val:.10g}"


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--falsta", type=Path, default=DEFAULT_FALSTA)
    ap.add_argument("--props", type=Path, default=DEFAULT_PROPS)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--n-perm", type=int, default=20_000)
    ap.add_argument("--seed", type=int, default=2025)
    args = ap.parse_args(argv)

    consensus = load_consensus(args.props)
    all_tracks = load_series(args.falsta, consensus)

    groups = [
        ("overall", all_tracks),
        ("single_event_direct", [t for t in all_tracks if t["status"] == 0 and t["group"] == 0]),
        ("single_event_inverted", [t for t in all_tracks if t["status"] == 0 and t["group"] == 1]),
        ("recurrent_direct", [t for t in all_tracks if t["status"] == 1 and t["group"] == 0]),
        ("recurrent_inverted", [t for t in all_tracks if t["status"] == 1 and t["group"] == 1]),
    ]

    out_rows: list[dict[str, str]] = []
    for g_idx, (g_name, tracks) in enumerate(groups):
        fe_inv = fit_within_fe_clustered(tracks, average_within_inversion=True)
        rev = centered_reversal_test(tracks, n_perm=args.n_perm, seed=args.seed + g_idx)

        entries = [
            ("within_inversion_fe_clustered", "pi_per_kb", fe_inv),
        ]
        if g_name == "overall":
            fe_trk = fit_within_fe_clustered(tracks, average_within_inversion=False)
            entries.append(("within_track_fe_inv_clustered", "pi_per_kb", fe_trk))
        entries.append(("centered_reversal_spearman", "spearman_rho", rev))

        for method_name, unit, res in entries:
            out_rows.append(
                {
                    "group": g_name,
                    "method": method_name,
                    "unit": unit,
                    "n_inversions": str(int(res["n_inversions"])),
                    "n_tracks": str(int(res["n_tracks"])),
                    "n_obs_or_bins": str(int(res["n_obs"])),
                    "estimate": _fmt(res["estimate"]),
                    "se": _fmt(res["se"]),
                    "ci95_low": _fmt(res["ci95_low"]),
                    "ci95_high": _fmt(res["ci95_high"]),
                    "stat": _fmt(res["stat"]),
                    "df": _fmt(res["df"]),
                    "p_two_sided": _fmt(res["p_two_sided"]),
                    "p_one_sided_rise": _fmt(res["p_one_sided_rise"]),
                    "null_mean": _fmt(res["null_mean"]),
                    "null_sd": _fmt(res["null_sd"]),
                    "n_perm": str(int(res["n_perm"])),
                }
            )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(out_rows[0]), delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(out_rows)

    print(f"wrote {args.out} ({len(out_rows)} rows)")
    for r in out_rows:
        print(
            f"  {r['group']:22s} {r['method']:30s} n_inv={r['n_inversions']:>2s} "
            f"est={float(r['estimate']):+.6g} p_2s={float(r['p_two_sided']):.4f} p_1s={float(r['p_one_sided_rise']):.4f}"
        )


if __name__ == "__main__":
    main()
