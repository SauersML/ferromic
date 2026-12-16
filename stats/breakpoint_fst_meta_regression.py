#!/usr/bin/env python3
"""Corrected breakpoint FST meta-analysis: REML + Knapp-Hartung and unweighted shuffle.

Replaces the invalid inverse-variance-weighted label shuffle for comparing
breakpoint FST enrichment (``frf_delta`` = edge minus middle plateau) between
single-event (STATUS=0) and recurrent (STATUS=1) inversions.

Because ``frf_var_delta`` scales with overall locus FST (Spearman rho = +0.71),
recurrent loci hold 97.2% of total inverse-variance weight; shuffling class
labels while keeping (y_i, w_i) paired violates exchangeability and shrinks the
null standard deviation by >2x. This script reports:

1. Random-effects meta-regression (REML heterogeneity tau^2 + Knapp-Hartung
   t-inference with df = k - 2) with recurrence class as moderator.
2. Equal-weight (unweighted) mean difference with exact Monte Carlo label
   permutation (the primary test described in Supplemental Methods).
3. Studentized inverse-variance-weighted mean permutation (dividing each draw
   by its fixed-effect SE sqrt(1/W_0 + 1/W_1)).

All three are computed on both ``frf_delta`` (primary report column) and
``frf_delta_centered`` (null-centered rise), plus a deduplicated sensitivity
analysis dropping the nested chr2 copy (chr2_130138212_131200602).

Input : data/per_inversion_frf_effects.tsv
Output: data/breakpoint_fst_meta_regression.tsv
"""
from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_IN = ROOT / "data" / "per_inversion_frf_effects.tsv"
DEFAULT_OUT = ROOT / "data" / "breakpoint_fst_meta_regression.tsv"
NESTED_CHR2_COPY = "chr2_130138212_131200602"


# ---------------------------------------------------------------------------
# Exact Student-t survival function (uses scipy if present, stdlib fallback)
# ---------------------------------------------------------------------------

def _betacf(a: float, b: float, x: float) -> float:
    """Modified Lentz continued fraction for regularized incomplete beta I_x(a, b)."""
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
    """Upper 0.975 quantile of Student-t(df) by bisection (accurate to 1e-12)."""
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


def chi2_upper_p(q: float, df: int) -> float:
    """Upper tail P(Chi^2_df >= q) via regularized upper incomplete gamma."""
    if q <= 0.0:
        return 1.0
    a = 0.5 * df
    x = 0.5 * q
    if x < a + 1.0:
        ap = a
        term = 1.0 / a
        total = term
        for _ in range(500):
            ap += 1.0
            term *= x / ap
            total += term
            if abs(term) < abs(total) * 1e-15:
                break
        p_lower = total * math.exp(-x + a * math.log(x) - math.lgamma(a))
        return max(0.0, min(1.0, 1.0 - p_lower))
    b = x + 1.0 - a
    c = 1.0e300
    d = 1.0 / b
    h = d
    for i in range(1, 500):
        an = -i * (i - a)
        b += 2.0
        d = an * d + b
        if abs(d) < 1e-300:
            d = 1e-300
        c = b + an / c
        if abs(c) < 1e-300:
            c = 1e-300
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < 1e-15:
            break
    return max(0.0, min(1.0, math.exp(-x + a * math.log(x) - math.lgamma(a)) * h))


# ---------------------------------------------------------------------------
# REML + Knapp-Hartung meta-regression
# ---------------------------------------------------------------------------

def _reml_nll(tau2: float, y: np.ndarray, s2: np.ndarray, X: np.ndarray) -> float:
    if tau2 < 0.0:
        return 1e300
    v = s2 + tau2
    w = 1.0 / v
    XtW = X.T * w
    XtWX = XtW @ X
    XtWy = XtW @ y
    sign, logdet_x = np.linalg.slogdet(XtWX)
    if sign <= 0.0 or not math.isfinite(logdet_x):
        return 1e300
    beta = np.linalg.solve(XtWX, XtWy)
    resid = y - X @ beta
    sse = float(np.sum(w * resid * resid))
    return 0.5 * (float(np.sum(np.log(v))) + sse + float(logdet_x))


def estimate_tau2_reml(y: np.ndarray, s2: np.ndarray, X: np.ndarray) -> float:
    """Global grid + golden-section minimization of REML NLL over tau^2 >= 0."""
    upper = max(1e-6, float(np.var(y)) * 10.0 + float(np.mean(s2)) * 10.0)
    grid = np.concatenate(([0.0], np.geomspace(1e-10, upper, 200)))
    vals = [_reml_nll(float(t), y, s2, X) for t in grid]
    best_i = int(np.argmin(vals))
    lo = float(grid[max(0, best_i - 1)])
    hi = float(grid[min(len(grid) - 1, best_i + 1)])

    invphi = 0.6180339887498949
    c = hi - invphi * (hi - lo)
    d = lo + invphi * (hi - lo)
    fc = _reml_nll(c, y, s2, X)
    fd = _reml_nll(d, y, s2, X)
    for _ in range(120):
        if abs(hi - lo) < 1e-13 * (1.0 + lo + hi):
            break
        if fc < fd:
            hi, d, fd = d, c, fc
            c = hi - invphi * (hi - lo)
            fc = _reml_nll(c, y, s2, X)
        else:
            lo, c, fc = c, d, fd
            d = lo + invphi * (hi - lo)
            fd = _reml_nll(d, y, s2, X)
    tau2 = 0.5 * (lo + hi)
    if _reml_nll(0.0, y, s2, X) <= _reml_nll(tau2, y, s2, X):
        return 0.0
    return max(0.0, tau2)


def fit_reml_knha(y: np.ndarray, s2: np.ndarray, is_single: np.ndarray) -> dict[str, float]:
    """REML random-effects meta-regression with Knapp-Hartung adjustment.

    Model: y_i = beta_0 (recurrent) + beta_1 * I(single-event) + u_i + e_i,
           u_i ~ N(0, tau^2), e_i ~ N(0, s2_i).
    """
    k = y.size
    p = 2
    df = k - p
    X = np.column_stack([np.ones(k, dtype=float), is_single.astype(float)])

    # Fixed-effect Q_E (residual heterogeneity)
    w_fe = 1.0 / s2
    beta_fe = np.linalg.solve((X.T * w_fe) @ X, (X.T * w_fe) @ y)
    q_e = float(np.sum(w_fe * (y - X @ beta_fe) ** 2))
    q_e_p = chi2_upper_p(q_e, df)

    # REML fit
    tau2 = estimate_tau2_reml(y, s2, X)
    w = 1.0 / (s2 + tau2)
    XtWX = (X.T * w) @ X
    cov_base = np.linalg.inv(XtWX)
    beta = cov_base @ ((X.T * w) @ y)
    resid = y - X @ beta
    q_reml = float(np.sum(w * resid * resid))

    # Knapp-Hartung scale factor (standard; matches truncated whenever q_reml/df >= 1)
    kh_scale = q_reml / df
    cov_kh = kh_scale * cov_base

    est_recur = float(beta[0])
    est_diff = float(beta[1])
    est_single = est_recur + est_diff
    se_diff = math.sqrt(float(cov_kh[1, 1]))
    t_stat = est_diff / se_diff
    p_two = t_two_sided_p(t_stat, df)
    p_one = t_one_sided_upper_p(t_stat, df)
    t_crit = t_crit_95(df)

    return {
        "single_est": est_single,
        "recurrent_est": est_recur,
        "diff_single_minus_recurrent": est_diff,
        "se": se_diff,
        "ci95_low": est_diff - t_crit * se_diff,
        "ci95_high": est_diff + t_crit * se_diff,
        "stat": t_stat,
        "df": float(df),
        "p_two_sided": p_two,
        "p_one_sided_single_gt_recur": p_one,
        "tau2_reml": tau2,
        "kh_scale": kh_scale,
        "q_e": q_e,
        "q_e_p": q_e_p,
    }


# ---------------------------------------------------------------------------
# Permutation tests (unweighted & studentized weighted)
# ---------------------------------------------------------------------------

def unweighted_label_permutation(
    y: np.ndarray, is_single: np.ndarray, n_perm: int, seed: int
) -> dict[str, float]:
    n = y.size
    n0 = int(np.sum(is_single))
    n1 = n - n0
    mean_s = float(np.mean(y[is_single]))
    mean_r = float(np.mean(y[~is_single]))
    obs = mean_s - mean_r
    se_welch = math.sqrt(float(np.var(y[is_single], ddof=1)) / n0 + float(np.var(y[~is_single], ddof=1)) / n1)

    rng = np.random.default_rng(seed)
    total_y = float(np.sum(y))
    c_two = 0
    c_one = 0
    # Vectorized chunked permutation without replacement
    batch = 20_000
    done = 0
    while done < n_perm:
        b = min(batch, n_perm - done)
        # Random keys -> argpartition selects n0 elements uniformly per row
        keys = rng.random((b, n))
        idx = np.argpartition(keys, n0, axis=1)[:, :n0]
        s0 = y[idx].sum(axis=1)
        d = s0 / n0 - (total_y - s0) / n1
        c_two += int(np.sum(np.abs(d) >= abs(obs) - 1e-15))
        c_one += int(np.sum(d >= obs - 1e-15))
        done += b

    return {
        "single_est": mean_s,
        "recurrent_est": mean_r,
        "diff_single_minus_recurrent": obs,
        "se": se_welch,
        "ci95_low": float("nan"),
        "ci95_high": float("nan"),
        "stat": obs,
        "df": float("nan"),
        "p_two_sided": (1 + c_two) / (1 + n_perm),
        "p_one_sided_single_gt_recur": (1 + c_one) / (1 + n_perm),
        "tau2_reml": float("nan"),
        "kh_scale": float("nan"),
        "q_e": float("nan"),
        "q_e_p": float("nan"),
    }


def studentized_weighted_permutation(
    y: np.ndarray, s2: np.ndarray, is_single: np.ndarray, n_perm: int, seed: int
) -> dict[str, float]:
    w = 1.0 / s2
    n = y.size
    n0 = int(np.sum(is_single))
    w0_obs = float(np.sum(w[is_single]))
    w1_obs = float(np.sum(w[~is_single]))
    mu_s = float(np.sum(w[is_single] * y[is_single]) / w0_obs)
    mu_r = float(np.sum(w[~is_single] * y[~is_single]) / w1_obs)
    diff_obs = mu_s - mu_r
    se_obs = math.sqrt(1.0 / w0_obs + 1.0 / w1_obs)
    z_obs = diff_obs / se_obs

    rng = np.random.default_rng(seed)
    w_tot = float(np.sum(w))
    wy = w * y
    wy_tot = float(np.sum(wy))
    c_two = 0
    c_one = 0
    batch = 20_000
    done = 0
    while done < n_perm:
        b = min(batch, n_perm - done)
        keys = rng.random((b, n))
        idx = np.argpartition(keys, n0, axis=1)[:, :n0]
        w0 = w[idx].sum(axis=1)
        w1 = w_tot - w0
        wy0 = wy[idx].sum(axis=1)
        wy1 = wy_tot - wy0
        z = (wy0 / w0 - wy1 / w1) / np.sqrt(1.0 / w0 + 1.0 / w1)
        c_two += int(np.sum(np.abs(z) >= abs(z_obs) - 1e-15))
        c_one += int(np.sum(z >= z_obs - 1e-15))
        done += b

    return {
        "single_est": mu_s,
        "recurrent_est": mu_r,
        "diff_single_minus_recurrent": diff_obs,
        "se": se_obs,
        "ci95_low": float("nan"),
        "ci95_high": float("nan"),
        "stat": z_obs,
        "df": float("nan"),
        "p_two_sided": (1 + c_two) / (1 + n_perm),
        "p_one_sided_single_gt_recur": (1 + c_one) / (1 + n_perm),
        "tau2_reml": float("nan"),
        "kh_scale": float("nan"),
        "q_e": float("nan"),
        "q_e_p": float("nan"),
    }


# ---------------------------------------------------------------------------
# I/O and CLI
# ---------------------------------------------------------------------------

def load_usable(path: Path) -> list[dict[str, str]]:
    rows = []
    with path.open(newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh, delimiter="\t"):
            if row.get("usable_for_meta", "").strip().lower() != "true":
                continue
            status_raw = row.get("STATUS", "").strip()
            if status_raw == "":
                continue
            status = int(float(status_raw))
            if status not in (0, 1):
                continue
            rows.append(row)
    return rows


def _fmt(val: float) -> str:
    if not math.isfinite(val):
        return "NA"
    return f"{val:.10g}"


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--input", type=Path, default=DEFAULT_IN)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--n-perm", type=int, default=200_000)
    ap.add_argument("--seed", type=int, default=2025)
    args = ap.parse_args(argv)

    all_rows = load_usable(args.input)
    dedup_rows = [r for r in all_rows if r["inv_key"] != NESTED_CHR2_COPY]

    out_rows: list[dict[str, str]] = []
    specs = [
        ("all_39", all_rows, "frf_delta"),
        ("all_39", all_rows, "frf_delta_centered"),
        ("dedup_38_no_nested_chr2", dedup_rows, "frf_delta"),
        ("dedup_38_no_nested_chr2", dedup_rows, "frf_delta_centered"),
    ]
    for idx_spec, (subset, rows, col) in enumerate(specs):
        y = np.array([float(r[col]) for r in rows], dtype=float)
        s2 = np.array([float(r["frf_var_delta"]) for r in rows], dtype=float)
        is_single = np.array([int(float(r["STATUS"])) == 0 for r in rows], dtype=bool)
        n_s = int(np.sum(is_single))
        n_r = int(np.sum(~is_single))
        w = 1.0 / s2
        recur_w_frac = float(np.sum(w[~is_single]) / np.sum(w))

        methods = [
            ("reml_knapp_hartung", fit_reml_knha(y, s2, is_single), 0),
            (
                "unweighted_label_permutation",
                unweighted_label_permutation(y, is_single, args.n_perm, args.seed + 10 * idx_spec),
                args.n_perm,
            ),
            (
                "studentized_weighted_permutation",
                studentized_weighted_permutation(y, s2, is_single, args.n_perm, args.seed + 10 * idx_spec + 1),
                args.n_perm,
            ),
        ]
        for method_name, res, n_perm_used in methods:
            out_rows.append(
                {
                    "subset": subset,
                    "outcome": col,
                    "method": method_name,
                    "n_single": str(n_s),
                    "n_recurrent": str(n_r),
                    "recurrent_ivw_weight_share": f"{recur_w_frac:.6f}",
                    "single_est": _fmt(res["single_est"]),
                    "recurrent_est": _fmt(res["recurrent_est"]),
                    "diff_single_minus_recurrent": _fmt(res["diff_single_minus_recurrent"]),
                    "se": _fmt(res["se"]),
                    "ci95_low": _fmt(res["ci95_low"]),
                    "ci95_high": _fmt(res["ci95_high"]),
                    "stat": _fmt(res["stat"]),
                    "df": _fmt(res["df"]),
                    "p_two_sided": _fmt(res["p_two_sided"]),
                    "p_one_sided_single_gt_recur": _fmt(res["p_one_sided_single_gt_recur"]),
                    "tau2_reml": _fmt(res["tau2_reml"]),
                    "kh_scale": _fmt(res["kh_scale"]),
                    "q_e": _fmt(res["q_e"]),
                    "q_e_p": _fmt(res["q_e_p"]),
                    "n_perm": str(n_perm_used),
                }
            )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(out_rows[0]), delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(out_rows)

    print(f"wrote {args.out} ({len(out_rows)} rows)")
    for r in out_rows:
        if r["subset"] == "all_39" or r["method"] == "reml_knapp_hartung":
            print(
                f"  {r['subset']:24s} {r['outcome']:18s} {r['method']:32s} "
                f"diff={float(r['diff_single_minus_recurrent']):+.4f} "
                f"SE={r['se']:>10s} p_2s={float(r['p_two_sided']):.4f} p_1s={float(r['p_one_sided_single_gt_recur']):.4f}"
            )


if __name__ == "__main__":
    main()
