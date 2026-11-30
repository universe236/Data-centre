"""Module 02: Continuous dose-response spline (Eq. 2) and two-way fixed-effects panel (Eq. 3).

Implements Methods section 'Facility electricity, continuous dose-response and widening trend'
(Fig. 3, Supplementary Table 1).

Expected preprocessed inputs:
    1. `dose_response_units.csv`:
       country, unit_id, dc_share_pct, rank_err_light_pct, [optional] rank_err_pop_pct
    2. `annual_panel_units.csv`:
       country, unit_id, year, is_top_decile_dc, rank_err_light_pct
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from config import parse_module_args


def ols_hc3(X: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """OLS with HC3 heteroskedasticity-robust variance estimator."""
    XtX_inv = np.linalg.pinv(X.T @ X)
    beta = XtX_inv @ (X.T @ y)
    resid = y - X @ beta
    h = np.einsum("ij,jk,ik->i", X, XtX_inv, X)
    w = (resid / np.maximum(1.0 - h, 1e-6)) ** 2
    cov = XtX_inv @ ((X * w[:, None]).T @ X) @ XtX_inv
    se = np.sqrt(np.maximum(np.diag(cov), 0.0))
    return beta, cov, se


def rcs_basis(x: np.ndarray, knots: np.ndarray) -> np.ndarray:
    """Harrell restricted cubic spline basis (1 linear + k-2 nonlinear columns)."""
    t = np.asarray(knots, dtype=float)
    k = len(t)
    cols = [x]
    denom = (t[-1] - t[0]) ** 2
    for j in range(k - 2):
        term = (
            np.maximum(x - t[j], 0.0) ** 3
            - np.maximum(x - t[-2], 0.0) ** 3 * (t[-1] - t[j]) / (t[-1] - t[-2])
            + np.maximum(x - t[-1], 0.0) ** 3 * (t[-2] - t[j]) / (t[-1] - t[-2])
        ) / denom
        cols.append(term)
    return np.column_stack(cols)


def ols_clustered_cr1(
    X: np.ndarray, y: np.ndarray, clusters: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """OLS with CR1 cluster-robust covariance clustered by administrative unit."""
    n, k = X.shape
    XtX_inv = np.linalg.pinv(X.T @ X)
    beta = XtX_inv @ (X.T @ y)
    resid = y - X @ beta
    uniq = np.unique(clusters)
    G = len(uniq)
    meat = np.zeros((k, k), dtype=float)
    for g in uniq:
        m = clusters == g
        s = X[m].T @ resid[m]
        meat += np.outer(s, s)
    dof_corr = (G / max(G - 1.0, 1.0)) * ((n - 1.0) / max(n - k, 1.0))
    cov = dof_corr * (XtX_inv @ meat @ XtX_inv)
    se = np.sqrt(np.maximum(np.diag(cov), 0.0))
    return beta, cov, se, G


def fwl_demean_twfe(
    df_panel: pd.DataFrame,
    y_col: str,
    x_cols: list[str],
    unit_col: str = "unit_key",
    cy_col: str = "country_year",
    tol: float = 1e-11,
    max_iter: int = 200,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact alternating projections (Frisch-Waugh-Lovell) absorbing unit FE and country-by-year FE."""
    vars_all = [y_col] + list(x_cols)
    M = df_panel[vars_all].to_numpy(dtype=float).copy()
    u_codes = pd.Categorical(df_panel[unit_col]).codes
    cy_codes = pd.Categorical(df_panel[cy_col]).codes
    n_u, n_cy = int(u_codes.max()) + 1, int(cy_codes.max()) + 1
    u_cnt = np.bincount(u_codes, minlength=n_u).astype(float)
    cy_cnt = np.bincount(cy_codes, minlength=n_cy).astype(float)

    for _ in range(max_iter):
        prev = M.copy()
        for j in range(M.shape[1]):
            M[:, j] -= (np.bincount(u_codes, weights=M[:, j], minlength=n_u) / u_cnt)[u_codes]
        for j in range(M.shape[1]):
            M[:, j] -= (np.bincount(cy_codes, weights=M[:, j], minlength=n_cy) / cy_cnt)[cy_codes]
        if np.max(np.abs(M - prev)) < tol:
            break
    return M[:, 0], M[:, 1:]


def fit_rcs_dose_response(
    df: pd.DataFrame,
    y_col: str = "rank_err_light_pct",
    share_col: str = "dc_share_pct",
    eval_shares: tuple[float, ...] = (0.0, 5.0, 10.0, 15.0, 40.0),
) -> dict[str, Any]:
    """Estimate Eq. (2): e_i = alpha_{c(i)} + f_RCS(log(1 + s_i)) + eps_i with HC3 SE and Wald test."""
    x = np.log1p(np.maximum(df[share_col].to_numpy(dtype=float), 0.0))
    y = df[y_col].to_numpy(dtype=float)

    pos_x = x[x > 0]
    knots = np.array([0.0, float(np.median(pos_x)), float(np.quantile(pos_x, 0.90))])
    S = rcs_basis(x, knots)
    C = pd.get_dummies(df["country"], drop_first=True, dtype=float).to_numpy()
    X = np.column_stack([np.ones(len(df)), S, C])

    beta, cov, _ = ols_hc3(X, y)
    # Joint Wald chi-square test on the 2 spline basis coefficients (indices 1..2)
    b_s = beta[1 : 1 + S.shape[1]]
    V_s = cov[1 : 1 + S.shape[1], 1 : 1 + S.shape[1]]
    wald_chi2 = float(b_s.T @ np.linalg.pinv(V_s) @ b_s)
    wald_p = float(stats.chi2.sf(wald_chi2, df=S.shape[1]))

    # Country-weighted average marginal predictions at anchor shares
    c_mean = C.mean(axis=0)
    x_eval = np.log1p(np.asarray(eval_shares, dtype=float))
    S_eval = rcs_basis(x_eval, knots)
    X_eval = np.column_stack([np.ones(len(eval_shares)), S_eval, np.tile(c_mean, (len(eval_shares), 1))])
    pred = X_eval @ beta
    se_pred = np.sqrt(np.maximum(np.einsum("ij,jk,ik->i", X_eval, cov, X_eval), 0.0))

    anchors = [
        {
            "share_pct": float(s),
            "pred_rank_error": float(p),
            "se_hc3": float(se),
            "ci95": [float(p - 1.96 * se), float(p + 1.96 * se)],
        }
        for s, p, se in zip(eval_shares, pred, se_pred)
    ]
    return {
        "n_units": int(len(df)),
        "knots_log1p": knots.tolist(),
        "wald_chi2": wald_chi2,
        "wald_p": wald_p,
        "anchors": anchors,
    }


def fit_twfe_widening(
    panel: pd.DataFrame,
    y_col: str = "rank_err_light_pct",
    treat_col: str = "is_top_decile_dc",
    post_split_year: int = 2021,
) -> dict[str, Any]:
    """Estimate Eq. (3): e_{i,t} = alpha_i + lambda_{c(i),t} + beta*(DC_i * t) + eps_{i,t}."""
    df = panel.copy()
    df["unit_key"] = df["country"].astype(str) + "::" + df["unit_id"].astype(str)
    df["country_year"] = df["country"].astype(str) + "::" + df["year"].astype(str)
    dc = df[treat_col].astype(float)
    df["dc_x_year"] = dc * (df["year"].astype(float) - float(df["year"].min()))
    df["dc_x_post"] = dc * (df["year"] >= post_split_year).astype(float)

    clusters = df["unit_key"].to_numpy()

    # 1. Linear annual widening trend
    yt, Xt = fwl_demean_twfe(df, y_col, ["dc_x_year"])
    bt, _, set_, G = ols_clustered_cr1(Xt, yt, clusters)
    t_stat = float(bt[0] / set_[0])
    p_trend = float(2.0 * stats.t.sf(abs(t_stat), df=max(G - 1, 1)))
    t_crit = float(stats.t.ppf(0.975, df=max(G - 1, 1)))

    # 2. Step jump (2016-2020 vs 2021-2024)
    yj, Xj = fwl_demean_twfe(df, y_col, ["dc_x_post"])
    bj, _, sej, _ = ols_clustered_cr1(Xj, yj, clusters)
    j_stat = float(bj[0] / sej[0])
    p_jump = float(2.0 * stats.t.sf(abs(j_stat), df=max(G - 1, 1)))

    return {
        "n_obs": int(len(df)),
        "n_units": int(G),
        "n_treated_units": int(df.loc[dc > 0.5, "unit_key"].nunique()),
        "twfe_trend": {
            "beta_per_year": float(bt[0]),
            "se_clustered": float(set_[0]),
            "ci95": [float(bt[0] - t_crit * set_[0]), float(bt[0] + t_crit * set_[0])],
            "p_two_sided": p_trend,
        },
        "twfe_post_jump": {
            "delta_pct_points": float(bj[0]),
            "se_clustered": float(sej[0]),
            "ci95": [float(bj[0] - t_crit * sej[0]), float(bj[0] + t_crit * sej[0])],
            "p_two_sided": p_jump,
        },
    }


def run(data_dir: Path, out_dir: Path, seed: int = 42) -> dict[str, Any]:
    _ = seed
    df_rcs = pd.read_csv(data_dir / "dose_response_units.csv")
    df_panel = pd.read_csv(data_dir / "annual_panel_units.csv")
    results = {
        "eq2_rcs_dose_response": fit_rcs_dose_response(df_rcs),
        "eq3_twfe_widening": fit_twfe_widening(df_panel),
    }
    (out_dir / "m02_dose_response_and_twfe.json").write_text(
        json.dumps(results, indent=2), encoding="utf-8"
    )
    return results


if __name__ == "__main__":
    args = parse_module_args("Module 02: Continuous RCS dose-response (Eq. 2) and TWFE panel (Eq. 3).")
    res = run(args.data_dir, args.out_dir, args.seed)
    print(f"[m02] RCS Wald p={res['eq2_rcs_dose_response']['wald_p']:.4g} | TWFE beta={res['eq3_twfe_widening']['twfe_trend']['beta_per_year']:.3f}")
