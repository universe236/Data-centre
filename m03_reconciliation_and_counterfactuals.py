"""Module 03: Paired reconciliation (Eq. 4), REML random-slope pooling and municipal counterfactuals.

Implements Methods section 'Paired attribution, mixed-effects pooling and municipal counterfactuals'
(Fig. 4a, Extended Data Fig. 1a-c, Supplementary Fig. 2a).

Note on Eq. (4): Because metered facility load is part of whole-area consumption
(E_{p,t} = O_{p,t} + D_{p,t}), a slope near gamma = 1 serves as an accounting-closure check
testing whether independent facility records reconcile with official area totals and whether
non-data-centre demand evolved broadly as expected.

Expected preprocessed inputs:
    1. `paired_places_panel.csv`:
       place, country, year, dc_change_gwh, missed_change_gwh, is_control
    2. `municipal_counterfactual_panel.csv`:
       country, unit_id, year, annual_electricity_gwh, is_host, base_year, metered_dc_change_gwh
"""
from __future__ import annotations

import itertools
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import optimize, stats

from config import parse_module_args


def fit_reconciliation_models(
    df: pd.DataFrame, n_boot: int = 2000, seed: int = 42
) -> dict[str, Any]:
    """Fit pooled through-origin OLS (with place bootstrap & CR1 CI), LOO and exact REML Eq. (4)."""
    rng = np.random.default_rng(seed)
    x_all = df["dc_change_gwh"].to_numpy(dtype=float)
    y_all = df["missed_change_gwh"].to_numpy(dtype=float)
    places = df["place"].to_numpy()
    uniq_places = sorted(df["place"].unique().tolist())

    # 1. Pooled through-origin OLS + R^2
    slope_ols = float((x_all @ y_all) / (x_all @ x_all))
    yhat = slope_ols * x_all
    r2_ols = float(1.0 - np.sum((y_all - yhat) ** 2) / np.sum((y_all - y_all.mean()) ** 2))

    # Unit-clustered SE (CR1)
    resid = y_all - yhat
    sxx = float(x_all @ x_all)
    G = len(uniq_places)
    meat = sum(float((x_all[places == p] @ resid[places == p]) ** 2) for p in uniq_places)
    se_cr1 = float(np.sqrt((G / max(G - 1.0, 1.0)) * meat / (sxx ** 2)))
    t95 = float(stats.t.ppf(0.975, df=max(G - 1, 1)))

    # Place-level block bootstrap (90% interval)
    boot_slopes = []
    groups = {p: (x_all[places == p], y_all[places == p]) for p in uniq_places}
    for _ in range(n_boot):
        draw = rng.choice(uniq_places, size=G, replace=True)
        xb = np.concatenate([groups[p][0] for p in draw])
        yb = np.concatenate([groups[p][1] for p in draw])
        if xb @ xb > 0:
            boot_slopes.append(float((xb @ yb) / (xb @ xb)))
    boot_ci90 = [float(np.quantile(boot_slopes, 0.05)), float(np.quantile(boot_slopes, 0.95))]

    # Leave-one-place-out range
    loo_slopes = {}
    for p in uniq_places:
        m = places != p
        loo_slopes[p] = float((x_all[m] @ y_all[m]) / (x_all[m] @ x_all[m]))

    # 2. Exact REML random-slope mixed-effects model (Eq. 4):
    #    S_{p,t} - S_{p,b} = (gamma + u_p)(D_{p,t} - D_{p,b}) + eps_{p,t},  u_p ~ N(0, tau^2)
    def _reml_eval(log_sig2: float, log_tau2: float) -> tuple[float, float, float]:
        sig2 = float(np.exp(log_sig2))
        tau2 = float(np.exp(log_tau2))
        xVx = 0.0
        xVy = 0.0
        logdetV = 0.0
        for p in uniq_places:
            xp, yp = groups[p]
            n_p = len(xp)
            sxx_p = float(xp @ xp)
            denom = sig2 + tau2 * sxx_p
            xVx += sxx_p / denom
            xVy += float(xp @ yp) / denom
            logdetV += (n_p - 1) * np.log(sig2) + np.log(denom)
        gamma = xVy / xVx
        rVr = 0.0
        for p in uniq_places:
            xp, yp = groups[p]
            rp = yp - gamma * xp
            sxx_p = float(xp @ xp)
            xr = float(xp @ rp)
            denom = sig2 + tau2 * sxx_p
            rVr += float(rp @ rp) / sig2 - (tau2 / (sig2 * denom)) * (xr ** 2)
        nll = 0.5 * (logdetV + np.log(xVx) + rVr)
        se_gamma = float(np.sqrt(1.0 / xVx))
        return float(nll), float(gamma), se_gamma

    best_val, best_par = 1e99, [6.0, -2.0]
    for ls in np.linspace(2.0, 10.0, 9):
        for lt in np.linspace(-10.0, 2.0, 9):
            val, _, _ = _reml_eval(ls, lt)
            if val < best_val:
                best_val, best_par = val, [ls, lt]
    opt = optimize.minimize(
        lambda par: _reml_eval(par[0], par[1])[0],
        best_par,
        method="L-BFGS-B",
        bounds=[(-6.0, 16.0), (-24.0, 10.0)],
    )
    _, gamma_reml, se_reml = _reml_eval(opt.x[0], opt.x[1])
    tau_hat = float(np.exp(0.5 * opt.x[1]))

    # 3. Exhaustive permutation check (when G <= 8, else Monte Carlo permutations)
    perm_r2: list[float] = []
    place_x = [groups[p][0] for p in uniq_places]
    place_y = [groups[p][1] for p in uniq_places]
    if G <= 8:
        # Pairwise permutations across places (truncated to matching length per pair)
        for perm in itertools.permutations(range(G)):
            xp_l, yp_l = [], []
            for i_p, j_p in enumerate(perm):
                L = min(len(place_x[j_p]), len(place_y[i_p]))
                xp_l.append(place_x[j_p][:L])
                yp_l.append(place_y[i_p][:L])
            xp_a = np.concatenate(xp_l)
            yp_a = np.concatenate(yp_l)
            if xp_a @ xp_a > 0:
                b = float((xp_a @ yp_a) / (xp_a @ xp_a))
                r2 = float(1.0 - np.sum((yp_a - b * xp_a) ** 2) / np.sum((yp_a - yp_a.mean()) ** 2))
                perm_r2.append(r2)
    else:
        for _ in range(2000):
            perm = rng.permutation(G)
            xp_l, yp_l = [], []
            for i_p, j_p in enumerate(perm):
                L = min(len(place_x[j_p]), len(place_y[i_p]))
                xp_l.append(place_x[j_p][:L])
                yp_l.append(place_y[i_p][:L])
            xp_a, yp_a = np.concatenate(xp_l), np.concatenate(yp_l)
            b = float((xp_a @ yp_a) / (xp_a @ xp_a))
            perm_r2.append(float(1.0 - np.sum((yp_a - b * xp_a) ** 2) / np.sum((yp_a - yp_a.mean()) ** 2)))

    perm_rank = int(1 + sum(r > r2_ols + 1e-12 for r in perm_r2))
    return {
        "n_place_years": int(len(df)),
        "n_places": int(G),
        "pooled_ols": {
            "slope": slope_ols,
            "r2": r2_ols,
            "ci90_place_bootstrap": boot_ci90,
            "ci95_clustered": [slope_ols - t95 * se_cr1, slope_ols + t95 * se_cr1],
            "loo_range": [float(min(loo_slopes.values())), float(max(loo_slopes.values()))],
        },
        "reml_random_slope": {
            "gamma": gamma_reml,
            "se": se_reml,
            "ci95": [gamma_reml - t95 * se_reml, gamma_reml + t95 * se_reml],
            "tau": tau_hat,
        },
        "permutation_check": {
            "n_permutations": int(len(perm_r2)),
            "observed_r2_rank": perm_rank,
        },
    }


def fit_anchored_twfe_counterfactuals(df_muni: pd.DataFrame) -> dict[str, Any]:
    """Anchored log-TWFE counterfactuals using strictly non-data-centre municipal donors."""
    host_results = []
    pooled_placebo_gaps: list[float] = []

    for country, dfc in df_muni.groupby("country"):
        piv = dfc.pivot(index="unit_id", columns="year", values="annual_electricity_gwh").dropna()
        years = np.asarray(piv.columns, dtype=int)
        meta = dfc.drop_duplicates("unit_id").set_index("unit_id")
        donors = [u for u in piv.index if not bool(meta.loc[u, "is_host"])]
        hosts = [u for u in piv.index if bool(meta.loc[u, "is_host"])]
        if len(donors) < 5 or not hosts:
            continue

        Y_don = np.log(np.maximum(piv.loc[donors].to_numpy(dtype=float), 1e-6))
        donor_time_means = Y_don.mean(axis=0)

        for h in hosts:
            base_yr = int(meta.loc[h, "base_year"])
            b_idx = int(np.where(years == base_yr)[0][0])
            y_h = np.log(np.maximum(piv.loc[h].to_numpy(dtype=float), 1e-6))

            # Anchored log-TWFE counterfactual: exact anchor at base_yr, donor log-time trend thereafter
            cf_log = y_h[b_idx] + (donor_time_means - donor_time_means[b_idx])
            cf_gwh = np.exp(cf_log)
            act_gwh = piv.loc[h].to_numpy(dtype=float)

            end_gap_gwh = float(act_gwh[-1] - cf_gwh[-1])
            end_gap_log = float(y_h[-1] - cf_log[-1])

            # In-space donor placebos (leave-one-donor-out)
            placebo_log = []
            placebo_gwh = []
            for j in range(len(donors)):
                others = np.delete(Y_don, j, axis=0).mean(axis=0)
                cf_j_log = Y_don[j, b_idx] + (others - others[b_idx])
                placebo_log.append(float(Y_don[j, -1] - cf_j_log[-1]))
                placebo_gwh.append(float(np.exp(Y_don[j, -1]) - np.exp(cf_j_log[-1])))
            pooled_placebo_gaps.extend(placebo_gwh)

            p_inspace_log = float(
                (1 + sum(abs(g) >= abs(end_gap_log) for g in placebo_log)) / (len(placebo_log) + 1)
            )
            host_results.append(
                {
                    "country": str(country),
                    "unit_id": str(h),
                    "base_year": base_yr,
                    "n_donors": int(len(donors)),
                    "metered_dc_change_gwh": float(meta.loc[h, "metered_dc_change_gwh"]),
                    "counterfactual_gap_gwh": end_gap_gwh,
                    "in_space_placebo_p_log": p_inspace_log,
                }
            )

    out: dict[str, Any] = {"hosts": host_results}
    if host_results:
        dx = np.array([r["metered_dc_change_gwh"] for r in host_results], dtype=float)
        dy = np.array([r["counterfactual_gap_gwh"] for r in host_results], dtype=float)
        if dx @ dx > 0:
            slope = float((dx @ dy) / (dx @ dx))
            r2 = float(1.0 - np.sum((dy - slope * dx) ** 2) / max(np.sum((dy - dy.mean()) ** 2), 1e-9))
            out["pooled_hosts_slope"] = slope
            out["pooled_hosts_r2"] = r2
    if pooled_placebo_gaps:
        out["pooled_placebo_p05_p95_gwh"] = [
            float(np.quantile(pooled_placebo_gaps, 0.05)),
            float(np.quantile(pooled_placebo_gaps, 0.95)),
        ]
    return out


def run(data_dir: Path, out_dir: Path, seed: int = 42) -> dict[str, Any]:
    df_paired = pd.read_csv(data_dir / "paired_places_panel.csv")
    df_muni = pd.read_csv(data_dir / "municipal_counterfactual_panel.csv")
    results = {
        "eq4_paired_reconciliation": fit_reconciliation_models(df_paired, seed=seed),
        "anchored_twfe_counterfactuals": fit_anchored_twfe_counterfactuals(df_muni),
    }
    (out_dir / "m03_reconciliation_and_counterfactuals.json").write_text(
        json.dumps(results, indent=2), encoding="utf-8"
    )
    return results


if __name__ == "__main__":
    args = parse_module_args("Module 03: Paired reconciliation (Eq. 4) and municipal counterfactuals.")
    res = run(args.data_dir, args.out_dir, args.seed)
    print(f"[m03] OLS slope={res['eq4_paired_reconciliation']['pooled_ols']['slope']:.3f} | REML gamma={res['eq4_paired_reconciliation']['reml_random_slope']['gamma']:.3f}")
