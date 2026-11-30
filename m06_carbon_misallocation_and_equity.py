"""Module 06: Pure data-centre proxy misallocation, US eGRID CO2 decomposition (Eq. 6) and Gini equity.

Implements Methods section 'Counterfactual spatial carbon misallocation and equity distortion'
(Fig. 6a-b, Supplementary Fig. 2b).

Expected preprocessed inputs:
    1. `unit_dc_counterfactual.csv`:
       country, unit_id, dc_actual_gwh, light_share, pop_share
    2. `us_state_egrid.csv`:
       state, actual_dc_twh, light_share, pop_share, egrid_ef_g_kwh
    3. `unit_equity_panel.csv`:
       country, period, unit_id, population, meter_t0_gwh, meter_t1_gwh, map_t0_gwh, map_t1_gwh
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from config import parse_module_args


def compute_proxy_misallocation(df_dc: pd.DataFrame) -> dict[str, Any]:
    """Misplaced share = 0.5 * sum_i |D_i - D_hat_i| / sum_i D_i across five countries."""
    out: dict[str, Any] = {}
    for country, g in df_dc.groupby("country"):
        D = g["dc_actual_gwh"].to_numpy(dtype=float)
        tot = float(D.sum())
        ls = g["light_share"].to_numpy(dtype=float)
        ps = g["pop_share"].to_numpy(dtype=float)
        D_light = tot * (ls / max(float(ls.sum()), 1e-12))
        D_pop = tot * (ps / max(float(ps.sum()), 1e-12))

        mis_light_gwh = 0.5 * float(np.abs(D - D_light).sum())
        mis_pop_gwh = 0.5 * float(np.abs(D - D_pop).sum())
        out[str(country)] = {
            "n_units": int(len(g)),
            "total_dc_twh": tot / 1000.0,
            "light_misplaced_pct": 100.0 * mis_light_gwh / max(tot, 1e-12),
            "light_misplaced_twh": mis_light_gwh / 1000.0,
            "pop_misplaced_pct": 100.0 * mis_pop_gwh / max(tot, 1e-12),
            "pop_misplaced_twh": mis_pop_gwh / 1000.0,
        }
    return out


def compute_us_carbon_decomposition(df_us: pd.DataFrame) -> dict[str, Any]:
    """Exact Eq. (6) identity separating removed host-state CO2, phantom added CO2 and net national bias.

    Eq. (6): dC^agg = sum_s (D_hat_s - D_s) * EF_s
                    = sum_{D_s < D_hat_s} (D_hat_s - D_s) * EF_s
                    - sum_{D_s > D_hat_s} (D_s - D_hat_s) * EF_s
    Units: TWh * (g CO2 / kWh) / 1000 = Mt CO2.
    """
    D = df_us["actual_dc_twh"].to_numpy(dtype=float)
    ef = df_us["egrid_ef_g_kwh"].to_numpy(dtype=float)
    tot_twh = float(D.sum())
    actual_mt = float((D * ef).sum() / 1000.0)
    actual_ef = float((D * ef).sum() / max(tot_twh, 1e-12))

    allocations: dict[str, Any] = {
        "actual_locations": {
            "total_co2_mt": actual_mt,
            "weighted_ef_g_kwh": actual_ef,
        }
    }
    for label, col in (("night_light", "light_share"), ("population", "pop_share")):
        sh = df_us[col].to_numpy(dtype=float)
        D_hat = tot_twh * (sh / max(float(sh.sum()), 1e-12))
        diff = D_hat - D
        phantom_added_mt = float((np.maximum(diff, 0.0) * ef).sum() / 1000.0)
        host_removed_mt = float((np.maximum(-diff, 0.0) * ef).sum() / 1000.0)
        net_mt = phantom_added_mt - host_removed_mt
        proxy_mt = actual_mt + net_mt
        allocations[label] = {
            "total_co2_mt": proxy_mt,
            "weighted_ef_g_kwh": float((D_hat * ef).sum() / max(tot_twh, 1e-12)),
            "host_states_removed_mt": host_removed_mt,
            "other_states_phantom_added_mt": phantom_added_mt,
            "net_distortion_mt": net_mt,
            "net_distortion_pct": 100.0 * net_mt / max(actual_mt, 1e-12),
            "cross_state_twh": 0.5 * float(np.abs(diff).sum()),
        }
    return allocations


def population_weighted_gini(values: np.ndarray, weights: np.ndarray) -> float:
    """Population-weighted Gini coefficient of local per-capita electricity use."""
    m = (weights > 0) & np.isfinite(values) & np.isfinite(weights)
    v = np.maximum(values[m], 0.0)
    w = weights[m]
    if len(v) < 2 or float((v * w).sum()) <= 0.0:
        return 0.0
    order = np.argsort(v)
    v, w = v[order], w[order]
    cum_w = np.cumsum(w) / float(w.sum())
    cum_vw = np.cumsum(v * w) / float((v * w).sum())
    cum_w = np.r_[0.0, cum_w]
    cum_vw = np.r_[0.0, cum_vw]
    area = float(np.trapezoid(cum_vw, cum_w) if hasattr(np, "trapezoid") else np.trapz(cum_vw, cum_w))
    return float(1.0 - 2.0 * area)


def compute_equity_gini_shifts(df_eq: pd.DataFrame) -> dict[str, Any]:
    """Compare mapped versus metered change in population-weighted Gini across country-periods."""
    rows = []
    for (country, period), g in df_eq.groupby(["country", "period"]):
        pop = g["population"].to_numpy(dtype=float)
        g_m0 = population_weighted_gini(g["meter_t0_gwh"].to_numpy() / np.maximum(pop, 1.0), pop)
        g_m1 = population_weighted_gini(g["meter_t1_gwh"].to_numpy() / np.maximum(pop, 1.0), pop)
        g_p0 = population_weighted_gini(g["map_t0_gwh"].to_numpy() / np.maximum(pop, 1.0), pop)
        g_p1 = population_weighted_gini(g["map_t1_gwh"].to_numpy() / np.maximum(pop, 1.0), pop)
        d_m, d_p = g_m1 - g_m0, g_p1 - g_p0
        rows.append(
            {
                "country": str(country),
                "period": str(period),
                "delta_gini_meter": d_m,
                "delta_gini_map": d_p,
                "map_overstates_rise": bool(d_p > d_m),
            }
        )
    return {
        "n_comparisons": len(rows),
        "n_overstated": int(sum(r["map_overstates_rise"] for r in rows)),
        "comparisons": rows,
    }


def run(data_dir: Path, out_dir: Path, seed: int = 42) -> dict[str, Any]:
    _ = seed
    df_dc = pd.read_csv(data_dir / "unit_dc_counterfactual.csv")
    df_us = pd.read_csv(data_dir / "us_state_egrid.csv")
    df_eq = pd.read_csv(data_dir / "unit_equity_panel.csv")

    results = {
        "five_country_misallocation": compute_proxy_misallocation(df_dc),
        "eq6_us_carbon_decomposition": compute_us_carbon_decomposition(df_us),
        "gini_equity_distortion": compute_equity_gini_shifts(df_eq),
    }
    (out_dir / "m06_carbon_and_equity.json").write_text(
        json.dumps(results, indent=2), encoding="utf-8"
    )
    return results


if __name__ == "__main__":
    args = parse_module_args("Module 06: Proxy misallocation, US eGRID CO2 decomposition (Eq. 6) and Gini.")
    res = run(args.data_dir, args.out_dir, args.seed)
    nl = res["eq6_us_carbon_decomposition"]["night_light"]
    print(f"[m06] US night-light net bias={nl['net_distortion_pct']:+.2f}% | Gini overstated={res['gini_equity_distortion']['n_overstated']}/{res['gini_equity_distortion']['n_comparisons']}")
