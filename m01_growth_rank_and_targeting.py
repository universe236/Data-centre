"""Module 01: Static versus growth agreement, growth-rank error (Eq. 1) and targeting capture.

Implements Methods section 'Growth-rank error and targeting performance' (Fig. 2,
Supplementary Table 2).

Expected preprocessed input (`subnational_levels_changes.csv`):
    country, unit_id, meter_t0_gwh, meter_t1_gwh, map_t0_gwh, map_t1_gwh,
    [optional] prior_meter_change_gwh
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from config import parse_module_args


def compute_growth_rank_error(df: pd.DataFrame) -> pd.DataFrame:
    """Compute absolute changes and Eq. (1) percentile growth-rank error e_i within each country.

    Eq. (1): e_i = [r(dE_hat_i) - r(dE_i)] / n_c * 100
    where r(.) ranks units from largest increase downward; positive e_i indicates
    that the map under-ranks a jurisdiction's growth relative to the meters.
    """
    out = df.copy()
    out["delta_meter_gwh"] = out["meter_t1_gwh"] - out["meter_t0_gwh"]
    out["delta_map_gwh"] = out["map_t1_gwh"] - out["map_t0_gwh"]

    rank_errs = np.empty(len(out), dtype=float)
    for _, idx in out.groupby("country").groups.items():
        sub = out.loc[idx]
        n_c = len(sub)
        r_meter = sub["delta_meter_gwh"].rank(ascending=False, method="average").to_numpy()
        r_map = sub["delta_map_gwh"].rank(ascending=False, method="average").to_numpy()
        rank_errs[out.index.get_indexer(idx)] = (r_map - r_meter) / n_c * 100.0

    out["growth_rank_error_pct"] = rank_errs
    return out


def capture_curve(
    delta_meter: np.ndarray,
    ranking_score: np.ndarray,
    frac_grid: np.ndarray | None = None,
) -> tuple[np.ndarray, float]:
    """Share of total positive metered increases captured when selecting units by ranking_score."""
    pos_inc = np.maximum(delta_meter, 0.0)
    total_pos = float(pos_inc.sum())
    if total_pos <= 0.0:
        return np.zeros(len(delta_meter)), 0.0

    order = np.argsort(-ranking_score, kind="mergesort")
    cum_capture = np.cumsum(pos_inc[order]) / total_pos
    n = len(delta_meter)
    k10 = max(1, int(np.round(0.10 * n)))
    top10_capture = float(cum_capture[k10 - 1])

    if frac_grid is not None:
        unit_fracs = np.arange(1, n + 1) / n
        curve = np.interp(frac_grid, unit_fracs, cum_capture)
        return curve, top10_capture
    return cum_capture, top10_capture


def run(data_dir: Path, out_dir: Path, seed: int = 42) -> dict[str, Any]:
    _ = seed
    df = pd.read_csv(data_dir / "subnational_levels_changes.csv")
    df = compute_growth_rank_error(df)

    summary_by_country: dict[str, Any] = {}
    for country, g in df.groupby("country"):
        rho_level = float(spearmanr(g["meter_t1_gwh"], g["map_t1_gwh"]).statistic)
        rho_change_abs = float(spearmanr(g["delta_meter_gwh"], g["delta_map_gwh"]).statistic)
        rel_meter = g["delta_meter_gwh"] / np.maximum(g["meter_t0_gwh"], 1e-9)
        rel_map = g["delta_map_gwh"] / np.maximum(g["map_t0_gwh"], 1e-9)
        rho_change_rel = float(spearmanr(rel_meter, rel_map).statistic)

        _, map_top10 = capture_curve(
            g["delta_meter_gwh"].to_numpy(), g["delta_map_gwh"].to_numpy()
        )
        _, oracle_top10 = capture_curve(
            g["delta_meter_gwh"].to_numpy(), g["delta_meter_gwh"].to_numpy()
        )

        entry: dict[str, Any] = {
            "n_units": int(len(g)),
            "spearman_level": rho_level,
            "spearman_change_abs": rho_change_abs,
            "spearman_change_rel": rho_change_rel,
            "top10_capture_map": map_top10,
            "top10_capture_oracle": oracle_top10,
        }
        if "prior_meter_change_gwh" in g.columns and g["prior_meter_change_gwh"].notna().all():
            prior = g["prior_meter_change_gwh"].to_numpy()
            entry["spearman_prior_growth"] = float(
                spearmanr(g["delta_meter_gwh"], prior).statistic
            )
            _, prior_top10 = capture_curve(g["delta_meter_gwh"].to_numpy(), prior)
            entry["top10_capture_prior_growth"] = prior_top10

        summary_by_country[str(country)] = entry

    df.to_csv(out_dir / "m01_unit_growth_rank_errors.csv", index=False)
    results = {"countries": summary_by_country}
    (out_dir / "m01_growth_rank_summary.json").write_text(
        json.dumps(results, indent=2), encoding="utf-8"
    )
    return results


if __name__ == "__main__":
    args = parse_module_args("Module 01: Growth-rank error (Eq. 1) and targeting performance.")
    res = run(args.data_dir, args.out_dir, args.seed)
    print(f"[m01] Processed {len(res['countries'])} countries -> {args.out_dir}")
