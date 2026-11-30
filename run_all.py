"""Master entry point running all six modelling modules in sequence.

Usage:
    # Run on preprocessed study CSVs:
    python run_all.py --data-dir ./data --out-dir ./outputs

    # Smoke-test all six modules on synthetic schema-compliant data:
    python run_all.py --demo --out-dir ./outputs_demo
"""
from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from models import (
    m01_growth_rank_and_targeting,
    m02_dose_response_and_twfe,
    m03_reconciliation_and_counterfactuals,
    m04_satellite_observability_and_thermal,
    m05_siting_validation_and_2035,
    m06_carbon_misallocation_and_equity,
)


def _generate_demo_tables(demo_dir: Path, seed: int = 42) -> None:
    """Create tiny synthetic tables matching the exact input schemas for pipeline smoke-testing."""
    rng = np.random.default_rng(seed)
    demo_dir.mkdir(parents=True, exist_ok=True)
    countries = ["GB", "DK", "SE", "FR", "US"]

    # 1. subnational_levels_changes.csv
    rows1 = []
    for c in countries:
        for i in range(40):
            base = float(rng.lognormal(6.0, 0.8))
            dc_shock = float(rng.exponential(150.0)) if i < 4 else 0.0
            m1 = base * (1.0 + rng.normal(0.02, 0.05)) + dc_shock
            p0 = base * (1.0 + rng.normal(0.0, 0.15))
            p1 = p0 * (1.0 + rng.normal(0.02, 0.08))
            rows1.append(
                {
                    "country": c,
                    "unit_id": f"{c}_{i:03d}",
                    "meter_t0_gwh": base,
                    "meter_t1_gwh": m1,
                    "map_t0_gwh": p0,
                    "map_t1_gwh": p1,
                    "prior_meter_change_gwh": 0.6 * (m1 - base) + rng.normal(0, 30.0),
                }
            )
    pd.DataFrame(rows1).to_csv(demo_dir / "subnational_levels_changes.csv", index=False)

    # 2. dose_response_units.csv
    rows2 = []
    for c in countries:
        for i in range(60):
            share = float(rng.exponential(6.0)) if i < 18 else 0.0
            err = -2.0 + 11.0 * np.log1p(share) + rng.normal(0.0, 12.0)
            rows2.append(
                {
                    "country": c,
                    "unit_id": f"{c}_{i:03d}",
                    "dc_share_pct": share,
                    "rank_err_light_pct": err,
                    "rank_err_pop_pct": err + rng.normal(0.0, 4.0),
                }
            )
    pd.DataFrame(rows2).to_csv(demo_dir / "dose_response_units.csv", index=False)

    # 3. annual_panel_units.csv
    rows3 = []
    for c in countries:
        for i in range(30):
            is_dc = int(i < 3)
            u_fe = rng.normal(0.0, 5.0)
            for yr in range(2016, 2025):
                err = u_fe + is_dc * 1.6 * (yr - 2016) + rng.normal(0.0, 8.0)
                rows3.append(
                    {
                        "country": c,
                        "unit_id": f"{c}_{i:03d}",
                        "year": yr,
                        "is_top_decile_dc": is_dc,
                        "rank_err_light_pct": err,
                    }
                )
    pd.DataFrame(rows3).to_csv(demo_dir / "annual_panel_units.csv", index=False)

    # 4a. paired_places_panel.csv
    rows4a = []
    for p_idx in range(6):
        is_ctrl = int(p_idx >= 5)
        for t in range(1, 6):
            ddc = float(rng.normal(0.0, 10.0)) if is_ctrl else float(80.0 * t + rng.normal(0, 20.0))
            ds = 1.05 * ddc + rng.normal(0.0, 25.0)
            rows4a.append(
                {
                    "place": f"Place_{p_idx}",
                    "country": "GB" if p_idx < 3 else "DK",
                    "year": 2019 + t,
                    "dc_change_gwh": ddc,
                    "missed_change_gwh": ds,
                    "is_control": is_ctrl,
                }
            )
    pd.DataFrame(rows4a).to_csv(demo_dir / "paired_places_panel.csv", index=False)

    # 4b. municipal_counterfactual_panel.csv
    rows4b = []
    for c in ("GB", "DK"):
        for u in range(25):
            is_host = int(u < 2)
            base_e = float(rng.lognormal(6.5, 0.4))
            dc_tot = 400.0 if (is_host and u == 0) else (200.0 if is_host else 0.0)
            for yr in range(2015, 2025):
                shock = dc_tot * max(yr - 2020, 0) / 4.0
                e = base_e * (1.0 + 0.01 * (yr - 2015) + rng.normal(0.0, 0.02)) + shock
                rows4b.append(
                    {
                        "country": c,
                        "unit_id": f"{c}_M{u:02d}",
                        "year": yr,
                        "annual_electricity_gwh": e,
                        "is_host": is_host,
                        "base_year": 2020,
                        "metered_dc_change_gwh": dc_tot,
                    }
                )
    pd.DataFrame(rows4b).to_csv(demo_dir / "municipal_counterfactual_panel.csv", index=False)

    # 5a-c. localities, campuses, thermal
    n_loc = 80
    X_l = rng.normal(size=(n_loc, 5))
    y_l = 5.0 + X_l @ np.array([0.8, 0.5, 0.3, -0.2, 0.1]) + rng.normal(0, 0.35, n_loc)
    df_l = pd.DataFrame(X_l, columns=[f"feat_{j}" for j in range(5)])
    df_l.insert(0, "country", rng.choice(countries, size=n_loc))
    df_l.insert(0, "unit_id", [f"L_{i:03d}" for i in range(n_loc)])
    df_l["log_electricity"] = y_l
    df_l.to_csv(demo_dir / "localities_features.csv", index=False)

    rows_cam, rows_th = [], []
    for cid in range(15):
        size_latent = float(rng.normal(0.0, 1.0))
        area = float(np.exp(-2.2 + 0.4 * size_latent))
        for yr in range(2020, 2024):
            log_e = 5.5 + 0.7 * size_latent + rng.normal(0.0, 0.35)
            rows_cam.append(
                {
                    "campus_id": f"C_{cid:02d}",
                    "year": yr,
                    "log_electricity": log_e,
                    "bldg_vol": size_latent + rng.normal(0, 0.3),
                    "light_rad": rng.normal(0, 1.0),
                    "emb_0": 0.6 * size_latent + rng.normal(0, 0.5),
                    "emb_1": rng.normal(0, 1.0),
                    "therm_ml_night": rng.normal(0, 1.0),
                    "therm_eco_hot": 0.8 + rng.normal(0, 0.37),
                }
            )
            rows_th.append(
                {
                    "campus_id": f"C_{cid:02d}",
                    "year": yr,
                    "electricity_gwh": float(np.exp(log_e)),
                    "footprint_km2": area,
                    "ecostress_hot_k": float(0.84 + 0.15 * size_latent + rng.normal(0, 0.35)),
                }
            )
    pd.DataFrame(rows_cam).to_csv(demo_dir / "campuses_features.csv", index=False)
    pd.DataFrame(rows_th).to_csv(demo_dir / "campus_ecostress_annual.csv", index=False)

    # 6. siting_cells.csv & announced_projects.csv
    n_cells = 180
    lats = rng.uniform(25.0, 58.0, size=n_cells)
    lons = rng.uniform(-110.0, 25.0, size=n_cells)
    pop = rng.lognormal(4.0, 1.5, size=n_cells)
    score = np.log1p(pop) + rng.normal(0, 0.8, size=n_cells)
    pre = (score > np.quantile(score, 0.85)).astype(int)
    post = (score > np.quantile(score, 0.82)).astype(int)
    df_cells = pd.DataFrame(
        {
            "cell_id": [f"G_{i:04d}" for i in range(n_cells)],
            "country": rng.choice(countries, size=n_cells),
            "lat": lats,
            "lon": lons,
            "pop_km2": pop,
            "pop100_km2": pop * rng.uniform(0.5, 2.0, size=n_cells),
            "light": rng.lognormal(1.5, 1.0, size=n_cells),
            "built_frac": rng.uniform(0.0, 0.6, size=n_cells),
            "elev": rng.uniform(0.0, 800.0, size=n_cells),
            "temp": rng.uniform(5.0, 22.0, size=n_cells),
            "has_site_pre2021": pre,
            "has_site_post2020": post,
            "base_2024_gwh": np.where(pre == 1, rng.uniform(200.0, 2000.0, size=n_cells), 0.0),
            "nat_per_capita_mwh": 7.0,
        }
    )
    df_cells.to_csv(demo_dir / "siting_cells.csv", index=False)
    proj_cells = df_cells.sample(20, random_state=seed)
    pd.DataFrame(
        {
            "project_id": [f"P_{i:03d}" for i in range(len(proj_cells))],
            "cell_id": proj_cells["cell_id"].to_numpy(),
            "country": proj_cells["country"].to_numpy(),
            "delta_d_gwh": rng.uniform(200.0, 1500.0, size=len(proj_cells)),
            "realisation_prob": rng.uniform(0.3, 0.9, size=len(proj_cells)),
        }
    ).to_csv(demo_dir / "announced_projects.csv", index=False)

    # 7. unit_dc_counterfactual.csv, us_state_egrid.csv, unit_equity_panel.csv
    rows7a = []
    for c in countries:
        ls = rng.dirichlet(np.ones(30))
        ps = rng.dirichlet(np.ones(30))
        dc = np.zeros(30)
        dc[:3] = rng.uniform(500.0, 2000.0, size=3)
        for i in range(30):
            rows7a.append(
                {
                    "country": c,
                    "unit_id": f"{c}_{i:03d}",
                    "dc_actual_gwh": dc[i],
                    "light_share": ls[i],
                    "pop_share": ps[i],
                }
            )
    pd.DataFrame(rows7a).to_csv(demo_dir / "unit_dc_counterfactual.csv", index=False)

    n_st = 49
    st_dc = np.zeros(n_st)
    st_dc[:10] = rng.uniform(5.0, 30.0, size=10)
    st_dc *= 187.0 / st_dc.sum()
    pd.DataFrame(
        {
            "state": [f"S{i:02d}" for i in range(n_st)],
            "actual_dc_twh": st_dc,
            "light_share": rng.dirichlet(np.ones(n_st)),
            "pop_share": rng.dirichlet(np.ones(n_st)),
            "egrid_ef_g_kwh": rng.uniform(160.0, 660.0, size=n_st),
        }
    ).to_csv(demo_dir / "us_state_egrid.csv", index=False)

    rows7c = []
    for c in countries:
        for period in ("2015-2019", "2019-2024"):
            for i in range(30):
                pop_u = float(rng.lognormal(11.0, 0.7))
                m0 = pop_u * rng.uniform(4e-3, 8e-3)
                m1 = m0 * rng.uniform(0.95, 1.10)
                p0 = m0 * rng.uniform(0.85, 1.15)
                p1 = p0 * rng.uniform(0.90, 1.25)
                rows7c.append(
                    {
                        "country": c,
                        "period": period,
                        "unit_id": f"{c}_{i:03d}",
                        "population": pop_u,
                        "meter_t0_gwh": m0,
                        "meter_t1_gwh": m1,
                        "map_t0_gwh": p0,
                        "map_t1_gwh": p1,
                    }
                )
    pd.DataFrame(rows7c).to_csv(demo_dir / "unit_equity_panel.csv", index=False)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run all six modelling modules.")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--out-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--demo",
        action="store_true",
        help="Run a fast synthetic smoke test across all six modules.",
    )
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    if args.demo:
        with tempfile.TemporaryDirectory() as tmp:
            demo_dir = Path(tmp)
            _generate_demo_tables(demo_dir, seed=args.seed)
            summary = {
                "m01": m01_growth_rank_and_targeting.run(demo_dir, args.out_dir, args.seed),
                "m02": m02_dose_response_and_twfe.run(demo_dir, args.out_dir, args.seed),
                "m03": m03_reconciliation_and_counterfactuals.run(demo_dir, args.out_dir, args.seed),
                "m04": m04_satellite_observability_and_thermal.run(
                    demo_dir, args.out_dir, args.seed, n_draws=30, mlp_epochs=40
                ),
                "m05": m05_siting_validation_and_2035.run(
                    demo_dir, args.out_dir, args.seed, n_sims=30, mlp_epochs=15
                ),
                "m06": m06_carbon_misallocation_and_equity.run(demo_dir, args.out_dir, args.seed),
            }
    else:
        summary = {
            "m01": m01_growth_rank_and_targeting.run(args.data_dir, args.out_dir, args.seed),
            "m02": m02_dose_response_and_twfe.run(args.data_dir, args.out_dir, args.seed),
            "m03": m03_reconciliation_and_counterfactuals.run(args.data_dir, args.out_dir, args.seed),
            "m04": m04_satellite_observability_and_thermal.run(args.data_dir, args.out_dir, args.seed),
            "m05": m05_siting_validation_and_2035.run(args.data_dir, args.out_dir, args.seed),
            "m06": m06_carbon_misallocation_and_equity.run(args.data_dir, args.out_dir, args.seed),
        }

    (args.out_dir / "all_modules_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(f"Completed all 6 modelling modules cleanly -> {args.out_dir}")


if __name__ == "__main__":
    main()
