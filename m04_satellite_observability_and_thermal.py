"""Module 04: Satellite predictability, matched sample-size check, variance decomposition & thermal balance.

Implements Methods section 'Satellite predictability, thermal physics and public disclosure audit'
(Fig. 4b-c, Supplementary Fig. 1, Supplementary Methods).

Expected preprocessed inputs:
    1. `localities_features.csv`:
       unit_id, country, log_electricity, feat_* columns
    2. `campuses_features.csv`:
       campus_id, year, log_electricity, bldg_*, light_*, emb_*, therm_ml_*, therm_eco_*
    3. `campus_ecostress_annual.csv`:
       campus_id, year, electricity_gwh, footprint_km2, ecostress_hot_k
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import GroupKFold, KFold
import torch
from torch import nn

from config import parse_module_args


class LocalityMLP(nn.Module):
    """Feed-forward ensemble regressor for ordinary locality log electricity."""

    def __init__(self, d_in: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_in, 64),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(64, 32),
            nn.GELU(),
            nn.Linear(32, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


def fit_locality_mlp(
    Xtr: np.ndarray,
    ytr: np.ndarray,
    Xte: np.ndarray,
    seeds: int = 3,
    epochs: int = 300,
    wd: float = 3e-3,
    base_seed: int = 42,
) -> np.ndarray:
    device = torch.device("cpu")
    mu, sd = Xtr.mean(axis=0), Xtr.std(axis=0) + 1e-6
    ym, ys = float(ytr.mean()), float(ytr.std()) + 1e-6
    xt = torch.tensor((Xtr - mu) / sd, dtype=torch.float32, device=device)
    yt = torch.tensor((ytr - ym) / ys, dtype=torch.float32, device=device)
    xe = torch.tensor((Xte - mu) / sd, dtype=torch.float32, device=device)

    preds = []
    for s in range(seeds):
        torch.manual_seed(base_seed + s)
        model = LocalityMLP(Xtr.shape[1]).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=wd)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
        for _ in range(epochs):
            model.train()
            opt.zero_grad()
            loss = ((model(xt) - yt) ** 2).mean()
            loss.backward()
            opt.step()
            sched.step()
        model.eval()
        with torch.no_grad():
            preds.append(model(xe).cpu().numpy() * ys + ym)
    return np.mean(preds, axis=0)


def r2_score_np(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    denom = float(np.sum((y_true - y_true.mean()) ** 2))
    return float(1.0 - np.sum((y_true - y_pred) ** 2) / max(denom, 1e-12))


def evaluate_localities_and_matched_n(
    df_loc: pd.DataFrame,
    n_match: int = 41,
    n_draws: int = 200,
    mlp_epochs: int = 300,
    seed: int = 42,
) -> dict[str, Any]:
    """5-fold CV for full non-host localities + matched sample-size subsampling (N = n_match)."""
    feat_cols = [c for c in df_loc.columns if c.startswith("feat_")]
    C = pd.get_dummies(df_loc["country"], drop_first=True, dtype=float).to_numpy()
    X = np.column_stack([df_loc[feat_cols].to_numpy(dtype=float), C])
    y = df_loc["log_electricity"].to_numpy(dtype=float)

    kf = KFold(n_splits=5, shuffle=True, random_state=seed)
    oof_ridge = np.zeros(len(y))
    oof_mlp = np.zeros(len(y))
    alphas = np.logspace(-3, 3, 13)
    for tr, te in kf.split(X):
        mu, sd = X[tr].mean(axis=0), X[tr].std(axis=0) + 1e-8
        oof_ridge[te] = RidgeCV(alphas=alphas).fit((X[tr] - mu) / sd, y[tr]).predict((X[te] - mu) / sd)
        oof_mlp[te] = fit_locality_mlp(X[tr], y[tr], X[te], seeds=3, epochs=mlp_epochs, base_seed=seed)

    r2_ridge = r2_score_np(y, oof_ridge)
    r2_mlp = r2_score_np(y, oof_mlp)

    rng = np.random.default_rng(seed)
    n_sub = min(n_match, len(y))
    sub_r2s = []
    for rep in range(n_draws):
        idx = rng.choice(len(y), size=n_sub, replace=False)
        Xs, ys = X[idx], y[idx]
        oof = np.zeros(n_sub)
        kfs = KFold(n_splits=5, shuffle=True, random_state=rep)
        for tr, te in kfs.split(Xs):
            mu, sd = Xs[tr].mean(axis=0), Xs[tr].std(axis=0) + 1e-8
            oof[te] = RidgeCV(alphas=alphas).fit((Xs[tr] - mu) / sd, ys[tr]).predict((Xs[te] - mu) / sd)
        sub_r2s.append(r2_score_np(ys, oof))

    arr = np.asarray(sub_r2s, dtype=float)
    return {
        "n_localities": int(len(y)),
        "r2_full_ridge": r2_ridge,
        "r2_full_mlp": r2_mlp,
        "r2_best": max(r2_ridge, r2_mlp),
        "matched_subsample": {
            "n_sub": int(n_sub),
            "n_draws": int(n_draws),
            "median_r2": float(np.median(arr)),
            "iqr_r2": [float(np.quantile(arr, 0.25)), float(np.quantile(arr, 0.75))],
            "share_gt_033": float((arr > 0.3328).mean()),
        },
    }


def evaluate_campus_ablation_and_variance(df_cam: pd.DataFrame) -> dict[str, Any]:
    """Campus-grouped 5-fold RidgeCV feature ablations + between/within variance decomposition."""
    groups = df_cam["campus_id"].to_numpy()
    y = df_cam["log_electricity"].to_numpy(dtype=float)
    n_splits = min(5, int(df_cam["campus_id"].nunique()))
    gkf = GroupKFold(n_splits=n_splits)
    alphas = np.logspace(-3, 4, 25)

    def _cols(prefixes: tuple[str, ...]) -> list[str]:
        return [c for c in df_cam.columns if any(c.startswith(p) for p in prefixes)]

    ablation_specs = {
        "night_light_only": ("light_",),
        "thermal_only": ("therm_ml_",),
        "building_plus_light": ("bldg_", "light_"),
        "alphaearth_only": ("emb_",),
        "base_bldg_light_alphaearth": ("bldg_", "light_", "emb_"),
        "base_plus_modis_landsat": ("bldg_", "light_", "emb_", "therm_ml_"),
        "base_plus_ecostress": ("bldg_", "light_", "emb_", "therm_eco_"),
    }

    ablation_r2: dict[str, float] = {}
    oof_base = np.zeros(len(y))
    for name, prefixes in ablation_specs.items():
        cols = _cols(prefixes)
        if not cols:
            continue
        X = df_cam[cols].fillna(0.0).to_numpy(dtype=float)
        oof = np.zeros(len(y))
        for tr, te in gkf.split(X, y, groups):
            mu, sd = X[tr].mean(axis=0), X[tr].std(axis=0) + 1e-8
            oof[te] = RidgeCV(alphas=alphas).fit((X[tr] - mu) / sd, y[tr]).predict((X[te] - mu) / sd)
        ablation_r2[name] = r2_score_np(y, oof)
        if name == "base_bldg_light_alphaearth":
            oof_base = oof

    # Orthogonal decomposition of campus log-electricity variance into between vs within campus
    df_tmp = pd.DataFrame({"cid": groups, "y": y, "yhat": oof_base})
    site_means = df_tmp.groupby("cid")[["y", "yhat"]].transform("mean")
    y_between = site_means["y"].to_numpy()
    y_within = y - y_between
    yhat_between = site_means["yhat"].to_numpy()
    yhat_within = oof_base - yhat_between

    tot_ss = float(np.sum((y - y.mean()) ** 2))
    bet_ss = float(np.sum((y_between - y.mean()) ** 2))
    wit_ss = float(np.sum(y_within ** 2))

    return {
        "n_campuses": int(df_cam["campus_id"].nunique()),
        "n_campus_years": int(len(df_cam)),
        "ablation_r2": ablation_r2,
        "variance_decomposition": {
            "between_var_share": bet_ss / max(tot_ss, 1e-12),
            "within_var_share": wit_ss / max(tot_ss, 1e-12),
            "r2_between_pure_satellite": r2_score_np(y_between, yhat_between),
            "r2_within_pure_satellite": r2_score_np(y_within, yhat_within),
        },
    }


def evaluate_thermal_and_energy_balance(df_th: pd.DataFrame) -> dict[str, Any]:
    """ECOSTRESS cross-site, size-adjusted, within-campus rank tests and surface energy balance."""
    # Campus-level medians
    med = df_th.groupby("campus_id").agg(
        elec_gwh=("electricity_gwh", "median"),
        area_km2=("footprint_km2", "median"),
        hot_k=("ecostress_hot_k", "median"),
        n_years=("year", "count"),
    )
    med["power_mw"] = med["elec_gwh"] * 1000.0 / 8760.0
    med["flux_w_m2"] = (med["power_mw"] * 1e6) / (med["area_km2"] * 1e6)

    rho_cross = float(spearmanr(med["hot_k"], med["elec_gwh"]).statistic)
    # Size-adjusted partial Spearman correlation (residualizing ranks on log footprint)
    rx = pd.Series(med["hot_k"]).rank().to_numpy()
    ry = pd.Series(med["elec_gwh"]).rank().to_numpy()
    rz = pd.Series(med["area_km2"]).rank().to_numpy()
    rz_c = rz - rz.mean()
    rx_res = rx - (rx @ rz_c) / max(rz_c @ rz_c, 1e-12) * rz_c
    ry_res = ry - (ry @ rz_c) / max(rz_c @ rz_c, 1e-12) * rz_c
    rho_partial = float(np.corrcoef(rx_res, ry_res)[0, 1])

    # Within-campus annual deviations (multi-year campuses >= 2 years)
    multi = df_th.groupby("campus_id").filter(lambda g: len(g) >= 2).copy()
    multi["d_heat_k"] = multi["ecostress_hot_k"] - multi.groupby("campus_id")["ecostress_hot_k"].transform("mean")
    multi["d_log_elec"] = np.log2(np.maximum(multi["electricity_gwh"], 1e-6)) - multi.groupby("campus_id")[
        "electricity_gwh"
    ].transform(lambda s: np.log2(np.maximum(s, 1e-6)).mean())
    rho_within = float(spearmanr(multi["d_heat_k"], multi["d_log_elec"]).statistic)
    within_sd_k = float(multi["d_heat_k"].std(ddof=1))

    # Non-circular energy balance: infer sensible coupling fraction from observed median dT
    med_power_mw = float(med["power_mw"].median())
    med_area_km2 = float(med["area_km2"].median())
    ratio_of_medians_w_m2 = med_power_mw / max(med_area_km2, 1e-9)
    med_flux_w_m2 = float(med["flux_w_m2"].median())
    obs_dT_k = float(med["hot_k"].median())
    # Sensible flux q_s = h_eff * dT for h_eff in [15, 25] W m^-2 K^-1
    coupling_frac_range = [
        float(15.0 * obs_dT_k / max(med_flux_w_m2, 1e-9)),
        float(25.0 * obs_dT_k / max(ratio_of_medians_w_m2, 1e-9)),
    ]
    expected_yoy_13pct_k = 0.13 * obs_dT_k

    return {
        "n_campuses_thermal": int(len(med)),
        "n_multiyear_rows": int(len(multi)),
        "median_hot_anomaly_K": obs_dT_k,
        "cross_site_rho": rho_cross,
        "size_adjusted_partial_rho": rho_partial,
        "within_campus_rho": rho_within,
        "within_campus_sd_K": within_sd_k,
        "energy_balance": {
            "median_power_MW": med_power_mw,
            "median_area_km2": med_area_km2,
            "ratio_of_medians_W_m2": ratio_of_medians_w_m2,
            "median_campus_flux_W_m2": med_flux_w_m2,
            "implied_sensible_coupling_frac_range": coupling_frac_range,
            "expected_13pct_yoy_dT_K": expected_yoy_13pct_k,
        },
    }


def run(
    data_dir: Path,
    out_dir: Path,
    seed: int = 42,
    n_draws: int = 200,
    mlp_epochs: int = 300,
) -> dict[str, Any]:
    df_loc = pd.read_csv(data_dir / "localities_features.csv")
    df_cam = pd.read_csv(data_dir / "campuses_features.csv")
    df_th = pd.read_csv(data_dir / "campus_ecostress_annual.csv")

    results = {
        "localities_and_matched_n": evaluate_localities_and_matched_n(
            df_loc, n_draws=n_draws, mlp_epochs=mlp_epochs, seed=seed
        ),
        "campuses_ablation_and_variance": evaluate_campus_ablation_and_variance(df_cam),
        "thermal_and_energy_balance": evaluate_thermal_and_energy_balance(df_th),
    }
    (out_dir / "m04_satellite_and_thermal.json").write_text(
        json.dumps(results, indent=2), encoding="utf-8"
    )
    return results


if __name__ == "__main__":
    args = parse_module_args("Module 04: Satellite predictability, matched-N control and thermal balance.")
    res = run(args.data_dir, args.out_dir, args.seed)
    print(f"[m04] Locality R2={res['localities_and_matched_n']['r2_best']:.3f} | Campus base R2={res['campuses_ablation_and_variance']['ablation_r2'].get('base_bldg_light_alphaearth', float('nan')):.3f}")
