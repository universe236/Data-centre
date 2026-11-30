"""Module 05: Spatial/temporal siting validation and 2035 Monte Carlo cluster scenarios (Eq. 5).

Implements Methods section 'Siting validation and 2035 spatial scenarios' (Fig. 5,
Extended Data Fig. 1d).

Expected preprocessed inputs:
    1. `siting_cells.csv`:
       cell_id, country, lat, lon, pop_km2, pop100_km2, light, built_frac, elev, temp,
       has_site_pre2021, has_site_post2020, base_2024_gwh, nat_per_capita_mwh
    2. `announced_projects.csv`:
       project_id, cell_id, country, delta_d_gwh, realisation_prob
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.neighbors import BallTree
from sklearn.preprocessing import StandardScaler
import torch
from torch import nn

from config import parse_module_args

EARTH_RADIUS_KM = 6371.0


class SitingMLP(nn.Module):
    """Deep neural network siting probability classifier."""

    def __init__(self, d_in: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_in, 128),
            nn.GELU(),
            nn.Dropout(0.20),
            nn.Linear(128, 64),
            nn.GELU(),
            nn.Linear(64, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


def compute_agglomeration_features(
    df_query: pd.DataFrame, df_ref_sites: pd.DataFrame
) -> np.ndarray:
    """Leak-free haversine agglomeration features computed strictly from training-fold sites."""
    if len(df_ref_sites) == 0:
        return np.zeros((len(df_query), 3), dtype=float)
    ref_rad = np.radians(df_ref_sites[["lat", "lon"]].to_numpy(dtype=float))
    q_rad = np.radians(df_query[["lat", "lon"]].to_numpy(dtype=float))
    tree = BallTree(ref_rad, metric="haversine")

    n50 = tree.query_radius(q_rad, 50.0 / EARTH_RADIUS_KM, count_only=True).astype(float)
    n200 = tree.query_radius(q_rad, 200.0 / EARTH_RADIUS_KM, count_only=True).astype(float)
    k_q = min(2, len(df_ref_sites))
    dist, _ = tree.query(q_rad, k=k_q)

    self_mask = df_query["cell_id"].isin(set(df_ref_sites["cell_id"])).to_numpy()
    n50 = np.maximum(n50 - self_mask, 0.0)
    n200 = np.maximum(n200 - self_mask, 0.0)
    if k_q == 2:
        nearest_km = np.where(self_mask, dist[:, 1], dist[:, 0]) * EARTH_RADIUS_KM
    else:
        nearest_km = dist[:, 0] * EARTH_RADIUS_KM
    return np.column_stack([np.log1p(n50), np.log1p(n200), np.log1p(nearest_km)])


def base_cell_features(df: pd.DataFrame) -> np.ndarray:
    return np.column_stack(
        [
            np.log1p(np.maximum(df["pop_km2"].to_numpy(dtype=float), 0.0)),
            np.log1p(np.maximum(df["pop100_km2"].to_numpy(dtype=float), 0.0)),
            np.log1p(np.maximum(df["light"].to_numpy(dtype=float), 0.0)),
            df["built_frac"].to_numpy(dtype=float),
            df["elev"].to_numpy(dtype=float) / 1000.0,
            df["temp"].to_numpy(dtype=float) / 10.0,
        ]
    )


def fit_predict_classifier(
    kind: str,
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_te: np.ndarray,
    seeds: int = 3,
    epochs: int = 50,
    base_seed: int = 42,
) -> np.ndarray:
    if kind == "logistic":
        sc = StandardScaler().fit(X_tr)
        clf = LogisticRegression(max_iter=2000, C=0.5, class_weight="balanced")
        clf.fit(sc.transform(X_tr), y_tr)
        return clf.predict_proba(sc.transform(X_te))[:, 1]

    if kind == "gbm":
        clf = HistGradientBoostingClassifier(
            max_iter=300, learning_rate=0.05, class_weight="balanced", random_state=base_seed
        )
        clf.fit(X_tr, y_tr)
        return clf.predict_proba(X_te)[:, 1]

    sc = StandardScaler().fit(X_tr)
    xt = torch.tensor(sc.transform(X_tr), dtype=torch.float32)
    yt = torch.tensor(y_tr.astype(float), dtype=torch.float32)
    xe = torch.tensor(sc.transform(X_te), dtype=torch.float32)
    pos_w = torch.tensor((len(y_tr) - y_tr.sum()) / max(float(y_tr.sum()), 1.0), dtype=torch.float32)

    preds = []
    for s in range(seeds):
        torch.manual_seed(base_seed + s)
        net = SitingMLP(X_tr.shape[1])
        opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-3)
        loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_w)
        for _ in range(epochs):
            perm = torch.randperm(len(yt))
            for i in range(0, len(yt), 512):
                b = perm[i : i + 512]
                net.train()
                opt.zero_grad()
                loss_fn(net(xt[b]), yt[b]).backward()
                opt.step()
        net.eval()
        with torch.no_grad():
            preds.append(torch.sigmoid(net(xe)).numpy())
    return np.mean(preds, axis=0)


def eval_siting_metrics(
    y_true: np.ndarray, p_pred: np.ndarray, far50_mask: np.ndarray | None = None
) -> dict[str, float]:
    auc = float(roc_auc_score(y_true, p_pred))
    thr5 = float(np.quantile(p_pred[y_true == 0], 0.95))
    cap5 = float((p_pred[y_true == 1] >= thr5).mean())
    out = {"auc": auc, "top5_capture": cap5}
    if far50_mask is not None and (far50_mask & (y_true == 1)).sum() > 2:
        m = (y_true == 0) | (far50_mask & (y_true == 1))
        out["auc_beyond_50km"] = float(roc_auc_score(y_true[m], p_pred[m]))
    return out


def validate_siting_models(
    df_cells: pd.DataFrame,
    mlp_epochs: int = 50,
    seed: int = 42,
) -> tuple[dict[str, Any], np.ndarray]:
    """Temporal hold-out + leak-free 10-deg spatial-block 5-fold CV for MLP, GBM and Logistic."""
    X_base = base_cell_features(df_cells)
    y_pre = df_cells["has_site_pre2021"].to_numpy(dtype=int)
    y_post = df_cells["has_site_post2020"].to_numpy(dtype=int)
    y_any = np.maximum(y_pre, y_post)

    # 1. Temporal hold-out: train on pre-2021 sites, evaluate on 2021+ new sites
    ref_pre = df_cells[df_cells["has_site_pre2021"] == 1]
    agg_pre = compute_agglomeration_features(df_cells, ref_pre)
    X_temp = np.column_stack([X_base, agg_pre])
    near_km_pre = np.expm1(agg_pre[:, 2])
    far50 = near_km_pre > 50.0

    temporal_res: dict[str, Any] = {}
    for kind in ("mlp", "gbm", "logistic"):
        p_t = fit_predict_classifier(kind, X_temp, y_pre, X_temp, epochs=mlp_epochs, base_seed=seed)
        temporal_res[kind] = eval_siting_metrics(y_post, p_t, far50_mask=far50)

    # 2. Strict five-fold spatial-block CV (10-deg blocks; agglomeration recomputed inside training folds)
    bx = np.floor((df_cells["lon"].to_numpy(dtype=float) + 180.0) / 10.0).astype(int)
    by = np.floor((df_cells["lat"].to_numpy(dtype=float) + 90.0) / 10.0).astype(int)
    blocks = bx * 100 + by
    n_splits = min(5, int(len(np.unique(blocks))))
    gkf = GroupKFold(n_splits=n_splits)

    spatial_res: dict[str, Any] = {}
    for kind in ("mlp", "gbm", "logistic"):
        oof = np.zeros(len(df_cells), dtype=float)
        for tr, te in gkf.split(X_base, y_any, blocks):
            ref_tr = df_cells.iloc[tr]
            ref_tr_pos = ref_tr[ref_tr["has_site_pre2021"].to_numpy() + ref_tr["has_site_post2020"].to_numpy() > 0]
            X_tr_f = np.column_stack([X_base[tr], compute_agglomeration_features(df_cells.iloc[tr], ref_tr_pos)])
            X_te_f = np.column_stack([X_base[te], compute_agglomeration_features(df_cells.iloc[te], ref_tr_pos)])
            oof[te] = fit_predict_classifier(kind, X_tr_f, y_any[tr], X_te_f, epochs=mlp_epochs, base_seed=seed)
        spatial_res[kind] = eval_siting_metrics(y_any, oof)

    # Fit full-sample MLP siting scores for 2035 residual allocation
    ref_all = df_cells[y_any == 1]
    X_full = np.column_stack([X_base, compute_agglomeration_features(df_cells, ref_all)])
    p_siting = fit_predict_classifier("mlp", X_full, y_any, X_full, epochs=mlp_epochs, base_seed=seed)
    return {"temporal_holdout": temporal_res, "spatial_block_10deg_cv": spatial_res}, p_siting


def merge_clusters_people_equivalents(
    df_cells: pd.DataFrame, cell_e_gwh: np.ndarray, radius_km: float = 40.0
) -> np.ndarray:
    """Merge nearby active cells within radius_km (same country) and express in million people-equivalents."""
    active = np.where(cell_e_gwh > 0.0)[0]
    if len(active) == 0:
        return np.array([], dtype=float)

    coords = np.radians(df_cells.iloc[active][["lat", "lon"]].to_numpy(dtype=float))
    countries = df_cells.iloc[active]["country"].to_numpy()
    tree = BallTree(coords, metric="haversine")
    nbrs = tree.query_radius(coords, radius_km / EARTH_RADIUS_KM)

    parent = list(range(len(active)))

    def find(a: int) -> int:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for i, js in enumerate(nbrs):
        for j in js:
            if j > i and countries[i] == countries[j]:
                ri, rj = find(i), find(j)
                if ri != rj:
                    parent[rj] = ri

    comp_gwh: dict[int, float] = {}
    comp_pc: dict[int, float] = {}
    pc_arr = df_cells.iloc[active]["nat_per_capita_mwh"].to_numpy(dtype=float)
    for i, orig_idx in enumerate(active):
        r = find(i)
        comp_gwh[r] = comp_gwh.get(r, 0.0) + float(cell_e_gwh[orig_idx])
        comp_pc[r] = float(pc_arr[i])

    # Convert GWh to MWh (* 1000) / national MWh per person / 1e6 -> million people-equivalents
    epop_m = np.array(
        [(comp_gwh[r] * 1000.0 / max(comp_pc[r], 1e-6)) / 1e6 for r in comp_gwh], dtype=float
    )
    return epop_m


def simulate_2035_scenarios(
    df_cells: pd.DataFrame,
    df_proj: pd.DataFrame,
    p_siting: np.ndarray,
    scenario_targets_gwh: dict[str, float],
    n_sims: int = 200,
    increment_gwh: float = 500.0,
    seed: int = 42,
) -> dict[str, Any]:
    """Simulate Eq. (5): E_c^2035 = E_c^2024 + sum_{f in c} R_f * dD_f + sum_{m in c} e_m."""
    rng = np.random.default_rng(seed)
    cell_index = {cid: i for i, cid in enumerate(df_cells["cell_id"].tolist())}
    base_2024 = df_cells["base_2024_gwh"].to_numpy(dtype=float)
    weights = np.maximum(p_siting, 1e-9)
    weights = weights / weights.sum()

    proj_idx = np.array([cell_index[c] for c in df_proj["cell_id"]], dtype=int)
    proj_dd = df_proj["delta_d_gwh"].to_numpy(dtype=float)
    proj_pi = df_proj["realisation_prob"].to_numpy(dtype=float)

    thresholds = (0.1, 0.5, 1.0, 3.0)
    now_epop = merge_clusters_people_equivalents(df_cells, base_2024)
    now_counts = {f">={t}M": int((now_epop >= t).sum()) for t in thresholds}

    out_scen: dict[str, Any] = {}
    for scen_name, target_total_gwh in scenario_targets_gwh.items():
        counts_mat = np.zeros((n_sims, len(thresholds)), dtype=float)
        for s in range(n_sims):
            e_cell = base_2024.copy()
            # Stochastic Bernoulli realisations of announced pipeline projects
            realised = rng.random(len(proj_pi)) < proj_pi
            np.add.at(e_cell, proj_idx[realised], proj_dd[realised])

            # Allocate residual scenario demand growth via model-sited increments e_m
            residual_gwh = max(target_total_gwh - float(e_cell.sum()), 0.0)
            n_inc = int(np.floor(residual_gwh / increment_gwh))
            if n_inc > 0:
                chosen = rng.choice(len(e_cell), size=n_inc, replace=True, p=weights)
                np.add.at(e_cell, chosen, increment_gwh)
            rem = residual_gwh - n_inc * increment_gwh
            if rem > 0.0:
                chosen_last = int(rng.choice(len(e_cell), p=weights))
                e_cell[chosen_last] += rem

            epop = merge_clusters_people_equivalents(df_cells, e_cell)
            for ti, thr in enumerate(thresholds):
                counts_mat[s, ti] = float((epop >= thr).sum())

        out_scen[scen_name] = {
            f">={t}M": {
                "median": float(np.median(counts_mat[:, ti])),
                "p05": float(np.quantile(counts_mat[:, ti], 0.05)),
                "p95": float(np.quantile(counts_mat[:, ti], 0.95)),
            }
            for ti, t in enumerate(thresholds)
        }

    return {"now_2024_clusters": now_counts, "scenarios_2035": out_scen}


def run(
    data_dir: Path,
    out_dir: Path,
    seed: int = 42,
    n_sims: int = 200,
    mlp_epochs: int = 50,
) -> dict[str, Any]:
    df_cells = pd.read_csv(data_dir / "siting_cells.csv")
    df_proj = pd.read_csv(data_dir / "announced_projects.csv")

    val_res, p_siting = validate_siting_models(df_cells, mlp_epochs=mlp_epochs, seed=seed)
    # Default scenario targets scale proportionally if using small demo data; study targets are 1,193 & 1,637 TWh
    base_sum = float(df_cells["base_2024_gwh"].sum())
    if base_sum > 100_000.0:
        targets = {"IEA_Base": 1_193_000.0, "IEA_Lift_Off": 1_637_000.0}
    else:
        targets = {"IEA_Base": base_sum * 3.0, "IEA_Lift_Off": base_sum * 4.0}

    scen_res = simulate_2035_scenarios(
        df_cells, df_proj, p_siting, scenario_targets_gwh=targets, n_sims=n_sims, seed=seed
    )
    results = {"validation": val_res, "eq5_2035_scenarios": scen_res}
    (out_dir / "m05_siting_and_2035.json").write_text(
        json.dumps(results, indent=2), encoding="utf-8"
    )
    return results


if __name__ == "__main__":
    args = parse_module_args("Module 05: Spatial/temporal siting validation and 2035 scenarios (Eq. 5).")
    res = run(args.data_dir, args.out_dir, args.seed)
    print(f"[m05] Spatial-block MLP AUC={res['validation']['spatial_block_10deg_cv']['mlp']['auc']:.3f}")
