"""Step 3: Iterative zero-leakage Sparse Tabular Imputation Benchmark Loop (R1_CountrySeries_3Fold)."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import xgboost as xgb
from catboost import CatBoostClassifier, CatBoostRegressor
from scipy.optimize import minimize
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor

from .panel_features import (
    PanelBundle,
    build_fold_features,
    clip_raw_predictions,
    compute_r1_metrics,
    load_panel_bundle,
    z_to_raw,
)

ROOT = Path(__file__).resolve().parent.parent
WORK = ROOT / ".work"
BENCH = ROOT / "benchmarks"
CAT_COLS = ["dom", "rReg", "hz", "gUb", "reg", "sub", "inc", "regime_2025"]


def _clip_z(bundle: PanelBundle, eval_idx: np.ndarray, z_pred: np.ndarray) -> np.ndarray:
    ind_arr = bundle.obs_df.iloc[eval_idx]["indicator_id"].to_numpy(dtype=np.int64)
    raw = z_to_raw(z_pred, ind_arr, bundle.ind_stats)
    _, clipped_z = clip_raw_predictions(raw, ind_arr, bundle.ind_stats)
    return clipped_z


def build_strict_oof_features(bundle: PanelBundle, n_inner: int = 4, force: bool = False) -> dict[str, Any]:
    """Compute strict zero-leakage train & test feature matrices for each of the 3 outer folds."""
    cache_file = WORK / "r1_strict_features.npz"
    if cache_file.exists() and not force:
        d = np.load(cache_file, allow_pickle=False)
        feat_names = json.loads((WORK / "r1_feat_names.json").read_text())
        folds_data = {}
        for k in range(3):
            folds_data[k] = {
                "tr_idx": d[f"tr_idx_{k}"],
                "te_idx": d[f"te_idx_{k}"],
                "X_tr": d[f"X_tr_{k}"],
                "X_te": d[f"X_te_{k}"],
            }
        return {"feat_names": feat_names, "folds": folds_data}

    t0 = time.time()
    rng = np.random.default_rng(123)
    obs_df = bundle.obs_df
    folds_data: dict[int, dict[str, Any]] = {}
    feat_names: list[str] = []

    # Pre-assign deterministic inner series groups so we avoid overlap
    series_df = obs_df[["indicator_id", "iso3", "fold"]].drop_duplicates().copy()
    series_df["_rnd"] = rng.random(len(series_df))
    series_df = series_df.sort_values(["fold", "indicator_id", "_rnd"]).reset_index(drop=True)
    series_df["subfold"] = series_df.groupby(["fold", "indicator_id"]).cumcount() % n_inner
    sf_map = dict(zip(zip(series_df["indicator_id"], series_df["iso3"]), series_df["subfold"]))
    obs_sf = np.array([sf_map[(int(i), str(c))] for i, c in zip(obs_df["indicator_id"], obs_df["iso3"])], dtype=np.int32)

    save_dict: dict[str, Any] = {}
    for k in range(3):
        tr_mask = bundle.folds != k
        te_mask = bundle.folds == k
        tr_idx = np.flatnonzero(tr_mask)
        te_idx = np.flatnonzero(te_mask)

        # Test features computed strictly from all fold != k rows
        X_te, feat_names, _ = build_fold_features(bundle, tr_mask, te_idx)

        # Train features computed strictly out-of-fold across n_inner series splits inside tr_mask
        X_tr = np.full((len(tr_idx), len(feat_names)), np.nan, dtype=np.float32)
        tr_sf = obs_sf[tr_idx]
        for s in range(n_inner):
            inner_ev_mask_local = tr_sf == s
            inner_ev_global = tr_idx[inner_ev_mask_local]
            inner_tr_mask_global = tr_mask & (obs_sf != s)
            X_part, _, _ = build_fold_features(bundle, inner_tr_mask_global, inner_ev_global)
            X_tr[inner_ev_mask_local] = X_part

        folds_data[k] = {"tr_idx": tr_idx, "te_idx": te_idx, "X_tr": X_tr, "X_te": X_te}
        save_dict[f"tr_idx_{k}"] = tr_idx
        save_dict[f"te_idx_{k}"] = te_idx
        save_dict[f"X_tr_{k}"] = X_tr
        save_dict[f"X_te_{k}"] = X_te
        print(f"  Built strict zero-leakage features fold {k}: X_tr={X_tr.shape}, X_te={X_te.shape} ({time.time()-t0:.1f}s)")

    np.savez_compressed(cache_file, **save_dict)
    (WORK / "r1_feat_names.json").write_text(json.dumps(feat_names), encoding="utf-8")
    return {"feat_names": feat_names, "folds": folds_data}


def evaluate_baseline_heuristics(bundle: PanelBundle, data_pack: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Round 1: Zero-leakage matrix completion & cohort baselines."""
    feat_names = data_pack["feat_names"]
    col = {n: i for i, n in enumerate(feat_names)}
    n_obs = len(bundle.obs_df)
    preds = {k: np.zeros(n_obs) for k in ("MedianCarry_Peer", "TemporalALS_L2_d32", "TemporalALS_Huber_d24", "TemporalALS_Asinh_d24", "LatentKNN_Weighted")}
    t0 = time.time()

    for k in range(3):
        fd = data_pack["folds"][k]
        te = fd["te_idx"]
        X = fd["X_te"]

        # Hierarchical median fallback
        med = np.where(np.isfinite(X[:, col["sub_yr_med"]]), X[:, col["sub_yr_med"]],
              np.where(np.isfinite(X[:, col["reg_yr_med"]]), X[:, col["reg_yr_med"]],
              np.where(np.isfinite(X[:, col["inc_yr_med"]]), X[:, col["inc_yr_med"]],
              np.where(np.isfinite(X[:, col["yr_glob_med"]]), X[:, col["yr_glob_med"]], X[:, col["ind_tr_med"]]))))
        preds["MedianCarry_Peer"][te] = _clip_z(bundle, te, med)
        preds["TemporalALS_L2_d32"][te] = _clip_z(bundle, te, np.nan_to_num(X[:, col["als_l2"]], nan=0.0))
        preds["TemporalALS_Huber_d24"][te] = _clip_z(bundle, te, np.nan_to_num(X[:, col["als_hub"]], nan=0.0))
        preds["TemporalALS_Asinh_d24"][te] = _clip_z(bundle, te, np.nan_to_num(X[:, col["als_sinh"]], nan=0.0))
        knn = np.where(np.isfinite(X[:, col["knn5_z"]]), X[:, col["knn5_z"]], med)
        preds["LatentKNN_Weighted"][te] = _clip_z(bundle, te, knn)

    dt = time.time() - t0
    results = {}
    for name, z_p in preds.items():
        results[name] = {
            "round": "R1_MatrixAndPeer",
            "metrics": compute_r1_metrics(bundle.obs_df, z_p, None, bundle.ind_stats, fit_sec=dt),
            "z_oof": z_p,
        }
    return results


def _prep_df(X: np.ndarray, feat_names: list[str], for_catboost: bool = False) -> pd.DataFrame:
    df = pd.DataFrame(X, columns=feat_names)
    for c in CAT_COLS:
        if for_catboost:
            df[c] = np.nan_to_num(df[c], nan=-1).astype(int).astype(str)
        else:
            df[c] = pd.Categorical(np.nan_to_num(df[c], nan=-1).astype(int))
    return df


def run_gbdt_models(bundle: PanelBundle, data_pack: dict[str, Any], target_mode: str = "direct") -> dict[str, dict[str, Any]]:
    """Run LightGBM, CatBoost, XGBoost (either direct z_true or residual over ALS)."""
    feat_names = data_pack["feat_names"]
    col = {n: i for i, n in enumerate(feat_names)}
    n_obs = len(bundle.obs_df)
    y_all = bundle.obs_df["z_true"].to_numpy(dtype=np.float64)

    def anchor_vec(X: np.ndarray) -> np.ndarray:
        a_hub = np.nan_to_num(X[:, col["als_hub"]], nan=0.0)
        a_snh = np.nan_to_num(X[:, col["als_sinh"]], nan=0.0)
        return 0.6 * a_hub + 0.4 * a_snh

    prefix = "Res_" if target_mode == "residual" else ""
    model_names = [
        f"{prefix}LightGBM_L1",
        f"{prefix}LightGBM_Huber",
        f"{prefix}CatBoost_MAE",
        f"{prefix}XGBoost_L1",
    ]
    oof_preds = {m: np.zeros(n_obs, dtype=np.float64) for m in model_names}
    timings = {m: 0.0 for m in model_names}

    for k in range(3):
        fd = data_pack["folds"][k]
        tr, te = fd["tr_idx"], fd["te_idx"]
        X_tr, X_te = fd["X_tr"], fd["X_te"]
        anc_tr = anchor_vec(X_tr) if target_mode == "residual" else 0.0
        anc_te = anchor_vec(X_te) if target_mode == "residual" else 0.0
        y_tr = y_all[tr] - anc_tr

        df_tr_lgb = _prep_df(X_tr, feat_names, for_catboost=False)
        df_te_lgb = _prep_df(X_te, feat_names, for_catboost=False)

        # LightGBM L1
        t0 = time.time()
        m_l1 = lgb.LGBMRegressor(
            objective="regression_l1",
            n_estimators=1000,
            learning_rate=0.035,
            num_leaves=63,
            min_child_samples=25,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.8,
            reg_alpha=1.0,
            reg_lambda=2.0,
            random_state=42 + k,
            n_jobs=-1,
            verbosity=-1,
        )
        m_l1.fit(df_tr_lgb, y_tr)
        p = m_l1.predict(df_te_lgb) + anc_te
        oof_preds[f"{prefix}LightGBM_L1"][te] = _clip_z(bundle, te, p)
        timings[f"{prefix}LightGBM_L1"] += time.time() - t0

        # LightGBM Huber
        t0 = time.time()
        m_hb = lgb.LGBMRegressor(
            objective="huber",
            alpha=0.85,
            n_estimators=1000,
            learning_rate=0.035,
            num_leaves=63,
            min_child_samples=25,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.8,
            reg_alpha=1.0,
            reg_lambda=2.5,
            random_state=142 + k,
            n_jobs=-1,
            verbosity=-1,
        )
        m_hb.fit(df_tr_lgb, y_tr)
        p = m_hb.predict(df_te_lgb) + anc_te
        oof_preds[f"{prefix}LightGBM_Huber"][te] = _clip_z(bundle, te, p)
        timings[f"{prefix}LightGBM_Huber"] += time.time() - t0

        # CatBoost MAE
        t0 = time.time()
        df_tr_cb = _prep_df(X_tr, feat_names, for_catboost=True)
        df_te_cb = _prep_df(X_te, feat_names, for_catboost=True)
        cb = CatBoostRegressor(
            loss_function="MAE",
            iterations=1250,
            learning_rate=0.045,
            depth=7,
            l2_leaf_reg=5.0,
            random_seed=42 + k,
            thread_count=-1,
            verbose=0,
        )
        cb.fit(df_tr_cb, y_tr, cat_features=CAT_COLS)
        p = cb.predict(df_te_cb) + anc_te
        oof_preds[f"{prefix}CatBoost_MAE"][te] = _clip_z(bundle, te, p)
        timings[f"{prefix}CatBoost_MAE"] += time.time() - t0

        # XGBoost L1 Hist
        t0 = time.time()
        xm = xgb.XGBRegressor(
            objective="reg:absoluteerror",
            tree_method="hist",
            n_estimators=900,
            learning_rate=0.035,
            max_depth=7,
            min_child_weight=20,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_alpha=1.0,
            reg_lambda=3.0,
            enable_categorical=True,
            random_state=42 + k,
            n_jobs=-1,
        )
        xm.fit(df_tr_lgb, y_tr)
        p = xm.predict(df_te_lgb) + anc_te
        oof_preds[f"{prefix}XGBoost_L1"][te] = _clip_z(bundle, te, p)
        timings[f"{prefix}XGBoost_L1"] += time.time() - t0

    rnd = "R4_ResidualStack" if target_mode == "residual" else "R2_GlobalTabularGBDT"
    out = {}
    for m in model_names:
        out[m] = {
            "round": rnd,
            "metrics": compute_r1_metrics(bundle.obs_df, oof_preds[m], None, bundle.ind_stats, fit_sec=timings[m]),
            "z_oof": oof_preds[m],
        }
    return out


class MaskedTabularResNet(nn.Module):
    """Tabular ResNet with categorical indicator/country embeddings & residual ALS skip connection."""

    def __init__(self, num_dim: int, cat_cards: list[int], emb_dim: int = 8, hidden: int = 192):
        super().__init__()
        self.embs = nn.ModuleList([nn.Embedding(c + 2, emb_dim) for c in cat_cards])
        in_dim = num_dim + len(cat_cards) * emb_dim
        self.in_proj = nn.Sequential(nn.Linear(in_dim, hidden), nn.LayerNorm(hidden), nn.SiLU())
        self.block1 = nn.Sequential(
            nn.Linear(hidden, hidden), nn.LayerNorm(hidden), nn.SiLU(), nn.Dropout(0.15),
            nn.Linear(hidden, hidden), nn.LayerNorm(hidden),
        )
        self.block2 = nn.Sequential(
            nn.Linear(hidden, hidden), nn.LayerNorm(hidden), nn.SiLU(), nn.Dropout(0.15),
            nn.Linear(hidden, hidden), nn.LayerNorm(hidden),
        )
        self.act = nn.SiLU()
        self.reg_head = nn.Linear(hidden, 1)
        self.occ_head = nn.Linear(hidden, 1)

    def forward(self, x_num: torch.Tensor, x_cat: torch.Tensor, als_anchor: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        embs = [e(x_cat[:, i]) for i, e in enumerate(self.embs)]
        h = self.in_proj(torch.cat([x_num, *embs], dim=1))
        h = self.act(h + self.block1(h))
        h = self.act(h + self.block2(h))
        delta = self.reg_head(h).squeeze(-1)
        occ_logit = self.occ_head(h).squeeze(-1)
        return als_anchor + delta, occ_logit


def run_specialized_sparse_models(bundle: PanelBundle, data_pack: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Round 3: ExtraTrees/HistGBDT hybrid + PyTorch Tabular ResNet with Two-Head Hurdle."""
    feat_names = data_pack["feat_names"]
    col = {n: i for i, n in enumerate(feat_names)}
    num_idx = [i for i, n in enumerate(feat_names) if n not in CAT_COLS]
    cat_idx = [col[c] for c in CAT_COLS]
    n_obs = len(bundle.obs_df)
    y_all = bundle.obs_df["z_true"].to_numpy(dtype=np.float64)
    pos_all = (bundle.obs_df["obs_val"].to_numpy(dtype=np.float64) > 0).astype(np.float32)

    oof_et = np.zeros(n_obs)
    oof_hgb = np.zeros(n_obs)
    oof_nn = np.zeros(n_obs)
    oof_nn_occ = np.zeros(n_obs)
    t_et = t_hgb = t_nn = 0.0

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

    for k in range(3):
        fd = data_pack["folds"][k]
        tr, te = fd["tr_idx"], fd["te_idx"]
        X_tr, X_te = fd["X_tr"], fd["X_te"]

        # HistGradientBoostingRegressor (native missing values + categorical)
        t0 = time.time()
        hgb = HistGradientBoostingRegressor(
            loss="absolute_error",
            max_iter=450,
            learning_rate=0.045,
            max_leaf_nodes=63,
            min_samples_leaf=30,
            l2_regularization=2.0,
            categorical_features=cat_idx,
            random_state=42 + k,
        )
        anc_tr = 0.6 * np.nan_to_num(X_tr[:, col["als_hub"]], nan=0.0) + 0.4 * np.nan_to_num(X_tr[:, col["als_sinh"]], nan=0.0)
        anc_te = 0.6 * np.nan_to_num(X_te[:, col["als_hub"]], nan=0.0) + 0.4 * np.nan_to_num(X_te[:, col["als_sinh"]], nan=0.0)
        hgb.fit(X_tr, y_all[tr] - anc_tr)
        oof_hgb[te] = _clip_z(bundle, te, hgb.predict(X_te) + anc_te)
        t_hgb += time.time() - t0

        # ExtraTrees MissForest Hybrid (impute numerical medians + missingness indicators)
        t0 = time.time()
        num_tr = X_tr[:, num_idx].copy()
        num_te = X_te[:, num_idx].copy()
        meds = np.nanmedian(num_tr, axis=0)
        meds = np.where(np.isfinite(meds), meds, 0.0)
        miss_tr = np.isnan(num_tr).astype(np.float32)
        miss_te = np.isnan(num_te).astype(np.float32)
        imp_tr = np.where(np.isnan(num_tr), meds, num_tr)
        imp_te = np.where(np.isnan(num_te), meds, num_te)
        cat_tr = np.nan_to_num(X_tr[:, cat_idx], nan=-1).astype(np.float32)
        cat_te = np.nan_to_num(X_te[:, cat_idx], nan=-1).astype(np.float32)
        et = ExtraTreesRegressor(
            n_estimators=160,
            max_depth=18,
            min_samples_leaf=8,
            max_features=0.6,
            n_jobs=-1,
            random_state=42 + k,
        )
        et.fit(np.hstack([imp_tr, miss_tr, cat_tr]), y_all[tr] - anc_tr)
        oof_et[te] = _clip_z(bundle, te, et.predict(np.hstack([imp_te, miss_te, cat_te])) + anc_te)
        t_et += time.time() - t0

        # PyTorch MaskedTabularResNet with Hurdle head
        t0 = time.time()
        torch.manual_seed(42 + k)
        mu_n = imp_tr.mean(axis=0)
        sd_n = np.maximum(imp_tr.std(axis=0), 1e-4)
        Xn_tr = np.hstack([(imp_tr - mu_n) / sd_n, miss_tr]).astype(np.float32)
        Xn_te = np.hstack([(imp_te - mu_n) / sd_n, miss_te]).astype(np.float32)

        Xc_tr = np.clip(cat_tr.astype(np.int64) + 1, 0, 120)
        Xc_te = np.clip(cat_te.astype(np.int64) + 1, 0, 120)
        cat_cards = [int(max(Xc_tr[:, i].max(), Xc_te[:, i].max()) + 1) for i in range(len(CAT_COLS))]

        model = MaskedTabularResNet(Xn_tr.shape[1], cat_cards, emb_dim=8, hidden=192).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=1.8e-3, weight_decay=2e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=22)

        tx_num = torch.from_numpy(Xn_tr).to(device)
        tx_cat = torch.from_numpy(Xc_tr).to(device)
        tx_anc = torch.from_numpy(anc_tr.astype(np.float32)).to(device)
        ty_reg = torch.from_numpy(y_all[tr].astype(np.float32)).to(device)
        ty_occ = torch.from_numpy(pos_all[tr]).to(device)

        huber_fn = nn.SmoothL1Loss(beta=0.35)
        bce_fn = nn.BCEWithLogitsLoss()
        bs = 1024
        n_tr = len(tr)
        model.train()
        for epoch in range(22):
            perm = torch.randperm(n_tr, device=device)
            for s_idx in range(0, n_tr, bs):
                b_idx = perm[s_idx : s_idx + bs]
                bx_n = tx_num[b_idx]
                # Light feature dropout augmentation on numeric features
                drop_m = (torch.rand_like(bx_n[:, : len(num_idx)]) > 0.12).float()
                bx_n = bx_n.clone()
                bx_n[:, : len(num_idx)] *= drop_m
                pred_r, pred_o = model(bx_n, tx_cat[b_idx], tx_anc[b_idx])
                loss = huber_fn(pred_r, ty_reg[b_idx]) + 0.18 * bce_fn(pred_o, ty_occ[b_idx])
                opt.zero_grad()
                loss.backward()
                opt.step()
            sched.step()

        model.eval()
        with torch.no_grad():
            pr_te, po_te = model(
                torch.from_numpy(Xn_te).to(device),
                torch.from_numpy(Xc_te).to(device),
                torch.from_numpy(anc_te.astype(np.float32)).to(device),
            )
            oof_nn[te] = _clip_z(bundle, te, pr_te.cpu().numpy())
            oof_nn_occ[te] = torch.sigmoid(po_te).cpu().numpy()
        t_nn += time.time() - t0

    return {
        "HistGBDT_Res_L1": {
            "round": "R3_SpecializedSparse",
            "metrics": compute_r1_metrics(bundle.obs_df, oof_hgb, None, bundle.ind_stats, fit_sec=t_hgb),
            "z_oof": oof_hgb,
        },
        "ExtraTrees_Hybrid": {
            "round": "R3_SpecializedSparse",
            "metrics": compute_r1_metrics(bundle.obs_df, oof_et, None, bundle.ind_stats, fit_sec=t_et),
            "z_oof": oof_et,
        },
        "PyTorch_MaskedResNet_Hurdle": {
            "round": "R3_SpecializedSparse",
            "metrics": compute_r1_metrics(bundle.obs_df, oof_nn, oof_nn_occ, bundle.ind_stats, fit_sec=t_nn),
            "z_oof": oof_nn,
            "occ_oof": oof_nn_occ,
        },
    }


def run_hurdle_two_stage_and_meta(
    bundle: PanelBundle,
    data_pack: dict[str, Any],
    all_models: dict[str, dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    """Round 4: Dedicated Two-Stage Hurdle (P(y>0) * E[z|y>0]) + Regime-Aware SLSQP Meta-Ensemble."""
    feat_names = data_pack["feat_names"]
    col = {n: i for i, n in enumerate(feat_names)}
    n_obs = len(bundle.obs_df)
    y_all = bundle.obs_df["z_true"].to_numpy(dtype=np.float64)
    obs_val = bundle.obs_df["obs_val"].to_numpy(dtype=np.float64)
    ind_arr = bundle.obs_df["indicator_id"].to_numpy(dtype=np.int64)
    is_pos = (obs_val > 0).astype(int)
    z_zero_all = np.array([-bundle.ind_stats[int(i)]["mu"] / bundle.ind_stats[int(i)]["sd"] for i in ind_arr])
    hz_all = np.array([bundle.ind_stats[int(i)]["hz"] for i in ind_arr])
    rreg_all = np.array([bundle.ind_stats[int(i)]["rReg"] for i in ind_arr])

    t0 = time.time()
    oof_occ_prob = np.full(n_obs, 0.5, dtype=np.float64)
    oof_pos_z = np.zeros(n_obs, dtype=np.float64)

    for k in range(3):
        fd = data_pack["folds"][k]
        tr, te = fd["tr_idx"], fd["te_idx"]
        df_tr = _prep_df(fd["X_tr"], feat_names, for_catboost=False)
        df_te = _prep_df(fd["X_te"], feat_names, for_catboost=False)
        df_tr_cb = _prep_df(fd["X_tr"], feat_names, for_catboost=True)
        df_te_cb = _prep_df(fd["X_te"], feat_names, for_catboost=True)

        # Stage 1: Occurrence classifier P(y > 0) trained on hurdle & nonneg subset
        clf_lgb = lgb.LGBMClassifier(
            n_estimators=700,
            learning_rate=0.04,
            num_leaves=48,
            min_child_samples=20,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.8,
            random_state=42 + k,
            n_jobs=-1,
            verbosity=-1,
        )
        clf_lgb.fit(df_tr, is_pos[tr])
        clf_cb = CatBoostClassifier(
            iterations=900,
            learning_rate=0.045,
            depth=6,
            random_seed=42 + k,
            thread_count=-1,
            verbose=0,
        )
        clf_cb.fit(df_tr_cb, is_pos[tr], cat_features=CAT_COLS)
        nn_occ = all_models.get("PyTorch_MaskedResNet_Hurdle", {}).get("occ_oof")
        p_lgb = clf_lgb.predict_proba(df_te)[:, 1]
        p_cb = clf_cb.predict_proba(df_te_cb)[:, 1]
        if nn_occ is not None:
            oof_occ_prob[te] = 0.45 * p_lgb + 0.40 * p_cb + 0.15 * nn_occ[te]
        else:
            oof_occ_prob[te] = 0.55 * p_lgb + 0.45 * p_cb

        # Stage 2: Conditional positive regressor E[z | y > 0]
        pos_tr = tr[is_pos[tr] == 1]
        df_tr_pos = _prep_df(fd["X_tr"][is_pos[tr] == 1], feat_names, for_catboost=False)
        reg_pos = lgb.LGBMRegressor(
            objective="regression_l1",
            n_estimators=850,
            learning_rate=0.035,
            num_leaves=48,
            min_child_samples=20,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.8,
            random_state=99 + k,
            n_jobs=-1,
            verbosity=-1,
        )
        reg_pos.fit(df_tr_pos, y_all[pos_tr])
        oof_pos_z[te] = _clip_z(bundle, te, reg_pos.predict(df_te))

    # Threshold-aware two-part hurdle blend: expected z = p * E[z|y>0] + (1-p) * z_zero when p is decisive or blended smoothly
    two_part_z = oof_occ_prob * oof_pos_z + (1.0 - oof_occ_prob) * z_zero_all
    two_part_z = _clip_z(bundle, np.arange(n_obs), two_part_z)
    t_hurdle = time.time() - t0

    # Assemble candidate models for out-of-fold SLSQP convex blend per regime!
    cand_names = [
        "Res_LightGBM_L1",
        "Res_CatBoost_MAE",
        "Res_XGBoost_L1",
        "LightGBM_L1",
        "CatBoost_MAE",
        "XGBoost_L1",
        "HistGBDT_Res_L1",
        "ExtraTrees_Hybrid",
        "PyTorch_MaskedResNet_Hurdle",
        "TemporalALS_Huber_d24",
    ]
    avail = [c for c in cand_names if c in all_models]
    M_base = np.column_stack([all_models[c]["z_oof"] for c in avail] + [two_part_z])
    blend_labels = avail + ["TwoStage_Hurdle"]

    # Optimize regime-specific blend strictly out-of-fold (weights fit on fold != k, evaluated on fold == k)
    t1 = time.time()
    meta_z = np.zeros(n_obs, dtype=np.float64)
    regime_id = np.where(hz_all == 1, 2, np.where(rreg_all == 1, 1, 0))
    learned_weights: dict[str, dict[str, float]] = {}

    for k in range(3):
        tr_m = bundle.folds != k
        te_m = bundle.folds == k
        for rg in (0, 1, 2):
            m_tr_rg = tr_m & (regime_id == rg)
            m_te_rg = te_m & (regime_id == rg)
            if not np.any(m_te_rg):
                continue
            X_b = M_base[m_tr_rg]
            y_b = y_all[m_tr_rg]
            n_m = X_b.shape[1]
            w0 = np.full(n_m, 1.0 / n_m)

            def loss_fn(w):
                pred = X_b @ w
                return np.mean(np.abs(pred - y_b)) + 0.015 * np.sum(w * w)

            res = minimize(
                loss_fn,
                w0,
                bounds=[(0.0, 1.0)] * n_m,
                constraints={"type": "eq", "fun": lambda w: np.sum(w) - 1.0},
                method="SLSQP",
            )
            w_opt = res.x if res.success else w0
            w_opt = w_opt / np.sum(w_opt)
            meta_z[m_te_rg] = M_base[m_te_rg] @ w_opt
            if k == 0:
                learned_weights[f"regime_{rg}"] = {lbl: round(float(wv), 4) for lbl, wv in zip(blend_labels, w_opt) if wv > 0.01}

    meta_z = _clip_z(bundle, np.arange(n_obs), meta_z)
    t_meta = time.time() - t1

    return {
        "TwoStage_Hurdle_Standalone": {
            "round": "R4_HurdleAndMeta",
            "metrics": compute_r1_metrics(bundle.obs_df, two_part_z, oof_occ_prob, bundle.ind_stats, fit_sec=t_hurdle),
            "z_oof": two_part_z,
            "occ_oof": oof_occ_prob,
        },
        "RegimeSwitching_MetaEnsemble_v2": {
            "round": "R4_HurdleAndMeta",
            "metrics": compute_r1_metrics(bundle.obs_df, meta_z, oof_occ_prob, bundle.ind_stats, fit_sec=t_meta),
            "z_oof": meta_z,
            "occ_oof": oof_occ_prob,
            "weights_fold0": learned_weights,
        },
    }


def run_benchmark(include_exa: bool = False, force_features: bool = False) -> dict[str, Any]:
    WORK.mkdir(parents=True, exist_ok=True)
    BENCH.mkdir(parents=True, exist_ok=True)
    print("Loading canonical 653x195 panel bundle...")
    bundle = load_panel_bundle(seed=42, include_exa=include_exa)
    print(f"Panel loaded: {len(bundle.ind_ids)} indicators, {len(bundle.sovereigns)} sovereigns, {len(bundle.obs_df)} observed cells")

    print("\nBuilding strict zero-leakage 3-fold feature matrices...")
    data_pack = build_strict_oof_features(bundle, n_inner=4, force=force_features)

    all_models: dict[str, dict[str, Any]] = {}

    print("\n=== Round 1: Matrix Completion & Peer Baselines ===")
    r1_base = evaluate_baseline_heuristics(bundle, data_pack)
    all_models.update(r1_base)
    for name, obj in r1_base.items():
        print(f"  {name:30s} MAE={obj['metrics']['cell_z_MAE']:.4f}  RMSE={obj['metrics']['cell_z_RMSE']:.4f}  macroMAE={obj['metrics']['macro_ind_z_MAE']:.4f}  rho={obj['metrics']['mean_Spearman_rho']:.4f}")

    print("\n=== Round 2: Global Sparse Tabular GBDTs (LightGBM, CatBoost, XGBoost) ===")
    r2_gbdt = run_gbdt_models(bundle, data_pack, target_mode="direct")
    all_models.update(r2_gbdt)
    for name, obj in r2_gbdt.items():
        print(f"  {name:30s} MAE={obj['metrics']['cell_z_MAE']:.4f}  RMSE={obj['metrics']['cell_z_RMSE']:.4f}  macroMAE={obj['metrics']['macro_ind_z_MAE']:.4f}  rho={obj['metrics']['mean_Spearman_rho']:.4f}")

    print("\n=== Round 3: Specialized Sparse & Deep Tabular Models (HistGBDT, ExtraTrees, PyTorch Hurdle ResNet) ===")
    r3_spec = run_specialized_sparse_models(bundle, data_pack)
    all_models.update(r3_spec)
    for name, obj in r3_spec.items():
        print(f"  {name:30s} MAE={obj['metrics']['cell_z_MAE']:.4f}  RMSE={obj['metrics']['cell_z_RMSE']:.4f}  macroMAE={obj['metrics']['macro_ind_z_MAE']:.4f}  rho={obj['metrics']['mean_Spearman_rho']:.4f}")

    print("\n=== Round 4a: Residual-over-ALS Tabular GBDTs ===")
    r4_res = run_gbdt_models(bundle, data_pack, target_mode="residual")
    all_models.update(r4_res)
    for name, obj in r4_res.items():
        print(f"  {name:30s} MAE={obj['metrics']['cell_z_MAE']:.4f}  RMSE={obj['metrics']['cell_z_RMSE']:.4f}  macroMAE={obj['metrics']['macro_ind_z_MAE']:.4f}  rho={obj['metrics']['mean_Spearman_rho']:.4f}")

    print("\n=== Round 4b: Two-Stage Hurdle & Regime-Aware SLSQP Meta-Ensemble ===")
    r4_meta = run_hurdle_two_stage_and_meta(bundle, data_pack, all_models)
    all_models.update(r4_meta)
    for name, obj in r4_meta.items():
        print(
            f"  {name:30s} MAE={obj['metrics']['cell_z_MAE']:.4f}  RMSE={obj['metrics']['cell_z_RMSE']:.4f}  "
            f"macroMAE={obj['metrics']['macro_ind_z_MAE']:.4f}  zeroMAE={obj['metrics']['ZeroHeavy_z_MAE']:.4f}  "
            f"OccAUROC={obj['metrics']['Occ_AUROC']}  ZeroF1={obj['metrics']['Zero_F1']}  rho={obj['metrics']['mean_Spearman_rho']:.4f}"
        )

    # Sort leaderboard
    rows = []
    for name, obj in all_models.items():
        row = {"model": name, "round": obj["round"], **obj["metrics"]}
        if "weights_fold0" in obj:
            row["weights_fold0"] = obj["weights_fold0"]
        rows.append(row)
    rows.sort(key=lambda r: r["cell_z_MAE"])

    summary = {
        "benchmark": "R1_CountrySeries_3Fold",
        "n_indicators": len(bundle.ind_ids),
        "n_countries": len(bundle.sovereigns),
        "n_observed_cells": len(bundle.obs_df),
        "prior_repo_baselines": {
            "ChainedMICERidge": {"cell_z_MAE": 0.5203, "cell_z_RMSE": 1.0900, "macro_ind_z_MAE": 1.0186},
            "RegimeSwitchingEnsemble": {"cell_z_MAE": 0.5284, "cell_z_RMSE": 1.0808, "macro_ind_z_MAE": 0.9734, "ZeroHeavy_z_MAE": 0.7138, "mean_Spearman_rho": 0.5794, "Occ_AUROC": 0.9035, "Zero_F1": 0.5107},
        },
        "best_model": rows[0],
        "leaderboard": rows,
    }
    (BENCH / "sparse_imputation_leaderboard.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Save best OOF predictions for inspection
    best_name = rows[0]["model"]
    oof_out = bundle.obs_df[["indicator_id", "iso3", "year", "obs_val", "z_true", "fold"]].copy()
    oof_out["z_pred_best"] = all_models[best_name]["z_oof"]
    if "occ_oof" in all_models[best_name]:
        oof_out["occ_prob_best"] = all_models[best_name]["occ_oof"]
    oof_out.to_parquet(WORK / "oof_sparse_best.parquet", index=False)

    print(f"\nWINNER: {best_name} -> cell_z_MAE={rows[0]['cell_z_MAE']} (prior ChainedMICE=0.5203, RegimeEnsemble=0.5284)")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Iterative zero-leakage Sparse Imputation Benchmark")
    parser.add_argument("--include-exa", action="store_true")
    parser.add_argument("--force-features", action="store_true")
    args = parser.parse_args()
    run_benchmark(include_exa=args.include_exa, force_features=args.force_features)
