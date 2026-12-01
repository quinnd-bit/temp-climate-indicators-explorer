"""Step 3 Round 5: Multi-resolution latent + entity-aware + sparse-specialized imputation iteration."""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
from catboost import CatBoostClassifier, CatBoostRegressor
from scipy.optimize import minimize
from sklearn.metrics import f1_score

from .benchmark_sparse_imputation import build_strict_oof_features
from .panel_features import (
    PanelBundle,
    YEARS,
    clip_raw_predictions,
    compute_r1_metrics,
    fit_temporal_als,
    load_panel_bundle,
    z_to_raw,
)

ROOT = Path(__file__).resolve().parent.parent
WORK = ROOT / ".work"
BENCH = ROOT / "benchmarks"


def _clip_z(bundle: PanelBundle, eval_idx: np.ndarray, z_pred: np.ndarray) -> np.ndarray:
    ind_arr = bundle.obs_df.iloc[eval_idx]["indicator_id"].to_numpy(dtype=np.int64)
    raw = z_to_raw(z_pred, ind_arr, bundle.ind_stats)
    _, clipped_z = clip_raw_predictions(raw, ind_arr, bundle.ind_stats)
    return clipped_z


def build_round5_augmented_features(bundle: PanelBundle, n_inner: int = 4) -> dict[str, Any]:
    """Augment strict R1 features with multi-resolution ALS (d=10, d=48), latent U/V coords, and entity IDs."""
    cache_file = WORK / "r5_aug_features.npz"
    base_pack = build_strict_oof_features(bundle, n_inner=n_inner, force=False)
    if cache_file.exists():
        d = np.load(cache_file, allow_pickle=False)
        feat_names = json.loads((WORK / "r5_feat_names.json").read_text())
        out = {}
        for k in range(3):
            out[k] = {
                "tr_idx": base_pack["folds"][k]["tr_idx"],
                "te_idx": base_pack["folds"][k]["te_idx"],
                "X_tr": d[f"X_tr_{k}"],
                "X_te": d[f"X_te_{k}"],
            }
        return {"feat_names": feat_names, "folds": out, "base_names": base_pack["feat_names"]}

    t0 = time.time()
    rng = np.random.default_rng(123)
    obs_df = bundle.obs_df
    n_c, n_y, n_j = len(bundle.sovereigns), len(YEARS), len(bundle.ind_ids)
    N = n_c * n_y

    # Exact same inner split as benchmark_sparse_imputation so zero leakage aligns 1:1
    series_df = obs_df[["indicator_id", "iso3", "fold"]].drop_duplicates().copy()
    series_df["_rnd"] = rng.random(len(series_df))
    series_df = series_df.sort_values(["fold", "indicator_id", "_rnd"]).reset_index(drop=True)
    series_df["subfold"] = series_df.groupby(["fold", "indicator_id"]).cumcount() % n_inner
    sf_map = dict(zip(zip(series_df["indicator_id"], series_df["iso3"]), series_df["subfold"]))
    obs_sf = np.array([sf_map[(int(i), str(c))] for i, c in zip(obs_df["indicator_id"], obs_df["iso3"])], dtype=np.int32)

    extra_names = [
        "als_low_d10", "als_high_d48", "eb_peer_hierarchy",
        "u0", "u1", "u2", "u3", "v0", "v1", "v2", "v3",
        "ind_col_id", "iso_idx_id",
    ]
    base_names = base_pack["feat_names"]
    col_b = {n: i for i, n in enumerate(base_names)}
    full_names = base_names + extra_names

    def compute_extra(tr_mask_global: np.ndarray, ev_idx: np.ndarray, X_base_ev: np.ndarray) -> np.ndarray:
        tr_sub = obs_df.iloc[tr_mask_global]
        c_arr = tr_sub["iso3"].map(bundle.iso_to_idx).to_numpy(dtype=np.int32)
        y_arr = tr_sub["year"].to_numpy(dtype=np.int32) - 2015
        j_arr = tr_sub["indicator_id"].map(bundle.ind_to_col).to_numpy(dtype=np.int32)
        z_tr = tr_sub["z_true"].to_numpy(dtype=np.float64)

        Y = np.zeros((N, n_j), dtype=np.float64)
        M = np.zeros((N, n_j), dtype=bool)
        Y[c_arr * n_y + y_arr, j_arr] = z_tr
        M[c_arr * n_y + y_arr, j_arr] = True

        Y_asinh = np.where(M, np.arcsinh(Y), 0.0)
        p10_a, U10, V10 = fit_temporal_als(
            Y_asinh, M, rank=10, n_iters=9, lam_u=0.14, lam_v=0.22, lam_temp=0.65,
            huber_delta=None, n_countries=n_c, n_years=n_y, seed=31,
        )
        p10 = np.clip(np.sinh(np.clip(p10_a, -3.5, 3.5)), -12.0, 12.0)

        p48_a, _, _ = fit_temporal_als(
            Y_asinh, M, rank=44, n_iters=9, lam_u=0.07, lam_v=0.11, lam_temp=0.40,
            huber_delta=1.4, n_countries=n_c, n_years=n_y, seed=71,
        )
        p48 = np.clip(np.sinh(np.clip(p48_a, -3.5, 3.5)), -12.0, 12.0)

        ev = obs_df.iloc[ev_idx]
        ev_c = ev["iso3"].map(bundle.iso_to_idx).to_numpy(dtype=np.int32)
        ev_t = ev["year"].to_numpy(dtype=np.int32) - 2015
        ev_j = ev["indicator_id"].map(bundle.ind_to_col).to_numpy(dtype=np.int32)
        row_ev = ev_c * n_y + ev_t

        ext = np.empty((len(ev_idx), len(extra_names)), dtype=np.float32)
        ext[:, 0] = p10[row_ev, ev_j]
        ext[:, 1] = p48[row_ev, ev_j]

        # Empirical-Bayes smoothed hierarchical estimate
        parts = [
            (np.nan_to_num(X_base_ev[:, col_b["sub_yr_med"]], nan=0.0), np.isfinite(X_base_ev[:, col_b["sub_yr_med"]]), 2.5),
            (np.nan_to_num(X_base_ev[:, col_b["reg_yr_med"]], nan=0.0), np.isfinite(X_base_ev[:, col_b["reg_yr_med"]]), 1.6),
            (np.nan_to_num(X_base_ev[:, col_b["inc_yr_med"]], nan=0.0), np.isfinite(X_base_ev[:, col_b["inc_yr_med"]]), 1.4),
            (np.nan_to_num(X_base_ev[:, col_b["regime_yr_med"]], nan=0.0), np.isfinite(X_base_ev[:, col_b["regime_yr_med"]]), 1.5),
            (np.nan_to_num(X_base_ev[:, col_b["knn5_z"]], nan=0.0), np.isfinite(X_base_ev[:, col_b["knn5_z"]]), 2.2),
            (np.nan_to_num(X_base_ev[:, col_b["ind_tr_med"]], nan=0.0), np.isfinite(X_base_ev[:, col_b["ind_tr_med"]]), 0.8),
        ]
        num = np.zeros(len(ev_idx), dtype=np.float64)
        den = np.zeros(len(ev_idx), dtype=np.float64)
        for vals, mask_v, w in parts:
            num += np.where(mask_v, w * vals, 0.0)
            den += np.where(mask_v, w, 0.0)
        ext[:, 2] = (num / np.maximum(den, 1e-6)).astype(np.float32)

        ext[:, 3:7] = U10[row_ev, :4]
        ext[:, 7:11] = V10[ev_j, :4]
        ext[:, 11] = ev_j.astype(np.float32)
        ext[:, 12] = ev_c.astype(np.float32)
        return ext

    folds_out = {}
    save_dict = {}
    for k in range(3):
        fd = base_pack["folds"][k]
        tr_idx, te_idx = fd["tr_idx"], fd["te_idx"]
        tr_mask = bundle.folds != k

        ext_te = compute_extra(tr_mask, te_idx, fd["X_te"])
        X_te_aug = np.hstack([fd["X_te"], ext_te])

        ext_tr = np.empty((len(tr_idx), len(extra_names)), dtype=np.float32)
        tr_sf = obs_sf[tr_idx]
        for s in range(n_inner):
            loc_m = tr_sf == s
            ext_tr[loc_m] = compute_extra(tr_mask & (obs_sf != s), tr_idx[loc_m], fd["X_tr"][loc_m])
        X_tr_aug = np.hstack([fd["X_tr"], ext_tr])

        folds_out[k] = {"tr_idx": tr_idx, "te_idx": te_idx, "X_tr": X_tr_aug, "X_te": X_te_aug}
        save_dict[f"X_tr_{k}"] = X_tr_aug
        save_dict[f"X_te_{k}"] = X_te_aug
        print(f"  Round 5 augmented features fold {k}: shape={X_tr_aug.shape} ({time.time()-t0:.1f}s)")

    np.savez_compressed(cache_file, **save_dict)
    (WORK / "r5_feat_names.json").write_text(json.dumps(full_names), encoding="utf-8")
    return {"feat_names": full_names, "folds": folds_out, "base_names": base_names}


def run_round5() -> dict[str, Any]:
    bundle = load_panel_bundle(seed=42, include_exa=False)
    pack = build_round5_augmented_features(bundle, n_inner=4)
    feat_names = pack["feat_names"]
    col = {n: i for i, n in enumerate(feat_names)}
    cat_cols = ["dom", "rReg", "hz", "gUb", "reg", "sub", "inc", "regime_2025", "ind_col_id", "iso_idx_id"]
    n_obs = len(bundle.obs_df)
    y_all = bundle.obs_df["z_true"].to_numpy(dtype=np.float64)
    obs_val = bundle.obs_df["obs_val"].to_numpy(dtype=np.float64)
    ind_arr = bundle.obs_df["indicator_id"].to_numpy(dtype=np.int64)
    is_pos = (obs_val > 0).astype(int)
    z_zero_all = np.array([-bundle.ind_stats[int(i)]["mu"] / bundle.ind_stats[int(i)]["sd"] for i in ind_arr])
    hz_all = np.array([bundle.ind_stats[int(i)]["hz"] for i in ind_arr])
    rreg_all = np.array([bundle.ind_stats[int(i)]["rReg"] for i in ind_arr])
    nc_arr = np.array([bundle.obs_df["indicator_id"].map(bundle.inds.set_index("id")["ccnt"].to_dict())])[0]

    def prep_df(X: np.ndarray, for_cb: bool = False) -> pd.DataFrame:
        df = pd.DataFrame(X, columns=feat_names)
        for c in cat_cols:
            if for_cb:
                df[c] = np.nan_to_num(df[c], nan=-1).astype(int).astype(str)
            else:
                df[c] = pd.Categorical(np.nan_to_num(df[c], nan=-1).astype(int))
        return df

    preds = {
        "R5_LightGBM_Aug_L1": np.zeros(n_obs),
        "R5_LightGBM_Asinh_Stab": np.zeros(n_obs),
        "R5_CatBoost_Aug_MAE": np.zeros(n_obs),
        "R5_XGBoost_Aug_L1": np.zeros(n_obs),
        "R5_SparseRegime_LGBM": np.zeros(n_obs),
    }
    occ_r5 = np.zeros(n_obs)
    pos_r5 = np.zeros(n_obs)
    times = {k: 0.0 for k in preds}
    t_hurdle = 0.0

    for k in range(3):
        fd = pack["folds"][k]
        tr, te = fd["tr_idx"], fd["te_idx"]
        df_tr = prep_df(fd["X_tr"], for_cb=False)
        df_te = prep_df(fd["X_te"], for_cb=False)

        # 1. LightGBM Augmented Direct L1
        t0 = time.time()
        m1 = lgb.LGBMRegressor(
            objective="regression_l1", n_estimators=1400, learning_rate=0.03,
            num_leaves=72, min_child_samples=20, subsample=0.82, subsample_freq=1,
            colsample_bytree=0.75, reg_alpha=0.8, reg_lambda=2.0, random_state=42 + k, n_jobs=-1, verbosity=-1,
        )
        m1.fit(df_tr, y_all[tr])
        preds["R5_LightGBM_Aug_L1"][te] = _clip_z(bundle, te, m1.predict(df_te))
        times["R5_LightGBM_Aug_L1"] += time.time() - t0

        # 2. LightGBM Variance-Stabilized asinh(z) Target (tames skewed heavy tails!)
        t0 = time.time()
        m2 = lgb.LGBMRegressor(
            objective="regression_l1", n_estimators=1400, learning_rate=0.03,
            num_leaves=72, min_child_samples=20, subsample=0.82, subsample_freq=1,
            colsample_bytree=0.75, reg_alpha=0.8, reg_lambda=2.0, random_state=77 + k, n_jobs=-1, verbosity=-1,
        )
        m2.fit(df_tr, np.arcsinh(y_all[tr]))
        p_asinh = np.sinh(np.clip(m2.predict(df_te), -3.5, 3.5))
        preds["R5_LightGBM_Asinh_Stab"][te] = _clip_z(bundle, te, p_asinh)
        times["R5_LightGBM_Asinh_Stab"] += time.time() - t0

        # 3. CatBoost Augmented MAE with entity + domain categoricals
        t0 = time.time()
        df_tr_cb = prep_df(fd["X_tr"], for_cb=True)
        df_te_cb = prep_df(fd["X_te"], for_cb=True)
        cb = CatBoostRegressor(
            loss_function="MAE", iterations=1100, learning_rate=0.045, depth=7,
            l2_leaf_reg=4.5, random_seed=42 + k, thread_count=-1, verbose=0,
        )
        cb.fit(df_tr_cb, y_all[tr], cat_features=cat_cols)
        preds["R5_CatBoost_Aug_MAE"][te] = _clip_z(bundle, te, cb.predict(df_te_cb))
        times["R5_CatBoost_Aug_MAE"] += time.time() - t0

        # 4. XGBoost Augmented L1
        t0 = time.time()
        xm = xgb.XGBRegressor(
            objective="reg:absoluteerror", tree_method="hist", n_estimators=1100, learning_rate=0.03,
            max_depth=7, min_child_weight=18, subsample=0.82, colsample_bytree=0.75,
            reg_alpha=0.8, reg_lambda=2.5, enable_categorical=True, max_cat_to_onehot=8,
            random_state=42 + k, n_jobs=-1,
        )
        xm.fit(df_tr, y_all[tr])
        preds["R5_XGBoost_Aug_L1"][te] = _clip_z(bundle, te, xm.predict(df_te))
        times["R5_XGBoost_Aug_L1"] += time.time() - t0

        # 5. Specialized Sparse-Regime LightGBM (trained with 3x sample weights on <= 45-country indicators!)
        t0 = time.time()
        sw = np.where(fd["X_tr"][:, col["ind_tr_nc"]] <= 35, 3.5, 1.0)
        ms = lgb.LGBMRegressor(
            objective="regression_l1", n_estimators=1300, learning_rate=0.028,
            num_leaves=56, min_child_samples=15, subsample=0.82, subsample_freq=1,
            colsample_bytree=0.75, reg_alpha=1.2, reg_lambda=3.5, random_state=99 + k, n_jobs=-1, verbosity=-1,
        )
        ms.fit(df_tr, y_all[tr], sample_weight=sw)
        preds["R5_SparseRegime_LGBM"][te] = _clip_z(bundle, te, ms.predict(df_te))
        times["R5_SparseRegime_LGBM"] += time.time() - t0

        # 6. Enhanced Two-Stage Hurdle Classifier + Positive Regressor with entity features
        t0 = time.time()
        clf = lgb.LGBMClassifier(
            n_estimators=900, learning_rate=0.035, num_leaves=48, min_child_samples=15,
            subsample=0.8, subsample_freq=1, colsample_bytree=0.75, random_state=42 + k, n_jobs=-1, verbosity=-1,
        )
        clf.fit(df_tr, is_pos[tr])
        occ_r5[te] = clf.predict_proba(df_te)[:, 1]
        pos_mask = is_pos[tr] == 1
        rp = lgb.LGBMRegressor(
            objective="regression_l1", n_estimators=1000, learning_rate=0.03,
            num_leaves=56, min_child_samples=15, subsample=0.8, subsample_freq=1,
            colsample_bytree=0.75, random_state=55 + k, n_jobs=-1, verbosity=-1,
        )
        rp.fit(df_tr.iloc[pos_mask], y_all[tr[pos_mask]])
        pos_r5[te] = _clip_z(bundle, te, rp.predict(df_te))
        t_hurdle += time.time() - t0

    two_part_r5 = _clip_z(bundle, np.arange(n_obs), occ_r5 * pos_r5 + (1.0 - occ_r5) * z_zero_all)

    # Tune Zero_F1 probability cutoff out-of-fold on hz==1 slice to maximize Zero_F1 properly
    best_thresh_oof = np.full(n_obs, 0.5)
    hz_mask = hz_all == 1
    y_zero_hz = (obs_val <= 0).astype(int)
    for k in range(3):
        tr_hz = (bundle.folds != k) & hz_mask
        te_hz = (bundle.folds == k) & hz_mask
        best_th, best_f1 = 0.5, -1.0
        for th in np.linspace(0.25, 0.75, 21):
            f1 = f1_score(y_zero_hz[tr_hz], (occ_r5[tr_hz] < th).astype(int), zero_division=0)
            if f1 > best_f1:
                best_f1, best_th = f1, th
        best_thresh_oof[te_hz] = best_th

    # Load previous best OOF models if available and build MetaEnsemble_v3 across R2..R5!
    lb_path = BENCH / "sparse_imputation_leaderboard.json"
    lb_prev = json.loads(lb_path.read_text()) if lb_path.exists() else {"leaderboard": []}

    new_models: dict[str, dict[str, Any]] = {}
    for nm, zp in preds.items():
        new_models[nm] = {
            "round": "R5_MultiResAugmented",
            "metrics": compute_r1_metrics(bundle.obs_df, zp, occ_r5, bundle.ind_stats, fit_sec=times[nm]),
            "z_oof": zp,
        }
    new_models["R5_TwoStage_Hurdle"] = {
        "round": "R5_MultiResAugmented",
        "metrics": compute_r1_metrics(bundle.obs_df, two_part_r5, occ_r5, bundle.ind_stats, fit_sec=t_hurdle),
        "z_oof": two_part_r5,
    }

    # Include R2/R4 top OOF if we load or blend new_models cleanly via OOF SLSQP by 4 sparsity regimes!
    oof_prev_path = WORK / "oof_sparse_best.parquet"
    M_cols = [new_models[m]["z_oof"] for m in new_models]
    m_labels = list(new_models.keys())
    if oof_prev_path.exists():
        prev_df = pd.read_parquet(oof_prev_path)
        if len(prev_df) == n_obs:
            M_cols.append(prev_df["z_pred_best"].to_numpy(dtype=np.float64))
            m_labels.append("R4_MetaEnsemble_v2")
    M_all = np.column_stack(M_cols)

    # 4 regimes: 0=dense(>40c), 1=medium(10..40c), 2=ultra-sparse(<10c / rReg=1), 3=hurdle(hz=1)
    reg_bucket = np.where(hz_all == 1, 3, np.where(nc_arr < 12, 2, np.where(nc_arr < 45, 1, 0)))
    meta_v3 = np.zeros(n_obs, dtype=np.float64)
    weights_f0: dict[str, dict[str, float]] = {}

    for k in range(3):
        tr_m = bundle.folds != k
        te_m = bundle.folds == k
        for rg in (0, 1, 2, 3):
            m_tr = tr_m & (reg_bucket == rg)
            m_te = te_m & (reg_bucket == rg)
            if not np.any(m_te):
                continue
            Xb, yb = M_all[m_tr], y_all[m_tr]
            nm = Xb.shape[1]
            res = minimize(
                lambda w: np.mean(np.abs(Xb @ w - yb)) + 0.01 * np.sum(w * w),
                np.full(nm, 1.0 / nm),
                bounds=[(0.0, 1.0)] * nm,
                constraints={"type": "eq", "fun": lambda w: np.sum(w) - 1.0},
                method="SLSQP",
            )
            w = res.x / np.sum(res.x) if res.success else np.full(nm, 1.0 / nm)
            meta_v3[m_te] = M_all[m_te] @ w
            if k == 0:
                weights_f0[f"bucket_{rg}"] = {lbl: round(float(wv), 4) for lbl, wv in zip(m_labels, w) if wv > 0.01}

    meta_v3 = _clip_z(bundle, np.arange(n_obs), meta_v3)
    # Compute tuned Zero_F1 directly alongside standard metrics
    m_v3 = compute_r1_metrics(bundle.obs_df, meta_v3, occ_r5, bundle.ind_stats, fit_sec=0.2)
    zero_f1_tuned = float(f1_score(y_zero_hz[hz_mask], (occ_r5[hz_mask] < best_thresh_oof[hz_mask]).astype(int), zero_division=0))
    m_v3["Zero_F1_calibrated"] = round(zero_f1_tuned, 4)

    new_models["RegimeSwitching_MetaEnsemble_v3"] = {
        "round": "R5_MultiResAugmented",
        "metrics": m_v3,
        "z_oof": meta_v3,
        "weights_fold0": weights_f0,
    }

    print("\n=== Round 5: Multi-Resolution + Entity-Aware + Sparse-Regime Leaderboard ===")
    for name, obj in new_models.items():
        m = obj["metrics"]
        print(
            f"  {name:34s} MAE={m['cell_z_MAE']:.4f}  RMSE={m['cell_z_RMSE']:.4f}  "
            f"macroMAE={m['macro_ind_z_MAE']:.4f}  r1MAE={m['r1_screening_MAE']:.4f}  "
            f"zeroMAE={m['ZeroHeavy_z_MAE']:.4f}  OccAUROC={m['Occ_AUROC']}  ZeroF1={m['Zero_F1']}  rho={m['mean_Spearman_rho']:.4f}"
        )
    print(f"  Calibrated Hurdle Zero_F1 on Meta_v3 = {zero_f1_tuned:.4f}")

    # Update leaderboard JSON cleanly
    existing = {r["model"]: r for r in lb_prev.get("leaderboard", [])}
    for name, obj in new_models.items():
        row = {"model": name, "round": obj["round"], **obj["metrics"]}
        if "weights_fold0" in obj:
            row["weights_fold0"] = obj["weights_fold0"]
        existing[name] = row
    all_rows = sorted(existing.values(), key=lambda r: r["cell_z_MAE"])
    lb_prev["best_model"] = all_rows[0]
    lb_prev["leaderboard"] = all_rows
    lb_path.write_text(json.dumps(lb_prev, indent=2), encoding="utf-8")

    # Save best R5 OOF
    best_name = max(new_models.keys(), key=lambda nm: -new_models[nm]["metrics"]["cell_z_MAE"])
    oof_out = bundle.obs_df[["indicator_id", "iso3", "year", "obs_val", "z_true", "fold"]].copy()
    oof_out["z_pred_best"] = new_models[best_name]["z_oof"]
    oof_out["occ_prob_best"] = occ_r5
    oof_out.to_parquet(WORK / "oof_sparse_best.parquet", index=False)
    print(f"\nROUND 5 WINNER: {all_rows[0]['model']} -> cell_z_MAE={all_rows[0]['cell_z_MAE']}, RMSE={all_rows[0]['cell_z_RMSE']}, macroMAE={all_rows[0]['macro_ind_z_MAE']}, rho={all_rows[0]['mean_Spearman_rho']}")
    return lb_prev


if __name__ == "__main__":
    run_round5()
