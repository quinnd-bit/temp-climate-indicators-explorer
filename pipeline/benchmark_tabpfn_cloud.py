"""Benchmark PriorLabs cloud-hosted TabPFN on the exact R1 3-fold country-series split."""
from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import tabpfn_client
from scipy.optimize import minimize
from sklearn.metrics import f1_score, roc_auc_score

from .benchmark_sparse_imputation import build_strict_oof_features
from .iterate_sparse_round5 import build_round5_augmented_features
from .panel_features import (
    PanelBundle,
    clip_raw_predictions,
    compute_r1_metrics,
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


def _sanitize_X(X: np.ndarray) -> np.ndarray:
    """Keep the 54 generalizable tabular/latent features (drop raw IDs) and map inf -> NaN."""
    X_clean = np.array(X[:, :-2], dtype=np.float32, copy=True)
    X_clean[~np.isfinite(X_clean)] = np.nan
    return X_clean


def _fit_predict_reg_chunked(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_te: np.ndarray,
    seed: int = 0,
    chunk_size: int = 5000,
) -> np.ndarray:
    reg = tabpfn_client.TabPFNRegressor(random_state=seed)
    reg.fit(X_tr, y_tr)
    if len(X_te) <= chunk_size:
        return np.asarray(reg.predict(X_te), dtype=np.float64)
    parts = []
    for start in range(0, len(X_te), chunk_size):
        parts.append(np.asarray(reg.predict(X_te[start : start + chunk_size]), dtype=np.float64))
    return np.concatenate(parts, axis=0)


def _fit_predict_clf_chunked(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_te: np.ndarray,
    seed: int = 0,
    chunk_size: int = 5000,
) -> np.ndarray:
    clf = tabpfn_client.TabPFNClassifier(random_state=seed)
    clf.fit(X_tr, y_tr)
    if len(X_te) <= chunk_size:
        return np.asarray(clf.predict_proba(X_te)[:, 1], dtype=np.float64)
    parts = []
    for start in range(0, len(X_te), chunk_size):
        parts.append(np.asarray(clf.predict_proba(X_te[start : start + chunk_size])[:, 1], dtype=np.float64))
    return np.concatenate(parts, axis=0)


def _stratified_bag_positions(
    tr_idx: np.ndarray,
    rreg_all: np.ndarray,
    reg_bucket_all: np.ndarray,
    max_rows: int = 9000,
    seed: int = 0,
) -> np.ndarray:
    """Sample <= max_rows training positions per bag, preserving 100% of rReg=1 + bucket ratios."""
    n_tr = len(tr_idx)
    if n_tr <= max_rows:
        return np.arange(n_tr, dtype=np.int64)
    rng = np.random.default_rng(seed)
    local_rreg = rreg_all[tr_idx]
    local_bkt = reg_bucket_all[tr_idx]
    must_keep = np.flatnonzero(local_rreg == 1)
    rem_budget = max(0, max_rows - len(must_keep))
    other = np.flatnonzero(local_rreg != 1)
    chosen = [must_keep]
    other_bkts = local_bkt[other]
    for bkt_id in np.unique(other_bkts):
        bkt_pos = other[other_bkts == bkt_id]
        take = max(1, int(round(rem_budget * (len(bkt_pos) / len(other)))))
        take = min(take, len(bkt_pos))
        chosen.append(rng.choice(bkt_pos, size=take, replace=False))
    merged = np.unique(np.concatenate(chosen))
    if len(merged) > max_rows:
        # Trim only from non-rReg=1 rows
        non_r1 = merged[local_rreg[merged] != 1]
        keep_n = max_rows - len(must_keep)
        trimmed = rng.choice(non_r1, size=keep_n, replace=False)
        merged = np.sort(np.concatenate([must_keep, trimmed]))
    return np.sort(merged)


def run_tabpfn_cloud_benchmark(n_bags: int = 3, max_train_rows: int = 9000) -> dict[str, Any]:
    token = os.environ.get("TABPFN_TOKEN", "").strip()
    if not token:
        raise RuntimeError("TABPFN_TOKEN environment variable is required")
    tabpfn_client.set_access_token(token)

    bundle = load_panel_bundle(seed=42, include_exa=False)
    pack = build_round5_augmented_features(bundle, n_inner=4)
    feat_names = pack["feat_names"]
    col = {n: i for i, n in enumerate(feat_names)}

    n_obs = len(bundle.obs_df)
    y_all = bundle.obs_df["z_true"].to_numpy(dtype=np.float64)
    obs_val = bundle.obs_df["obs_val"].to_numpy(dtype=np.float64)
    ind_arr = bundle.obs_df["indicator_id"].to_numpy(dtype=np.int64)
    is_pos = (obs_val > 0).astype(int)
    ccnt_map = bundle.inds.set_index("id")["ccnt"].to_dict()
    nc_arr = np.array([int(ccnt_map[int(i)]) for i in ind_arr], dtype=np.int64)
    rreg_all = np.array([int(bundle.ind_stats[int(i)]["rReg"]) for i in ind_arr], dtype=np.int64)
    hz_all = np.array([int(bundle.ind_stats[int(i)]["hz"]) for i in ind_arr], dtype=np.int64)

    # Exact 4 sparsity/zero regimes used by RegimeSwitching_MetaEnsemble_v3
    reg_bucket = np.where(hz_all == 1, 3, np.where(nc_arr < 12, 2, np.where(nc_arr < 45, 1, 0)))

    oof_best_df = pd.read_parquet(WORK / "oof_sparse_best.parquet")
    if len(oof_best_df) != n_obs:
        raise RuntimeError(f"Expected {n_obs} rows in oof_sparse_best.parquet, got {len(oof_best_df)}")
    r5_z_oof = oof_best_df["z_pred_best"].to_numpy(dtype=np.float64)
    r5_occ_oof = oof_best_df["occ_prob_best"].to_numpy(dtype=np.float64)

    # Also build zero-heavy tuned F1 baseline on R5
    hz_mask = hz_all == 1
    y_zero_hz = (obs_val <= 0).astype(int)

    tab_raw_oof = np.zeros(n_obs, dtype=np.float64)
    tab_asinh_oof = np.zeros(n_obs, dtype=np.float64)
    tab_sparse_raw_oof = np.zeros(n_obs, dtype=np.float64)
    tab_sparse_asinh_oof = np.zeros(n_obs, dtype=np.float64)
    tab_occ_oof = np.array(r5_occ_oof, dtype=np.float64, copy=True)

    sparse_mask_all = (rreg_all == 1) | (nc_arr <= 45)
    t_sparse = 0.0
    t_raw_bag = 0.0
    t_asinh_bag = 0.0
    t_occ = 0.0

    for k in range(3):
        fd = pack["folds"][k]
        tr, te = fd["tr_idx"], fd["te_idx"]
        X_tr = _sanitize_X(fd["X_tr"])
        X_te = _sanitize_X(fd["X_te"])
        y_tr = y_all[tr]
        print(f"\n[Fold {k}] tr={len(tr)}, te={len(te)}, feats={X_tr.shape[1]}")

        # Experiment A: Targeted Sparse Regime (all rReg=1 or ccnt<=45 rows fit within 9k limit!)
        sp_tr_pos = np.flatnonzero(sparse_mask_all[tr])
        sp_te_pos = np.flatnonzero(sparse_mask_all[te])
        if len(sp_tr_pos) > max_train_rows:
            rng_sp = np.random.default_rng(100 + k)
            r1_pos = np.flatnonzero(rreg_all[tr] == 1)
            other_sp = np.flatnonzero((sparse_mask_all[tr]) & (rreg_all[tr] != 1))
            take = max(0, max_train_rows - len(r1_pos))
            sp_tr_pos = np.sort(np.concatenate([r1_pos, rng_sp.choice(other_sp, size=take, replace=False)]))
        t0 = time.time()
        sp_raw_p = _fit_predict_reg_chunked(X_tr[sp_tr_pos], y_tr[sp_tr_pos], X_te[sp_te_pos], seed=10 + k)
        sp_asinh_p = np.sinh(np.clip(_fit_predict_reg_chunked(
            X_tr[sp_tr_pos], np.arcsinh(y_tr[sp_tr_pos]), X_te[sp_te_pos], seed=20 + k
        ), -3.5, 3.5))
        tab_sparse_raw_oof[te[sp_te_pos]] = _clip_z(bundle, te[sp_te_pos], sp_raw_p)
        tab_sparse_asinh_oof[te[sp_te_pos]] = _clip_z(bundle, te[sp_te_pos], sp_asinh_p)
        dt_sp = time.time() - t0
        t_sparse += dt_sp
        print(f"  SparseRegime (tr={len(sp_tr_pos)}, te={len(sp_te_pos)}) done in {dt_sp:.1f}s")

        # Experiment B1: Full-Panel Bagged Raw Z (3 bags x <=9k train)
        t0 = time.time()
        raw_accum = np.zeros(len(te), dtype=np.float64)
        for b_idx in range(n_bags):
            pos_b = _stratified_bag_positions(tr, rreg_all, reg_bucket, max_rows=max_train_rows, seed=42 + k * 10 + b_idx)
            pb = _fit_predict_reg_chunked(X_tr[pos_b], y_tr[pos_b], X_te, seed=42 + b_idx)
            raw_accum += _clip_z(bundle, te, pb) / n_bags
        tab_raw_oof[te] = _clip_z(bundle, te, raw_accum)
        dt_r = time.time() - t0
        t_raw_bag += dt_r
        print(f"  RawZ Bag{n_bags} done in {dt_r:.1f}s")

        # Experiment B2: Full-Panel Bagged arcsinh(Z) (3 bags x <=9k train)
        t0 = time.time()
        asinh_accum = np.zeros(len(te), dtype=np.float64)
        for b_idx in range(n_bags):
            pos_b = _stratified_bag_positions(tr, rreg_all, reg_bucket, max_rows=max_train_rows, seed=77 + k * 10 + b_idx)
            pb = np.sinh(np.clip(_fit_predict_reg_chunked(
                X_tr[pos_b], np.arcsinh(y_tr[pos_b]), X_te, seed=77 + b_idx
            ), -3.5, 3.5))
            asinh_accum += _clip_z(bundle, te, pb) / n_bags
        tab_asinh_oof[te] = _clip_z(bundle, te, asinh_accum)
        dt_a = time.time() - t0
        t_asinh_bag += dt_a
        print(f"  Asinh Bag{n_bags} done in {dt_a:.1f}s")

        # Experiment B3: TabPFNClassifier on Zero-Heavy hz==1 slice
        t0 = time.time()
        hz_tr_pos = np.flatnonzero(hz_all[tr] == 1)
        hz_te_pos = np.flatnonzero(hz_all[te] == 1)
        if len(hz_tr_pos) > max_train_rows:
            rng_hz = np.random.default_rng(200 + k)
            hz_tr_pos = np.sort(rng_hz.choice(hz_tr_pos, size=max_train_rows, replace=False))
        occ_p = _fit_predict_clf_chunked(X_tr[hz_tr_pos], is_pos[tr[hz_tr_pos]], X_te[hz_te_pos], seed=30 + k)
        tab_occ_oof[te[hz_te_pos]] = occ_p
        dt_o = time.time() - t0
        t_occ += dt_o
        print(f"  ZeroHeavy Classifier (tr={len(hz_tr_pos)}, te={len(hz_te_pos)}) done in {dt_o:.1f}s")

    tab_combined_oof = _clip_z(bundle, np.arange(n_obs), 0.5 * tab_raw_oof + 0.5 * tab_asinh_oof)
    # Build Sparse-substituted composite (sparse cells use specialized TabPFN_Sparse; rest use TabPFN_Combined)
    tab_sparse_combo_raw_asinh = _clip_z(bundle, np.arange(n_obs), 0.5 * tab_sparse_raw_oof + 0.5 * tab_sparse_asinh_oof)
    tab_hybrid_oof = np.where(sparse_mask_all, tab_sparse_combo_raw_asinh, tab_combined_oof)
    tab_hybrid_oof = _clip_z(bundle, np.arange(n_obs), tab_hybrid_oof)

    # Blend occurrence probability cleanly (R5 + TabPFNClassifier) on hz==1 slice
    occ_blend_oof = np.array(r5_occ_oof, dtype=np.float64, copy=True)
    for k in range(3):
        tr_hz = (bundle.folds != k) & hz_mask
        te_hz = (bundle.folds == k) & hz_mask
        best_a, best_auc = 0.0, -1.0
        for alpha in np.linspace(0.0, 1.0, 21):
            p_mix = (1.0 - alpha) * r5_occ_oof[tr_hz] + alpha * tab_occ_oof[tr_hz]
            auc = roc_auc_score(is_pos[tr_hz], p_mix)
            if auc > best_auc:
                best_auc, best_a = auc, float(alpha)
        occ_blend_oof[te_hz] = (1.0 - best_a) * r5_occ_oof[te_hz] + best_a * tab_occ_oof[te_hz]

    def tuned_zero_f1(occ_probs: np.ndarray) -> float:
        th_oof = np.full(n_obs, 0.5)
        for k in range(3):
            tr_hz = (bundle.folds != k) & hz_mask
            te_hz = (bundle.folds == k) & hz_mask
            best_th, best_f1 = 0.5, -1.0
            for th in np.linspace(0.20, 0.80, 25):
                f1 = f1_score(y_zero_hz[tr_hz], (occ_probs[tr_hz] < th).astype(int), zero_division=0)
                if f1 > best_f1:
                    best_f1, best_th = f1, float(th)
            th_oof[te_hz] = best_th
        return round(float(f1_score(y_zero_hz[hz_mask], (occ_probs[hz_mask] < th_oof[hz_mask]).astype(int), zero_division=0)), 4)

    # Experiment C: Strict Nested OOF Regime-Switching Meta-Ensemble (R5_MetaEnsemble_v3 + TabPFN Cloud variants)
    M_full = np.column_stack([r5_z_oof, tab_raw_oof, tab_asinh_oof])
    M_sp = np.column_stack([r5_z_oof, tab_raw_oof, tab_asinh_oof, tab_sparse_raw_oof, tab_sparse_asinh_oof])
    labels_full = ["R5_MetaEnsemble_v3", "TabPFN_Cloud_RawZ_Bag3", "TabPFN_Cloud_Asinh_Bag3"]
    labels_sp = labels_full + ["TabPFN_Cloud_SparseRawZ", "TabPFN_Cloud_SparseAsinh"]

    nested_blend_oof = np.zeros(n_obs, dtype=np.float64)
    blend_weights_by_fold: dict[str, dict[str, dict[str, float]]] = {}
    for k in range(3):
        tr_m = bundle.folds != k
        te_m = bundle.folds == k
        wf: dict[str, dict[str, float]] = {}
        for rg in (0, 1, 2, 3):
            m_tr = tr_m & (reg_bucket == rg)
            m_te = te_m & (reg_bucket == rg)
            use_sp = rg in (1, 2)
            Mat = M_sp if use_sp else M_full
            lbls = labels_sp if use_sp else labels_full
            Xb, yb = Mat[m_tr], y_all[m_tr]
            nm = Xb.shape[1]
            res = minimize(
                lambda w: np.mean(np.abs(Xb @ w - yb)) + 0.005 * np.sum(w * w),
                np.full(nm, 1.0 / nm),
                bounds=[(0.0, 1.0)] * nm,
                constraints={"type": "eq", "fun": lambda w: np.sum(w) - 1.0},
                method="SLSQP",
            )
            w = res.x / np.sum(res.x) if res.success else np.array([1.0] + [0.0] * (nm - 1))
            nested_blend_oof[m_te] = Mat[m_te] @ w
            wf[f"bucket_{rg}"] = {lbl: round(float(wv), 4) for lbl, wv in zip(lbls, w) if wv > 0.005}
        blend_weights_by_fold[f"fold_{k}"] = wf
    nested_blend_oof = _clip_z(bundle, np.arange(n_obs), nested_blend_oof)

    # Evaluate all candidates using identical compute_r1_metrics
    candidates = [
        ("R5_MetaEnsemble_v3_Baseline", r5_z_oof, r5_occ_oof, 0.2),
        ("TabPFN_Cloud_RawZ_Bag3", tab_raw_oof, tab_occ_oof, t_raw_bag),
        ("TabPFN_Cloud_Asinh_Bag3", tab_asinh_oof, tab_occ_oof, t_asinh_bag),
        ("TabPFN_Cloud_Combined", tab_combined_oof, tab_occ_oof, t_raw_bag + t_asinh_bag),
        ("TabPFN_Cloud_HybridSparse", tab_hybrid_oof, tab_occ_oof, t_raw_bag + t_asinh_bag + t_sparse),
        ("R5_Plus_TabPFN_NestedBlend", nested_blend_oof, occ_blend_oof, t_raw_bag + t_asinh_bag + t_sparse + t_occ),
    ]

    summary_rows = []
    for name, z_p, o_p, sec in candidates:
        m = compute_r1_metrics(bundle.obs_df, z_p, o_p, bundle.ind_stats, fit_sec=sec)
        m["Zero_F1_calibrated"] = tuned_zero_f1(o_p)
        m["model"] = name
        # Also report sparse-subset (rReg=1 or ccnt<=45) MAE directly
        m["sparse_subset_MAE"] = round(float(np.mean(np.abs(z_p[sparse_mask_all] - y_all[sparse_mask_all]))), 4)
        summary_rows.append(m)

    # Dedicated sparse-regime standalone MAE (on sparse_mask_all rows only)
    r5_sp_mae = float(np.mean(np.abs(r5_z_oof[sparse_mask_all] - y_all[sparse_mask_all])))
    tab_sp_mae = float(np.mean(np.abs(tab_sparse_combo_raw_asinh[sparse_mask_all] - y_all[sparse_mask_all])))
    r1_only_mask = rreg_all == 1
    tab_sp_r1_mae = float(np.mean(np.abs(tab_sparse_combo_raw_asinh[r1_only_mask] - y_all[r1_only_mask])))

    oof_save = bundle.obs_df[["indicator_id", "iso3", "year", "obs_val", "z_true", "fold"]].copy()
    oof_save["r5_z_pred"] = r5_z_oof
    oof_save["tabpfn_raw_z"] = tab_raw_oof
    oof_save["tabpfn_asinh_z"] = tab_asinh_oof
    oof_save["tabpfn_combined_z"] = tab_combined_oof
    oof_save["tabpfn_occ_prob"] = tab_occ_oof
    oof_save["occ_blend_prob"] = occ_blend_oof
    oof_save["nested_blend_z"] = nested_blend_oof
    oof_save.loc[sparse_mask_all, "tabpfn_sparse_z"] = tab_sparse_combo_raw_asinh[sparse_mask_all]
    oof_save.to_parquet(WORK / "oof_tabpfn_cloud.parquet", index=False)

    usage_after = tabpfn_client.get_api_usage()
    report = {
        "benchmark": "R1_CountrySeries_3Fold_TabPFN_Cloud",
        "model_version": "TabPFN_Cloud_v4",
        "n_bags": n_bags,
        "max_train_rows": max_train_rows,
        "sparse_subset_comparison": {
            "n_cells_rReg1_or_ccnt_le_45": int(np.sum(sparse_mask_all)),
            "R5_MetaEnsemble_v3_MAE": round(r5_sp_mae, 4),
            "TabPFN_SparseRegime_MAE": round(tab_sp_mae, 4),
            "TabPFN_SparseRegime_r1_screening_MAE": round(tab_sp_r1_mae, 4),
        },
        "nested_blend_weights": blend_weights_by_fold,
        "results": summary_rows,
        "api_usage": str(usage_after),
    }
    out_json = BENCH / "tabpfn_cloud_benchmark.json"
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("\n=== TabPFN Cloud vs Production R5 MetaEnsemble_v3 (3-Fold R1 OOF, 45,257 cells) ===")
    for row in summary_rows:
        print(
            f"  {row['model']:28s} MAE={row['cell_z_MAE']:.4f}  r0={row['r0_full_panel_MAE']:.4f}  "
            f"r1={row['r1_screening_MAE']:.4f}  macro={row['macro_ind_z_MAE']:.4f}  "
            f"zeroMAE={row['ZeroHeavy_z_MAE']:.4f}  spSub={row['sparse_subset_MAE']:.4f}  "
            f"OccAUC={row['Occ_AUROC']:.4f}  ZeroF1*={row['Zero_F1_calibrated']:.4f}  t={row['fit_sec']:.1f}s"
        )
    print(f"API usage after run: {usage_after}")
    return report


if __name__ == "__main__":
    run_tabpfn_cloud_benchmark()
