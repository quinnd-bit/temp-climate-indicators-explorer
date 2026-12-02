"""Zero-leakage feature engineering, fold-safe ALS matrix completion, and R1 metric suite."""
from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import f1_score, roc_auc_score

WORK = Path(__file__).resolve().parent.parent / ".work"
YEARS = list(range(2015, 2027))


@dataclass
class PanelBundle:
    panel: pd.DataFrame          # 653 inds x 195 sovs x 2015..2026
    obs_df: pd.DataFrame         # observed rows only (with z_true, fold)
    inds: pd.DataFrame           # 653 indicator metadata rows
    countries: pd.DataFrame      # 195 sovereign metadata + 2025 regime/coords
    ind_ids: list[int]
    ind_to_col: dict[int, int]
    sovereigns: list[str]
    iso_to_idx: dict[str, int]
    ind_stats: dict[int, dict[str, Any]]
    folds: np.ndarray            # fold id per obs_df row (0, 1, 2)


def load_panel_bundle(seed: int = 42, include_exa: bool = False) -> PanelBundle:
    inds_all = pd.read_parquet(WORK / "indicators.parquet")
    inds = inds_all[inds_all["rReg"].isin([0, 1])].sort_values("id").reset_index(drop=True)
    countries_all = pd.read_parquet(WORK / "countries.parquet")
    pts = pd.read_parquet(WORK / "points_2025.parquet")
    pts_cols = [c for c in ["iso3", "regime_primary", "x_pumap2d", "y_pumap2d"] if c in pts.columns]
    countries = countries_all[countries_all["iso3"] != "TWN"].copy()
    if pts_cols:
        countries = countries.merge(pts[pts_cols].drop_duplicates("iso3"), on="iso3", how="left")
    countries["regime"] = countries.get("regime_primary", pd.Series(-1, index=countries.index)).fillna(-1).astype(int)
    countries = countries.sort_values("iso3").reset_index(drop=True)

    panel = pd.read_parquet(WORK / "panel_653.parquet")
    if include_exa and (WORK / "exa_2026_observations.parquet").exists():
        exa = pd.read_parquet(WORK / "exa_2026_observations.parquet")
        if len(exa):
            exa_sub = exa[exa["indicator_id"].isin(set(inds["id"])) & exa["iso3"].isin(set(countries["iso3"])) & exa["year"].between(2015, 2026)]
            if len(exa_sub):
                key_map = {(int(r.indicator_id), str(r.iso3), int(r.year)): float(r.val) for r in exa_sub.itertuples()}
                # Vectorized update on unobserved cells
                keys = list(zip(panel["indicator_id"].astype(int), panel["iso3"].astype(str), panel["year"].astype(int)))
                for idx, k in enumerate(keys):
                    if k in key_map and not panel.at[idx, "is_obs"] and not panel.at[idx, "inapplicable"]:
                        panel.at[idx, "obs_val"] = key_map[k]
                        panel.at[idx, "is_obs"] = True

    ind_ids = inds["id"].astype(int).tolist()
    ind_to_col = {iid: j for j, iid in enumerate(ind_ids)}
    sovereigns = countries["iso3"].astype(str).tolist()
    iso_to_idx = {iso: i for i, iso in enumerate(sovereigns)}

    # Indicator statistics & physical bounds
    obs_raw = pd.read_parquet(WORK / "observations.parquet")
    global_max = obs_raw[obs_raw["iso3"] == "GLOBAL"].groupby("indicator_id")["val"].max().to_dict()

    obs_mask = panel["is_obs"].to_numpy()
    obs_df = panel.loc[obs_mask].copy().reset_index(drop=True)

    ind_stats: dict[int, dict[str, Any]] = {}
    grp = obs_df.groupby("indicator_id")["obs_val"]
    means = grp.mean().to_dict()
    stds = grp.std(ddof=0).to_dict()
    mins = grp.min().to_dict()
    maxs = grp.max().to_dict()
    zeros = obs_df.groupby("indicator_id")["obs_val"].apply(lambda s: float((s == 0).mean())).to_dict()
    skews = grp.skew().to_dict()

    for r in inds.itertuples():
        iid = int(r.id)
        mu = float(means.get(iid, 0.0))
        sd = float(stds.get(iid, 1.0))
        if not np.isfinite(sd) or sd < 1e-8:
            sd = max(1e-6, abs(mu) * 0.1, 1.0)
        unit_s = str(r.unit if pd.notna(r.unit) else "").lower()
        name_s = str(r.name).lower()
        is_pct = ("%" in unit_s or "percent" in unit_s) and not any(
            tok in name_s for tok in ("change", "growth", "anomaly", "delta", "difference", "rate")
        )
        obs_min = float(mins.get(iid, 0.0))
        is_nonneg = is_pct or (
            obs_min >= 0.0
            and not any(tok in name_s for tok in ("anomaly", "change", "net", "flux", "balance", "diff", "growth", "latitude", "longitude"))
        )
        lo_bound = 0.0 if is_nonneg else -np.inf
        hi_bound = 100.0 if is_pct else np.inf
        if int(r.gUb or 0) == 1 and iid in global_max and np.isfinite(global_max[iid]):
            hi_bound = min(hi_bound, float(global_max[iid]) * 1.05)

        ind_stats[iid] = {
            "mu": mu,
            "sd": sd,
            "obs_min": obs_min,
            "obs_max": float(maxs.get(iid, 0.0)),
            "zero_rate": float(zeros.get(iid, 0.0)),
            "skew": float(skews.get(iid, 0.0)) if np.isfinite(skews.get(iid, 0.0)) else 0.0,
            "lo_bound": lo_bound,
            "hi_bound": hi_bound,
            "hz": int(r.hz or 0),
            "zr": float(r.zr or 0.0),
            "rReg": int(r.rReg),
            "dom": int(r.dom),
            "gUb": int(r.gUb or 0),
            "mfa_score": 1.0,
        }

    # Standardize z_true safely
    mu_arr = obs_df["indicator_id"].map(lambda i: ind_stats[int(i)]["mu"]).to_numpy(dtype=np.float64)
    sd_arr = obs_df["indicator_id"].map(lambda i: ind_stats[int(i)]["sd"]).to_numpy(dtype=np.float64)
    obs_df["z_true"] = np.clip((obs_df["obs_val"].to_numpy(dtype=np.float64) - mu_arr) / sd_arr, -12.0, 12.0)

    # Stratified 3-fold assignment at (indicator_id, iso3) COUNTRY-SERIES level
    rng = np.random.default_rng(seed)
    series_pairs = obs_df[["indicator_id", "iso3"]].drop_duplicates().reset_index(drop=True)
    # Deterministic per-indicator balanced round-robin after shuffle so sparse 3-country indicators split 1-1-1!
    series_pairs["_rnd"] = rng.random(len(series_pairs))
    series_pairs = series_pairs.sort_values(["indicator_id", "_rnd"]).reset_index(drop=True)
    series_pairs["fold"] = series_pairs.groupby("indicator_id").cumcount() % 3
    fold_map = dict(zip(zip(series_pairs["indicator_id"], series_pairs["iso3"]), series_pairs["fold"]))
    folds = np.array([fold_map[(int(i), str(c))] for i, c in zip(obs_df["indicator_id"], obs_df["iso3"])], dtype=np.int32)
    obs_df["fold"] = folds

    return PanelBundle(
        panel=panel,
        obs_df=obs_df,
        inds=inds,
        countries=countries,
        ind_ids=ind_ids,
        ind_to_col=ind_to_col,
        sovereigns=sovereigns,
        iso_to_idx=iso_to_idx,
        ind_stats=ind_stats,
        folds=folds,
    )


def clip_raw_predictions(
    raw_pred: np.ndarray,
    ind_ids_arr: np.ndarray,
    ind_stats: dict[int, dict[str, Any]],
) -> tuple[np.ndarray, np.ndarray]:
    """Clip raw predictions to physical domain bounds and convert back to z-space."""
    lo_b = np.array([ind_stats[int(i)]["lo_bound"] for i in ind_ids_arr], dtype=np.float64)
    hi_b = np.array([ind_stats[int(i)]["hi_bound"] for i in ind_ids_arr], dtype=np.float64)
    mu = np.array([ind_stats[int(i)]["mu"] for i in ind_ids_arr], dtype=np.float64)
    sd = np.array([ind_stats[int(i)]["sd"] for i in ind_ids_arr], dtype=np.float64)
    clipped_raw = np.clip(raw_pred, lo_b, hi_b)
    clipped_z = (clipped_raw - mu) / sd
    return clipped_raw, clipped_z


def z_to_raw(z_pred: np.ndarray, ind_ids_arr: np.ndarray, ind_stats: dict[int, dict[str, Any]]) -> np.ndarray:
    mu = np.array([ind_stats[int(i)]["mu"] for i in ind_ids_arr], dtype=np.float64)
    sd = np.array([ind_stats[int(i)]["sd"] for i in ind_ids_arr], dtype=np.float64)
    return z_pred * sd + mu


def compute_r1_metrics(
    obs_df: pd.DataFrame,
    z_pred: np.ndarray,
    occ_prob: np.ndarray | None,
    ind_stats: dict[int, dict[str, Any]],
    fit_sec: float = 0.0,
) -> dict[str, Any]:
    """Compute exact RECOVERY_META R1_CountrySeries_3Fold metric dictionary."""
    z_true = obs_df["z_true"].to_numpy(dtype=np.float64)
    ind_arr = obs_df["indicator_id"].to_numpy(dtype=np.int64)
    err = np.abs(z_pred - z_true)

    raw_pred = z_to_raw(z_pred, ind_arr, ind_stats)
    lo_b = np.array([ind_stats[int(i)]["lo_bound"] for i in ind_arr], dtype=np.float64)
    hi_b = np.array([ind_stats[int(i)]["hi_bound"] for i in ind_arr], dtype=np.float64)
    tol = 1e-6
    viol = ((raw_pred < lo_b - tol) | (raw_pred > hi_b + tol)).mean() * 100.0

    # Per-indicator macro z-MAE & per-indicator Spearman rho
    tmp = pd.DataFrame({
        "ind": ind_arr,
        "err": err,
        "z_true": z_true,
        "z_pred": z_pred,
        "hz": [ind_stats[int(i)]["hz"] for i in ind_arr],
        "obs_val": obs_df["obs_val"].to_numpy(dtype=np.float64),
        "rReg": [ind_stats[int(i)]["rReg"] for i in ind_arr],
    })
    macro_ind_mae = float(tmp.groupby("ind")["err"].mean().mean())

    hz_sub = tmp[tmp["hz"] == 1]
    zero_heavy_mae = float(hz_sub["err"].mean()) if len(hz_sub) else float("nan")
    r0_mae = float(tmp.loc[tmp["rReg"] == 0, "err"].mean())
    r1_mae = float(tmp.loc[tmp["rReg"] == 1, "err"].mean())

    # Spearman rho across country-year cells per indicator (with >= 4 unique truth values)
    rhos = []
    for _, g in tmp.groupby("ind"):
        if len(g) >= 5 and g["z_true"].nunique() >= 3 and g["z_pred"].nunique() >= 2:
            rho = spearmanr(g["z_true"], g["z_pred"]).statistic
            if np.isfinite(rho):
                rhos.append(float(rho))

    occ_auroc = float("nan")
    zero_f1 = float("nan")
    if len(hz_sub):
        y_pos = (hz_sub["obs_val"].to_numpy() > 0).astype(int)
        if occ_prob is not None:
            p_pos = np.clip(occ_prob[tmp["hz"].to_numpy() == 1], 0.0, 1.0)
        else:
            raw_hz = z_to_raw(hz_sub["z_pred"].to_numpy(), hz_sub["ind"].to_numpy(), ind_stats)
            p_pos = np.clip(1.0 / (1.0 + np.exp(-(raw_hz - 1e-3))), 0.0, 1.0)
        if len(np.unique(y_pos)) == 2:
            occ_auroc = float(roc_auc_score(y_pos, p_pos))
        # Zero_F1: F1 on predicting ZERO (1 - y_pos) OR thresholded non-zero
        y_zero = 1 - y_pos
        pred_zero = (p_pos < 0.5).astype(int)
        zero_f1 = float(f1_score(y_zero, pred_zero, zero_division=0))

    return {
        "cell_z_MAE": round(float(err.mean()), 4),
        "cell_z_RMSE": round(float(np.sqrt(np.mean((z_pred - z_true) ** 2))), 4),
        "macro_ind_z_MAE": round(macro_ind_mae, 4),
        "ZeroHeavy_z_MAE": round(zero_heavy_mae, 4),
        "r0_full_panel_MAE": round(r0_mae, 4),
        "r1_screening_MAE": round(r1_mae, 4),
        "mean_Spearman_rho": round(float(np.mean(rhos)) if rhos else 0.0, 4),
        "Occ_AUROC": round(occ_auroc, 4) if np.isfinite(occ_auroc) else None,
        "Zero_F1": round(zero_f1, 4) if np.isfinite(zero_f1) else None,
        "bound_violation_pct": round(float(viol), 3),
        "fit_sec": round(float(fit_sec), 2),
    }


def fit_temporal_als(
    Y: np.ndarray,
    M: np.ndarray,
    rank: int = 32,
    n_iters: int = 12,
    lam_u: float = 0.08,
    lam_v: float = 0.12,
    lam_temp: float = 0.45,
    huber_delta: float | None = None,
    n_countries: int = 195,
    n_years: int = 12,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fast vectorized Temporal ALS with optional Huber robust reweighting across (country x year) rows."""
    rng = np.random.default_rng(seed)
    N, P = Y.shape  # N = n_countries * n_years, P = n_indicators
    U = rng.normal(0.0, 0.15, size=(N, rank))
    V = rng.normal(0.0, 0.15, size=(P, rank))
    I_r = np.eye(rank)

    W = M.astype(np.float64).copy()
    # Downweight very heavy outliers or huber-reweight iteratively
    Y_clean = np.where(M, Y, 0.0)

    # Pre-index observed entries per row & col
    row_idx = [np.flatnonzero(W[i]) for i in range(N)]
    col_idx = [np.flatnonzero(W[:, j]) for j in range(P)]

    for it in range(n_iters):
        # Update V[j]
        for j in range(P):
            idx = col_idx[j]
            if len(idx) == 0:
                V[j] = 0.0
                continue
            Uj = U[idx]
            wj = W[idx, j]
            yj = Y_clean[idx, j]
            A = (Uj * wj[:, None]).T @ Uj + lam_v * max(1.0, len(idx) ** 0.35) * I_r
            b = Uj.T @ (wj * yj)
            V[j] = np.linalg.solve(A, b)

        # Update U[i] with temporal Laplacian coupling to t-1 and t+1 of same country
        U_prev = U.copy()
        for c in range(n_countries):
            base = c * n_years
            for ti in range(n_years):
                i = base + ti
                idx = row_idx[i]
                A = (lam_u + 1e-4) * I_r
                b = np.zeros(rank, dtype=np.float64)
                if len(idx) > 0:
                    Vi = V[idx]
                    wi = W[i, idx]
                    yi = Y_clean[i, idx]
                    A = A + (Vi * wi[:, None]).T @ Vi
                    b = b + Vi.T @ (wi * yi)
                if ti > 0:
                    A = A + lam_temp * I_r
                    b = b + lam_temp * U_prev[base + ti - 1]
                if ti < n_years - 1:
                    A = A + lam_temp * I_r
                    b = b + lam_temp * U_prev[base + ti + 1]
                U[i] = np.linalg.solve(A, b)

        # Iterative Huber IRLS weighting
        if huber_delta is not None and it >= 3:
            pred = U @ V.T
            resid = np.abs(Y_clean - pred)
            W = np.where(M, np.minimum(1.0, huber_delta / np.maximum(resid, 1e-6)), 0.0)

    pred = U @ V.T
    return pred, U, V


def build_fold_features(
    bundle: PanelBundle,
    train_mask_obs: np.ndarray,
    eval_indices: np.ndarray,
    cache: dict[str, Any] | None = None,
) -> tuple[np.ndarray, list[str], dict[str, Any]]:
    """Build zero-leakage rich tabular feature matrix using ONLY train_mask_obs observations."""
    obs_df = bundle.obs_df
    n_c = len(bundle.sovereigns)
    n_y = len(YEARS)
    n_j = len(bundle.ind_ids)
    N = n_c * n_y

    tr_df = obs_df.iloc[train_mask_obs]
    c_arr = tr_df["iso3"].map(bundle.iso_to_idx).to_numpy(dtype=np.int32)
    y_arr = tr_df["year"].to_numpy(dtype=np.int32) - 2015
    j_arr = tr_df["indicator_id"].map(bundle.ind_to_col).to_numpy(dtype=np.int32)
    row_arr = c_arr * n_y + y_arr
    z_tr = tr_df["z_true"].to_numpy(dtype=np.float64)

    Y = np.zeros((N, n_j), dtype=np.float64)
    M = np.zeros((N, n_j), dtype=bool)
    Y[row_arr, j_arr] = z_tr
    M[row_arr, j_arr] = True

    if cache is None or "als_l2" not in cache:
        als_l2, U_l2, V_l2 = fit_temporal_als(
            Y, M, rank=32, n_iters=10, lam_u=0.09, lam_v=0.14, lam_temp=0.45,
            huber_delta=None, n_countries=n_c, n_years=n_y,
        )
        als_hub, U_hub, V_hub = fit_temporal_als(
            Y, M, rank=24, n_iters=11, lam_u=0.10, lam_v=0.16, lam_temp=0.55,
            huber_delta=1.35, n_countries=n_c, n_years=n_y, seed=107,
        )
        # Rank-Gauss / winsorized ALS (tames heavy-tailed extremes)
        Y_asinh = np.where(M, np.arcsinh(Y), 0.0)
        als_asinh_pred, _, _ = fit_temporal_als(
            Y_asinh, M, rank=24, n_iters=10, lam_u=0.09, lam_v=0.15, lam_temp=0.50,
            huber_delta=None, n_countries=n_c, n_years=n_y, seed=211,
        )
        als_sinh = np.clip(np.sinh(np.clip(als_asinh_pred, -3.5, 3.5)), -12.0, 12.0)

        # Country embedding matrix (n_c x rank) from 2025/mean latent rows in U_hub (zero-leakage within fold!)
        U_c = U_hub.reshape(n_c, n_y, -1).mean(axis=1)
        norms = np.linalg.norm(U_c, axis=1, keepdims=True)
        norms[norms < 1e-8] = 1.0
        U_norm = U_c / norms
        cos_sim = U_norm @ U_norm.T  # n_c x n_c

        # Latest-year / country-level indicator cross-matrix for correlated partner lookup
        # Compute per-(country, indicator) most recent & year-matched z in fold-train
        Y_3d = Y.reshape(n_c, n_y, n_j)
        M_3d = M.reshape(n_c, n_y, n_j)
        cnt_cj = M_3d.sum(axis=1)
        mean_cj = np.divide(Y_3d.sum(axis=1), np.maximum(1, cnt_cj))
        mean_cj[cnt_cj == 0] = np.nan

        # Indicator-indicator correlation across countries on fold-train (fast vectorized masked corr)
        mc = mean_cj - np.nanmean(mean_cj, axis=0, keepdims=True)
        obs_c = ~np.isnan(mc)
        mc_z = np.where(obs_c, mc, 0.0)
        co_cnt = obs_c.astype(np.float32).T @ obs_c.astype(np.float32)
        num = mc_z.T @ mc_z
        # Approximate std using pairwise mask or full column std
        col_ss = np.nansum(mc ** 2, axis=0)
        denom = np.sqrt(np.outer(col_ss, col_ss)) + 1e-8
        corr_mat = np.divide(num, denom)
        # Shrink correlations with small overlap co_cnt
        shrink = np.minimum(1.0, co_cnt / 22.0)
        corr_mat = np.where(co_cnt >= 6, corr_mat * shrink, 0.0)
        np.fill_diagonal(corr_mat, 0.0)

        # Top-6 positive or negative correlated partner indicators per indicator j
        abs_corr = np.abs(corr_mat)
        top_partners = np.argsort(-abs_corr, axis=1)[:, :6]

        # Country hierarchical maps
        reg_codes = pd.Categorical(bundle.countries["reg"]).codes
        sub_codes = pd.Categorical(bundle.countries["sub"]).codes
        inc_codes = pd.Categorical(bundle.countries["inc"]).codes
        regime_codes = bundle.countries["regime"].to_numpy(dtype=np.int32)
        c_obs_density = M_3d.mean(axis=(1, 2))

        cache_out = {
            "Y_3d": Y_3d,
            "M_3d": M_3d,
            "mean_cj": mean_cj,
            "als_l2": als_l2.reshape(n_c, n_y, n_j),
            "als_hub": als_hub.reshape(n_c, n_y, n_j),
            "als_sinh": als_sinh.reshape(n_c, n_y, n_j),
            "cos_sim": cos_sim,
            "corr_mat": corr_mat,
            "top_partners": top_partners,
            "reg_codes": reg_codes,
            "sub_codes": sub_codes,
            "inc_codes": inc_codes,
            "regime_codes": regime_codes,
            "c_obs_density": c_obs_density,
        }
    else:
        cache_out = cache

    Y_3d = cache_out["Y_3d"]
    M_3d = cache_out["M_3d"]
    mean_cj = cache_out["mean_cj"]
    als_l2 = cache_out["als_l2"]
    als_hub = cache_out["als_hub"]
    als_sinh = cache_out["als_sinh"]
    cos_sim = cache_out["cos_sim"]
    corr_mat = cache_out["corr_mat"]
    top_partners = cache_out["top_partners"]
    reg_codes = cache_out["reg_codes"]
    sub_codes = cache_out["sub_codes"]
    inc_codes = cache_out["inc_codes"]
    regime_codes = cache_out["regime_codes"]
    c_obs_density = cache_out["c_obs_density"]

    # Precompute fold-train indicator-level and cohort-level summaries for fast lookup
    ind_train_n = M_3d.sum(axis=(0, 1)).astype(np.float64)
    ind_train_c = (M_3d.sum(axis=1) > 0).sum(axis=0).astype(np.float64)
    ind_train_med = np.full(n_j, 0.0, dtype=np.float64)
    ind_train_mean = np.full(n_j, 0.0, dtype=np.float64)
    ind_train_zero_rate = np.full(n_j, 0.0, dtype=np.float64)
    ind_train_iqr = np.full(n_j, 0.0, dtype=np.float64)

    for j in range(n_j):
        vals_j = Y_3d[:, :, j][M_3d[:, :, j]]
        if len(vals_j):
            ind_train_med[j] = float(np.median(vals_j))
            ind_train_mean[j] = float(np.mean(vals_j))
            ind_train_iqr[j] = float(np.percentile(vals_j, 75) - np.percentile(vals_j, 25))
            iid = bundle.ind_ids[j]
            z0 = -bundle.ind_stats[iid]["mu"] / bundle.ind_stats[iid]["sd"]
            ind_train_zero_rate[j] = float(np.mean(np.abs(vals_j - z0) < 1e-4))

    # Build features for eval_indices cleanly (vectorized / fast per-indicator grouping)
    ev = obs_df.iloc[eval_indices]
    ev_c = ev["iso3"].map(bundle.iso_to_idx).to_numpy(dtype=np.int32)
    ev_t = ev["year"].to_numpy(dtype=np.int32) - 2015
    ev_j = ev["indicator_id"].map(bundle.ind_to_col).to_numpy(dtype=np.int32)
    m = len(eval_indices)

    feat_names = [
        "als_l2", "als_hub", "als_sinh", "als_diff",
        "ind_tr_med", "ind_tr_mean", "ind_tr_iqr", "ind_tr_n", "ind_tr_nc", "ind_tr_zrate",
        "yr_glob_med", "yr_glob_cnt", "reg_yr_med", "sub_yr_med", "inc_yr_med", "regime_yr_med",
        "reg_all_med", "inc_all_med", "regime_all_med",
        "knn1_z", "knn5_z", "knn12_z", "knn_max_sim",
        "p1_z", "p2_z", "p3_z", "p4_z", "p5_z", "p6_z",
        "p1_r", "p2_r", "p_lin_est", "p_obs_cnt",
        "year_rel", "c_obs_density", "dom", "rReg", "hz", "gUb", "reg", "sub", "inc", "regime_2025",
    ]
    X = np.full((m, len(feat_names)), np.nan, dtype=np.float32)

    # 0..3 ALS
    f_als_l2 = als_l2[ev_c, ev_t, ev_j]
    f_als_hub = als_hub[ev_c, ev_t, ev_j]
    f_als_sinh = als_sinh[ev_c, ev_t, ev_j]
    X[:, 0] = f_als_l2
    X[:, 1] = f_als_hub
    X[:, 2] = f_als_sinh
    X[:, 3] = f_als_l2 - f_als_hub

    # 4..9 indicator stats
    X[:, 4] = ind_train_med[ev_j]
    X[:, 5] = ind_train_mean[ev_j]
    X[:, 6] = ind_train_iqr[ev_j]
    X[:, 7] = ind_train_n[ev_j]
    X[:, 8] = ind_train_c[ev_j]
    X[:, 9] = ind_train_zero_rate[ev_j]

    # Group eval indices by indicator j for fast cohort & KNN lookups strictly excluding target country c!
    by_j: dict[int, list[int]] = {}
    for pos, j in enumerate(ev_j):
        by_j.setdefault(int(j), []).append(pos)

    for j, pos_list in by_j.items():
        pos_arr = np.array(pos_list, dtype=np.int32)
        Y_j = Y_3d[:, :, j]      # (195, 12)
        M_j = M_3d[:, :, j]      # (195, 12)
        mc_j = mean_cj[:, j]     # (195,)
        obs_countries_j = np.flatnonzero(~np.isnan(mc_j))

        for idx_p in pos_arr:
            c = int(ev_c[idx_p])
            t = int(ev_t[idx_p])
            # In fold-train for R1, (c, j) is already excluded; also guard explicitly against c itself!
            not_c = np.ones(n_c, dtype=bool)
            not_c[c] = False

            yr_mask = M_j[:, t] & not_c
            yr_vals = Y_j[yr_mask, t]
            X[idx_p, 11] = float(len(yr_vals))
            if len(yr_vals):
                X[idx_p, 10] = float(np.median(yr_vals))
            else:
                X[idx_p, 10] = ind_train_med[j]

            # Region / subregion / income / regime x year (or all-years fallback)
            rc, sc, ic, regm = reg_codes[c], sub_codes[c], inc_codes[c], regime_codes[c]
            rm_yr = yr_mask & (reg_codes == rc)
            sm_yr = yr_mask & (sub_codes == sc)
            im_yr = yr_mask & (inc_codes == ic)
            rgm_yr = yr_mask & (regime_codes == regm)

            X[idx_p, 12] = float(np.median(Y_j[rm_yr, t])) if np.any(rm_yr) else np.nan
            X[idx_p, 13] = float(np.median(Y_j[sm_yr, t])) if np.any(sm_yr) else np.nan
            X[idx_p, 14] = float(np.median(Y_j[im_yr, t])) if np.any(im_yr) else np.nan
            X[idx_p, 15] = float(np.median(Y_j[rgm_yr, t])) if np.any(rgm_yr) else np.nan

            # All-year medians by region / income / regime
            rm_all = (~np.isnan(mc_j)) & not_c & (reg_codes == rc)
            im_all = (~np.isnan(mc_j)) & not_c & (inc_codes == ic)
            rgm_all = (~np.isnan(mc_j)) & not_c & (regime_codes == regm)
            X[idx_p, 16] = float(np.nanmedian(mc_j[rm_all])) if np.any(rm_all) else np.nan
            X[idx_p, 17] = float(np.nanmedian(mc_j[im_all])) if np.any(im_all) else np.nan
            X[idx_p, 18] = float(np.nanmedian(mc_j[rgm_all])) if np.any(rgm_all) else np.nan

            # Adaptive latent cosine KNN among fold-train countries observed for indicator j (prefer exact year t, fallback to country mean)
            cand_c = obs_countries_j[obs_countries_j != c]
            if len(cand_c):
                sims = cos_sim[c, cand_c]
                order = np.argsort(-sims)
                cand_sorted = cand_c[order]
                sims_sorted = np.maximum(0.05, sims[order] + 0.35)
                vals_c = np.where(M_j[cand_sorted, t], Y_j[cand_sorted, t], mc_j[cand_sorted])
                X[idx_p, 19] = float(vals_c[0])
                X[idx_p, 22] = float(sims[order[0]])
                k5 = min(5, len(cand_sorted))
                X[idx_p, 20] = float(np.average(vals_c[:k5], weights=sims_sorted[:k5]))
                k12 = min(12, len(cand_sorted))
                X[idx_p, 21] = float(np.average(vals_c[:k12], weights=sims_sorted[:k12]))

            # Top-6 correlated partner indicators for target country c (year-matched preferred, fallback to mean_cj)
            partners = top_partners[j]
            lin_num = 0.0
            lin_den = 0.0
            p_cnt = 0
            for k_p, pj in enumerate(partners):
                rj = float(corr_mat[j, pj])
                if abs(rj) < 0.08:
                    continue
                if M_3d[c, t, pj]:
                    pv = float(Y_3d[c, t, pj])
                elif not np.isnan(mean_cj[c, pj]):
                    pv = float(mean_cj[c, pj])
                else:
                    continue
                X[idx_p, 23 + k_p] = pv
                # Linear sign-aligned estimate centered on ind_train_med[j]
                est = ind_train_med[j] + rj * (pv - ind_train_med[pj])
                w_p = rj * rj
                lin_num += w_p * est
                lin_den += w_p
                p_cnt += 1
            X[idx_p, 29] = float(corr_mat[j, partners[0]])
            X[idx_p, 30] = float(corr_mat[j, partners[1]])
            X[idx_p, 31] = (lin_num / lin_den) if lin_den > 1e-6 else np.nan
            X[idx_p, 32] = float(p_cnt)

    # 33..42 Metadata
    X[:, 33] = ev_t.astype(np.float32)
    X[:, 34] = c_obs_density[ev_c]
    X[:, 35] = np.array([bundle.ind_stats[bundle.ind_ids[j]]["dom"] for j in ev_j], dtype=np.float32)
    X[:, 36] = np.array([bundle.ind_stats[bundle.ind_ids[j]]["rReg"] for j in ev_j], dtype=np.float32)
    X[:, 37] = np.array([bundle.ind_stats[bundle.ind_ids[j]]["hz"] for j in ev_j], dtype=np.float32)
    X[:, 38] = np.array([bundle.ind_stats[bundle.ind_ids[j]]["gUb"] for j in ev_j], dtype=np.float32)
    X[:, 39] = reg_codes[ev_c]
    X[:, 40] = sub_codes[ev_c]
    X[:, 41] = inc_codes[ev_c]
    X[:, 42] = regime_codes[ev_c]

    return X, feat_names, cache_out
