"""Step 1: Decode Climate Indicators Explorer shards & Arrow tiles and audit 2026 gaps."""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.ipc as ipc

from .shard_codec import decode_html_data, decode_shard_file

ROOT = Path(__file__).resolve().parent.parent
WORK = ROOT / ".work"
YEARS_PANEL = list(range(2015, 2027))


def read_arrow_table(path: Path) -> pd.DataFrame:
    with path.open("rb") as f:
        try:
            reader = ipc.open_stream(f)
            return reader.read_all().to_pandas()
        except Exception:
            f.seek(0)
            reader = ipc.open_file(f)
            return reader.read_all().to_pandas()


def extract_all() -> dict:
    WORK.mkdir(parents=True, exist_ok=True)
    data = decode_html_data(ROOT / "index.html")
    iso_order: list[str] = data["isoOrder"]
    indicators: list[dict] = data["indicators"]
    countries: list[dict] = data["countries"]
    domains: list[list] = data["domains"]

    ind_df = pd.DataFrame(indicators)
    ind_df.to_parquet(WORK / "indicators.parquet", index=False)

    ctry_df = pd.DataFrame(countries)
    # Attach 2025 manifold coords & regimes if present
    points_df = read_arrow_table(ROOT / "manifold" / "tiles" / "points_all.arrow")
    pts_2025 = points_df[points_df["year"] == 2025] if "year" in points_df.columns else points_df
    ctry_df.to_parquet(WORK / "countries.parquet", index=False)
    pts_2025.to_parquet(WORK / "points_2025.parquet", index=False)

    # 195 UN sovereigns (exclude TWN for exact 653 x 195 panel matrix match)
    sovereigns = [c["iso3"] for c in countries if c.get("iso3") not in ("GLOBAL", "TWN")]

    # Decode all indicator shards ind_d*.js
    shard_paths = sorted((ROOT / "climate_indicators_shards").glob("ind_d*.js"))
    obs_rows: list[dict] = []
    panel_rows: list[dict] = []
    meta_by_id = {int(c["id"]): c for c in indicators}

    for sp in shard_paths:
        shard_id, payload = decode_shard_file(sp)
        for ind_id_str, entry in payload.items():
            ind_id = int(ind_id_str)
            meta = meta_by_id.get(ind_id, {})
            series = entry.get("series") or {}
            for iso, rows in series.items():
                for row in rows:
                    yr = int(row[0])
                    obs_rows.append({
                        "indicator_id": ind_id,
                        "iso3": iso,
                        "year": yr,
                        "val": float(row[1]) if row[1] is not None else np.nan,
                        "lo": float(row[2]) if len(row) > 2 and row[2] is not None else np.nan,
                        "hi": float(row[3]) if len(row) > 3 and row[3] is not None else np.nan,
                        "n_src": int(row[4]) if len(row) > 4 and row[4] is not None else 1,
                        "dropped": int(row[5]) if len(row) > 5 and row[5] is not None else 0,
                        "method": row[6] if len(row) > 6 else None,
                        "scope": row[7] if len(row) > 7 else None,
                    })

            recov = entry.get("recov") or {}
            na_map = recov.get("na") or {}
            na_isos = set()
            for idx_list in na_map.values():
                for c_idx in idx_list:
                    if 0 <= c_idx < len(iso_order):
                        na_isos.add(iso_order[c_idx])

            c_map = recov.get("c") or {}
            # Exact 653 national cross-country panel indicators (rReg in {0, 1})
            is_panel = meta.get("rReg") in (0, 1)
            if is_panel:
                for iso in sovereigns:
                    s_arr = series.get(iso) or []
                    obs_by_yr = {int(r[0]): float(r[1]) for r in s_arr if r[1] is not None}
                    r_pack = c_map.get(iso)
                    inapplicable = iso in na_isos
                    for ti, yr in enumerate(YEARS_PANEL):
                        is_obs = yr in obs_by_yr
                        obs_val = obs_by_yr.get(yr, np.nan)
                        prev_rec = np.nan
                        prev_lo = np.nan
                        prev_hi = np.nan
                        if isinstance(r_pack, list) and len(r_pack) >= 4:
                            prev_rec = float(r_pack[1][ti]) if r_pack[1][ti] is not None else np.nan
                            prev_lo = float(r_pack[2][ti]) if r_pack[2][ti] is not None else np.nan
                            prev_hi = float(r_pack[3][ti]) if r_pack[3][ti] is not None else np.nan
                        # Also capture latest observed value strictly before yr when series exists
                        pre_yrs = [y for y in obs_by_yr if y < 2015]
                        pre2015_val = obs_by_yr[max(pre_yrs)] if pre_yrs else np.nan
                        panel_rows.append({
                            "indicator_id": ind_id,
                            "iso3": iso,
                            "year": yr,
                            "obs_val": obs_val,
                            "is_obs": bool(is_obs),
                            "inapplicable": bool(inapplicable),
                            "prev_rec": prev_rec,
                            "prev_lo": prev_lo,
                            "prev_hi": prev_hi,
                            "pre2015_last": pre2015_val,
                        })

    obs_df = pd.DataFrame(obs_rows)
    obs_df.to_parquet(WORK / "observations.parquet", index=False)

    panel_df = pd.DataFrame(panel_rows)
    panel_df.to_parquet(WORK / "panel_653.parquet", index=False)

    # Build 2026 gap audit across all 8,026 consolidated indicators
    obs_2026_ind = set(obs_df.loc[obs_df["year"] >= 2026, "indicator_id"].unique())
    regime_counts = Counter(ind.get("rReg") for ind in indicators)
    has_2026_obs = sum(1 for ind in indicators if (ind.get("yMax") or 0) >= 2026 or ind["id"] in obs_2026_ind)
    has_recov_2026 = sum(1 for ind in indicators if ind.get("rReg") in (0, 1))
    bit_inds = [
        {
            "id": ind["id"],
            "bitId": ind.get("bitId"),
            "name": ind.get("name"),
            "unit": ind.get("unit"),
            "dom": ind.get("dom"),
            "tier": ind.get("tier"),
            "rReg": ind.get("rReg"),
            "yMin": ind.get("yMin"),
            "yMax": ind.get("yMax"),
            "ccnt": ind.get("ccnt"),
        }
        for ind in indicators
        if ind.get("bitId")
    ]

    audit = {
        "n_indicators": len(indicators),
        "n_sovereigns": len(sovereigns),
        "n_observations": int(len(obs_df)),
        "n_panel_rows": int(len(panel_df)),
        "n_panel_indicators": int(panel_df["indicator_id"].nunique()) if len(panel_df) else 0,
        "n_panel_observed_cells": int(panel_df["is_obs"].sum()) if len(panel_df) else 0,
        "n_panel_inapplicable_cells": int(panel_df["inapplicable"].sum()) if len(panel_df) else 0,
        "n_indicators_with_empirical_2026_plus": int(has_2026_obs),
        "n_indicators_missing_empirical_2026": int(len(indicators) - has_2026_obs),
        "n_indicators_already_panel_predicted_2026": int(has_recov_2026),
        "regime_counts": {str(k): int(v) for k, v in regime_counts.items()},
        "yMax_counts_top": {
            str(k): int(v)
            for k, v in Counter(ind.get("yMax") for ind in indicators).most_common(15)
        },
        "bit_indicators_missing_2026": [b for b in bit_inds if (b.get("yMax") or 0) < 2026],
        "bit_indicators_total": len(bit_inds),
    }
    (WORK / "audit_2026_gaps.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print(json.dumps(audit, indent=2))
    return audit


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Extract canonical panel & audit 2026 coverage")
    parser.parse_args()
    extract_all()
