"""Step 6: Integrity tests for rebuilt shards, 2026 coverage, physical bounds, and RECOVERY_META."""
from __future__ import annotations

import json
import math
import unittest
from pathlib import Path

from pipeline.shard_codec import decode_html_data, decode_shard_file

ROOT = Path(__file__).resolve().parent.parent


class DatasetIntegrityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.data = decode_html_data(ROOT / "index.html")
        cls.explorer_data = decode_html_data(ROOT / "climate_indicators_explorer.html")
        cls.shard_cache = {
            sp.stem: decode_shard_file(sp)[1]
            for sp in sorted((ROOT / "climate_indicators_shards").glob("ind_d*.js"))
        }

    def test_html_copies_stay_in_sync(self) -> None:
        self.assertEqual(len(self.data["indicators"]), 8026)
        self.assertEqual(
            self.data["recoveryMeta"]["total_recovered_cells_all_tiers"],
            self.explorer_data["recoveryMeta"]["total_recovered_cells_all_tiers"],
        )
        self.assertEqual(
            len(self.data["recoveryMeta"]["R1_CountrySeries_3Fold"]),
            len(self.explorer_data["recoveryMeta"]["R1_CountrySeries_3Fold"]),
        )

    def test_recovery_meta_benchmarks_strictly_improved(self) -> None:
        r1 = self.data["recoveryMeta"]["R1_CountrySeries_3Fold"]
        self.assertIn("RegimeSwitching_MetaEnsemble_v3", r1)
        best_r1 = r1["RegimeSwitching_MetaEnsemble_v3"]
        prior_r1 = r1["RegimeSwitchingEnsemble"]
        self.assertLess(best_r1["cell_z_MAE"], prior_r1["cell_z_MAE"])
        self.assertLess(best_r1["cell_z_MAE"], r1["ChainedMICERidge"]["cell_z_MAE"])
        self.assertLess(best_r1["cell_z_RMSE"], prior_r1["cell_z_RMSE"])
        self.assertLess(best_r1["macro_ind_z_MAE"], prior_r1["macro_ind_z_MAE"])
        self.assertEqual(best_r1["bound_violation_pct"], 0.0)

        r2 = self.data["recoveryMeta"]["R2_TemporalTail_2023_2026"]
        self.assertIn("PureCausal_CatBoost_Shrink", r2)
        self.assertLess(r2["PureCausal_CatBoost_Shrink"]["cell_z_MAE"], r2["LastValueCarry"]["cell_z_MAE"])

    def test_all_anchored_regimes_cover_2026_without_nan_or_bound_violations(self) -> None:
        missing_2026_anchored = []
        nan_inf_errors = []
        inapp_errors = []

        iso_order = self.data["isoOrder"]
        for meta in self.data["indicators"]:
            iid = int(meta["id"])
            rreg = int(meta.get("rReg", 5))
            ent = self.shard_cache[meta["sh"]].get(str(iid))
            self.assertIsNotNone(ent, f"Missing indicator {iid} in shard {meta['sh']}")
            series = ent.get("series") or {}
            recov = ent.get("recov") or {}
            c_map = recov.get("c") or {}
            na_map = recov.get("na") or {}
            na_isos = {iso_order[c_idx] for idx_list in na_map.values() for c_idx in idx_list if 0 <= c_idx < len(iso_order)}

            unit_s = str(meta.get("unit") or "").lower()
            name_s = str(meta.get("name") or "").lower()
            is_pct = ("%" in unit_s or "percent" in unit_s) and not any(
                t in name_s for t in ("change", "growth", "anomaly", "delta", "rate")
            )
            obs_vals = [
                float(row[1])
                for rows in series.values()
                for row in rows
                if isinstance(row, list) and len(row) >= 2 and isinstance(row[1], (int, float)) and math.isfinite(row[1])
            ]
            obs_within_0_100 = bool(obs_vals) and (min(obs_vals) >= -1e-6) and (max(obs_vals) <= 100.0 + 1e-6)
            is_bounded_pct = is_pct and obs_within_0_100

            for iso, pk in c_map.items():
                if iso in na_isos:
                    inapp_errors.append((iid, iso))
                if not isinstance(pk, list) or len(pk) < 4:
                    continue
                for v_arr in (pk[1], pk[2], pk[3]):
                    self.assertEqual(len(v_arr), 12)
                    for val in v_arr:
                        if val is not None and (not isinstance(val, (int, float)) or not math.isfinite(val)):
                            nan_inf_errors.append((iid, iso, val))
                v26 = pk[1][11]
                if v26 is not None and is_bounded_pct and (v26 < -1e-6 or v26 > 100.0 + 1e-6):
                    self.fail(f"Percent bound violation on ind {iid} {iso}: {v26}")

            if rreg in (0, 1, 2, 3, 4) and len(series) > 0:
                has_26_rec = any(
                    isinstance(pk, list) and len(pk) > 1 and pk[1][11] is not None
                    for pk in c_map.values()
                )
                has_26_emp = (meta.get("yMax") or 0) >= 2026
                if not (has_26_rec or has_26_emp):
                    missing_2026_anchored.append((iid, rreg, meta.get("yMax")))

        self.assertEqual(nan_inf_errors, [])
        self.assertEqual(inapp_errors, [])
        self.assertEqual(missing_2026_anchored, [])

    def test_geo_shards_decode_cleanly(self) -> None:
        geo_paths = sorted((ROOT / "climate_indicators_shards").glob("geo_*.js"))
        self.assertGreaterEqual(len(geo_paths), 6)
        for gp in geo_paths:
            _, payload = decode_shard_file(gp)
            self.assertIsInstance(payload, dict)
            for entity, rows in payload.items():
                for r in rows[:20]:
                    self.assertGreaterEqual(len(r), 10)
                    self.assertTrue(math.isfinite(r[2]))


if __name__ == "__main__":
    unittest.main()
