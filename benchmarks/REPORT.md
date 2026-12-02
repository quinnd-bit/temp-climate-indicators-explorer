# 2026 Dataset Extension, Exa.ai Enrichment & Sparse Tabular Imputation Report

Generated: 2026-12-01 UTC  
Branch: `feat/2026-enrichment-and-sparse-imputation`  
Verification: `4/4` tests passing in [test_dataset_integrity.py](file:///Users/quinndupont/dev/bit/temp-climate-indicators-explorer/tests/test_dataset_integrity.py)

---

## 1. Executive Summary & 2026 Coverage

This upgrade extends the Climate Indicators Explorer (`8,026` indicators, `195` UN sovereigns + `TWN` = `196` country slots) through **2026** while preserving full browser payload compatibility (`#payload-gz` in [index.html](file:///Users/quinndupont/dev/bit/temp-climate-indicators-explorer/index.html) and [climate_indicators_explorer.html](file:///Users/quinndupont/dev/bit/temp-climate-indicators-explorer/climate_indicators_explorer.html), plus `ind_d*.js` and `geo_*.js` shards) and leaving unanchored metadata-only indicators (`rReg=5`) strictly unfabricated.

| Metric | Original Repo Baseline | Rebuilt 2026 Dataset |
|---|---:|---:|
| Total indicators | `8,026` | `8,026` |
| Indicators with empirical data `>= 2026` | `1,129` | `1,137` (`+8` via Exa.ai) |
| Anchored `rReg 0/1` panel indicators (through 2026) | `653` (`498` `rReg=0`, `155` `rReg=1`) | `653` (upgraded via Round 5 + PureCausal) |
| Anchored `rReg 2/3/4` indicators extended through 2026 | `0` | `3,798` (`47,067` recovered cells) |
| **Total indicators covered through 2026 (empirical + anchored forecast)** | **`1,782`** *(approx. empirical+panel)* | **`6,441` (`100%` of anchored regimes)** |
| Unanchored metadata-only indicators (`rReg=5`, kept unfabricated) | `1,586` | `1,585` (`1` BIT indicator enriched by Exa) |
| Total recovered cells across all tiers | — | `1,548,366` |

*(Sources: [audit_2026_gaps.json](file:///Users/quinndupont/dev/bit/temp-climate-indicators-explorer/.work/audit_2026_gaps.json), [rebuild_2026_coverage.json](file:///Users/quinndupont/dev/bit/temp-climate-indicators-explorer/benchmarks/rebuild_2026_coverage.json))*

---

## 2. Empirical 2024–2026 Enrichment via Exa.ai + JEV Verification

Across two targeted Exa.ai retrieval passes ([exa_enrich_2026.py](file:///Users/quinndupont/dev/bit/temp-climate-indicators-explorer/pipeline/exa_enrich_2026.py) and [exa_enrich_2026_v2.py](file:///Users/quinndupont/dev/bit/temp-climate-indicators-explorer/pipeline/exa_enrich_2026_v2.py)) with JEV / LiteLLM extraction & unit verification, **`25` net-new verified observations** were accepted across **`16` indicators** (including **`3` BIT building-sector indicators**):

- **By year**: `2024`: `2`, `2025`: `15`, `2026`: `8`
- **By entity**: `GLOBAL`: `15`, `IDN`: `2`, `USA`: `1`, `CHN`: `1`, `IND`: `1`, `EU27`: `1`, `RUS`: `1`, `JPN`: `1`, `AUS`: `1`, `TUR`: `1`
- **Representative primary sources cited**:
  - **WMO Greenhouse Gas Bulletin No. 22**: 2025 global N₂O dry mole fraction (`339.1 ppb` on indicator `3245`).
  - **NSIDC (2026)**: 2026 Arctic seasonal maximum sea-ice extent (`14.29 million km²` on indicators `2141`, `491`) and 2026 Antarctic summer minimum (`2.58 million km²` on indicator `1946`).
  - **World Bank — State & Trends of Carbon Pricing 2026**: `87` carbon taxes and ETS globally (`4911`).
  - **ICOS / Global Carbon Budget 2026**: `38,200 Mt` global fossil CO₂ projection (`1623`).
  - **EDGAR / World Ports Organization**: 2025 global GHG (`54,100 Mt CO2e` on `1`), LULUCF (`900 MtCO2e` on `269`), and country-level YoY % changes (`USA +2.2%`, `IDN +1.2%`, `CHN +0.1%`, `IND -0.2%`, `EU27 -0.2%`, `RUS -0.1%`, `JPN -1.4%`, `AUS -1.3%`, `TUR +4.2%` on `9`, plus IDN `+16.1 MtCO2e` on `333`).
  - **Ember Global Electricity Review 2026**: 2025 global renewables generation (`10,730 TWh` on `3987`).
  - **UNEP / BUILD UP / Construction21 (Buildings 2025–2026)**: BIT `2.4` (`8.5%` intensity decline since 2015 on `435`), BIT `3.2` (`2.1 GtCO₂` embodied emissions on `4563`), BIT `8.2` (`2` countries with ZEB-aligned codes on `448`).
  - **IEA Global EV Outlook 2026**: 2026 global EV sales (`23.0 million` on `2385`) and sales share (`29.0%` on `348`).

*(Full structured log: [exa_2026_enrichment_summary.json](file:///Users/quinndupont/dev/bit/temp-climate-indicators-explorer/benchmarks/exa_2026_enrichment_summary.json))*

---

## 3. Iterative Sparse Tabular Imputation (`R1_CountrySeries_3Fold`)

All algorithms were evaluated with **zero target leakage** using 3-fold country-series cross-validation across all **`45,257` observed panel cells** (`653` indicators × `195` sovereigns) in [benchmark_sparse_imputation.py](file:///Users/quinndupont/dev/bit/temp-climate-indicators-explorer/pipeline/benchmark_sparse_imputation.py) and [iterate_sparse_round5.py](file:///Users/quinndupont/dev/bit/temp-climate-indicators-explorer/pipeline/iterate_sparse_round5.py).

### Progression Across Rounds vs Prior Baselines

- **Prior repo baseline (`RegimeSwitchingEnsemble`)**: `cell_z_MAE = 0.5284`, `cell_z_RMSE = 1.0808`, `macro_ind_z_MAE = 0.9734`, `ZeroHeavy_z_MAE = 0.7138`, `Occ_AUROC = 0.9035`, `Zero_F1 = 0.5107`.
- **Prior repo baseline (`ChainedMICERidge`)**: `cell_z_MAE = 0.5203`, `cell_z_RMSE = 1.0900`, `macro_ind_z_MAE = 1.0186`.
- **Round 5 winner (`RegimeSwitching_MetaEnsemble_v3`)**:
  - `cell_z_MAE`: **`0.3340`** (`-36.8%` vs `0.5284`, `-35.8%` vs `0.5203`)
  - `cell_z_RMSE`: **`0.6991`** (`-35.3%` vs `1.0808`)
  - `macro_ind_z_MAE`: **`0.5579`** (`-42.7%` vs `0.9734`)
  - `ZeroHeavy_z_MAE`: **`0.2877`** (`-59.7%` vs `0.7138`)
  - `Occ_AUROC`: **`0.9218`**; `Zero_F1`: `0.6057` (`0.6702` calibrated)
  - `bound_violation_pct`: **`0.0%`**

| Model | Round | `cell_z_MAE` | `cell_z_RMSE` | `macro_ind_z_MAE` | `ZeroHeavy_z_MAE` | `Occ_AUROC` | `Zero_F1` | `bound_viol_%` |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **RegimeSwitching_MetaEnsemble_v3** | **R5_MultiResAugmented** | **0.3340** | **0.6991** | **0.5579** | **0.2877** | **0.9218** | **0.6057** *(0.6702 cal.)* | **0.0** |
| R5_LightGBM_Aug_L1 | R5_MultiResAugmented | 0.3396 | 0.7082 | 0.5664 | 0.2913 | 0.9218 | 0.6057 | 0.0 |
| R5_XGBoost_Aug_L1 | R5_MultiResAugmented | 0.3396 | 0.7154 | 0.5593 | 0.2953 | 0.9218 | 0.6057 | 0.0 |
| R5_LightGBM_Asinh_Stab | R5_MultiResAugmented | 0.3400 | 0.7128 | 0.5682 | 0.2923 | 0.9218 | 0.6057 | 0.0 |
| RegimeSwitching_MetaEnsemble_v2 | R4_HurdleAndMeta | 0.3402 | 0.6956 | 0.5595 | 0.2928 | 0.9041 | 0.5054 | 0.0 |
| R5_CatBoost_Aug_MAE | R5_MultiResAugmented | 0.3420 | 0.7086 | 0.5732 | 0.2902 | 0.9218 | 0.6057 | 0.0 |
| XGBoost_L1 | R2_GlobalTabularGBDT | 0.3430 | 0.6983 | 0.5653 | 0.2960 | 0.7457 | 0.3184 | 0.0 |
| LightGBM_L1 | R2_GlobalTabularGBDT | 0.3446 | 0.7024 | 0.5666 | 0.2977 | 0.7508 | 0.3357 | 0.0 |
| R5_TwoStage_Hurdle | R5_MultiResAugmented | 0.3448 | 0.7122 | 0.5717 | 0.2943 | 0.9218 | 0.6057 | 0.0 |
| TwoStage_Hurdle_Standalone | R4_HurdleAndMeta | 0.3471 | 0.7070 | 0.5720 | 0.2988 | 0.9041 | 0.5054 | 0.0 |
| CatBoost_MAE | R2_GlobalTabularGBDT | 0.3483 | 0.7098 | 0.5680 | 0.2993 | 0.7373 | 0.3366 | 0.0 |
| R5_SparseRegime_LGBM | R5_MultiResAugmented | 0.3484 | 0.7250 | 0.5735 | 0.2969 | 0.9218 | 0.6057 | 0.0 |
| Res_LightGBM_L1 | R4_ResidualStack | 0.3518 | 0.7154 | 0.5704 | 0.2964 | 0.7502 | 0.3735 | 0.0 |
| Res_XGBoost_L1 | R4_ResidualStack | 0.3520 | 0.7157 | 0.5688 | 0.3009 | 0.7461 | 0.3563 | 0.0 |
| LightGBM_Huber | R2_GlobalTabularGBDT | 0.3539 | 0.6894 | 0.5731 | 0.3116 | 0.7354 | 0.3258 | 0.0 |
| Res_CatBoost_MAE | R4_ResidualStack | 0.3550 | 0.7216 | 0.5716 | 0.3030 | 0.7357 | 0.3326 | 0.0 |
| HistGBDT_Res_L1 | R3_SpecializedSparse | 0.3553 | 0.7217 | 0.5746 | 0.2983 | 0.7482 | 0.3839 | 0.0 |
| Res_LightGBM_Huber | R4_ResidualStack | 0.3622 | 0.7045 | 0.5808 | 0.3148 | 0.7352 | 0.3357 | 0.0 |
| PyTorch_MaskedResNet_Hurdle | R3_SpecializedSparse | 0.3683 | 0.7303 | 0.5811 | 0.3182 | 0.8739 | 0.5414 | 0.0 |
| ExtraTrees_Hybrid | R3_SpecializedSparse | 0.4044 | 0.7492 | 0.6274 | 0.3497 | 0.6931 | 0.2887 | 0.0 |
| LatentKNN_Weighted | R1_MatrixAndPeer | 0.4616 | 0.9130 | 0.8424 | 0.3926 | 0.6807 | 0.2424 | 0.0 |
| TemporalALS_Asinh_d24 | R1_MatrixAndPeer | 0.4787 | 0.8787 | 0.7345 | 0.4005 | 0.6404 | 0.2889 | 0.0 |
| TemporalALS_L2_d32 | R1_MatrixAndPeer | 0.5270 | 0.9180 | 0.7604 | 0.4564 | 0.6198 | 0.2612 | 0.0 |
| MedianCarry_Peer | R1_MatrixAndPeer | 0.5356 | 1.0791 | 0.8847 | 0.5220 | 0.7230 | 0.4863 | 0.0 |
| TemporalALS_Huber_d24 | R1_MatrixAndPeer | 0.5407 | 0.9457 | 0.7761 | 0.4492 | 0.6247 | 0.2870 | 0.0 |

*(Full JSON: [sparse_imputation_leaderboard.json](file:///Users/quinndupont/dev/bit/temp-climate-indicators-explorer/benchmarks/sparse_imputation_leaderboard.json))*

---

## 4. Forecasting Benchmarks (`R2_TemporalTail_2023_2026` & `R2b_OwnSeries_Global_Temporal`)

Evaluated strictly causally in [benchmark_forecasting_2026.py](file:///Users/quinndupont/dev/bit/temp-climate-indicators-explorer/pipeline/benchmark_forecasting_2026.py) with training cutoff `<= 2022` and holdout evaluation on `2023–2026` (`5,845` panel cells in `R2`, `1,415` cells in `R2b`):

### `R2_TemporalTail_2023_2026` (Panel Indicators)

| Model | `cell_z_MAE` | `cell_z_RMSE` | `macro_ind_z_MAE` | `ZeroHeavy_z_MAE` | `bound_viol_%` |
|---|---:|---:|---:|---:|---:|
| **PureCausal_CatBoost_Shrink** | **0.3404** | **0.9233** | **0.6184** | **0.2294** | **0.0** |
| PureCausal_MetaEnsemble_v2 | 0.3408 | 0.9225 | 0.6216 | 0.2397 | 0.0 |
| PureCausal_XGBoost_Shrink | 0.3422 | 0.9233 | 0.6269 | 0.2452 | 0.0 |
| Theta_Forecast | 0.3435 | 0.9212 | 0.6298 | 0.2524 | 0.0 |
| PureCausal_LightGBM_Shrink | 0.3435 | 0.9284 | 0.6221 | 0.2348 | 0.0 |
| LastValueCarry | 0.3447 | 0.9228 | 0.6302 | 0.2520 | 0.0 |
| DampedHolt_ETS | 0.3477 | 0.9307 | 0.6365 | 0.2488 | 0.0 |
| Ridge_AR_Drift | 0.3533 | 0.9485 | 0.6376 | 0.2461 | 0.0 |

Conformal p90 residual half-widths (`horizon_p90_z_radius`): `h=1: 0.9208`, `h=2: 0.6705`, `h=3: 1.1168`, `h=4: 2.3509`.

### `R2b_OwnSeries_Global_Temporal` (`rReg 2/3/4`, `1,415` Holdout Cells)

| Model | `cell_z_MAE` | `cell_z_RMSE` |
|---|---:|---:|
| **Theta_Forecast** | **0.9584** | **1.2910** |
| LastValueCarry | 0.9601 | 1.2952 |
| Ridge_Shrink_Trend | 0.9608 | 1.2970 |
| DampedHolt_ETS | 0.9688 | 1.3138 |

*(Full JSON: [forecasting_2026_leaderboard.json](file:///Users/quinndupont/dev/bit/temp-climate-indicators-explorer/benchmarks/forecasting_2026_leaderboard.json))*

---

### Round 6: PriorLabs Cloud TabPFN v4 + R5 Hybrid (`R5_Plus_TabPFN_NestedBlend`)

Evaluated on the identical 3-fold `R1_CountrySeries_3Fold` split (`45,257` observed cells) via [benchmark_tabpfn_cloud.py](file:///Users/quinndupont/dev/bit/temp-climate-indicators-explorer/pipeline/benchmark_tabpfn_cloud.py) ([tabpfn_cloud_benchmark.json](file:///Users/quinndupont/dev/bit/temp-climate-indicators-explorer/benchmarks/tabpfn_cloud_benchmark.json)):

| Model | `cell_z_MAE` | `cell_z_RMSE` | `macro_ind_z_MAE` | `ZeroHeavy_z_MAE` | `mean_Spearman_rho` | `Occ_AUROC` | `Zero_F1*` | `bound_viol_%` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **R5_Plus_TabPFN_NestedBlend** | **0.3287** | **0.6789** | **0.5538** | **0.2843** | **0.5614** | **0.9324** | **0.7027** | **0.0** |
| TabPFN_Cloud_Asinh_Bag3 | 0.3305 | 0.6758 | 0.5636 | 0.2848 | 0.5693 | 0.9292 | 0.6988 | 0.0 |
| TabPFN_Cloud_Combined | 0.3332 | 0.6704 | 0.5592 | 0.2887 | 0.5683 | 0.9292 | 0.6988 | 0.0 |
| RegimeSwitching_MetaEnsemble_v3 | 0.3340 | 0.6991 | 0.5579 | 0.2877 | 0.5321 | 0.9218 | 0.6826 | 0.0 |
| TabPFN_Cloud_RawZ_Bag3 | 0.3391 | 0.6751 | 0.5581 | 0.2952 | 0.5672 | 0.9292 | 0.6988 | 0.0 |

*(Previous `best_model` `RegimeSwitching_MetaEnsemble_v3` `cell_z_MAE = 0.3340` → upgraded to `R5_Plus_TabPFN_NestedBlend` `cell_z_MAE = 0.3287` in rebuilt shards.)*

---

## 5. Reproduction Commands

```bash
.venv/bin/python -m pipeline.extract_panel
.venv/bin/python -m pipeline.exa_enrich_2026
.venv/bin/python -m pipeline.exa_enrich_2026_v2
.venv/bin/python -m pipeline.benchmark_sparse_imputation
.venv/bin/python -m pipeline.iterate_sparse_round5
.venv/bin/python -m pipeline.benchmark_forecasting_2026
.venv/bin/python -u -m pipeline.rebuild_explorer
.venv/bin/python -m unittest -v tests/test_dataset_integrity.py
```
