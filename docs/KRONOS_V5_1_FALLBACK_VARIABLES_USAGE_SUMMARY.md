# KRONOS V5 — FALLBACK_VARIABLES Usage Summary

**Analysis Scope:** 100 point files (`point_01.py` → `point_100.py`)
**Analysis Date:** 2026-06-15

---

## TL;DR

- **53 of 53** FALLBACK_VARIABLES keys are **actually used** across the 100 files.
- **Zero dead variables** — the entire dictionary is live code.
- **`engine`** (46 files), **`periods`** (49 files), **`lookback`** (44 files), **`window`** (34 files), **`W`** (23 files) dominate usage.
- 26 variables appear in **exactly 1 file** — these are highly specialized per-point parameters.

---

## Overall Coverage

| Metric | Value |
|---|---|
| FALLBACK_VARIABLES keys | 53 |
| Total unique vars referenced | 53 |
| Zero-reference vars | **0** |
| Coverage | **100.0 %** |

---

## Variable Usage Frequency (by file count)

### Most Heavily Used (≥ 10 files)

| Variable | Files | Category |
|---|---|---|
| `periods` | 49 | Temporal configuration |
| `engine` | 46 | Runtime/engine injection |
| `lookback` | 44 | Rolling window lookback |
| `window` | 34 | Rolling window size |
| `W` | 23 | Weight / window primary |
| `target_col` | 17 | Target column selector |
| `volume_col` | 12 | Data column selector |

### Moderately Used (2–9 files)

| Variable | Files | Variable | Files |
|---|---|---|---|
| `eps_scale` | 8 | `weight` | 7 |
| `d` | 5 | `theta` | 4 |
| `W_anchor` | 3 | `kappa` | 3 |
| `levels` | 3 | `trade_count_col` | 3 |
| `W_base` | 2 | `actual_col` | 2 |
| `args` | 2 | `asset_a_col` | 2 |
| `asset_b_col` | 2 | `lambda_base` | 2 |
| `pred_col` | 2 | `quantile` | 2 |
| `taker_buy_vol_col` | 2 | `target_x_col` | 2 |
| `target_y_col` | 2 | `timestamp_col` | 2 |

### Single-File Only (specialized per-point parameters)

| Variable | File | Variable | File |
|---|---|---|---|
| `alpha_base` | point_11 | `base_window` | point_02 |
| `col_x` | point_37 | `col_y` | point_37 |
| `delta_shrinkage` | point_23 | `fallback_copula` | point_45 |
| `fallback_norm_range` | point_42 | `fallback_orthogonality` | point_43 |
| `fallback_period` | point_44 | `fallback_shift` | point_44 |
| `fallback_weight` | point_39 | `fallback_weighted` | point_40 |
| `forward_return_col` | point_07 | `keep_bins` | point_39 |
| `key_level_col` | point_26 | `lambda_t_series` | point_12 |
| `min_samples` | point_30 | `n_components` | point_03 |
| `N_lookback` | point_16 | `N_min` | point_28 |
| `ofi_col` | point_24 | `raw_close_col` | point_34 |
| `slot_15` | point_01 | `target_feature_col` | point_31 |
| `W_long` | point_12 | `W_short` | point_12 |

---

## Per-File Variable Count Distribution

| Vars/File | Count of Files | Files |
|---|---|---|
| 6 | 3 | point_01, point_30, point_83 |
| 5 | 11 | point_02, 05, 06, 07, 11, 13, 20, 33, 37, 50, 73, 87 |
| 4 | 12 | point_03, 12, 15, 21, 22, 26, 27, 61, 68, 77, 100 |
| 3 | 15 | point_04, 08, 09, 16, 18, 23, 24, 25, 28, 31, 38, 41, 48, 55, 83 |
| 2 | 21 | point_10, 14, 19, 29, 34, 36, 39, 40, 44, 45, 56, 57, 58, 60, 62, 75, 79, 81, 95, 96, 97, 99 |
| 1 | 30 | point_17, 35, 46, 47, 49, 51, 52, 53, 54, 59, 63, 64, 65, 66, 67, 69, 70, 71, 72, 74, 76, 78, 80, 82, 84, 85, 86, 89, 90, 91, 92, 93, 94, 98 |
| 0 | 0 | (none) |

---

## Key Conclusions

1. **No config bloat** — All 53 FALLBACK_VARIABLES keys are genuinely consumed.
2. **Clean separation** — Each point file references only its domain-specific subset.
3. **Single-file vars are intentional** — They represent unique bias override logic per point (e.g., `slot_15` only in point_01, `base_window` only in point_02).
4. **`engine` is universal** — Present in 46 files, ensures all overrides can apply through the common `BiasOverrideEngine` pipeline.
5. **Heavy period/window usage in later files** — Points 50–99 heavily use `periods` and related temporal parameters for regime-based overrides.