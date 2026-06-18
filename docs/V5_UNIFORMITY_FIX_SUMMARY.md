# KRONOS V5 — Signature Uniformity Fix Summary

**Date:** 2026-06-15  
**Branch:** `v5-cfg-engine-fix`

---

## What Was Done

Applied targeted signature uniformity fixes to **4 special files** that were missing `**kwargs: Any` in their function signatures. These files have genuine extra functional parameters beyond the canonical 4 (`df`, `W_t`, `epsilon_t`, `symbol`) — those were **preserved**.

### Files Modified

| File | Before | After | Change |
|------|--------|-------|--------|
| **point_46.py** | `symbol: str = ''` (no kwargs) | `symbol: str = '',\n    **kwargs: Any` | Added `**kwargs: Any` |
| **point_47.py** | `symbol: str = ''` (no kwargs) | `symbol: str = '',\n    **kwargs: Any` | Added `**kwargs: Any` |
| **point_49.py** | `symbol: str = ''` (no kwargs) | `symbol: str = '',\n    **kwargs: Any` | Added `**kwargs: Any` |
| **point_50.py` | `symbol: str = "",` (no kwargs) | `symbol: str = "",\n    **kwargs: Any` | Added `**kwargs: Any` |

### Files Deferred

| File | Reason |
|------|--------|
| **point_62.py** | `W_t: int` / `epsilon_t: float` → `np.ndarray` is a **breaking change**. Needs caller analysis before conversion. Currently the only file still missing `**kwargs: Any`. |

### Safety Measures
- `.bak.uniformity` backup created for each modified file (4 total)
- Dry-run plan approved by user before application
- Code reviewer verified all changes (no functional logic altered)
- No cfg/engine injections (none of these files reference `cfg` or `engine`)

---

## Current State: All 100 Files

### Signature Compliance

| Metric | Count | Change |
|--------|:-----:|:------:|
| **Perfect Canonical** (df+W_t+eps+symbol+**kwargs → pd.Series, no extra params) | **56/100** | ▲ +3 (was 53) |
| Has `**kwargs: Any` | **99/100** | ▲ +4 (was 95) |
| Has cfg+engine wiring | 46/100 | — |
| Has backup file | 51/100 | — |
| Still missing `**kwargs` | 1 (point_62) | Deferred |

### Files with Extra/Custom Parameters (44 files, by category)

**Column-selection params:**
- `feature_cols`: point_46, point_75, point_77, point_81, point_82, point_84, point_86, point_89
- `target_col`: point_46, point_49, point_63, point_65, point_66, point_69, point_70, point_72, point_74, point_76, point_85, point_86, point_87
- `target_x_col` / `target_y_col`: point_47, point_50, point_68, point_73
- `pred_col` / `actual_col`: point_83, point_88
- `asset_cols`: point_62, point_96, point_99
- `asset_a_col` / `asset_b_col`: point_68, point_73

**Return/market params:**
- `returns_col`: point_100, point_98
- `strategy_ret_col`: point_90, point_94
- `market_returns`: point_71
- `current_strategy_returns`: point_80

**Order-book params:**
- `bid_size_col` / `ask_size_col`: point_92
- `queue_col` / `fill_col` / `cancel_col`: point_97
- `close_col` / `volume_col` / `order_size_col`: point_91

**Misc functional params:**
- `benchmark_df`: point_67
- `model_pred_cols`: point_85
- `timestamp_col`: point_93
- `metric_col`: point_95
- `raw_vol`, `engine` (named param): point_61
- `n_splits`, `k_test`: point_79
- `volume_col`, `lookback`: point_100
- `vol_lookback`: point_98
- `engine` (named param): point_61

### Return Type Distribution

| Return Type | Count | Notes |
|-------------|:-----:|-------|
| `pd.Series` | 82 | Canonical-preferred |
| `pd.DataFrame` | 18 | Multi-column output (covariance, masks, DTW alignment, etc.) |

---

## Session Artifacts

| Artifact | Description |
|----------|-------------|
| `scripts/v5_fix_cfg_engine_safe.py` | Safe cfg/engine wiring fixer (dry-run first, .bak.cfg_engine backups) |
| `scripts/v5_fix_signatures_safe.py` | Safe signature fixer (classifies 100 files into 6 categories) |
| `docs/V5_CFG_ENGINE_FIX_SUMMARY.md` | Summary of cfg/engine wiring fix (46 files + 1 critical regression caught) |
| `docs/V5_SIGNATURE_DRY_RUN_REPORT.md` | Dry-run report of signature classification across all 100 files |
| `docs/V5_HIDDEN_EXTRA_PARAMS_AUDIT.md` | Audit of all non-canonical parameters across 100 files |
| `docs/V5_SPECIAL_FILES_DRY_RUN_PLAN.md` | Dry-run plan for 5 special files with before/after diffs |
| `docs/V5_UNIFORMITY_FIX_SUMMARY.md` | **This file** — summary of applied uniformity fixes |
| `docs/KRONOS_V5_MASTER_REMEDIATION_SUMMARY.md` | Consolidated master roadmap linking all reports |
| `docs/KRONOS_V5_SOVEREIGNTY_AUDIT_REPORT.md` | Comprehensive static analysis across all 100 files |

---

## Remaining Roadmap

| Priority | Task | Effort | Dependencies |
|:--------:|------|:------:|:------------:|
| **P0** | Fix point_62 (add `**kwargs`, convert W_t/eps types, add `symbol`) | 30m | Caller analysis |
| **P1** | Purge `_DEFAULT_CONFIG` from 47 affected files | 2h | — |
| **P1** | Add `ascontiguousarray()` wrappers before njit calls (~28 files) | 1h | — |
| **P2** | Replace hardcoded priors with cfg lookups (~175 instances across 69 files) | 3h | — |
| **P2** | Add `name=` to pd.Series returns where missing | 30m | — |
| **P3** | Reconcile `Union[float, np.ndarray]` type hints for W_t/epsilon_t (38 files) | 2h | — |
| **P3** | Add `# DataFrame return (multi-column)` comments to 18 files | 15m | — |
