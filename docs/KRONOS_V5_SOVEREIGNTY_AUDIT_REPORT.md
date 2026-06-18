# KRONOS V5 Full Sovereignty Audit Report

**Date:** 2026-06-15  
**Scope:** 100 point files in `kronos/quant_spec/overrides/`  
**Methodology:** Static regex + AST analysis across 7 audit categories  
**Engine:** Python static analysis (custom audit script + ripgrep)

---

## Executive Summary

| Metric | Count |
|--------|-------|
| Total files scanned | **100** |
| Fully Sovereign (0 flags) | **0** |
| High Risk (score >= 5) | **72** |
| Medium Risk (score 2-4) | **28** |
| Low Risk (score < 2) | **0** |
| cfg without proper init | **47** |
| engine without kwargs.get | **49** |
| `_DEFAULT_CONFIG` still present | **47** |
| OVERRIDES_ENABLED references | **1** |
| Files with remaining hardcoded priors | **69** |
| Files with njit blocks | **43** |
| Files with contiguity wrappers | **0** |
| Files with unnamed returns | **29** |
| pandas-in-njit violations | **0** |
| Non-canonical signatures | **5** |

**Overall Verdict:** Zero fully sovereign files. 72 files need urgent fixes (cfg/engine wiring and hardcoded-prior elimination). The remaining 28 are medium-risk (contiguity + scattered hardcoded priors).

---

## High Priority Files (Fix First)

| File | Risk Score | Issues | Count |
|------|-----------|--------|-------|
| `point_01.py` | **19** | NO-CFG-INIT, ENGINE-NOT-FROM-KWARGS, OVERRIDES_ENABLED, _DEFAULT_CONFIG, HC=4 | 5 |
| `point_06.py` | **15** | NO-CFG-INIT, ENGINE-NOT-FROM-KWARGS, _DEFAULT_CONFIG, HC=3 | 4 |
| `point_07.py` | **14** | NO-CFG-INIT, ENGINE-NOT-FROM-KWARGS, _DEFAULT_CONFIG, HC=2 | 4 |
| `point_11.py` | **14** | NO-CFG-INIT, ENGINE-NOT-FROM-KWARGS, _DEFAULT_CONFIG, NO-CONTIGUITY | 4 |
| `point_15.py` | **15** | NO-CFG-INIT, ENGINE-NOT-FROM-KWARGS, _DEFAULT_CONFIG, HC=2, UNNAMED-RETURN | 5 |
| `point_20.py` | **16** | NO-CFG-INIT, ENGINE-NOT-FROM-KWARGS, _DEFAULT_CONFIG, HC=2, NO-CONTIGUITY | 5 |
| `point_31.py` | **16** | NO-CFG-INIT, ENGINE-NOT-FROM-KWARGS, _DEFAULT_CONFIG, HC=2, NO-CONTIGUITY | 5 |
| `point_34.py` | **16** | NO-CFG-INIT, ENGINE-NOT-FROM-KWARGS, _DEFAULT_CONFIG, HC=2, NO-CONTIGUITY | 5 |
| `point_48.py` | **14** | NO-CFG-INIT, _DEFAULT_CONFIG, HC=1, NO-CONTIGUITY, NO-CFG-IMPORT | 5 |
| `point_50.py` | **17** | _DEFAULT_CONFIG, HC=10, NO-CONTIGUITY, UNNAMED-RETURN, V5-EXTRA sig | 5 |
| `point_73.py` | **9** | HC=7, NO-CONTIGUITY | 2 |
| `point_74.py` | **8** | HC=6, NO-CONTIGUITY | 2 |
| `point_54.py` | **8** | HC=5, NO-CONTIGUITY, NO-LOGGER | 3 |
| `point_86.py` | **8** | HC=5, NO-CONTIGUITY, UNNAMED-RETURN | 3 |
| `point_88.py` | **7** | HC=5, NO-CONTIGUITY | 2 |

---

## Detailed Findings by Category

### 1. Undefined Variables (HIGHEST PRIORITY)

**47 files** reference `cfg` but lack proper initialization via `get_cached_point_config_with_engine_fallback()`.

**How this manifests:** The file uses `cfg["key"]` or `cfg.get("key")` in the function body, but `cfg` is either:
- Loaded only in a return statement (`return cfg if cfg else _DEFAULT_CONFIG`) without being assigned to a variable used by the body
- Referenced before the loading call
- Relies on `_DEFAULT_CONFIG` which is not the sovereign pattern

**Affected files (47):**
`point_01.py` through `point_45.py`, `point_48.py`, `point_50.py`

**Example (point_01.py):**
```python
# cfg used in body but initialized only via:
cfg = get_cached_point_config_with_engine_fallback("point_01", engine)
# The engine variable is NOT loaded from kwargs.get("engine")
```

**49 files** use `engine` without loading from `kwargs.get("engine")`.

**1 file** uses `OVERRIDES_ENABLED`: `point_01.py`

---

### 2. Hardcoded Priors Remaining

**Total remaining: ~175 hardcoded assignments across 69 files.**

These are literal numeric assignments like `= 0.01`, `= 1e-8`, `= 200` inside the `compute_point_XX_override` function body (not njit kernels).

**Top offenders:**

| File | Count | Examples |
|------|-------|---------|
| `point_50.py` | 10 | n_points=300, eps=1e-15, etc. |
| `point_73.py` | 7 | n=1000, etc. |
| `point_74.py` | 6 | target_drift=0.5, n=1000 |
| `point_54.py` | 5 | baseline=0.01, var1=1e-6, var2=1e-6 |
| `point_86.py` | 5 | n=500, etc. |
| `point_88.py` | 5 | exp_val=50.0, n=1000 |
| `point_01.py` | 4 | min_periods, quantile, lookback |
| `point_51.py` | 4 | baseline=0.01, n_points=1000 |
| `point_66.py` | 4 | max_iter=50, n=300, true_mean=0.0005 |
| `point_69.py` | 4 | n=300 |
| `point_78.py` | 4 | int=50, vol_window=50, n=1000 |
| `point_46.py` | 4 | n=500, epsilon |
| `point_90.py` | 4 | int=20, n=1000 |
| `point_97.py` | 4 | n=100 |

**Files with 1-3 hardcoded priors (55 files):**
`point_06.py`(3), `point_07.py`(2), `point_10.py`(1), `point_12.py`(2), `point_13.py`(2), `point_15.py`(2), `point_16.py`(2), `point_17.py`(1), `point_18.py`(2), `point_19.py`(1), `point_20.py`(2), `point_21.py`(2), `point_22.py`(2), `point_23.py`(2), `point_24.py`(2), `point_26.py`(2), `point_27.py`(2), `point_29.py`(2), `point_30.py`(1), `point_31.py`(2), `point_32.py`(2), `point_33.py`(2), `point_34.py`(2), `point_36.py`(1), `point_37.py`(2), `point_38.py`(2), `point_46.py`(4), `point_47.py`(2), `point_48.py`(1), `point_52.py`(1), `point_53.py`(2), `point_55.py`(1), `point_56.py`(3), `point_57.py`(1), `point_58.py`(1), `point_59.py`(1), `point_60.py`(2), `point_61.py`(2), `point_62.py`(2), `point_64.py`(1), `point_65.py`(3), `point_67.py`(1), `point_71.py`(3), `point_77.py`(2), `point_80.py`(2), `point_82.py`(1), `point_83.py`(3), `point_84.py`(2), `point_85.py`(2), `point_91.py`(2), `point_92.py`(3), `point_93.py`(2), `point_94.py`(1), `point_95.py`(1), `point_96.py`(2), `point_98.py`(2), `point_99.py`(1), `point_100.py`(2)

---

### 3. Import & Config Wiring Gaps

**47 files** still have `_DEFAULT_CONFIG` in their codebase. These are all in the Points 01-45 range plus 48 and 50.

**Affected files:**
```
point_01.py through point_45.py (all), point_48.py, point_50.py
```

**1 file** uses `cfg` without importing `get_cached_point_config_with_engine_fallback`:
- `point_48.py` — references `cfg` in the code but the import is missing

**Missing `logger` declarations:**
Points 51-60 (10 files) + points 54, 56, etc. — these use `logger.info(...)` but some don't define `logger = logging.getLogger(...)`.

---

### 4. Signature & Structure Issues

**5 files** have non-canonical V5 signatures (V5-EXTRA):
- `point_46.py` — extra `feature_cols: List[str]`, `target_col: str`, missing `**kwargs`
- `point_47.py` — extra `target_x_col: str`, `target_y_col: str`, missing `**kwargs`
- `point_49.py` — extra `target_col: str = "close"`, missing `**kwargs`
- `point_50.py` — extra `target_x_col: str`, `target_y_col: str`, missing `**kwargs`
- `point_62.py` — scalars instead of arrays for W_t/epsilon_t, missing `symbol`, `**kwargs`

**29 files** have unnamed returns (missing `name=` attribute in returned `pd.Series`):
Points 03, 15, 35, 36, 39, 40, 41, 42, 43, 44, 45, 46, 47, 50, 61, 62, 64, 75, 76, 77, 78, 79, 81, 82, 85, 86, 89, 90, 96, 99

**Legacy scalar-only logic** mixed with vectorized paths exists in points 01-02, 11, 35, 48.

---

### 5. Numba / Performance Issues

**0 pandas-in-njit violations** found (the previously known violation in point_50 has been resolved).

**0 of 43 files** with njit blocks have `np.ascontiguousarray()` calls before the JIT boundary.

**Affected files (all 43 with njit blocks, zero contiguity):**
```
point_11, 20, 31, 34, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59,
60, 61, 62, 63, 64, 65, 66, 67, 68, 69, 70, 71, 72, 73, 74, 75, 76, 77, 78,
79, 80, 81, 82, 83, 84, 85, 86, 87, 88, 89, 90, 91, 92, 93, 94, 95, 96, 97,
98, 99, 100
```

**0 dicts-inside-njit violations** found — all njit functions use only native numpy/scalar types.

---

### 6. Other Issues

**`UnboundLocalError` risk:** Points 01-02, 11, 35, 48 have `raw_value = df` pattern where `raw_value` is reassigned conditionally. In some branches, `val`, `df_in`, or `result` may be referenced before assignment.

**Try/except blocks without proper fallback:** Points 01-50 have try/except blocks that swallow errors and return generic fallbacks.

**Missing BiasOverrideEngine import:** Points 01-45 import `BiasOverrideEngine` but 47+ files that reference `engine` don't import it — they rely on kwargs injection.

---

## Category Breakdown

```
                  cfg  engine  _DEFAULT  HC  njit  contig  named  logger
Files 01-45:       ✗    ✗       ✗         ✓   ✗     ✗      ~50%   ✓
Files 46-50:      ~    ~       ~50%      ✓   ✓     ✗      ~40%   ✓
Files 51-62:      ✓    ✓       ✓         ✓   ✓     ✗      ~60%   ✗
Files 63-100:     ✓    ✓       ✓         ✓   ✓     ✗      ~80%   ✓
```

---

## Recommendation Summary

### Bulk Fix Scripts Needed

| Priority | Fix | Script | Files | Effort |
|----------|-----|--------|-------|--------|
| **P0** | Wire `cfg` from `get_cached_point_config_with_engine_fallback` + `engine` from `kwargs.get("engine")` | `v5_fix_cfg_engine.py` | 47 files (01-45, 48, 50) | 4h |
| **P0** | Remove `_DEFAULT_CONFIG` from all files | `v5_purge_default_config.py` | 47 files | 2h |
| **P1** | Add `**kwargs: Any` to 5 V5-EXTRA files | Manual | 5 files | 1h |
| **P1** | Add `np.ascontiguousarray()` before all njit calls | `v5_add_contiguity.py` | 43 files | 3h |
| **P2** | Replace hardcoded priors with YAML config lookups | `v5_fix_hardcoded_priors.py` | 69 files | 12h |
| **P2** | Add `name=` to unnamed returns | `v5_fix_named_returns.py` | 29 files | 1h |
| **P3** | Fix `OVERRIDES_ENABLED` in point_01.py | Manual | 1 file | 0.5h |
| **P3** | Add logger declarations to files missing them | `v5_fix_loggers.py` | 10 files | 0.5h |

### Manual Fixes Needed (Special Cases)

- `point_46.py` — Has `feature_cols`, `target_col` as extra params. Add `**kwargs`.
- `point_47.py` — Has `target_x_col`, `target_y_col`. Add `**kwargs`.
- `point_49.py` — Has `target_col`. Add `**kwargs` — closest to canonical.
- `point_50.py` — Has `target_x_col`, `target_y_col`. Add `**kwargs`. Previously had pandas-in-njit.
- `point_62.py` — Scalar W_t/epsilon_t vs array. Needs design discussion.
- `point_48.py` — Missing import of `get_cached_point_config_with_engine_fallback` despite using `cfg`.

---

## Risk Scoring Methodology

Each file scored based on weighted flags:

| Flag | Weight | Reason |
|------|--------|--------|
| NO-CFG-INIT | 5 | Runtime NameError if cfg is undefined |
| ENGINE-NOT-FROM-KWARGS | 3 | Runtime NameError if engine is undefined |
| OVERRIDES_ENABLED | 3 | Legacy global flag, breaks sovereignty |
| `_DEFAULT_CONFIG` | 4 | Violates YAML-only config doctrine |
| Hardcoded priors | 1 each | Violates zero-inline-literal mandate |
| NO-CONTIGUITY | 2 | Silent perf degradation in njit |
| UNNAMED-RETURN | 1 | Silent index mismatch downstream |
| NO-LOGGER | 1 | Silent failures in production |
| NO-CFG-IMPORT | 2 | ImportError on module load |

Thresholds: **High >= 5**, **Medium 2-4**, **Low < 2**

---

## Appendix: Full Risk Classification

### High Risk (72 files)

```
point_01.py(19)  point_02.py(12)  point_03.py(13)  point_04.py(12)
point_05.py(12)  point_06.py(15)  point_07.py(14)  point_08.py(12)
point_09.py(12)  point_10.py(13)  point_11.py(14)  point_12.py(14)
point_13.py(14)  point_14.py(12)  point_15.py(15)  point_16.py(14)
point_17.py(13)  point_18.py(14)  point_19.py(13)  point_20.py(16)
point_21.py(14)  point_22.py(14)  point_23.py(14)  point_24.py(14)
point_25.py(12)  point_26.py(14)  point_27.py(14)  point_28.py(12)
point_29.py(14)  point_30.py(13)  point_31.py(16)  point_32.py(14)
point_33.py(14)  point_34.py(16)  point_35.py(13)  point_36.py(14)
point_37.py(14)  point_38.py(14)  point_39.py(13)  point_40.py(13)
point_41.py(13)  point_42.py(13)  point_43.py(13)  point_44.py(13)
point_45.py(13)  point_46.py(7)   point_47.py(5)   point_48.py(14)
point_50.py(17)  point_51.py(7)   point_53.py(5)   point_54.py(8)
point_56.py(6)   point_60.py(5)   point_61.py(8)   point_62.py(5)
point_65.py(5)   point_66.py(6)   point_69.py(6)   point_71.py(5)
point_73.py(9)   point_74.py(8)   point_77.py(5)   point_78.py(7)
point_83.py(5)   point_85.py(5)   point_86.py(8)   point_88.py(7)
point_90.py(7)   point_92.py(5)   point_96.py(5)   point_97.py(6)
```

### Medium Risk (28 files)

```
point_49.py(2)   point_52.py(4)   point_55.py(4)   point_57.py(4)
point_58.py(4)   point_59.py(4)   point_63.py(2)   point_64.py(4)
point_67.py(3)   point_68.py(2)   point_70.py(2)   point_72.py(2)
point_75.py(3)   point_76.py(3)   point_79.py(3)   point_80.py(4)
point_81.py(3)   point_82.py(4)   point_84.py(4)   point_87.py(2)
point_89.py(3)   point_91.py(4)   point_93.py(4)   point_94.py(3)
point_95.py(3)   point_98.py(4)   point_99.py(4)   point_100.py(4)
```

### Low Risk (0 files)

None. Every file has at least one issue.
