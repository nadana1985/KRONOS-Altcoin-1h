# KRONOS V5 — Master Remediation Summary

**Date:** 2026-06-15  
**Scope:** All 100 point files in `kronos/quant_spec/overrides/`  
**Session:** Initial audit → Signature scan → cfg/engine wiring fix → Hidden params audit

---

## Session Overview

```
Initial Audit ──┬── Sovereignty Audit (7 categories, 100 files)
                ├── Signature Scan (95 compliant, 5 V5-EXTRA)
                ├── cfg + engine Wiring Fix (46 files modified, 1 restored)
                └── Hidden Params Audit (0 perfect canonical, 5 missing kwargs)
```

---

## 1. Files Created

| File | Purpose | Status |
|------|---------|--------|
| `scripts/v5_fix_signatures_safe.py` | Dry-run-safe canonical signature fixer | ✅ Created, dry-run verified |
| `scripts/v5_fix_cfg_engine_safe.py` | cfg + engine wiring injector with backup | ✅ Created, applied to 46 files |
| `docs/KRONOS_V5_SOVEREIGNTY_AUDIT_REPORT.md` | Full 7-category sovereignty audit | ✅ Complete |
| `docs/V5_SIGNATURE_DRY_RUN_REPORT.md` | Signature compliance scan results | ✅ Complete |
| `docs/V5_CFG_ENGINE_FIX_SUMMARY.md` | cfg/engine wiring fix details + lessons | ✅ Complete |
| `docs/V5_HIDDEN_EXTRA_PARAMS_AUDIT.md` | Extra parameters deep-dive across 100 files | ✅ Complete |
| `docs/KRONOS_V5_SOVEREIGN_REMEDIATION_PLAN.md` | Original remediation plan | ✅ Updated |

---

## 2. What Was Fixed

### cfg + engine Wiring (46 files)

Injected sovereign config loading into files that used `cfg` or `engine` without proper initialization:

| Injection | Files |
|-----------|-------|
| `engine = kwargs.get("engine")` | 46 files (points 01-45, 48) |
| `cfg = get_cached_point_config_with_engine_fallback(...)` | 46 files (points 01-45, 48) |
| Missing import added | 1 file (point_48) |

**Branch:** `v5-cfg-engine-fix`  
**Backups:** 47 `.bak.cfg_engine` files created

---

## 3. Critical Regression Caught

**point_61.py** had `engine` as a named function parameter. The original script injected `engine = kwargs.get("engine")`, which would shadow the parameter and break runtime.

**Resolution:**
- Restored from `.bak.cfg_engine` backup
- Added `_engine_is_func_param()` guard to the script
- Re-ran — confirmed 0 remaining issues

**Lesson:** Always check if `engine` is a function parameter before injecting kwargs fallback.

---

## 4. Audits: Current State Across 100 Files

### Signature Compliance

| Classification | Count | Files |
|---------------|-------|-------|
| Pure canonical (df, W_t, eps, symbol, **kwargs, pd.Series) | 53 | points 01-45, 48, 51-60 |
| Canonical + extra optional params (has **kwargs) | 23 | points 63-100 (many with `target_col`, `feature_cols`, etc.) |
| Missing `**kwargs: Any` (P0 fix) | **5** | **46, 47, 49, 50, 62** |
| Non-standard return type (`pd.DataFrame`) | 18 | multi-column outputs (covariance, probabilities, masks) |
| Non-standard first param | 1 | point_61 (`raw_vol` instead of `df`) |

### Sovereignty Risk Scores

| Risk Level | Count | Score Range |
|-----------|-------|-------------|
| High Risk | 72 | score >= 5 |
| Medium Risk | 28 | score 2-4 |
| Low Risk | 0 | score < 2 |

### Remaining Issues

| Issue | Count | Priority | Script Needed |
|-------|-------|----------|--------------|
| `_DEFAULT_CONFIG` still present | 47 | P0 | `v5_purge_default_config_safe.py` |
| Hardcoded priors (~175 total) | 69 | P2 | `v5_fix_hardcoded_priors_safe.py` |
| Missing contiguity wrappers | 43 | P1 | `v5_add_contiguity_safe.py` |
| Unnamed returns | 29 | P2 | `v5_fix_named_returns_safe.py` |
| Missing `**kwargs: Any` | 5 | P0 | Manual script |
| `OVERRIDES_ENABLED` reference | 1 | P3 | Manual fix |
| Missing loggers | 10 | P3 | `v5_fix_loggers_safe.py` |

---

## 5. Key Findings Summary

### Config Architecture

- **47 files** (points 01-45, 48, 50) still carry `_DEFAULT_CONFIG` — should use YAML-only config from `override_config_cache.py`
- **46 files** now properly wire `engine` from kwargs and `cfg` from `get_cached_point_config_with_engine_fallback()`
- **1 file** (point_01) still references `OVERRIDES_ENABLED` — legacy global flag

### Signature Patterns

- **0 files** are perfectly canonical (including return type `pd.Series` with no extra params)
- **53 files** are canon-compatible (same params, plus optional extras)
- **5 files** genuinely can't be canonical due to multi-column return types
- **38 files** use `Union[int, float, np.ndarray, pd.Series]` type hints instead of strict `np.ndarray` — softer deviation

### Hardcoded Priors

- **~175** literal numeric assignments remain across 69 files
- **Top offenders:** point_50 (10), point_73 (7), point_74 (6)
- **Pattern:** Mostly `n=1000`, `baseline=0.01`, `eps=1e-8`, window sizes

### Numba Health

- **0 pandas-in-njit** violations — all clear
- **0 contiguity wrappers** across 43 files with njit blocks — significant performance gap
- **0 dicts-inside-njit** — all njit kernels use native numpy/scalar types

---

## 6. Scripts Ready to Use

| Script | Action | Files | Status |
|--------|--------|-------|--------|
| `scripts/v5_fix_signatures_safe.py` | Fix canonical signatures | 97 (auto: 0, manual: 5) | ✅ Verified dry-run |
| `scripts/v5_fix_cfg_engine_safe.py` | Inject cfg/engine wiring | 46 | ✅ Applied |
| *Need:* `v5_purge_default_config_safe.py` | Remove `_DEFAULT_CONFIG` | 47 | ❌ Not created |
| *Need:* `v5_add_contiguity_safe.py` | Add `ascontiguousarray()` | 43 | ❌ Not created |
| *Need:* `v5_fix_hardcoded_priors_safe.py` | Replace magic numbers | 69 | ❌ Not created |
| *Need:* `v5_fix_named_returns_safe.py` | Add `name=` to returns | 29 | ❌ Not created |

---

## 7. Safety Pattern (for future scripts)

Each script follows the same proven pattern:

```
DRY_RUN = True (default)
.bak.EXT backup before every edit
Idempotent checks (skip if already fixed)
CLI arg + env var path override
Detailed per-file logging + summary report
ASCII-only output (Windows cp1252 safe)
```

---

## 8. Git State

```
On branch v5-cfg-engine-fix
  - scripts/v5_fix_cfg_engine_safe.py committed (388 lines)
  - 46 point files modified (injected cfg/engine wiring)
  - 47 .bak.cfg_engine backup files present
```

---

## 9. Recommended Next Actions (Ordered)

| # | Action | Effort | Risk |
|---|--------|--------|------|
| 1 | Commit the cfg/engine fixes (`git add . && git commit`) | 1m | None |
| 2 | Create `v5_purge_default_config_safe.py` | 2h | Low |
| 3 | Add `**kwargs: Any` to 5 V5-EXTRA files | 15m | Low |
| 4 | Create `v5_add_contiguity_safe.py` | 2h | Low |
| 5 | Create `v5_fix_hardcoded_priors_safe.py` | 4h | Medium |
| 6 | Create `v5_fix_named_returns_safe.py` | 1h | Low |
| 7 | Re-run full sovereignty audit | 1h | None |
