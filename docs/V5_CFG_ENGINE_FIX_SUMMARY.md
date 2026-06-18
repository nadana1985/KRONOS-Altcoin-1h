# KRONOS V5 — cfg + engine Wiring Fix Summary

**Date:** 2026-06-15  
**Branch:** `v5-cfg-engine-fix`  
**Script:** `scripts/v5_fix_cfg_engine_safe.py`  
**Scope:** 100 point files, 47 fixed, 1 restored from backup  

---

## What Was Done

Injected sovereign config loading into point files that referenced `cfg` or `engine` without proper initialization from `kwargs.get("engine")`.

### Three Injections Performed

| Injection | Purpose | Files Affected |
|-----------|---------|---------------|
| `engine = kwargs.get("engine")` | Load engine from kwargs instead of bare reference | 46 files (points 01-45, 48) |
| `cfg = get_cached_point_config_with_engine_fallback(...)` | Initialize cfg from YAML config cache | 46 files (points 01-45, 48) |
| Import added | `from kronos.quant_spec.override_config_cache import get_cached_point_config_with_engine_fallback` | 1 file (point_48) |

### Files Fixed

```
point_01.py through point_45.py (45 files)
point_48.py (1 file)
```

Total: **46 files** successfully modified.

---

## Critical Issue Found & Fixed

### point_61.py False Positive

**The problem:** The script initially injected `engine = kwargs.get("engine")` into `point_61.py`, but this file ALREADY has `engine` as a named function parameter:

```python
def compute_point_61_override(
    raw_vol: pd.Series,
    df: pd.DataFrame,
    symbol: str,
    W_t: float = 0.95,
    epsilon_t: int = 100,
    engine: Optional[BiasOverrideEngine] = None,  # ← already a parameter
    **kwargs,
) -> pd.Series:
    engine = kwargs.get("engine")  # ← INJECTED — shadows the parameter!
    cfg = get_cached_point_config_with_engine_fallback("point_61", engine)
```

This would break runtime: when callers pass `engine=some_engine` as a keyword argument, the value goes to the named parameter, NOT to `**kwargs`. So `kwargs.get("engine")` returns `None`, and `engine` becomes `None`.

**The fix:**
1. Restored `point_61.py` from `.bak.cfg_engine` backup
2. Added `_engine_is_func_param()` check to the script — detects when `engine` appears in the function signature as a named parameter
3. `fix_engine_and_cfg()` now skips engine injection when `engine` is already a parameter (only injects cfg in that case)

**Verification:** After the fix, `point_61.py` has only `cfg = get_cached_point_config_with_engine_fallback("point_61", engine)` (correct — engine already exists as a param).

### Root Cause

The original `needs_engine_fix()` function checked:
```python
has_engine_kwargs = bool(ENGINE_KWARGS_RE.search(content))
has_engine_usage = bool(re.search(r'\bengine\b', content))
return has_engine_usage and not has_engine_kwargs
```

This didn't distinguish between `engine` used as a bare variable vs. `engine` defined as a function parameter. Both cases triggered the fix, but only the bare-variable case needs it.

### Verification False Positive

The verification script used `re.search(r'def.*\(.*\bengine\b', c, re.DOTALL)` which matched `engine` ANYWHERE in the function body (not just the signature), causing false "WARN" flags for points 01-45. These files correctly don't have `engine` as a parameter — the regex was matching `engine` inside the injected `engine = kwargs.get("engine")` line in the body.

---

## Safety Mechanisms Used

| Safety | Details |
|--------|---------|
| **Dry-run default** | `DRY_RUN = True` — verified 47 files needed fixes before applying |
| **Git branch** | `v5-cfg-engine-fix` — isolated changes from main |
| **.bak backups** | `.bak.cfg_engine` created for every modified file (47 backups) |
| **Idempotent** | Checks if fix already applied before injecting — safe to re-run |
| **No duplicate injection** | Combined `fix_engine_and_cfg()` ensures single injection point |
| **Engine-as-param guard** | `_engine_is_func_param()` prevents shadowing named parameters |
| **Code review** | Post-fix review caught point_61 regression before it was committed |

---

## Current State After Fix

| Metric | Before | After |
|--------|--------|-------|
| Files with `engine = kwargs.get("engine")` | 0 | 46 |
| Files with proper `cfg = get_cached_point_config_with_engine_fallback()` | ~53 | 99 |
| Files missing config import | 1 (point_48) | 0 |
| Files with `_DEFAULT_CONFIG` | 47 | 47 (separate purge needed) |
| `point_61.py` engine param shadowing | N/A | 0 (restored + guarded) |

---

## Remaining Issues (Not Addressed)

These were outside the scope of the cfg/engine wiring and need separate scripts:

| Issue | Files | Priority | Script Needed |
|-------|-------|----------|--------------|
| `_DEFAULT_CONFIG` still present | 47 (points 01-45, 48, 50) | P0 | `v5_purge_default_config_safe.py` |
| Missing contiguity wrappers | 43 files with njit | P1 | `v5_add_contiguity_safe.py` |
| Hardcoded priors remaining | 69 files (~175 total) | P2 | `v5_fix_hardcoded_priors_safe.py` |
| Unnamed returns | 29 files | P2 | `v5_fix_named_returns_safe.py` |
| Non-canonical signatures | 5 files (46, 47, 49, 50, 62) | P1 | Manual review + `**kwargs` |

---

## Key Lessons

1. **Always check if `engine` is a function parameter** before injecting `engine = kwargs.get("engine")` — this was the critical lesson from the point_61 false positive.
2. **Verification regexes must be precise** — `def.*\(.*\bengine\b` with DOTALL is too broad; it matches `engine` in the function body, not just the signature. Use `[^)]*` to scope to parameter list only.
3. **Backups saved the day** — the `.bak.cfg_engine` backup allowed instant restoration of point_61.py when the false positive was discovered.
4. **Combined injection > separate injections** — `fix_engine_and_cfg()` as a single function ensures correct ordering (engine before cfg) and prevents race conditions from multiple injection calls.

---

## Backup Recovery Instructions

To revert any file:
```bash
copy /Y kronos\quant_spec\overrides\point_XX.py.bak.cfg_engine kronos\quant_spec\overrides\point_XX.py
```

To revert all 47 files:
```bash
for %f in (kronos\quant_spec\overrides\*.bak.cfg_engine) do copy /Y "%f" "%~dpnf"
```
