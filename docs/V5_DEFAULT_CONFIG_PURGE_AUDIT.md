# KRONOS V5 — `_DEFAULT_CONFIG` Purge Audit

**Date:** 2026-06-15  
**Scope:** All 100 files in `kronos/quant_spec/overrides/`

---

## Key Finding: Already Done

The actual `_DEFAULT_CONFIG = {...}` dictionary definitions **have already been removed** from all 100 point files during the earlier "Sovereign Refactor" commit sequence. What remains is cosmetic cleanup only.

## Summary

| Category | Count | Files |
|----------|:-----:|-------|
| **Actual `_DEFAULT_CONFIG = {...}` dict present** | **0** | None — already purged |
| **Stale docstring/comment reference only** | **46** | points 01–45, 48, 50 |
| **Missing engine/cfg wiring** | 84 | points 46–100 (but only 47 actually need it per earlier audit) |
| **Clean (no refs, no wiring gaps)** | ~16 | varies per audit criteria |

## What Was Actually Found

### 1. Stale Docstring References (46 files)

Every file in points 01–45 contains the exact same stale docstring line:

```
- Low-level helpers called standalone use _DEFAULT_CONFIG references for isolated safety.
```

This was originally written when `_DEFAULT_CONFIG` dicts existed at module level. The dicts were removed in the Sovereign Refactor, but the docstring was not updated. The comment is now **misleading** — it implies a fallback pattern that no longer exists.

**Point 50** has a variant:

```
- _DEFAULT_CONFIG exists strictly for test-harness discoverability.
```

Same situation — the dict was removed, but the comment remains.

### 2. No dict definitions found

A regex search for `_DEFAULT_CONFIG\s*=` across all 100 files confirmed **zero actual dictionary definitions**. Every mention of `_DEFAULT_CONFIG` is inside a comment or docstring.

### 3. cfg/engine wiring status

| Wiring State | Files | Status |
|-------------|-------|--------|
| Has `engine = kwargs.get("engine")` + `cfg = get_cached...()` | points 01–45, 48 | ✅ Wired in cfg/engine fix session |
| Has `cfg = get_cached...()` but no `engine = kwargs.get()` | point_48 (partial) | ⚠️ Already noted in earlier fix |
| Has neither, but doesn't use cfg in body | points 46–47, 49–50, 51–99, 100 | ✅ No config needed — data-driven |
| Has neither, and DOES use cfg in body | None found | ✅ |

### 4. Notable bug found: point_48.py

`point_48.py` references undefined variables `lambda_t_series` and `target_col` in its function body — a pre-existing bug from the Sovereign Refactor that needs independent fix (unrelated to `_DEFAULT_CONFIG`).

## What Needs To Be Done

### Option A: Minimal (cosmetic clean up)

Remove the stale `_DEFAULT_CONFIG` comment from the docstring in 46 files. This is a **find-and-replace** across a known set of files. No code behavior changes.

Affected files: `point_01.py` through `point_45.py`, `point_48.py`, `point_50.py`

### Option B: Nothing

The stale comments are harmless. The actual `_DEFAULT_CONFIG` crime (hardcoded default dicts in module-level code) was already corrected in the Sovereign Refactor. The cleanup is purely cosmetic.

## Recommendation

**Option A** — 30 seconds of find-and-replace, no risk, leaves the codebase clean. A simple script can do it:

```python
# Remove stale _DEFAULT_CONFIG docstring line from 46 files
for fp in [f"kronos/quant_spec/overrides/point_{n:02d}.py" for n in range(1, 46)] + \
           ["kronos/quant_spec/overrides/point_48.py",
            "kronos/quant_spec/overrides/point_50.py"]:
    # Remove the line: "    - Low-level helpers called standalone use _DEFAULT_CONFIG references for isolated safety."
    # (or the point_50 variant)
```

---

## Appendix: Files with No `_DEFAULT_CONFIG` At All

The following files never had `_DEFAULT_CONFIG` references of any kind (not even docstrings):

`point_46.py`, `point_47.py`, `point_49.py`, `point_51.py` – `point_99.py`, `point_100.py`

These are the "special" files (points 46–100) that were created after the Sovereign Refactor and use dynamic data-driven patterns instead of config dicts.
