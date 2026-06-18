# KRONOS V5 Signature Fixer — Dry-Run Report

**Date:** 2026-06-15  
**Script:** `scripts/v5_fix_signatures_safe.py`  
**Scope:** All 100 point files in `kronos/quant_spec/overrides/`  
**Mode:** DRY-RUN (no files modified)

---

## Executive Summary

| Metric | Count |
|--------|-------|
| Total files scanned | 100 |
| Already compliant (canonical V5 signature) | **95** |
| Needs auto-fix (bare / V5-almost) | **0** |
| Needs manual review (V5-EXTRA) | **5** |
| Needs manual review (CUSTOM) | **0** |
| No function found | **0** |

**Result:** 95/100 files already have the canonical V5 signature. 5 files have legitimate extra parameters and require manual review before normalizing.

---

## Canonical V5 Signature

```python
def compute_point_XX_override(
    df: pd.DataFrame,
    W_t: np.ndarray,
    epsilon_t: np.ndarray,
    symbol: str = '',
    **kwargs: Any
) -> pd.Series:
```

**Required parameters:**
1. `df: pd.DataFrame` — Input data
2. `W_t: np.ndarray` — Dynamic window/lookback driver array
3. `epsilon_t: np.ndarray` — Dynamic precision/guard driver array
4. `symbol: str = ''` — Asset identifier (optional with default)
5. `**kwargs: Any` — Catch-all for additional call-site overrides

**Return type:** `pd.Series` (named)

---

## Per-File Classification

### Compliant (95 files)

The following files already have the canonical V5 signature and require no action:

```
point_01.py  point_02.py  point_03.py  point_04.py  point_05.py
point_06.py  point_07.py  point_08.py  point_09.py  point_10.py
point_11.py  point_12.py  point_13.py  point_14.py  point_15.py
point_16.py  point_17.py  point_18.py  point_19.py  point_20.py
point_21.py  point_22.py  point_23.py  point_24.py  point_25.py
point_26.py  point_27.py  point_28.py  point_29.py  point_30.py
point_31.py  point_32.py  point_33.py  point_34.py  point_35.py
point_36.py  point_37.py  point_38.py  point_39.py  point_40.py
point_41.py  point_42.py  point_43.py  point_44.py  point_45.py
point_48.py  point_51.py  point_52.py  point_53.py  point_54.py
point_55.py  point_56.py  point_57.py  point_58.py  point_59.py
point_60.py  point_61.py  point_63.py  point_64.py  point_65.py
point_66.py  point_67.py  point_68.py  point_69.py  point_70.py
point_71.py  point_72.py  point_73.py  point_74.py  point_75.py
point_76.py  point_77.py  point_78.py  point_79.py  point_80.py
point_81.py  point_82.py  point_83.py  point_84.py  point_85.py
point_86.py  point_87.py  point_88.py  point_89.py  point_90.py
point_91.py  point_92.py  point_93.py  point_94.py  point_95.py
point_96.py  point_97.py  point_98.py  point_99.py  point_100.py
```

### Non-Compliant — V5-EXTRA (5 files)

These files have `df`, `W_t`, `epsilon_t` in their signatures but also have **additional parameters** and/or are missing `**kwargs: Any`. They require manual review.

---

## Detailed Analysis of Non-Compliant Files

### 1. `point_46.py` — Cross-Sectional Information-Gain Feature Selection

**Current signature:**
```python
def compute_point_46_override(
    df: pd.DataFrame,
    feature_cols: List[str],
    target_col: str,
    W_t: np.ndarray,
    epsilon_t: np.ndarray,
    symbol: str = ''
) -> pd.DataFrame:
```

**Differences from canonical:**
| Aspect | Current | Canonical Required |
|--------|---------|-------------------|
| Extra params | `feature_cols: List[str]`, `target_col: str` | Not in canonical |
| `**kwargs: Any` | Missing | Required |
| Return type | `pd.DataFrame` | `pd.Series` |

**Assessment:** These extra params are legitimate — the function selects features from a list. The return is a `pd.DataFrame` (feature mask), not a series. This is a genuine structural difference. **Recommendation:** Keep as-is, but add `**kwargs: Any` for backward compatibility.

---

### 2. `point_47.py` — Rolling Non-Parametric Dynamic Time Warping (DTW)

**Current signature:**
```python
def compute_point_47_override(
    df: pd.DataFrame,
    target_x_col: str,
    target_y_col: str,
    W_t: np.ndarray,
    epsilon_t: np.ndarray,
    symbol: str = ''
) -> pd.DataFrame:
```

**Differences from canonical:**
| Aspect | Current | Canonical Required |
|--------|---------|-------------------|
| Extra params | `target_x_col: str`, `target_y_col: str` | Not in canonical |
| `**kwargs: Any` | Missing | Required |
| Return type | `pd.DataFrame` | `pd.Series` |

**Assessment:** DTW compares two series, so two target columns are needed. Return is a `pd.DataFrame` (similarity matrix). **Recommendation:** Add `**kwargs: Any`, keep extra params.

---

### 3. `point_49.py` — Asymmetric Sign-Information Logarithmic Scale Normalizer

**Current signature:**
```python
def compute_point_49_override(
    df: pd.DataFrame,
    W_t: np.ndarray,
    epsilon_t: np.ndarray,
    target_col: str = "close",
    symbol: str = ''
) -> pd.Series:
```

**Differences from canonical:**
| Aspect | Current | Canonical Required |
|--------|---------|-------------------|
| Extra params | `target_col: str = "close"` | Not in canonical |
| `**kwargs: Any` | Missing | Required |
| Return type | `pd.Series` | `pd.Series` — OK |

**Assessment:** This is the closest to canonical — only one extra optional param and missing `**kwargs`. The `target_col` is a convenience default. **Recommendation:** Add `**kwargs: Any` and decide if `target_col` should stay or move to `kwargs`.

---

### 4. `point_50.py` — Cross-Asset Conditional Copula Dependency Matrix

**Current signature:**
```python
def compute_point_50_override(
    df: pd.DataFrame,
    target_x_col: str,
    target_y_col: str,
    W_t: np.ndarray,
    epsilon_t: np.ndarray,
    symbol: str = "",
) -> pd.DataFrame:
```

**Differences from canonical:**
| Aspect | Current | Canonical Required |
|--------|---------|-------------------|
| Extra params | `target_x_col: str`, `target_y_col: str` | Not in canonical |
| `**kwargs: Any` | Missing | Required |
| Return type | `pd.DataFrame` | `pd.Series` |

**Assessment:** Same pattern as point_47 (copula needs two series). Also has a known pandas-in-njit violation. **Recommendation:** Add `**kwargs: Any`. The return type is genuinely a DataFrame.

---

### 5. `point_62.py` — Ledoit-Wolf Shrinkage Covariance Estimation

**Current signature:**
```python
def compute_point_62_override(
    df: pd.DataFrame,
    W_t: int,
    epsilon_t: float,
    asset_cols: List[str]
) -> pd.DataFrame:
```

**Differences from canonical:**
| Aspect | Current | Canonical Required |
|--------|---------|-------------------|
| `W_t` type | `int` | `np.ndarray` |
| `epsilon_t` type | `float` | `np.ndarray` |
| Missing params | `symbol`, `**kwargs: Any` | Required |
| Extra params | `asset_cols: List[str]` | Not in canonical |
| Return type | `pd.DataFrame` | `pd.Series` |

**Assessment:** Most divergent from canonical. `W_t` and `epsilon_t` are scalars, not arrays — this is architecturally different. Returns a covariance matrix (DataFrame). **Recommendation:** This needs a design discussion — should the scalars come from `W_t[0]`/`epsilon_t[0]` to maintain array semantics?

---

## Summary Table

| File | Extra Params | Missing `**kwargs` | Return Type Issue | `W_t`/`epsilon_t` Issue | Action |
|------|-------------|-------------------|-------------------|------------------------|--------|
| `point_46.py` | `feature_cols`, `target_col` | Yes | `DataFrame` vs `Series` | None | Add `**kwargs` |
| `point_47.py` | `target_x_col`, `target_y_col` | Yes | `DataFrame` vs `Series` | None | Add `**kwargs` |
| `point_49.py` | `target_col` | Yes | OK (`Series`) | None | Add `**kwargs` |
| `point_50.py` | `target_x_col`, `target_y_col` | Yes | `DataFrame` vs `Series` | None | Add `**kwargs` |
| `point_62.py` | `asset_cols` | Yes | `DataFrame` vs `Series` | Scalar, not array | Design discussion needed |

---

## Recommended Remediation Steps

### Step 1: Add `**kwargs: Any` to all 5 files (low risk)

This is backward-compatible and brings them closer to canonical. The extra params stay as explicit named params since they are functional requirements.

**Example fix for point_46.py:**
```python
def compute_point_46_override(
    df: pd.DataFrame,
    feature_cols: List[str],
    target_col: str,
    W_t: np.ndarray,
    epsilon_t: np.ndarray,
    symbol: str = '',
    **kwargs: Any           # ← ADD THIS
) -> pd.DataFrame:
```

### Step 2: Evaluate point_62.py design

- Should `W_t` and `epsilon_t` remain scalars or be extracted from arrays?
- Should `symbol` be added as an optional param?
- This requires understanding how the engine calls point_62.

### Step 3: Re-run the audit

After changes, re-run the structural audit to verify compliance improves.

---

## Script Usage

```bash
# Run dry-run again to verify changes
python scripts/v5_fix_signatures_safe.py

# Apply changes (after review)
# Edit scripts/v5_fix_signatures_safe.py → set DRY_RUN = False
python scripts/v5_fix_signatures_safe.py
```

The script is idempotent — safe to run multiple times. Each edit creates a `.bak` backup.

---

## Appendix: Classification Criteria

| Category | Definition | Action |
|----------|-----------|--------|
| **COMPLIANT** | Has `df: pd.DataFrame`, `W_t: np.ndarray`, `epsilon_t: np.ndarray`, `symbol: str`, `**kwargs: Any` | Skip |
| **BARE** | Empty parens `()` or no typed params | Auto-fix (none found) |
| **V5-ALMOST** | Has df, W_t, epsilon_t keywords but missing types/order | Auto-fix (none found) |
| **V5-EXTRA** | Has V5 params plus additional functional params | Manual review |
| **CUSTOM** | Completely different param structure | Manual review |
| **NOT-FOUND** | No `compute_point_XX_override` function | Investigate |
