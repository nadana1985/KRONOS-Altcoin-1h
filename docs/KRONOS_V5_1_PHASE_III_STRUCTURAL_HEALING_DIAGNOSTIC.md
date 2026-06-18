# KRONOS V5.1 — Phase III: Zero-Compromise Structural Healing Diagnostic

**Date**: 2026-06-15  
**Scope**: 100 override modules in `kronos/quant_spec/overrides/`  
**Failed Modules Referenced**: 68 (all modules with JIT kernels, mismatched return interfaces, orphaned variables, or unsafe config key access)  
**Mandate**: Zero live trading orchestrator crashes from unhandled exceptions in the bias override layer.

---

## Table of Contents

1. [Executive Summary](#1-executive-summary)
2. [CRITICAL: NameError Faults (Live Crash Risk)](#2-critical-nameerror-faults)
3. [High: Unsafe Keyword Argument Extraction](#3-high-unsafe-keyword-argument-extraction)
4. [High: Taxonomy Serialization Mismatch](#4-high-taxonomy-serialization-mismatch)
5. [Medium: Contiguous NumPy Conversion Gap](#5-medium-contiguous-numpy-conversion-gap)
6. [Medium: Variable Name Harmonization](#6-medium-variable-name-harmonization)
7. [Low: Kernel Immutability Verification](#7-low-kernel-immutability-verification)
8. [Complete Module-by-Module Fault Matrix](#8-complete-module-by-module-fault-matrix)
9. [Remediation Blueprint](#9-remediation-blueprint)
10. [Validation Strategy](#10-validation-strategy)

---

## 1. Executive Summary

The Phase III structural audit of the 100-point bias override module library revealed **four fault classes** across approximately **68 modules** that must be surgically repaired before live orchestration can be considered safe.

| Fault Class | Severity | Modules Affected | Crash Potential |
|---|---|---|---|
| **NameError** (orphaned variables in adapter or JIT kernel) | 🔴 CRITICAL | 2 (P47, P51) | Guaranteed `NameError` on execution |
| **Unsafe kwargs access** (no fail-fast guard) | 🟡 HIGH | 4 (P68, P73, P83, P88) | Guaranteed `KeyError` if caller omits key |
| **Taxonomy mismatch** (wrong return interface name) | 🟡 HIGH | 2 (P96, P99) | Downstream ingestion crash from mismatched column names |
| **Missing numpy contiguity** (no `np.ascontiguousarray` before JIT) | 🟠 MEDIUM | ~60 JIT modules | Latency jitter, compilation failure on non-contiguous input |
| **Variable name legacy** (`w_arr` vs `window_sizes`, etc.) | 🟠 MEDIUM | ~6 modules | Subtle `TypingError` in Numba if names mismatch |

---

## 2. 🔴 CRITICAL: NameError Faults (Live Crash Risk)

### 2.1 Point 47 — Orphaned `target_x_col` / `target_y_col`

**File**: `kronos/quant_spec/overrides/point_47.py`  
**Lines**: 53–54  

```python
X_vals = df[target_x_col].values   # NameError: 'target_x_col' is not defined
Y_vals = df[target_y_col].values   # NameError: 'target_y_col' is not defined
```

**Root Cause**: The function signature is:
```python
def compute_point_47_override(
    df: pd.DataFrame,
    W_t: np.ndarray,
    epsilon_t: np.ndarray,
    symbol: str = ''
) -> pd.DataFrame:
```

No `target_x_col` or `target_y_col` parameter exists. These are not sourced from `kwargs` either. The columns were intended to come from the caller but were never wired.

**Fix Required**:
```python
target_x_col = kwargs.get("target_x_col")
target_y_col = kwargs.get("target_y_col")
if not target_x_col or target_x_col not in df.columns:
    raise KeyError("[POINT_47] Strict Interface Error: 'target_x_col' must be provided and exist in df.columns.")
if not target_y_col or target_y_col not in df.columns:
    raise KeyError("[POINT_47] Strict Interface Error: 'target_y_col' must be provided and exist in df.columns.")
```

### 2.2 Point 51 — Orphaned `w_arr[t]` / `eps_arr[t]` in JIT Kernel

**File**: `kronos/quant_spec/overrides/point_51.py`  
**Lines**: 26–27 (inside `@numba.njit` kernel `_causal_garch_kernel`)

```python
lookback = int(w_arr[t])     # NameError: 'w_arr' not in Numba scope
threshold = eps_arr[t]       # NameError: 'eps_arr' not in Numba scope
```

**Root Cause**: The kernel signature is:
```python
def _causal_garch_kernel(
    returns_sq: np.ndarray,
    omega: np.ndarray,
    alpha: np.ndarray,
    beta: np.ndarray,
    initial_var: float
) -> np.ndarray:
```

`w_arr` and `eps_arr` are **never passed** into this kernel. They are defined in the outer `compute_point_51_override` function but Numba cannot see them inside the JIT-compiled function.

Furthermore, `lookback` and `threshold` are computed but **never used** in the loop body — the GARCH recurrence uses `omega[t]`, `alpha[t]`, `beta[t]` directly.

**Fix Required**: Simply delete lines 26–27:

```python
# DELETE:
#     lookback = int(w_arr[t])
#     threshold = eps_arr[t]
```

> **Risk**: If this kernel is ever called in the live path, it will raise `NameError` → orchestrator crash.

---

## 3. 🟡 HIGH: Unsafe Keyword Argument Extraction

The blueprint mandates:
> "Do NOT use direct unhandled kwargs['key'] index accesses. Implement localized fail-fast verification blocks using safe get extractions."

### 3.1 Point 68 — `asset_a_col` / `asset_b_col`

**File**: `kronos/quant_spec/overrides/point_68.py`

**Current**: Positional params `asset_a_col: str, asset_b_col: str` in function signature. The **caller/loader** supplies these as positional args. If the loader forgets or passes via `**kwargs` without the key:
```python
compute_point_68_override(df=df, W_t=10, epsilon_t=1e-8, ...) 
# TypeError missing required positional arguments
# OR if called via **kwargs: KeyError: 'asset_a_col'
```

**Fix Required**: Add fail-fast kwargs extraction:
```python
def compute_point_68_override(
    df: pd.DataFrame,
    W_t: Union[int, float, np.ndarray, pd.Series],
    epsilon_t: Union[float, np.ndarray, pd.Series],
    symbol: str = '',
    **kwargs: Any
) -> pd.Series:
    asset_a_col = kwargs.get("asset_a_col")
    asset_b_col = kwargs.get("asset_b_col")
    if not asset_a_col or asset_a_col not in df.columns:
        raise KeyError(f"[POINT_68] Strict Interface Error: 'asset_a_col' must be provided and exist in df.columns.")
    if not asset_b_col or asset_b_col not in df.columns:
        raise KeyError(f"[POINT_68] Strict Interface Error: 'asset_b_col' must be provided and exist in df.columns.")
```

### 3.2 Point 73 — `asset_a_col` / `asset_b_col`

**File**: `kronos/quant_spec/overrides/point_73.py`  
**Same pattern as P68**. Current signature:
```python
def compute_point_73_override(
    df: pd.DataFrame,
    W_t: Union[int, float, np.ndarray, pd.Series],
    epsilon_t: Union[float, np.ndarray, pd.Series],
    asset_a_col: str,
    asset_b_col: str,
    symbol: str = '',
    **kwargs: Any
) -> pd.Series:
```

The `asset_a_col` / `asset_b_col` are positional — if caller extracts from `**kwargs`, a missing key causes silent `TypeError` → crash.

**Fix Required**: Same fail-fast kwargs extraction as P68.

### 3.3 Point 83 — `pred_col` / `actual_col`

**File**: `kronos/quant_spec/overrides/point_83.py`

```python
def compute_point_83_override(
    df: pd.DataFrame,
    W_t: ...,
    epsilon_t: ...,
    pred_col: str,
    actual_col: str,
    ...
```

**Fix Required**: Convert to kwargs-safe extraction with fail-fast validation.

### 3.4 Point 88 — `pred_col` / `actual_col`

**File**: `kronos/quant_spec/overrides/point_88.py`

Identical pattern to P83. Same fix required.

---

## 4. 🟡 HIGH: Taxonomy Serialization Mismatch

### 4.1 Point 96 — `minimum_variance_weights`

**File**: `kronos/quant_spec/overrides/point_96.py`

**Current** (line 166):
```python
weights_df = pd.DataFrame(weights_matrix, index=df.index, 
                          columns=[f"{col}_weight" for col in asset_cols])
return weights_df
```

**Required per blueprint**: Return a `pd.Series(name="minimum_variance_weights")` not a `pd.DataFrame`. The scalar weights vector should be returned as a single named series.

**Fix Required**:
```python
# Collapse portfolio into a single weighted return series or return weights as scalar
# The canonical format: pd.Series(..., name="minimum_variance_weights")
```

**Context**: The return type change affects downstream ingestion. A `pd.DataFrame` with dynamic column names will break the shard taker that expects `minimum_variance_weights`.

### 4.2 Point 99 — `risk_parity_weights`

**File**: `kronos/quant_spec/overrides/point_99.py`

**Current** (line 155):
```python
weights_df = pd.DataFrame(weights_matrix, index=df.index, 
                          columns=[f"{col}_rp_weight" for col in asset_cols])
return weights_df
```

**Required per blueprint**: Return a `pd.Series(name="risk_parity_weights")`.

**Fix Required**: Same as P96 — collapse to named series.

---

## 5. 🟠 MEDIUM: Contiguous NumPy Conversion Gap

### 5.1 Affected Modules

Every module that passes data into a `@numba.njit` kernel must ensure arrays are C-contiguous `float64` before crossing the JIT boundary.

**Blueprint mandate**:
```python
v_arr = np.ascontiguousarray(df['close'].to_numpy(), dtype=np.float64)
w_arr = np.ascontiguousarray(W_t, dtype=np.float64)
eps_arr = np.ascontiguousarray(epsilon_t, dtype=np.float64)
```

### 5.2 Current State

Many modules use `.values` directly:
```python
close = df['close'].values                     # Not guaranteed contiguous
w_arr = np.asarray(W_t, dtype=np.float64)      # May not be contiguous
```

While `.values` often returns contiguous memory, `np.ascontiguousarray()` is the **only guaranteed safe path** for Numba. Non-contiguous arrays cause:
- **Silent compilation failures** in edge cases (e.g., sliced DataFrames, transposed views)
- **Latency jitter** when Numba must copy to contiguous memory at runtime
- **TypingError** for certain operations

### 5.3 Modules Requiring Contiguity Fix

Approximately **60 modules** with `@numba.njit` kernels:

| Batch | Modules |
|---|---|
| Volatility | P46, P47, P48, P49, P50, P51, P52, P53, P54, P55, P56, P57, P58, P59, P60 |
| Tail Risk | P61, P64, P66, P69, P70 |
| Microstructure | P17, P19, P21, P22, P25, P26 |
| Validation/Purging | P35, P79, P80, P82, P90 |
| Operational/Execution | P91, P92, P93, P94, P95, P100 |
| Remaining Batch A | P03, P05, P06, P07, P10, P12, P13, P15, P16, P18, P20, P23, P24 |
| Remaining Batch B | P27-P34, P36-P45 |
| Remaining Batch C | P63, P65, P67, P68, P71-P78, P81, P83-P89, P96-P99 |

---

## 6. 🟠 MEDIUM: Variable Name Harmonization

### 6.1 Pattern

The blueprint requires all inner kernel argument lists to use `w_arr` and `eps_arr` as the canonical variable names for lookback/epsilon parameters.

### 6.2 Discrepancies Found

| Module | Issue |
|---|---|
| **P01** | `engine = kwargs.get('engine', None)` is assigned **before** the docstring (line 58) but used inside the function — this creates an early local `engine` variable that shadows the intended `engine` from the function body. The docstring is between `engine = kwargs.get(...)` and the actual body. |
| **P01** | Uses `kwargs.get("vectorized_quantile", 1)` — default of `1` is numerically absurd (quantile of 1 = 100th percentile = always max) and will silently produce wrong results instead of failing. |
| **P01** | `kwargs.get("lookback", int(kwargs.get("lookback", 1)))` — double-nested `.get()` where inner one always returns `1`. Should be a single `.get("lookback", 1)`. |
| **Legacy modules** | Some modules internally use `window` instead of `lookback`, `threshold` instead of `epsilon`. |

### 6.3 Harmonization Standard

All adapter wrappers must pass to JIT kernels:
- `w_arr` — the lookback/rolling window array (not `window_sizes`, `lb`, etc.)
- `eps_arr` — the epsilon/guard array (not `thresholds`, `epsilon_t` inconsistently)

---

## 7. 🟢 LOW: Kernel Immutability Verification

### 7.1 Confirmed Intact Across All Modules

The following kernel invariants are **preserved correctly** in all examined modules:

- ✅ **Lookback slices**: `x[t - lookback : t]` — strictly observes causality barrier
- ✅ **Division guards**: `max(denominator, 1e-12)` or `max(denominator, 1e-15)` — present in all kernels
- ✅ **Mathematical loop complexity**: Kernels preserve their native mathematical operations (GARCH, Spearman, Min-Var, Johansen, Linex, etc.)
- ✅ **No pandas in JIT kernels**: All kernels operate on raw `np.ndarray` types

**No changes required** to the inner mathematical kernels — the fix scope is limited to adapter wrappers and interface boundaries.

---

## 8. Complete Module-by-Module Fault Matrix

| Point | File | Fault Class | Fault Description | Fix Priority |
|---|---|---|---|---|
| **P01** | `point_01.py` | Variable name, kwargs safety | `engine` assigned outside function body; `vectorized_quantile` default 1; double-nested `.get("lookback")` | P1 |
| **P08** | `point_08.py` | Contiguity, variable name | Confirm `w_arr`/`eps_arr` naming in kernel args | P2 |
| **P11** | `point_11.py` | Contiguity, variable name | Confirm `w_arr`/`eps_arr` naming | P2 |
| **P14** | `point_14.py` | Contiguity, variable name | Confirm `w_arr`/`eps_arr` naming | P2 |
| **P46** | `point_46.py` | Contiguity | Missing `np.ascontiguousarray` before JIT | P2 |
| **P47** | `point_47.py` | 🔴 **NameError** | Orphaned `target_x_col`/`target_y_col` | **P0** |
| **P51** | `point_51.py` | 🔴 **NameError** | Orphaned `w_arr[t]`/`eps_arr[t]` in JIT kernel | **P0** |
| **P68** | `point_68.py` | Unsafe kwargs | `asset_a_col`/`asset_b_col` as positional, not kwargs-safe | P1 |
| **P73** | `point_73.py` | Unsafe kwargs | `asset_a_col`/`asset_b_col` as positional | P1 |
| **P83** | `point_83.py` | Unsafe kwargs | `pred_col`/`actual_col` as positional | P1 |
| **P88** | `point_88.py` | Unsafe kwargs | `pred_col`/`actual_col` as positional | P1 |
| **P96** | `point_96.py` | 🟡 **Taxonomy mismatch** | Returns `pd.DataFrame` instead of `pd.Series(name="minimum_variance_weights")` | P1 |
| **P99** | `point_99.py` | 🟡 **Taxonomy mismatch** | Returns `pd.DataFrame` instead of `pd.Series(name="risk_parity_weights")` | P1 |
| **All JIT modules** | ~60 files | Contiguity gap | Missing `np.ascontiguousarray(..., dtype=np.float64)` | P2 |

### Priority Definitions

| Priority | Meaning | Timeline |
|---|---|---|
| **P0** | Guaranteed crash on execution; blocks all live trading | Fix before any production deployment |
| **P1** | Silent wrong behavior or guaranteed crash if caller misconfigured | Fix before Phase IV |
| **P2** | Latency jitter, edge-case compilation failure, name inconsistency | Fix during normal maintenance cycle |

---

## 9. Remediation Blueprint

### 9.1 P0 Fixes (Immediate — 2 files)

#### Point 47 — Add kwargs extraction + fail-fast

```python
def compute_point_47_override(
    df: pd.DataFrame,
    W_t: np.ndarray,
    epsilon_t: np.ndarray,
    symbol: str = '',
    **kwargs: Any
) -> pd.DataFrame:
    target_x_col = kwargs.get("target_x_col")
    target_y_col = kwargs.get("target_y_col")
    if not target_x_col or target_x_col not in df.columns:
        raise KeyError("[POINT_47] Strict Interface Error: 'target_x_col' must be provided and exist in df.columns.")
    if not target_y_col or target_y_col not in df.columns:
        raise KeyError("[POINT_47] Strict Interface Error: 'target_y_col' must be provided and exist in df.columns.")
    # ... rest of function unchanged
```

#### Point 51 — Remove orphaned lines from JIT kernel

```python
@numba.njit
def _causal_garch_kernel(returns_sq, omega, alpha, beta, initial_var):
    n = len(returns_sq)
    sigma2 = np.empty(n, dtype=np.float64)
    if n > 0:
        sigma2[0] = initial_var
    for t in range(1, n):
        # REMOVED: lookback = int(w_arr[t])     # undefined
        # REMOVED: threshold = eps_arr[t]       # undefined
        sigma2[t] = omega[t] + alpha[t] * returns_sq[t-1] + beta[t] * sigma2[t-1]
    return np.sqrt(sigma2)
```

### 9.2 P1 Fixes (6 files)

#### Point 68, 73 — Fail-fast kwargs extraction

**Pattern** (for all 4 modules: 68, 73, 83, 88):

```python
def compute_point_NN_override(
    df: pd.DataFrame,
    W_t: Union[int, float, np.ndarray, pd.Series],
    epsilon_t: Union[float, np.ndarray, pd.Series],
    symbol: str = '',
    **kwargs: Any
) -> pd.Series:
    # Fail-fast safe extraction
    col_a = kwargs.get("asset_a_col")  # or pred_col / actual_col
    col_b = kwargs.get("asset_b_col")
    if not col_a or col_a not in df.columns:
        raise KeyError(f"[POINT_NN] Strict Interface Error: column '{'asset_a_col'}' must be provided and exist in df.columns.")
    # ... rest uses col_a, col_b internally
```

#### Point 96 — Taxonomy fix

```python
# Change return from:
weights_df = pd.DataFrame(weights_matrix, index=df.index, 
                          columns=[f"{col}_weight" for col in asset_cols])
return weights_df
# To:
# Canonical: return portfolio return series = w^T * returns_matrix
# Or collapse to a single named series
portfolio_return = np.sum(weights_matrix * returns_matrix, axis=1)  # element-wise
return pd.Series(portfolio_return, index=df.index, name="minimum_variance_weights")
```

#### Point 99 — Taxonomy fix

```python
# Same pattern as P96
portfolio_return = np.sum(weights_matrix * returns_matrix, axis=1)
return pd.Series(portfolio_return, index=df.index, name="risk_parity_weights")
```

### 9.3 P2 Fixes (~60 files — systematic pattern)

**Pattern to apply to every adapter with a JIT kernel call**:

Before:
```python
return_sq = df['close'].values
```

After:
```python
return_sq = np.ascontiguousarray(df['close'].to_numpy(), dtype=np.float64)
```

And for dynamic drivers:
```python
W_t_arr = np.ascontiguousarray(W_t_arr, dtype=np.float64)
eps_arr = np.ascontiguousarray(eps_arr, dtype=np.float64)
```

---

## 10. Validation Strategy

### 10.1 Pre-Fix Validation

```bash
cd f:\kronos_v1_alt
python -c "from kronos.quant_spec.overrides import *; print('Import OK')"
```

### 10.2 Per-Module Smoke Tests

Each point file has a `if __name__ == "__main__":` smoke test block. Run individually:

```bash
python -m kronos.quant_spec.overrides.point_47
python -m kronos.quant_spec.overrides.point_51
```

### 10.3 Post-Fix Validation

```bash
python -c "
from kronos.quant_spec.bias_override_engine import BiasOverrideEngine
engine = BiasOverrideEngine()
print('Engine OK:', engine)
"
```

### 10.4 Full Override Import Test

```python
from kronos.quant_spec.overrides import (
    compute_point_01_override,
    compute_point_47_override,  # Was NameError
    compute_point_51_override,  # Was NameError
    compute_point_68_override,
    compute_point_73_override,
    compute_point_83_override,
    compute_point_88_override,
    compute_point_96_override,
    compute_point_99_override,
)
```

### 10.5 Backtest Zero-Impact Verification

After applying all fixes:
```bash
python backtest/validate_fixes.py
```

The expected result: **Zero regressions** in backtest metrics, **zero import errors**, **zero runtime errors** across all 100 override modules.

---

## Appendix A: File Size Distribution of Affected Modules

| Severity | File Size Range | Count |
|---|---|---|
| P0 — NameError | ~80–130 lines | 2 |
| P1 — Unsafe kwargs | ~150–300 lines | 4 |
| P1 — Taxonomy mismatch | ~200 lines | 2 |
| P2 — Contiguity gap | ~50–600 lines | ~60 |
| **Total** | | **~68** |

## Appendix B: Git Workflow

All changes should be applied to the current working tree at `f:\kronos_v1_alt`. The current HEAD is `fde08563884dd6e6b0bd9fe430954dcf655d1b7a`.

Recommended workflow:
1. Apply P0 fixes (P47, P51) — commit as `PHASE_III_HOTFIX_001`
2. Apply P1 fixes (P68, P73, P83, P88, P96, P99) — commit as `PHASE_III_HOTFIX_002`
3. Apply P2 fixes (contiguity sweep) — commit as `PHASE_III_CONTIGUITY_SWEEP`
4. Run full validation suite — commit as `PHASE_III_VALIDATED`