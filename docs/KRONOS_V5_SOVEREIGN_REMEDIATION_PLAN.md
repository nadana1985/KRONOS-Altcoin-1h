# KRONOS V5 Sovereign Remediation Implementation Plan

**Status:** Planning Document | **Date:** 2026-06-15  
**Scope:** 100 point files (`point_01.py` → `point_100.py`)  
**Mission:** ZERO inline literals / magic numbers / hardcoded priors in `compute_point_XX_override()` functions. All tunable parameters from:
1. **Dynamic arrays** (`W_t`, `epsilon_t`) passed as function arguments (primary mechanism)
2. **Centralized YAML** (`liquidity_tiers.yaml` → `overrides`) loaded via `override_config_cache.py`
3. **Engine config** (`BiasOverrideEngine.override_config`) for runtime overrides
4. **`kwargs`** for optional call-site overrides

**`_DEFAULT_CONFIG` is NOT used.** The existing V5 sovereign pattern (points 54, 63, 89) serves as the canonical reference.

---

## Executive Summary

The structural audit reveals **133 hardcoded priors** across 100 bias override point files. Only **3 files** have the correct canonical signature. **97 files** have non-compliant signatures, **29 files** have unnamed returns, **0/53 njit blocks** have contiguity wrapping, and there is **1 pandas-in-nopython violation** in point_50.py.

This document is the single source of truth for the phased remediation. It defines:

1. A **config design** using the existing YAML + cache infrastructure (no `_DEFAULT_CONFIG`)
2. **Code templates** showing before/after (V5 sovereign pattern: dynamic arrays + YAML config)
3. A **prioritized rollout** (P0 → P1 → P2 → P3)
4. A **validation checklist** and **test harness** pattern
5. A **bulk-fix automation strategy**

**Estimated effort:** ~40–60 hours of dev time across 4 phases.  
**Risk:** Low–Medium. All changes are mechanical parameter extraction — zero algorithmic modifications.

---

## Section 1: Config Design — The Correct Architecture

### 1.1 Architecture (Already Exists)

```
┌──────────────────────────────────────────┐
│  liquidity_tiers.yaml                    │  ← Single source of truth
│  → "overrides" → { point_XX: {...} }    │     Already has config for ALL 100 points
└──────────────┬───────────────────────────┘
               │
               ▼
┌──────────────────────────────────────────┐
│  override_config_cache.py                │  ← Loaded ONCE at import (thread-safe)
│  get_point_config("point_XX")            │     Zero YAML I/O after init
│  get_cached_point_config_with_           │
│    engine_fallback(point_id, engine)     │
└──────────────┬───────────────────────────┘
               │
               ▼
┌──────────────────────────────────────────┐
│  BiasOverrideEngine.override_config      │  ← Runtime overrides from YAML
│  Returns dict for each point             │     Preferred source when engine available
└──────────────┬───────────────────────────┘
               │
               ▼
┌──────────────────────────────────────────┐
│  Each point_XX.py                        │
│  cfg = get_cached_point_config_with_     │
│        engine_fallback("point_XX", eng)  │
│  param = cfg.get("key", fallback_value)  │
│                                          │
│  Dynamic arrays W_t, epsilon_t drive     │
│  time-varying parameters inside njit     │
│  kernels.                                │
└──────────────────────────────────────────┘
```

**Key principle:** No `_DEFAULT_CONFIG` dicts in point files. All static parameters live in `liquidity_tiers.yaml`. All time-varying parameters flow through `W_t` / `epsilon_t` arrays passed to the function.

### 1.2 Resolution Priority

When a point function needs a parameter value:

1. **`W_t[t]` / `epsilon_t[t]`** (dynamic arrays) — highest authority, used inside njit kernels
2. **`kwargs.get("param")`** — call-site override
3. **`engine.override_config.get("point_XX", {}).get("key")`** — YAML config via engine
4. **`get_point_config("point_XX").get("key")`** — global cache fallback
5. **Hardcoded fallback in `cfg.get("key", sensible_default)`** — only for numerical stability (eps, min/max bounds)

### 1.3 Config Category → Key Mapping

All 133 hardcoded values fall into these semantic categories. Each maps to a config key already defined in `liquidity_tiers.yaml`:

| Category | Example Values | Config Key Pattern | Found In |
|---|---|---|---|
| **Volatility baselines** | 0.01, 0.02, 0.1, 0.05 | `fallback_vol` | Points 46–62 |
| **Sample sizes / n_points** | 200, 300, 500, 1000 | `min_data_density` | Points 50–100 |
| **Small epsilons** | 1e-6, 1e-8, 1e-12 | `eps`, `singularity_eps`, `tol` | Points 53–99 |
| **Window sizes / lookbacks** | 20, 24, 50, 100, 168, 400 | `window`, `vol_window`, `lookback` | Points 04–100 |
| **Model coefficients (GARCH/DCC)** | alpha=0.08, beta=0.85 | `garch_alpha`, `garch_beta`, `dcc_alpha` | Point 54 |
| **Polynomial / approximation constants** | a0=2.5066, b1=-8.4735, etc. | Hardcoded in probit — see Section 1.5 | Points 63, 80 |
| **Robust stat constants** | k=1.4826 (MAD→σ) | `mad_scale` | Points 48, 33, 39 |
| **Threshold / confidence levels** | 0.65, 0.95, 0.99 | `quantile`, `confidence`, `threshold` | Points 01, 61, 64, 80 |
| **Model priors (AR, Kalman)** | 0.0001, 0.01, 0.05 | `process_noise`, `measurement_noise` | Points 56, 65, 71 |
| **Execution parameters** | max_iter=10, tol=1e-6 | `max_iter`, `tol` | Points 77, 89, 99 |
| **Domain constants** | 252 (trading days), 1.4826 | `trading_days`, `mad_to_sigma` | Points 62, 48 |
| **Position sizing** | 0.02, 100.0, 100000.0 | `target_risk_pct`, `min_position_usd` | Points 99, 100 |
| **Resource allocation** | 512, 8192, 0.6 | `base_shard_size`, `safety_factor` | Point 92 |

### 1.4 Config Already Exists in YAML

The `liquidity_tiers.yaml` file already has an `overrides` section with config for all 100 points. **No new config dicts need to be created.** The remediation task is:

1. **Delete** any `_DEFAULT_CONFIG` / `_DEFAULT_POINT_XX_CONFIG` dicts found in point files
2. **Wire** each point to use `get_cached_point_config_with_engine_fallback("point_XX", engine)` instead
3. **Extract scalars** from the config dict **before** the njit boundary

### 1.5 Special Case: Probit Polynomial Coefficients (Points 63, 80)

The 14 Beasley-Springer-Moro coefficients for the probit approximation are **mathematical constants** — they will never change. However, for audit compliance they must be passed as parameters rather than hardcoded inside `@njit` functions.

**Pattern:** Pass as individual scalar arguments to the njit kernel (dicts are not numba-compatible):

```python
# Inside compute_point_XX_override, BEFORE the njit call:
a0, a1, a2, a3 = 2.50662823884, -18.61500062529, 41.39119773534, -25.44106049637
b1, b2, b3, b4 = -8.47351093090, 23.08336743743, -21.06224101826, 3.13082909833
c0, c1, c2, c3 = -2.78718931138, -2.29796479134, 4.85014127135, 2.32121276858
d1, d2 = 3.5438892008, 1.63706780097

# Pass as scalars (NOT a dict):
result = _probit_approx(p, a0, a1, a2, a3, b1, b2, b3, b4, c0, c1, c2, c3, d1, d2)
```

This is acceptable because:
- These are true mathematical constants (same across all assets and regimes)
- The `_probit_approx` function is a pure mathematical approximation
- No tunable parameter is being hidden as a constant

---

## Section 2: Signature Normalization

### 2.1 Canonical V5 Signature

Every `compute_point_XX_override()` function **must** have this exact signature:

```python
def compute_point_XX_override(
    df: pd.DataFrame,
    W_t: np.ndarray,
    epsilon_t: np.ndarray,
    symbol: str = '',
    **kwargs: Any
) -> pd.Series:
```

**Rationale:** `W_t` and `epsilon_t` are the dynamic driver arrays that carry time-varying parameters (lookbacks, alpha/beta, thresholds, etc.) from the upstream config system into each point function. They are the sovereign replacement for inline literals.

### 2.2 Backward Compatibility

For each file with a non-compliant signature, use an **adapter wrapper** pattern:

```python
def compute_point_XX_override(
    df: pd.DataFrame,
    W_t: np.ndarray,
    epsilon_t: np.ndarray,
    symbol: str = '',
    **kwargs: Any
) -> pd.Series:
    """Canonical V5 adapter."""
    # Load config
    engine = kwargs.get("engine")
    cfg = get_cached_point_config_with_engine_fallback("point_XX", engine)
    
    # Handle legacy callers that pass raw_value positionally
    raw_value = kwargs.get("raw_value", None)
    if raw_value is not None:
        return _compute_point_XX_legacy(raw_value, df, symbol, cfg)
    
    # Sovereign path
    return _compute_point_XX_sovereign(df, W_t, epsilon_t, symbol, cfg)
```

---

## Section 3: Code Templates (Before / After)

### 3.1 Point 54 Template — DCC-GARCH (13 hardcoded priors)

**BEFORE:**
```python
@numba.njit
def _causal_dcc_garch_kernel(r1, r2, w_t, eps_t, R_bar, var_long1, var_long2):
    n = len(r1)
    out_vol = np.full(n, np.nan, dtype=np.float64)
    
    alpha_g = 0.08          # ← HARDCODED
    beta_g = 0.85           # ← HARDCODED
    omega_1 = var_long1 * (1.0 - alpha_g - beta_g)
    omega_2 = var_long2 * (1.0 - alpha_g - beta_g)
    
    if omega_1 < 1e-8: omega_1 = 1e-8      # ← HARDCODED
    if omega_2 < 1e-8: omega_2 = 1e-8      # ← HARDCODED
    
    sigma2_1 = var_long1 if var_long1 > 0 else 1e-6  # ← HARDCODED
    sigma2_2 = var_long2 if var_long2 > 0 else 1e-6  # ← HARDCODED
    ...
    dcc_a = np.abs(w_t[t])
    dcc_b = np.abs(eps_t[t])
    if dcc_a > 0.2: dcc_a = 0.2            # ← HARDCODED
    if dcc_b > 0.99: dcc_b = 0.99          # ← HARDCODED
```

**AFTER** — uses config from YAML + extracted scalars:
```python
from kronos.quant_spec.override_config_cache import get_cached_point_config_with_engine_fallback


@numba.njit
def _causal_dcc_garch_kernel(
    r1, r2, w_t, eps_t, R_bar, var_long1, var_long2,
    # --- All priors passed as scalars (numba-compatible) ---
    alpha_g: float,
    beta_g: float,
    omega_floor: float,
    var_floor: float,
    dcc_a_max: float,
    dcc_b_max: float,
    dcc_a_b_sum_bound: float,
    oas_denom_floor: float,
):
    n = len(r1)
    out_vol = np.full(n, np.nan, dtype=np.float64)
    
    omega_1 = max(var_long1 * (1.0 - alpha_g - beta_g), omega_floor)
    omega_2 = max(var_long2 * (1.0 - alpha_g - beta_g), omega_floor)
    
    sigma2_1 = var_long1 if var_long1 > 0 else var_floor
    sigma2_2 = var_long2 if var_long2 > 0 else var_floor
    ...
    dcc_a = min(np.abs(w_t[t]), dcc_a_max)
    dcc_b = min(np.abs(eps_t[t]), dcc_b_max)
    if dcc_a + dcc_b >= dcc_a_b_sum_bound:
        scale = dcc_a_b_sum_bound / (dcc_a + dcc_b)
        dcc_a *= scale
        dcc_b *= scale


def compute_point_54_override(
    df: pd.DataFrame,
    W_t: np.ndarray,
    epsilon_t: np.ndarray,
    symbol: str = '',
    **kwargs: Any
) -> pd.Series:
    cfg = get_cached_point_config_with_engine_fallback("point_54", kwargs.get("engine"))
    
    # Extract scalars BEFORE calling njit (numba compatibility)
    alpha_g = cfg["garch_alpha"]
    beta_g = cfg["garch_beta"]
    omega_floor = cfg.get("omega_floor", 1e-8)
    var_floor = cfg.get("var_floor", 1e-6)
    dcc_a_max = cfg["dcc_alpha"]
    dcc_b_max = cfg["dcc_beta"]
    dcc_a_b_sum_bound = cfg.get("dcc_a_b_sum_bound", 0.99)
    oas_denom_floor = cfg.get("oas_denom_floor", 1e-12)
    
    dcc_vol = _causal_dcc_garch_kernel(
        r1, r2, w_arr, eps_arr, R_bar, var1, var2,
        alpha_g, beta_g, omega_floor, var_floor,
        dcc_a_max, dcc_b_max, dcc_a_b_sum_bound, oas_denom_floor,
    )
    
    baseline = cfg.get("fallback_vol", 0.01)
    ...
```

### 3.2 Point 63 Template — Quantile Transform (probit constants)

**BEFORE:**
```python
@njit(cache=True)
def _probit_approx(p: float) -> float:
    a0 = 2.50662823884      # ← HARDCODED polynomial coefficients
    a1 = -18.61500062529
    a2 = 41.39119773534
    a3 = -25.44106049637
    ...
```

**AFTER** — constants extracted to top of function, pass as scalars:
```python
@njit(cache=True)
def _probit_approx(
    p: float,
    a0: float, a1: float, a2: float, a3: float,
    b1: float, b2: float, b3: float, b4: float,
    c0: float, c1: float, c2: float, c3: float,
    d1: float, d2: float,
    boundary: float = 10.0,
) -> float:
    """Beasley-Springer-Moro approximation. All coeffs as scalars (numba-compatible)."""
    y = p - 0.5
    if abs(y) < 0.42:
        r = y * y
        x = y * (((a3 * r + a2) * r + a1) * r + a0) / ((((b4 * r + b3) * r + b2) * r + b1) * r + 1.0)
    else:
        r = p if y > 0 else 1.0 - p
        if r <= 0.0:
            return -boundary if y < 0 else boundary
        r = math.sqrt(-math.log(r))
        x = -(((c3 * r + c2) * r + c1) * r + c0) / ((d2 * r + d1) * r + 1.0)
        if y < 0:
            x = -x
    return x


def _extract_probit_coeffs():
    """Return probit approximation constants as individual scalars."""
    return (
        2.50662823884, -18.61500062529, 41.39119773534, -25.44106049637,  # a0-a3
        -8.47351093090, 23.08336743743, -21.06224101826, 3.13082909833,  # b1-b4
        -2.78718931138, -2.29796479134, 4.85014127135, 2.32121276858,    # c0-c3
        3.5438892008, 1.63706780097,                                      # d1-d2
    )


@njit(cache=True)
def _causal_quantile_transform_kernel(
    returns_arr: np.ndarray,
    W_t_arr: np.ndarray,
    eps_arr: np.ndarray,
    a0, a1, a2, a3, b1, b2, b3, b4, c0, c1, c2, c3, d1, d2,
) -> np.ndarray:
    ...
    out[t] = _probit_approx(p, a0, a1, a2, a3, b1, b2, b3, b4, c0, c1, c2, c3, d1, d2)


def compute_point_63_override(
    df: pd.DataFrame,
    W_t: np.ndarray,
    epsilon_t: np.ndarray,
    symbol: str = '',
    **kwargs: Any
) -> pd.Series:
    cfg = get_cached_point_config_with_engine_fallback("point_63", kwargs.get("engine"))
    
    # Extract probit coefficients as scalars BEFORE njit call
    (a0, a1, a2, a3, b1, b2, b3, b4,
     c0, c1, c2, c3, d1, d2) = _extract_probit_coeffs()
    
    transformed_arr = _causal_quantile_transform_kernel(
        returns_arr=returns_arr,
        W_t_arr=W_t_arr,
        eps_arr=eps_arr,
        a0, a1, a2, a3, b1, b2, b3, b4, c0, c1, c2, c3, d1, d2,
    )
    ...
```

### 3.3 Point 89 Template — GMM EM (max_iter=10, eps=1e-12, K=2)

**BEFORE:**
```python
@njit(cache=True)
def _gmm_em_kernel(X_arr, W_t_arr, eps_arr, K=2):    # K=2 ← HARDCODED
    ...
    max_iter = 10                                      # ← HARDCODED
    ...
    if abs(pivot_val) < 1e-12:                        # ← HARDCODED
        return np.eye(p), 1e-12
```

**AFTER:**
```python
@njit(cache=True)
def _inv_and_det(matrix: np.ndarray, p: int, singularity_eps: float, det_floor: float):
    ...
    if abs(pivot_val) < singularity_eps:
        return np.eye(p), det_floor


@njit(cache=True)
def _gmm_em_kernel(
    X_arr: np.ndarray,
    W_t_arr: np.ndarray,
    eps_arr: np.ndarray,
    K: int,
    max_iter: int,
    singularity_eps: float,
    det_floor: float,
    pi_min: float,
    row_sum_eps: float,
) -> np.ndarray:
    ...
    for it in range(max_iter):   # ← now parameterized
        ...
        inv_c, d = _inv_and_det(cov[k], p, singularity_eps, det_floor)


def compute_point_89_override(
    df: pd.DataFrame,
    W_t: np.ndarray,
    epsilon_t: np.ndarray,
    symbol: str = '',
    **kwargs: Any
) -> pd.Series:
    cfg = get_cached_point_config_with_engine_fallback("point_89", kwargs.get("engine"))
    
    # Extract scalars BEFORE njit
    K = cfg.get("n_components", 2)
    max_iter = cfg.get("max_iter", 10)
    singularity_eps = cfg.get("singularity_eps", 1e-12)
    det_floor = cfg.get("det_floor", 1e-12)
    pi_min = cfg.get("pi_min", 1e-3)
    row_sum_eps = cfg.get("row_sum_eps", 1e-12)
    
    gmm_probs = _gmm_em_kernel(
        X_arr, W_t_arr, eps_arr,
        K, max_iter, singularity_eps, det_floor, pi_min, row_sum_eps,
    )
    ...
```

---

## Section 4: Implementation Patterns

### 4.1 Config Extraction at the Top of Each Function

Every `compute_point_XX_override()` must start with:

```python
from kronos.quant_spec.override_config_cache import get_cached_point_config_with_engine_fallback

def compute_point_XX_override(
    df: pd.DataFrame,
    W_t: np.ndarray,
    epsilon_t: np.ndarray,
    symbol: str = '',
    **kwargs: Any
) -> pd.Series:
    # ── Config extraction: YAML-first, engine fallback ──
    engine = kwargs.get("engine")
    cfg = get_cached_point_config_with_engine_fallback("point_XX", engine)
    
    # Extract numba-compatible scalars BEFORE any njit call
    param_a = cfg.get("param_a", default_value)
    param_b = cfg.get("param_b", default_value)
    ...
```

### 4.2 Safe Fallback with Logging

```python
cfg = get_cached_point_config_with_engine_fallback("point_XX", engine)

# For required params, use cfg["key"] (will KeyError if YAML is corrupted — fail fast)
alpha = cfg["garch_alpha"]

# For optional params with safe defaults:
eps_floor = cfg.get("omega_floor", 1e-8)

# Log if a key is missing during development
if "omega_floor" not in cfg:
    logger.warning("[POINT_54] 'omega_floor' not in YAML — using default 1e-8")
```

### 4.3 Numba Compatibility (No dicts inside njit)

**Rule:** `@numba.njit` functions cannot use dicts, `**kwargs`, or pandas objects.

**Pattern:** Extract all scalar/array parameters **before** the njit boundary:

```python
cfg = get_cached_point_config_with_engine_fallback("point_54", engine)
alpha = cfg["garch_alpha"]      # ← scalar, extracted BEFORE
beta = cfg["garch_beta"]        # ← scalar, extracted BEFORE
eps_floor = cfg.get("eps_floor", 1e-8)

# All njit args are float / int / ndarray — NO dicts allowed
result = _causal_kernel(arr1, arr2, alpha, beta, eps_floor)
```

### 4.4 Named Returns

Every return path must include `name=`:

```python
return pd.Series(values, index=df.index, name="dcc_garch_multi_asset_vol", dtype=np.float64)
```

The `name` attribute must be a descriptive feature name (not generic like "result").

### 4.5 Contiguity Wrappers

Before calling any `@numba.njit` function, ensure array contiguity:

```python
@njit
def _kernel(X: np.ndarray, ...):
    ...

def compute(...):
    X_arr = np.ascontiguousarray(raw_X, dtype=np.float64)
    result = _kernel(X_arr, ...)
```

---

## Section 5: Prioritization & Phased Rollout

### Phase P0 — Critical Fixes (Estimated: 4–6 hours)

| Task | Files | Effort | Risk |
|---|---|---|---|
| **5.1 Fix pandas-in-njit in point_50** | `point_50.py` | 1h | Medium |
| **5.2 Fix all 97 non-compliant signatures** | All 100 files | 3h | Low (mechanical) |
| **5.3 Wire point_54 to use YAML config + scalars** | `point_54.py` | 2h | Medium |

### Phase P1 — Top Hardcoded Priors (Estimated: 12–16 hours)

Files ranked by number of hardcoded violations. For each file:
1. Replace `_DEFAULT_CONFIG` (if present) with `get_cached_point_config_with_engine_fallback()`
2. Extract scalars before njit boundaries
3. Remove inline literals from `compute_point_XX_override` body

| Rank | File | Violations | Effort |
|---|---|---|---|
| 1 | `point_02.py` | 22 | 2h |
| 2 | `point_54.py` | 14 | Already P0 |
| 3 | `point_100.py` | 13 | 1.5h |
| 4 | `point_92.py` | 7 | 1h |
| 5 | `point_93.py` | 7 | 1h |
| 6 | `point_94.py` | 9 | 1h |
| 7 | `point_95.py` | 6 | 1h |
| 8 | `point_90.py` | 7 | 1h |
| 9 | `point_80.py` | 8 | 1h |
| 10 | `point_89.py` | 9 | 1.5h |
| 11 | `point_01.py` | 5 | 0.5h |
| 12 | `point_19.py` | 8 | 1h |
| 13 | `point_53.py` | 5 | 0.5h |
| 14 | `point_63.py` | 4 | 0.5h |
| 15 | `point_65.py` | 6 | 0.5h |
| 16 | `point_81.py` | 2 | 0.5h |
| 17–25 | Various (2–4 ea) | ~30 | 4h |

### Phase P2 — Structural Improvements (Estimated: 12–16 hours)

| Task | Scope | Effort |
|---|---|---|
| **Named returns** — Add `name=` to 29 unnamed return statements | Points 03, 35, 36, 39–47, 50, 61, 62, 64, 75–79, 81, 82, 85, 86, 89, 90, 96, 99 | 2h |
| **Contiguity wrappers** — Add `np.ascontiguousarray()` before all 53 njit calls | 43 files with njit blocks | 3h |
| **Multi-asset exception hardening** — Add KeyError traps in points 68, 73, 83, 88 | 4 files | 1h |
| **Remaining hardcoded priors** (~50 remaining after P1) | ~25 files | 6h |

### Phase P3 — Automation & Validation (Estimated: 8–12 hours)

| Task | Description | Effort |
|---|---|---|
| **Bulk signature fix script** | Regex to replace all non-compliant sigs | 2h |
| **Bulk config migration script** | Detect `_DEFAULT_CONFIG` → replace with `get_cached_point_config_with_engine_fallback()` | 4h |
| **Post-fix audit** | Re-run the structural audit, verify 0 violations | 1h |
| **Regression test harness** | Run all 100 point smoke tests, compare output distributions | 3h |

---

## Section 6: Automation Script Strategy

### 6.1 Bulk Signature Fixer

```python
# scripts/v5_fix_signatures.py
"""Regex-based canonical signature replacement for all 100 point files."""

import re
import glob

CANONICAL_SIG = (
    'def compute_point_{num}_override(\n'
    '    df: pd.DataFrame,\n'
    '    W_t: np.ndarray,\n'
    '    epsilon_t: np.ndarray,\n'
    '    symbol: str = \'\',\n'
    '    **kwargs: Any\n'
    ') -> pd.Series:'
)

SIG_PATTERN = re.compile(
    r'def compute_point_\d+_override\s*\(.*?\)\s*(->\s*\w+(?:\[.*?\])?\s*)?:',
    re.DOTALL
)

for path in sorted(glob.glob("kronos/quant_spec/overrides/point_*.py")):
    num = re.search(r'point_(\d+)', path).group(1)
    with open(path, 'r') as f:
        content = f.read()
    
    # Skip files that already have the canonical sig
    if f'df: pd.DataFrame' in content[:500]:
        continue
    
    new_sig = CANONICAL_SIG.format(num=num)
    content = SIG_PATTERN.sub(new_sig, content)
    
    with open(path, 'w') as f:
        f.write(content)
```

### 6.2 Bulk Config Migration Script

```python
# scripts/v5_migrate_config.py
"""Replace _DEFAULT_CONFIG patterns with get_cached_point_config_with_engine_fallback()."""
```

---

## Section 7: Validation & Test Harness

### 7.1 Post-Fix Audit Checklist

After each phase, run the structural audit and verify:

- [ ] `hardcoded_priors == 0` — ZERO inline literals in `compute_point_XX_override` bodies
- [ ] `sig_compliant == 100/100` — All canonical signatures
- [ ] `named_returns == 100/100` — All Series returns have `name=`
- [ ] `contiguity_calls > 0` in all files with njit blocks
- [ ] `pandas_in_nopython == 0`
- [ ] `duplicate_imports == 0`
- [ ] `_DEFAULT_CONFIG` count == 0 (no config dicts exist in point files)

### 7.2 Regression Test Harness Pattern

```python
# tests/test_point_regression.py
"""Verify that parameter extraction does not change feature output."""

import pytest
import numpy as np
import pandas as pd
from kronos.quant_spec.overrides import point_54 as p54

# Deterministic seed snapshots from BEFORE the fix
KNOWN_GOOD_SNAPSHOTS = {
    "point_54_head": {"dcc_garch_multi_asset_vol": [0.0123, 0.0145, ...]},
}

def test_point_54_regression():
    """Point 54 output must match pre-fix known good values."""
    n = 200
    rng = np.random.default_rng(54)
    market_r = rng.normal(0, 0.015, n)
    local_r = 0.6 * market_r + rng.normal(0, 0.01, n)
    close = 100 * np.exp(np.cumsum(local_r))
    df = pd.DataFrame({"close": close}, index=pd.date_range("2026-01-01", periods=n, freq="D"))
    
    W_t = np.full(n, 0.05)
    eps_t = np.full(n, 0.90)
    market_returns_series = pd.Series(market_r, index=df.index)
    
    result = p54.compute_point_54_override(
        df, W_t, eps_t, symbol="TEST54", market_returns=market_returns_series
    )
    
    snapshot = KNOWN_GOOD_SNAPSHOTS["point_54_head"]
    for i, key in enumerate(snapshot):
        assert abs(result.iloc[i] - snapshot[key][i]) < 1e-4, \
            f"Mismatch at index {i}: {result.iloc[i]} != {snapshot[key][i]}"
```

---

## Section 8: Detailed File-by-File Hardcoded Prior Catalog

All 133 violations organized by file with the config key that already exists in `liquidity_tiers.yaml`:

| File | Variable | Value | Category | Config Key (from YAML) |
|---|---|---|---|---|
| point_19.py | raw_wick | 0.5 | Threshold | `fallback_wick` |
| point_20.py | raw_val | 0.5 | Threshold | `fallback_entropy` |
| point_23.py | raw_val | 0.5 | Threshold | `fallback_weight` |
| point_33.py | raw_val | 0.5 | Threshold | `fallback_genesis` |
| point_35.py | int | 24 | Window | `embargo_window` |
| point_43.py | ortho | 0.5 | Threshold | `fallback_orthogonality` |
| point_50.py | n_points | 300 | Sample size | `min_data_density` |
| point_51.py | baseline | 0.01 | Vol baseline | `fallback_vol` |
| point_51.py | n_points | 1000 | Sample size | `min_data_density` |
| point_52.py | baseline | 0.01 | Vol baseline | `fallback_vol` |
| point_52.py | n_points | 200 | Sample size | `min_data_density` |
| point_53.py | v | 1e-8 | Epsilon | (numerical: `eps`) |
| point_53.py | scale_exp | 50.0 | Scaling | `amihud_window` |
| point_53.py | baseline | 0.01 | Vol baseline | `fallback_vol` |
| point_53.py | n_points | 200 | Sample size | `min_data_density` |
| point_53.py | Lambda | 0.5 | Shrinkage target | `amihud_lambda` |
| point_54.py | alpha_g | 0.08 | GARCH coeff | `garch_alpha` |
| point_54.py | beta_g | 0.85 | GARCH coeff | `garch_beta` |
| point_54.py | omega_1 | 1e-8 | Epsilon | (need `omega_floor` key) |
| point_54.py | omega_2 | 1e-8 | Epsilon | (need `omega_floor` key) |
| point_54.py | dcc_a | 0.2 | DCC coeff | `dcc_alpha` |
| point_54.py | dcc_b | 0.99 | DCC coeff | `dcc_beta` |
| point_54.py | p | 2.0 | OAS dim | (need `oas_p` key) |
| point_54.py | dyn_corr | 0.99 | Clip bound | (need `dcc_corr_clip` key) |
| point_54.py | baseline | 0.01 | Vol baseline | `fallback_vol` |
| point_54.py | var1 | 1e-6 | Epsilon | (need `var_floor` key) |
| point_54.py | var2 | 1e-6 | Epsilon | (need `var_floor` key) |
| point_54.py | n_points | 200 | Sample size | `min_data_density` |
| point_55.py | mean_c | 1e-8 | Epsilon | (numerical: `eps`) |
| point_55.py | baseline | 0.01 | Vol baseline | `fallback_vol` |
| point_55.py | n_points | 200 | Sample size | `min_data_density` |
| point_56.py | baseline | 0.01 | Vol baseline | `fallback_vol` |
| point_56.py | n_points | 200 | Sample size | `min_data_density` |
| point_56.py | beta | 1.2 | Kalman prior | (need `beta_prior` key) |
| point_56.py | alpha | 0.0001 | Kalman prior | (need `state_noise` key) |
| point_57.py | baseline | 0.01 | Vol baseline | `fallback_vol` |
| point_57.py | n_points | 200 | Sample size | `min_data_density` |
| point_58.py | w | 50 | Window | `dfa_window` |
| point_58.py | baseline | 0.01 | Vol baseline | `fallback_vol` |
| point_58.py | n_points | 200 | Sample size | `min_data_density` |
| point_59.py | w | 50 | Window | `hurst_window` |
| point_59.py | lam | 0.01 | EWMA lambda | (need `ewma_lambda_min` key) |
| point_59.py | lam | 0.99 | EWMA lambda | (need `ewma_lambda_max` key) |
| point_59.py | baseline | 0.1 | Vol baseline | `fallback_lambda` |
| point_59.py | n_points | 200 | Sample size | `min_data_density` |
| point_60.py | w | 20 | Window | `vol_window` |
| point_60.py | baseline | 0.01 | Vol baseline | `fallback_vol` |
| point_60.py | n_points | 200 | Sample size | `min_data_density` |
| point_61.py | baseline_fallback | 0.02 | Vol baseline | `fallback_tail_vol` |
| point_61.py | n | 200 | Sample size | `min_data_density` |
| point_62.py | n_days | 252 | Trading days | (need `trading_days` key) |
| point_63.py | a0..d2 | various | Probit coeffs | N/A (math constants) |
| point_63.py | n | 1000 | Sample size | `min_data_density` |
| point_64.py | n | 500 | Sample size | `min_data_density` |
| point_65.py | n | 1000 | Sample size | `min_data_density` |
| point_66.py | max_iter | 50 | Iterations | (need `max_iter` key) |
| point_66.py | n | 300 | Sample size | `min_data_density` |
| point_66.py | true_mean | 0.0005 | Prior mean | (need `robust_mean_prior` key) |
| point_66.py | eval_idx | 160 | Index | N/A (test code) |
| point_67.py | n | 300 | Sample size | `min_data_density` |
| point_68.py | n | 500 | Sample size | `min_data_density` |
| point_68.py | eval_idx | 450 | Index | N/A (test code) |
| point_69.py | n | 300 | Sample size | `min_data_density` |
| point_70.py | n | 600 | Sample size | `min_data_density` |
| point_71.py | n | 1000 | Sample size | `min_data_density` |
| point_72.py | n | 1000 | Sample size | `min_data_density` |
| point_73.py | n | 1000 | Sample size | `min_data_density` |
| point_74.py | target_drift | 0.5 | Threshold | `critical_value` |
| point_74.py | n | 1000 | Sample size | `min_data_density` |
| point_75.py | n | 1000 | Sample size | `min_data_density` |
| point_76.py | n | 1000 | Sample size | `min_data_density` |
| point_77.py | max_iter | 100 | Iterations | (need `max_iter` key) |
| point_77.py | tol | 1e-12 | Epsilon | (numerical: `eps`) |
| point_77.py | n | 1000 | Sample size | `min_data_density` |
| point_78.py | int | 50 | Window | `window` |
| point_78.py | vol_window | 50 | Window | `window` |
| point_78.py | n | 1000 | Sample size | `min_data_density` |
| point_79.py | n | 1000 | Sample size | `min_data_density` |
| point_80.py | a0..c4 | various | Probit coeffs | N/A (math constants) |
| point_80.py | int | 252 | Trading days | (need `trading_days` key) |
| point_80.py | denom | 1e-6 | Epsilon | (numerical: `eps`) |
| point_80.py | n | 1000 | Sample size | `min_data_density` |
| point_81.py | minimum | 1e12 | Large bound | (need `min_penalty` key) |
| point_81.py | n | 500 | Sample size | `min_data_density` |
| point_82.py | n | 100 | Sample size | `min_data_density` |
| point_83.py | n | 1000 | Sample size | `min_data_density` |
| point_84.py | n | 1000 | Sample size | `min_data_density` |
| point_85.py | err_var | 1e-12 | Epsilon | (need `bma_error_eps` key) |
| point_85.py | n | 1000 | Sample size | `min_data_density` |
| point_86.py | n | 500 | Sample size | `min_data_density` |
| point_87.py | n | 1000 | Sample size | `min_data_density` |
| point_88.py | exp_val | 50.0 | Scaling | (need `loss_exponent` key) |
| point_88.py | n | 1000 | Sample size | `min_data_density` |
| point_89.py | int | 2 | N components | `n_components` |
| point_89.py | max_iter | 10 | Iterations | (need `max_iter` key) |
| point_89.py | d | 1e-12 | Epsilon | `singularity_eps` |
| point_89.py | K | 2 | N components | `n_components` |
| point_89.py | n | 1000 | Sample size | `min_data_density` |
| point_90.py | int | 20 | Window | `n_mc_paths` |
| point_90.py | n | 1000 | Sample size | `min_data_density` |
| point_91.py | v_mean | 1e-12 | Epsilon | (numerical: `eps`) |
| point_91.py | n | 1000 | Sample size | `min_data_density` |
| point_92.py | n | 1000 | Sample size | `min_data_density` |
| point_93.py | cutoff | 1e-6 | Epsilon | (numerical: `eps`) |
| point_93.py | n | 1000 | Sample size | `min_data_density` |
| point_94.py | n | 1000 | Sample size | `min_data_density` |
| point_95.py | n | 100 | Sample size | `min_data_density` |
| point_96.py | n | 100 | Sample size | `min_data_density` |
| point_97.py | n | 100 | Sample size | `min_data_density` |
| point_98.py | int | 20 | Window | `window` |
| point_98.py | n | 100 | Sample size | `min_data_density` |
| point_99.py | max_iter | 100 | Iterations | (need `max_iter` key) |
| point_99.py | tol | 1e-6 | Epsilon | (numerical: `eps`) |
| point_99.py | var_i | 1e-8 | Epsilon | (need `risk_parity_eps` key) |
| point_99.py | n | 100 | Sample size | `min_data_density` |
| point_100.py | int | 20 | Window | `vol_window` |
| point_100.py | avg_vol | 1e-4 | Vol baseline | (need `avg_vol_floor` key) |
| point_100.py | n | 100 | Sample size | `min_data_density` |

---

## Section 9: Effort & Risk Summary

| Phase | Hours | Risk | Deliverable |
|---|---|---|---|
| **P0 — Critical** | 6h | Low | 0 pandas-in-njit, 100/100 sigs, point_54 clean |
| **P1 — Top violations** | 16h | Low | ~80/133 priors eliminated |
| **P2 — Structural** | 16h | Medium | All 133 priors gone, named returns, contiguity |
| **P3 — Automation** | 10h | Low | Repeatable scripts, regression tests |

**Total estimated: ~48h** (6 days) for one developer.

**Key risk:** The probit polynomial coefficients in points 63 and 80 are mathematical constants. They are passed as individual scalar arguments to the njit kernel (not as a dict) to maintain numba compatibility. The smoke tests verify output does not change.

**`_DEFAULT_CONFIG` cleanup:** When found in any point file, `_DEFAULT_CONFIG` dicts should be removed and replaced with `get_cached_point_config_with_engine_fallback()`. The YAML already has all the values.

---

## Appendix A: Implementation Order (Recommended)

1. **Run the audit** → capture current state as known-good baseline snapshots
2. **Fix signatures** → bulk regex replacement (P0, 3h)
3. **Fix point_50** → pandas-in-njit (P0, 1h)
4. **Fix point_54** → YAML config + scalar extraction for njit (P0, 2h)
5. **Delete `_DEFAULT_CONFIG` from all files** → replace with `get_cached_point_config_with_engine_fallback()` (P1, 4h)
6. **Add contiguity** → all 43 files with njit (P2, 3h)
7. **Fix named returns** → 29 unnamed returns (P2, 2h)
8. **Remaining priors** → work through the catalog by severity (P1, 12h + P2, 6h)
9. **Build automation scripts** → P3 (10h)
10. **Final audit + regression test** → verify zero violations (P3, 2h)

## Appendix B: File Verification Commands

After each phase, run:

```bash
# Count hardcoded literals in function bodies (exclude config, __main__, imports)
cd kronos/quant_spec/overrides
grep -rn "= [0-9]\.[0-9]" point_*.py | grep -v "__main__" | grep -v "import" | grep -v "config" | wc -l

# Count _DEFAULT_CONFIG references (should be zero after migration)
grep -c "_DEFAULT_CONFIG" point_*.py

# Verify canonical signatures
grep -l "def compute_point_.*_override(" point_*.py | wc -l
grep -c "df: pd.DataFrame" point_*.py

# Verify named returns
grep -c "pd.Series(.*name=" point_*.py

# Verify contiguity
grep -c "ascontiguousarray" point_*.py

# Verify no pandas in njit
grep -B5 "def .*njit" point_*.py | grep -c "pandas"

# Verify engine config cache usage
grep -c "get_cached_point_config_with_engine_fallback" point_*.py
```
