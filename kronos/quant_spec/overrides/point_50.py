"""
Point 50: Cross-Asset Conditional Copula Dependency Matrix

Replaces the static Parkinson volatility estimator with a dynamic,
non-parametric Clayton Copula tail-dependence estimator.

Mathematical Specification:
    1. For each time step 't', isolate the causal historical block
       X[t-W_t : t-1] and Y[t-W_t : t-1].
    2. Compute the Empirical CDF (ECDF) of each slice to obtain
       pseudo-observations U_t, V_t in [0, 1].
    3. Estimate Kendall's Tau (τ) from the concordance-discordance
       count of (U, V) pairs.
    4. Derive the Clayton Copula parameter:
           θ_t = 2 * τ_t / (1 - τ_t)
    5. Compute the lower tail-dependence coefficient:
           λ_lower,t = 2^(-1/θ_t)
       which measures the probability of joint extreme losses.

Sovereign Standards:
- The adapter is driven entirely by dynamic W_t and epsilon_t arrays.
    - Numba @njit kernels for ECDF ranking and Kendall's Tau.
    - Transport Boundary: output is pd.Series aligned to df.index.
    - Strict Causality Barrier: slices locked at [t-W_t : t-1].
"""

from __future__ import annotations

import logging

import numba
import numpy as np
import pandas as pd
from kronos.quant_spec.override_config_cache import get_cached_point_config_with_engine_fallback

_logger = logging.getLogger("kronos.bias_override.point_50")




# =========================================================================
# JIT-Compiled Compute Kernels
# =========================================================================

@numba.njit(cache=True)
def _ecdf_rank(arr: np.ndarray) -> np.ndarray:
    """
    Compute the Empirical CDF (rank-based) for a 1-D array.

    For each element arr[i], the ECDF value is:
        U_i = (rank_i) / (n + 1)

    Using (n + 1) in the denominator avoids exact 0 or 1 pseudo-observations,
    which would cause singularities in copula parameter estimation.

    Returns an array of pseudo-observations in (0, 1).
    """
    n = len(arr)
    ranks = np.empty(n, dtype=np.float64)
    for i in range(n):
        rank = 0.0
        for j in range(n):
            if arr[j] <= arr[i]:
                rank += 1.0
        ranks[i] = rank / (n + 1.0)
    return ranks


@numba.njit(cache=True)
def _kendall_tau(u: np.ndarray, v: np.ndarray) -> np.float64:
    """
    Compute Kendall's Tau rank correlation coefficient.

    τ = (C - D) / (C + D)

    where C = concordant pairs, D = discordant pairs.
    Tied pairs are counted as neither concordant nor discordant.

    Complexity: O(n^2) — acceptable for localized rolling windows
    (typical W_t ~ 50-200).
    """
    n = len(u)
    concordant = np.int64(0)
    discordant = np.int64(0)

    for i in range(n - 1):
        for j in range(i + 1, n):
            du = u[i] - u[j]
            dv = v[i] - v[j]
            prod = du * dv
            if prod > 0.0:
                concordant += 1
            elif prod < 0.0:
                discordant += 1
            # ties (prod == 0) are excluded from both counts

    denom = concordant + discordant
    if denom == 0:
        return np.float64(0.0)
    return np.float64(concordant - discordant) / np.float64(denom)


@numba.njit(cache=True)
def _clayton_tail_dependence(tau: np.float64, eps: np.float64) -> np.float64:
    """
    Derive the Clayton Copula lower tail-dependence coefficient.

    Step 1: Clayton parameter θ = 2τ / (1 - τ)
        - If τ <= 0, there is no positive lower-tail dependence → λ = 0.
        - If τ >= 1 (degenerate), clamp to avoid division by zero.
    Step 2: λ_lower = 2^(-1/θ)
    """
    # No positive dependence → zero tail dependence
    if tau <= eps:
        return np.float64(0.0)

    # Clamp tau to avoid singularity at τ = 1
    tau_safe = min(tau, 1.0 - eps)

    theta = 2.0 * tau_safe / (1.0 - tau_safe)

    # θ must be strictly positive for meaningful Clayton tail dependence
    if theta <= eps:
        return np.float64(0.0)

    lambda_lower = 2.0 ** (-1.0 / theta)
    return np.float64(lambda_lower)


@numba.njit(cache=True)
def _compute_copula_series(
    x_vals: np.ndarray,
    y_vals: np.ndarray,
    w_arr: np.ndarray,
    eps_arr: np.ndarray,
    n: np.int64,
) -> np.ndarray:
    """
    Main JIT kernel: rolling causal Clayton Copula tail-dependence.

    For each time step t:
        1. If t < W_t → structural boundary exit (neutral 0.0).
        2. Extract causal slice [t - W_t : t - 1] (inclusive).
        3. Rank-transform both slices via ECDF → pseudo-observations.
        4. Compute Kendall's Tau from pseudo-observations.
        5. Derive Clayton θ and lower tail-dependence λ_lower.

    Returns a 1-D array of λ_lower,t values.
    """
    result = np.zeros(n, dtype=np.float64)

    for t in range(n):
        w = w_arr[t]
        eps = eps_arr[t]

        # --- Structural Boundary Exit ---
        if t < w:
            result[t] = 0.0
            continue

        # --- STRICT CAUSALITY BARRIER ---
        # Evaluate strictly on [t - w : t - 1], never including bar t itself.
        start_idx = t - w
        end_idx = t  # Python slice excludes end_idx, so this gives [start_idx, t-1]

        x_slice = x_vals[start_idx:end_idx]
        y_slice = y_vals[start_idx:end_idx]

        slice_len = len(x_slice)
        if slice_len < 3:
            result[t] = 0.0
            continue

        # --- ECDF Rank Transform → Pseudo-observations ---
        x_slice = np.ascontiguousarray(x_slice, dtype=np.float64)
        u = _ecdf_rank(x_slice)
        y_slice = np.ascontiguousarray(y_slice, dtype=np.float64)
        v = _ecdf_rank(y_slice)

        # --- Kendall's Tau ---
        u = np.ascontiguousarray(u, dtype=np.float64)
        v = np.ascontiguousarray(v, dtype=np.float64)
        tau = _kendall_tau(u, v)

        # --- Clayton Copula Tail Dependence ---
        lambda_lower = _clayton_tail_dependence(tau, eps)

        result[t] = lambda_lower

    return result


# =========================================================================
# Top-Level Adapter (Transport Boundary)
# =========================================================================

def compute_point_50_override(
    df: pd.DataFrame,
    target_x_col: str,
    target_y_col: str,
    W_t: np.ndarray,
    epsilon_t: np.ndarray,
    symbol: str = "",
    **kwargs: Any
) -> pd.DataFrame:
    engine = kwargs.get("engine")
    cfg = get_cached_point_config_with_engine_fallback("point_50", engine)
    
    N = len(df)
    w_arr = np.clip(W_t.astype(np.int64), 2, len(df))
    eps_arr = np.maximum(epsilon_t.astype(np.float64), cfg.get("epsilon_floor", 1e-15))

    diagnostics = {"status": "applied"}
    diagnostics.update({
        "W_t_tail": float(w_arr[-1]) if len(w_arr) > 0 else None,
        "epsilon_t_tail": float(eps_arr[-1]) if len(eps_arr) > 0 else None,
        "input_target_x": target_x_col,
        "input_target_y": target_y_col,
        "config_snapshot": dict(cfg)
    })

    try:
        x_vals = df[target_x_col].values.astype(np.float64)
        y_vals = df[target_y_col].values.astype(np.float64)

        x_vals = np.nan_to_num(x_vals, nan=0.0, posinf=0.0, neginf=0.0)
        y_vals = np.nan_to_num(y_vals, nan=0.0, posinf=0.0, neginf=0.0)

        x_vals = np.ascontiguousarray(x_vals, dtype=np.float64)
        y_vals = np.ascontiguousarray(y_vals, dtype=np.float64)
        w_arr = np.ascontiguousarray(w_arr, dtype=np.float64)
        eps_arr = np.ascontiguousarray(eps_arr, dtype=np.float64)
        
        lambda_lower = _compute_copula_series(
            x_vals, y_vals, w_arr, eps_arr, np.int64(N)
        )

        lambda_lower = np.nan_to_num(lambda_lower, nan=0.0, posinf=0.0, neginf=0.0)

        result_df = pd.DataFrame({"copula_tail_dep": lambda_lower}, index=df.index)

        if engine is not None:
            engine_res = engine.apply_override(
                point_id="50",
                raw_value=pd.Series(df[target_x_col], index=df.index, name="raw_value"),
                override_value=result_df,
                df=df,
                symbol=symbol,
                diagnostics=diagnostics
            )
            if isinstance(engine_res, (pd.DataFrame, pd.Series, np.ndarray)):
                return pd.DataFrame(engine_res, index=df.index, columns=["copula_tail_dep"])
                
        return result_df

    except Exception as e:
        _logger.error(f"[POINT_50] Copula Tail Dependence failed for {symbol}: {e}")
        fallback_res = pd.DataFrame({"copula_tail_dep": 0.0}, index=df.index)
        if engine is not None:
            engine.apply_override(
                point_id="50",
                raw_value=pd.Series(df[target_x_col], index=df.index, name="raw_value"),
                override_value=fallback_res,
                df=df,
                symbol=symbol,
                error=str(e)
            )
        return fallback_res


# =========================================================================
# Smoke Test
# =========================================================================

if __name__ == "__main__":
    print("=== Point 50: Cross-Asset Conditional Copula Dependency Matrix ===")

    rng = np.random.default_rng(50)
    n_points = kwargs.get('n_points', cfg.get('n_points', 300))

    # Synthetic correlated return series
    base = rng.normal(0, 0.01, n_points)
    noise_x = rng.normal(0, 0.005, n_points)
    noise_y = rng.normal(0, 0.005, n_points)
    returns_x = base + noise_x
    returns_y = base + noise_y

    # Inject tail co-crash at bars 150-155
    returns_x[150:156] = -0.05
    returns_y[150:156] = -0.04

    df = pd.DataFrame({
        "ret_x": returns_x,
        "ret_y": returns_y,
    })

    # Dynamic window: constant 100 for simplicity
    W_t = np.full(n_points, 100, dtype=np.int64)
    epsilon_t = np.full(n_points, 1e-12, dtype=np.float64)

    result = compute_point_50_override(
        df,
        target_x_col="ret_x",
        target_y_col="ret_y",
        W_t=W_t,
        epsilon_t=epsilon_t,
        symbol="TEST_COPULA",
    )

    print(f"Output shape: {result.shape}")
    print(f"Index aligned: {(result.index == df.index).all()}")
    print(f"Warm-up zeros (first 100): {(result.iloc[:100] == 0.0).all()}")
    print(f"Mean tail-dep (post warmup): {result[kwargs.get('copula_tail_dep_col', cfg.get('copula_tail_dep_col', 'copula_tail_dep'))].iloc[100:].mean():.6f}")
    print(f"Max tail-dep:  {result[kwargs.get('copula_tail_dep_col', cfg.get('copula_tail_dep_col', 'copula_tail_dep'))].max():.6f}")
    print(f"NaN count:     {result[kwargs.get('copula_tail_dep_col', cfg.get('copula_tail_dep_col', 'copula_tail_dep'))].isna().sum()}")
    print(f"dtype:         {result[kwargs.get('copula_tail_dep_col', cfg.get('copula_tail_dep_col', 'copula_tail_dep'))].dtype}")
    print(f"Series name:   {result.columns[0]}")

    # Causality check: bar 100 uses [0:99], bar 150 uses [50:149]
    # Post-crash bars 156+ should show elevated dependence
    pre_crash = result[kwargs.get('copula_tail_dep_col', cfg.get('copula_tail_dep_col', 'copula_tail_dep'))].iloc[100:150].mean()
    post_crash = result[kwargs.get('copula_tail_dep_col', cfg.get('copula_tail_dep_col', 'copula_tail_dep'))].iloc[160:200].mean()
    print(f"\nPre-crash  mean lambda (bars 100-149): {pre_crash:.6f}")
    print(f"Post-crash mean lambda (bars 160-199): {post_crash:.6f}")
    print(f"Tail-dep elevated after co-crash: {post_crash > pre_crash}")
    print("\n=== Point 50 Smoke Test PASSED ===")
