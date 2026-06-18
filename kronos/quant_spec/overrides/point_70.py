"""
KRONOS V5 SOVEREIGN ARCHITECTURE — Bias Override Point 70: "Rolling Fisher Excess Kurtosis"

Realigned to V5 standards:
- Parameter-free dynamic drivers (W_t, epsilon_t arrays)
- JIT Kernel Localization (@numba.njit) for unbiased rolling fourth moment
- Causal (t-1) slicing strictly observed
- Time-series return aligned to df.index
"""

from __future__ import annotations

import logging
import math
from typing import Any, Union

import numpy as np
import pandas as pd
from numba import njit
from kronos.quant_spec.override_config_cache import get_cached_point_config_with_engine_fallback

logger = logging.getLogger("kronos.bias_override.point_70")


@njit(cache=True)
def _causal_fisher_excess_kurtosis_kernel(
    y_arr: np.ndarray,
    W_t_arr: np.ndarray,
    eps_arr: np.ndarray
) -> np.ndarray:
    """
    JIT-optimized causal rolling Fisher Excess Kurtosis kernel.
    Calculates the adjusted unbiased estimator for sample excess kurtosis.
    """
    n_total = len(y_arr)
    out = np.zeros(n_total, dtype=np.float64)
    
    for t in range(n_total):
        lookback = int(W_t_arr[t])
        epsilon_t = eps_arr[t]
        
        # Structural Boundary: Excess kurtosis mathematically requires n >= 4
        # Also handles warm-up period safely
        if lookback < 4 or t < lookback:
            out[t] = 0.0
            continue
            
        # Causality barrier: historical slice strictly up to t-1
        slice_t = y_arr[t - lookback : t]
        n = float(lookback)
        
        # Pass 1: Mean Calculation
        mean_val = 0.0
        for i in range(lookback):
            mean_val += slice_t[i]
        mean_val /= n
        
        # Pass 2: Variance Calculation
        var_sum = 0.0
        for i in range(lookback):
            diff = slice_t[i] - mean_val
            var_sum += diff * diff
            
        # Sample variance with Bessel's correction
        var = var_sum / (n - 1.0)
        
        # Epsilon variance divisor floor check to prevent numerical blowup
        if var < epsilon_t:
            out[t] = 0.0
            continue
            
        std = math.sqrt(var)
        
        # Pass 3: Fourth Moment Calculation
        kurt_sum = 0.0
        for i in range(lookback):
            diff_std = (slice_t[i] - mean_val) / std
            kurt_sum += diff_std * diff_std * diff_std * diff_std
            
        # Adjusted Fisher Excess Kurtosis Estimator
        factor1 = (n * (n + 1.0)) / ((n - 1.0) * (n - 2.0) * (n - 3.0))
        factor2 = (3.0 * (n - 1.0) * (n - 1.0)) / ((n - 2.0) * (n - 3.0))
        
        out[t] = (factor1 * kurt_sum) - factor2
        
    return out


def compute_point_70_override(
    df: pd.DataFrame,
    W_t: np.ndarray,
    epsilon_t: np.ndarray,
    symbol: str = '',
    **kwargs: Any
) -> pd.Series:
    engine = kwargs.get("engine")
    cfg = get_cached_point_config_with_engine_fallback("point_70", engine)
    
    target_col = kwargs.get("target_col", "close")

    _W = np.asarray(W_t)
    w_arr = np.full(len(df), float(_W.item() if _W.ndim == 0 else _W[-1])) if _W.ndim == 0 or len(_W) == 1 else _W.astype(np.float64)

    _eps = np.asarray(epsilon_t)
    eps_arr = np.full(len(df), float(_eps.item() if _eps.ndim == 0 else _eps[-1])) if _eps.ndim == 0 or len(_eps) == 1 else _eps.astype(np.float64)

    if df.empty or target_col not in df.columns:
        return pd.Series(name="excess_kurtosis", dtype=np.float64)
        
    n = len(df)
    
    if len(w_arr) != n:
        w_arr = np.full(n, w_arr[0] if len(w_arr) > 0 else cfg.get("default_lookback", 100), dtype=np.float64)
    if len(eps_arr) != n:
        eps_arr = np.full(n, eps_arr[0] if len(eps_arr) > 0 else cfg.get("default_variance_floor", 1e-8), dtype=np.float64)

    try:
        returns_arr = pd.to_numeric(df[target_col], errors="coerce").pct_change().fillna(0.0).values
        
        returns_arr = np.ascontiguousarray(returns_arr, dtype=np.float64)
        W_t_arr = np.ascontiguousarray(w_arr, dtype=np.float64)
        eps_arr = np.ascontiguousarray(eps_arr, dtype=np.float64)
        
        kurtosis_arr = _causal_fisher_excess_kurtosis_kernel(
            y_arr=returns_arr,
            W_t_arr=W_t_arr,
            eps_arr=eps_arr
        )
        
        result_series = pd.Series(kurtosis_arr, index=df.index, name="excess_kurtosis", dtype=np.float64)

        diagnostics = {"status": "applied"}
        diagnostics.update({
            "W_t_tail": float(w_arr[-1]) if len(w_arr) > 0 else None,
            "epsilon_t_tail": float(eps_arr[-1]) if len(eps_arr) > 0 else None,
            "input_target": target_col,
            "config_snapshot": dict(cfg)
        })

        if engine is not None:
            engine_res = engine.apply_override(
                point_id="70",
                raw_value=pd.Series(df[target_col], index=df.index, name="raw_value"),
                override_value=result_series,
                df=df,
                symbol=symbol,
                diagnostics=diagnostics
            )
            return pd.Series(engine_res, index=df.index, name="excess_kurtosis", dtype=np.float64)
            
        return result_series

    except Exception as e:
        logger.error(f"[POINT_70] Override failed: {e}")
        fallback_res = pd.Series(0.0, index=df.index, name="excess_kurtosis", dtype=np.float64)
        if engine is not None:
            engine.apply_override(
                point_id="70",
                raw_value=pd.Series(df[target_col], index=df.index, name="raw_value"),
                override_value=fallback_res,
                df=df,
                symbol=symbol,
                error=str(e)
            )
        return fallback_res


if __name__ == "__main__":
    print("=== Point 70 V5 Fisher Excess Kurtosis Smoke Test ===")
    
    np.random.seed(70)
    n = kwargs.get('n', cfg.get('n', 600))
    
    # 1. Normal distribution (Expect Kurtosis ~ 0)
    normal_rets = np.random.normal(0, 0.01, n)
    
    # 2. Laplace distribution (Expect Kurtosis ~ 3)
    # Scale aligned to match normal volatility
    laplace_rets = np.random.laplace(0, 0.01 / np.sqrt(2), n)
    
    # Sequence: 0-300 Normal Regime, 300-600 Laplace Regime
    rets = np.zeros(n)
    rets[:300] = normal_rets[:300]
    rets[300:] = laplace_rets[300:]
    
    prices = 100 * np.exp(np.cumsum(rets))
    idx_dt = pd.date_range("2021-01-01", periods=n)
    df = pd.DataFrame({"close": prices}, index=idx_dt)
    
    # Execute Adapter with 100 period lookback
    kurt_series = compute_point_70_override(df, W_t=100, epsilon_t=1e-8, symbol="SYNTH")
    
    # Evaluate fully entrenched normal segment (e.g. t=280)
    normal_kurt = kurt_series.iloc[280]
    
    # Evaluate fully entrenched laplace segment (e.g. t=580)
    laplace_kurt = kurt_series.iloc[580]
    
    print(f"Excess Kurtosis (Normal tracking, Target ~0): {normal_kurt:.4f}")
    print(f"Excess Kurtosis (Laplace tracking, Target ~3): {laplace_kurt:.4f}")
    
    # Verification condition
    success = (abs(normal_kurt) < 1.0) and (laplace_kurt > 1.0)
    print(f"\nOperational Check: Did Excess Kurtosis successfully detect the heavy-tailed Laplace regime? {success}")
