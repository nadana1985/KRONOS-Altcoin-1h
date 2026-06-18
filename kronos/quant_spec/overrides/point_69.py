"""
KRONOS V5 SOVEREIGN ARCHITECTURE — Bias Override Point 69: "Rolling Fisher Skewness"

Realigned to V5 standards:
- Parameter-free dynamic drivers (W_t, epsilon_t arrays)
- JIT Kernel Localization (@numba.njit) for two-pass adjusted third moment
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

logger = logging.getLogger("kronos.bias_override.point_69")


@njit(cache=True)
def _causal_fisher_skewness_kernel(
    y_arr: np.ndarray,
    W_t_arr: np.ndarray,
    eps_arr: np.ndarray
) -> np.ndarray:
    """
    JIT-optimized causal rolling Fisher Skewness kernel.
    Executes a stabilized two-pass statistic loop to calculate the adjusted 3rd moment.
    """
    n_total = len(y_arr)
    out = np.zeros(n_total, dtype=np.float64)
    
    for t in range(n_total):
        lookback = int(W_t_arr[t])
        epsilon_t = eps_arr[t]
        
        # Structural Boundary: Fisher Skewness mathematically requires n >= 3
        # Also handles warm-up period safely
        if lookback < 3 or t < lookback:
            out[t] = 0.0
            continue
            
        # Causality barrier: historical slice strictly up to t-1
        slice_t = y_arr[t - lookback : t]
        
        # Pass 1: Mean Calculation
        mean_val = 0.0
        for i in range(lookback):
            mean_val += slice_t[i]
        mean_val /= lookback
        
        # Pass 2: Variance Calculation
        var_sum = 0.0
        for i in range(lookback):
            diff = slice_t[i] - mean_val
            var_sum += diff * diff
            
        # Sample variance with Bessel's correction
        var = var_sum / (lookback - 1)
        
        # Epsilon variance divisor floor check to prevent div-by-zero or instability
        if var < epsilon_t:
            out[t] = 0.0
            continue
            
        std = math.sqrt(var)
        
        # Third Moment Calculation
        skew_sum = 0.0
        for i in range(lookback):
            diff_std = (slice_t[i] - mean_val) / std
            skew_sum += diff_std * diff_std * diff_std
            
        # Adjusted Fisher Skewness Coefficient
        fisher_coeff = lookback / ((lookback - 1.0) * (lookback - 2.0))
        out[t] = fisher_coeff * skew_sum
        
    return out


def compute_point_69_override(
    df: pd.DataFrame,
    W_t: np.ndarray,
    epsilon_t: np.ndarray,
    symbol: str = '',
    **kwargs: Any
) -> pd.Series:
    """
    V5 Rolling Fisher Skewness (Adjusted Third Moment)
    """
    engine = kwargs.get("engine")
    cfg = get_cached_point_config_with_engine_fallback("point_69", engine)
    
    target_col = kwargs.get("target_col", cfg.get("target_col", "close"))
    if df is None or df.empty or target_col not in df.columns:
        return pd.Series(name="fisher_skewness", dtype=np.float64)
        
    _W_t_arr = np.asarray(W_t)
        
    _eps_arr = np.asarray(epsilon_t)
        
    diagnostics = {"status": "applied"}
        
    diagnostics.update({
        
        "W_t_tail": float(_W_t_arr[-1]) if len(_W_t_arr.shape) > 0 and len(_W_t_arr) > 0 else float(np.mean(_W_t_arr)) if len(_W_t_arr.shape) > 0 else float(_W_t_arr),
        
        "epsilon_t_tail": float(_eps_arr[-1]) if len(_eps_arr.shape) > 0 and len(_eps_arr) > 0 else float(np.mean(_eps_arr)) if len(_eps_arr.shape) > 0 else float(_eps_arr),
        
        "input_target": kwargs.get("target_column", kwargs.get("history_proxy", kwargs.get("target_cols", "unknown"))),
        
        "config_snapshot": dict(cfg)
        
    })

    n = len(df)
    _W = np.asarray(W_t)
    w_arr = np.full(len(df), float(_W.item() if _W.ndim == 0 else _W[-1])) if _W.ndim == 0 or len(_W) == 1 else _W.astype(np.float64)

    _eps = np.asarray(epsilon_t)
    eps_arr = np.full(len(df), float(_eps.item() if _eps.ndim == 0 else _eps[-1])) if _eps.ndim == 0 or len(_eps) == 1 else _eps.astype(np.float64)

    if len(w_arr) != n or len(eps_arr) != n:
        raise ValueError(f"[POINT_69] Shape mismatch: df({n}), W_t({len(w_arr)}), epsilon_t({len(eps_arr)})")
    
    try:
        returns_arr = pd.to_numeric(df[target_col], errors="coerce").pct_change().fillna(0.0).values
        
        returns_arr = np.ascontiguousarray(returns_arr, dtype=np.float64)
        W_t_arr = np.ascontiguousarray(w_arr, dtype=np.float64)
        eps_arr = np.ascontiguousarray(eps_arr, dtype=np.float64)
        
        skewness_arr = _causal_fisher_skewness_kernel(
            y_arr=returns_arr,
            W_t_arr=W_t_arr,
            eps_arr=eps_arr
        )
        
        out_series = pd.Series(skewness_arr, index=df.index, name="fisher_skewness")
        
        if engine is not None:
            engine_res = engine.apply_override(point_id="69", raw_value=pd.Series(0.0, index=df.index, name="override_value"), override_value=out_series, df=df, symbol=symbol, diagnostics=diagnostics)
            return pd.Series(engine_res, index=df.index, name="fisher_skewness")
            
        return out_series
    except Exception as e:
        logger.error(f"[POINT_69] Override failed: {e}")
        fallback_res = pd.Series(0.0, index=df.index, name="fisher_skewness")
        if engine is not None:
            engine.apply_override(point_id="69", raw_value=pd.Series(0.0, index=df.index, name="override_value"), override_value=fallback_res, df=df, symbol=symbol, error=str(e))
        return fallback_res