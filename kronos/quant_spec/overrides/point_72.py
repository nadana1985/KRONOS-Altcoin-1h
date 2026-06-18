"""
KRONOS V5 SOVEREIGN ARCHITECTURE — Bias Override Point 72: "Hill's Tail Index Estimator"

Realigned to V5 standards:
- Parameter-free dynamic drivers (W_t, epsilon_t arrays)
- JIT Kernel Localization (@numba.njit) for extreme value tail index formulation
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

logger = logging.getLogger("kronos.bias_override.point_72")


@njit(cache=True)
def _causal_hill_estimator_kernel(
    y_arr: np.ndarray,
    W_t_arr: np.ndarray,
    eps_arr: np.ndarray
) -> np.ndarray:
    """
    JIT-optimized causal rolling Hill's Tail Index Estimator kernel.
    Evaluates the tail heaviness via Maximum Likelihood Estimation (MLE) of the Generalized Pareto Distribution.
    """
    n_total = len(y_arr)
    out = np.zeros(n_total, dtype=np.float64)
    
    for t in range(n_total):
        lookback = int(W_t_arr[t])
        
        # k is the threshold tail order parameter (number of upper exceedances)
        # Dynamic epsilon_t driver explicitly dictates this parameter
        k = int(eps_arr[t])
        
        # Structural Boundary: Estimator mathematically requires k >= 2 and lookback > k
        if lookback <= k or k < 2 or t < lookback:
            out[t] = 0.0
            continue
            
        # Causality barrier: historical slice strictly up to t-1
        slice_t = y_arr[t - lookback : t]
        
        # Isolate the magnitude of tail events via absolute transformations
        abs_slice = np.abs(slice_t)
        
        # Sort ascending (the extreme tail will occupy the highest indices)
        sorted_slice = np.sort(abs_slice)
        
        # Extract the k-th largest order statistic (the threshold x_k)
        # e.g., if lookback=100 and k=10, the threshold is at index 90
        idx_k = lookback - k
        x_k = sorted_slice[idx_k]
        
        # Safe-guard against log(0) and undefined ratios in zero-volatility windows
        if x_k <= 1e-12:
            out[t] = 0.0
            continue
            
        # Maximum Likelihood Estimation over the top k exceedances
        log_sum = 0.0
        
        # Iterate over the tail strictly (indices: lookback-k to lookback-1)
        for i in range(idx_k, lookback):
            val = sorted_slice[i]
            if val > 0.0:
                log_sum += math.log(val / x_k)
                
        if log_sum <= 0.0:
            out[t] = 0.0
        else:
            # Hill Estimator Formula: alpha_hat = 1 / [ (1/k) * sum(ln(x_i / x_k)) ]
            alpha_hat = 1.0 / ((1.0 / k) * log_sum)
            out[t] = alpha_hat
            
    return out


def compute_point_72_override(
    df: pd.DataFrame,
    W_t: np.ndarray,
    epsilon_t: np.ndarray,
    symbol: str = '',
    **kwargs: Any
) -> pd.Series:
    """
    V5 Rolling Hill's Tail Index Estimator
    """
    engine = kwargs.get("engine")
    cfg = get_cached_point_config_with_engine_fallback("point_72", engine)
    
    target_col = kwargs.get("target_col", cfg.get("target_col", "close"))
    if df is None or df.empty or target_col not in df.columns:
        return pd.Series(name="hill_tail_index", dtype=np.float64)
        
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
        raise ValueError(f"[POINT_72] Shape mismatch: df({n}), W_t({len(w_arr)}), epsilon_t({len(eps_arr)})")
    
    try:
        returns_arr = pd.to_numeric(df[target_col], errors="coerce").pct_change().fillna(0.0).values
        
        returns_arr = np.ascontiguousarray(returns_arr, dtype=np.float64)
        W_t_arr = np.ascontiguousarray(w_arr, dtype=np.float64)
        eps_arr = np.ascontiguousarray(eps_arr, dtype=np.float64)
        
        hill_index_arr = _causal_hill_estimator_kernel(
            y_arr=returns_arr,
            W_t_arr=W_t_arr,
            eps_arr=eps_arr
        )
        
        out_series = pd.Series(hill_index_arr, index=df.index, name="hill_tail_index")
        
        if engine is not None:
            engine_res = engine.apply_override(point_id="72", raw_value=pd.Series(0.0, index=df.index, name="override_value"), override_value=out_series, df=df, symbol=symbol, diagnostics=diagnostics)
            return pd.Series(engine_res, index=df.index, name="hill_tail_index")
            
        return out_series
    except Exception as e:
        logger.error(f"[POINT_72] Override failed: {e}")
        fallback_res = pd.Series(0.0, index=df.index, name="hill_tail_index")
        if engine is not None:
            engine.apply_override(point_id="72", raw_value=pd.Series(0.0, index=df.index, name="override_value"), override_value=fallback_res, df=df, symbol=symbol, error=str(e))
        return fallback_res