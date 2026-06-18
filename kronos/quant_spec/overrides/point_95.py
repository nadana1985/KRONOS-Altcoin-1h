"""
KRONOS V5 SOVEREIGN ARCHITECTURE — Bias Override Point 95: "Structural Slippage Decay Modeler"
"""

from __future__ import annotations

import logging
from typing import Any, Union, Optional

import numpy as np
import pandas as pd
from numba import njit
from kronos.quant_spec.override_config_cache import get_cached_point_config_with_engine_fallback

logger = logging.getLogger("kronos.bias_override.point_95")

@njit(cache=True)
def _compute_slippage_decay_kernel(metrics: np.ndarray, W_t: np.ndarray, epsilon_t: np.ndarray) -> np.ndarray:
    """
    JIT Kernel for Structural Slippage Decay Modeler.
    """
    n = len(metrics)
    decay_factors = np.zeros(n, dtype=np.float64)
    
    for t in range(1, n):
        window_len = int(W_t[t])
        
        if window_len < 2 or t < 2:
            decay_factors[t] = 0.0
            continue
            
        start_idx = max(0, t - window_len)
        hist_metrics = metrics[start_idx:t]
        num_points = len(hist_metrics)
        
        half_life = epsilon_t[t]
        
        if half_life <= 0.0:
            decay_factors[t] = 0.0
            continue
            
        decay_constant = np.log(2.0) / half_life
        
        weighted_sum = 0.0
        weight_sum = 0.0
        
        for i in range(num_points):
            k = num_points - i
            weight = np.exp(-decay_constant * k)
            weighted_sum += hist_metrics[i] * weight
            weight_sum += weight
            
        if weight_sum > 0.0:
            decay_factors[t] = weighted_sum / weight_sum
        else:
            decay_factors[t] = 0.0
            
    return decay_factors

def compute_point_95_override(
    df: pd.DataFrame,
    W_t: np.ndarray,
    epsilon_t: np.ndarray,
    symbol: str = '',
    **kwargs: Any
) -> pd.Series:
    """
    V5 Structural Slippage Decay Modeler Adapter.
    """
    engine = kwargs.get("engine")
    cfg = get_cached_point_config_with_engine_fallback("point_95", engine)
    
    metric_col = kwargs.get("metric_col", cfg.get("metric_col", "close"))
    if df is None or df.empty or metric_col not in df.columns:
        return pd.Series(name="slippage_decay_factor", dtype=np.float64)
        
    n = len(df)

    _W = np.asarray(W_t, dtype=np.float64)
    if _W.ndim == 0 or len(_W) == 1:
        w_arr = np.full(n, float(_W.item() if _W.ndim == 0 else _W[0]))
    elif len(_W) != n:
        w_arr = np.full(n, float(_W[-1]) if len(_W) > 0 else float(cfg.get("default_lookback", 20.0)))
    else:
        w_arr = _W

    _eps = np.asarray(epsilon_t, dtype=np.float64)
    if _eps.ndim == 0 or len(_eps) == 1:
        eps_arr = np.full(n, float(_eps.item() if _eps.ndim == 0 else _eps[0]))
    elif len(_eps) != n:
        eps_arr = np.full(n, float(_eps[-1]) if len(_eps) > 0 else float(cfg.get("default_epsilon", 0.1)))
    else:
        eps_arr = _eps

    diagnostics = {"status": "applied"}
    diagnostics.update({
        "W_t_tail": float(w_arr[-1]) if n > 0 else None,
        "epsilon_t_tail": float(eps_arr[-1]) if n > 0 else None,
        "input_target": metric_col,
        "config_snapshot": dict(cfg)
    })
        
    try:
        metrics_arr = pd.to_numeric(df[metric_col], errors="coerce").fillna(0.0).values
        metrics_arr = np.ascontiguousarray(metrics_arr, dtype=np.float64)
        W_t_arr = np.ascontiguousarray(w_arr, dtype=np.float64)
        epsilon_t_arr = np.ascontiguousarray(eps_arr, dtype=np.float64)
        
        decay_arr = _compute_slippage_decay_kernel(metrics_arr, W_t_arr, epsilon_t_arr)
        result_series = pd.Series(decay_arr, index=df.index, name="slippage_decay_factor", dtype=np.float64)
        
        if engine is not None:
            engine_res = engine.apply_override(
                point_id="95",
                raw_value=pd.Series(0.0, index=df.index, dtype=np.float64),
                override_value=result_series,
                df=df,
                symbol=symbol,
                diagnostics=diagnostics
            )
            return pd.Series(engine_res, index=df.index, name="slippage_decay_factor", dtype=np.float64)
            
        return result_series
    except Exception as e:
        logger.error(f"[POINT_95] Override failed: {e}")
        fallback_res = pd.Series(0.0, index=df.index, name="slippage_decay_factor", dtype=np.float64)
        if engine is not None:
            engine.apply_override(
                point_id="95",
                raw_value=pd.Series(0.0, index=df.index, dtype=np.float64),
                override_value=fallback_res,
                df=df,
                symbol=symbol,
                error=str(e)
            )
        return fallback_res
