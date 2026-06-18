"""
KRONOS V1-ALT — Bias Override Point 01
Dynamic Quantile Veto (Vectorized Implementation)

This module implements the Point 01 bias override. It supports both the vectorized
lookback veto on slot_15 series, and the legacy scalar-return proxy override pattern.
"""

from __future__ import annotations

import logging
from typing import Union, Optional, Dict, Any

import numpy as np
import pandas as pd
from numba import njit
from kronos.quant_spec.bias_override_engine import BiasOverrideEngine
from kronos.quant_spec.override_config_cache import get_cached_point_config_with_engine_fallback

logger = logging.getLogger("kronos.overrides.point_01")


@njit(cache=True)
def _compute_point_01_kernel(
    arr: np.ndarray,
    W_t: np.ndarray,
    epsilon_t: np.ndarray,
    vectorized_quantile: float
) -> np.ndarray:
    """
    JIT Kernel for computing a boolean veto mask based on a rolling empirical quantile.
    """
    n = len(arr)
    veto_mask = np.ones(n, dtype=np.bool_)
    
    for t in range(1, n):
        w = int(W_t[t])
        
        # CAUSALITY BARRIER: Only use historical data strictly up to t-1
        if w < 2 or t < w:
            continue
            
        start_idx = t - w
        window = arr[start_idx:t]
        
        # Manual nanquantile calculation
        valid_count = 0
        for i in range(w):
            if not np.isnan(window[i]):
                valid_count += 1
                
        if valid_count == 0:
            veto_mask[t] = True
            continue
            
        valid_vals = np.zeros(valid_count, dtype=np.float64)
        idx = 0
        for i in range(w):
            if not np.isnan(window[i]):
                valid_vals[idx] = window[i]
                idx += 1
                
        valid_vals.sort()
        
        pos = (valid_count - 1) * vectorized_quantile
        lower_idx = int(np.floor(pos))
        upper_idx = int(np.ceil(pos))
        fraction = pos - lower_idx
        
        if lower_idx == upper_idx:
            q = valid_vals[lower_idx]
        else:
            q = valid_vals[lower_idx] + (valid_vals[upper_idx] - valid_vals[lower_idx]) * fraction
            
        if np.isnan(q) or arr[t] < q:
            veto_mask[t] = True
        else:
            veto_mask[t] = False
            
    return veto_mask


def compute_point_01_override(
    df: pd.DataFrame,
    W_t: np.ndarray,
    epsilon_t: np.ndarray,
    symbol: str = '',
    **kwargs: Any
) -> pd.Series:
    """
    Unified entry point routing to vectorized series veto.
    V5 Contract: STRICT Series Return, Numba JIT Isolation.
    """
    engine = kwargs.get("engine")
    cfg = get_cached_point_config_with_engine_fallback("point_01", engine)
    
    if df is None or not isinstance(df, pd.DataFrame):
        raise ValueError(f"[POINT_01] df must be a valid DataFrame for {symbol}")
        
    slot_15_data = kwargs.get("slot_15")
    if slot_15_data is None and "slot_15" in df.columns:
        slot_15_data = df[kwargs.get('slot_15_col', cfg.get('slot_15_col', 'slot_15'))]
        
    if slot_15_data is None:
        raise ValueError("Missing 'slot_15' data for Point 01 calculation.")
        
    _W = np.asarray(W_t)
    w_arr = np.ascontiguousarray(np.full(len(df), float(_W.item() if _W.ndim == 0 else _W[-1])) if _W.ndim == 0 or len(_W) == 1 else _W.astype(np.float64), dtype=np.float64)
    
    _eps = np.asarray(epsilon_t)
    eps_arr = np.ascontiguousarray(np.full(len(df), float(_eps.item() if _eps.ndim == 0 else _eps[-1])) if _eps.ndim == 0 or len(_eps) == 1 else _eps.astype(np.float64), dtype=np.float64)
    
    vectorized_quantile = float(cfg.get("vectorized_quantile", 0.95))
    
    try:
        # Array Extraction & Alignment
        slot_15_arr = np.ascontiguousarray(slot_15_data.values if isinstance(slot_15_data, pd.Series) else slot_15_data, dtype=np.float64)
        
        # JIT Boundary
        result_mask = _compute_point_01_kernel(
            slot_15_arr, 
            w_arr, 
            eps_arr, 
            vectorized_quantile
        )
        
        # Index Repackaging
        result_series = pd.Series(result_mask, index=df.index, name="veto_mask")
        
        diagnostics = {"status": "applied"}
        diagnostics.update({
            "W_t_tail": float(w_arr[-1]) if len(w_arr) > 0 else None,
            "epsilon_t_tail": float(eps_arr[-1]) if len(eps_arr) > 0 else None,
            "input_target": kwargs.get("target_column", kwargs.get("history_proxy", kwargs.get("target_cols", "unknown"))),
            "config_snapshot": dict(cfg)
        })
        
        if engine is not None:
            engine_res = engine.apply_override(
                point_id="01",
                raw_value=pd.Series(slot_15_data, index=df.index, name="raw_value"),
                override_value=result_series,
                df=df,
                symbol=symbol,
                diagnostics=diagnostics
            )
            return pd.Series(engine_res, index=df.index, name="veto_mask")
            
        return result_series
        
    except Exception as e:
        logger.error(f"[POINT_01] Override failed: {e}")
        fallback_val = pd.Series(0.0, index=df.index, name="veto_mask")
        if engine is not None:
            engine.apply_override(
                point_id="01",
                raw_value=pd.Series(slot_15_data, index=df.index, name="raw_value"),
                override_value=fallback_val,
                df=df,
                symbol=symbol,
                error=str(e)
            )
        return fallback_val

