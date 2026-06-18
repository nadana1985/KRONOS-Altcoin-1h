"""
KRONOS V5 SOVEREIGN ARCHITECTURE — Bias Override Point 64: "Rolling VaR & Expected Shortfall"

Realigned to V5 standards:
- Parameter-free dynamic drivers (W_t, epsilon_t arrays)
- JIT Kernel Localization (@numba.njit) for VaR and ES computations
- Causal (t-1) slicing strictly observed
- Time-series return aligned to df.index as a DataFrame
"""

from __future__ import annotations

import logging
import math
from typing import Any, Union

import numpy as np
import pandas as pd
from numba import njit
from kronos.quant_spec.override_config_cache import get_cached_point_config_with_engine_fallback

logger = logging.getLogger("kronos.bias_override.point_64")


@njit(cache=True)
def _causal_var_es_kernel(
    returns_arr: np.ndarray,
    W_t_arr: np.ndarray,
    eps_arr: np.ndarray
) -> np.ndarray:
    """
    JIT-optimized causal rolling Value at Risk (VaR) and Expected Shortfall (ES).
    Returns an Nx2 array where col 0 is VaR and col 1 is ES.
    """
    n = len(returns_arr)
    out = np.zeros((n, 2), dtype=np.float64)
    
    for t in range(n):
        lookback = int(W_t_arr[t])
        alpha = eps_arr[t]
        
        # Structural Boundary: warm-up period zeroes
        if lookback <= 0 or t < lookback:
            out[t, 0] = 0.0
            out[t, 1] = 0.0
            continue
            
        # Causality barrier: historical slice from [t-lookback : t-1] inclusive
        slice_t = returns_arr[t - lookback : t]
        
        # Define losses as positive values
        losses = -slice_t
        
        # Sort ascending
        sorted_losses = np.sort(losses)
        
        # The index for VaR at confidence alpha (e.g. 0.95 or 0.99)
        idx = int(math.floor(alpha * lookback))
        if idx >= lookback:
            idx = lookback - 1
        if idx < 0:
            idx = 0
            
        var_limit = sorted_losses[idx]
        
        # Expected Shortfall (Conditional VaR): Average of losses >= VaR
        es_sum = 0.0
        es_count = 0
        for i in range(idx, lookback):
            es_sum += sorted_losses[i]
            es_count += 1
            
        if es_count > 0:
            es = es_sum / es_count
        else:
            es = var_limit
            
        out[t, 0] = var_limit
        out[t, 1] = es
        
    return out


def compute_point_64_override(
    df: pd.DataFrame,
    W_t: np.ndarray,
    epsilon_t: np.ndarray,
    symbol: str = '',
    **kwargs: Any
) -> pd.DataFrame:
    """
    V5 Rolling VaR and Expected Shortfall
    """
    engine = kwargs.get("engine")
    cfg = get_cached_point_config_with_engine_fallback("point_64", engine)
    
    if df is None or df.empty or "close" not in df.columns:
        return pd.DataFrame(columns=["var_limit", "expected_shortfall"], dtype=np.float64)
        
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
        raise ValueError(f"[POINT_64] Shape mismatch: df({n}), W_t({len(w_arr)}), epsilon_t({len(eps_arr)})")
    
    try:
        returns_arr = pd.to_numeric(df[kwargs.get('close_col', cfg.get('close_col', 'close'))], errors="coerce").pct_change().fillna(0.0).values
        
        returns_arr = np.ascontiguousarray(returns_arr, dtype=np.float64)
        W_t_arr = np.ascontiguousarray(w_arr, dtype=np.float64)
        eps_arr = np.ascontiguousarray(eps_arr, dtype=np.float64)
        
        risk_arr = _causal_var_es_kernel(
            returns_arr=returns_arr,
            W_t_arr=W_t_arr,
            eps_arr=eps_arr
        )
        
        result_df = pd.DataFrame(
            risk_arr,
            index=df.index,
            columns=["var_limit", "expected_shortfall"]
        )
        
        if engine is not None:
            engine_var = engine.apply_override(point_id="64_var", raw_value=pd.Series(0.0, index=df.index, name="override_value"), override_value=result_df[kwargs.get('var_limit_col', cfg.get('var_limit_col', 'var_limit'))], df=df, symbol=symbol, diagnostics=diagnostics)
            engine_es = engine.apply_override(point_id="64_es", raw_value=pd.Series(0.0, index=df.index, name="override_value"), override_value=result_df[kwargs.get('expected_shortfall_col', cfg.get('expected_shortfall_col', 'expected_shortfall'))], df=df, symbol=symbol, diagnostics=diagnostics)
            return pd.DataFrame({
                "var_limit": pd.Series(engine_var, index=df.index, name="override_value"),
                "expected_shortfall": pd.Series(engine_es, index=df.index, name="override_value")
            })
            
        return result_df
    except Exception as e:
        logger.error(f"[POINT_64] Override failed: {e}")
        fallback_df = pd.DataFrame({
            "var_limit": pd.Series(0.0, index=df.index, name="override_value"),
            "expected_shortfall": pd.Series(0.0, index=df.index, name="override_value")
        })
        if engine is not None:
            engine.apply_override(point_id="64", raw_value=pd.Series(0.0, index=df.index, name="override_value"), override_value=fallback_df, df=df, symbol=symbol, error=str(e))
        return fallback_df