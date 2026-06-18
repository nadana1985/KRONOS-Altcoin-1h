"""
KRONOS V5 SOVEREIGN ARCHITECTURE — Bias Override Point 94: "Adaptive Fractional Kelly Sizing Engine"
"""

from __future__ import annotations

import logging
from typing import Any, Union

import numpy as np
import pandas as pd
from numba import njit
from kronos.quant_spec.override_config_cache import get_cached_point_config_with_engine_fallback

logger = logging.getLogger("kronos.bias_override.point_94")

@njit(cache=True)
def _compute_fractional_kelly_kernel(returns: np.ndarray, W_t: np.ndarray, epsilon_t: np.ndarray) -> np.ndarray:
    """
    JIT Kernel for Adaptive Fractional Kelly Sizing Engine.
    """
    n = len(returns)
    kelly_sizes = np.zeros(n, dtype=np.float64)
    
    for t in range(1, n):
        window_len = int(W_t[t])
        
        if window_len < 2 or t < 2:
            kelly_sizes[t] = 0.0
            continue
            
        start_idx = max(0, t - window_len)
        hist_returns = returns[start_idx:t]
        
        wins = hist_returns[hist_returns > 0.0]
        losses = hist_returns[hist_returns <= 0.0]
        
        num_wins = len(wins)
        num_losses = len(losses)
        total_trades = num_wins + num_losses
        
        if total_trades == 0 or num_wins == 0 or num_losses == 0:
            kelly_sizes[t] = 0.0
            continue
            
        p = num_wins / total_trades
        q = 1.0 - p
        
        avg_win = np.mean(wins)
        avg_loss = np.abs(np.mean(losses))
        
        if avg_loss == 0.0:
            kelly_sizes[t] = 0.0
            continue
            
        b = avg_win / avg_loss
        
        kelly_f = (p * b - q) / b
        fraction_modifier = epsilon_t[t]
        
        final_size = max(0.0, kelly_f * fraction_modifier)
        kelly_sizes[t] = final_size
        
    return kelly_sizes

def compute_point_94_override(
    df: pd.DataFrame,
    W_t: np.ndarray,
    epsilon_t: np.ndarray,
    symbol: str = '',
    **kwargs: Any
) -> pd.Series:
    """
    V5 Adaptive Fractional Kelly Sizing Engine Adapter.
    """
    engine = kwargs.get("engine")
    cfg = get_cached_point_config_with_engine_fallback("point_94", engine)
    
    strategy_ret_col = kwargs.get("strategy_ret_col", cfg.get("strategy_ret_col", "strategy_ret"))
    if df is None or df.empty or strategy_ret_col not in df.columns:
        return pd.Series(name="fractional_kelly_size", dtype=np.float64)
        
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
        eps_arr = np.full(n, float(_eps[-1]) if len(_eps) > 0 else float(cfg.get("default_epsilon", 0.05)))
    else:
        eps_arr = _eps

    diagnostics = {"status": "applied"}
    diagnostics.update({
        "W_t_tail": float(w_arr[-1]) if n > 0 else None,
        "epsilon_t_tail": float(eps_arr[-1]) if n > 0 else None,
        "input_target": strategy_ret_col,
        "config_snapshot": dict(cfg)
    })
        
    try:
        returns_arr = pd.to_numeric(df[strategy_ret_col], errors="coerce").fillna(0.0).values
        returns_arr = np.ascontiguousarray(returns_arr, dtype=np.float64)
        W_t_arr = np.ascontiguousarray(w_arr, dtype=np.float64)
        epsilon_t_arr = np.ascontiguousarray(eps_arr, dtype=np.float64)
        
        kelly_arr = _compute_fractional_kelly_kernel(returns_arr, W_t_arr, epsilon_t_arr)
        result_series = pd.Series(kelly_arr, index=df.index, name="fractional_kelly_size", dtype=np.float64)
        
        if engine is not None:
            engine_res = engine.apply_override(
                point_id="94",
                raw_value=pd.Series(0.0, index=df.index, dtype=np.float64),
                override_value=result_series,
                df=df,
                symbol=symbol,
                diagnostics=diagnostics
            )
            return pd.Series(engine_res, index=df.index, name="fractional_kelly_size", dtype=np.float64)
            
        return result_series
    except Exception as e:
        logger.error(f"[POINT_94] Override failed: {e}")
        fallback_res = pd.Series(0.0, index=df.index, name="fractional_kelly_size", dtype=np.float64)
        if engine is not None:
            engine.apply_override(
                point_id="94",
                raw_value=pd.Series(0.0, index=df.index, dtype=np.float64),
                override_value=fallback_res,
                df=df,
                symbol=symbol,
                error=str(e)
            )
        return fallback_res
