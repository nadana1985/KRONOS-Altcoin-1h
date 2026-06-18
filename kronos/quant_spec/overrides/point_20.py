"""
Point 20: Trade-Count Uniform Weighting - Normalized Shannon Count Entropy
(Vectorized & Numba-Compiled Hardened Implementation)
"""

from __future__ import annotations

import logging
from typing import Union, Optional, Any, Dict
import numpy as np
import pandas as pd
from numba import njit

from kronos.quant_spec.bias_override_engine import BiasOverrideEngine
from kronos.quant_spec.override_config_cache import get_cached_point_config_with_engine_fallback

_logger = logging.getLogger("kronos.bias_override.point_20")





@njit(cache=True)
def _rolling_shannon_entropy_numba(V: np.ndarray, lookback: int, n_bins: int) -> np.ndarray:
    """
    Numba-compiled rolling histogram-based Shannon Entropy calculator.
    Guarantees a mathematically sound PMF (simplex constraints) for every window.
    """
    n = len(V)
    out = np.zeros(n, dtype=np.float64)
    if n < 1:
        return out
        
    for t in range(n):
        if t < lookback or lookback < 1:
            out[t] = 0.0
            continue
        window_data = V[t - lookback : t]
        
        # Determine range for localized quantile state bins
        v_min = window_data[0]
        v_max = window_data[0]
        for val in window_data:
            if val < v_min:
                v_min = val
            if val > v_max:
                v_max = val
                
        # Handle zero-variance window
        if v_max == v_min or np.isnan(v_min) or np.isnan(v_max):
            out[t] = 0.0
            continue
            
        counts = np.zeros(n_bins, dtype=np.float64)
        bin_width = (v_max - v_min) / n_bins
        if bin_width <= 0:
            out[t] = 0.0
            continue
            
        for val in window_data:
            if np.isnan(val):
                continue
            bin_idx = int((val - v_min) / bin_width)
            if bin_idx >= n_bins:
                bin_idx = n_bins - 1
            elif bin_idx < 0:
                bin_idx = 0
            counts[bin_idx] += 1.0
            
        total = np.sum(counts)
        if total <= 0:
            out[t] = 0.0
            continue
            
        # PMF normalization: satisfies sum(p) == 1.0
        p = counts / total
        
        entropy = 0.0
        for pi in p:
            if pi > 0.0:
                entropy -= pi * np.log(pi)
                
        max_entropy = np.log(n_bins)
        out[t] = entropy / max_entropy if max_entropy > 0.0 else 0.0
        
    # Backfill warm-up period
    pass  # warm-up handled by initial zeros
        
    return out


def compute_point_20_override(
    df: pd.DataFrame,
    W_t: np.ndarray,
    epsilon_t: np.ndarray,
    symbol: str = '',
    **kwargs: Any
) -> pd.Series:
    engine = kwargs.get("engine")
    cfg = get_cached_point_config_with_engine_fallback("point_20", engine)

    if df is None or not isinstance(df, pd.DataFrame):
        raise ValueError(f"[POINT_20] df must be a valid DataFrame for {symbol}")

    _W = np.asarray(W_t)
    w_arr = np.ascontiguousarray(np.full(len(df), float(_W.item() if _W.ndim == 0 else _W[-1])) if _W.ndim == 0 or len(_W) == 1 else _W.astype(np.float64), dtype=np.float64)

    _eps = np.asarray(epsilon_t)
    eps_arr = np.ascontiguousarray(np.full(len(df), float(_eps.item() if _eps.ndim == 0 else _eps[-1])) if _eps.ndim == 0 or len(_eps) == 1 else _eps.astype(np.float64), dtype=np.float64)

    volume_col = kwargs.get("volume_col", cfg.get("volume_col", "volume"))
    trade_count_col = kwargs.get("trade_count_col", cfg.get("trade_count_col", "count"))

    actual_vol = volume_col if volume_col in df.columns else ("volume" if "volume" in df.columns else None)
    actual_cnt = trade_count_col if trade_count_col in df.columns else ("number_of_trades" if "number_of_trades" in df.columns else None)

    diagnostics = {"status": "applied"}
    diagnostics.update({
        "W_t_tail": float(w_arr[-1]) if len(w_arr) > 0 else None,
        "epsilon_t_tail": float(eps_arr[-1]) if len(eps_arr) > 0 else None,
        "input_target": actual_vol,
        "config_snapshot": dict(cfg)
    })
    
    w_eps = int(kwargs.get("W_eps", cfg.get("W_eps", w_arr[-1] if len(w_arr) > 0 else 100)))
    n_bins = int(kwargs.get("n_bins", cfg.get("n_bins", 10)))
    eps = float(kwargs.get("epsilon", cfg.get("epsilon", 1e-10)))
    
    try:
        if actual_vol is None or actual_cnt is None:
            raise ValueError(f"Missing required columns for Point 20: volume_col={volume_col}, trade_count_col={trade_count_col}")

        # Array Extraction & Alignment
        V_arr   = np.ascontiguousarray(df[actual_vol].values, dtype=np.float64)
        TC_arr  = np.ascontiguousarray(df[actual_cnt].values, dtype=np.float64)
        eps_val = float(eps_arr[-1]) if len(eps_arr) > 0 else eps

        # Pre-process trade sizes (O(N), no rolling — stays in Python layer)
        trade_sizes = V_arr / np.maximum(TC_arr, eps_val)
        trade_sizes = np.nan_to_num(trade_sizes, nan=0.0, posinf=0.0, neginf=0.0)
        trade_sizes = np.ascontiguousarray(trade_sizes, dtype=np.float64)

        # JIT Boundary
        entropy_arr = _rolling_shannon_entropy_numba(trade_sizes, w_eps, n_bins)
        entropy_arr = np.nan_to_num(entropy_arr, nan=0.0, posinf=0.0, neginf=0.0)
        entropy_arr = np.clip(entropy_arr, 0.0, 1.0)

        # Index Repackaging
        result = pd.Series(entropy_arr, index=df.index, name="shannon_entropy")

        if engine is not None:
            engine_res = engine.apply_override(
                point_id="20",
                raw_value=pd.Series(df[actual_vol], index=df.index, name="raw_value"),
                override_value=result,
                df=df,
                symbol=symbol,
                diagnostics=diagnostics
            )
            return pd.Series(engine_res, index=df.index, name="shannon_entropy")

        return pd.Series(result, index=df.index, name="shannon_entropy")
    except Exception as e:
        _logger.error(f"[POINT_20] Normalized Shannon Count Entropy failed for {symbol}: {e}")
        fallback_res = pd.Series(0.0, index=df.index, name="shannon_entropy")
        if engine is not None:
            engine.apply_override(
                point_id="20",
                raw_value=pd.Series(0.0, index=df.index, name="override_value"),
                override_value=fallback_res,
                df=df,
                symbol=symbol,
                error=str(e)
            )
        return fallback_res
