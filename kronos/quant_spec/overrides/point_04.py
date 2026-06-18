"""
Point 04: Manual Linear Multiplier Bias - Strict Rolling Percentile Rank Transform
(Vectorized Implementation)

Eliminates arbitrary manual linear multipliers. Maps feature signals into a dynamic
non-parametric percentile space bound in [0.0, 1.0], using a strict causality barrier.
"""

from __future__ import annotations

import logging
from typing import Union, Optional, Any, Dict

import numpy as np
import pandas as pd
from numba import njit
from kronos.quant_spec.bias_override_engine import BiasOverrideEngine
from kronos.quant_spec.override_config_cache import get_cached_point_config_with_engine_fallback

_logger = logging.getLogger("kronos.bias_override.point_04")





@njit(cache=True)
def _compute_point_04_kernel(
    arr: np.ndarray,
    W_t: np.ndarray,
    warmup_rank: float,
) -> np.ndarray:
    """
    JIT Kernel: strictly causal rolling empirical percentile rank.
    For each bar t, rank = (#historical values <= arr[t]) / valid_count.
    Mathematically equivalent to the vectorized sliding_window_view approach.
    """
    n = len(arr)
    R = np.full(n, warmup_rank, dtype=np.float64)

    for t in range(1, n):
        w = int(W_t[t])

        # CAUSALITY BARRIER: Only use historical data strictly up to t-1
        if w < 2 or t < w:
            continue

        x_t = arr[t]
        if np.isnan(x_t):
            R[t] = warmup_rank
            continue

        start_idx = t - w
        valid_count = 0
        rank_sum = 0

        for i in range(start_idx, t):
            v = arr[i]
            if not np.isnan(v):
                valid_count += 1
                if v <= x_t:
                    rank_sum += 1

        if valid_count == 0:
            R[t] = warmup_rank
        else:
            R[t] = rank_sum / valid_count

    # Clip to [0, 1]
    for i in range(n):
        if R[i] < 0.0:
            R[i] = 0.0
        elif R[i] > 1.0:
            R[i] = 1.0

    return R


def compute_point_04_override(
    df: pd.DataFrame,
    W_t: np.ndarray,
    epsilon_t: np.ndarray,
    symbol: str = '',
    **kwargs: Any
) -> pd.Series:
    engine = kwargs.get("engine")
    cfg = get_cached_point_config_with_engine_fallback("point_04", engine)
    
    if df is None or not isinstance(df, pd.DataFrame):
        raise ValueError(f"[POINT_04] df must be a valid DataFrame for {symbol}")
    _W = np.asarray(W_t)
    w_arr = np.ascontiguousarray(np.full(len(df), float(_W.item() if _W.ndim == 0 else _W[-1])) if _W.ndim == 0 or len(_W) == 1 else _W.astype(np.float64), dtype=np.float64)

    _eps = np.asarray(epsilon_t)
    eps_arr = np.ascontiguousarray(np.full(len(df), float(_eps.item() if _eps.ndim == 0 else _eps[-1])) if _eps.ndim == 0 or len(_eps) == 1 else _eps.astype(np.float64), dtype=np.float64)

    diagnostics = {"status": "applied"}
    diagnostics.update({
        "W_t_tail": float(w_arr[-1]) if len(w_arr) > 0 else None,
        "epsilon_t_tail": float(eps_arr[-1]) if len(eps_arr) > 0 else None,
        "input_target": kwargs.get("target_column", kwargs.get("history_proxy", kwargs.get("target_cols", "unknown"))),
        "config_snapshot": dict(cfg)
    })
    warmup_rank = float(cfg.get("warmup_rank", 0.5))

    try:
        signal = kwargs.get("history_proxy", kwargs.get("signal"))
        if signal is None:
            target_column = kwargs.get("target_column")
            price_col = kwargs.get("price_col", cfg.get("price_col", "close"))
            if target_column is not None and target_column in df.columns:
                signal = df[target_column]
            elif price_col in df.columns:
                signal = df[price_col]
            else:
                signal = df.iloc[:, 0]

        # Array Extraction & Alignment
        signal_arr = np.ascontiguousarray(signal.values if isinstance(signal, pd.Series) else signal, dtype=np.float64)

        # JIT Boundary
        result = _compute_point_04_kernel(signal_arr, w_arr, warmup_rank)

        # Index Repackaging
        result_series = pd.Series(result, index=df.index, name="rank_transform")

        if engine is not None:
            engine_res = engine.apply_override(
                point_id="04",
                raw_value=pd.Series(signal, index=df.index, name="raw_value"),
                override_value=result_series,
                df=df,
                symbol=symbol,
                diagnostics=diagnostics
            )
            return pd.Series(engine_res, index=df.index, name="rank_transform")

        return result_series
        
    except Exception as e:
        _logger.error(f"[POINT_04] Rolling Rank Transform failed for {symbol}: {e}")
        fallback_val = pd.Series(warmup_rank, index=df.index, name="rank_transform")
        if engine is not None:
            engine.apply_override(
                point_id="04",
                raw_value=pd.Series(signal if 'signal' in locals() else df.iloc[:, 0], index=df.index, name="raw_value"),
                override_value=fallback_val,
                df=df,
                symbol=symbol,
                error=str(e)
            )
        return fallback_val