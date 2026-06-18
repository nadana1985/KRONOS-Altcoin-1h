"""
Point 05: Calendar-Time Rigidity Bias - Synthetic Quote Volume-Imbalance Aggregation
(Vectorized Implementation)
"""

from __future__ import annotations

import logging
from typing import Union, Optional, Any, Dict

import numpy as np
import pandas as pd
from numba import njit
from kronos.quant_spec.bias_override_engine import BiasOverrideEngine
from kronos.quant_spec.override_config_cache import get_cached_point_config_with_engine_fallback

_logger = logging.getLogger("kronos.bias_override.point_05")





@njit(cache=True)
def _compute_point_05_kernel(
    Q_arr: np.ndarray,
    W_t: np.ndarray,
    epsilon_t: np.ndarray,
    W_min: int,
    W_max: int,
    target_multiplier: float,
    fallback_window: int,
) -> np.ndarray:
    """
    JIT Kernel for dynamic volume density windows.
    For each bar t, finds the minimal backward window k where
    cumulative Q[t-k:t] >= target_multiplier * median_Q[t-1:t-M].

    Rolling median: causal window of W_t[t] bars ending at t-1.
    Backward accumulation: scan from t-1 backward until cumulative volume >= target.

    Mathematically equivalent to the vectorized approach using
    sliding_window_view + cumsum over reversed windows.
    """
    n = len(Q_arr)
    W_out = np.full(n, fallback_window, dtype=np.int64)

    for t in range(1, n):
        w = int(W_t[t])
        eps = epsilon_t[t]

        if w < 1 or t < 1:
            continue

        # CAUSALITY BARRIER: rolling median of historical Q up to t-1
        m_start = max(0, t - w)
        m_count = t - m_start

        if m_count == 0:
            W_out[t] = fallback_window
            continue

        # Collect valid values for median
        valid_buf = np.zeros(m_count, dtype=np.float64)
        valid_n = 0
        for i in range(m_start, t):
            v = Q_arr[i]
            if not np.isnan(v):
                valid_buf[valid_n] = v
                valid_n += 1

        if valid_n == 0:
            W_out[t] = fallback_window
            continue

        # Manual median of valid_buf[:valid_n]
        tmp = valid_buf[:valid_n].copy()
        tmp.sort()
        mid = valid_n // 2
        if valid_n % 2 == 1:
            median_q = tmp[mid]
        else:
            median_q = (tmp[mid - 1] + tmp[mid]) * 0.5

        target = target_multiplier * median_q
        if target < eps:
            target = eps

        # Backward accumulation: find minimal k such that sum(Q[t-k:t]) >= target
        cumvol = 0.0
        k_found = W_max
        for k in range(1, W_max + 1):
            idx = t - k
            if idx < 0:
                break
            v = Q_arr[idx]
            if not np.isnan(v):
                cumvol += v
            if cumvol >= target:
                k_found = k
                break

        w_raw = k_found
        if w_raw < W_min:
            w_raw = W_min
        if w_raw > W_max:
            w_raw = W_max
        W_out[t] = w_raw

    W_out[0] = fallback_window
    return W_out


def compute_point_05_override(
    df: pd.DataFrame,
    W_t: np.ndarray,
    epsilon_t: np.ndarray,
    symbol: str = '',
    **kwargs: Any
) -> pd.Series:
    engine = kwargs.get("engine")
    cfg = get_cached_point_config_with_engine_fallback("point_05", engine)

    if df is None or not isinstance(df, pd.DataFrame):
        raise ValueError(f"[POINT_05] df must be a valid DataFrame for {symbol}")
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

    vol_col = kwargs.get("volume_col", cfg.get("volume_col", "volume"))
    w_min_val = int(kwargs.get("W_min", cfg.get("W_min", 5)))
    w_max_val = int(kwargs.get("W_max", cfg.get("W_max", 500)))
    mult_val = float(kwargs.get("target_multiplier", cfg.get("target_multiplier", 1.0)))
    fb_window = int(cfg.get("fallback_window", 50))
    W_base_val = int(kwargs.get("W_base", w_arr[-1] if len(w_arr) > 0 else 50))

    try:
        col_to_use = vol_col if vol_col in df.columns else 'volume'
        if col_to_use not in df.columns:
            raise ValueError(f"Volume column '{col_to_use}' missing from DataFrame.")

        # Array Extraction & Alignment
        Q_arr = np.ascontiguousarray(df[col_to_use].values, dtype=np.float64)

        # JIT Boundary
        result_arr = _compute_point_05_kernel(
            Q_arr, w_arr, eps_arr,
            W_min=w_min_val, W_max=w_max_val,
            target_multiplier=mult_val,
            fallback_window=fb_window
        )

        # Index Repackaging
        result_series = pd.Series(result_arr, index=df.index, name="dynamic_window")

        if engine is not None:
            engine_res = engine.apply_override(
                point_id="05",
                raw_value=pd.Series(float(W_base_val), index=df.index, name="raw_value"),
                override_value=result_series,
                df=df,
                symbol=symbol,
                diagnostics=diagnostics
            )
            return pd.Series(engine_res, index=df.index, name="dynamic_window")

        return result_series
        
    except Exception as e:
        _logger.error(f"[POINT_05] Synthetic Volume Aggregation failed for {symbol}: {e}")
        fallback_val = pd.Series(w_max_val, index=df.index, name="dynamic_window")
        if engine is not None:
            engine.apply_override(
                point_id="05",
                raw_value=pd.Series(float(W_base_val), index=df.index, name="raw_value"),
                override_value=fallback_val,
                df=df,
                symbol=symbol,
                error=str(e)
            )
        return fallback_val
