"""
Point 14: Hardcoded Denominator Epsilon Guards - Numerical Standard Deviation Precision Scale
(Vectorized Implementation)

Replaces rigid static epsilon constants with dynamically scaled precision guards.
Prevents low-nominal assets from encountering scale distortion while guaranteeing 
mathematical division safety natively.
"""

from __future__ import annotations

import logging
from typing import Union, Optional, Any, Dict

import numpy as np
import pandas as pd
from numba import njit
from kronos.quant_spec.bias_override_engine import BiasOverrideEngine
from kronos.quant_spec.override_config_cache import get_cached_point_config_with_engine_fallback

_logger = logging.getLogger("kronos.bias_override.point_14")





@njit(cache=True)
def _compute_point_14_kernel(
    X: np.ndarray,
    W_t: np.ndarray,
    epsilon_t: np.ndarray,
    scale_factor: float,
    min_floor: float,
) -> np.ndarray:
    """
    JIT Kernel: per-bar dynamic precision epsilon via causal Welford std.

    For each bar t:
      1. Window = X[max(0, t-W_t[t]) : t]  (strictly causal, up to t-1).
      2. sigma_t = Welford std(ddof=1) over that window.
      3. epsilon[t] = max(sigma_t * scale_factor, min_floor).

    Equivalent to: sigma_raw = sliding_window_view.std(ddof=1); sigma_t = shift(1);
    epsilon_t = max(sigma_t * scale, floor).
    The shift-1 causality is enforced by the loop boundary: range(start, t) excludes bar t.
    """
    n = len(X)
    out = np.empty(n, dtype=np.float64)

    # Global safe_std for bar-0 fallback (matches original np.std(X_arr))
    g_mean = 0.0
    for i in range(n):
        g_mean += X[i]
    g_mean /= n if n > 0 else 1.0
    g_m2 = 0.0
    for i in range(n):
        d = X[i] - g_mean
        g_m2 += d * d
    safe_std = (g_m2 / (n - 1)) ** 0.5 if n > 1 else 0.0

    # Bar 0: no causal history → use global safe_std
    out[0] = max(safe_std * scale_factor, min_floor)

    for t in range(1, n):
        w = int(W_t[t])
        if w < 2:
            w = 2
        start = max(0, t - w)
        count = t - start  # bars in [start, t-1] — strictly causal

        if count < 2:
            out[t] = max(safe_std * scale_factor, min_floor)
            continue

        # Welford mean + M2 for ddof=1 std
        mean = 0.0
        m2   = 0.0
        c    = 0
        for i in range(start, t):  # [start, t-1]
            c += 1
            delta  = X[i] - mean
            mean  += delta / c
            delta2 = X[i] - mean
            m2    += delta * delta2

        sigma = (m2 / (c - 1)) ** 0.5 if c > 1 else safe_std
        out[t] = max(sigma * scale_factor, min_floor)

    return out


def compute_point_14_override(
    df: pd.DataFrame,
    W_t: np.ndarray,
    epsilon_t: np.ndarray,
    symbol: str = '',
    **kwargs: Any
) -> pd.Series:
    engine = kwargs.get("engine")
    cfg = get_cached_point_config_with_engine_fallback("point_14", engine)

    if df is None or not isinstance(df, pd.DataFrame):
        raise ValueError(f"[POINT_14] df must be a valid DataFrame for {symbol}")

    _W = np.asarray(W_t)
    w_arr = np.ascontiguousarray(np.full(len(df), float(_W.item() if _W.ndim == 0 else _W[-1])) if _W.ndim == 0 or len(_W) == 1 else _W.astype(np.float64), dtype=np.float64)

    _eps = np.asarray(epsilon_t)
    eps_arr = np.ascontiguousarray(np.full(len(df), float(_eps.item() if _eps.ndim == 0 else _eps[-1])) if _eps.ndim == 0 or len(_eps) == 1 else _eps.astype(np.float64), dtype=np.float64)

    diagnostics = {"status": "applied"}
    diagnostics.update({
        "W_t_tail": float(w_arr[-1]) if len(w_arr) > 0 else None,
        "epsilon_t_tail": float(eps_arr[-1]) if len(eps_arr) > 0 else None,
        "input_target": kwargs.get("target_column", cfg.get("target_column", "volume")),
        "config_snapshot": dict(cfg)
    })

    scale_val = float(kwargs.get("scale_factor",       cfg.get("scale_factor",       1e-4)))
    min_floor  = float(kwargs.get("absolute_min_floor", cfg.get("absolute_min_floor", 1e-8)))

    try:
        target_column = kwargs.get("target_column", cfg.get("target_column"))
        if target_column is None or target_column not in df.columns:
            target_column = "volume" if "volume" in df.columns else "close" if "close" in df.columns else df.columns[0]
            
        # Array Extraction & Alignment
        X_arr = np.ascontiguousarray(df[target_column].values, dtype=np.float64)

        # JIT Boundary
        result_arr = _compute_point_14_kernel(X_arr, w_arr, eps_arr, scale_val, min_floor)

        # Index Repackaging
        result = pd.Series(result_arr, index=df.index, name="dynamic_epsilon")

        if engine is not None:
            engine_res = engine.apply_override(
                point_id="14",
                raw_value=pd.Series(df[target_column], index=df.index, name="raw_value"),
                override_value=result,
                df=df,
                symbol=symbol,
                diagnostics=diagnostics
            )
            return pd.Series(engine_res, index=df.index, name="dynamic_epsilon")

        return pd.Series(result, index=df.index, name="dynamic_epsilon")
        
    except Exception as e:
        _logger.error(f"[POINT_14] Dynamic epsilon calculation failed for {symbol}: {e}")
        fallback_res = pd.Series(min_floor, index=df.index, name="dynamic_epsilon")
        if engine is not None:
            engine.apply_override(
                point_id="14",
                raw_value=pd.Series(min_floor, index=df.index, name="override_value"),
                override_value=fallback_res,
                df=df,
                symbol=symbol,
                error=str(e)
            )
        return fallback_res