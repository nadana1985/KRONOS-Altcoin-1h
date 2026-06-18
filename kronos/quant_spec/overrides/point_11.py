"""
Point 11: Arbitrary EWM Smoothing Span Bias - Volume-Synchronized Exponential Smoothing (VSES)
(Numba Optimized Implementation)
"""

from __future__ import annotations

import logging
from typing import Union, Optional, Any, Dict

import numpy as np
import pandas as pd
from numba import njit

from kronos.quant_spec.bias_override_engine import BiasOverrideEngine
from kronos.quant_spec.override_config_cache import get_cached_point_config_with_engine_fallback

_logger = logging.getLogger("kronos.bias_override.point_11")





@njit(cache=True)
def _compute_point_11_kernel(
    X: np.ndarray,
    Q: np.ndarray,
    W_t: np.ndarray,
    epsilon_t: np.ndarray,
    alpha_base: float,
) -> np.ndarray:
    """
    JIT Kernel: Volume-Synchronized Exponential Smoothing (VSES) in one pass.

    For each bar t:
      Pass A (alpha computation):
        rolling_mean_Q[t] = mean(Q[t-W:t-1])  (causal, equivalent to padded slide + shift)
        alpha_t = clip(alpha_base * Q[t] / max(rolling_mean_Q[t], epsilon_t[t]), 0, 1)
      Pass B (recursive EWM):
        S[t] = alpha_t * X[t] + (1 - alpha_t) * S[t-1]

    Mathematically identical to:
      compute_volume_synchronized_exponential_smoothing -> _compute_vses_recursive
    Both passes are merged for cache efficiency.
    """
    n = len(X)
    S = np.empty(n, dtype=np.float64)
    if n == 0:
        return S

    # Bar 0 initialisation
    S[0] = 0.0 if (X[0] != X[0]) else X[0]  # NaN check via x != x

    for t in range(1, n):
        eps = epsilon_t[t]
        w   = int(W_t[t])
        if w < 1:
            w = 1
        start = max(0, t - w)
        count = t - start  # bars [start, t-1], strictly causal

        # Causal rolling mean of Q (replaces padded sliding_window_view + shift)
        q_sum = 0.0
        for i in range(start, t):
            q_sum += Q[i]
        rolling_mean_q = q_sum / count if count > 0 else eps
        if rolling_mean_q < eps:
            rolling_mean_q = eps

        # alpha_t = clip(alpha_base * Q[t] / rolling_mean_Q, 0, 1)
        alpha_t = alpha_base * Q[t] / rolling_mean_q
        if alpha_t < 0.0:
            alpha_t = 0.0
        if alpha_t > 1.0:
            alpha_t = 1.0

        # Recursive EWM (NaN passthrough)
        x_val = X[t]
        if x_val != x_val:  # NaN check
            S[t] = S[t - 1]
        else:
            S[t] = alpha_t * x_val + (1.0 - alpha_t) * S[t - 1]

    return S


def compute_point_11_override(
    df: pd.DataFrame,
    W_t: np.ndarray,
    epsilon_t: np.ndarray,
    symbol: str = '',
    **kwargs: Any
) -> pd.Series:
    engine = kwargs.get("engine")
    cfg = get_cached_point_config_with_engine_fallback("point_11", engine)
    
    if df is None or not isinstance(df, pd.DataFrame):
        raise ValueError(f"[POINT_11] df must be a valid DataFrame for {symbol}")
        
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

    a_base  = float(kwargs.get("alpha_base", kwargs.get("raw_alpha", cfg.get("alpha_base", 0.5))))
    t_col   = kwargs.get("target_column")
    vol_col = kwargs.get("volume_col", cfg.get("volume_col", "volume"))
    eps_val = float(cfg.get("epsilon", float(eps_arr[-1]) if len(eps_arr) > 0 else 1e-8))
    
    try:
        if t_col is None or t_col not in df.columns:
            raise ValueError(f"[POINT_11] Missing required target column '{t_col}'")

        actual_vol = vol_col if vol_col in df.columns else "volume"
        if actual_vol not in df.columns:
            fallback_res = pd.Series(df[t_col], index=df.index, name="vses_smoothed_feature")
            if engine is not None:
                engine.apply_override(point_id="11", raw_value=pd.Series(df.get(t_col, a_base), index=df.index, name="raw_value"), override_value=fallback_res, df=df, symbol=symbol, diagnostics=diagnostics)
            return fallback_res

        # Array Extraction & Alignment
        X_arr = np.ascontiguousarray(df[t_col].values,       dtype=np.float64)
        Q_arr = np.ascontiguousarray(df[actual_vol].values,  dtype=np.float64)

        # JIT Boundary
        result_arr = _compute_point_11_kernel(X_arr, Q_arr, w_arr, eps_arr, a_base)

        # Index Repackaging
        new_val = pd.Series(result_arr, index=df.index, name="vses_smoothed_feature")

        if engine is not None:
            engine_res = engine.apply_override(point_id="11", raw_value=pd.Series(df[t_col], index=df.index, name="raw_value"), override_value=new_val, df=df, symbol=symbol, diagnostics=diagnostics)
            return pd.Series(engine_res, index=df.index, name="vses_smoothed_feature")
        return new_val
            
    except Exception as e:
        _logger.error(f"[POINT_11] VSES computation failed for {symbol}: {e}")
        fallback_res = pd.Series(df[t_col] if t_col in df.columns else a_base, index=df.index, name="vses_smoothed_feature")
        if engine is not None:
            engine.apply_override(point_id="11", raw_value=pd.Series(df.get(t_col, a_base), index=df.index, name="raw_value"), override_value=fallback_res, df=df, symbol=symbol, error=str(e))
        return fallback_res