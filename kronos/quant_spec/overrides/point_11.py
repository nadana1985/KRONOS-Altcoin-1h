"""
Point 11: Arbitrary EWM Smoothing Span Bias - Volume-Synchronized Exponential Smoothing (VSES)
(Numba Optimized Implementation)
"""

from __future__ import annotations

import logging
from typing import Union, Optional, Any, Dict

import numpy as np
import pandas as pd
import numba

from kronos.quant_spec.bias_override_engine import BiasOverrideEngine
from kronos.quant_spec.override_config_cache import get_cached_point_config_with_engine_fallback

_logger = logging.getLogger("kronos.bias_override.point_11")

_DEFAULT_CONFIG = {
    "alpha_base": 0.1,
    "W": 24,
    "volume_col": "quote_asset_volume",
    "epsilon": 1e-12
}


def _load_point_11_config(engine: Optional[BiasOverrideEngine] = None) -> Dict[str, Any]:
    cfg = get_cached_point_config_with_engine_fallback("point_11", engine)
    merged = dict(_DEFAULT_CONFIG)
    if cfg:
        merged.update(cfg)
    return merged


@numba.njit(cache=True)
def _compute_vses_recursive(X: np.ndarray, alpha_t: np.ndarray) -> np.ndarray:
    """
    Highly optimized Numba C-compiled loop to evaluate the recursive state equation.
    S_t = alpha_t * X_t + (1 - alpha_t) * S_{t-1}
    """
    N = len(X)
    S = np.empty(N, dtype=np.float64)
    if N == 0:
        return S
        
    if np.isnan(X[0]):
        S[0] = 0.0
    else:
        S[0] = X[0]
        
    for t in range(1, N):
        a = alpha_t[t]
        x_val = X[t]
        
        if np.isnan(x_val):
            S[t] = S[t - 1]
        else:
            S[t] = a * x_val + (1.0 - a) * S[t - 1]
            
    return S


def compute_volume_synchronized_exponential_smoothing(
    X: Union[pd.Series, np.ndarray],
    Q: Union[pd.Series, np.ndarray],
    alpha_base: float = _DEFAULT_CONFIG["alpha_base"],
    W: int = _DEFAULT_CONFIG["W"],
    eps: float = _DEFAULT_CONFIG["epsilon"]
) -> Union[pd.Series, np.ndarray]:
    """
    Computes a strictly causal, dynamic Volume-Synchronized Exponential Smoothing (VSES) filter.
    """
    is_series = isinstance(X, pd.Series)
    index = X.index if is_series else None
    
    X_arr = np.asarray(X, dtype=float)
    Q_arr = np.asarray(Q, dtype=float)
    
    N = len(X_arr)
    if N == 0:
        return pd.Series(dtype=float, index=index, name="vses_smoothed_feature")
    
    safe_mean = np.mean(Q_arr) if N > 0 else 1.0
    Q_padded = np.pad(Q_arr, (W - 1, 0), mode='constant', constant_values=safe_mean)
    
    windows = np.lib.stride_tricks.sliding_window_view(Q_padded, window_shape=W)
    rolling_mean_raw = np.mean(windows, axis=1)
    
    rolling_mean_Q = np.empty_like(rolling_mean_raw)
    rolling_mean_Q[0] = safe_mean
    rolling_mean_Q[1:] = rolling_mean_raw[:-1]
    rolling_mean_Q = np.maximum(rolling_mean_Q, eps)
    
    alpha_raw = alpha_base * (Q_arr / rolling_mean_Q)
    alpha_t = np.clip(alpha_raw, 0.0, 1.0)
    
    S_t = _compute_vses_recursive(X_arr, alpha_t)
    
    if is_series:
        return pd.Series(S_t, index=index, name="vses_smoothed_feature")
    return S_t


def compute_point_11_override(
    raw_value: Optional[Union[pd.DataFrame, float, np.ndarray]] = None,
    df: Optional[pd.DataFrame] = None,
    symbol: str = '',
    engine: Optional[BiasOverrideEngine] = None,
    **kwargs
) -> Union[Dict[str, Any], Any]:
    """
    Unified Point 11 override supporting:
    1. Standard target column smoothing: compute_point_11_override(df, target_column, ...)
    2. Raw alpha dynamics query: compute_point_11_override(raw_alpha, df, symbol, engine)
    
    ACCESS PATTERN NOTE:
    Uses the Hybrid Pragmatic Standard for config access:
    - Direct subscripting cfg["key"] is preferred for internal paths as keys are guaranteed by the loader.
    - Low-level helpers called standalone use _DEFAULT_CONFIG references for isolated safety.
    """
    df_in = df if df is not None else (raw_value if isinstance(raw_value, pd.DataFrame) else None)
    
    cfg = _load_point_11_config(engine)
    diagnostics = {"status": "applied", "config_used": dict(cfg)}

    a_base = kwargs.get("alpha_base", kwargs.get("raw_alpha"))
    if a_base is None:
        if isinstance(raw_value, (int, float)) and not isinstance(raw_value, bool):
            a_base = float(raw_value)
        else:
            a_base = float(cfg["alpha_base"])
    else:
        a_base = float(a_base)

    t_col = kwargs.get("target_column")
    w_val = int(kwargs.get("W", cfg["W"]))
    vol_col = kwargs.get("volume_col", cfg["volume_col"])
    eps = float(cfg["epsilon"])
    
    try:
        if df_in is None:
            fallback_res = float(a_base)
            if engine is not None:
                return engine.apply_override(point_id="11", raw_value=float(a_base), override_value=fallback_res, df=df_in, symbol=symbol, diagnostics=diagnostics)
            return {"override": fallback_res, "diagnostics": diagnostics}
            
        actual_vol = vol_col if vol_col in df_in.columns else "volume"
        if actual_vol not in df_in.columns:
            actual_vol = "volume" if "volume" in df_in.columns else None
            
        if actual_vol is None:
            fallback_res = float(a_base) if t_col is None else pd.Series(df_in[t_col], index=df_in.index)
            if engine is not None:
                return engine.apply_override(point_id="11", raw_value=float(a_base) if t_col is None else df_in[t_col], override_value=fallback_res, df=df_in, symbol=symbol, diagnostics=diagnostics)
            return {"override": fallback_res, "diagnostics": diagnostics}

        Q_arr = df_in[actual_vol].astype(float).values
        safe_mean = np.mean(Q_arr) if len(Q_arr) > 0 else 1.0
        Q_padded = np.pad(Q_arr, (w_val - 1, 0), mode='constant', constant_values=safe_mean)
        windows = np.lib.stride_tricks.sliding_window_view(Q_padded, window_shape=w_val)
        rolling_mean_raw = np.mean(windows, axis=1)
        
        rolling_mean_Q = np.empty_like(rolling_mean_raw)
        rolling_mean_Q[0] = safe_mean
        rolling_mean_Q[1:] = rolling_mean_raw[:-1]
        rolling_mean_Q = np.maximum(rolling_mean_Q, eps)
        
        alpha_t = np.clip(a_base * (Q_arr / rolling_mean_Q), 0.0, 1.0)
        
        if t_col is None:
            new_val = float(alpha_t[-1]) if len(alpha_t) > 0 else float(a_base)
            if engine is not None:
                return engine.apply_override(
                    point_id="11",
                    raw_value=float(a_base),
                    override_value=new_val,
                    df=df_in,
                    symbol=symbol,
                    diagnostics=diagnostics
                )
            return {"override": new_val, "diagnostics": diagnostics}
        else:
            new_val = compute_volume_synchronized_exponential_smoothing(
                X=df_in[t_col],
                Q=df_in[actual_vol],
                alpha_base=a_base,
                W=w_val,
                eps=eps
            )
            if engine is not None:
                return engine.apply_override(
                    point_id="11",
                    raw_value=df_in[t_col],
                    override_value=new_val,
                    df=df_in,
                    symbol=symbol,
                    diagnostics=diagnostics
                )
            return {"override": new_val, "diagnostics": diagnostics}
            
    except Exception as e:
        _logger.error(f"[POINT_11] VSES computation failed for {symbol}: {e}")
        fallback_res = pd.Series(df_in[t_col], index=df_in.index, name="vses_smoothed_feature") if t_col is not None and df_in is not None else float(a_base)
        if engine is not None:
            try:
                return engine.apply_override(
                    point_id="11",
                    raw_value=df_in[t_col] if t_col is not None and df_in is not None else float(a_base),
                    override_value=fallback_res,
                    df=df_in,
                    symbol=symbol,
                    error=str(e)
                )
            except Exception:
                return fallback_res
        return {"override": fallback_res, "diagnostics": {"status": "failed", "error": str(e)}}