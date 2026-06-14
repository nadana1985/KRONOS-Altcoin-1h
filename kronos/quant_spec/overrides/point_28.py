"""
Point 28: Homogeneous Volume Profile Lifespans - Hurst-Adaptive Profile Lifespans
(Vectorized Implementation)
"""

from __future__ import annotations

import logging
from typing import Union, Optional, Any, Dict

import numpy as np
import pandas as pd

from kronos.quant_spec.bias_override_engine import BiasOverrideEngine
from kronos.quant_spec.override_config_cache import get_cached_point_config_with_engine_fallback

_logger = logging.getLogger("kronos.bias_override.point_28")

_DEFAULT_CONFIG = {
    "W_anchor": 100,
    "N_min": 24,
    "N_max": 240,
    "epsilon": 1e-12
}


def _load_point_28_config(engine: Optional[BiasOverrideEngine] = None) -> Dict[str, Any]:
    cfg = get_cached_point_config_with_engine_fallback("point_28", engine)
    merged = dict(_DEFAULT_CONFIG)
    if cfg:
        merged.update(cfg)
    return merged


def compute_hurst_adaptive_lifespan(
    close: Union[pd.Series, np.ndarray],
    W_anchor: int = _DEFAULT_CONFIG["W_anchor"],
    N_min: int = _DEFAULT_CONFIG["N_min"],
    N_max: int = _DEFAULT_CONFIG["N_max"],
    eps: float = _DEFAULT_CONFIG["epsilon"]
) -> pd.Series:
    """
    Computes dynamic, non-linear integer limits extracting localized Hurst profile sequences natively.
    """
    is_series = isinstance(close, pd.Series)
    index = close.index if is_series else None
    
    C = np.asarray(close, dtype=float)
    N = len(C)
    
    if N == 0:
        return pd.Series(dtype=int, index=index, name="adaptive_profile_lifespan")
        
    C_safe = np.maximum(C, eps)
    
    log_ret = np.zeros(N)
    log_ret[1:] = np.log(C_safe[1:] / C_safe[:-1])
    
    safe_mean = np.mean(log_ret) if N > 0 else 0.0
    pad_r = np.pad(log_ret, (W_anchor - 1, 0), mode='constant', constant_values=safe_mean)
    windows = np.lib.stride_tricks.sliding_window_view(pad_r, window_shape=W_anchor)
    
    m = np.mean(windows, axis=1, keepdims=True)
    Y = windows - m
    Z = np.cumsum(Y, axis=1)
    
    R = np.max(Z, axis=1) - np.min(Z, axis=1)
    S = np.std(windows, axis=1, ddof=1)
    
    S_safe = np.maximum(S, eps)
    RS = R / S_safe
    
    H_raw = np.log(np.maximum(RS, eps)) / np.log(W_anchor)
    
    H_raw = np.nan_to_num(H_raw, nan=0.5, posinf=1.0, neginf=0.0)
    H_raw = np.clip(H_raw, 0.0, 1.0)
    
    H_t = np.empty_like(H_raw)
    H_t[0] = 0.5 
    H_t[1:] = H_raw[:-1]
    
    N_adaptive_raw = N_min + (N_max - N_min) * (1.0 - H_t)
    N_adaptive_t = np.round(N_adaptive_raw).astype(int)
    N_adaptive_t = np.clip(N_adaptive_t, N_min, N_max)
    
    return pd.Series(N_adaptive_t, index=index, name="adaptive_profile_lifespan")


def compute_point_28_override(
    raw_value: Optional[Union[pd.DataFrame, float]] = None,
    df: Optional[pd.DataFrame] = None,
    symbol: str = '',
    engine: Optional[BiasOverrideEngine] = None,
    W_anchor: Optional[int] = None,
    N_min: Optional[int] = None,
    N_max: Optional[int] = None,
    *args,
    **kwargs
) -> Union[pd.Series, Dict[str, Any], Any]:
    """
    Adapter for KRONOS V1-ALT BiasOverrideEngine.
    
    ACCESS PATTERN NOTE:
    Uses the Hybrid Pragmatic Standard for config access:
    - Direct subscripting cfg["key"] is preferred for internal paths as keys are guaranteed by the loader.
    - Low-level helpers called standalone use _DEFAULT_CONFIG references for isolated safety.
    """
    if isinstance(raw_value, pd.DataFrame):
        df_in = raw_value
        raw_val = float((_DEFAULT_CONFIG["N_min"] + _DEFAULT_CONFIG["N_max"]) / 2)
    else:
        df_in = df
        raw_val = raw_value if raw_value is not None else float((_DEFAULT_CONFIG["N_min"] + _DEFAULT_CONFIG["N_max"]) / 2)

    cfg = _load_point_28_config(engine)
    diagnostics = {"status": "applied", "config_used": dict(cfg)}

    w_anchor = W_anchor if W_anchor is not None else int(cfg["W_anchor"])
    n_min_val = N_min if N_min is not None else int(cfg["N_min"])
    n_max_val = N_max if N_max is not None else int(cfg["N_max"])
    eps = float(cfg["epsilon"])

    try:
        if df_in is None:
            fallback_res = float(raw_val)
            if engine is not None:
                return engine.apply_override(point_id="28", raw_value=float(raw_val), override_value=fallback_res, df=df_in, symbol=symbol, diagnostics=diagnostics)
            return {"override": fallback_res, "diagnostics": diagnostics}

        req_cols = ["close"]
        missing = [c for c in req_cols if c not in df_in.columns]
        
        if missing:
            raise ValueError(f"Missing required columns for Point 28: {missing}")
            
        result = compute_hurst_adaptive_lifespan(
            close=df_in["close"],
            W_anchor=w_anchor,
            N_min=n_min_val,
            N_max=n_max_val,
            eps=eps
        )
        
        if engine is not None:
            final = engine.apply_override(
                point_id="28",
                raw_value=float(raw_val),
                override_value=float(result.iloc[-1]) if len(result) > 0 else float(raw_val),
                df=df_in,
                symbol=symbol,
                diagnostics=diagnostics
            )
            if isinstance(raw_value, (pd.Series, np.ndarray)):
                return pd.Series(np.full(len(df_in), final, dtype=float), index=df_in.index, name="adaptive_profile_lifespan")
            return final
            
        return {"override": result, "diagnostics": diagnostics}
    except Exception as e:
        _logger.error(f"[POINT_28] Hurst-Adaptive Profile Extrapolation failed for {symbol}: {e}")
        median_N = int((n_min_val + n_max_val) / 2)
        fallback_res = pd.Series(median_N, index=df_in.index, name="adaptive_profile_lifespan") if df_in is not None else np.array([])
        if engine is not None:
            return engine.apply_override(
                point_id="28",
                raw_value=float(raw_val),
                override_value=float(median_N),
                df=df_in,
                symbol=symbol,
                error=str(e)
            )
        return {"override": fallback_res, "diagnostics": {"status": "failed", "error": str(e)}}