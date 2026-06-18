"""
Point 33: Integer Level Quantization Atrophy - Continuous Logistic Sigmoid Scale Transform
(Vectorized Implementation)
"""

from __future__ import annotations

import logging
from typing import Union, Optional, Any, Dict

import numpy as np
import pandas as pd

from kronos.quant_spec.bias_override_engine import BiasOverrideEngine
from kronos.quant_spec.override_config_cache import get_cached_point_config_with_engine_fallback

_logger = logging.getLogger("kronos.bias_override.point_33")





def compute_continuous_logistic_sigmoid_scale(
    target_series: Union[pd.Series, np.ndarray],
    W: int = None,
    theta: float = None,
    eps_scale: float = None,
    eps_min: float = None,
    eps: float = None
) -> pd.Series:
    """
    Computes a dynamically standardized, continuous unquantized Sigmoid sequence natively.
    """
    is_series = isinstance(target_series, pd.Series)
    index = target_series.index if is_series else None
    
    X = np.asarray(target_series, dtype=float)
    N = len(X)
    
    if N == 0:
        return pd.Series(dtype=float, index=index, name="continuous_sigmoid_scale")
        
    safe_median = np.median(X) if N > 0 else 0.0
    pad_X = np.pad(X, (W - 1, 0), mode='constant', constant_values=safe_median)
    windows = np.lib.stride_tricks.sliding_window_view(pad_X, window_shape=W)
    
    med_raw = np.median(windows, axis=1)
    med_raw_dims = med_raw.reshape(-1, 1)
    mad_raw = np.median(np.abs(windows - med_raw_dims), axis=1)
    
    std_raw = np.std(windows, axis=1, ddof=1)
    std_raw = np.nan_to_num(std_raw, nan=0.0)
    
    med_t = np.empty_like(med_raw)
    mad_t = np.empty_like(mad_raw)
    std_t = np.empty_like(std_raw)
    
    med_t[0] = safe_median
    mad_t[0] = np.median(np.abs(X - safe_median)) if N > 0 else 1.0
    std_t[0] = np.std(X) if N > 0 else 1.0
    
    med_t[1:] = med_raw[:-1]
    mad_t[1:] = mad_raw[:-1]
    std_t[1:] = std_raw[:-1]
    
    epsilon_t = np.maximum(std_t * eps_scale, eps_min)
    X_robust = (X - med_t) / ((1.4826 * mad_t) + epsilon_t + eps)
    
    X_robust_clipped = np.clip(X_robust, -100.0, 100.0)
    S_continuous_t = 1.0 / (1.0 + np.exp(-theta * X_robust_clipped))
    
    S_continuous_t = np.nan_to_num(S_continuous_t, nan=0.5, posinf=1.0, neginf=0.0)
    S_continuous_t = np.clip(S_continuous_t, 0.0, 1.0)
    
    return pd.Series(S_continuous_t, index=index, name="continuous_sigmoid_scale")


def compute_point_33_override(
    df: pd.DataFrame,
    W_t: np.ndarray,
    epsilon_t: np.ndarray,
    symbol: str = '',
    **kwargs: Any
) -> pd.Series:
    engine = kwargs.get("engine")
    cfg = get_cached_point_config_with_engine_fallback("point_33", engine)

    if df is None or not isinstance(df, pd.DataFrame):
        raise ValueError(f"[POINT_33] df must be a valid DataFrame for {symbol}")

    _W = np.asarray(W_t)
    w_arr = np.full(len(df), float(_W.item() if _W.ndim == 0 else _W[-1])) if _W.ndim == 0 or len(_W) == 1 else _W.astype(np.float64)

    _eps = np.asarray(epsilon_t)
    eps_arr = np.full(len(df), float(_eps.item() if _eps.ndim == 0 else _eps[-1])) if _eps.ndim == 0 or len(_eps) == 1 else _eps.astype(np.float64)

    col_name = kwargs.get("target_col", cfg.get("target_col", "close"))
    col_to_use = col_name if col_name in df.columns else "close"

    diagnostics = {"status": "applied"}
    diagnostics.update({
        "W_t_tail": float(w_arr[-1]) if len(w_arr) > 0 else None,
        "epsilon_t_tail": float(eps_arr[-1]) if len(eps_arr) > 0 else None,
        "input_target": col_to_use,
        "config_snapshot": dict(cfg)
    })

    w_val = int(kwargs.get("W", cfg.get("W", w_arr[-1] if len(w_arr) > 0 else 50)))
    theta_val = float(kwargs.get("theta", cfg.get("theta", 1.0)))
    eps_scale = float(kwargs.get("eps_scale", cfg.get("eps_scale", 0.1)))
    eps_min = float(kwargs.get("eps_min", cfg.get("eps_min", 1e-6)))
    eps = float(kwargs.get("epsilon", cfg.get("epsilon", 1e-8)))

    try:
        if col_to_use not in df.columns:
            raise ValueError(f"Missing required target column '{col_name}' for Point 33.")
            
        result = compute_continuous_logistic_sigmoid_scale(
            target_series=df[col_to_use],
            W=w_val,
            theta=theta_val,
            eps_scale=eps_scale,
            eps_min=eps_min,
            eps=eps
        )
        
        if engine is not None:
            engine_res = engine.apply_override(
                point_id="33",
                raw_value=pd.Series(df[col_to_use], index=df.index, name="raw_value"),
                override_value=result,
                df=df,
                symbol=symbol,
                diagnostics=diagnostics
            )
            return pd.Series(engine_res, index=df.index, name="continuous_sigmoid_scale")
            
        return pd.Series(result, index=df.index, name="continuous_sigmoid_scale")
    except Exception as e:
        _logger.error(f"[POINT_33] Continuous Logistic Sigmoid calculation failed for {symbol}: {e}")
        fallback_res = pd.Series(cfg.get("fallback_raw_value", 0.5), index=df.index, name="continuous_sigmoid_scale")
        if engine is not None:
            engine.apply_override(
                point_id="33",
                raw_value=pd.Series(cfg.get("fallback_raw_value", 0.5), index=df.index),
                override_value=fallback_res,
                df=df,
                symbol=symbol,
                error=str(e)
            )
        return fallback_res
