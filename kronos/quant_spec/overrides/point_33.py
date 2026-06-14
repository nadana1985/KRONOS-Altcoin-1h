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

_DEFAULT_CONFIG = {
    "W": 100,
    "theta": 1.0,
    "eps_scale": 1e-7,
    "eps_min": 1e-12,
    "target_col": "close",
    "epsilon": 1e-12
}


def _load_point_33_config(engine: Optional[BiasOverrideEngine] = None) -> Dict[str, Any]:
    cfg = get_cached_point_config_with_engine_fallback("point_33", engine)
    merged = dict(_DEFAULT_CONFIG)
    if cfg:
        merged.update(cfg)
    return merged


def compute_continuous_logistic_sigmoid_scale(
    target_series: Union[pd.Series, np.ndarray],
    W: int = _DEFAULT_CONFIG["W"],
    theta: float = _DEFAULT_CONFIG["theta"],
    eps_scale: float = _DEFAULT_CONFIG["eps_scale"],
    eps_min: float = _DEFAULT_CONFIG["eps_min"],
    eps: float = _DEFAULT_CONFIG["epsilon"]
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
    raw_value: Optional[Union[pd.DataFrame, float]] = None,
    df: Optional[pd.DataFrame] = None,
    symbol: str = '',
    engine: Optional[BiasOverrideEngine] = None,
    target_col: Optional[str] = None,
    W: Optional[int] = None,
    theta: Optional[float] = None,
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
        raw_val = 0.5
    else:
        df_in = df
        raw_val = raw_value if raw_value is not None else 0.5

    cfg = _load_point_33_config(engine)
    diagnostics = {"status": "applied", "config_used": dict(cfg)}

    col_name = target_col if target_col is not None else cfg["target_col"]
    w_val = W if W is not None else int(cfg["W"])
    theta_val = theta if theta is not None else float(cfg["theta"])
    eps_scale = float(cfg["eps_scale"])
    eps_min = float(cfg["eps_min"])
    eps = float(cfg["epsilon"])

    try:
        if df_in is None:
            fallback_res = float(raw_val)
            if engine is not None:
                return engine.apply_override(point_id="33", raw_value=float(raw_val), override_value=fallback_res, df=df_in, symbol=symbol, diagnostics=diagnostics)
            return {"override": fallback_res, "diagnostics": diagnostics}

        col_to_use = col_name if col_name in df_in.columns else "close"
        if col_to_use not in df_in.columns:
            raise ValueError(f"Missing required target column '{col_name}' for Point 33.")
            
        result = compute_continuous_logistic_sigmoid_scale(
            target_series=df_in[col_to_use],
            W=w_val,
            theta=theta_val,
            eps_scale=eps_scale,
            eps_min=eps_min,
            eps=eps
        )
        
        if engine is not None:
            final = engine.apply_override(
                point_id="33",
                raw_value=float(raw_val),
                override_value=float(result.iloc[-1]) if len(result) > 0 else float(raw_val),
                df=df_in,
                symbol=symbol,
                diagnostics=diagnostics
            )
            if isinstance(raw_value, (pd.Series, np.ndarray)):
                return pd.Series(np.full(len(df_in), final, dtype=float), index=df_in.index, name="continuous_sigmoid_scale")
            return final
            
        return {"override": result, "diagnostics": diagnostics}
    except Exception as e:
        _logger.error(f"[POINT_33] Continuous Logistic Sigmoid calculation failed for {symbol}: {e}")
        fallback_res = pd.Series(0.5, index=df_in.index, name="continuous_sigmoid_scale") if df_in is not None else np.array([])
        if engine is not None:
            return engine.apply_override(
                point_id="33",
                raw_value=float(raw_val),
                override_value=0.5,
                df=df_in,
                symbol=symbol,
                error=str(e)
            )
        return {"override": fallback_res, "diagnostics": {"status": "failed", "error": str(e)}}
