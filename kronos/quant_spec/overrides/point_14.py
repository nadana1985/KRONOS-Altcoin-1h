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
from kronos.quant_spec.bias_override_engine import BiasOverrideEngine
from kronos.quant_spec.override_config_cache import get_cached_point_config_with_engine_fallback

_logger = logging.getLogger("kronos.bias_override.point_14")

_DEFAULT_CONFIG = {
    "W": 24,
    "scale_factor": 1e-7,
    "absolute_min_floor": 1e-12
}


def _load_point_14_config(engine: Optional[BiasOverrideEngine] = None) -> Dict[str, Any]:
    cfg = get_cached_point_config_with_engine_fallback("point_14", engine)
    merged = dict(_DEFAULT_CONFIG)
    if cfg:
        merged.update(cfg)
    return merged


def compute_dynamic_precision_epsilon(
    X: Union[pd.Series, np.ndarray],
    W: int = _DEFAULT_CONFIG["W"],
    scale_factor: float = _DEFAULT_CONFIG["scale_factor"],
    absolute_min_floor: float = _DEFAULT_CONFIG["absolute_min_floor"]
) -> Union[pd.Series, np.ndarray]:
    """
    Computes a dynamically adaptive, variance-stabilized epsilon array.
    """
    is_series = isinstance(X, pd.Series)
    index = X.index if is_series else None
    
    X_arr = np.asarray(X, dtype=float)
    N = len(X_arr)
    
    if N == 0:
        if is_series:
            return pd.Series(dtype=float, index=index, name="dynamic_epsilon")
        return np.array([], dtype=float)
        
    safe_std = np.std(X_arr) if N > 0 else 1.0
    X_padded = np.pad(X_arr, (W - 1, 0), mode='constant', constant_values=np.mean(X_arr) if N > 0 else 1.0)
    
    windows = np.lib.stride_tricks.sliding_window_view(X_padded, window_shape=W)
    sigma_raw = np.std(windows, axis=1, ddof=1)
    
    sigma_raw = np.nan_to_num(sigma_raw, nan=0.0)
    
    sigma_t = np.empty_like(sigma_raw)
    sigma_t[0] = safe_std
    sigma_t[1:] = sigma_raw[:-1]
    
    epsilon_raw = sigma_t * scale_factor
    epsilon_t = np.maximum(epsilon_raw, absolute_min_floor)
    
    if is_series:
        return pd.Series(epsilon_t, index=index, name="dynamic_epsilon")
    return epsilon_t


def compute_point_14_override(
    raw_value: Optional[Union[pd.DataFrame, float, np.ndarray]] = None,
    df: Optional[pd.DataFrame] = None,
    symbol: str = '',
    engine: Optional[BiasOverrideEngine] = None,
    **kwargs
) -> Union[Dict[str, Any], Any]:
    """
    Adapter for KRONOS V1-ALT BiasOverrideEngine.
    Applies the dynamic standard deviation precision guard to a target denominator column.
    
    ACCESS PATTERN NOTE:
    Uses the Hybrid Pragmatic Standard for config access:
    - Direct subscripting cfg["key"] is preferred for internal paths as keys are guaranteed by the loader.
    - Low-level helpers called standalone use _DEFAULT_CONFIG references for isolated safety.
    """
    df_in = df if df is not None else (raw_value if isinstance(raw_value, pd.DataFrame) else None)
    cfg = _load_point_14_config(engine)
    diagnostics = {"status": "applied", "config_used": dict(cfg)}

    w_val = int(kwargs.get("W", cfg["W"]))
    scale_val = float(kwargs.get("scale_factor", cfg["scale_factor"]))
    
    # min_floor can be overridden by raw_value if it's float/int, or via kwargs, or fallback to config
    min_floor = kwargs.get("absolute_min_floor")
    if min_floor is None:
        if isinstance(raw_value, (int, float)) and not isinstance(raw_value, bool):
            min_floor = float(raw_value)
        else:
            min_floor = float(cfg["absolute_min_floor"])
    else:
        min_floor = float(min_floor)

    try:
        if df_in is None:
            raise ValueError("DataFrame input required for Point 14 dynamic epsilon.")
            
        target_column = kwargs.get("target_column")
        if target_column is None:
            target_column = cfg.get("target_column")
            if target_column is None or target_column not in df_in.columns:
                target_column = "volume" if "volume" in df_in.columns else "close" if "close" in df_in.columns else df_in.columns[0]
                
        if target_column not in df_in.columns:
            raise ValueError(f"Target denominator column '{target_column}' missing from DataFrame.")
            
        result = compute_dynamic_precision_epsilon(
            X=df_in[target_column],
            W=w_val,
            scale_factor=scale_val,
            absolute_min_floor=min_floor
        )
        
        if engine is not None:
            final = engine.apply_override(
                point_id="14",
                raw_value=min_floor,
                override_value=float(result.iloc[-1]) if len(result) > 0 else min_floor,
                df=df_in,
                symbol=symbol,
                diagnostics=diagnostics
            )
            return pd.Series(np.full(len(df_in), final, dtype=float), index=df_in.index, name="dynamic_epsilon")
            
        return {"override": result, "diagnostics": diagnostics}
    except Exception as e:
        _logger.error(f"[POINT_14] Dynamic epsilon calculation failed for {symbol}: {e}")
        fallback_res = pd.Series(min_floor, index=df_in.index, name="dynamic_epsilon") if df_in is not None else np.array([])
        if engine is not None:
            try:
                return engine.apply_override(
                    point_id="14",
                    raw_value=min_floor,
                    override_value=min_floor,
                    df=df_in,
                    symbol=symbol,
                    error=str(e)
                )
            except Exception:
                return fallback_res
        return {"override": fallback_res, "diagnostics": {"status": "failed", "error": str(e)}}