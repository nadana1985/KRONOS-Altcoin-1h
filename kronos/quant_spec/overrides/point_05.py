"""
Point 05: Calendar-Time Rigidity Bias - Synthetic Quote Volume-Imbalance Aggregation
(Vectorized Implementation)
"""

from __future__ import annotations

import logging
from typing import Union, Optional, Any, Dict

import numpy as np
import pandas as pd
from kronos.quant_spec.bias_override_engine import BiasOverrideEngine
from kronos.quant_spec.override_config_cache import get_cached_point_config_with_engine_fallback

_logger = logging.getLogger("kronos.bias_override.point_05")

_DEFAULT_CONFIG = {
    "M": 168,
    "W_min": 2,
    "W_max": 72,
    "target_multiplier": 1.0,
    "fallback_window": 24,
    "volume_col": "quote_asset_volume",
    "epsilon": 1e-12
}


def _load_point_05_config(engine: Optional[BiasOverrideEngine] = None) -> Dict[str, Any]:
    cfg = get_cached_point_config_with_engine_fallback("point_05", engine)
    merged = dict(_DEFAULT_CONFIG)
    if cfg:
        merged.update(cfg)
    return merged


def compute_dynamic_volume_density_windows(
    Q: Union[pd.Series, np.ndarray],
    M: int,
    W_min: int,
    W_max: int,
    target_multiplier: float,
    fallback_window: int,
    eps: float = _DEFAULT_CONFIG["epsilon"]
) -> Union[pd.Series, np.ndarray]:
    """
    Computes dynamic window lengths W_t to clear rolling volume density targets.
    """
    is_series = isinstance(Q, pd.Series)
    Q_s = pd.Series(Q) if not is_series else Q
    
    Q_arr = Q_s.to_numpy(dtype=float)
    N = len(Q_arr)
    
    W_t = np.full(N, fallback_window, dtype=int)
    
    if N == 0:
        if is_series:
            return pd.Series(W_t, index=Q_s.index, name="dynamic_window")
        return W_t
        
    median_Q = Q_s.rolling(window=M, min_periods=1).median().shift(1).to_numpy()
    safe_median = np.nanmedian(Q_arr) if N > 0 and not np.all(np.isnan(Q_arr)) else 1.0
    median_Q = np.nan_to_num(median_Q, nan=safe_median)
    
    Target_t = target_multiplier * median_Q
    Target_t = np.maximum(Target_t, eps)
    
    Q_padded = np.pad(Q_arr, (W_max - 1, 0), mode='constant', constant_values=0)
    windows = np.lib.stride_tricks.sliding_window_view(Q_padded, window_shape=W_max)
    windows_reversed = windows[:, ::-1]
    
    cumsum_Q = np.cumsum(windows_reversed, axis=1)
    condition = cumsum_Q >= Target_t[:, np.newaxis]
    
    k_indices = np.argmax(condition, axis=1)
    target_reached = np.any(condition, axis=1)
    k_indices = np.where(target_reached, k_indices, W_max - 1)
    
    W_raw = k_indices + 1
    W_t = np.clip(W_raw, W_min, W_max).astype(int)
    W_t[0] = fallback_window
    
    if is_series:
        return pd.Series(W_t, index=Q_s.index, name="dynamic_window")
    return W_t


def compute_point_05_override(
    raw_value: Optional[Union[pd.DataFrame, float, np.ndarray]] = None,
    df: Optional[pd.DataFrame] = None,
    symbol: str = '',
    engine: Optional[BiasOverrideEngine] = None,
    **kwargs
) -> Union[Dict[str, Any], Any]:
    """
    Standardized entrypoint routing to Synthetic Quote Volume-Imbalance Aggregation.
    
    ACCESS PATTERN NOTE:
    Uses the Hybrid Pragmatic Standard for config access:
    - Direct subscripting cfg["key"] is preferred for internal paths as keys are guaranteed by the loader.
    - Low-level helpers called standalone use _DEFAULT_CONFIG references for isolated safety.
    """
    if isinstance(raw_value, pd.DataFrame):
        df_in = raw_value
        W_base_val = int(kwargs.get("W_base", _DEFAULT_CONFIG["M"]))
    else:
        df_in = df
        W_base_val = int(raw_value) if raw_value is not None else int(kwargs.get("W_base", _DEFAULT_CONFIG["M"]))

    cfg = _load_point_05_config(engine)
    diagnostics = {"status": "applied", "config_used": dict(cfg)}

    vol_col = kwargs.get("volume_col", cfg["volume_col"])
    w_min_val = int(kwargs.get("W_min", cfg["W_min"]))
    w_max_val = int(kwargs.get("W_max", cfg["W_max"]))
    mult_val = float(kwargs.get("target_multiplier", cfg["target_multiplier"]))
    fb_window = int(cfg["fallback_window"])
    eps = float(cfg["epsilon"])

    try:
        if df_in is None:
            raise ValueError("DataFrame input required for Point 05 dynamic lookback.")

        col_to_use = vol_col if vol_col in df_in.columns else 'volume'
        if col_to_use not in df_in.columns:
            raise ValueError(f"Volume column '{col_to_use}' missing from DataFrame.")
            
        result = compute_dynamic_volume_density_windows(
            Q=df_in[col_to_use],
            M=W_base_val,
            W_min=w_min_val,
            W_max=w_max_val,
            target_multiplier=mult_val,
            fallback_window=fb_window,
            eps=eps
        )
        
        if engine is not None:
            final = engine.apply_override(
                point_id="05",
                raw_value=float(W_base_val),
                override_value=result.iloc[-1] if hasattr(result, "iloc") else W_base_val,
                df=df_in,
                symbol=symbol,
                diagnostics=diagnostics
            )
            return pd.Series(np.full(len(df_in), final, dtype=int), index=df_in.index, name="dynamic_window")
            
        return {"override": result, "diagnostics": diagnostics}
    except Exception as e:
        _logger.error(f"[POINT_05] Synthetic Volume Aggregation failed for {symbol}: {e}")
        fallback_val = pd.Series(w_max_val, index=df_in.index, name="dynamic_window") if df_in is not None else np.array([])
        if engine is not None:
            try:
                return engine.apply_override(
                    point_id="05",
                    raw_value=float(W_base_val),
                    override_value=w_max_val,
                    df=df_in,
                    symbol=symbol,
                    error=str(e)
                )
            except Exception:
                return fallback_val
        return {"override": fallback_val, "diagnostics": {"status": "failed", "error": str(e)}}
