"""
Point 18: Linear Volume Impact Scaling - Logarithmic Volume Z-Score Normalization
(Vectorized Implementation)

Replaces naive linear volume metrics with a statistically robust, non-stationary 
normal distribution. Prevents massive capitalization variances across cross-sectional 
high-beta tokens from distorting standard volume flow algorithms.
"""

from __future__ import annotations

import logging
from typing import Union, Optional, Any, Dict

import numpy as np
import pandas as pd
from kronos.quant_spec.bias_override_engine import BiasOverrideEngine
from kronos.quant_spec.override_config_cache import get_cached_point_config_with_engine_fallback

_logger = logging.getLogger("kronos.bias_override.point_18")

_DEFAULT_CONFIG = {
    "W": 100,
    "volume_col": "quote_asset_volume",
    "epsilon": 1e-12
}


def _load_point_18_config(engine: Optional[BiasOverrideEngine] = None) -> Dict[str, Any]:
    cfg = get_cached_point_config_with_engine_fallback("point_18", engine)
    merged = dict(_DEFAULT_CONFIG)
    if cfg:
        merged.update(cfg)
    return merged


def compute_logarithmic_volume_z_score(
    quote_volume: Union[pd.Series, np.ndarray],
    W: int = _DEFAULT_CONFIG["W"],
    eps: float = _DEFAULT_CONFIG["epsilon"]
) -> pd.Series:
    """
    Computes rolling Logarithmic Volume Z-Scores perfectly normalized out-of-sample.
    """
    is_series = isinstance(quote_volume, pd.Series)
    index = quote_volume.index if is_series else None
    
    Q = np.asarray(quote_volume, dtype=float)
    N = len(Q)
    
    if N == 0:
        return pd.Series(dtype=float, index=index, name="log_volume_z_score")
        
    log_Q = np.log(np.maximum(Q, eps))
    
    safe_mean = np.mean(log_Q) if N > 0 else 0.0
    safe_std = np.std(log_Q) if N > 0 else 1.0
    
    pad_log_Q = np.pad(log_Q, (W - 1, 0), mode='constant', constant_values=safe_mean)
    windows = np.lib.stride_tricks.sliding_window_view(pad_log_Q, window_shape=W)
    
    mu_raw = np.mean(windows, axis=1)
    sigma_raw = np.std(windows, axis=1, ddof=1)
    sigma_raw = np.nan_to_num(sigma_raw, nan=0.0)
    
    mu_t = np.empty_like(mu_raw)
    sigma_t = np.empty_like(sigma_raw)
    
    mu_t[0] = safe_mean
    sigma_t[0] = safe_std
    
    mu_t[1:] = mu_raw[:-1]
    sigma_t[1:] = sigma_raw[:-1]
    
    sigma_safe = np.maximum(sigma_t, eps)
    V_tilde_t = (log_Q - mu_t) / sigma_safe
    V_tilde_t = np.nan_to_num(V_tilde_t, nan=0.0, posinf=0.0, neginf=0.0)
    
    return pd.Series(V_tilde_t, index=index, name="log_volume_z_score")


def compute_point_18_override(
    raw_value: Optional[Union[pd.DataFrame, float]] = None,
    df: Optional[pd.DataFrame] = None,
    symbol: str = '',
    engine: Optional[BiasOverrideEngine] = None,
    W: Optional[int] = None,
    volume_col: Optional[str] = None,
    *args,
    **kwargs
) -> Union[Dict[str, Any], Any]:
    """
    Adapter for KRONOS V1-ALT BiasOverrideEngine.
    Destroys linear capitalization biases by standardizing actual volume impacts mathematically.
    
    ACCESS PATTERN NOTE:
    Uses the Hybrid Pragmatic Standard for config access:
    - Direct subscripting cfg["key"] is preferred for internal paths as keys are guaranteed by the loader.
    - Low-level helpers called standalone use _DEFAULT_CONFIG references for isolated safety.
    """
    if isinstance(raw_value, pd.DataFrame):
        df_in = raw_value
        raw_val = 0.0
    else:
        df_in = df
        raw_val = raw_value if raw_value is not None else 0.0

    cfg = _load_point_18_config(engine)
    diagnostics = {"status": "applied", "config_used": dict(cfg)}

    w_val = W if W is not None else int(cfg["W"])
    vol_col = volume_col if volume_col is not None else cfg["volume_col"]
    eps = float(cfg["epsilon"])

    try:
        if df_in is None:
            fallback_res = float(raw_val)
            if engine is not None:
                return engine.apply_override(point_id="18", raw_value=float(raw_val), override_value=fallback_res, df=df_in, symbol=symbol, diagnostics=diagnostics)
            return {"override": fallback_res, "diagnostics": diagnostics}

        col_to_use = vol_col if vol_col in df_in.columns else "volume"
        
        if col_to_use not in df_in.columns:
            raise ValueError(f"Required volume column '{col_to_use}' missing.")
            
        result = compute_logarithmic_volume_z_score(
            quote_volume=df_in[col_to_use],
            W=w_val,
            eps=eps
        )
        
        if engine is not None:
            final = engine.apply_override(
                point_id="18",
                raw_value=float(raw_val),
                override_value=float(result.iloc[-1]) if len(result) > 0 else float(raw_val),
                df=df_in,
                symbol=symbol,
                diagnostics=diagnostics
            )
            if isinstance(raw_value, (pd.Series, np.ndarray)):
                return pd.Series(np.full(len(df_in), final, dtype=float), index=df_in.index, name="log_volume_z_score")
            return final
            
        return {"override": result, "diagnostics": diagnostics}
    except Exception as e:
        _logger.error(f"[POINT_18] Logarithmic Volume Normalization failed for {symbol}: {e}")
        fallback_res = pd.Series(0.0, index=df_in.index, name="log_volume_z_score") if df_in is not None else np.array([])
        if engine is not None:
            return engine.apply_override(
                point_id="18",
                raw_value=float(raw_val),
                override_value=0.0,
                df=df_in,
                symbol=symbol,
                error=str(e)
            )
        return {"override": fallback_res, "diagnostics": {"status": "failed", "error": str(e)}}
