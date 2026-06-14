"""
Point 12: Binary Volatility Regime Boundaries - Continuous Variance Mixture Z-Scores
(Vectorized Implementation)

Replaces rigid binary state partitioning (e.g., ADX > 50) with continuous normalized
volatility Z-scores. Identifies and scales structural regime shifts probabilistically
without forcing continuous variance data into artificial categorical bins.
"""

from __future__ import annotations

import logging
from typing import Union, Optional, Any, Dict

import numpy as np
import pandas as pd
from kronos.quant_spec.bias_override_engine import BiasOverrideEngine
from kronos.quant_spec.override_config_cache import get_cached_point_config_with_engine_fallback

_logger = logging.getLogger("kronos.bias_override.point_12")

_DEFAULT_CONFIG = {
    "W_short": 12,
    "W_long": 72,
    "W_anchor": 168,
    "epsilon": 1e-12
}


def _load_point_12_config(engine: Optional[BiasOverrideEngine] = None) -> Dict[str, Any]:
    cfg = get_cached_point_config_with_engine_fallback("point_12", engine)
    merged = dict(_DEFAULT_CONFIG)
    if cfg:
        merged.update(cfg)
    return merged


def compute_continuous_volatility_z_scores(
    close: Union[pd.Series, np.ndarray],
    W_short: int = _DEFAULT_CONFIG["W_short"],
    W_long: int = _DEFAULT_CONFIG["W_long"],
    W_anchor: int = _DEFAULT_CONFIG["W_anchor"],
    eps: float = _DEFAULT_CONFIG["epsilon"]
) -> pd.Series:
    """
    Computes a strictly causal, normalized continuous Volatility Z-score using Variance Ratios.
    """
    is_series = isinstance(close, pd.Series)
    index = close.index if is_series else None
    
    C = np.asarray(close, dtype=float)
    N = len(C)
    
    if N == 0:
        return pd.Series(dtype=float, index=index, name="vol_z_score")
        
    log_ret = np.zeros(N, dtype=float)
    C_prev = np.maximum(C[:-1], eps)
    C_curr = np.maximum(C[1:], eps)
    log_ret[1:] = np.log(C_curr / C_prev)
    
    pad_short = np.pad(log_ret, (W_short - 1, 0), mode='constant', constant_values=0.0)
    windows_short = np.lib.stride_tricks.sliding_window_view(pad_short, window_shape=W_short)
    sigma2_short = np.var(windows_short, axis=1, ddof=1)
    
    pad_long = np.pad(log_ret, (W_long - 1, 0), mode='constant', constant_values=0.0)
    windows_long = np.lib.stride_tricks.sliding_window_view(pad_long, window_shape=W_long)
    sigma2_long = np.var(windows_long, axis=1, ddof=1)
    
    sigma2_long = np.maximum(sigma2_long, eps)
    R_t = sigma2_short / sigma2_long
    
    pad_anchor = np.pad(R_t, (W_anchor - 1, 0), mode='constant', constant_values=1.0)
    windows_anchor = np.lib.stride_tricks.sliding_window_view(pad_anchor, window_shape=W_anchor)
    
    mu_raw = np.mean(windows_anchor, axis=1)
    sigma_raw = np.std(windows_anchor, axis=1, ddof=1)
    
    mu_shifted = np.empty_like(mu_raw)
    sigma_shifted = np.empty_like(sigma_raw)
    
    mu_shifted[0] = 1.0
    sigma_shifted[0] = 1.0
    
    mu_shifted[1:] = mu_raw[:-1]
    sigma_shifted[1:] = sigma_raw[:-1]
    
    sigma_shifted = np.maximum(sigma_shifted, eps)
    
    Vol_Z_t = (R_t - mu_shifted) / sigma_shifted
    Vol_Z_t = np.nan_to_num(Vol_Z_t, nan=0.0, posinf=0.0, neginf=0.0)
    
    return pd.Series(Vol_Z_t, index=index, name="vol_z_score")


def compute_point_12_override(
    raw_value: Optional[Union[pd.DataFrame, float]] = None,
    df: Optional[pd.DataFrame] = None,
    symbol: str = '',
    engine: Optional[BiasOverrideEngine] = None,
    W_short: Optional[int] = None,
    W_long: Optional[int] = None,
    W_anchor: Optional[int] = None,
    *args,
    **kwargs
) -> Union[Dict[str, Any], Any]:
    """
    Adapter for KRONOS V1-ALT BiasOverrideEngine.
    Erases binary volatility logic and maps structural states probabilistically.
    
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

    cfg = _load_point_12_config(engine)
    diagnostics = {"status": "applied", "config_used": dict(cfg)}

    w_short_val = W_short if W_short is not None else int(cfg["W_short"])
    w_long_val = W_long if W_long is not None else int(cfg["W_long"])
    w_anchor_val = W_anchor if W_anchor is not None else int(cfg["W_anchor"])
    eps = float(cfg["epsilon"])

    try:
        if df_in is None:
            fallback_res = float(raw_val)
            if engine is not None:
                return engine.apply_override(point_id="12", raw_value=float(raw_val), override_value=fallback_res, df=df_in, symbol=symbol, diagnostics=diagnostics)
            return {"override": fallback_res, "diagnostics": diagnostics}

        if "close" not in df_in.columns:
            raise ValueError("DataFrame must contain a 'close' column to compute Volatility Z-Scores.")
            
        result = compute_continuous_volatility_z_scores(
            close=df_in["close"],
            W_short=w_short_val,
            W_long=w_long_val,
            W_anchor=w_anchor_val,
            eps=eps
        )
        
        if engine is not None:
            final = engine.apply_override(
                point_id="12",
                raw_value=float(raw_val),
                override_value=float(result.iloc[-1]) if len(result) > 0 else float(raw_val),
                df=df_in,
                symbol=symbol,
                diagnostics=diagnostics
            )
            if isinstance(raw_value, (pd.Series, np.ndarray)):
                return pd.Series(np.full(len(df_in), final, dtype=float), index=df_in.index, name="vol_z_score")
            return final
            
        return {"override": result, "diagnostics": diagnostics}
    except Exception as e:
        _logger.error(f"[POINT_12] Variance Mixture Z-Score failed for {symbol}: {e}")
        fallback_res = pd.Series(0.0, index=df_in.index, name="vol_z_score") if df_in is not None else np.array([])
        if engine is not None:
            return engine.apply_override(
                point_id="12",
                raw_value=float(raw_val),
                override_value=0.0,
                df=df_in,
                symbol=symbol,
                error=str(e)
            )
        return {"override": fallback_res, "diagnostics": {"status": "failed", "error": str(e)}}
