"""
Point 09: Discrete Key Level Bandwidths - ATR-Weighted Volatility Bandwidths
(Vectorized Implementation)

Replaces flat, static percentage boundaries with a dynamic Average True Range (ATR)
scaling algorithm. Seamlessly adjusts to shifting volatility profiles and high-beta
structural divergence across distinct market regimes.
"""

from __future__ import annotations

import logging
from typing import Union, Optional, Any, Dict

import numpy as np
import pandas as pd
from kronos.quant_spec.bias_override_engine import BiasOverrideEngine
from kronos.quant_spec.override_config_cache import get_cached_point_config_with_engine_fallback

_logger = logging.getLogger("kronos.bias_override.point_09")

_DEFAULT_CONFIG = {
    "W": 24,
    "kappa": 0.25,
    "fallback_bandwidth": 0.005,
    "epsilon": 1e-12
}


def _load_point_09_config(engine: Optional[BiasOverrideEngine] = None) -> Dict[str, Any]:
    cfg = get_cached_point_config_with_engine_fallback("point_09", engine)
    merged = dict(_DEFAULT_CONFIG)
    if cfg:
        merged.update(cfg)
    return merged


def compute_dynamic_atr_bandwidths(
    high: Union[pd.Series, np.ndarray],
    low: Union[pd.Series, np.ndarray],
    close: Union[pd.Series, np.ndarray],
    W: int = _DEFAULT_CONFIG["W"],
    kappa: float = _DEFAULT_CONFIG["kappa"],
) -> pd.Series:
    """
    Computes a strictly causal, dynamic floating-point series of ATR-scaled bandwidths.
    """
    is_series = isinstance(close, pd.Series)
    index = close.index if is_series else None
    
    H = np.asarray(high, dtype=float)
    L = np.asarray(low, dtype=float)
    C = np.asarray(close, dtype=float)
    
    N = len(C)
    
    if N == 0:
        return pd.Series(dtype=float, index=index, name="atr_bandwidth")
        
    C_prev = np.empty_like(C)
    C_prev[0] = C[0] 
    C_prev[1:] = C[:-1]
    
    tr1 = H - L
    tr2 = np.abs(H - C_prev)
    tr3 = np.abs(L - C_prev)
    
    TR = np.maximum(np.maximum(tr1, tr2), tr3)
    safe_mean = np.mean(TR) if N > 0 else 1.0
    
    TR_padded = np.pad(TR, (W - 1, 0), mode='constant', constant_values=safe_mean)
    windows = np.lib.stride_tricks.sliding_window_view(TR_padded, window_shape=W)
    
    ATR_raw = np.mean(windows, axis=1)
    
    ATR_t = np.empty_like(ATR_raw)
    ATR_t[0] = safe_mean
    ATR_t[1:] = ATR_raw[:-1]
    
    Bandwidth_t = ATR_t * kappa
    return pd.Series(Bandwidth_t, index=index, name="atr_bandwidth")


def compute_point_09_override(
    raw_value: Optional[Union[pd.DataFrame, float, np.ndarray]] = None,
    df: Optional[pd.DataFrame] = None,
    symbol: str = '',
    engine: Optional[BiasOverrideEngine] = None,
    **kwargs
) -> Union[Dict[str, Any], Any]:
    """
    Adapter for KRONOS V1-ALT BiasOverrideEngine.
    Processes the DataFrame securely without slow loops, returning the dynamic
    ATR-scaled floating-point boundaries.
    
    ACCESS PATTERN NOTE:
    Uses the Hybrid Pragmatic Standard for config access:
    - Direct subscripting cfg["key"] is preferred for internal paths as keys are guaranteed by the loader.
    - Low-level helpers called standalone use _DEFAULT_CONFIG references for isolated safety.
    """
    df_in = df if df is not None else (raw_value if isinstance(raw_value, pd.DataFrame) else None)
    cfg = _load_point_09_config(engine)
    diagnostics = {"status": "applied", "config_used": dict(cfg)}

    w_val = int(kwargs.get("W", cfg["W"]))
    # kappa can be overridden by raw_value if it's float/int, or via kwargs, or fallback to config
    kappa_val = kwargs.get("kappa")
    if kappa_val is None:
        if isinstance(raw_value, (int, float)) and not isinstance(raw_value, bool):
            kappa_val = float(raw_value)
        else:
            kappa_val = float(cfg["kappa"])
    else:
        kappa_val = float(kappa_val)

    fallback_val = float(cfg["fallback_bandwidth"])

    try:
        if df_in is None:
            raise ValueError("DataFrame input required for Point 09 ATR calculation.")
            
        req_cols = ["high", "low", "close"]
        missing = [c for c in req_cols if c not in df_in.columns]
        
        if missing:
            raise ValueError(f"Missing required price columns for Point 09: {missing}")
            
        result = compute_dynamic_atr_bandwidths(
            high=df_in["high"],
            low=df_in["low"],
            close=df_in["close"],
            W=w_val,
            kappa=kappa_val
        )
        
        if engine is not None:
            final = engine.apply_override(
                point_id="09",
                raw_value=fallback_val,
                override_value=float(result.iloc[-1]) if len(result) > 0 else fallback_val,
                df=df_in,
                symbol=symbol,
                diagnostics=diagnostics
            )
            return pd.Series(np.full(len(df_in), final, dtype=float), index=df_in.index, name="atr_bandwidth")
            
        return {"override": result, "diagnostics": diagnostics}
    except Exception as e:
        _logger.error(f"[POINT_09] Dynamic ATR Bandwidth calculation failed for {symbol}: {e}")
        fallback_res = pd.Series(fallback_val, index=df_in.index, name="atr_bandwidth") if df_in is not None else np.array([])
        if engine is not None:
            try:
                return engine.apply_override(
                    point_id="09",
                    raw_value=fallback_val,
                    override_value=fallback_val,
                    df=df_in,
                    symbol=symbol,
                    error=str(e)
                )
            except Exception:
                return fallback_res
        return {"override": fallback_res, "diagnostics": {"status": "failed", "error": str(e)}}