"""
Point 19: Static Wick Prominence Scaling - Rolling Non-Parametric Beta-CDF Mapping
(Vectorized Implementation)

Replaces rigid linear wick thresholds with dynamic Non-Parametric Beta-CDF Mapping.
Translates absolute exhaustion shadows directly into relative structural probability.
"""

from __future__ import annotations

import logging
from typing import Union, Optional, Any, Dict

import numpy as np
import pandas as pd
from scipy.special import betainc

from kronos.quant_spec.bias_override_engine import BiasOverrideEngine
from kronos.quant_spec.override_config_cache import get_cached_point_config_with_engine_fallback

_logger = logging.getLogger("kronos.bias_override.point_19")

_DEFAULT_CONFIG = {
    "W": 100,
    "epsilon": 1e-8
}


def _load_point_19_config(engine: Optional[BiasOverrideEngine] = None) -> Dict[str, Any]:
    cfg = get_cached_point_config_with_engine_fallback("point_19", engine)
    merged = dict(_DEFAULT_CONFIG)
    if cfg:
        merged.update(cfg)
    return merged


def compute_beta_cdf_wick_exhaustion(
    open_price: Union[pd.Series, np.ndarray],
    high: Union[pd.Series, np.ndarray],
    low: Union[pd.Series, np.ndarray],
    close: Union[pd.Series, np.ndarray],
    W: int = _DEFAULT_CONFIG["W"],
    eps: float = _DEFAULT_CONFIG["epsilon"]
) -> pd.Series:
    """
    Computes a dynamically adaptive Wick Prominence probability score natively.
    """
    is_series = isinstance(close, pd.Series)
    index = close.index if is_series else None
    
    O = np.asarray(open_price, dtype=float)
    H = np.asarray(high, dtype=float)
    L = np.asarray(low, dtype=float)
    C = np.asarray(close, dtype=float)
    
    N = len(C)
    
    if N == 0:
        return pd.Series(dtype=float, index=index, name="beta_wick_exhaustion")
        
    upper_wick = H - np.maximum(O, C)
    lower_wick = np.minimum(O, C) - L
    total_wick = upper_wick + lower_wick
    total_range = H - L
    
    wick_ratio = total_wick / (total_range + eps)
    wick_ratio = np.clip(wick_ratio, eps, 1.0 - eps)
    
    safe_mean = np.mean(wick_ratio) if N > 0 else 0.5
    pad_ratio = np.pad(wick_ratio, (W - 1, 0), mode='constant', constant_values=safe_mean)
    
    windows = np.lib.stride_tricks.sliding_window_view(pad_ratio, window_shape=W)
    
    mu_raw = np.mean(windows, axis=1)
    v_raw = np.var(windows, axis=1, ddof=1)
    
    mu_t = np.empty_like(mu_raw)
    v_t = np.empty_like(v_raw)
    
    mu_t[0] = 0.5
    v_t[0] = 1.0 / 12.0
    
    mu_t[1:] = mu_raw[:-1]
    v_t[1:] = v_raw[:-1]
    
    mu_safe = np.clip(mu_t, 1e-4, 1.0 - 1e-4)
    v_limit = mu_safe * (1.0 - mu_safe)
    v_safe = np.clip(v_t, 1e-8, v_limit - 1e-8)
    
    temp = (v_limit / v_safe) - 1.0
    temp = np.maximum(temp, 1e-6)
    
    alpha_t = mu_safe * temp
    beta_t = (1.0 - mu_safe) * temp
    
    alpha_t = np.maximum(alpha_t, 1e-6)
    beta_t = np.maximum(beta_t, 1e-6)
    
    wick_exh_t = betainc(alpha_t, beta_t, wick_ratio)
    wick_exh_t = np.nan_to_num(wick_exh_t, nan=0.5, posinf=1.0, neginf=0.0)
    wick_exh_t = np.clip(wick_exh_t, 0.0, 1.0)
    
    return pd.Series(wick_exh_t, index=index, name="beta_wick_exhaustion")


def compute_point_19_override(
    raw_value: Optional[Union[pd.DataFrame, float, np.ndarray]] = None,
    df: Optional[pd.DataFrame] = None,
    symbol: str = '',
    engine: Optional[BiasOverrideEngine] = None,
    **kwargs
) -> Union[Dict[str, Any], Any]:
    """
    Adapter for KRONOS V1-ALT BiasOverrideEngine.
    
    ACCESS PATTERN NOTE:
    Uses the Hybrid Pragmatic Standard for config access:
    - Direct subscripting cfg["key"] is preferred for internal paths as keys are guaranteed by the loader.
    - Low-level helpers called standalone use _DEFAULT_CONFIG references for isolated safety.
    """
    df_in = df if df is not None else (raw_value if isinstance(raw_value, pd.DataFrame) else None)
    cfg = _load_point_19_config(engine)
    diagnostics = {"status": "applied", "config_used": dict(cfg)}

    w_val = int(kwargs.get("W", cfg["W"]))
    eps = float(cfg["epsilon"])

    # raw_wick is raw_value if it's float/int, else we get it from kwargs, or fallback to 0.5
    raw_wick = kwargs.get("raw_wick")
    if raw_wick is None:
        if isinstance(raw_value, (int, float)) and not isinstance(raw_value, bool):
            raw_wick = float(raw_value)
        else:
            raw_wick = 0.5
    else:
        raw_wick = float(raw_wick)

    try:
        if df_in is None:
            raise ValueError("DataFrame input required for Point 19 wick exhaustion.")
            
        req_cols = ["open", "high", "low", "close"]
        missing = [c for c in req_cols if c not in df_in.columns]
        
        if missing:
            raise ValueError(f"Missing required columns for Point 19: {missing}")
            
        result = compute_beta_cdf_wick_exhaustion(
            open_price=df_in["open"],
            high=df_in["high"],
            low=df_in["low"],
            close=df_in["close"],
            W=w_val,
            eps=eps
        )
        
        if engine is not None:
            final = engine.apply_override(
                point_id="19",
                raw_value=raw_wick,
                override_value=float(result.iloc[-1]) if len(result) > 0 else raw_wick,
                df=df_in,
                symbol=symbol,
                diagnostics=diagnostics
            )
            return pd.Series(np.full(len(df_in), final, dtype=float), index=df_in.index, name="beta_wick_exhaustion")
            
        return {"override": result, "diagnostics": diagnostics}
    except Exception as e:
        _logger.error(f"[POINT_19] Beta CDF Wick Exhaustion failed for {symbol}: {e}")
        fallback_res = pd.Series(raw_wick, index=df_in.index, name="beta_wick_exhaustion") if df_in is not None else np.array([])
        if engine is not None:
            try:
                return engine.apply_override(
                    point_id="19",
                    raw_value=raw_wick,
                    override_value=raw_wick,
                    df=df_in,
                    symbol=symbol,
                    error=str(e)
                )
            except Exception:
                return fallback_res
        return {"override": fallback_res, "diagnostics": {"status": "failed", "error": str(e)}}