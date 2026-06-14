"""
Point 26: Linear Proximity Modeling Bias - Continuous Cauchy Proximity Kernel
(Vectorized Implementation)
"""

from __future__ import annotations

import logging
from typing import Union, Optional, Any, Dict

import numpy as np
import pandas as pd

from kronos.quant_spec.bias_override_engine import BiasOverrideEngine
from kronos.quant_spec.override_config_cache import get_cached_point_config_with_engine_fallback

_logger = logging.getLogger("kronos.bias_override.point_26")

_DEFAULT_CONFIG = {
    "W": 24,
    "kappa": 0.5,
    "gamma_min": 1e-6,
    "key_level_col": "support_line",
    "epsilon": 1e-12
}


def _load_point_26_config(engine: Optional[BiasOverrideEngine] = None) -> Dict[str, Any]:
    cfg = get_cached_point_config_with_engine_fallback("point_26", engine)
    merged = dict(_DEFAULT_CONFIG)
    if cfg:
        merged.update(cfg)
    return merged


def compute_cauchy_proximity_kernel(
    high: Union[pd.Series, np.ndarray],
    low: Union[pd.Series, np.ndarray],
    close: Union[pd.Series, np.ndarray],
    key_level: Union[pd.Series, np.ndarray],
    W: int = _DEFAULT_CONFIG["W"],
    kappa: float = _DEFAULT_CONFIG["kappa"],
    gamma_min: float = _DEFAULT_CONFIG["gamma_min"],
    eps: float = _DEFAULT_CONFIG["epsilon"]
) -> pd.Series:
    """
    Computes a strictly causal, continuous Cauchy proximity kernel score natively.
    """
    is_series = isinstance(close, pd.Series)
    index = close.index if is_series else None
    
    H = np.asarray(high, dtype=float)
    L = np.asarray(low, dtype=float)
    C = np.asarray(close, dtype=float)
    L_key = np.asarray(key_level, dtype=float)
    
    N = len(C)
    
    if N == 0:
        return pd.Series(dtype=float, index=index, name="cauchy_proximity")
        
    C_prev = np.empty_like(C)
    C_prev[0] = C[0]
    C_prev[1:] = C[:-1]
    
    tr1 = H - L
    tr2 = np.abs(H - C_prev)
    tr3 = np.abs(L - C_prev)
    
    TR = np.maximum(np.maximum(tr1, tr2), tr3)
    
    safe_mean = np.mean(TR) if N > 0 else 1.0
    pad_TR = np.pad(TR, (W - 1, 0), mode='constant', constant_values=safe_mean)
    windows = np.lib.stride_tricks.sliding_window_view(pad_TR, window_shape=W)
    ATR_raw = np.mean(windows, axis=1)
    
    ATR_t = np.empty_like(ATR_raw)
    ATR_t[0] = safe_mean
    ATR_t[1:] = ATR_raw[:-1]
    
    gamma_raw = ATR_t * kappa
    gamma_t = np.maximum(gamma_raw, gamma_min)
    
    dist = (C - L_key) / (gamma_t + eps)
    K_t = 1.0 / (1.0 + (dist ** 2))
    
    K_t = np.nan_to_num(K_t, nan=0.0, posinf=1.0, neginf=0.0)
    K_t = np.clip(K_t, 0.0, 1.0)
    
    return pd.Series(K_t, index=index, name="cauchy_proximity")


def compute_point_26_override(
    raw_value: Optional[Union[pd.DataFrame, float]] = None,
    df: Optional[pd.DataFrame] = None,
    symbol: str = '',
    engine: Optional[BiasOverrideEngine] = None,
    key_level_col: Optional[str] = None,
    W: Optional[int] = None,
    kappa: Optional[float] = None,
    gamma_min: Optional[float] = None,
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
        raw_val = 0.0
    else:
        df_in = df
        raw_val = raw_value if raw_value is not None else 0.0

    cfg = _load_point_26_config(engine)
    diagnostics = {"status": "applied", "config_used": dict(cfg)}

    col_name = key_level_col if key_level_col is not None else cfg["key_level_col"]
    w_val = W if W is not None else int(cfg["W"])
    kappa_val = kappa if kappa is not None else float(cfg["kappa"])
    gamma_min_val = gamma_min if gamma_min is not None else float(cfg["gamma_min"])
    eps = float(cfg["epsilon"])

    try:
        if df_in is None:
            fallback_res = float(raw_val)
            if engine is not None:
                return engine.apply_override(point_id="26", raw_value=float(raw_val), override_value=fallback_res, df=df_in, symbol=symbol, diagnostics=diagnostics)
            return {"override": fallback_res, "diagnostics": diagnostics}

        col_to_use = col_name if col_name in df_in.columns else "support_line"
        if col_to_use not in df_in.columns:
            col_to_use = "support" if "support" in df_in.columns else col_to_use
            
        if col_to_use not in df_in.columns:
            col_to_use = "close"

        req_cols = ["high", "low", "close", col_to_use]
        missing = [c for c in req_cols if c not in df_in.columns]
        
        if missing:
            raise ValueError(f"Missing required columns for Point 26: {missing}")
            
        result = compute_cauchy_proximity_kernel(
            high=df_in["high"],
            low=df_in["low"],
            close=df_in["close"],
            key_level=df_in[col_to_use],
            W=w_val,
            kappa=kappa_val,
            gamma_min=gamma_min_val,
            eps=eps
        )
        
        if engine is not None:
            final = engine.apply_override(
                point_id="26",
                raw_value=float(raw_val),
                override_value=float(result.iloc[-1]) if len(result) > 0 else float(raw_val),
                df=df_in,
                symbol=symbol,
                diagnostics=diagnostics
            )
            if isinstance(raw_value, (pd.Series, np.ndarray)):
                return pd.Series(np.full(len(df_in), final, dtype=float), index=df_in.index, name="cauchy_proximity")
            return final
            
        return {"override": result, "diagnostics": diagnostics}
    except Exception as e:
        _logger.error(f"[POINT_26] Continuous Cauchy Proximity mapping failed for {symbol}: {e}")
        fallback_res = pd.Series(0.0, index=df_in.index, name="cauchy_proximity") if df_in is not None else np.array([])
        if engine is not None:
            return engine.apply_override(
                point_id="26",
                raw_value=float(raw_val),
                override_value=0.0,
                df=df_in,
                symbol=symbol,
                error=str(e)
            )
        return {"override": fallback_res, "diagnostics": {"status": "failed", "error": str(e)}}