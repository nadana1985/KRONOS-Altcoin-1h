"""
Point 29: Linear Trend-Exhaustion Proxies - Non-Parametric Kendall's Tau Momentum Exhaustion
(Vectorized Implementation)
"""

from __future__ import annotations

import logging
from typing import Union, Optional, Any, Dict

import numpy as np
import pandas as pd

from kronos.quant_spec.bias_override_engine import BiasOverrideEngine
from kronos.quant_spec.override_config_cache import get_cached_point_config_with_engine_fallback

_logger = logging.getLogger("kronos.bias_override.point_29")

_DEFAULT_CONFIG = {
    "W": 24,
    "epsilon": 1e-12
}


def _load_point_29_config(engine: Optional[BiasOverrideEngine] = None) -> Dict[str, Any]:
    cfg = get_cached_point_config_with_engine_fallback("point_29", engine)
    merged = dict(_DEFAULT_CONFIG)
    if cfg:
        merged.update(cfg)
    return merged


def compute_kendall_tau_momentum_exhaustion(
    close: Union[pd.Series, np.ndarray],
    W: int = _DEFAULT_CONFIG["W"]
) -> pd.Series:
    """
    Computes rolling Kendall's Tau sequence evaluating structural trend exhaustion explicitly.
    """
    is_series = isinstance(close, pd.Series)
    index = close.index if is_series else None
    
    C = np.asarray(close, dtype=float)
    N = len(C)
    
    if N == 0:
        return pd.Series(dtype=float, index=index, name="kendall_tau_exhaustion")
        
    safe_mean = np.mean(C) if N > 0 else 0.0
    pad_C = np.pad(C, (W - 1, 0), mode='constant', constant_values=safe_mean)
    windows = np.lib.stride_tricks.sliding_window_view(pad_C, window_shape=W)
    
    idx_j, idx_i = np.triu_indices(W, k=1)
    
    C_i = windows[:, idx_i]
    C_j = windows[:, idx_j]
    
    diff = C_i - C_j
    sgn_diff = np.sign(diff)
    
    tau_numerator_raw = np.sum(sgn_diff, axis=1)
    
    tau_numerator_t = np.empty_like(tau_numerator_raw)
    tau_numerator_t[0] = 0.0
    tau_numerator_t[1:] = tau_numerator_raw[:-1]
    
    tau_denominator = 0.5 * W * (W - 1.0)
    Tau_t = tau_numerator_t / tau_denominator
    
    Tau_t = np.nan_to_num(Tau_t, nan=0.0, posinf=1.0, neginf=-1.0)
    Tau_t = np.clip(Tau_t, -1.0, 1.0)
    
    return pd.Series(Tau_t, index=index, name="kendall_tau_exhaustion")


def compute_point_29_override(
    raw_value: Optional[Union[pd.DataFrame, float]] = None,
    df: Optional[pd.DataFrame] = None,
    symbol: str = '',
    engine: Optional[BiasOverrideEngine] = None,
    W: Optional[int] = None,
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

    cfg = _load_point_29_config(engine)
    diagnostics = {"status": "applied", "config_used": dict(cfg)}

    w_val = W if W is not None else int(cfg["W"])

    try:
        if df_in is None:
            fallback_res = float(raw_val)
            if engine is not None:
                return engine.apply_override(point_id="29", raw_value=float(raw_val), override_value=fallback_res, df=df_in, symbol=symbol, diagnostics=diagnostics)
            return {"override": fallback_res, "diagnostics": diagnostics}

        if "close" not in df_in.columns:
            raise ValueError("Missing required column 'close' for Point 29.")
            
        result = compute_kendall_tau_momentum_exhaustion(
            close=df_in["close"],
            W=w_val
        )
        
        if engine is not None:
            final = engine.apply_override(
                point_id="29",
                raw_value=float(raw_val),
                override_value=float(result.iloc[-1]) if len(result) > 0 else float(raw_val),
                df=df_in,
                symbol=symbol,
                diagnostics=diagnostics
            )
            if isinstance(raw_value, (pd.Series, np.ndarray)):
                return pd.Series(np.full(len(df_in), final, dtype=float), index=df_in.index, name="kendall_tau_exhaustion")
            return final
            
        return {"override": result, "diagnostics": diagnostics}
    except Exception as e:
        _logger.error(f"[POINT_29] Non-Parametric Kendall's Tau calculation failed for {symbol}: {e}")
        fallback_res = pd.Series(0.0, index=df_in.index, name="kendall_tau_exhaustion") if df_in is not None else np.array([])
        if engine is not None:
            return engine.apply_override(
                point_id="29",
                raw_value=float(raw_val),
                override_value=0.0,
                df=df_in,
                symbol=symbol,
                error=str(e)
            )
        return {"override": fallback_res, "diagnostics": {"status": "failed", "error": str(e)}}