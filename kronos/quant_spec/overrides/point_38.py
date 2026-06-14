"""
Point 38: Variance Suppression via Lag-Eliminated Averages - Microstructural Variance Trajectory Isolator
(Vectorized Implementation)
"""

from __future__ import annotations

import logging
from typing import Union, Optional, Any, Dict

import numpy as np
import pandas as pd

from kronos.quant_spec.bias_override_engine import BiasOverrideEngine
from kronos.quant_spec.override_config_cache import get_cached_point_config_with_engine_fallback

_logger = logging.getLogger("kronos.bias_override.point_38")

_DEFAULT_CONFIG = {
    "W": 24,
    "raw_close_col": "close",
    "epsilon": 1e-12
}


def _load_point_38_config(engine: Optional[BiasOverrideEngine] = None) -> Dict[str, Any]:
    cfg = get_cached_point_config_with_engine_fallback("point_38", engine)
    merged = dict(_DEFAULT_CONFIG)
    if cfg:
        merged.update(cfg)
    return merged


def compute_raw_microstructural_variance(
    raw_close: Union[pd.Series, np.ndarray],
    W: int = _DEFAULT_CONFIG["W"],
    eps: float = _DEFAULT_CONFIG["epsilon"]
) -> pd.Series:
    """
    Computes pure, unfiltered geometric variance strictly isolating true structural market risk explicitly.
    """
    is_series = isinstance(raw_close, pd.Series)
    index = raw_close.index if is_series else None
    
    C = np.asarray(raw_close, dtype=float)
    N = len(C)
    
    if N == 0:
        return pd.Series(dtype=float, index=index, name="raw_structural_variance")
        
    C_safe = np.maximum(C, eps)
    
    log_ret = np.zeros(N)
    log_ret[1:] = np.log(C_safe[1:] / C_safe[:-1])
    
    safe_mean = np.mean(log_ret) if N > 0 else 0.0
    pad_r = np.pad(log_ret, (W - 1, 0), mode='constant', constant_values=safe_mean)
    win_r_raw = np.lib.stride_tricks.sliding_window_view(pad_r, window_shape=W)
    
    win_r_t = np.empty_like(win_r_raw)
    win_r_t[0] = win_r_raw[0]
    win_r_t[1:] = win_r_raw[:-1]
    
    raw_variance_t = np.var(win_r_t, axis=1, ddof=1)
    raw_std_t = np.sqrt(np.maximum(raw_variance_t, 0.0))
    raw_std_t = np.nan_to_num(raw_std_t, nan=0.0)
    
    return pd.Series(raw_std_t, index=index, name="raw_structural_variance")


def compute_point_38_override(
    raw_value: Optional[Union[pd.DataFrame, float]] = None,
    df: Optional[pd.DataFrame] = None,
    symbol: str = '',
    engine: Optional[BiasOverrideEngine] = None,
    raw_close_col: Optional[str] = None,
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

    cfg = _load_point_38_config(engine)
    diagnostics = {"status": "applied", "config_used": dict(cfg)}

    col_name = raw_close_col if raw_close_col is not None else cfg["raw_close_col"]
    w_val = W if W is not None else int(cfg["W"])
    eps = float(cfg["epsilon"])

    try:
        if df_in is None:
            fallback_res = float(raw_val)
            if engine is not None:
                return engine.apply_override(point_id="38", raw_value=float(raw_val), override_value=fallback_res, df=df_in, symbol=symbol, diagnostics=diagnostics)
            return {"override": fallback_res, "diagnostics": diagnostics}

        col_to_use = col_name if col_name in df_in.columns else "close"
        if col_to_use not in df_in.columns:
            raise ValueError(f"Missing required raw target column '{col_name}' for Point 38.")
            
        result = compute_raw_microstructural_variance(
            raw_close=df_in[col_to_use],
            W=w_val,
            eps=eps
        )
        
        if engine is not None:
            final = engine.apply_override(
                point_id="38",
                raw_value=float(raw_val),
                override_value=float(result.iloc[-1]) if len(result) > 0 else float(raw_val),
                df=df_in,
                symbol=symbol,
                diagnostics=diagnostics
            )
            if isinstance(raw_value, (pd.Series, np.ndarray)):
                return pd.Series(np.full(len(df_in), final, dtype=float), index=df_in.index, name="raw_structural_variance")
            return final
            
        return {"override": result, "diagnostics": diagnostics}
    except Exception as e:
        _logger.error(f"[POINT_38] Raw Microstructural Variance Isolation failed for {symbol}: {e}")
        fallback_res = pd.Series(0.0, index=df_in.index, name="raw_structural_variance") if df_in is not None else np.array([])
        if engine is not None:
            return engine.apply_override(
                point_id="38",
                raw_value=float(raw_val),
                override_value=0.0,
                df=df_in,
                symbol=symbol,
                error=str(e)
            )
        return {"override": fallback_res, "diagnostics": {"status": "failed", "error": str(e)}}
