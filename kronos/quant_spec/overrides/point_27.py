"""
Point 27: Static Order Slicing Metrics - Power-Law Slicing Exponent Estimator
(Vectorized Implementation)
"""

from __future__ import annotations

import logging
from typing import Union, Optional, Any, Dict

import numpy as np
import pandas as pd

from kronos.quant_spec.bias_override_engine import BiasOverrideEngine
from kronos.quant_spec.override_config_cache import get_cached_point_config_with_engine_fallback

_logger = logging.getLogger("kronos.bias_override.point_27")

_DEFAULT_CONFIG = {
    "W": 24,
    "volume_col": "volume",
    "trade_count_col": "number_of_trades",
    "epsilon": 1e-12
}


def _load_point_27_config(engine: Optional[BiasOverrideEngine] = None) -> Dict[str, Any]:
    cfg = get_cached_point_config_with_engine_fallback("point_27", engine)
    merged = dict(_DEFAULT_CONFIG)
    if cfg:
        merged.update(cfg)
    return merged


def compute_power_law_slicing_exponent(
    volume: Union[pd.Series, np.ndarray],
    trade_count: Union[pd.Series, np.ndarray],
    W: int = _DEFAULT_CONFIG["W"],
    eps: float = _DEFAULT_CONFIG["epsilon"]
) -> pd.Series:
    """
    Computes continuous Pareto tail parameters modeling real-time institutional execution natively.
    """
    is_series = isinstance(volume, pd.Series)
    index = volume.index if is_series else None
    
    V_t = np.asarray(volume, dtype=float)
    Count_t = np.asarray(trade_count, dtype=float)
    
    N = len(V_t)
    
    if N == 0:
        return pd.Series(dtype=float, index=index, name="power_law_exponent")
        
    Count_safe = np.maximum(Count_t, eps)
    S_bar = V_t / Count_safe
    S_bar_safe = np.maximum(S_bar, eps)
    
    safe_mean = np.mean(S_bar_safe) if N > 0 else 1.0
    pad_S = np.pad(S_bar_safe, (W - 1, 0), mode='constant', constant_values=safe_mean)
    windows = np.lib.stride_tricks.sliding_window_view(pad_S, window_shape=W)
    
    S_min_raw = np.min(windows, axis=1, keepdims=True)
    S_min_safe = np.maximum(S_min_raw, eps)
    
    log_ratio_windows = np.log(windows / S_min_safe)
    sum_log_raw = np.sum(log_ratio_windows, axis=1)
    
    sum_log_safe = np.maximum(sum_log_raw, eps)
    alpha_raw = W / sum_log_safe
    
    alpha_t = np.empty_like(alpha_raw)
    alpha_t[0] = np.mean(alpha_raw) if N > 0 else 1.0
    alpha_t[1:] = alpha_raw[:-1]
    
    alpha_t = np.nan_to_num(alpha_t, nan=1.0, posinf=1e6, neginf=1.0)
    
    return pd.Series(alpha_t, index=index, name="power_law_exponent")


def compute_point_27_override(
    raw_value: Optional[Union[pd.DataFrame, float]] = None,
    df: Optional[pd.DataFrame] = None,
    symbol: str = '',
    engine: Optional[BiasOverrideEngine] = None,
    volume_col: Optional[str] = None,
    trade_count_col: Optional[str] = None,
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
        raw_val = 1.0
    else:
        df_in = df
        raw_val = raw_value if raw_value is not None else 1.0

    cfg = _load_point_27_config(engine)
    diagnostics = {"status": "applied", "config_used": dict(cfg)}

    vol_name = volume_col if volume_col is not None else cfg["volume_col"]
    tc_name = trade_count_col if trade_count_col is not None else cfg["trade_count_col"]
    w_val = W if W is not None else int(cfg["W"])
    eps = float(cfg["epsilon"])

    try:
        if df_in is None:
            fallback_res = float(raw_val)
            if engine is not None:
                return engine.apply_override(point_id="27", raw_value=float(raw_val), override_value=fallback_res, df=df_in, symbol=symbol, diagnostics=diagnostics)
            return {"override": fallback_res, "diagnostics": diagnostics}

        actual_vol = vol_name if vol_name in df_in.columns else ("volume" if "volume" in df_in.columns else None)
        actual_cnt = tc_name if tc_name in df_in.columns else ("number_of_trades" if "number_of_trades" in df_in.columns else ("count" if "count" in df_in.columns else None))
        
        if actual_vol is None or actual_cnt is None:
            raise ValueError(f"Missing required columns for Point 27: volume_col={vol_name}, trade_count_col={tc_name}")
            
        result = compute_power_law_slicing_exponent(
            volume=df_in[actual_vol],
            trade_count=df_in[actual_cnt],
            W=w_val,
            eps=eps
        )
        
        if engine is not None:
            final = engine.apply_override(
                point_id="27",
                raw_value=float(raw_val),
                override_value=float(result.iloc[-1]) if len(result) > 0 else float(raw_val),
                df=df_in,
                symbol=symbol,
                diagnostics=diagnostics
            )
            if isinstance(raw_value, (pd.Series, np.ndarray)):
                return pd.Series(np.full(len(df_in), final, dtype=float), index=df_in.index, name="power_law_exponent")
            return final
            
        return {"override": result, "diagnostics": diagnostics}
    except Exception as e:
        _logger.error(f"[POINT_27] Power-Law Slicing Exponent Extraction failed for {symbol}: {e}")
        fallback_res = pd.Series(1.0, index=df_in.index, name="power_law_exponent") if df_in is not None else np.array([])
        if engine is not None:
            return engine.apply_override(
                point_id="27",
                raw_value=float(raw_val),
                override_value=1.0,
                df=df_in,
                symbol=symbol,
                error=str(e)
            )
        return {"override": fallback_res, "diagnostics": {"status": "failed", "error": str(e)}}
