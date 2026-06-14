"""
Point 21: Order Book Depth Ignorance - Amihud Illiquidity Volume Impact Proxy
(Vectorized Implementation)
"""

from __future__ import annotations

import logging
from typing import Union, Optional, Any, Dict

import numpy as np
import pandas as pd

from kronos.quant_spec.bias_override_engine import BiasOverrideEngine
from kronos.quant_spec.override_config_cache import get_cached_point_config_with_engine_fallback

_logger = logging.getLogger("kronos.bias_override.point_21")

_DEFAULT_CONFIG = {
    "W": 24,
    "volume_col": "quote_asset_volume",
    "eps_scale": 1e-7,
    "eps_min": 1e-12,
    "epsilon": 1e-12
}


def _load_point_21_config(engine: Optional[BiasOverrideEngine] = None) -> Dict[str, Any]:
    cfg = get_cached_point_config_with_engine_fallback("point_21", engine)
    merged = dict(_DEFAULT_CONFIG)
    if cfg:
        merged.update(cfg)
    return merged


def compute_amihud_illiquidity_proxy(
    open_price: Union[pd.Series, np.ndarray],
    close_price: Union[pd.Series, np.ndarray],
    quote_volume: Union[pd.Series, np.ndarray],
    W: int = _DEFAULT_CONFIG["W"],
    eps_scale: float = _DEFAULT_CONFIG["eps_scale"],
    eps_min: float = _DEFAULT_CONFIG["eps_min"],
    eps: float = _DEFAULT_CONFIG["epsilon"]
) -> pd.Series:
    """
    Computes a strictly causal, dynamic Amihud Illiquidity proxy scaling real-time price impact.
    """
    is_series = isinstance(close_price, pd.Series)
    index = close_price.index if is_series else None
    
    O = np.asarray(open_price, dtype=float)
    C = np.asarray(close_price, dtype=float)
    Q = np.asarray(quote_volume, dtype=float)
    
    N = len(C)
    
    if N == 0:
        return pd.Series(dtype=float, index=index, name="amihud_illiquidity")
        
    O_safe = np.maximum(O, eps)
    C_safe = np.maximum(C, eps)
    
    abs_log_ret = np.abs(np.log(C_safe / O_safe))
    
    safe_ret_mean = np.mean(abs_log_ret) if N > 0 else 0.0
    safe_q_mean = np.mean(Q) if N > 0 else 1.0
    
    pad_abs_ret = np.pad(abs_log_ret, (W - 1, 0), mode='constant', constant_values=safe_ret_mean)
    pad_Q = np.pad(Q, (W - 1, 0), mode='constant', constant_values=safe_q_mean)
    
    windows_ret = np.lib.stride_tricks.sliding_window_view(pad_abs_ret, window_shape=W)
    windows_Q = np.lib.stride_tricks.sliding_window_view(pad_Q, window_shape=W)
    
    sum_abs_ret_raw = np.sum(windows_ret, axis=1)
    sum_Q_raw = np.sum(windows_Q, axis=1)
    
    std_Q_raw = np.std(windows_Q, axis=1, ddof=1)
    std_Q_raw = np.nan_to_num(std_Q_raw, nan=0.0)
    
    sum_abs_ret_t = np.empty_like(sum_abs_ret_raw)
    sum_Q_t = np.empty_like(sum_Q_raw)
    std_Q_t = np.empty_like(std_Q_raw)
    
    sum_abs_ret_t[0] = safe_ret_mean * W
    sum_Q_t[0] = safe_q_mean * W
    std_Q_t[0] = np.std(Q) if N > 0 else 1.0
    
    sum_abs_ret_t[1:] = sum_abs_ret_raw[:-1]
    sum_Q_t[1:] = sum_Q_raw[:-1]
    std_Q_t[1:] = std_Q_raw[:-1]
    
    epsilon_t = np.maximum(std_Q_t * eps_scale, eps_min)
    
    denominator = sum_Q_t + epsilon_t
    Lambda_t = sum_abs_ret_t / denominator
    
    Lambda_t = np.nan_to_num(Lambda_t, nan=0.0, posinf=0.0, neginf=0.0)
    
    return pd.Series(Lambda_t, index=index, name="amihud_illiquidity")


def compute_point_21_override(
    raw_value: Optional[Union[pd.DataFrame, float]] = None,
    df: Optional[pd.DataFrame] = None,
    symbol: str = '',
    engine: Optional[BiasOverrideEngine] = None,
    W: Optional[int] = None,
    volume_col: Optional[str] = None,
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

    cfg = _load_point_21_config(engine)
    diagnostics = {"status": "applied", "config_used": dict(cfg)}

    w_val = W if W is not None else int(cfg["W"])
    vol_col = volume_col if volume_col is not None else cfg["volume_col"]
    eps_scale = float(cfg["eps_scale"])
    eps_min = float(cfg["eps_min"])
    eps = float(cfg["epsilon"])

    try:
        if df_in is None:
            fallback_res = float(raw_val)
            if engine is not None:
                return engine.apply_override(point_id="21", raw_value=float(raw_val), override_value=fallback_res, df=df_in, symbol=symbol, diagnostics=diagnostics)
            return {"override": fallback_res, "diagnostics": diagnostics}

        col_to_use = vol_col if vol_col in df_in.columns else "volume"
        req_cols = ["open", "close", col_to_use]
        missing = [c for c in req_cols if c not in df_in.columns]
        
        if missing:
            raise ValueError(f"Missing required columns for Point 21: {missing}")
            
        result = compute_amihud_illiquidity_proxy(
            open_price=df_in["open"],
            close_price=df_in["close"],
            quote_volume=df_in[col_to_use],
            W=w_val,
            eps_scale=eps_scale,
            eps_min=eps_min,
            eps=eps
        )
        
        if engine is not None:
            final = engine.apply_override(
                point_id="21",
                raw_value=float(raw_val),
                override_value=float(result.iloc[-1]) if len(result) > 0 else float(raw_val),
                df=df_in,
                symbol=symbol,
                diagnostics=diagnostics
            )
            if isinstance(raw_value, (pd.Series, np.ndarray)):
                return pd.Series(np.full(len(df_in), final, dtype=float), index=df_in.index, name="amihud_illiquidity")
            return final
            
        return {"override": result, "diagnostics": diagnostics}
    except Exception as e:
        _logger.error(f"[POINT_21] Amihud Illiquidity Scaling failed for {symbol}: {e}")
        fallback_res = pd.Series(0.0, index=df_in.index, name="amihud_illiquidity") if df_in is not None else np.array([])
        if engine is not None:
            return engine.apply_override(
                point_id="21",
                raw_value=float(raw_val),
                override_value=0.0,
                df=df_in,
                symbol=symbol,
                error=str(e)
            )
        return {"override": fallback_res, "diagnostics": {"status": "failed", "error": str(e)}}