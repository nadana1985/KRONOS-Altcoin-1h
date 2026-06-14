"""
Point 22: Linear Bid-Ask Absorption Scaling - Spread-Weighted Directional Delta Absorption
(Vectorized Implementation)
"""

from __future__ import annotations

import logging
from typing import Union, Optional, Any, Dict

import numpy as np
import pandas as pd

from kronos.quant_spec.bias_override_engine import BiasOverrideEngine
from kronos.quant_spec.override_config_cache import get_cached_point_config_with_engine_fallback

_logger = logging.getLogger("kronos.bias_override.point_22")

_DEFAULT_CONFIG = {
    "W_eps": 24,
    "volume_col": "volume",
    "taker_buy_vol_col": "taker_buy_base_asset_volume",
    "eps_scale": 1e-7,
    "eps_min": 1e-12,
    "epsilon": 1e-12
}


def _load_point_22_config(engine: Optional[BiasOverrideEngine] = None) -> Dict[str, Any]:
    cfg = get_cached_point_config_with_engine_fallback("point_22", engine)
    merged = dict(_DEFAULT_CONFIG)
    if cfg:
        merged.update(cfg)
    return merged


def compute_directional_delta_absorption(
    high: Union[pd.Series, np.ndarray],
    low: Union[pd.Series, np.ndarray],
    close: Union[pd.Series, np.ndarray],
    volume: Union[pd.Series, np.ndarray],
    taker_buy_volume: Union[pd.Series, np.ndarray],
    W_eps: int = _DEFAULT_CONFIG["W_eps"],
    eps_scale: float = _DEFAULT_CONFIG["eps_scale"],
    eps_min: float = _DEFAULT_CONFIG["eps_min"],
    eps: float = _DEFAULT_CONFIG["epsilon"]
) -> pd.Series:
    """
    Computes a fully vectorized, strictly bounded directional absorption indicator natively.
    """
    is_series = isinstance(close, pd.Series)
    index = close.index if is_series else None
    
    H = np.asarray(high, dtype=float)
    L = np.asarray(low, dtype=float)
    C = np.asarray(close, dtype=float)
    V_t = np.asarray(volume, dtype=float)
    IDV_t = np.asarray(taker_buy_volume, dtype=float)
    
    N = len(C)
    
    if N == 0:
        return pd.Series(dtype=float, index=index, name="delta_absorption")
        
    dist_bottom = C - L
    dist_top = H - C
    total_range = H - L
    
    maker_sell_vol = V_t - IDV_t
    
    safe_std = np.std(V_t) if N > 0 else 1.0
    
    pad_V = np.pad(V_t, (W_eps - 1, 0), mode='constant', constant_values=np.mean(V_t))
    windows = np.lib.stride_tricks.sliding_window_view(pad_V, window_shape=W_eps)
    std_V_raw = np.std(windows, axis=1, ddof=1)
    
    std_V_raw = np.nan_to_num(std_V_raw, nan=0.0)
    
    std_V_t = np.empty_like(std_V_raw)
    std_V_t[0] = safe_std
    std_V_t[1:] = std_V_raw[:-1]
    
    epsilon_t = np.maximum(std_V_t * eps_scale, eps_min)
    
    numerator = (IDV_t * dist_bottom) - (maker_sell_vol * dist_top)
    
    V_safe = np.maximum(V_t, eps)
    denominator = (total_range + epsilon_t) * V_safe
    
    Absorp_t = numerator / denominator
    
    Absorp_t = np.nan_to_num(Absorp_t, nan=0.0, posinf=1.0, neginf=-1.0)
    Absorp_t = np.clip(Absorp_t, -1.0, 1.0)
    
    return pd.Series(Absorp_t, index=index, name="delta_absorption")


def compute_point_22_override(
    raw_value: Optional[Union[pd.DataFrame, float]] = None,
    df: Optional[pd.DataFrame] = None,
    symbol: str = '',
    engine: Optional[BiasOverrideEngine] = None,
    volume_col: Optional[str] = None,
    taker_buy_vol_col: Optional[str] = None,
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

    cfg = _load_point_22_config(engine)
    diagnostics = {"status": "applied", "config_used": dict(cfg)}

    vol_name = volume_col if volume_col is not None else cfg["volume_col"]
    tb_name = taker_buy_vol_col if taker_buy_vol_col is not None else cfg["taker_buy_vol_col"]
    w_eps = int(cfg["W_eps"])
    eps_scale = float(cfg["eps_scale"])
    eps_min = float(cfg["eps_min"])
    eps = float(cfg["epsilon"])

    try:
        if df_in is None:
            fallback_res = float(raw_val)
            if engine is not None:
                return engine.apply_override(point_id="22", raw_value=float(raw_val), override_value=fallback_res, df=df_in, symbol=symbol, diagnostics=diagnostics)
            return {"override": fallback_res, "diagnostics": diagnostics}

        col_to_use = vol_name if vol_name in df_in.columns else "volume"
        tb_to_use = tb_name if tb_name in df_in.columns else "taker_buy_base_asset_volume"
        
        req_cols = ["high", "low", "close", col_to_use, tb_to_use]
        missing = [c for c in req_cols if c not in df_in.columns]
        
        if missing:
            raise ValueError(f"Missing required columns for Point 22: {missing}")
            
        result = compute_directional_delta_absorption(
            high=df_in["high"],
            low=df_in["low"],
            close=df_in["close"],
            volume=df_in[col_to_use],
            taker_buy_volume=df_in[tb_to_use],
            W_eps=w_eps,
            eps_scale=eps_scale,
            eps_min=eps_min,
            eps=eps
        )
        
        if engine is not None:
            final = engine.apply_override(
                point_id="22",
                raw_value=float(raw_val),
                override_value=float(result.iloc[-1]) if len(result) > 0 else float(raw_val),
                df=df_in,
                symbol=symbol,
                diagnostics=diagnostics
            )
            if isinstance(raw_value, (pd.Series, np.ndarray)):
                return pd.Series(np.full(len(df_in), final, dtype=float), index=df_in.index, name="delta_absorption")
            return final
            
        return {"override": result, "diagnostics": diagnostics}
    except Exception as e:
        _logger.error(f"[POINT_22] Spread-Weighted Directional Delta Absorption failed for {symbol}: {e}")
        fallback_res = pd.Series(0.0, index=df_in.index, name="delta_absorption") if df_in is not None else np.array([])
        if engine is not None:
            return engine.apply_override(
                point_id="22",
                raw_value=float(raw_val),
                override_value=0.0,
                df=df_in,
                symbol=symbol,
                error=str(e)
            )
        return {"override": fallback_res, "diagnostics": {"status": "failed", "error": str(e)}}