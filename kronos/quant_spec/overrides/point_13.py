"""
Point 13: Fixed Order Flow Proxy Splits - Trade-Intensity Weighted Imbalance (OFI)
(Vectorized Implementation)

Replaces crude symmetrical volume assumptions with a dynamic order flow intensity 
model. Scales net aggressor imbalances synchronously to log-transformed transaction density.
"""

from __future__ import annotations

import logging
from typing import Union, Optional, Any, Dict

import numpy as np
import pandas as pd
from kronos.quant_spec.bias_override_engine import BiasOverrideEngine
from kronos.quant_spec.override_config_cache import get_cached_point_config_with_engine_fallback

_logger = logging.getLogger("kronos.bias_override.point_13")

_DEFAULT_CONFIG = {
    "W_eps": 24,
    "eps_scale": 0.1,
    "eps_min": 1e-6,
    "volume_col": "volume",
    "taker_buy_vol_col": "taker_buy_base_asset_volume",
    "trade_count_col": "number_of_trades",
    "epsilon": 1e-12
}


def _load_point_13_config(engine: Optional[BiasOverrideEngine] = None) -> Dict[str, Any]:
    cfg = get_cached_point_config_with_engine_fallback("point_13", engine)
    merged = dict(_DEFAULT_CONFIG)
    if cfg:
        merged.update(cfg)
    return merged


def compute_trade_intensity_weighted_imbalance(
    volume: Union[pd.Series, np.ndarray],
    taker_buy_volume: Union[pd.Series, np.ndarray],
    trade_count: Union[pd.Series, np.ndarray],
    W_eps: int = _DEFAULT_CONFIG["W_eps"],
    eps_scale: float = _DEFAULT_CONFIG["eps_scale"],
    eps_min: float = _DEFAULT_CONFIG["eps_min"],
    eps: float = _DEFAULT_CONFIG["epsilon"]
) -> pd.Series:
    """
    Computes the Trade-Intensity Weighted Imbalance (OFI) metric natively across the matrix.
    """
    is_series = isinstance(volume, pd.Series)
    index = volume.index if is_series else None
    
    V_t = np.asarray(volume, dtype=float)
    TBV_t = np.asarray(taker_buy_volume, dtype=float)
    Count_t = np.asarray(trade_count, dtype=float)
    
    N = len(V_t)
    if N == 0:
        return pd.Series(dtype=float, index=index, name="trade_weighted_ofi")
        
    net_taker_volume = 2.0 * TBV_t - V_t
    safe_std = np.std(Count_t) if N > 0 else 1.0
    pad_count = np.pad(Count_t, (W_eps - 1, 0), mode='constant', constant_values=np.mean(Count_t))
    
    windows = np.lib.stride_tricks.sliding_window_view(pad_count, window_shape=W_eps)
    std_count = np.std(windows, axis=1, ddof=1)
    std_count = np.nan_to_num(std_count, nan=safe_std)
    
    eps_t = np.maximum(std_count * eps_scale, eps_min)
    V_safe = np.maximum(V_t, eps)
    density_ratio = V_safe / (Count_t + eps_t)
    
    OFI_t = net_taker_volume * np.log(density_ratio)
    OFI_t = np.nan_to_num(OFI_t, nan=0.0, posinf=0.0, neginf=0.0)
    
    return pd.Series(OFI_t, index=index, name="trade_weighted_ofi")


def compute_point_13_override(
    raw_value: Optional[Union[pd.DataFrame, float]] = None,
    df: Optional[pd.DataFrame] = None,
    symbol: str = '',
    engine: Optional[BiasOverrideEngine] = None,
    volume_col: Optional[str] = None,
    taker_buy_vol_col: Optional[str] = None,
    trade_count_col: Optional[str] = None,
    *args,
    **kwargs
) -> Union[Dict[str, Any], Any]:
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

    cfg = _load_point_13_config(engine)
    diagnostics = {"status": "applied", "config_used": dict(cfg)}

    vol_name = volume_col if volume_col is not None else cfg["volume_col"]
    tb_name = taker_buy_vol_col if taker_buy_vol_col is not None else cfg["taker_buy_vol_col"]
    tc_name = trade_count_col if trade_count_col is not None else cfg["trade_count_col"]
    
    w_eps_val = int(cfg["W_eps"])
    scale_val = float(cfg["eps_scale"])
    min_val = float(cfg["eps_min"])
    eps = float(cfg["epsilon"])

    try:
        if df_in is None:
            fallback_res = float(raw_val)
            if engine is not None:
                return engine.apply_override(point_id="13", raw_value=float(raw_val), override_value=fallback_res, df=df_in, symbol=symbol, diagnostics=diagnostics)
            return {"override": fallback_res, "diagnostics": diagnostics}

        req_cols = [vol_name, tb_name, tc_name]
        missing = [c for c in req_cols if c not in df_in.columns]
        
        if missing:
            raise ValueError(f"Missing required execution flow columns for Point 13: {missing}")
            
        result = compute_trade_intensity_weighted_imbalance(
            volume=df_in[vol_name],
            taker_buy_volume=df_in[tb_name],
            trade_count=df_in[tc_name],
            W_eps=w_eps_val,
            eps_scale=scale_val,
            eps_min=min_val,
            eps=eps
        )
        
        if engine is not None:
            final = engine.apply_override(
                point_id="13",
                raw_value=float(raw_val),
                override_value=float(result.iloc[-1]) if len(result) > 0 else float(raw_val),
                df=df_in,
                symbol=symbol,
                diagnostics=diagnostics
            )
            if isinstance(raw_value, (pd.Series, np.ndarray)):
                return pd.Series(np.full(len(df_in), final, dtype=float), index=df_in.index, name="trade_weighted_ofi")
            return final
            
        return {"override": result, "diagnostics": diagnostics}
    except Exception as e:
        _logger.error(f"[POINT_13] Trade-Intensity Weighted Imbalance calculation failed for {symbol}: {e}")
        fallback_res = pd.Series(0.0, index=df_in.index, name="trade_weighted_ofi") if df_in is not None else np.array([])
        if engine is not None:
            return engine.apply_override(
                point_id="13",
                raw_value=float(raw_val),
                override_value=0.0,
                df=df_in,
                symbol=symbol,
                error=str(e)
            )
        return {"override": fallback_res, "diagnostics": {"status": "failed", "error": str(e)}}
