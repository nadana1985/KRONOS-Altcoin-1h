"""
Point 36: Symmetric Missing Data Imputation - Ornstein-Uhlenbeck Volatility-Preserving Stochastic Bridging
"""

from __future__ import annotations

import logging
from typing import Optional, Dict, Any, List, Union
import numpy as np
import pandas as pd

from kronos.quant_spec.bias_override_engine import BiasOverrideEngine
from kronos.quant_spec.override_config_cache import get_cached_point_config_with_engine_fallback
from kronos.quant_spec.overrides.utils import compute_ou_stochastic_bridge

_logger = logging.getLogger("kronos.bias_override.point_36")

_DEFAULT_CONFIG = {
    "theta": 0.15,
    "sigma_scale": 1.0,
    "min_periods": 20,
    "epsilon": 1e-12
}


def _load_point_36_config(engine: Optional[BiasOverrideEngine] = None) -> Dict[str, Any]:
    cfg = get_cached_point_config_with_engine_fallback("point_36", engine)
    merged = dict(_DEFAULT_CONFIG)
    if cfg:
        merged.update(cfg)
    return merged


def compute_point_36_override(
    fill_raw: Optional[Union[pd.DataFrame, float]] = None,
    close: Optional[pd.Series] = None,
    gap_indices: Optional[List[Any]] = None,
    df: Optional[pd.DataFrame] = None,
    symbol: str = '',
    engine: Optional[BiasOverrideEngine] = None,
    *args,
    **kwargs
) -> pd.Series:
    """
    Adapter for KRONOS V1-ALT BiasOverrideEngine.
    
    ACCESS PATTERN NOTE:
    Uses the Hybrid Pragmatic Standard for config access:
    - Direct subscripting cfg["key"] is preferred for internal paths as keys are guaranteed by the loader.
    - Low-level helpers called standalone use _DEFAULT_CONFIG references for isolated safety.
    """
    if isinstance(fill_raw, pd.DataFrame):
        df_in = fill_raw
        raw_val = 0.0
    else:
        df_in = df
        raw_val = fill_raw if fill_raw is not None else 0.0

    cfg = _load_point_36_config(engine)
    diagnostics = {"status": "applied", "config_used": dict(cfg)}

    theta_val = float(cfg["theta"])
    sigma_scale_val = float(cfg["sigma_scale"])
    min_periods_val = int(cfg["min_periods"])

    close_series = close if close is not None else (df_in["close"] if df_in is not None and "close" in df_in.columns else pd.Series(dtype=float))
    gaps = gap_indices if gap_indices is not None else []

    try:
        if df_in is None and close is None:
            fallback_res = pd.Series(dtype=float)
            if engine is not None:
                return engine.apply_override(point_id="36", raw_value=close_series, override_value=fallback_res, df=df_in, symbol=symbol, diagnostics=diagnostics)
            return fallback_res

        if not gaps or len(close_series) < min_periods_val:
            return close_series
            
        filled_close = compute_ou_stochastic_bridge(
            close=close_series,
            gap_indices=gaps,
            theta=theta_val,
            sigma_scale=sigma_scale_val,
            min_periods=min_periods_val
        )
        
        override_val = filled_close
        if engine is not None:
            override_val = engine.apply_override(
                point_id="36",
                raw_value=close_series,
                override_value=filled_close,
                df=df_in,
                symbol=symbol,
                diagnostics=diagnostics
            )
                
        if df_in is not None and "close" in df_in.columns:
            df_in["close"] = override_val
            
        return override_val
    except Exception as e:
        _logger.error(f"[POINT_36] OU Stochastic Bridge failed for {symbol}: {e}")
        filled_close = close_series.ffill().bfill() if len(close_series) > 0 else close_series
        if df_in is not None and "close" in df_in.columns:
            df_in["close"] = filled_close
        return filled_close