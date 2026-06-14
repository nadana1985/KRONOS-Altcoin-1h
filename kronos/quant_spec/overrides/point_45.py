"""
Point 45: Symmetric Volume-Price Drift Adjustments - Asymmetric Copula-Based Dependent Transforms
"""

from __future__ import annotations

import logging
from typing import Union, Optional, Any, Dict

import numpy as np
import pandas as pd

from kronos.quant_spec.bias_override_engine import BiasOverrideEngine
from kronos.quant_spec.override_config_cache import get_cached_point_config_with_engine_fallback
from kronos.quant_spec.overrides.utils import compute_gumbel_copula_transform as utils_compute_gumbel_copula_transform

_logger = logging.getLogger("kronos.bias_override.point_45")

_DEFAULT_CONFIG = {
    "window": 100,
    "min_data_density": 300,
    "fallback_copula": 0.5,
    "epsilon": 1e-12
}


def _load_point_45_config(engine: Optional[BiasOverrideEngine] = None) -> Dict[str, Any]:
    cfg = get_cached_point_config_with_engine_fallback("point_45", engine)
    merged = dict(_DEFAULT_CONFIG)
    if cfg:
        merged.update(cfg)
    return merged


def compute_copula_transform(returns: pd.Series, volume: pd.Series, cfg: dict) -> dict:
    """
    Exposes Asymmetric Copula-Based Dependent Transforms (Point 45).
    """
    n = min(len(returns), len(volume))
    min_density = cfg.get("min_data_density", _DEFAULT_CONFIG["min_data_density"])
    fallback_copula = cfg.get("fallback_copula", _DEFAULT_CONFIG["fallback_copula"])
    window = cfg.get("window", _DEFAULT_CONFIG["window"])

    if n < min_density:
        return {"copula_value": fallback_copula, "quality_proxy": 0.5}

    try:
        val = utils_compute_gumbel_copula_transform(returns, volume, window)
        return {"copula_value": float(val), "quality_proxy": 0.7}
    except Exception as e:
        _logger.debug(f"Copula transform calculation failed: {e}")
        return {"copula_value": fallback_copula, "quality_proxy": 0.5}


def compute_point_45_override(
    raw_value: Optional[Union[pd.DataFrame, float]] = None,
    returns: Optional[pd.Series] = None,
    volume: Optional[pd.Series] = None,
    df: Optional[pd.DataFrame] = None,
    symbol: str = '',
    engine: Optional[BiasOverrideEngine] = None,
    **kwargs
) -> float:
    """
    Adapter for KRONOS V1-ALT BiasOverrideEngine.

    ACCESS PATTERN NOTE:
    Uses the Hybrid Pragmatic Standard for config access:
    - Direct subscripting cfg["key"] is preferred for internal paths as keys are guaranteed by the loader.
    - Low-level helpers called standalone use _DEFAULT_CONFIG references for isolated safety.
    """
    if isinstance(raw_value, pd.DataFrame):
        df_in = raw_value
        raw_val = float(_DEFAULT_CONFIG["fallback_copula"])
    else:
        df_in = df
        raw_val = float(raw_value) if raw_value is not None else float(_DEFAULT_CONFIG["fallback_copula"])

    cfg = _load_point_45_config(engine)
    diagnostics = {"status": "applied", "config_used": dict(cfg)}

    try:
        if df_in is not None:
            rets = returns if returns is not None else (df_in["close"].pct_change() if "close" in df_in.columns else None)
            vol = volume if volume is not None else (df_in["volume"] if "volume" in df_in.columns else None)
        else:
            rets = returns
            vol = volume

        if rets is None or vol is None:
            raise ValueError("Missing returns or volume series for Point 45.")

        res_dict = compute_copula_transform(rets, vol, cfg)
        override_val = float(res_dict["copula_value"])

        if engine is not None:
            return float(engine.apply_override(
                point_id="45",
                raw_value=raw_val,
                override_value=override_val,
                df=df_in,
                symbol=symbol,
                diagnostics=diagnostics
            ))
        return override_val

    except Exception as e:
        _logger.error(f"[POINT_45] Copula Transform failed for {symbol}: {e}")
        if engine is not None:
            return float(engine.apply_override(
                point_id="45",
                raw_value=raw_val,
                override_value=raw_val,
                df=df_in,
                symbol=symbol,
                error=str(e)
            ))
        return raw_val
