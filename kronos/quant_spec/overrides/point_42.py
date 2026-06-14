"""
Point 42: Uniform High-Low Range Truncation - Variance-Stabilized Normalized Range Estimator
"""

from __future__ import annotations

import logging
from typing import Union, Optional, Any, Dict

import numpy as np
import pandas as pd

from kronos.quant_spec.bias_override_engine import BiasOverrideEngine
from kronos.quant_spec.override_config_cache import get_cached_point_config_with_engine_fallback
from kronos.quant_spec.overrides.utils import compute_variance_stabilized_range as utils_compute_variance_stabilized_range

_logger = logging.getLogger("kronos.bias_override.point_42")

_DEFAULT_CONFIG = {
    "window": 20,
    "min_data_density": 100,
    "fallback_norm_range": 1.0,
    "epsilon": 1e-12
}


def _load_point_42_config(engine: Optional[BiasOverrideEngine] = None) -> Dict[str, Any]:
    cfg = get_cached_point_config_with_engine_fallback("point_42", engine)
    merged = dict(_DEFAULT_CONFIG)
    if cfg:
        merged.update(cfg)
    return merged


def compute_range_normalization(high: pd.Series, low: pd.Series, cfg: dict) -> dict:
    """
    Exposes Variance-Stabilized Normalized Range Estimator (Point 42).
    """
    n = min(len(high), len(low))
    min_density = cfg.get("min_data_density", _DEFAULT_CONFIG["min_data_density"])
    fallback_norm_range = cfg.get("fallback_norm_range", _DEFAULT_CONFIG["fallback_norm_range"])
    window = cfg.get("window", _DEFAULT_CONFIG["window"])

    if n < min_density:
        return {"normalized_range": fallback_norm_range, "quality_proxy": 0.5}

    try:
        nr = utils_compute_variance_stabilized_range(high, low, window)
        return {"normalized_range": float(nr), "quality_proxy": 0.7}
    except Exception as e:
        _logger.debug(f"Variance Stabilized Range calculation failed: {e}")
        return {"normalized_range": fallback_norm_range, "quality_proxy": 0.5}


def compute_point_42_override(
    raw_value: Optional[Union[pd.DataFrame, float]] = None,
    high: Optional[pd.Series] = None,
    low: Optional[pd.Series] = None,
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
        raw_val = float(_DEFAULT_CONFIG["fallback_norm_range"])
    else:
        df_in = df
        raw_val = float(raw_value) if raw_value is not None else float(_DEFAULT_CONFIG["fallback_norm_range"])

    cfg = _load_point_42_config(engine)
    diagnostics = {"status": "applied", "config_used": dict(cfg)}

    try:
        if df_in is not None:
            hi = high if high is not None else (df_in["high"] if "high" in df_in.columns else None)
            lo = low if low is not None else (df_in["low"] if "low" in df_in.columns else None)
        else:
            hi = high
            lo = low

        if hi is None or lo is None:
            raise ValueError("Missing high or low series for Point 42.")

        res_dict = compute_range_normalization(hi, lo, cfg)
        override_val = float(res_dict["normalized_range"])

        if engine is not None:
            return float(engine.apply_override(
                point_id="42",
                raw_value=raw_val,
                override_value=override_val,
                df=df_in,
                symbol=symbol,
                diagnostics=diagnostics
            ))
        return override_val

    except Exception as e:
        _logger.error(f"[POINT_42] Range Normalization failed for {symbol}: {e}")
        if engine is not None:
            return float(engine.apply_override(
                point_id="42",
                raw_value=raw_val,
                override_value=raw_val,
                df=df_in,
                symbol=symbol,
                error=str(e)
            ))
        return raw_val
