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





def compute_range_normalization(high: pd.Series, low: pd.Series, cfg: dict) -> dict:
    """
    Exposes Variance-Stabilized Normalized Range Estimator (Point 42).
    """
    n = min(len(high), len(low))
    min_density = kwargs["min_data_density"]
    fallback_norm_range = kwargs["fallback_norm_range"]
    window = kwargs["window"]

    if n < min_density:
        return {"normalized_range": fallback_norm_range, "quality_proxy": 0.5}

    try:
        nr = utils_compute_variance_stabilized_range(high, low, window)
        return {"normalized_range": float(nr), "quality_proxy": 0.7}
    except Exception as e:
        _logger.debug(f"Variance Stabilized Range calculation failed: {e}")
        return {"normalized_range": fallback_norm_range, "quality_proxy": 0.5}


def compute_point_42_override(
    df: pd.DataFrame,
    W_t: np.ndarray,
    epsilon_t: np.ndarray,
    symbol: str = '',
    **kwargs: Any
) -> pd.Series:
    """
    Adapter for KRONOS V1-ALT BiasOverrideEngine.

    ACCESS PATTERN NOTE:
    Uses the Hybrid Pragmatic Standard for config access:
    - Direct subscripting cfg["key"] is preferred for internal paths as keys are guaranteed by the loader.
    - Low-level helpers called standalone use _DEFAULT_CONFIG references for isolated safety.
    """
    w_arr = np.asarray(W_t, dtype=np.float64)
    eps_arr = np.asarray(epsilon_t, dtype=np.float64)
    raw_value = df

    if isinstance(raw_value, pd.DataFrame):
        df_in = raw_value
        raw_val = float(kwargs["fallback_norm_range"])
    else:
        df_in = df
        raw_val = float(raw_value) if raw_value is not None else float(kwargs["fallback_norm_range"])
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
