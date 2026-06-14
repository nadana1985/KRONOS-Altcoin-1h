"""
Point 41: Fixed Lookback Phase Shift Assumptions - Dynamic Time Warping (DTW) Metric Alignment
"""

from __future__ import annotations

import logging
from typing import Union, Optional, Any, Dict

import numpy as np
import pandas as pd

from kronos.quant_spec.bias_override_engine import BiasOverrideEngine
from kronos.quant_spec.override_config_cache import get_cached_point_config_with_engine_fallback
from kronos.quant_spec.overrides.utils import compute_dtw_phase_shift as utils_compute_dtw_phase_shift

_logger = logging.getLogger("kronos.bias_override.point_41")

_DEFAULT_CONFIG = {
    "max_shift": 50,
    "min_data_density": 300,
    "fallback_shift": 0,
    "epsilon": 1e-12
}


def _load_point_41_config(engine: Optional[BiasOverrideEngine] = None) -> Dict[str, Any]:
    cfg = get_cached_point_config_with_engine_fallback("point_41", engine)
    merged = dict(_DEFAULT_CONFIG)
    if cfg:
        merged.update(cfg)
    return merged


def compute_dtw_alignment(series_a: pd.Series, series_b: pd.Series, cfg: dict) -> dict:
    """
    Exposes DTW Metric Alignment (Point 41).
    """
    n = min(len(series_a), len(series_b))
    min_density = cfg.get("min_data_density", _DEFAULT_CONFIG["min_data_density"])
    fallback_shift = cfg.get("fallback_shift", _DEFAULT_CONFIG["fallback_shift"])
    max_shift = cfg.get("max_shift", _DEFAULT_CONFIG["max_shift"])

    if n < min_density:
        return {"optimal_shift": fallback_shift, "quality_proxy": 0.5}

    try:
        shift = utils_compute_dtw_phase_shift(series_a, series_b, max_shift)
        return {"optimal_shift": int(shift), "quality_proxy": 0.7}
    except Exception as e:
        _logger.debug(f"DTW Phase Shift calculation failed: {e}")
        return {"optimal_shift": fallback_shift, "quality_proxy": 0.5}


def compute_point_41_override(
    raw_value: Optional[Union[pd.DataFrame, float]] = None,
    series_a: Optional[pd.Series] = None,
    series_b: Optional[pd.Series] = None,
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
        raw_val = float(_DEFAULT_CONFIG["fallback_shift"])
    else:
        df_in = df
        raw_val = float(raw_value) if raw_value is not None else float(_DEFAULT_CONFIG["fallback_shift"])

    cfg = _load_point_41_config(engine)
    diagnostics = {"status": "applied", "config_used": dict(cfg)}

    try:
        # Determine series A and B
        if df_in is not None:
            s_a = series_a if series_a is not None else (df_in["close"] if "close" in df_in.columns else None)
            s_b = series_b if series_b is not None else (df_in["volume"] if "volume" in df_in.columns else None)
        else:
            s_a = series_a
            s_b = series_b

        if s_a is None or s_b is None:
            raise ValueError("Missing series_a or series_b for Point 41.")

        res_dict = compute_dtw_alignment(s_a, s_b, cfg)
        override_val = float(res_dict["optimal_shift"])

        if engine is not None:
            return float(engine.apply_override(
                point_id="41",
                raw_value=raw_val,
                override_value=override_val,
                df=df_in,
                symbol=symbol,
                diagnostics=diagnostics
            ))
        return override_val

    except Exception as e:
        _logger.error(f"[POINT_41] DTW Alignment failed for {symbol}: {e}")
        if engine is not None:
            return float(engine.apply_override(
                point_id="41",
                raw_value=raw_val,
                override_value=raw_val,
                df=df_in,
                symbol=symbol,
                error=str(e)
            ))
        return raw_val
