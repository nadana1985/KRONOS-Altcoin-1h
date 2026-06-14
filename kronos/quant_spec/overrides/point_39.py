"""
Point 39: Rigid Sessional Periodicity Mapping - Discrete Fourier Transform (DFT) Dominant Cycle Extraction
"""

from __future__ import annotations

import logging
from typing import Union, Optional, Any, Dict

import numpy as np
import pandas as pd

from kronos.quant_spec.bias_override_engine import BiasOverrideEngine
from kronos.quant_spec.override_config_cache import get_cached_point_config_with_engine_fallback
from kronos.quant_spec.overrides.utils import compute_dft_dominant_cycle as utils_compute_dft_dominant_cycle

_logger = logging.getLogger("kronos.bias_override.point_39")

_DEFAULT_CONFIG = {
    "window": 288,
    "min_freq": 3,
    "min_data_density": 100,
    "fallback_period": 24,
    "epsilon": 1e-12
}


def _load_point_39_config(engine: Optional[BiasOverrideEngine] = None) -> Dict[str, Any]:
    cfg = get_cached_point_config_with_engine_fallback("point_39", engine)
    merged = dict(_DEFAULT_CONFIG)
    if cfg:
        merged.update(cfg)
    return merged


def compute_dft_dominant_cycle(volume: pd.Series, cfg: dict) -> dict:
    """
    Exposes DFT Dominant Cycle Extraction (Point 39).
    """
    n = len(volume)
    min_density = cfg.get("min_data_density", _DEFAULT_CONFIG["min_data_density"])
    fallback_period = cfg.get("fallback_period", _DEFAULT_CONFIG["fallback_period"])
    window = cfg.get("window", _DEFAULT_CONFIG["window"])
    min_freq = cfg.get("min_freq", _DEFAULT_CONFIG["min_freq"])

    if n < min_density:
        return {"dominant_period": fallback_period, "quality_proxy": 0.5}

    try:
        val = utils_compute_dft_dominant_cycle(
            volume=volume,
            window=window,
            min_freq=min_freq
        )
        return {"dominant_period": int(val), "quality_proxy": 0.7}
    except Exception as e:
        _logger.debug(f"DFT Dominant Cycle calculation failed: {e}")
        return {"dominant_period": fallback_period, "quality_proxy": 0.5}


def compute_point_39_override(
    raw_value: Optional[Union[pd.DataFrame, float]] = None,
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
        raw_val = float(_DEFAULT_CONFIG["fallback_period"])
    else:
        df_in = df
        raw_val = float(raw_value) if raw_value is not None else float(_DEFAULT_CONFIG["fallback_period"])

    cfg = _load_point_39_config(engine)
    diagnostics = {"status": "applied", "config_used": dict(cfg)}

    try:
        if df_in is not None:
            vol_col = "volume"
            if vol_col not in df_in.columns:
                raise ValueError(f"Missing volume column for Point 39.")
            vol_series = df_in[vol_col]
        else:
            if volume is None:
                raise ValueError("No volume data provided for Point 39.")
            vol_series = volume

        res_dict = compute_dft_dominant_cycle(vol_series, cfg)
        override_val = float(res_dict["dominant_period"])

        if engine is not None:
            return float(engine.apply_override(
                point_id="39",
                raw_value=raw_val,
                override_value=override_val,
                df=df_in,
                symbol=symbol,
                diagnostics=diagnostics
            ))
        return override_val

    except Exception as e:
        _logger.error(f"[POINT_39] DFT Dominant Cycle calculation failed for {symbol}: {e}")
        if engine is not None:
            return float(engine.apply_override(
                point_id="39",
                raw_value=raw_val,
                override_value=raw_val,
                df=df_in,
                symbol=symbol,
                error=str(e)
            ))
        return raw_val
