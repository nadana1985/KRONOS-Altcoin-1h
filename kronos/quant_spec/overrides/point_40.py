"""
Point 40: Linear Rescaling of Incomplete Bars - Causal Intra-Bar Volume Density Weighting
"""

from __future__ import annotations

import logging
from typing import Union, Optional, Any, Dict

import numpy as np
import pandas as pd

from kronos.quant_spec.bias_override_engine import BiasOverrideEngine
from kronos.quant_spec.override_config_cache import get_cached_point_config_with_engine_fallback
from kronos.quant_spec.overrides.utils import compute_intra_bar_volume_density as utils_compute_intra_bar_volume_density

_logger = logging.getLogger("kronos.bias_override.point_40")

_DEFAULT_CONFIG = {
    "window": 50,
    "min_data_density": 100,
    "fallback_weight": 1.0,
    "epsilon": 1e-12
}


def _load_point_40_config(engine: Optional[BiasOverrideEngine] = None) -> Dict[str, Any]:
    cfg = get_cached_point_config_with_engine_fallback("point_40", engine)
    merged = dict(_DEFAULT_CONFIG)
    if cfg:
        merged.update(cfg)
    return merged


def compute_intra_bar_density(volume: pd.Series, time_elapsed_pct: pd.Series, cfg: dict) -> dict:
    """
    Exposes Causal Intra-Bar Volume Density Weighting (Point 40).
    """
    n = min(len(volume), len(time_elapsed_pct))
    min_density = cfg.get("min_data_density", _DEFAULT_CONFIG["min_data_density"])
    fallback_weight = cfg.get("fallback_weight", _DEFAULT_CONFIG["fallback_weight"])
    window = cfg.get("window", _DEFAULT_CONFIG["window"])

    if n < min_density:
        return {"density_weight": fallback_weight, "quality_proxy": 0.5}

    try:
        val = utils_compute_intra_bar_volume_density(
            volume=volume,
            time_elapsed_pct=time_elapsed_pct,
            window=window
        )
        return {"density_weight": float(val), "quality_proxy": 0.7}
    except Exception as e:
        _logger.debug(f"Intra-Bar Volume Density calculation failed: {e}")
        return {"density_weight": fallback_weight, "quality_proxy": 0.5}


def compute_point_40_override(
    raw_value: Optional[Union[pd.DataFrame, float]] = None,
    volume: Optional[pd.Series] = None,
    time_elapsed_pct: Optional[pd.Series] = None,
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
        raw_val = float(_DEFAULT_CONFIG["fallback_weight"])
    else:
        df_in = df
        raw_val = float(raw_value) if raw_value is not None else float(_DEFAULT_CONFIG["fallback_weight"])

    cfg = _load_point_40_config(engine)
    diagnostics = {"status": "applied", "config_used": dict(cfg)}

    try:
        if df_in is not None:
            vol_col = "volume"
            # time_elapsed_pct might be a derived column or passed via df_in
            time_col = "time_elapsed_pct"
            if vol_col not in df_in.columns:
                raise ValueError(f"Missing required column '{vol_col}' for Point 40.")
            vol_series = df_in[vol_col]
            # If time_elapsed_pct is not in df, construct a simple linear progression
            if time_col in df_in.columns:
                time_series = df_in[time_col]
            else:
                time_series = pd.Series(np.linspace(0.0, 1.0, len(df_in)), index=df_in.index)
        else:
            if volume is None:
                raise ValueError("No volume data provided for Point 40.")
            vol_series = volume
            if time_elapsed_pct is None:
                time_series = pd.Series(np.linspace(0.0, 1.0, len(volume)), index=volume.index)
            else:
                time_series = time_elapsed_pct

        res_dict = compute_intra_bar_density(vol_series, time_series, cfg)
        override_val = float(res_dict["density_weight"])

        if engine is not None:
            return float(engine.apply_override(
                point_id="40",
                raw_value=raw_val,
                override_value=override_val,
                df=df_in,
                symbol=symbol,
                diagnostics=diagnostics
            ))
        return override_val

    except Exception as e:
        _logger.error(f"[POINT_40] Causal Intra-Bar Volume Density calculation failed for {symbol}: {e}")
        if engine is not None:
            return float(engine.apply_override(
                point_id="40",
                raw_value=raw_val,
                override_value=raw_val,
                df=df_in,
                symbol=symbol,
                error=str(e)
            ))
        return raw_val
