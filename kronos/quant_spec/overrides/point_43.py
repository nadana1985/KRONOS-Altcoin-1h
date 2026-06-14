"""
Point 43: Multi-Timeframe Integration Redundancy - Multiresolution Wavelet Decomposition
"""

from __future__ import annotations

import logging
from typing import Union, Optional, Any, Dict

import numpy as np
import pandas as pd

from kronos.quant_spec.bias_override_engine import BiasOverrideEngine
from kronos.quant_spec.override_config_cache import get_cached_point_config_with_engine_fallback
from kronos.quant_spec.overrides.utils import compute_wavelet_decomposition as utils_compute_wavelet_decomposition

_logger = logging.getLogger("kronos.bias_override.point_43")

_DEFAULT_CONFIG = {
    "levels": 3,
    "min_data_density": 300,
    "fallback_orthogonality": 0.5,
    "epsilon": 1e-12
}


def _load_point_43_config(engine: Optional[BiasOverrideEngine] = None) -> Dict[str, Any]:
    cfg = get_cached_point_config_with_engine_fallback("point_43", engine)
    merged = dict(_DEFAULT_CONFIG)
    if cfg:
        merged.update(cfg)
    return merged


def compute_wavelet_decomp(series: pd.Series, cfg: dict) -> dict:
    """
    Exposes Multiresolution Wavelet Decomposition (Point 43).
    """
    n = len(series)
    min_density = cfg.get("min_data_density", _DEFAULT_CONFIG["min_data_density"])
    fallback_ortho = cfg.get("fallback_orthogonality", _DEFAULT_CONFIG["fallback_orthogonality"])
    levels = cfg.get("levels", _DEFAULT_CONFIG["levels"])

    if n < min_density:
        return {"energy_distribution": [1.0], "orthogonality_score": fallback_ortho, "quality_proxy": 0.5}

    try:
        result = utils_compute_wavelet_decomposition(series, levels)
        energy = result["energy"]
        # Orthogonality score: how evenly distributed the energy is
        if len(energy) > 1:
            uniform = 1.0 / len(energy)
            ortho = 1.0 - sum((e - uniform) ** 2 for e in energy) * len(energy)
        else:
            ortho = 0.5
        return {"energy_distribution": energy, "orthogonality_score": float(np.clip(ortho, 0, 1)), "quality_proxy": 0.7}
    except Exception as e:
        _logger.debug(f"Wavelet decomposition failed: {e}")
        return {"energy_distribution": [1.0], "orthogonality_score": fallback_ortho, "quality_proxy": 0.5}


def compute_point_43_override(
    raw_value: Optional[Union[pd.DataFrame, float]] = None,
    series: Optional[pd.Series] = None,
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
        raw_val = float(_DEFAULT_CONFIG["fallback_orthogonality"])
    else:
        df_in = df
        raw_val = float(raw_value) if raw_value is not None else float(_DEFAULT_CONFIG["fallback_orthogonality"])

    cfg = _load_point_43_config(engine)
    diagnostics = {"status": "applied", "config_used": dict(cfg)}

    try:
        if df_in is not None:
            s = series if series is not None else (df_in["close"] if "close" in df_in.columns else None)
        else:
            s = series

        if s is None:
            raise ValueError("Missing series data for Point 43.")

        res_dict = compute_wavelet_decomp(s, cfg)
        override_val = float(res_dict["orthogonality_score"])

        if engine is not None:
            return float(engine.apply_override(
                point_id="43",
                raw_value=raw_val,
                override_value=override_val,
                df=df_in,
                symbol=symbol,
                diagnostics=diagnostics
            ))
        return override_val

    except Exception as e:
        _logger.error(f"[POINT_43] Wavelet Decomposition failed for {symbol}: {e}")
        if engine is not None:
            return float(engine.apply_override(
                point_id="43",
                raw_value=raw_val,
                override_value=raw_val,
                df=df_in,
                symbol=symbol,
                error=str(e)
            ))
        return raw_val
