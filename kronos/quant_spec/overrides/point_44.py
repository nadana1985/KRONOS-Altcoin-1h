"""
Point 44: Information-Weighted Rolling Operators
"""

from __future__ import annotations

import logging
from typing import Union, Optional, Any, Dict

import numpy as np
import pandas as pd

from kronos.quant_spec.bias_override_engine import BiasOverrideEngine
from kronos.quant_spec.override_config_cache import get_cached_point_config_with_engine_fallback
from kronos.quant_spec.overrides.utils import compute_information_weighted_rolling as utils_compute_information_weighted_rolling

_logger = logging.getLogger("kronos.bias_override.point_44")

_DEFAULT_CONFIG = {
    "window": 50,
    "min_data_density": 150,
    "fallback_weighted": 0.0,
    "epsilon": 1e-12
}


def _load_point_44_config(engine: Optional[BiasOverrideEngine] = None) -> Dict[str, Any]:
    cfg = get_cached_point_config_with_engine_fallback("point_44", engine)
    merged = dict(_DEFAULT_CONFIG)
    if cfg:
        merged.update(cfg)
    return merged


def compute_info_weighted_rolling(returns: pd.Series, entropy: pd.Series, cfg: dict) -> dict:
    """
    Exposes Information-Weighted Rolling Operators (Point 44).
    """
    n = min(len(returns), len(entropy))
    min_density = cfg.get("min_data_density", _DEFAULT_CONFIG["min_data_density"])
    fallback_weighted = cfg.get("fallback_weighted", _DEFAULT_CONFIG["fallback_weighted"])
    window = cfg.get("window", _DEFAULT_CONFIG["window"])

    if n < min_density:
        return {"weighted_value": fallback_weighted, "quality_proxy": 0.5}

    try:
        val = utils_compute_information_weighted_rolling(returns, entropy, window)
        return {"weighted_value": float(val), "quality_proxy": 0.7}
    except Exception as e:
        _logger.debug(f"Information Weighted Rolling failed: {e}")
        return {"weighted_value": fallback_weighted, "quality_proxy": 0.5}


def compute_point_44_override(
    raw_value: Optional[Union[pd.DataFrame, float]] = None,
    returns: Optional[pd.Series] = None,
    entropy: Optional[pd.Series] = None,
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
        raw_val = float(_DEFAULT_CONFIG["fallback_weighted"])
    else:
        df_in = df
        raw_val = float(raw_value) if raw_value is not None else float(_DEFAULT_CONFIG["fallback_weighted"])

    cfg = _load_point_44_config(engine)
    diagnostics = {"status": "applied", "config_used": dict(cfg)}

    try:
        if df_in is not None:
            rets = returns if returns is not None else (df_in["close"].pct_change() if "close" in df_in.columns else None)
            ent = entropy if entropy is not None else (df_in["shannon_entropy"] if "shannon_entropy" in df_in.columns else None)
        else:
            rets = returns
            ent = entropy

        if rets is None or ent is None:
            raise ValueError("Missing returns or entropy series for Point 44.")

        res_dict = compute_info_weighted_rolling(rets, ent, cfg)
        override_val = float(res_dict["weighted_value"])

        if engine is not None:
            return float(engine.apply_override(
                point_id="44",
                raw_value=raw_val,
                override_value=override_val,
                df=df_in,
                symbol=symbol,
                diagnostics=diagnostics
            ))
        return override_val

    except Exception as e:
        _logger.error(f"[POINT_44] Info-Weighted Rolling failed for {symbol}: {e}")
        if engine is not None:
            return float(engine.apply_override(
                point_id="44",
                raw_value=raw_val,
                override_value=raw_val,
                df=df_in,
                symbol=symbol,
                error=str(e)
            ))
        return raw_val