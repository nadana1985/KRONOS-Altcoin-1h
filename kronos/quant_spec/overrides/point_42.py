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
    min_density = cfg.get("min_data_density", 10)
    fallback_norm_range = cfg.get("fallback_norm_range", 1.0)
    window = cfg.get("window", 20)

    if n < min_density:
        return {"normalized_range": fallback_norm_range, "quality_proxy": 0.5}

    try:
        nr = utils_compute_variance_stabilized_range(high, low, window)
        return {"normalized_range": float(nr), "quality_proxy": 0.7}
    except Exception as e:
        logger.error(f"[POINT_42] Override failed: {e}")
        _logger.debug(f"Variance Stabilized Range calculation failed: {e}")
        return {"normalized_range": fallback_norm_range, "quality_proxy": 0.5}


def compute_point_42_override(
    df: pd.DataFrame,
    W_t: np.ndarray,
    epsilon_t: np.ndarray,
    symbol: str = '',
    **kwargs: Any
) -> pd.Series:
    engine = kwargs.get("engine")
    cfg = get_cached_point_config_with_engine_fallback("point_42", engine)

    if df is None or not isinstance(df, pd.DataFrame):
        raise ValueError(f"[POINT_42] df must be a valid DataFrame for {symbol}")

    _W = np.asarray(W_t)
    w_arr = np.full(len(df), float(_W.item() if _W.ndim == 0 else _W[-1])) if _W.ndim == 0 or len(_W) == 1 else _W.astype(np.float64)

    _eps = np.asarray(epsilon_t)
    eps_arr = np.full(len(df), float(_eps.item() if _eps.ndim == 0 else _eps[-1])) if _eps.ndim == 0 or len(_eps) == 1 else _eps.astype(np.float64)

    diagnostics = {"status": "applied"}
    diagnostics.update({
        "W_t_tail": float(w_arr[-1]) if len(w_arr) > 0 else None,
        "epsilon_t_tail": float(eps_arr[-1]) if len(eps_arr) > 0 else None,
        "input_target": "high_low_spread",
        "config_snapshot": dict(cfg)
    })

    try:
        if "high" not in df.columns or "low" not in df.columns:
            raise ValueError("Missing high or low series for Point 42.")
            
        hi = df[kwargs.get('high_col', cfg.get('high_col', 'high'))]
        lo = df[kwargs.get('low_col', cfg.get('low_col', 'low'))]

        res_dict = compute_range_normalization(hi, lo, cfg)
        override_val = float(res_dict[kwargs.get('normalized_range_col', cfg.get('normalized_range_col', 'normalized_range'))])
        
        result_series = pd.Series(override_val, index=df.index, name="normalized_range")

        if engine is not None:
            engine_res = engine.apply_override(
                point_id="42",
                raw_value=pd.Series(hi, index=df.index, name="raw_value"),
                override_value=result_series,
                df=df,
                symbol=symbol,
                diagnostics=diagnostics
            )
            return pd.Series(engine_res, index=df.index, name="normalized_range")
            
        return result_series

    except Exception as e:
        _logger.error(f"[POINT_42] Range Normalization failed for {symbol}: {e}")
        fallback_norm_range = float(cfg.get("fallback_norm_range", 1.0))
        fallback_res = pd.Series(fallback_norm_range, index=df.index, name="normalized_range")
        
        if engine is not None:
            engine.apply_override(
                point_id="42",
                raw_value=pd.Series(fallback_norm_range, index=df.index, name="override_value"),
                override_value=fallback_res,
                df=df,
                symbol=symbol,
                error=str(e)
            )
        return fallback_res
