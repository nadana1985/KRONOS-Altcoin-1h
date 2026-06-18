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





def compute_dtw_alignment(series_a: pd.Series, series_b: pd.Series, cfg: dict) -> dict:
    """
    Exposes DTW Metric Alignment (Point 41).
    """
    n = min(len(series_a), len(series_b))
    min_density = cfg.get("min_data_density", 10)
    fallback_shift = cfg.get("fallback_shift", 0.0)
    max_shift = cfg.get("max_shift", 5)

    if n < min_density:
        return {"optimal_shift": fallback_shift, "quality_proxy": 0.5}

    try:
        shift = utils_compute_dtw_phase_shift(series_a, series_b, max_shift)
        return {"optimal_shift": int(shift), "quality_proxy": 0.7}
    except Exception as e:
        logger.error(f"[POINT_41] Override failed: {e}")
        _logger.debug(f"DTW Phase Shift calculation failed: {e}")
        return {"optimal_shift": fallback_shift, "quality_proxy": 0.5}


def compute_point_41_override(
    df: pd.DataFrame,
    W_t: np.ndarray,
    epsilon_t: np.ndarray,
    symbol: str = '',
    **kwargs: Any
) -> pd.Series:
    engine = kwargs.get("engine")
    cfg = get_cached_point_config_with_engine_fallback("point_41", engine)

    if df is None or not isinstance(df, pd.DataFrame):
        raise ValueError(f"[POINT_41] df must be a valid DataFrame for {symbol}")

    _W = np.asarray(W_t)
    w_arr = np.full(len(df), float(_W.item() if _W.ndim == 0 else _W[-1])) if _W.ndim == 0 or len(_W) == 1 else _W.astype(np.float64)

    _eps = np.asarray(epsilon_t)
    eps_arr = np.full(len(df), float(_eps.item() if _eps.ndim == 0 else _eps[-1])) if _eps.ndim == 0 or len(_eps) == 1 else _eps.astype(np.float64)

    diagnostics = {"status": "applied"}
    diagnostics.update({
        "W_t_tail": float(w_arr[-1]) if len(w_arr) > 0 else None,
        "epsilon_t_tail": float(eps_arr[-1]) if len(eps_arr) > 0 else None,
        "input_target_x": "close",
        "input_target_y": "volume",
        "config_snapshot": dict(cfg)
    })

    try:
        col_x = "close"
        col_y = "volume"
        
        if col_x not in df.columns or col_y not in df.columns:
            raise ValueError(f"Missing required columns ({col_x}, {col_y}) for Point 41.")
            
        s_a = df[col_x]
        s_b = df[col_y]

        res_dict = compute_dtw_alignment(s_a, s_b, cfg)
        override_val = float(res_dict[kwargs.get('optimal_shift_col', cfg.get('optimal_shift_col', 'optimal_shift'))])
        
        result_series = pd.Series(override_val, index=df.index, name="dtw_optimal_shift")

        if engine is not None:
            engine_res = engine.apply_override(
                point_id="41",
                raw_value=pd.Series(df[col_x], index=df.index, name="raw_value"),
                override_value=result_series,
                df=df,
                symbol=symbol,
                diagnostics=diagnostics
            )
            return pd.Series(engine_res, index=df.index, name="dtw_optimal_shift")
            
        return result_series

    except Exception as e:
        _logger.error(f"[POINT_41] DTW Alignment failed for {symbol}: {e}")
        fallback_shift = float(cfg.get("fallback_shift", 0.0))
        fallback_res = pd.Series(fallback_shift, index=df.index, name="dtw_optimal_shift")
        
        if engine is not None:
            engine.apply_override(
                point_id="41",
                raw_value=pd.Series(fallback_shift, index=df.index, name="override_value"),
                override_value=fallback_res,
                df=df,
                symbol=symbol,
                error=str(e)
            )
        return fallback_res
