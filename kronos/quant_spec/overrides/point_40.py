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





def compute_intra_bar_density(volume: pd.Series, time_elapsed_pct: pd.Series, cfg: dict) -> dict:
    """
    Exposes Causal Intra-Bar Volume Density Weighting (Point 40).
    """
    n = min(len(volume), len(time_elapsed_pct))
    min_density = cfg.get("min_data_density", 10)
    fallback_weight = cfg.get("fallback_weight", 0.5)
    window = cfg.get("window", 20)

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
        logger.error(f"[POINT_40] Override failed: {e}")
        _logger.debug(f"Intra-Bar Volume Density calculation failed: {e}")
        return {"density_weight": fallback_weight, "quality_proxy": 0.5}


def compute_point_40_override(
    df: pd.DataFrame,
    W_t: np.ndarray,
    epsilon_t: np.ndarray,
    symbol: str = '',
    **kwargs: Any
) -> pd.Series:
    engine = kwargs.get("engine")
    cfg = get_cached_point_config_with_engine_fallback("point_40", engine)

    if df is None or not isinstance(df, pd.DataFrame):
        raise ValueError(f"[POINT_40] df must be a valid DataFrame for {symbol}")

    _W = np.asarray(W_t)
    w_arr = np.full(len(df), float(_W.item() if _W.ndim == 0 else _W[-1])) if _W.ndim == 0 or len(_W) == 1 else _W.astype(np.float64)

    _eps = np.asarray(epsilon_t)
    eps_arr = np.full(len(df), float(_eps.item() if _eps.ndim == 0 else _eps[-1])) if _eps.ndim == 0 or len(_eps) == 1 else _eps.astype(np.float64)

    diagnostics = {"status": "applied"}
    diagnostics.update({
        "W_t_tail": float(w_arr[-1]) if len(w_arr) > 0 else None,
        "epsilon_t_tail": float(eps_arr[-1]) if len(eps_arr) > 0 else None,
        "input_target": "volume",
        "config_snapshot": dict(cfg)
    })

    try:
        vol_col = "volume"
        time_col = "time_elapsed_pct"
        if vol_col not in df.columns:
            raise ValueError(f"Missing required column '{vol_col}' for Point 40.")
        
        vol_series = df[vol_col]
        if time_col in df.columns:
            time_series = df[time_col]
        else:
            time_series = pd.Series(np.linspace(0.0, 1.0, len(df)), index=df.index, name="time_density_veto")

        res_dict = compute_intra_bar_density(vol_series, time_series, cfg)
        override_val = float(res_dict[kwargs.get('density_weight_col', cfg.get('density_weight_col', 'density_weight'))])
        
        result_series = pd.Series(override_val, index=df.index, name="intra_bar_density")

        if engine is not None:
            engine_res = engine.apply_override(
                point_id="40",
                raw_value=pd.Series(df[vol_col], index=df.index, name="raw_value"),
                override_value=result_series,
                df=df,
                symbol=symbol,
                diagnostics=diagnostics
            )
            return pd.Series(engine_res, index=df.index, name="intra_bar_density")
            
        return result_series

    except Exception as e:
        _logger.error(f"[POINT_40] Causal Intra-Bar Volume Density calculation failed for {symbol}: {e}")
        fallback_weight = float(cfg.get("fallback_weight", 0.5))
        fallback_res = pd.Series(fallback_weight, index=df.index, name="intra_bar_density")
        
        if engine is not None:
            engine.apply_override(
                point_id="40",
                raw_value=pd.Series(fallback_weight, index=df.index, name="override_value"),
                override_value=fallback_res,
                df=df,
                symbol=symbol,
                error=str(e)
            )
        return fallback_res
