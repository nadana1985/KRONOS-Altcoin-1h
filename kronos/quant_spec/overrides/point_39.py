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





def compute_dft_dominant_cycle(volume: pd.Series, cfg: dict) -> dict:
    """
    Exposes DFT Dominant Cycle Extraction (Point 39).
    """
    n = len(volume)
    min_density = cfg.get("min_data_density", 10)
    fallback_period = cfg.get("fallback_period", 20)
    window = cfg.get("window", 20)
    min_freq = cfg.get("min_freq", 0.0)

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
        logger.error(f"[POINT_39] Override failed: {e}")
        _logger.debug(f"DFT Dominant Cycle calculation failed: {e}")
        return {"dominant_period": fallback_period, "quality_proxy": 0.5}


def compute_point_39_override(
    df: pd.DataFrame,
    W_t: np.ndarray,
    epsilon_t: np.ndarray,
    symbol: str = '',
    **kwargs: Any
) -> pd.Series:
    engine = kwargs.get("engine")
    cfg = get_cached_point_config_with_engine_fallback("point_39", engine)

    if df is None or not isinstance(df, pd.DataFrame):
        raise ValueError(f"[POINT_39] df must be a valid DataFrame for {symbol}")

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
        if vol_col not in df.columns:
            raise ValueError("Missing volume column for Point 39.")

        res_dict = compute_dft_dominant_cycle(df[vol_col], cfg)
        override_val = float(res_dict[kwargs.get('dominant_period_col', cfg.get('dominant_period_col', 'dominant_period'))])
        
        # Broadcast the scalar dominant period into the V5 expected series format
        result_series = pd.Series(override_val, index=df.index, name="dft_dominant_cycle")

        if engine is not None:
            engine_res = engine.apply_override(
                point_id="39",
                raw_value=pd.Series(df[vol_col], index=df.index, name="raw_value"),
                override_value=result_series,
                df=df,
                symbol=symbol,
                diagnostics=diagnostics
            )
            return pd.Series(engine_res, index=df.index, name="dft_dominant_cycle")
            
        return result_series

    except Exception as e:
        _logger.error(f"[POINT_39] DFT Dominant Cycle calculation failed for {symbol}: {e}")
        fallback_period = float(cfg.get("fallback_period", 20))
        fallback_res = pd.Series(fallback_period, index=df.index, name="dft_dominant_cycle")
        
        if engine is not None:
            engine.apply_override(
                point_id="39",
                raw_value=pd.Series(fallback_period, index=df.index, name="override_value"),
                override_value=fallback_res,
                df=df,
                symbol=symbol,
                error=str(e)
            )
        return fallback_res
