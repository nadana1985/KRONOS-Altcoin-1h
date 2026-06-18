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





def compute_wavelet_decomp(series: pd.Series, cfg: dict) -> dict:
    """
    Exposes Multiresolution Wavelet Decomposition (Point 43).
    """
    n = len(series)
    min_density = cfg.get("min_data_density", 10)
    fallback_ortho = cfg.get("fallback_orthogonality", 0.5)
    levels = cfg.get("levels", 3)

    if n < min_density:
        return {"energy_distribution": [1.0], "orthogonality_score": fallback_ortho, "quality_proxy": 0.5}

    try:
        result = utils_compute_wavelet_decomposition(series, levels)
        energy = result[kwargs.get('energy_col', cfg.get('energy_col', 'energy'))]
        # Orthogonality score: how evenly distributed the energy is
        if len(energy) > 1:
            uniform = 1.0 / len(energy)
            ortho = 1.0 - sum((e - uniform) ** 2 for e in energy) * len(energy)
        else:
            ortho = kwargs.get('ortho', cfg.get('ortho', 0.5))
        return {"energy_distribution": energy, "orthogonality_score": float(np.clip(ortho, 0, 1)), "quality_proxy": 0.7}
    except Exception as e:
        logger.error(f"[POINT_43] Override failed: {e}")
        _logger.debug(f"Wavelet decomposition failed: {e}")
        return {"energy_distribution": [1.0], "orthogonality_score": fallback_ortho, "quality_proxy": 0.5}


def compute_point_43_override(
    df: pd.DataFrame,
    W_t: np.ndarray,
    epsilon_t: np.ndarray,
    symbol: str = '',
    **kwargs: Any
) -> pd.Series:
    engine = kwargs.get("engine")
    cfg = get_cached_point_config_with_engine_fallback("point_43", engine)

    if df is None or not isinstance(df, pd.DataFrame):
        raise ValueError(f"[POINT_43] df must be a valid DataFrame for {symbol}")

    _W = np.asarray(W_t)
    w_arr = np.full(len(df), float(_W.item() if _W.ndim == 0 else _W[-1])) if _W.ndim == 0 or len(_W) == 1 else _W.astype(np.float64)

    _eps = np.asarray(epsilon_t)
    eps_arr = np.full(len(df), float(_eps.item() if _eps.ndim == 0 else _eps[-1])) if _eps.ndim == 0 or len(_eps) == 1 else _eps.astype(np.float64)

    diagnostics = {"status": "applied"}
    diagnostics.update({
        "W_t_tail": float(w_arr[-1]) if len(w_arr) > 0 else None,
        "epsilon_t_tail": float(eps_arr[-1]) if len(eps_arr) > 0 else None,
        "input_target": "close",
        "config_snapshot": dict(cfg)
    })

    try:
        if "close" not in df.columns:
            raise ValueError("Missing close series data for Point 43.")
            
        s = df[kwargs.get('close_col', cfg.get('close_col', 'close'))]

        res_dict = compute_wavelet_decomp(s, cfg)
        override_val = float(res_dict[kwargs.get('orthogonality_score_col', cfg.get('orthogonality_score_col', 'orthogonality_score'))])
        
        result_series = pd.Series(override_val, index=df.index, name="orthogonality_score")

        if engine is not None:
            engine_res = engine.apply_override(
                point_id="43",
                raw_value=pd.Series(s, index=df.index, name="raw_value"),
                override_value=result_series,
                df=df,
                symbol=symbol,
                diagnostics=diagnostics
            )
            return pd.Series(engine_res, index=df.index, name="orthogonality_score")
            
        return result_series

    except Exception as e:
        _logger.error(f"[POINT_43] Wavelet Decomposition failed for {symbol}: {e}")
        fallback_ortho = float(cfg.get("fallback_orthogonality", 0.5))
        fallback_res = pd.Series(fallback_ortho, index=df.index, name="orthogonality_score")
        
        if engine is not None:
            engine.apply_override(
                point_id="43",
                raw_value=pd.Series(fallback_ortho, index=df.index, name="override_value"),
                override_value=fallback_res,
                df=df,
                symbol=symbol,
                error=str(e)
            )
        return fallback_res
