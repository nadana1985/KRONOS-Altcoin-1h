"""
Point 45: Symmetric Volume-Price Drift Adjustments - Asymmetric Copula-Based Dependent Transforms
"""

from __future__ import annotations

import logging
from typing import Union, Optional, Any, Dict

import numpy as np
import pandas as pd

from kronos.quant_spec.bias_override_engine import BiasOverrideEngine
from kronos.quant_spec.override_config_cache import get_cached_point_config_with_engine_fallback
from kronos.quant_spec.overrides.utils import compute_gumbel_copula_transform as utils_compute_gumbel_copula_transform

_logger = logging.getLogger("kronos.bias_override.point_45")





def compute_copula_transform(returns: pd.Series, volume: pd.Series, cfg: dict) -> dict:
    """
    Exposes Asymmetric Copula-Based Dependent Transforms (Point 45).
    """
    n = min(len(returns), len(volume))
    min_density = cfg.get("min_data_density", 10)
    fallback_copula = cfg.get("fallback_copula", 0.5)
    window = cfg.get("window", 20)

    if n < min_density:
        return {"copula_value": fallback_copula, "quality_proxy": 0.5}

    try:
        val = utils_compute_gumbel_copula_transform(returns, volume, window)
        return {"copula_value": float(val), "quality_proxy": 0.7}
    except Exception as e:
        logger.error(f"[POINT_45] Override failed: {e}")
        _logger.debug(f"Copula transform calculation failed: {e}")
        return {"copula_value": fallback_copula, "quality_proxy": 0.5}


def compute_point_45_override(
    df: pd.DataFrame,
    W_t: np.ndarray,
    epsilon_t: np.ndarray,
    symbol: str = '',
    **kwargs: Any
) -> pd.Series:
    engine = kwargs.get("engine")
    cfg = get_cached_point_config_with_engine_fallback("point_45", engine)

    if df is None or not isinstance(df, pd.DataFrame):
        raise ValueError(f"[POINT_45] df must be a valid DataFrame for {symbol}")

    _W = np.asarray(W_t)
    w_arr = np.full(len(df), float(_W.item() if _W.ndim == 0 else _W[-1])) if _W.ndim == 0 or len(_W) == 1 else _W.astype(np.float64)

    _eps = np.asarray(epsilon_t)
    eps_arr = np.full(len(df), float(_eps.item() if _eps.ndim == 0 else _eps[-1])) if _eps.ndim == 0 or len(_eps) == 1 else _eps.astype(np.float64)

    diagnostics = {"status": "applied"}
    diagnostics.update({
        "W_t_tail": float(w_arr[-1]) if len(w_arr) > 0 else None,
        "epsilon_t_tail": float(eps_arr[-1]) if len(eps_arr) > 0 else None,
        "input_target": "close_returns",
        "config_snapshot": dict(cfg)
    })

    try:
        if "close" not in df.columns or "volume" not in df.columns:
            raise ValueError("Missing close or volume series for Point 45.")
            
        rets = df[kwargs.get('close_col', cfg.get('close_col', 'close'))].pct_change().fillna(0.0)
        vol = df[kwargs.get('volume_col', cfg.get('volume_col', 'volume'))]

        res_dict = compute_copula_transform(rets, vol, cfg)
        override_val = float(res_dict[kwargs.get('copula_value_col', cfg.get('copula_value_col', 'copula_value'))])
        
        result_series = pd.Series(override_val, index=df.index, name="copula_transform")

        if engine is not None:
            engine_res = engine.apply_override(
                point_id="45",
                raw_value=pd.Series(rets, index=df.index, name="raw_value"),
                override_value=result_series,
                df=df,
                symbol=symbol,
                diagnostics=diagnostics
            )
            return pd.Series(engine_res, index=df.index, name="copula_transform")
            
        return result_series

    except Exception as e:
        _logger.error(f"[POINT_45] Copula Transform failed for {symbol}: {e}")
        fallback_copula = float(cfg.get("fallback_copula", 0.5))
        fallback_res = pd.Series(fallback_copula, index=df.index, name="copula_transform")
        
        if engine is not None:
            engine.apply_override(
                point_id="45",
                raw_value=pd.Series(fallback_copula, index=df.index, name="override_value"),
                override_value=fallback_res,
                df=df,
                symbol=symbol,
                error=str(e)
            )
        return fallback_res
