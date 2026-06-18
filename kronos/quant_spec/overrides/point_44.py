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





def compute_info_weighted_rolling(returns: pd.Series, entropy: pd.Series, cfg: dict) -> dict:
    """
    Exposes Information-Weighted Rolling Operators (Point 44).
    """
    n = min(len(returns), len(entropy))
    min_density = cfg.get("min_data_density", 10)
    fallback_weighted = cfg.get("fallback_weighted", 0.5)
    window = cfg.get("window", 20)

    if n < min_density:
        return {"weighted_value": fallback_weighted, "quality_proxy": 0.5}

    try:
        val = utils_compute_information_weighted_rolling(returns, entropy, window)
        return {"weighted_value": float(val), "quality_proxy": 0.7}
    except Exception as e:
        logger.error(f"[POINT_44] Override failed: {e}")
        _logger.debug(f"Information Weighted Rolling failed: {e}")
        return {"weighted_value": fallback_weighted, "quality_proxy": 0.5}


def compute_point_44_override(
    df: pd.DataFrame,
    W_t: np.ndarray,
    epsilon_t: np.ndarray,
    symbol: str = '',
    **kwargs: Any
) -> pd.Series:
    engine = kwargs.get("engine")
    cfg = get_cached_point_config_with_engine_fallback("point_44", engine)

    if df is None or not isinstance(df, pd.DataFrame):
        raise ValueError(f"[POINT_44] df must be a valid DataFrame for {symbol}")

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
        if "close" not in df.columns:
            raise ValueError("Missing close series for Point 44 returns calculation.")
            
        rets = df[kwargs.get('close_col', cfg.get('close_col', 'close'))].pct_change().fillna(0.0)
        ent = df[kwargs.get('shannon_entropy_col', cfg.get('shannon_entropy_col', 'shannon_entropy'))] if "shannon_entropy" in df.columns else pd.Series(1.0, index=df.index, name="override_value")

        res_dict = compute_info_weighted_rolling(rets, ent, cfg)
        override_val = float(res_dict[kwargs.get('weighted_value_col', cfg.get('weighted_value_col', 'weighted_value'))])
        
        result_series = pd.Series(override_val, index=df.index, name="information_weighted_value")

        if engine is not None:
            engine_res = engine.apply_override(
                point_id="44",
                raw_value=pd.Series(rets, index=df.index, name="raw_value"),
                override_value=result_series,
                df=df,
                symbol=symbol,
                diagnostics=diagnostics
            )
            return pd.Series(engine_res, index=df.index, name="information_weighted_value")
            
        return result_series

    except Exception as e:
        _logger.error(f"[POINT_44] Info-Weighted Rolling failed for {symbol}: {e}")
        fallback_weighted = float(cfg.get("fallback_weighted", 0.5))
        fallback_res = pd.Series(fallback_weighted, index=df.index, name="information_weighted_value")
        
        if engine is not None:
            engine.apply_override(
                point_id="44",
                raw_value=pd.Series(fallback_weighted, index=df.index, name="override_value"),
                override_value=fallback_res,
                df=df,
                symbol=symbol,
                error=str(e)
            )
        return fallback_res