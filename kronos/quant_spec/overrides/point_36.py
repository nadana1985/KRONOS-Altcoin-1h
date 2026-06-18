"""
Point 36: Symmetric Missing Data Imputation - Ornstein-Uhlenbeck Volatility-Preserving Stochastic Bridging
"""

from __future__ import annotations

import logging
from typing import Optional, Dict, Any, List, Union
import numpy as np
import pandas as pd

from kronos.quant_spec.bias_override_engine import BiasOverrideEngine
from kronos.quant_spec.override_config_cache import get_cached_point_config_with_engine_fallback
from kronos.quant_spec.overrides.utils import compute_ou_stochastic_bridge

_logger = logging.getLogger("kronos.bias_override.point_36")





def compute_point_36_override(
    df: pd.DataFrame,
    W_t: np.ndarray,
    epsilon_t: np.ndarray,
    symbol: str = '',
    **kwargs: Any
) -> pd.Series:
    """
    V5 OU Stochastic Bridge - Missing Data Imputation.
    """
    engine = kwargs.get("engine")
    cfg = get_cached_point_config_with_engine_fallback("point_36", engine)
    
    if df is None or not isinstance(df, pd.DataFrame):
        return pd.Series(dtype=np.float64, name="structural_break_veto")
        
    _W_t_arr = np.asarray(W_t)
        
    _eps_arr = np.asarray(epsilon_t)
        
    diagnostics = {"status": "applied"}
        
    diagnostics.update({
        
        "W_t_tail": float(_W_t_arr[-1]) if len(_W_t_arr.shape) > 0 and len(_W_t_arr) > 0 else float(np.mean(_W_t_arr)) if len(_W_t_arr.shape) > 0 else float(_W_t_arr),
        
        "epsilon_t_tail": float(_eps_arr[-1]) if len(_eps_arr.shape) > 0 and len(_eps_arr) > 0 else float(np.mean(_eps_arr)) if len(_eps_arr.shape) > 0 else float(_eps_arr),
        
        "input_target": kwargs.get("target_column", kwargs.get("history_proxy", kwargs.get("target_cols", "unknown"))),
        
        "config_snapshot": dict(cfg)
        
    })

    _W = np.asarray(W_t)
    w_arr = np.full(len(df), float(_W.item() if _W.ndim == 0 else _W[-1])) if _W.ndim == 0 or len(_W) == 1 else _W.astype(np.float64)

    _eps = np.asarray(epsilon_t)
    eps_arr = np.full(len(df), float(_eps.item() if _eps.ndim == 0 else _eps[-1])) if _eps.ndim == 0 or len(_eps) == 1 else _eps.astype(np.float64)

    theta_val = float(cfg.get("theta", eps_arr[-1] if len(eps_arr) > 0 else 0.5))
    sigma_scale_val = float(cfg.get("sigma_scale", 1.0))
    min_periods_val = int(cfg.get("min_periods", w_arr[-1] if len(w_arr) > 0 else 10))

    close_series = kwargs.get("close", df[kwargs.get('close_col', cfg.get('close_col', 'close'))] if "close" in df.columns else pd.Series(dtype=float))
    gaps = kwargs.get("gap_indices", [])

    try:
        if not gaps or len(close_series) < min_periods_val:
            return close_series
            
        filled_close = compute_ou_stochastic_bridge(
            close=close_series,
            gap_indices=gaps,
            theta=theta_val,
            sigma_scale=sigma_scale_val,
            min_periods=min_periods_val
        )
        
        override_val = pd.Series(filled_close, index=df.index, name="close")
        if engine is not None:
            engine_res = engine.apply_override(
                point_id="36",
                raw_value=pd.Series(close_series, index=df.index, name="raw_value"),
                override_value=override_val,
                df=df,
                symbol=symbol,
                diagnostics=diagnostics
            )
            override_val = pd.Series(engine_res, index=df.index, name="close")
                
        if "close" in df.columns:
            df[kwargs.get('close_col', cfg.get('close_col', 'close'))] = override_val
            
        return override_val
    except Exception as e:
        _logger.error(f"[POINT_36] OU Stochastic Bridge failed for {symbol}: {e}")
        filled_close = close_series.ffill().bfill() if len(close_series) > 0 else close_series
        if "close" in df.columns:
            df[kwargs.get('close_col', cfg.get('close_col', 'close'))] = filled_close
        return filled_close