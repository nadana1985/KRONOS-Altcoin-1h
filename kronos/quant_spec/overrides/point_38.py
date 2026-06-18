"""
Point 38: Variance Suppression via Lag-Eliminated Averages - Microstructural Variance Trajectory Isolator
(Vectorized Implementation)
"""

from __future__ import annotations

import logging
from typing import Union, Optional, Any, Dict

import numpy as np
import pandas as pd

from kronos.quant_spec.bias_override_engine import BiasOverrideEngine
from kronos.quant_spec.override_config_cache import get_cached_point_config_with_engine_fallback

_logger = logging.getLogger("kronos.bias_override.point_38")





def compute_raw_microstructural_variance(
    raw_close: Union[pd.Series, np.ndarray],
    W: int = None,
    eps: float = None
) -> pd.Series:
    """
    Computes pure, unfiltered geometric variance strictly isolating true structural market risk explicitly.
    """
    is_series = isinstance(raw_close, pd.Series)
    index = raw_close.index if is_series else None
    
    C = np.asarray(raw_close, dtype=float)
    N = len(C)
    
    if N == 0:
        return pd.Series(dtype=float, index=index, name="raw_structural_variance")
        
    C_safe = np.maximum(C, eps)
    
    log_ret = np.zeros(N)
    log_ret[1:] = np.log(C_safe[1:] / C_safe[:-1])
    
    safe_mean = np.mean(log_ret) if N > 0 else 0.0
    pad_r = np.pad(log_ret, (W - 1, 0), mode='constant', constant_values=safe_mean)
    win_r_raw = np.lib.stride_tricks.sliding_window_view(pad_r, window_shape=W)
    
    win_r_t = np.empty_like(win_r_raw)
    win_r_t[0] = win_r_raw[0]
    win_r_t[1:] = win_r_raw[:-1]
    
    raw_variance_t = np.var(win_r_t, axis=1, ddof=1)
    raw_std_t = np.sqrt(np.maximum(raw_variance_t, 0.0))
    raw_std_t = np.nan_to_num(raw_std_t, nan=0.0)
    
    return pd.Series(raw_std_t, index=index, name="raw_structural_variance")


def compute_point_38_override(
    df: pd.DataFrame,
    W_t: np.ndarray,
    epsilon_t: np.ndarray,
    symbol: str = '',
    **kwargs: Any
) -> pd.Series:
    engine = kwargs.get("engine")
    cfg = get_cached_point_config_with_engine_fallback("point_38", engine)

    if df is None or not isinstance(df, pd.DataFrame):
        raise ValueError(f"[POINT_38] df must be a valid DataFrame for {symbol}")

    _W = np.asarray(W_t)
    w_arr = np.full(len(df), float(_W.item() if _W.ndim == 0 else _W[-1])) if _W.ndim == 0 or len(_W) == 1 else _W.astype(np.float64)

    _eps = np.asarray(epsilon_t)
    eps_arr = np.full(len(df), float(_eps.item() if _eps.ndim == 0 else _eps[-1])) if _eps.ndim == 0 or len(_eps) == 1 else _eps.astype(np.float64)

    col_name = kwargs.get("raw_close_col", cfg.get("raw_close_col", "close"))
    col_to_use = col_name if col_name in df.columns else "close"

    diagnostics = {"status": "applied"}
    diagnostics.update({
        "W_t_tail": float(w_arr[-1]) if len(w_arr) > 0 else None,
        "epsilon_t_tail": float(eps_arr[-1]) if len(eps_arr) > 0 else None,
        "input_target": col_to_use,
        "config_snapshot": dict(cfg)
    })

    w_val = int(kwargs.get("W", cfg.get("W", w_arr[-1] if len(w_arr) > 0 else 50)))
    eps = float(cfg[kwargs.get('epsilon_col', cfg.get('epsilon_col', 'epsilon'))])

    try:
        if col_to_use not in df.columns:
            raise ValueError(f"Missing required raw target column '{col_name}' for Point 38.")
            
        result = compute_raw_microstructural_variance(
            raw_close=df[col_to_use],
            W=w_val,
            eps=eps
        )
        
        if engine is not None:
            engine_res = engine.apply_override(
                point_id="38",
                raw_value=pd.Series(df[col_to_use], index=df.index, name="raw_value"),
                override_value=result,
                df=df,
                symbol=symbol,
                diagnostics=diagnostics
            )
            return pd.Series(engine_res, index=df.index, name="raw_structural_variance")
            
        return pd.Series(result, index=df.index, name="raw_structural_variance")
    except Exception as e:
        _logger.error(f"[POINT_38] Raw Microstructural Variance Isolation failed for {symbol}: {e}")
        fallback_res = pd.Series(0.0, index=df.index, name="raw_structural_variance")
        if engine is not None:
            engine.apply_override(
                point_id="38",
                raw_value=pd.Series(0.0, index=df.index, name="override_value"),
                override_value=fallback_res,
                df=df,
                symbol=symbol,
                error=str(e)
            )
        return fallback_res
