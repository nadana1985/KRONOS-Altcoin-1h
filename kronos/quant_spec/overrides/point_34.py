"""
Point 34: High-Pass Wavelet Phase Distortion - Causal MODWT Daubechies (db4) Filter Matrix
(Numba Optimized / Vectorized Implementation)
"""

from __future__ import annotations

import logging
from typing import Union, Optional, Any, Dict

import numpy as np
import pandas as pd

from kronos.quant_spec.bias_override_engine import BiasOverrideEngine
from kronos.quant_spec.override_config_cache import get_cached_point_config_with_engine_fallback

try:
    from numba import njit
    NUMBA_AVAILABLE = True
except ImportError:
    NUMBA_AVAILABLE = False
    
_logger = logging.getLogger("kronos.bias_override.point_34")

DB4_H = np.array([
    0.1629017140256247,
    0.5054728575456494,
    0.4461037731306634,
    -0.0197875131178601,
    -0.1322535836843666,
    0.0218081502373977,
    0.0232518005356403,
    -0.0074934070624003
])





if NUMBA_AVAILABLE:
    @njit
    def _causal_modwt_db4_lowpass_core(X: np.ndarray, levels: int) -> np.ndarray:
        N = len(X)
        V = np.copy(X)
        V_next = np.zeros(N)
        
        for j in range(levels):
            step = 2 ** j
            V_next[:] = 0.0
            
            for t in range(N):
                val = 0.0
                for k in range(8):
                    idx = t - k * step
                    if idx >= 0:
                        val += DB4_H[k] * V[idx]
                    else:
                        val += DB4_H[k] * V[0]
                        
                V_next[t] = val
                
            V[:] = V_next[:]
            
        return V
else:
    def _causal_modwt_db4_lowpass_core(X: np.ndarray, levels: int) -> np.ndarray:
        N = len(X)
        V = np.copy(X)
        V_next = np.zeros(N)
        
        for j in range(levels):
            step = 2 ** j
            V_next[:] = 0.0
            
            for k in range(8):
                shifted_V = np.roll(V, k * step)
                if k * step > 0:
                    shifted_V[:k * step] = V[0]
                    
                V_next += DB4_H[k] * shifted_V
                
            V[:] = V_next[:]
            
        return V


def compute_modwt_db4_trend_reconstruction(
    target_series: Union[pd.Series, np.ndarray],
    levels: int = None
) -> pd.Series:
    """
    Computes a strictly causal low-frequency microstructural sequence via MODWT extraction organically.
    """
    is_series = isinstance(target_series, pd.Series)
    index = target_series.index if is_series else None
    
    X = np.asarray(target_series, dtype=float)
    N = len(X)
    
    if N == 0:
        return pd.Series(dtype=float, index=index, name="modwt_db4_trend")
        
    X_shifted = np.empty_like(X)
    X_shifted[0] = X[0]
    X_shifted[1:] = X[:-1]
    
    X_shifted = np.ascontiguousarray(X_shifted, dtype=np.float64)
    trend_t = _causal_modwt_db4_lowpass_core(X_shifted, levels=levels)
    trend_t = np.nan_to_num(trend_t, nan=X[0])
    
    return pd.Series(trend_t, index=index, name="modwt_db4_trend")


def compute_point_34_override(
    df: pd.DataFrame,
    W_t: np.ndarray,
    epsilon_t: np.ndarray,
    symbol: str = '',
    **kwargs: Any
) -> pd.Series:
    engine = kwargs.get("engine")
    cfg = get_cached_point_config_with_engine_fallback("point_34", engine)

    if df is None or not isinstance(df, pd.DataFrame):
        raise ValueError(f"[POINT_34] df must be a valid DataFrame for {symbol}")

    _W = np.asarray(W_t)
    w_arr = np.full(len(df), float(_W.item() if _W.ndim == 0 else _W[-1])) if _W.ndim == 0 or len(_W) == 1 else _W.astype(np.float64)

    _eps = np.asarray(epsilon_t)
    eps_arr = np.full(len(df), float(_eps.item() if _eps.ndim == 0 else _eps[-1])) if _eps.ndim == 0 or len(_eps) == 1 else _eps.astype(np.float64)

    col_name = kwargs.get("target_col", cfg.get("target_col", "close"))
    col_to_use = col_name if col_name in df.columns else "close"

    diagnostics = {"status": "applied"}
    diagnostics.update({
        "W_t_tail": float(w_arr[-1]) if len(w_arr) > 0 else None,
        "epsilon_t_tail": float(eps_arr[-1]) if len(eps_arr) > 0 else None,
        "input_target": col_to_use,
        "config_snapshot": dict(cfg)
    })

    levels_val = int(kwargs.get("levels", cfg.get("levels", 4)))

    try:
        if col_to_use not in df.columns:
            raise ValueError(f"Missing required target column '{col_name}' for Point 34.")
            
        result = compute_modwt_db4_trend_reconstruction(
            target_series=df[col_to_use],
            levels=levels_val
        )
        
        if engine is not None:
            engine_res = engine.apply_override(
                point_id="34",
                raw_value=pd.Series(df[col_to_use], index=df.index, name="raw_value"),
                override_value=result,
                df=df,
                symbol=symbol,
                diagnostics=diagnostics
            )
            return pd.Series(engine_res, index=df.index, name="modwt_db4_trend")
            
        return pd.Series(result, index=df.index, name="modwt_db4_trend")
    except Exception as e:
        _logger.error(f"[POINT_34] MODWT db4 Trend Reconstruction failed for {symbol}: {e}")
        fallback_res = pd.Series(0.0, index=df.index, name="modwt_db4_trend")
        if engine is not None:
            engine.apply_override(
                point_id="34",
                raw_value=pd.Series(0.0, index=df.index, name="override_value"),
                override_value=fallback_res,
                df=df,
                symbol=symbol,
                error=str(e)
            )
        return fallback_res
