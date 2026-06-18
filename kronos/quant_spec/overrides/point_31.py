"""
Point 31: Static Z-Score Stationarity Bias - Causal Welford-Driven One-Pass Adaptive Standardizer
(Numba Optimized Implementation)
"""

from __future__ import annotations

import logging
from typing import Union, Optional, Any, Dict

import numpy as np
import pandas as pd

from kronos.quant_spec.bias_override_engine import BiasOverrideEngine
from kronos.quant_spec.override_config_cache import get_cached_point_config_with_engine_fallback

# Gracefully import Numba for hardware C-compiled optimization.
try:
    from numba import njit
    NUMBA_AVAILABLE = True
except ImportError:
    NUMBA_AVAILABLE = False
    
_logger = logging.getLogger("kronos.bias_override.point_31")





if NUMBA_AVAILABLE:
    @njit
    def _welford_adaptive_z_score_core(X: np.ndarray, eps_scale: float, eps_min: float) -> np.ndarray:
        N = len(X)
        Z = np.zeros(N)
        
        if N == 0:
            return Z
            
        count = 0.0
        mu = 0.0
        M2 = 0.0
        
        Z[0] = 0.0
        
        for t in range(1, N):
            x_prev = X[t - 1]
            count += 1.0
            delta = x_prev - mu
            mu += delta / count
            M2 += delta * (x_prev - mu)
            
            if count > 1.0:
                sigma = np.sqrt(M2 / (count - 1.0))
            else:
                sigma = 1.0
                
            epsilon = max(sigma * eps_scale, eps_min)
            Z[t] = (X[t] - mu) / (sigma + epsilon)
            
        return Z
else:
    def _welford_adaptive_z_score_core(X: np.ndarray, eps_scale: float, eps_min: float) -> np.ndarray:
        N = len(X)
        Z = np.zeros(N)
        
        if N == 0:
            return Z
            
        count = np.arange(1, N, dtype=float)
        X_prev = X[:-1]
        
        cum_sum = np.cumsum(X_prev)
        mu = cum_sum / count
        
        cum_sq_sum = np.cumsum(X_prev ** 2)
        var = (cum_sq_sum / count) - (mu ** 2)
        
        var_corrected = np.empty_like(var)
        var_corrected[0] = 1.0
        if N > 2:
            var_corrected[1:] = var[1:] * (count[1:] / (count[1:] - 1.0))
            
        var_corrected = np.maximum(var_corrected, 0.0)
        sigma = np.sqrt(var_corrected)
        
        epsilon = np.maximum(sigma * eps_scale, eps_min)
        
        Z[0] = 0.0
        Z[1:] = (X[1:] - mu) / (sigma + epsilon)
        
        return Z


def compute_adaptive_welford_z_score(
    feature_series: Union[pd.Series, np.ndarray],
    eps_scale: float = None,
    eps_min: float = None
) -> pd.Series:
    """
    Computes expanding Welford Z-scores natively mapping feature normalization flawlessly.
    """
    is_series = isinstance(feature_series, pd.Series)
    index = feature_series.index if is_series else None
    
    X = np.asarray(feature_series, dtype=float)
    X = np.ascontiguousarray(X, dtype=np.float64)
    Z = _welford_adaptive_z_score_core(X, eps_scale, eps_min)
    Z = np.nan_to_num(Z, nan=0.0, posinf=0.0, neginf=0.0)
    
    return pd.Series(Z, index=index, name="welford_z_score")


def compute_point_31_override(
    df: pd.DataFrame,
    W_t: np.ndarray,
    epsilon_t: np.ndarray,
    symbol: str = '',
    **kwargs: Any
) -> pd.Series:
    engine = kwargs.get("engine")
    cfg = get_cached_point_config_with_engine_fallback("point_31", engine)

    if df is None or not isinstance(df, pd.DataFrame):
        raise ValueError(f"[POINT_31] df must be a valid DataFrame for {symbol}")

    _W = np.asarray(W_t)
    w_arr = np.full(len(df), float(_W.item() if _W.ndim == 0 else _W[-1])) if _W.ndim == 0 or len(_W) == 1 else _W.astype(np.float64)

    _eps = np.asarray(epsilon_t)
    eps_arr = np.full(len(df), float(_eps.item() if _eps.ndim == 0 else _eps[-1])) if _eps.ndim == 0 or len(_eps) == 1 else _eps.astype(np.float64)

    col_name = kwargs.get("target_feature_col", cfg.get("target_feature_col", "close"))
    col_to_use = col_name if col_name in df.columns else "close"

    diagnostics = {"status": "applied"}
    diagnostics.update({
        "W_t_tail": float(w_arr[-1]) if len(w_arr) > 0 else None,
        "epsilon_t_tail": float(eps_arr[-1]) if len(eps_arr) > 0 else None,
        "input_target": col_to_use,
        "config_snapshot": dict(cfg)
    })

    scale_eps = float(kwargs.get("eps_scale", cfg[kwargs.get('eps_scale_col', cfg.get('eps_scale_col', 'eps_scale'))]))
    min_eps = float(kwargs.get("eps_min", cfg[kwargs.get('eps_min_col', cfg.get('eps_min_col', 'eps_min'))]))

    try:
        if col_to_use not in df.columns:
            raise ValueError(f"Missing required target column '{col_name}' for Point 31.")
            
        result = compute_adaptive_welford_z_score(
            feature_series=df[col_to_use],
            eps_scale=scale_eps,
            eps_min=min_eps
        )
        
        if engine is not None:
            engine_res = engine.apply_override(
                point_id="31",
                raw_value=pd.Series(df[col_to_use], index=df.index, name="raw_value"),
                override_value=result,
                df=df,
                symbol=symbol,
                diagnostics=diagnostics
            )
            return pd.Series(engine_res, index=df.index, name="welford_z_score")
            
        return pd.Series(result, index=df.index, name="welford_z_score")
    except Exception as e:
        _logger.error(f"[POINT_31] Adaptive Welford Z-Score Normalization failed for {symbol}: {e}")
        fallback_res = pd.Series(0.0, index=df.index, name="welford_z_score")
        if engine is not None:
            engine.apply_override(
                point_id="31",
                raw_value=pd.Series(0.0, index=df.index, name="override_value"),
                override_value=fallback_res,
                df=df,
                symbol=symbol,
                error=str(e)
            )
        return fallback_res
