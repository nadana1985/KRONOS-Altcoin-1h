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

_DEFAULT_CONFIG = {
    "eps_scale": 1e-7,
    "eps_min": 1e-12,
    "target_feature_col": "close",
    "epsilon": 1e-12
}


def _load_point_31_config(engine: Optional[BiasOverrideEngine] = None) -> Dict[str, Any]:
    cfg = get_cached_point_config_with_engine_fallback("point_31", engine)
    merged = dict(_DEFAULT_CONFIG)
    if cfg:
        merged.update(cfg)
    return merged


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
    eps_scale: float = _DEFAULT_CONFIG["eps_scale"],
    eps_min: float = _DEFAULT_CONFIG["eps_min"]
) -> pd.Series:
    """
    Computes expanding Welford Z-scores natively mapping feature normalization flawlessly.
    """
    is_series = isinstance(feature_series, pd.Series)
    index = feature_series.index if is_series else None
    
    X = np.asarray(feature_series, dtype=float)
    Z = _welford_adaptive_z_score_core(X, eps_scale, eps_min)
    Z = np.nan_to_num(Z, nan=0.0, posinf=0.0, neginf=0.0)
    
    return pd.Series(Z, index=index, name="welford_z_score")


def compute_point_31_override(
    raw_value: Optional[Union[pd.DataFrame, float]] = None,
    df: Optional[pd.DataFrame] = None,
    symbol: str = '',
    engine: Optional[BiasOverrideEngine] = None,
    target_feature_col: Optional[str] = None,
    eps_scale: Optional[float] = None,
    *args,
    **kwargs
) -> Union[pd.Series, Dict[str, Any], Any]:
    """
    Adapter for KRONOS V1-ALT BiasOverrideEngine.
    
    ACCESS PATTERN NOTE:
    Uses the Hybrid Pragmatic Standard for config access:
    - Direct subscripting cfg["key"] is preferred for internal paths as keys are guaranteed by the loader.
    - Low-level helpers called standalone use _DEFAULT_CONFIG references for isolated safety.
    """
    if isinstance(raw_value, pd.DataFrame):
        df_in = raw_value
        raw_val = 0.0
    else:
        df_in = df
        raw_val = raw_value if raw_value is not None else 0.0

    cfg = _load_point_31_config(engine)
    diagnostics = {"status": "applied", "config_used": dict(cfg)}

    col_name = target_feature_col if target_feature_col is not None else cfg["target_feature_col"]
    scale_eps = eps_scale if eps_scale is not None else float(cfg["eps_scale"])
    min_eps = float(cfg["eps_min"])

    try:
        if df_in is None:
            fallback_res = float(raw_val)
            if engine is not None:
                return engine.apply_override(point_id="31", raw_value=float(raw_val), override_value=fallback_res, df=df_in, symbol=symbol, diagnostics=diagnostics)
            return {"override": fallback_res, "diagnostics": diagnostics}

        col_to_use = col_name if col_name in df_in.columns else "close"
        if col_to_use not in df_in.columns:
            raise ValueError(f"Missing required target column '{col_name}' for Point 31.")
            
        result = compute_adaptive_welford_z_score(
            feature_series=df_in[col_to_use],
            eps_scale=scale_eps,
            eps_min=min_eps
        )
        
        if engine is not None:
            final = engine.apply_override(
                point_id="31",
                raw_value=float(raw_val),
                override_value=float(result.iloc[-1]) if len(result) > 0 else float(raw_val),
                df=df_in,
                symbol=symbol,
                diagnostics=diagnostics
            )
            if isinstance(raw_value, (pd.Series, np.ndarray)):
                return pd.Series(np.full(len(df_in), final, dtype=float), index=df_in.index, name="welford_z_score")
            return final
            
        return {"override": result, "diagnostics": diagnostics}
    except Exception as e:
        _logger.error(f"[POINT_31] Adaptive Welford Z-Score Normalization failed for {symbol}: {e}")
        fallback_res = pd.Series(0.0, index=df_in.index, name="welford_z_score") if df_in is not None else np.array([])
        if engine is not None:
            return engine.apply_override(
                point_id="31",
                raw_value=float(raw_val),
                override_value=0.0,
                df=df_in,
                symbol=symbol,
                error=str(e)
            )
        return {"override": fallback_res, "diagnostics": {"status": "failed", "error": str(e)}}
