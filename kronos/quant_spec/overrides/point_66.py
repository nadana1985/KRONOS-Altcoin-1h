"""
KRONOS V5 SOVEREIGN ARCHITECTURE — Bias Override Point 66: "Huber Robust Mean Estimator"

Realigned to V5 standards:
- Parameter-free dynamic drivers (W_t, epsilon_t arrays)
- JIT Kernel Localization (@numba.njit) for Huber M-Estimation iterative loop
- Causal (t-1) slicing strictly observed
- Time-series return aligned to df.index
"""

from __future__ import annotations

import logging
from typing import Any, Union

import numpy as np
import pandas as pd
from numba import njit
from kronos.quant_spec.override_config_cache import get_cached_point_config_with_engine_fallback

logger = logging.getLogger("kronos.bias_override.point_66")


@njit(cache=True)
def _causal_huber_mean_kernel(
    returns_arr: np.ndarray,
    W_t_arr: np.ndarray,
    eps_arr: np.ndarray
) -> np.ndarray:
    """
    JIT-optimized causal rolling Huber Robust Mean Estimator.
    Executes iterative M-estimation.
    """
    n = len(returns_arr)
    out = np.zeros(n, dtype=np.float64)
    
    for t in range(n):
        lookback = int(W_t_arr[t])
        epsilon_t = eps_arr[t]
        
        # Structural Boundary: warm-up period zeroes
        if lookback <= 0 or t < lookback:
            out[t] = 0.0
            continue
            
        # Causality barrier: historical slice strictly up to t-1
        slice_t = returns_arr[t - lookback : t]
        
        # Initialize with median for robustness
        mu = np.median(slice_t)
        
        # Compute Median Absolute Deviation (MAD) for scaling
        abs_dev = np.zeros(lookback, dtype=np.float64)
        for i in range(lookback):
            abs_dev[i] = abs(slice_t[i] - mu)
        mad = np.median(abs_dev)
        
        # Standard scale conversion for normal distribution consistency
        sigma = 1.4826 * mad
        
        # If variance is zero, robust mean is just the constant value
        if sigma < 1e-8:
            out[t] = mu
            continue
            
        # Iterative Reweighted Least Squares (IRLS) loop
        max_iter = kwargs.get('max_iter', cfg.get('max_iter', 50))
        for _ in range(max_iter):
            num = 0.0
            den = 0.0
            
            for i in range(lookback):
                # Standardized residual
                e_i = (slice_t[i] - mu) / sigma
                abs_e = abs(e_i)
                
                # Huber weight function
                if abs_e <= epsilon_t:
                    w_i = 1.0
                else:
                    w_i = epsilon_t / abs_e
                    
                num += w_i * slice_t[i]
                den += w_i
                
            if den == 0:
                new_mu = mu
            else:
                new_mu = num / den
                
            # Convergence check
            if abs(new_mu - mu) < 1e-6 * sigma:
                mu = new_mu
                break
                
            mu = new_mu
            
        out[t] = mu
        
    return out


def compute_point_66_override(
    df: pd.DataFrame,
    W_t: np.ndarray,
    epsilon_t: np.ndarray,
    symbol: str = '',
    **kwargs: Any
) -> pd.Series:
    """
    V5 Rolling Huber Robust Mean Estimator
    """
    engine = kwargs.get("engine")
    cfg = get_cached_point_config_with_engine_fallback("point_66", engine)
    
    target_col = kwargs.get("target_col", cfg.get("target_col", "close"))
    if df is None or df.empty or target_col not in df.columns:
        return pd.Series(name="robust_mean", dtype=np.float64)
        
    _W_t_arr = np.asarray(W_t)
        
    _eps_arr = np.asarray(epsilon_t)
        
    diagnostics = {"status": "applied"}
        
    diagnostics.update({
        
        "W_t_tail": float(_W_t_arr[-1]) if len(_W_t_arr.shape) > 0 and len(_W_t_arr) > 0 else float(np.mean(_W_t_arr)) if len(_W_t_arr.shape) > 0 else float(_W_t_arr),
        
        "epsilon_t_tail": float(_eps_arr[-1]) if len(_eps_arr.shape) > 0 and len(_eps_arr) > 0 else float(np.mean(_eps_arr)) if len(_eps_arr.shape) > 0 else float(_eps_arr),
        
        "input_target": kwargs.get("target_column", kwargs.get("history_proxy", kwargs.get("target_cols", "unknown"))),
        
        "config_snapshot": dict(cfg)
        
    })

    n = len(df)
    _W = np.asarray(W_t)
    w_arr = np.full(len(df), float(_W.item() if _W.ndim == 0 else _W[-1])) if _W.ndim == 0 or len(_W) == 1 else _W.astype(np.float64)

    _eps = np.asarray(epsilon_t)
    eps_arr = np.full(len(df), float(_eps.item() if _eps.ndim == 0 else _eps[-1])) if _eps.ndim == 0 or len(_eps) == 1 else _eps.astype(np.float64)

    if len(w_arr) != n or len(eps_arr) != n:
        raise ValueError(f"[POINT_66] Shape mismatch: df({n}), W_t({len(w_arr)}), epsilon_t({len(eps_arr)})")
    
    try:
        returns_arr = pd.to_numeric(df[target_col], errors="coerce").pct_change().fillna(0.0).values
        
        returns_arr = np.ascontiguousarray(returns_arr, dtype=np.float64)
        W_t_arr = np.ascontiguousarray(w_arr, dtype=np.float64)
        eps_arr = np.ascontiguousarray(eps_arr, dtype=np.float64)
        
        robust_mean_arr = _causal_huber_mean_kernel(
            returns_arr=returns_arr,
            W_t_arr=W_t_arr,
            eps_arr=eps_arr
        )
        
        out_series = pd.Series(robust_mean_arr, index=df.index, name="robust_mean")
        
        if engine is not None:
            engine_res = engine.apply_override(point_id="66", raw_value=pd.Series(0.0, index=df.index, name="override_value"), override_value=out_series, df=df, symbol=symbol, diagnostics=diagnostics)
            return pd.Series(engine_res, index=df.index, name="robust_mean")
            
        return out_series
    except Exception as e:
        logger.error(f"[POINT_66] Override failed: {e}")
        fallback_res = pd.Series(0.0, index=df.index, name="robust_mean")
        if engine is not None:
            engine.apply_override(point_id="66", raw_value=pd.Series(0.0, index=df.index, name="override_value"), override_value=fallback_res, df=df, symbol=symbol, error=str(e))
        return fallback_res