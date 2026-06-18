"""
KRONOS V5 SOVEREIGN ARCHITECTURE — Bias Override Point 100: "Microstructure Execution Urgency Multiplier"
(Adaptive Almgren-Chriss Slicing Engine)
"""

from __future__ import annotations

import logging
from typing import Any, Union

import numpy as np
import pandas as pd
from numba import njit
from kronos.quant_spec.override_config_cache import get_cached_point_config_with_engine_fallback

logger = logging.getLogger("kronos.bias_override.point_100")

@njit(cache=True)
def _compute_almgren_chriss_kernel(
    returns: np.ndarray,
    volumes: np.ndarray,
    T_arr: np.ndarray,
    lambda_arr: np.ndarray,
    lookback: int = 20
) -> np.ndarray:
    """
    JIT Kernel for Microstructure Execution Urgency Multiplier.
    Computes the optimal Almgren-Chriss liquidation trajectory slicing fraction implicitly.
    """
    n = len(returns)
    urgency_rates = np.zeros(n, dtype=np.float64)
    
    for t in range(1, n):
        # W_t -> T_remain: remaining liquidation horizon
        T_remain = T_arr[t]
        
        # epsilon_t -> lambda_risk: dynamic urgency modifier / risk aversion
        lambda_risk = lambda_arr[t]
        
        # CAUSALITY BARRIER: Historical trailing structures explicitly capped at t-1
        start_idx = max(0, t - lookback)
        hist_returns = returns[start_idx:t]
        hist_vols = volumes[start_idx:t]
        
        N = len(hist_returns)
        
        # Sanity bounds check
        if N < 2 or T_remain <= 0.0:
            urgency_rates[t] = 0.0
            continue
            
        if T_remain <= 1.0:
            # If 1 bar or less remains on the execution horizon, force 100% liquidation
            urgency_rates[t] = 1.0
            continue
            
        # 1. Historical Variance (Risk)
        mean_ret = 0.0
        for i in range(N):
            mean_ret += hist_returns[i]
        mean_ret /= N
        
        variance = 0.0
        for i in range(N):
            variance += (hist_returns[i] - mean_ret)**2
        variance /= (N - 1)
        
        # 2. Market Volume Profile (Liquidity Proxy)
        avg_vol = 0.0
        for i in range(N):
            avg_vol += hist_vols[i]
        avg_vol /= N
        
        if avg_vol <= 0.0:
            avg_vol = kwargs.get('avg_vol', cfg.get('avg_vol', 0.0001))
            
        # 3. Temporary Impact Estimate Proxy
        # Inversely proportional to the structural volume density natively
        eta = 1.0 / avg_vol
        
        # 4. Almgren-Chriss optimal trajectory computation
        # kappa = sqrt( lambda * variance / eta )
        if lambda_risk <= 0.0 or variance <= 0.0:
            kappa = 0.0
        else:
            kappa = np.sqrt((lambda_risk * variance) / eta)
            
        if kappa <= 1e-6:
            # Risk-neutral mathematical convergence defaults to linear TWAP
            fraction = 1.0 / T_remain
        else:
            # Optimal instantaneous trading velocity utilizing hyperbolic decay
            # fraction_t = 1.0 - [ sinh(kappa * (T - 1)) / sinh(kappa * T) ]
            num = np.sinh(kappa * (T_remain - 1.0))
            den = np.sinh(kappa * T_remain)
            
            if den == 0.0 or np.isinf(den) or np.isinf(num):
                # Extreme risk aversion / numerical limit -> force immediate liquidation heavily
                fraction = 1.0
            else:
                fraction = 1.0 - (num / den)
                
        # Organic clamps
        urgency_rates[t] = max(0.0, min(1.0, fraction))
        
    return urgency_rates


def compute_point_100_override(
    df: pd.DataFrame,
    W_t: np.ndarray,
    epsilon_t: np.ndarray,
    symbol: str = '',
    **kwargs: Any
) -> pd.Series:
    """
    V5 Microstructure Execution Urgency Multiplier Adapter.
    """
    engine = kwargs.get("engine")
    cfg = get_cached_point_config_with_engine_fallback("point_100", engine)
    
    if df is None or df.empty:
        return pd.Series(name="optimal_execution_urgency_rate", dtype=np.float64)
        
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
        raise ValueError(f"[POINT_100] Shape mismatch: df({n}), W_t({len(w_arr)}), epsilon_t({len(eps_arr)})")
        
    returns_col = kwargs.get("returns_col", cfg.get("returns_col", "returns"))
    volume_col = kwargs.get("volume_col", cfg.get("volume_col", "volume"))
    lookback = int(kwargs.get("lookback", cfg.get("lookback", 20)))

    try:
        returns = pd.to_numeric(df.get(returns_col, pd.Series(np.zeros(n))), errors="coerce").fillna(0.0).values
        volumes = pd.to_numeric(df.get(volume_col, pd.Series(np.zeros(n))), errors="coerce").fillna(0.0).values
        
        returns = np.ascontiguousarray(returns, dtype=np.float64)
        volumes = np.ascontiguousarray(volumes, dtype=np.float64)
        T_arr = np.ascontiguousarray(w_arr, dtype=np.float64)
        lambda_arr = np.ascontiguousarray(eps_arr, dtype=np.float64)
        
        urgency_arr = _compute_almgren_chriss_kernel(
            returns=returns,
            volumes=volumes,
            T_arr=T_arr,
            lambda_arr=lambda_arr,
            lookback=lookback
        )
        
        result_series = pd.Series(urgency_arr, index=df.index, name="optimal_execution_urgency_rate")
        
        if engine is not None:
            engine_res = engine.apply_override(
                point_id="100",
                raw_value=pd.Series(0.0, index=df.index, name="override_value"),
                override_value=result_series,
                df=df,
                symbol=symbol,
                diagnostics=diagnostics
            )
            return pd.Series(engine_res, index=df.index, name="optimal_execution_urgency_rate")
            
        return result_series
    except Exception as e:
        logger.error(f"[POINT_100] Override failed: {e}")
        fallback_res = pd.Series(0.0, index=df.index, name="optimal_execution_urgency_rate")
        if engine is not None:
            engine.apply_override(
                point_id="100",
                raw_value=pd.Series(0.0, index=df.index, name="override_value"),
                override_value=fallback_res,
                df=df,
                symbol=symbol,
                error=str(e)
            )
        return fallback_res
