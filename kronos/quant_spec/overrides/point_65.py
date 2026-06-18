"""
KRONOS V5 SOVEREIGN ARCHITECTURE — Bias Override Point 65: "Kalman-Filter Dynamic AR Parameters"

Realigned to V5 standards:
- Parameter-free dynamic drivers (W_t, epsilon_t arrays)
- JIT Kernel Localization (@numba.njit) for Kalman Filter state update equations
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

logger = logging.getLogger("kronos.bias_override.point_65")


@njit(cache=True)
def _causal_kalman_ar1_kernel(
    y_arr: np.ndarray,
    R_arr: np.ndarray,
    Q_arr: np.ndarray
) -> np.ndarray:
    """
    JIT-optimized causal recursive Kalman Filter tracking an AR(1) parameter.
    
    y_arr : measurement series (e.g. returns)
    R_arr : measurement noise variance proxy (W_t)
    Q_arr : process noise covariance matrix scaling (epsilon_t)
    """
    n = len(y_arr)
    out_phi = np.zeros(n, dtype=np.float64)
    
    # Initialization
    phi_hat = 0.0  # Initial AR(1) parameter guess
    P = 1.0        # Initial state covariance
    
    for t in range(n):
        # PREDICT PHASE for time t
        # Predict state from previous update
        phi_pred = phi_hat
        # Predict covariance adding process noise
        P_pred = P + Q_arr[t]
        
        # Causality Barrier: Output the predicted state for time t.
        # This state prediction exclusively utilizes information terminating at t-1.
        out_phi[t] = phi_pred
        
        # UPDATE PHASE (Ingests time t to prepare for t+1)
        # Measurement Equation: y_t = phi_t * y_{t-1} + v_t
        if t > 0:
            y_obs = y_arr[t]
            y_prev = y_arr[t-1]
            
            # Measurement Residual (Innovation)
            residual = y_obs - (phi_pred * y_prev)
            
            # Innovation Covariance (S_t)
            S_t = (y_prev ** 2) * P_pred + R_arr[t]
            
            if S_t > 1e-12:
                # Kalman Gain (K_t)
                K_t = (P_pred * y_prev) / S_t
                
                # State Update
                phi_hat = phi_pred + K_t * residual
                
                # Covariance Update
                P = (1.0 - K_t * y_prev) * P_pred
            else:
                phi_hat = phi_pred
                P = P_pred
        else:
            phi_hat = phi_pred
            P = P_pred
            
    return out_phi


def compute_point_65_override(
    df: pd.DataFrame,
    W_t: np.ndarray,
    epsilon_t: np.ndarray,
    symbol: str = '',
    **kwargs: Any
) -> pd.Series:
    engine = kwargs.get("engine")
    cfg = get_cached_point_config_with_engine_fallback("point_65", engine)
    
    target_col = kwargs.get("target_col", "close")

    _W = np.asarray(W_t)
    w_arr = np.full(len(df), float(_W.item() if _W.ndim == 0 else _W[-1])) if _W.ndim == 0 or len(_W) == 1 else _W.astype(np.float64)

    _eps = np.asarray(epsilon_t)
    eps_arr = np.full(len(df), float(_eps.item() if _eps.ndim == 0 else _eps[-1])) if _eps.ndim == 0 or len(_eps) == 1 else _eps.astype(np.float64)

    if df.empty or target_col not in df.columns:
        return pd.Series(name="dynamic_ar_phi", dtype=np.float64)
        
    n = len(df)
    
    if len(w_arr) != n:
        w_arr = np.full(n, w_arr[0] if len(w_arr) > 0 else cfg.get("default_R", 0.01), dtype=np.float64)
    if len(eps_arr) != n:
        eps_arr = np.full(n, eps_arr[0] if len(eps_arr) > 0 else cfg.get("default_Q", 1e-4), dtype=np.float64)

    try:
        y_arr = pd.to_numeric(df[target_col], errors="coerce").pct_change().fillna(0.0).values
        
        y_arr = np.ascontiguousarray(y_arr, dtype=np.float64)
        R_arr = np.ascontiguousarray(w_arr, dtype=np.float64)
        Q_arr = np.ascontiguousarray(eps_arr, dtype=np.float64)
        
        phi_arr = _causal_kalman_ar1_kernel(
            y_arr=y_arr,
            R_arr=R_arr,
            Q_arr=Q_arr
        )
        
        result_series = pd.Series(phi_arr, index=df.index, name="dynamic_ar_phi", dtype=np.float64)

        diagnostics = {"status": "applied"}
        diagnostics.update({
            "W_t_tail": float(w_arr[-1]) if len(w_arr) > 0 else None,
            "epsilon_t_tail": float(eps_arr[-1]) if len(eps_arr) > 0 else None,
            "input_target": target_col,
            "config_snapshot": dict(cfg)
        })

        if engine is not None:
            engine_res = engine.apply_override(
                point_id="65",
                raw_value=pd.Series(df[target_col], index=df.index, name="raw_value"),
                override_value=result_series,
                df=df,
                symbol=symbol,
                diagnostics=diagnostics
            )
            return pd.Series(engine_res, index=df.index, name="dynamic_ar_phi", dtype=np.float64)
            
        return result_series

    except Exception as e:
        logger.error(f"[POINT_65] Override failed: {e}")
        fallback_res = pd.Series(0.0, index=df.index, name="dynamic_ar_phi", dtype=np.float64)
        if engine is not None:
            engine.apply_override(
                point_id="65",
                raw_value=pd.Series(df[target_col], index=df.index, name="raw_value"),
                override_value=fallback_res,
                df=df,
                symbol=symbol,
                error=str(e)
            )
        return fallback_res


if __name__ == "__main__":
    print("=== Point 65 V5 Kalman AR(1) Smoke Test ===")
    
    np.random.seed(65)
    n = kwargs.get('n', cfg.get('n', 1000))
    
    # Generate a synthetic AR(1) return path
    # Regime 1: phi = 0.6 (momentum)
    # Regime 2: phi = -0.4 (mean reversion)
    
    true_phi = np.zeros(n)
    true_phi[:500] = 0.6
    true_phi[500:] = -0.4
    
    rets = np.zeros(n)
    for t in range(1, n):
        rets[t] = true_phi[t] * rets[t-1] + np.random.normal(0, 0.01)
        
    prices = 100 * np.exp(np.cumsum(rets))
    idx = pd.date_range("2021-01-01", periods=n)
    df = pd.DataFrame({"close": prices}, index=idx)
    
    # Process Noise (Q) = epsilon_t, Measurement Noise (R) = W_t
    # We expect the filter to adapt dynamically to the regime shift.
    phi_series = compute_point_65_override(df, W_t=0.01**2, epsilon_t=1e-4, symbol="SYNTH")
    
    # Test convergence
    # Slice the end of Regime 1
    phi_regime_1 = phi_series.iloc[450:500].mean()
    # Slice the end of Regime 2
    phi_regime_2 = phi_series.iloc[950:1000].mean()
    
    print(f"Regime 1 True Phi: 0.6000 | Estimated Avg Phi: {phi_regime_1:.4f}")
    print(f"Regime 2 True Phi: -0.4000 | Estimated Avg Phi: {phi_regime_2:.4f}")
    
    converged = abs(phi_regime_1 - 0.6) < 0.15 and abs(phi_regime_2 - (-0.4)) < 0.15
    print(f"\nOperational Check: Did Kalman Filter successfully converge to latent AR(1) parameters? {converged}")
