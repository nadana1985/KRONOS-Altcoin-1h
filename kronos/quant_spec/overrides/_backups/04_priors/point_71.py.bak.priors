"""
KRONOS V5 SOVEREIGN ARCHITECTURE — Bias Override Point 71: "Kalman-Filter Dynamic Beta Estimator"

Realigned to V5 standards:
- Parameter-free dynamic drivers (W_t, epsilon_t arrays)
- JIT Kernel Localization (@numba.njit) for recursive Kalman equations
- Causal (t-1) slicing strictly observed
- Time-series return aligned to df.index
"""

from __future__ import annotations

import logging
from typing import Any, Optional, Union

import numpy as np
import pandas as pd
from numba import njit

logger = logging.getLogger("kronos.bias_override.point_71")


@njit(cache=True)
def _causal_kalman_beta_kernel(
    y_arr: np.ndarray,
    x_arr: np.ndarray,
    R_arr: np.ndarray,
    Q_arr: np.ndarray
) -> np.ndarray:
    """
    JIT-optimized causal recursive Kalman Filter tracking asset-to-market Beta.
    
    y_arr : target asset returns
    x_arr : market benchmark returns
    R_arr : measurement noise covariance proxy (W_t)
    Q_arr : process noise covariance scaling (epsilon_t)
    """
    n = len(y_arr)
    out_beta = np.zeros(n, dtype=np.float64)
    
    # Initialization
    beta_hat = 1.0  # Safe prior: baseline market beta of 1.0
    P = 1.0         # Initial state uncertainty covariance
    
    for t in range(n):
        # 1. PREDICT PHASE for time t
        # State projection based entirely on updates up to t-1
        beta_pred = beta_hat
        
        # Uncertainty projection (adding process noise)
        P_pred = P + Q_arr[t]
        
        # CAUSALITY BARRIER: Store the prediction for time t BEFORE seeing the observation at t.
        out_beta[t] = beta_pred
        
        # 2. UPDATE PHASE (Processing observation at time t to prepare the state for t+1)
        y_obs = y_arr[t]
        x_obs = x_arr[t]
        
        # Measurement Residual (Innovation)
        residual = y_obs - (beta_pred * x_obs)
        
        # Innovation Covariance (S_t)
        S_t = (x_obs * x_obs) * P_pred + R_arr[t]
        
        if S_t > 1e-12:
            # Kalman Gain (K_t)
            K_t = (P_pred * x_obs) / S_t
            
            # State Update (beta_{t|t})
            beta_hat = beta_pred + K_t * residual
            
            # Covariance Update (P_{t|t})
            P = (1.0 - K_t * x_obs) * P_pred
        else:
            beta_hat = beta_pred
            P = P_pred
            
    return out_beta


def compute_point_71_override(
    df: pd.DataFrame,
    W_t: Union[float, np.ndarray, pd.Series],
    epsilon_t: Union[float, np.ndarray, pd.Series],
    market_returns: Optional[Union[np.ndarray, pd.Series]] = None,
    symbol: str = '',
    **kwargs: Any
) -> pd.Series:
    """
    Kalman-Filter Dynamic Beta Estimator.
    
    Parameters
    ----------
    df : pd.DataFrame
        Input DataFrame containing the target asset 'close'.
    W_t : float/array
        Measurement noise proxy (R).
    epsilon_t : float/array
        Process noise scaling (Q).
    market_returns : array/Series
        Optional explicit market benchmark returns vector.
    symbol : str
        Optional identifier.
        
    Returns
    -------
    pd.Series
        Dynamic Asset Beta tracking parameter strictly aligned to df.index.
    """
    if df.empty or "close" not in df.columns:
        return pd.Series(name="dynamic_beta", dtype=float)
        
    n = len(df)
    
    # Extract asset returns
    y_arr = pd.to_numeric(df["close"], errors="coerce").pct_change().fillna(0.0).values
    
    # Resolve benchmark returns
    if market_returns is not None:
        if isinstance(market_returns, pd.Series):
            x_arr = market_returns.values
        else:
            x_arr = np.array(market_returns)
    elif "benchmark" in df.columns:
        x_arr = pd.to_numeric(df["benchmark"], errors="coerce").pct_change().fillna(0.0).values
    else:
        logger.warning(f"[POINT_71] No market_returns provided for {symbol}. Beta will decouple.")
        x_arr = np.zeros(n)
        
    # Driver Normalization
    if isinstance(W_t, pd.Series):
        R_arr = W_t.values
    elif isinstance(W_t, np.ndarray):
        R_arr = W_t
    else:
        R_arr = np.full(n, float(W_t))
        
    if isinstance(epsilon_t, pd.Series):
        Q_arr = epsilon_t.values
    elif isinstance(epsilon_t, np.ndarray):
        Q_arr = epsilon_t
    else:
        Q_arr = np.full(n, float(epsilon_t))
        
    # Execute JIT Kalman Filter kernel
    beta_arr = _causal_kalman_beta_kernel(
        y_arr=y_arr,
        x_arr=x_arr,
        R_arr=R_arr,
        Q_arr=Q_arr
    )
    
    # Transport boundary
    result_series = pd.Series(beta_arr, index=df.index, name="dynamic_beta")
    logger.info(f"[POINT_71] Completed Kalman Dynamic Beta tracking for {symbol}")
    
    return result_series


if __name__ == "__main__":
    print("=== Point 71 V5 Kalman Dynamic Beta Smoke Test ===")
    
    np.random.seed(71)
    n = 1000
    
    # Generate true market returns
    market_ret = np.random.normal(0.0005, 0.015, n)
    
    # Generate an asset tracking the market with a shifting Beta
    # Regime 1: High Beta (1.5)
    # Regime 2: Low Beta (0.5)
    
    true_beta = np.zeros(n)
    true_beta[:500] = 1.5
    true_beta[500:] = 0.5
    
    asset_ret = np.zeros(n)
    for t in range(n):
        # Asset return = beta * market + idiosyncratic noise
        asset_ret[t] = true_beta[t] * market_ret[t] + np.random.normal(0, 0.005)
        
    prices = 100 * np.exp(np.cumsum(asset_ret))
    idx = pd.date_range("2021-01-01", periods=n)
    df = pd.DataFrame({"close": prices}, index=idx)
    
    # Execute Adapter
    # Process Noise (Q) = epsilon_t (controls how fast beta adapts)
    # Measurement Noise (R) = W_t (idiosyncratic variance)
    beta_series = compute_point_71_override(
        df=df,
        W_t=0.005**2,     # Estimated measurement noise (variance)
        epsilon_t=1e-4,   # Process noise enabling beta to drift
        market_returns=market_ret,
        symbol="SYNTH_ASSET"
    )
    
    # Test convergence post-regime stabilization
    # Slice the end of Regime 1
    beta_regime_1 = beta_series.iloc[450:500].mean()
    # Slice the end of Regime 2
    beta_regime_2 = beta_series.iloc[950:1000].mean()
    
    print(f"Regime 1 True Beta: 1.5000 | Kalman Est Beta: {beta_regime_1:.4f}")
    print(f"Regime 2 True Beta: 0.5000 | Kalman Est Beta: {beta_regime_2:.4f}")
    
    converged = abs(beta_regime_1 - 1.5) < 0.15 and abs(beta_regime_2 - 0.5) < 0.15
    print(f"\nOperational Check: Did Kalman Filter correctly track shifting Beta parameters? {converged}")
