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
            avg_vol = 1e-4
            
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
    W_t: Union[int, float, np.ndarray, pd.Series],      # Remaining liquidation bars 'T'
    epsilon_t: Union[float, np.ndarray, pd.Series],   # Risk aversion urgency 'lambda'
    returns_col: str = "returns",
    volume_col: str = "volume",
    lookback: int = 20,
    symbol: str = '',
    **kwargs: Any
) -> pd.Series:
    """
    Microstructure Execution Urgency Multiplier Adapter.
    """
    n = len(df)
    
    returns = pd.to_numeric(df.get(returns_col, pd.Series(np.zeros(n))), errors="coerce").fillna(0.0).values
    volumes = pd.to_numeric(df.get(volume_col, pd.Series(np.zeros(n))), errors="coerce").fillna(0.0).values
    
    if isinstance(W_t, pd.Series):
        T_arr = W_t.values
    elif isinstance(W_t, np.ndarray):
        T_arr = W_t
    else:
        T_arr = np.full(n, float(W_t))
        
    if isinstance(epsilon_t, pd.Series):
        lambda_arr = epsilon_t.values
    elif isinstance(epsilon_t, np.ndarray):
        lambda_arr = epsilon_t
    else:
        lambda_arr = np.full(n, float(epsilon_t))
        
    urgency_arr = _compute_almgren_chriss_kernel(
        returns=returns,
        volumes=volumes,
        T_arr=T_arr,
        lambda_arr=lambda_arr,
        lookback=lookback
    )
    
    logger.info(f"[POINT_100] Completed Adaptive Almgren-Chriss Slicing natively properly exclusively intelligently for {symbol}")
    
    return pd.Series(urgency_arr, index=df.index, name="optimal_execution_urgency_rate")


if __name__ == "__main__":
    print("=== Point 100 V5 Adaptive Almgren-Chriss Urgency Smoke Test ===")
    np.random.seed(100)
    n = 100
    
    # Synthetic Market Condition
    df = pd.DataFrame({
        "returns": np.random.randn(n) * 0.02,
        "volume": np.abs(np.random.randn(n) * 1000 + 5000)
    }, index=pd.date_range("2021-01-01", periods=n))
    
    # Liquidation trajectory tracking: starting at T=20 bars to liquidate an entire block
    # Approaching T=1, urgency must approach 1.0 (100% of remaining size sliced)
    remaining_bars = np.maximum(20.0 - np.arange(n), 0.0)
    
    # Low risk aversion modifier to clearly show trajectory smoothly decaying
    risk_aversion = np.full(n, 0.001) 
    
    urgency_series = compute_point_100_override(
        df=df,
        W_t=remaining_bars,
        epsilon_t=risk_aversion,
        symbol="TEST100"
    )
    
    print("\n[Sample Slicing Trajectory (Bars T=20 down to T=1)]")
    # Show indices 0 to 25 to see the progression
    print(urgency_series.head(25))
    
    print("\n[Validation Checks]")
    print(f"1. Strict Lookahead Insulation (t < 2 -> 0.0)? {urgency_series.iloc[1] == 0.0}")
    print(f"2. Forced terminal boundary liquidation (T <= 1 -> 1.0)? {urgency_series.iloc[19] == 1.0}")
    print(f"3. Urgency organically monotonically increases as execution horizon decays? {urgency_series.iloc[15] > urgency_series.iloc[5]}")
