"""
KRONOS V5 SOVEREIGN ARCHITECTURE — Bias Override Point 70: "Rolling Fisher Excess Kurtosis"

Realigned to V5 standards:
- Parameter-free dynamic drivers (W_t, epsilon_t arrays)
- JIT Kernel Localization (@numba.njit) for unbiased rolling fourth moment
- Causal (t-1) slicing strictly observed
- Time-series return aligned to df.index
"""

from __future__ import annotations

import logging
import math
from typing import Any, Union

import numpy as np
import pandas as pd
from numba import njit

logger = logging.getLogger("kronos.bias_override.point_70")


@njit(cache=True)
def _causal_fisher_excess_kurtosis_kernel(
    y_arr: np.ndarray,
    W_t_arr: np.ndarray,
    eps_arr: np.ndarray
) -> np.ndarray:
    """
    JIT-optimized causal rolling Fisher Excess Kurtosis kernel.
    Calculates the adjusted unbiased estimator for sample excess kurtosis.
    """
    n_total = len(y_arr)
    out = np.zeros(n_total, dtype=np.float64)
    
    for t in range(n_total):
        lookback = int(W_t_arr[t])
        epsilon_t = eps_arr[t]
        
        # Structural Boundary: Excess kurtosis mathematically requires n >= 4
        # Also handles warm-up period safely
        if lookback < 4 or t < lookback:
            out[t] = 0.0
            continue
            
        # Causality barrier: historical slice strictly up to t-1
        slice_t = y_arr[t - lookback : t]
        n = float(lookback)
        
        # Pass 1: Mean Calculation
        mean_val = 0.0
        for i in range(lookback):
            mean_val += slice_t[i]
        mean_val /= n
        
        # Pass 2: Variance Calculation
        var_sum = 0.0
        for i in range(lookback):
            diff = slice_t[i] - mean_val
            var_sum += diff * diff
            
        # Sample variance with Bessel's correction
        var = var_sum / (n - 1.0)
        
        # Epsilon variance divisor floor check to prevent numerical blowup
        if var < epsilon_t:
            out[t] = 0.0
            continue
            
        std = math.sqrt(var)
        
        # Pass 3: Fourth Moment Calculation
        kurt_sum = 0.0
        for i in range(lookback):
            diff_std = (slice_t[i] - mean_val) / std
            kurt_sum += diff_std * diff_std * diff_std * diff_std
            
        # Adjusted Fisher Excess Kurtosis Estimator
        factor1 = (n * (n + 1.0)) / ((n - 1.0) * (n - 2.0) * (n - 3.0))
        factor2 = (3.0 * (n - 1.0) * (n - 1.0)) / ((n - 2.0) * (n - 3.0))
        
        out[t] = (factor1 * kurt_sum) - factor2
        
    return out


def compute_point_70_override(
    df: pd.DataFrame,
    W_t: Union[int, float, np.ndarray, pd.Series],
    epsilon_t: Union[float, np.ndarray, pd.Series],
    target_col: str = "close",
    symbol: str = '',
    **kwargs: Any
) -> pd.Series:
    """
    Rolling Fisher Excess Kurtosis (Adjusted Fourth Moment).
    
    Parameters
    ----------
    df : pd.DataFrame
        Input data dataframe.
    W_t : int/float/array
        Dynamic lookback array driver.
    epsilon_t : float/array
        Numerical volatility safeguard variance floor driver.
    target_col : str
        Target column for return computation.
    symbol : str
        Optional asset identifier.
        
    Returns
    -------
    pd.Series
        Series named "excess_kurtosis" strictly bound to df.index.
    """
    if df.empty or target_col not in df.columns:
        return pd.Series(name="excess_kurtosis", dtype=float)
        
    n = len(df)
    
    # Extract returns to verify distributional tail-density
    returns_arr = pd.to_numeric(df[target_col], errors="coerce").pct_change().fillna(0.0).values
    
    # Driver Normalization
    if isinstance(W_t, pd.Series):
        W_t_arr = W_t.values
    elif isinstance(W_t, np.ndarray):
        W_t_arr = W_t
    else:
        W_t_arr = np.full(n, int(W_t))
        
    if isinstance(epsilon_t, pd.Series):
        eps_arr = epsilon_t.values
    elif isinstance(epsilon_t, np.ndarray):
        eps_arr = epsilon_t
    else:
        eps_arr = np.full(n, float(epsilon_t))
        
    # Execute Localized JIT Kernel
    kurtosis_arr = _causal_fisher_excess_kurtosis_kernel(
        y_arr=returns_arr,
        W_t_arr=W_t_arr,
        eps_arr=eps_arr
    )
    
    # Transport boundary
    result_series = pd.Series(kurtosis_arr, index=df.index, name="excess_kurtosis")
    logger.info(f"[POINT_70] Completed Fisher Excess Kurtosis Mapping for {symbol}")
    
    return result_series


if __name__ == "__main__":
    print("=== Point 70 V5 Fisher Excess Kurtosis Smoke Test ===")
    
    np.random.seed(70)
    n = 600
    
    # 1. Normal distribution (Expect Kurtosis ~ 0)
    normal_rets = np.random.normal(0, 0.01, n)
    
    # 2. Laplace distribution (Expect Kurtosis ~ 3)
    # Scale aligned to match normal volatility
    laplace_rets = np.random.laplace(0, 0.01 / np.sqrt(2), n)
    
    # Sequence: 0-300 Normal Regime, 300-600 Laplace Regime
    rets = np.zeros(n)
    rets[:300] = normal_rets[:300]
    rets[300:] = laplace_rets[300:]
    
    prices = 100 * np.exp(np.cumsum(rets))
    idx_dt = pd.date_range("2021-01-01", periods=n)
    df = pd.DataFrame({"close": prices}, index=idx_dt)
    
    # Execute Adapter with 100 period lookback
    kurt_series = compute_point_70_override(df, W_t=100, epsilon_t=1e-8, symbol="SYNTH")
    
    # Evaluate fully entrenched normal segment (e.g. t=280)
    normal_kurt = kurt_series.iloc[280]
    
    # Evaluate fully entrenched laplace segment (e.g. t=580)
    laplace_kurt = kurt_series.iloc[580]
    
    print(f"Excess Kurtosis (Normal tracking, Target ~0): {normal_kurt:.4f}")
    print(f"Excess Kurtosis (Laplace tracking, Target ~3): {laplace_kurt:.4f}")
    
    # Verification condition
    success = (abs(normal_kurt) < 1.0) and (laplace_kurt > 1.0)
    print(f"\nOperational Check: Did Excess Kurtosis successfully detect the heavy-tailed Laplace regime? {success}")
