"""
KRONOS V5 SOVEREIGN ARCHITECTURE — Bias Override Point 69: "Rolling Fisher Skewness"

Realigned to V5 standards:
- Parameter-free dynamic drivers (W_t, epsilon_t arrays)
- JIT Kernel Localization (@numba.njit) for two-pass adjusted third moment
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

logger = logging.getLogger("kronos.bias_override.point_69")


@njit(cache=True)
def _causal_fisher_skewness_kernel(
    y_arr: np.ndarray,
    W_t_arr: np.ndarray,
    eps_arr: np.ndarray
) -> np.ndarray:
    """
    JIT-optimized causal rolling Fisher Skewness kernel.
    Executes a stabilized two-pass statistic loop to calculate the adjusted 3rd moment.
    """
    n_total = len(y_arr)
    out = np.zeros(n_total, dtype=np.float64)
    
    for t in range(n_total):
        lookback = int(W_t_arr[t])
        epsilon_t = eps_arr[t]
        
        # Structural Boundary: Fisher Skewness mathematically requires n >= 3
        # Also handles warm-up period safely
        if lookback < 3 or t < lookback:
            out[t] = 0.0
            continue
            
        # Causality barrier: historical slice strictly up to t-1
        slice_t = y_arr[t - lookback : t]
        
        # Pass 1: Mean Calculation
        mean_val = 0.0
        for i in range(lookback):
            mean_val += slice_t[i]
        mean_val /= lookback
        
        # Pass 2: Variance Calculation
        var_sum = 0.0
        for i in range(lookback):
            diff = slice_t[i] - mean_val
            var_sum += diff * diff
            
        # Sample variance with Bessel's correction
        var = var_sum / (lookback - 1)
        
        # Epsilon variance divisor floor check to prevent div-by-zero or instability
        if var < epsilon_t:
            out[t] = 0.0
            continue
            
        std = math.sqrt(var)
        
        # Third Moment Calculation
        skew_sum = 0.0
        for i in range(lookback):
            diff_std = (slice_t[i] - mean_val) / std
            skew_sum += diff_std * diff_std * diff_std
            
        # Adjusted Fisher Skewness Coefficient
        fisher_coeff = lookback / ((lookback - 1.0) * (lookback - 2.0))
        out[t] = fisher_coeff * skew_sum
        
    return out


def compute_point_69_override(
    df: pd.DataFrame,
    W_t: Union[int, float, np.ndarray, pd.Series],
    epsilon_t: Union[float, np.ndarray, pd.Series],
    target_col: str = "close",
    symbol: str = '',
    **kwargs: Any
) -> pd.Series:
    """
    Rolling Fisher Skewness (Adjusted Third Moment).
    
    Parameters
    ----------
    df : pd.DataFrame
        Input data.
    W_t : int/float/array
        Dynamic lookback array driver.
    epsilon_t : float/array
        Variance divisor floor array driver.
    target_col : str
        Target column for return calculation.
    symbol : str
        Optional identifier.
        
    Returns
    -------
    pd.Series
        Series named "fisher_skewness" aligned to df.index.
    """
    if df.empty or target_col not in df.columns:
        return pd.Series(name="fisher_skewness", dtype=float)
        
    n = len(df)
    
    # Calculate returns for stationarity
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
        
    # Execute Kernel
    skewness_arr = _causal_fisher_skewness_kernel(
        y_arr=returns_arr,
        W_t_arr=W_t_arr,
        eps_arr=eps_arr
    )
    
    # Transport boundary
    result_series = pd.Series(skewness_arr, index=df.index, name="fisher_skewness")
    logger.info(f"[POINT_69] Completed Fisher Skewness Mapping for {symbol}")
    
    return result_series


if __name__ == "__main__":
    print("=== Point 69 V5 Fisher Skewness Smoke Test ===")
    
    np.random.seed(69)
    n = 300
    
    # Baseline symmetric returns (N(0, 0.01))
    rets = np.random.normal(0, 0.01, n)
    
    # Inject an asymmetric crash segment (Negative Skew) between 100-150
    # Add large negative outliers
    rets[110] = -0.08
    rets[125] = -0.12
    rets[140] = -0.09
    
    # Inject an asymmetric boom segment (Positive Skew) between 200-250
    rets[210] = 0.09
    rets[225] = 0.14
    rets[240] = 0.11
    
    prices = 100 * np.exp(np.cumsum(rets))
    idx_dt = pd.date_range("2021-01-01", periods=n)
    df = pd.DataFrame({"close": prices}, index=idx_dt)
    
    # Evaluate with lookback=50
    skew_series = compute_point_69_override(df, W_t=50, epsilon_t=1e-8, symbol="SYNTH")
    
    # 1. Warm-up handling check (t=49 should be 0.0)
    warmup_val = skew_series.iloc[49]
    print(f"Warm-up value at t=49 (should be 0.0): {warmup_val}")
    
    # 2. Crash segment check (Evaluated exactly after the crash slice, e.g., t=160)
    # Window [110 : 160) contains the negative outliers
    crash_skew = skew_series.iloc[160]
    print(f"Skewness tracking post-crash segment (Target < 0): {crash_skew:.4f}")
    
    # 3. Boom segment check (Evaluated post boom, e.g., t=260)
    # Window [210 : 260) contains the positive outliers
    boom_skew = skew_series.iloc[260]
    print(f"Skewness tracking post-boom segment (Target > 0): {boom_skew:.4f}")
    
    # Verification
    success = (warmup_val == 0.0) and (crash_skew < -1.0) and (boom_skew > 1.0)
    print(f"\nOperational Check: Did Fisher Skewness natively identify the asymmetric segments? {success}")