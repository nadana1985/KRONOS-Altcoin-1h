"""
KRONOS V5 SOVEREIGN ARCHITECTURE — Bias Override Point 63: "Quantile Transform Mapping"

Realigned to V5 standards:
- Parameter-free dynamic drivers (W_t, epsilon_t arrays)
- JIT Kernel Localization (@numba.njit) for ECDF and Inverse Normal mapping (Probit)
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

logger = logging.getLogger("kronos.bias_override.point_63")


@njit(cache=True)
def _probit_approx(p: float) -> float:
    """
    Beasley-Springer-Moro approximation for the inverse normal CDF (probit).
    """
    a0 = 2.50662823884
    a1 = -18.61500062529
    a2 = 41.39119773534
    a3 = -25.44106049637
    b1 = -8.47351093090
    b2 = 23.08336743743
    b3 = -21.06224101826
    b4 = 3.13082909833
    c0 = -2.78718931138
    c1 = -2.29796479134
    c2 = 4.85014127135
    c3 = 2.32121276858
    d1 = 3.5438892008
    d2 = 1.63706780097
    
    y = p - 0.5
    if abs(y) < 0.42:
        r = y * y
        x = y * (((a3 * r + a2) * r + a1) * r + a0) / ((((b4 * r + b3) * r + b2) * r + b1) * r + 1.0)
    else:
        r = p if y > 0 else 1.0 - p
            
        if r <= 0.0:
            return -10.0 if y < 0 else 10.0
            
        r = math.sqrt(-math.log(r))
        x = -(((c3 * r + c2) * r + c1) * r + c0) / ((d2 * r + d1) * r + 1.0)
        
        if y < 0:
            x = -x
    return x


@njit(cache=True)
def _causal_quantile_transform_kernel(
    returns_arr: np.ndarray,
    W_t_arr: np.ndarray,
    eps_arr: np.ndarray
) -> np.ndarray:
    """
    JIT-optimized causal rolling ECDF + Probit kernel.
    """
    n = len(returns_arr)
    out = np.zeros(n, dtype=np.float64)
    
    for t in range(n):
        lookback = int(W_t_arr[t])
        epsilon_t = eps_arr[t]
        
        if lookback <= 0 or t < lookback:
            out[t] = 0.0  # Structural Boundary: Neutral fallback
            continue
            
        # Causality barrier: historical slice from [t-lookback : t-1] inclusive
        slice_t = returns_arr[t - lookback : t]
        current_val = returns_arr[t]
        
        # ECDF calculation
        count = 0
        for i in range(lookback):
            if slice_t[i] <= current_val:
                count += 1
                
        # Rank probability
        p = count / float(lookback)
        
        # Clip bounds
        if p < epsilon_t:
            p = epsilon_t
        if p > 1.0 - epsilon_t:
            p = 1.0 - epsilon_t
            
        # Probit mapping
        out[t] = _probit_approx(p)
            
    return out


def compute_point_63_override(
    df: pd.DataFrame,
    W_t: Union[int, float, np.ndarray, pd.Series],
    epsilon_t: Union[float, np.ndarray, pd.Series],
    target_col: str = "close",
    symbol: str = '',
    **kwargs: Any
) -> pd.Series:
    """
    Quantile Transform Mapping (Non-Parametric).
    
    Parameters
    ----------
    df : pd.DataFrame
        Input data containing the target column.
    W_t : int/float/array
        Dynamic lookback array driver.
    epsilon_t : float/array
        Distribution clip bounds array driver (e.g., 0.01 to prevent infs).
    target_col : str
        Column to transform (usually computes returns first).
    symbol : str
        Optional identifier.
        
    Returns
    -------
    pd.Series
        Series named "normalized_quantile" strictly aligned to df.index.
    """
    if df.empty or target_col not in df.columns:
        return pd.Series(name="normalized_quantile", dtype=float)
        
    n = len(df)
    
    # Calculate returns for non-parametric ECDF analysis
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
    transformed_arr = _causal_quantile_transform_kernel(
        returns_arr=returns_arr,
        W_t_arr=W_t_arr,
        eps_arr=eps_arr
    )
    
    # Transport boundary
    result_series = pd.Series(transformed_arr, index=df.index, name="normalized_quantile")
    logger.info(f"[POINT_63] Completed Quantile Transform Mapping for {symbol}")
    
    return result_series


if __name__ == "__main__":
    print("=== Point 63 V5 Quantile Transform Smoke Test ===")
    
    np.random.seed(63)
    n = 1000
    
    # Generate non-normal heavy-tailed returns (t-distribution)
    heavy_tail_rets = np.random.standard_t(df=3, size=n) * 0.02
    prices = 100 * np.exp(np.cumsum(heavy_tail_rets))
    
    idx = pd.date_range("2020-01-01", periods=n)
    df = pd.DataFrame({"close": prices}, index=idx)
    
    # Dynamic Drivers
    # Dynamic lookback adapting from 50 to 100 over time
    W_t_dynamic = np.linspace(50, 100, n).astype(int)
    # Dynamic epsilon bounding
    eps_t_dynamic = np.full(n, 0.01)
    
    transformed_series = compute_point_63_override(
        df=df,
        W_t=W_t_dynamic,
        epsilon_t=eps_t_dynamic,
        target_col="close",
        symbol="SYNTH"
    )
    
    print("\n--- Tail of Normalized Quantile Series ---")
    print(transformed_series.tail(10))
    
    print("\n--- Stationarity & Normal Space Validation ---")
    valid_slice = transformed_series.iloc[100:]
    mean_val = valid_slice.mean()
    std_val = valid_slice.std()
    skew_val = valid_slice.skew()
    kurt_val = valid_slice.kurtosis()
    
    print(f"Mean (Target ~0): {mean_val:.4f}")
    print(f"Std Dev (Target ~1): {std_val:.4f}")
    print(f"Skewness (Target ~0): {skew_val:.4f}")
    print(f"Excess Kurtosis (Target ~0): {kurt_val:.4f}")
    
    is_normal = abs(mean_val) < 0.2 and abs(std_val - 1.0) < 0.2
    print(f"Distribution cleanly mapped to ~N(0,1)? {is_normal}")
