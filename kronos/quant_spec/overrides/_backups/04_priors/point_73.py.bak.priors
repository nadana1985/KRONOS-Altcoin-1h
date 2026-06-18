"""
KRONOS V5 SOVEREIGN ARCHITECTURE — Bias Override Point 73: "Rolling Johansen Trace Test Proxy"

Realigned to V5 standards:
- Parameter-free dynamic drivers (W_t, epsilon_t arrays)
- JIT Kernel Localization (@numba.njit) for canonical correlation and trace statistics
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

logger = logging.getLogger("kronos.bias_override.point_73")


@njit(cache=True)
def _causal_johansen_trace_kernel(
    y1_arr: np.ndarray,
    y2_arr: np.ndarray,
    W_t_arr: np.ndarray,
    eps_arr: np.ndarray
) -> np.ndarray:
    """
    JIT-optimized causal rolling Johansen Trace Test Proxy kernel.
    Executes a rolling VECM matrix proxy to identify cointegrated paths natively.
    """
    n = len(y1_arr)
    out = np.zeros(n, dtype=np.float64)
    
    for t in range(n):
        lookback = int(W_t_arr[t])
        epsilon_t = eps_arr[t]
        
        # Structural Boundary: warm-up period zeroes
        if lookback < 10 or t < lookback:
            out[t] = 0.0
            continue
            
        # Causality barrier: strictly historical slice up to t-1
        slice_y1 = y1_arr[t - lookback : t]
        slice_y2 = y2_arr[t - lookback : t]
        
        T = lookback - 1
        
        # 1. Demean differences (R0) and lags (R1)
        mean_dy1, mean_dy2 = 0.0, 0.0
        mean_y1, mean_y2 = 0.0, 0.0
        
        for i in range(T):
            mean_dy1 += (slice_y1[i+1] - slice_y1[i])
            mean_dy2 += (slice_y2[i+1] - slice_y2[i])
            mean_y1 += slice_y1[i]
            mean_y2 += slice_y2[i]
            
        mean_dy1 /= T
        mean_dy2 /= T
        mean_y1 /= T
        mean_y2 /= T
        
        # 2. Compute Covariance Matrices S00, S11, S01
        S00 = np.zeros((2, 2), dtype=np.float64)
        S11 = np.zeros((2, 2), dtype=np.float64)
        S01 = np.zeros((2, 2), dtype=np.float64)
        
        for i in range(T):
            d1 = (slice_y1[i+1] - slice_y1[i]) - mean_dy1
            d2 = (slice_y2[i+1] - slice_y2[i]) - mean_dy2
            y1 = slice_y1[i] - mean_y1
            y2 = slice_y2[i] - mean_y2
            
            S00[0, 0] += d1 * d1
            S00[0, 1] += d1 * d2
            S00[1, 0] += d2 * d1
            S00[1, 1] += d2 * d2
            
            S11[0, 0] += y1 * y1
            S11[0, 1] += y1 * y2
            S11[1, 0] += y2 * y1
            S11[1, 1] += y2 * y2
            
            S01[0, 0] += d1 * y1
            S01[0, 1] += d1 * y2
            S01[1, 0] += d2 * y1
            S01[1, 1] += d2 * y2
            
        S00 /= T
        S11 /= T
        S01 /= T
        
        S10 = np.zeros((2, 2), dtype=np.float64)
        S10[0, 0] = S01[0, 0]
        S10[0, 1] = S01[1, 0]
        S10[1, 0] = S01[0, 1]
        S10[1, 1] = S01[1, 1]
        
        # 3. Matrix Regularization (epsilon_t floor)
        S00[0, 0] += epsilon_t
        S00[1, 1] += epsilon_t
        S11[0, 0] += epsilon_t
        S11[1, 1] += epsilon_t
        
        # 4. Explicit 2x2 Inversion for absolute safety against Numba LinAlg exceptions
        det_S00 = S00[0, 0] * S00[1, 1] - S00[0, 1] * S00[1, 0]
        if det_S00 == 0:
            out[t] = 0.0
            continue
            
        S00_inv = np.zeros((2, 2), dtype=np.float64)
        S00_inv[0, 0] = S00[1, 1] / det_S00
        S00_inv[1, 1] = S00[0, 0] / det_S00
        S00_inv[0, 1] = -S00[0, 1] / det_S00
        S00_inv[1, 0] = -S00[1, 0] / det_S00
        
        det_S11 = S11[0, 0] * S11[1, 1] - S11[0, 1] * S11[1, 0]
        if det_S11 == 0:
            out[t] = 0.0
            continue
            
        S11_inv = np.zeros((2, 2), dtype=np.float64)
        S11_inv[0, 0] = S11[1, 1] / det_S11
        S11_inv[1, 1] = S11[0, 0] / det_S11
        S11_inv[0, 1] = -S11[0, 1] / det_S11
        S11_inv[1, 0] = -S11[1, 0] / det_S11
        
        # 5. Target Matrix for Eigenvalues: M = S11_inv * S10 * S00_inv * S01
        M1 = np.zeros((2, 2), dtype=np.float64)
        for i in range(2):
            for j in range(2):
                for k in range(2):
                    M1[i, j] += S11_inv[i, k] * S10[k, j]
                    
        M2 = np.zeros((2, 2), dtype=np.float64)
        for i in range(2):
            for j in range(2):
                for k in range(2):
                    M2[i, j] += M1[i, k] * S00_inv[k, j]
                    
        M3 = np.zeros((2, 2), dtype=np.float64)
        for i in range(2):
            for j in range(2):
                for k in range(2):
                    M3[i, j] += M2[i, k] * S01[k, j]
                    
        # 6. Extract Canonical Correlations (Eigenvalues of M3)
        a = M3[0, 0]
        b = M3[0, 1]
        c = M3[1, 0]
        d = M3[1, 1]
        
        trace = a + d
        det = a * d - b * c
        
        disc = trace * trace - 4.0 * det
        if disc < 0:
            disc = 0.0
            
        eig1 = (trace + math.sqrt(disc)) / 2.0
        eig2 = (trace - math.sqrt(disc)) / 2.0
        
        # Clamp eigenvalues mathematically [0, 1) to prevent log(0)
        eig1 = max(0.0, min(0.999999, eig1))
        eig2 = max(0.0, min(0.999999, eig2))
        
        # 7. Compute Johansen Trace Statistic
        trace_stat = -T * (math.log(1.0 - eig1) + math.log(1.0 - eig2))
        out[t] = trace_stat
        
    return out


def compute_point_73_override(
    df: pd.DataFrame,
    W_t: Union[int, float, np.ndarray, pd.Series],
    epsilon_t: Union[float, np.ndarray, pd.Series],
    asset_a_col: str,
    asset_b_col: str,
    symbol: str = '',
    **kwargs: Any
) -> pd.Series:
    """
    Rolling Johansen Trace Test Proxy.
    
    Parameters
    ----------
    df : pd.DataFrame
        Target dataframe.
    W_t : int/float/array
        Dynamic lookback array driver.
    epsilon_t : float/array
        Matrix regularization floor multiplier.
    asset_a_col : str
        Primary asset column.
    asset_b_col : str
        Secondary asset column.
    symbol : str
        Optional identifier.
        
    Returns
    -------
    pd.Series
        Series named "johansen_trace_stat" aligned to df.index.
    """
    if df.empty or asset_a_col not in df.columns or asset_b_col not in df.columns:
        return pd.Series(name="johansen_trace_stat", dtype=float)
        
    n = len(df)
    
    # Johansen natively processes price paths (usually log prices) to extract difference matrices
    # For robust stability, we will use log prices internally.
    y1_arr = np.log(pd.to_numeric(df[asset_a_col], errors="coerce").ffill().values)
    y2_arr = np.log(pd.to_numeric(df[asset_b_col], errors="coerce").ffill().values)
    
    # Clean any immediate infs
    y1_arr = np.nan_to_num(y1_arr, nan=0.0, posinf=0.0, neginf=0.0)
    y2_arr = np.nan_to_num(y2_arr, nan=0.0, posinf=0.0, neginf=0.0)
    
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
        
    # Execute JIT Kernel
    johansen_arr = _causal_johansen_trace_kernel(
        y1_arr=y1_arr,
        y2_arr=y2_arr,
        W_t_arr=W_t_arr,
        eps_arr=eps_arr
    )
    
    # Transport boundary
    result_series = pd.Series(johansen_arr, index=df.index, name="johansen_trace_stat")
    logger.info(f"[POINT_73] Completed Johansen Trace Stat mapping for {asset_a_col} vs {asset_b_col}")
    
    return result_series


if __name__ == "__main__":
    print("=== Point 73 V5 Johansen Trace Stat Smoke Test ===")
    
    np.random.seed(73)
    n = 1000
    
    # 1. Generate a purely random walk (Asset A)
    step_a = np.random.normal(0, 0.01, n)
    price_a = 100 * np.exp(np.cumsum(step_a))
    
    # 2. Generate a highly cointegrated random walk (Asset B)
    # y2_t = y1_t + error_t (where error is stationary AR1)
    error = np.zeros(n)
    for t in range(1, n):
        error[t] = 0.5 * error[t-1] + np.random.normal(0, 0.005) # Strong mean-reversion
        
    price_b = price_a * np.exp(error)
    
    # 3. Generate an entirely decoupled random walk (Asset C)
    step_c = np.random.normal(0, 0.01, n)
    price_c = 100 * np.exp(np.cumsum(step_c))
    
    idx_dt = pd.date_range("2021-01-01", periods=n)
    df = pd.DataFrame({
        "asset_a": price_a, 
        "asset_b": price_b,  # Cointegrated with A
        "asset_c": price_c   # Decoupled from A
    }, index=idx_dt)
    
    # Test 1: Cointegrated Pair (A vs B)
    # Should yield a HIGH trace statistic indicating significant cointegrating vectors
    trace_cointegrated = compute_point_73_override(
        df=df, W_t=200, epsilon_t=1e-8, 
        asset_a_col="asset_a", asset_b_col="asset_b"
    )
    
    # Test 2: Decoupled Pair (A vs C)
    # Should yield a LOW trace statistic indicating failure to reject null of 0 cointegrating vectors
    trace_decoupled = compute_point_73_override(
        df=df, W_t=200, epsilon_t=1e-8, 
        asset_a_col="asset_a", asset_b_col="asset_c"
    )
    
    val_coint = trace_cointegrated.iloc[900]
    val_decoup = trace_decoupled.iloc[900]
    
    print(f"Trace Statistic (Cointegrated Pair A-B): {val_coint:.4f}")
    print(f"Trace Statistic (Decoupled Pair A-C)   : {val_decoup:.4f}")
    
    success = (val_coint > val_decoup * 2.0)
    print(f"\nOperational Check: Did Johansen safely isolate the structural cointegration? {success}")
