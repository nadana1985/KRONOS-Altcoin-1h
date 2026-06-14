"""
KRONOS V5 SOVEREIGN ARCHITECTURE — Bias Override Point 68: "Causal Rolling Spearman's Rank Correlation"

Realigned to V5 standards:
- Parameter-free dynamic drivers (W_t, epsilon_t arrays)
- JIT Kernel Localization (@numba.njit) for fractional ranking and Pearson coefficient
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

logger = logging.getLogger("kronos.bias_override.point_68")


@njit(cache=True)
def _causal_spearman_kernel(
    A_arr: np.ndarray,
    B_arr: np.ndarray,
    W_t_arr: np.ndarray,
    eps_arr: np.ndarray
) -> np.ndarray:
    """
    JIT-optimized causal rolling Spearman's Rank Correlation kernel.
    Converts pairwise vectors into fractional ranks and applies Pearson.
    """
    n = len(A_arr)
    out = np.zeros(n, dtype=np.float64)
    
    for t in range(n):
        lookback = int(W_t_arr[t])
        epsilon_t = eps_arr[t]
        
        # Structural Boundary: warm-up period zeroes
        if lookback <= 1 or t < lookback:
            out[t] = 0.0
            continue
            
        # Causality barrier: historical slice strictly up to t-1
        slice_A = A_arr[t - lookback : t]
        slice_B = B_arr[t - lookback : t]
        
        # -- Fractional Ranking for A --
        idx_A = np.argsort(slice_A)
        rank_A = np.zeros(lookback, dtype=np.float64)
        i = 0
        while i < lookback:
            j = i
            # Find all ties dynamically using epsilon_t as a precision multiplier boundary
            anchor = slice_A[idx_A[i]]
            while j < lookback - 1 and abs(slice_A[idx_A[j+1]] - anchor) <= epsilon_t:
                j += 1
            
            # Average fractional rank
            avg_rank = (i + j) / 2.0
            for k in range(i, j + 1):
                rank_A[idx_A[k]] = avg_rank
            i = j + 1
            
        # -- Fractional Ranking for B --
        idx_B = np.argsort(slice_B)
        rank_B = np.zeros(lookback, dtype=np.float64)
        i = 0
        while i < lookback:
            j = i
            anchor = slice_B[idx_B[i]]
            while j < lookback - 1 and abs(slice_B[idx_B[j+1]] - anchor) <= epsilon_t:
                j += 1
                
            avg_rank = (i + j) / 2.0
            for k in range(i, j + 1):
                rank_B[idx_B[k]] = avg_rank
            i = j + 1
            
        # -- Pearson Correlation over Ranks --
        mean_A = 0.0
        mean_B = 0.0
        for i in range(lookback):
            mean_A += rank_A[i]
            mean_B += rank_B[i]
        mean_A /= lookback
        mean_B /= lookback
        
        cov = 0.0
        var_A = 0.0
        var_B = 0.0
        for i in range(lookback):
            dA = rank_A[i] - mean_A
            dB = rank_B[i] - mean_B
            cov += dA * dB
            var_A += dA * dA
            var_B += dB * dB
            
        if var_A <= 0.0 or var_B <= 0.0:
            out[t] = 0.0
        else:
            out[t] = cov / math.sqrt(var_A * var_B)
            
    return out


def compute_point_68_override(
    df: pd.DataFrame,
    W_t: Union[int, float, np.ndarray, pd.Series],
    epsilon_t: Union[float, np.ndarray, pd.Series],
    asset_a_col: str,
    asset_b_col: str,
    symbol: str = '',
    **kwargs: Any
) -> pd.Series:
    """
    Rolling Spearman's Rank Correlation (Rho).
    
    Parameters
    ----------
    df : pd.DataFrame
        Target dataframe.
    W_t : int/float/array
        Dynamic lookback array driver.
    epsilon_t : float/array
        Rank tie-breaking precision multiplier array driver.
    asset_a_col : str
        Primary asset column.
    asset_b_col : str
        Secondary asset column.
    symbol : str
        Optional identifier.
        
    Returns
    -------
    pd.Series
        Series named "spearman_rho" aligned to df.index.
    """
    if df.empty or asset_a_col not in df.columns or asset_b_col not in df.columns:
        return pd.Series(name="spearman_rho", dtype=float)
        
    n = len(df)
    
    # Calculate returns for both assets to enforce stationarity
    A_arr = pd.to_numeric(df[asset_a_col], errors="coerce").pct_change().fillna(0.0).values
    B_arr = pd.to_numeric(df[asset_b_col], errors="coerce").pct_change().fillna(0.0).values
    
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
    spearman_rho_arr = _causal_spearman_kernel(
        A_arr=A_arr,
        B_arr=B_arr,
        W_t_arr=W_t_arr,
        eps_arr=eps_arr
    )
    
    # Transport boundary
    result_series = pd.Series(spearman_rho_arr, index=df.index, name="spearman_rho")
    logger.info(f"[POINT_68] Completed Spearman's Rank Correlation for {asset_a_col} vs {asset_b_col}")
    
    return result_series


if __name__ == "__main__":
    print("=== Point 68 V5 Spearman Rho Smoke Test ===")
    
    np.random.seed(68)
    n = 500
    
    # Generate an underlying hidden factor x
    x = np.random.normal(0, 1, n)
    
    # Asset A tracks x directly
    ret_A = x * 0.01
    
    # Asset B tracks x via a non-linear monotonic cosine-distorted path
    # e.g., ret_B = x^3 + sin(x) to preserve rank but distort linearity
    ret_B = (x**3 + np.sin(x)) * 0.005
    
    prices_A = 100 * np.exp(np.cumsum(ret_A))
    prices_B = 100 * np.exp(np.cumsum(ret_B))
    
    idx_dt = pd.date_range("2021-01-01", periods=n)
    df = pd.DataFrame({"asset_a": prices_A, "asset_b": prices_B}, index=idx_dt)
    
    # Standard Pearson (linear) correlation directly on returns
    pearson_corr = pd.Series(ret_A).rolling(100).corr(pd.Series(ret_B)).shift(1)
    
    # V5 Spearman (Rank) Correlation
    spearman_series = compute_point_68_override(
        df=df,
        W_t=100,
        epsilon_t=1e-8,
        asset_a_col="asset_a",
        asset_b_col="asset_b"
    )
    
    print("\n--- Tail of Spearman Rho Series ---")
    print(spearman_series.tail(10))
    
    eval_idx = 450
    pearson_val = pearson_corr.iloc[eval_idx]
    spearman_val = spearman_series.iloc[eval_idx]
    
    print(f"\nPearson Linear Correlation at t={eval_idx}: {pearson_val:.4f}")
    print(f"Spearman Rank Correlation at t={eval_idx}: {spearman_val:.4f}")
    
    # Spearman should typically be higher/more robust on monotonic non-linear distortions
    # Check if Spearman's rank safely captured the highly monotonic relationship
    success = spearman_val > 0.85 
    print(f"\nOperational Check: Did Spearman capture the non-linear monotonic relationship (>0.85)? {success}")
