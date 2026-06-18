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
        max_iter = 50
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
    W_t: Union[int, float, np.ndarray, pd.Series],
    epsilon_t: Union[float, np.ndarray, pd.Series],
    target_col: str = "close",
    symbol: str = '',
    **kwargs: Any
) -> pd.Series:
    """
    Rolling Huber Robust Mean Estimator.
    
    Parameters
    ----------
    df : pd.DataFrame
        Input data.
    W_t : int/float/array
        Dynamic lookback array driver.
    epsilon_t : float/array
        Huber tuning constant 'c' array driver (e.g., 1.345).
    target_col : str
        Target column to derive returns from.
    symbol : str
        Optional identifier.
        
    Returns
    -------
    pd.Series
        Series named "robust_mean" aligned to df.index.
    """
    if df.empty or target_col not in df.columns:
        return pd.Series(name="robust_mean", dtype=float)
        
    n = len(df)
    
    # Calculate returns for analysis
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
    robust_mean_arr = _causal_huber_mean_kernel(
        returns_arr=returns_arr,
        W_t_arr=W_t_arr,
        eps_arr=eps_arr
    )
    
    # Transport boundary
    result_series = pd.Series(robust_mean_arr, index=df.index, name="robust_mean")
    logger.info(f"[POINT_66] Completed Huber Robust Mean Mapping for {symbol}")
    
    return result_series


if __name__ == "__main__":
    print("=== Point 66 V5 Huber Robust Mean Smoke Test ===")
    
    np.random.seed(66)
    n = 300
    
    # Generate standard normal returns
    true_mean = 0.0005
    rets = np.random.normal(true_mean, 0.01, n)
    
    # Inject massive synthetic outliers
    outlier_indices = [50, 100, 150, 200, 250]
    for idx in outlier_indices:
        rets[idx] = 1.50  # +150% impossible return shock
        rets[idx + 1] = -0.90 # -90% impossible crash
        
    prices = 100 * np.exp(np.cumsum(rets))
    idx_dt = pd.date_range("2022-01-01", periods=n)
    df = pd.DataFrame({"close": prices}, index=idx_dt)
    
    # Execute Adapter: Standard Huber tuning constant c = 1.345
    robust_series = compute_point_66_override(df, W_t=60, epsilon_t=1.345, symbol="SYNTH")
    
    # Compare with standard rolling mean
    standard_rolling_mean = pd.Series(rets).rolling(window=60).mean().shift(1).fillna(0.0)
    
    print("\n--- Outlier Insensitivity Verification ---")
    
    # Look closely at periods right after an outlier injection (e.g., period 160)
    eval_idx = 160
    r_mean = robust_series.iloc[eval_idx]
    s_mean = standard_rolling_mean.iloc[eval_idx]
    
    print(f"Standard Sample Mean at t=160 (skewed by outliers): {s_mean:.6f}")
    print(f"Huber Robust Mean at t=160 (insensitive): {r_mean:.6f}")
    print(f"True baseline distribution mean: {true_mean:.6f}")
    
    success = abs(r_mean - true_mean) < abs(s_mean - true_mean)
    print(f"\nOperational Check: Did Huber effectively reject the massive outliers? {success}")