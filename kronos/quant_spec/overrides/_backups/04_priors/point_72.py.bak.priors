"""
KRONOS V5 SOVEREIGN ARCHITECTURE — Bias Override Point 72: "Hill's Tail Index Estimator"

Realigned to V5 standards:
- Parameter-free dynamic drivers (W_t, epsilon_t arrays)
- JIT Kernel Localization (@numba.njit) for extreme value tail index formulation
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

logger = logging.getLogger("kronos.bias_override.point_72")


@njit(cache=True)
def _causal_hill_estimator_kernel(
    y_arr: np.ndarray,
    W_t_arr: np.ndarray,
    eps_arr: np.ndarray
) -> np.ndarray:
    """
    JIT-optimized causal rolling Hill's Tail Index Estimator kernel.
    Evaluates the tail heaviness via Maximum Likelihood Estimation (MLE) of the Generalized Pareto Distribution.
    """
    n_total = len(y_arr)
    out = np.zeros(n_total, dtype=np.float64)
    
    for t in range(n_total):
        lookback = int(W_t_arr[t])
        
        # k is the threshold tail order parameter (number of upper exceedances)
        # Dynamic epsilon_t driver explicitly dictates this parameter
        k = int(eps_arr[t])
        
        # Structural Boundary: Estimator mathematically requires k >= 2 and lookback > k
        if lookback <= k or k < 2 or t < lookback:
            out[t] = 0.0
            continue
            
        # Causality barrier: historical slice strictly up to t-1
        slice_t = y_arr[t - lookback : t]
        
        # Isolate the magnitude of tail events via absolute transformations
        abs_slice = np.abs(slice_t)
        
        # Sort ascending (the extreme tail will occupy the highest indices)
        sorted_slice = np.sort(abs_slice)
        
        # Extract the k-th largest order statistic (the threshold x_k)
        # e.g., if lookback=100 and k=10, the threshold is at index 90
        idx_k = lookback - k
        x_k = sorted_slice[idx_k]
        
        # Safe-guard against log(0) and undefined ratios in zero-volatility windows
        if x_k <= 1e-12:
            out[t] = 0.0
            continue
            
        # Maximum Likelihood Estimation over the top k exceedances
        log_sum = 0.0
        
        # Iterate over the tail strictly (indices: lookback-k to lookback-1)
        for i in range(idx_k, lookback):
            val = sorted_slice[i]
            if val > 0.0:
                log_sum += math.log(val / x_k)
                
        if log_sum <= 0.0:
            out[t] = 0.0
        else:
            # Hill Estimator Formula: alpha_hat = 1 / [ (1/k) * sum(ln(x_i / x_k)) ]
            alpha_hat = 1.0 / ((1.0 / k) * log_sum)
            out[t] = alpha_hat
            
    return out


def compute_point_72_override(
    df: pd.DataFrame,
    W_t: Union[int, float, np.ndarray, pd.Series],
    epsilon_t: Union[int, float, np.ndarray, pd.Series],
    target_col: str = "close",
    symbol: str = '',
    **kwargs: Any
) -> pd.Series:
    """
    Rolling Hill's Tail Index Estimator (Hill MLE).
    
    Parameters
    ----------
    df : pd.DataFrame
        Input target asset data.
    W_t : int/float/array
        Dynamic rolling lookback window size array driver.
    epsilon_t : int/float/array
        Threshold tail order parameter 'k' (number of exceedances).
    target_col : str
        Target column to derive magnitude events from.
    symbol : str
        Optional asset identifier.
        
    Returns
    -------
    pd.Series
        Series named "hill_tail_index" strictly bound to df.index.
    """
    if df.empty or target_col not in df.columns:
        return pd.Series(name="hill_tail_index", dtype=float)
        
    n = len(df)
    
    # Calculate returns. Absolute magnitude extraction is handled natively inside the JIT block.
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
    hill_index_arr = _causal_hill_estimator_kernel(
        y_arr=returns_arr,
        W_t_arr=W_t_arr,
        eps_arr=eps_arr
    )
    
    # Transport boundary
    result_series = pd.Series(hill_index_arr, index=df.index, name="hill_tail_index")
    logger.info(f"[POINT_72] Completed Hill Tail Index Mapping for {symbol}")
    
    return result_series


if __name__ == "__main__":
    print("=== Point 72 V5 Hill Tail Index Estimator Smoke Test ===")
    
    np.random.seed(72)
    n = 1000
    
    # Generate Normal Distribution (Thin Tail -> High Hill Index Alpha)
    normal_rets = np.random.normal(0, 0.01, n)
    
    # Generate Student-t Distribution with degrees of freedom = 3
    # (Heavy Tail -> Alpha should converge near 3.0)
    t_rets = np.random.standard_t(df=3, size=n) * 0.01
    
    # Sequence: 0-500 Normal Regime, 500-1000 Student-T Regime
    rets = np.zeros(n)
    rets[:500] = normal_rets[:500]
    rets[500:] = t_rets[500:]
    
    prices = 100 * np.exp(np.cumsum(rets))
    idx_dt = pd.date_range("2021-01-01", periods=n)
    df = pd.DataFrame({"close": prices}, index=idx_dt)
    
    # Execute Adapter with 200 period lookback and top 20 exceedances (k=20)
    # epsilon_t dynamically represents k = 20
    hill_series = compute_point_72_override(
        df=df, 
        W_t=200, 
        epsilon_t=20, 
        symbol="SYNTH_HEAVY_TAIL"
    )
    
    # Evaluate completely entrenched thin-tail normal segment (e.g., t=480)
    normal_alpha = hill_series.iloc[480]
    
    # Evaluate completely entrenched heavy-tail student-t segment (e.g., t=980)
    student_t_alpha = hill_series.iloc[980]
    
    print(f"Hill Index Alpha (Normal Thin Tail, Expected High > 4.0): {normal_alpha:.4f}")
    print(f"Hill Index Alpha (Student-T df=3 Heavy Tail, Expected ~ 3.0): {student_t_alpha:.4f}")
    
    # Verification condition
    # Heavy tails mathematically produce smaller alpha values.
    success = (student_t_alpha < normal_alpha) and (2.0 < student_t_alpha < 4.0)
    print(f"\nOperational Check: Did the Hill Estimator correctly track the transition to heavy tails? {success}")