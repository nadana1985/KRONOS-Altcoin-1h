"""
KRONOS V5 SOVEREIGN ARCHITECTURE — Bias Override Point 74: "CUSUM Structural Break Detector"

Realigned to V5 standards:
- Parameter-free dynamic drivers (W_t, epsilon_t arrays)
- JIT Kernel Localization (@numba.njit) for recursive CUSUM state tracking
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

logger = logging.getLogger("kronos.bias_override.point_74")


@njit(cache=True)
def _causal_cusum_kernel(
    y_arr: np.ndarray,
    W_t_arr: np.ndarray,
    eps_arr: np.ndarray
) -> np.ndarray:
    """
    JIT-optimized causal recursive CUSUM Structural Break Detector.
    Tracks standardized return anomalies to detect significant regime shifts.
    """
    n = len(y_arr)
    out = np.zeros(n, dtype=np.float64)
    
    # Persistent recursive state variables
    S_pos = 0.0
    S_neg = 0.0
    
    # Standard CUSUM drift allowance (target threshold for standard deviations)
    target_drift = 0.5
    
    for t in range(n):
        lookback = int(W_t_arr[t])
        
        # Epsilon_t dictates the critical filter threshold value 'h'
        h = eps_arr[t]
        
        # Structural boundary check
        # We need 'lookback' elements before t-1 to establish the baseline regime
        if lookback < 2 or t <= lookback:
            out[t] = 0.0
            continue
            
        # CAUSALITY BARRIER: Operational isolation
        # To evaluate the anomaly at t-1, establish the baseline using strictly [t - 1 - lookback : t - 1]
        slice_baseline = y_arr[t - 1 - lookback : t - 1]
        
        # Pass 1: Baseline Mean
        mu = 0.0
        for i in range(lookback):
            mu += slice_baseline[i]
        mu /= lookback
        
        # Pass 2: Baseline Volatility
        var = 0.0
        for i in range(lookback):
            diff = slice_baseline[i] - mu
            var += diff * diff
        var /= (lookback - 1.0)
        
        sigma = math.sqrt(var) if var > 1e-12 else 1e-6
        
        # The latest observed event at t-1
        r_prev = y_arr[t - 1]
        
        # Standardize the event against the baseline
        z = (r_prev - mu) / sigma
        
        # CUSUM Recursive Equations
        S_pos = max(0.0, S_pos + z - target_drift)
        S_neg = min(0.0, S_neg + z + target_drift)
        
        # Threshold Check
        signal = 0.0
        if S_pos > h:
            signal = 1.0       # Positive Structural Break
            S_pos = 0.0        # Reset state upon break
        elif S_neg < -h:
            signal = -1.0      # Negative Structural Break
            S_neg = 0.0        # Reset state upon break
            
        # Store break signal ready for consumption at time t
        out[t] = signal
        
    return out


def compute_point_74_override(
    df: pd.DataFrame,
    W_t: Union[int, float, np.ndarray, pd.Series],
    epsilon_t: Union[float, np.ndarray, pd.Series],
    target_col: str = "close",
    symbol: str = '',
    **kwargs: Any
) -> pd.Series:
    """
    CUSUM Structural Break Detector.
    
    Parameters
    ----------
    df : pd.DataFrame
        Input data dataframe.
    W_t : int/float/array
        Dynamic lookback array establishing the baseline regime length.
    epsilon_t : float/array
        Critical filter threshold value 'h'.
    target_col : str
        Target column for extraction.
    symbol : str
        Optional identifier.
        
    Returns
    -------
    pd.Series
        Trinary break signal (+1, 0, -1) Series mapped to df.index under "cusum_break_signal".
    """
    if df.empty or target_col not in df.columns:
        return pd.Series(name="cusum_break_signal", dtype=float)
        
    n = len(df)
    
    # Calculate returns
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
    cusum_signal_arr = _causal_cusum_kernel(
        y_arr=returns_arr,
        W_t_arr=W_t_arr,
        eps_arr=eps_arr
    )
    
    # Transport boundary
    result_series = pd.Series(cusum_signal_arr, index=df.index, name="cusum_break_signal")
    logger.info(f"[POINT_74] Completed CUSUM Break Signal tracking for {symbol}")
    
    return result_series


if __name__ == "__main__":
    print("=== Point 74 V5 CUSUM Structural Break Smoke Test ===")
    
    np.random.seed(74)
    n = 1000
    
    # Baseline normal regime
    rets = np.random.normal(0, 0.01, n)
    
    # Inject massive asymmetric drift shift (Structural Break at t=500)
    # The regime suddenly experiences heavy positive anomalous drift
    rets[500:520] += 0.035
    
    # Inject a secondary negative break at t=800
    rets[800:820] -= 0.035
    
    prices = 100 * np.exp(np.cumsum(rets))
    idx_dt = pd.date_range("2021-01-01", periods=n)
    df = pd.DataFrame({"close": prices}, index=idx_dt)
    
    # Execute Adapter
    # W_t = 100 (Establish 100 period baseline)
    # epsilon_t = 3.0 (CUSUM threshold 'h': requires roughly cumulative 3 stdev anomaly post-drift)
    break_signals = compute_point_74_override(df, W_t=100, epsilon_t=3.0, symbol="SYNTH")
    
    print("\nTotal Positive Breaks Detected:", (break_signals == 1.0).sum())
    print("Total Negative Breaks Detected:", (break_signals == -1.0).sum())
    
    # Verify exact causality and detection speed
    # Break started at 500. Let's see if a +1 signal appeared between 500 and 510.
    post_break_1 = break_signals.iloc[500:510]
    detected_pos = (post_break_1 == 1.0).any()
    
    post_break_2 = break_signals.iloc[800:810]
    detected_neg = (post_break_2 == -1.0).any()
    
    print(f"\nPositive break rapidly captured within window [500:510]: {detected_pos}")
    print(f"Negative break rapidly captured within window [800:810]: {detected_neg}")
    
    success = detected_pos and detected_neg
    print(f"\nOperational Check: Did CUSUM efficiently map structural boundaries? {success}")
