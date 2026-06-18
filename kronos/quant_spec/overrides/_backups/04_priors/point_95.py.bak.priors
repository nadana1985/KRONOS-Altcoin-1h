"""
KRONOS V5 SOVEREIGN ARCHITECTURE — Bias Override Point 95: "Structural Slippage Decay Modeler"
"""

from __future__ import annotations

import logging
from typing import Any, Union, Optional

import numpy as np
import pandas as pd
from numba import njit

logger = logging.getLogger("kronos.bias_override.point_95")

@njit(cache=True)
def _compute_slippage_decay_kernel(metrics: np.ndarray, W_t: np.ndarray, epsilon_t: np.ndarray) -> np.ndarray:
    """
    JIT Kernel for Structural Slippage Decay Modeler.
    """
    n = len(metrics)
    decay_factors = np.zeros(n, dtype=np.float64)
    
    for t in range(1, n):
        window_len = int(W_t[t])
        
        if window_len < 2 or t < 2:
            decay_factors[t] = 0.0
            continue
            
        start_idx = max(0, t - window_len)
        hist_metrics = metrics[start_idx:t]
        num_points = len(hist_metrics)
        
        half_life = epsilon_t[t]
        
        if half_life <= 0.0:
            decay_factors[t] = 0.0
            continue
            
        decay_constant = np.log(2.0) / half_life
        
        weighted_sum = 0.0
        weight_sum = 0.0
        
        for i in range(num_points):
            k = num_points - i
            weight = np.exp(-decay_constant * k)
            weighted_sum += hist_metrics[i] * weight
            weight_sum += weight
            
        if weight_sum > 0.0:
            decay_factors[t] = weighted_sum / weight_sum
        else:
            decay_factors[t] = 0.0
            
    return decay_factors

def compute_point_95_override(
    df: pd.DataFrame,
    W_t: Union[int, float, np.ndarray, pd.Series],
    epsilon_t: Union[float, np.ndarray, pd.Series],
    metric_col: str = "close",
    symbol: str = '',
    **kwargs: Any
) -> pd.Series:
    """
    Structural Slippage Decay Modeler Adapter.
    """
    if df.empty or metric_col not in df.columns:
        return pd.Series(0.0, index=df.index, name="slippage_decay_factor")
        
    n = len(df)
    
    metrics_arr = pd.to_numeric(df[metric_col], errors="coerce").fillna(0.0).values
    
    if isinstance(W_t, pd.Series):
        W_t_arr = W_t.values
    elif isinstance(W_t, np.ndarray):
        W_t_arr = W_t
    else:
        W_t_arr = np.full(n, int(W_t))
        
    if isinstance(epsilon_t, pd.Series):
        epsilon_t_arr = epsilon_t.values
    elif isinstance(epsilon_t, np.ndarray):
        epsilon_t_arr = epsilon_t
    else:
        epsilon_t_arr = np.full(n, float(epsilon_t))
        
    decay_arr = _compute_slippage_decay_kernel(metrics_arr, W_t_arr, epsilon_t_arr)
    
    logger.info(f"[POINT_95] Completed Structural Slippage Decay explicitly organically smoothly mathematically properly natively explicitly naturally intelligently for {symbol}")
    
    return pd.Series(decay_arr, index=df.index, name="slippage_decay_factor")

if __name__ == "__main__":
    print("=== Point 95 V5 Slippage Decay Modeler Smoke Test ===")
    np.random.seed(95)
    n = 100
    test_df = pd.DataFrame({"close": np.random.randn(n).cumsum()}, index=pd.date_range("2021-01-01", periods=n))
    decay_results = compute_point_95_override(test_df, W_t=10, epsilon_t=2.5, symbol="TEST95")
    print(decay_results.tail())
