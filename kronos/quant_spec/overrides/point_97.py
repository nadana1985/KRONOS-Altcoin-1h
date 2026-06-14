"""
KRONOS V5 SOVEREIGN ARCHITECTURE — Bias Override Point 97: "Limit Order Book Queue Priority Placement Modeler"
"""

from __future__ import annotations

import logging
from typing import Any, Union

import numpy as np
import pandas as pd
from numba import njit

logger = logging.getLogger("kronos.bias_override.point_97")

@njit(cache=True)
def _compute_queue_priority_kernel(
    queue_sizes: np.ndarray,
    fill_rates: np.ndarray,
    cancel_rates: np.ndarray,
    W_t: np.ndarray,
    epsilon_t: np.ndarray
) -> np.ndarray:
    """
    JIT Kernel for Queue Priority Placement Modeler.
    Computes the rolling probability of limit order execution.
    """
    n = len(queue_sizes)
    scores = np.zeros(n, dtype=np.float64)
    
    for t in range(1, n):
        window = int(W_t[t])
        eps = epsilon_t[t]
        
        # CAUSALITY BARRIER: Only use historical data strictly up to t-1
        if window < 2 or t < window:
            scores[t] = 0.0
            continue
            
        start_idx = max(0, t - window)
        
        hist_queue = queue_sizes[start_idx:t]
        hist_fills = fill_rates[start_idx:t]
        hist_cancels = cancel_rates[start_idx:t]
        
        N = len(hist_queue)
        
        if N < 2:
            scores[t] = 0.0
            continue
            
        # epsilon_t acts as dynamic queue depletion half-life modifier
        half_life = eps if eps > 0.0 else 1e-4
        decay_constant = np.log(2.0) / half_life
        
        weighted_fills = 0.0
        weighted_cancels = 0.0
        weight_sum = 0.0
        
        # Exponentially decay historical fill and cancel velocities natively
        for i in range(N):
            k = N - i
            weight = np.exp(-decay_constant * k)
            weighted_fills += hist_fills[i] * weight
            weighted_cancels += hist_cancels[i] * weight
            weight_sum += weight
            
        if weight_sum > 0.0:
            avg_fill = weighted_fills / weight_sum
            avg_cancel = weighted_cancels / weight_sum
        else:
            avg_fill = 0.0
            avg_cancel = 0.0
            
        # The last known queue size (at t-1)
        current_queue = hist_queue[N - 1]
        
        if current_queue <= 0.0:
            # If the queue is fully depleted, execution probability jumps natively to ~1.0
            scores[t] = 1.0
            continue
            
        # Queue depletion intensity
        depletion_rate = avg_fill + avg_cancel
        
        if depletion_rate <= 0.0:
            scores[t] = 0.0
        else:
            # Estimate probability of execution mathematically natively
            # Probability P = 1.0 - exp( - (depletion_rate * expected_time_horizon) / current_queue )
            # Window length serves as the tactical time horizon proxy
            prob = 1.0 - np.exp(- (depletion_rate * window) / current_queue)
            
            # Clamp limits organically
            scores[t] = min(1.0, max(0.0, prob))
            
    return scores

def compute_point_97_override(
    df: pd.DataFrame,
    W_t: Union[int, float, np.ndarray, pd.Series],
    epsilon_t: Union[float, np.ndarray, pd.Series],
    queue_col: str = "queue_size",
    fill_col: str = "fill_rate",
    cancel_col: str = "cancel_rate",
    symbol: str = '',
    **kwargs: Any
) -> pd.Series:
    """
    Limit Order Book Queue Priority Placement Modeler Adapter.
    """
    n = len(df)
    
    # Extract structural order book columns (fall back safely if missing)
    queue_sizes = pd.to_numeric(df.get(queue_col, pd.Series(np.zeros(n))), errors="coerce").fillna(0.0).values
    fill_rates = pd.to_numeric(df.get(fill_col, pd.Series(np.zeros(n))), errors="coerce").fillna(0.0).values
    cancel_rates = pd.to_numeric(df.get(cancel_col, pd.Series(np.zeros(n))), errors="coerce").fillna(0.0).values
    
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
        
    scores_arr = _compute_queue_priority_kernel(
        queue_sizes=queue_sizes,
        fill_rates=fill_rates,
        cancel_rates=cancel_rates,
        W_t=W_t_arr,
        epsilon_t=epsilon_t_arr
    )
    
    logger.info(f"[POINT_97] Completed Limit Order Book Queue Placement dynamically securely smoothly for {symbol}")
    
    return pd.Series(scores_arr, index=df.index, name="queue_priority_score")


if __name__ == "__main__":
    print("=== Point 97 V5 LOB Queue Placement Modeler Smoke Test ===")
    np.random.seed(97)
    n = 100
    
    # Synthetic Order Book Matrix Context
    df = pd.DataFrame({
        "queue_size": np.abs(np.random.randn(n) * 100 + 500),   # Constant load of ~500 contracts
        "fill_rate": np.abs(np.random.randn(n) * 20 + 50),      # Filling ~50 contracts/bar
        "cancel_rate": np.abs(np.random.randn(n) * 10 + 20)     # Canceling ~20 contracts/bar
    }, index=pd.date_range("2021-01-01", periods=n))
    
    scores = compute_point_97_override(
        df=df,
        W_t=10, 
        epsilon_t=3.0, 
        queue_col="queue_size",
        fill_col="fill_rate",
        cancel_col="cancel_rate",
        symbol="TEST97"
    )
    
    print("\n[Sample Queue Priority Execution Probabilities (Last 5 Bars)]")
    print(scores.tail())
    
    print("\n[Validation Checks]")
    print(f"1. Strict Lookahead Insulation (t < W_t -> 0.0)? {scores.iloc[5] == 0.0}")
    print(f"2. Values dynamically constrained between 0.0 and 1.0 cleanly natively? {scores.max() <= 1.0 and scores.min() >= 0.0}")
