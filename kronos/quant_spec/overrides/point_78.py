"""
KRONOS V5 SOVEREIGN ARCHITECTURE — Bias Override Point 78: "Volatility-Symmetric Triple-Barrier Labeling Engine"

Realigned to V5 standards:
- Parameter-free dynamic drivers (W_t, epsilon_t arrays)
- JIT Kernel Localization (@numba.njit) executing forward-path triple barrier checking
- Causal (t-1) slicing strictly observed for threshold volatility definitions
- Time-series return aligned to df.index
"""

from __future__ import annotations

import logging
import math
from typing import Any, Union

import numpy as np
import pandas as pd
from numba import njit

logger = logging.getLogger("kronos.bias_override.point_78")


@njit(cache=True)
def _triple_barrier_kernel(
    price_arr: np.ndarray,
    W_t_arr: np.ndarray,
    eps_arr: np.ndarray,
    vol_window: int = 50
) -> np.ndarray:
    """
    JIT-optimized Triple-Barrier Labeling mechanism.
    Evaluates strictly historical volatility to dynamically size symmetric horizontal stop-loss
    and profit-take thresholds, then scans forward to label the precise regime outcome natively.
    """
    n = len(price_arr)
    # Target Matrix: [label, ret_at_breach, bars_held]
    out = np.zeros((n, 3), dtype=np.float64)
    
    for t in range(n):
        horizon = int(W_t_arr[t])
        multiplier = eps_arr[t]
        
        # Structural boundary guard
        # Requires enough lookback to construct stable baseline historical volatility
        if t < vol_window or horizon < 1:
            out[t, 0] = 0.0
            out[t, 1] = 0.0
            out[t, 2] = 0.0
            continue
            
        # CAUSALITY BARRIER: Historical Volatility Estimation
        # Must only ingest information strictly terminating at t-1
        slice_p = price_arr[t - vol_window : t]
        
        # Manual Trailing standard deviation over the slice
        var_sum = 0.0
        mean_ret = 0.0
        
        for i in range(1, vol_window):
            ret = (slice_p[i] - slice_p[i-1]) / slice_p[i-1]
            mean_ret += ret
        mean_ret /= (vol_window - 1.0)
        
        for i in range(1, vol_window):
            ret = (slice_p[i] - slice_p[i-1]) / slice_p[i-1]
            diff = ret - mean_ret
            var_sum += diff * diff
            
        # Standard deviation normalized bounds
        vol = math.sqrt(var_sum / (vol_window - 2.0)) if var_sum > 0 else 1e-6
        
        # Execute Triple Barrier Formulation relative to standard price iteration point 't'
        p_t = price_arr[t]
        upper_barrier = p_t * (1.0 + multiplier * vol)
        lower_barrier = p_t * (1.0 - multiplier * vol)
        
        # End constraint bounds (Vertical Expiration Barrier)
        end_idx = min(t + horizon, n - 1)
        
        hit_label = 0.0
        hit_ret = 0.0
        bars_held = 0.0
        
        # FORWARD LABELING SCAN
        # Crucial: Evaluates strictly future data [t+1 : t+horizon] to capture exact class distribution
        for forward_t in range(t + 1, end_idx + 1):
            p_fwd = price_arr[forward_t]
            bars_held = float(forward_t - t)
            
            if p_fwd >= upper_barrier:
                hit_label = 1.0  # Horizontal Profit Barrier breached
                hit_ret = (p_fwd - p_t) / p_t
                break
            elif p_fwd <= lower_barrier:
                hit_label = -1.0 # Horizontal Loss Barrier breached
                hit_ret = (p_fwd - p_t) / p_t
                break
                
        # Vertical Expiration fallback behavior (No Horizontal Breach)
        if hit_label == 0.0 and bars_held > 0.0:
            p_end = price_arr[end_idx]
            hit_ret = (p_end - p_t) / p_t
            hit_label = 0.0  # Structural Trinary 'Neutral' Class
            
        out[t, 0] = hit_label
        out[t, 1] = hit_ret
        out[t, 2] = bars_held
        
    return out


def compute_point_78_override(
    df: pd.DataFrame,
    W_t: Union[int, float, np.ndarray, pd.Series],
    epsilon_t: Union[float, np.ndarray, pd.Series],
    symbol: str = '',
    **kwargs: Any
) -> pd.DataFrame:
    """
    Volatility-Symmetric Triple-Barrier Labeling Engine.
    
    Parameters
    ----------
    df : pd.DataFrame
        Input targeted asset data.
    W_t : int/float/array
        Vertical Barrier (forward prediction bar horizon).
    epsilon_t : float/array
        Horizontal Barrier coefficient (rolling volatility multiplier).
    symbol : str
        Optional string identifier.
        
    Returns
    -------
    pd.DataFrame
        Trinary labels strictly constrained with specific returns and duration mapped to df.index.
    """
    if df.empty or "close" not in df.columns:
        return pd.DataFrame(columns=["label", "ret_at_breach", "bars_held"])
        
    n = len(df)
    
    price_arr = pd.to_numeric(df["close"], errors="coerce").ffill().values
    # Clean zero-price faults
    price_arr = np.where(price_arr <= 0, 1e-6, price_arr)
    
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
    tb_matrix = _triple_barrier_kernel(
        price_arr=price_arr,
        W_t_arr=W_t_arr,
        eps_arr=eps_arr,
        vol_window=50
    )
    
    # Transport boundary execution
    result_df = pd.DataFrame(tb_matrix, index=df.index, columns=["label", "ret_at_breach", "bars_held"])
    
    logger.info(f"[POINT_78] Completed Triple-Barrier Label Extraction tracking for {symbol}")
    
    return result_df


if __name__ == "__main__":
    print("=== Point 78 V5 Triple-Barrier Labeling Smoke Test ===")
    
    np.random.seed(78)
    n = 1000
    
    # Synthesize price sequence featuring varying volatility
    rets = np.random.normal(0, 0.015, n)
    
    # Inject an absolute bullish momentum tear targeting horizontal upper boundaries
    rets[600:615] = 0.04
    
    # Inject a vicious drawdown triggering horizontal lower boundaries
    rets[800:810] = -0.05
    
    prices = 100 * np.exp(np.cumsum(rets))
    idx_dt = pd.date_range("2021-01-01", periods=n)
    df = pd.DataFrame({"close": prices}, index=idx_dt)
    
    # Execute Adapter
    # W_t (Vertical Expiration) = 15 bars forward
    # epsilon_t (Horizontal Target Volatility Scaling) = 2.0x standard deviations
    tb_results = compute_point_78_override(df, W_t=15, epsilon_t=2.0, symbol="SYNTH_TB_TEST")
    
    labels = tb_results["label"]
    
    # Test Space Boundary Distribution
    dist = labels.value_counts().to_dict()
    
    print("\n--- Discrete Target Labeling Distribution ---")
    print(f"Positive Triggers (+1): {dist.get(1.0, 0)}")
    print(f"Negative Triggers (-1): {dist.get(-1.0, 0)}")
    print(f"Neutral Expirations (0): {dist.get(0.0, 0)}")
    
    # Analyze Specific Injection Zones
    # The absolute momentum run starting around t=600 should yield heavily positive mapping
    momentum_segment = labels.iloc[590:600]
    # The massive drawdown starting around t=800 should force negative label mapping prior to it
    drawdown_segment = labels.iloc[790:800]
    
    print("\n--- Structural Edge Mapping Effectiveness ---")
    print(f"Post-600 Bull Matrix contains +1 class? {(momentum_segment == 1.0).any()}")
    print(f"Post-800 Bear Matrix contains -1 class? {(drawdown_segment == -1.0).any()}")
    
    # Verification condition
    valid_space = all(v in [-1.0, 0.0, 1.0] for v in labels.unique() if not pd.isna(v))
    success = valid_space and (dist.get(1.0, 0) > 0) and (dist.get(-1.0, 0) > 0)
    
    print(f"\nOperational Check: Did algorithm strictly bind bounds inside trinary label distribution accurately? {success}")
