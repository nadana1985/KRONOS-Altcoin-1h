"""
KRONOS V5 SOVEREIGN ARCHITECTURE — Bias Override Point 64: "Rolling VaR & Expected Shortfall"

Realigned to V5 standards:
- Parameter-free dynamic drivers (W_t, epsilon_t arrays)
- JIT Kernel Localization (@numba.njit) for VaR and ES computations
- Causal (t-1) slicing strictly observed
- Time-series return aligned to df.index as a DataFrame
"""

from __future__ import annotations

import logging
import math
from typing import Any, Union

import numpy as np
import pandas as pd
from numba import njit

logger = logging.getLogger("kronos.bias_override.point_64")


@njit(cache=True)
def _causal_var_es_kernel(
    returns_arr: np.ndarray,
    W_t_arr: np.ndarray,
    eps_arr: np.ndarray
) -> np.ndarray:
    """
    JIT-optimized causal rolling Value at Risk (VaR) and Expected Shortfall (ES).
    Returns an Nx2 array where col 0 is VaR and col 1 is ES.
    """
    n = len(returns_arr)
    out = np.zeros((n, 2), dtype=np.float64)
    
    for t in range(n):
        lookback = int(W_t_arr[t])
        alpha = eps_arr[t]
        
        # Structural Boundary: warm-up period zeroes
        if lookback <= 0 or t < lookback:
            out[t, 0] = 0.0
            out[t, 1] = 0.0
            continue
            
        # Causality barrier: historical slice from [t-lookback : t-1] inclusive
        slice_t = returns_arr[t - lookback : t]
        
        # Define losses as positive values
        losses = -slice_t
        
        # Sort ascending
        sorted_losses = np.sort(losses)
        
        # The index for VaR at confidence alpha (e.g. 0.95 or 0.99)
        idx = int(math.floor(alpha * lookback))
        if idx >= lookback:
            idx = lookback - 1
        if idx < 0:
            idx = 0
            
        var_limit = sorted_losses[idx]
        
        # Expected Shortfall (Conditional VaR): Average of losses >= VaR
        es_sum = 0.0
        es_count = 0
        for i in range(idx, lookback):
            es_sum += sorted_losses[i]
            es_count += 1
            
        if es_count > 0:
            es = es_sum / es_count
        else:
            es = var_limit
            
        out[t, 0] = var_limit
        out[t, 1] = es
        
    return out


def compute_point_64_override(
    df: pd.DataFrame,
    W_t: Union[int, float, np.ndarray, pd.Series],
    epsilon_t: Union[float, np.ndarray, pd.Series],
    symbol: str = '',
    **kwargs: Any
) -> pd.DataFrame:
    """
    Rolling VaR and Expected Shortfall.
    
    Parameters
    ----------
    df : pd.DataFrame
        Input data containing the 'close' column.
    W_t : int/float/array
        Dynamic lookback array driver.
    epsilon_t : float/array
        Confidence level array driver (e.g., 0.95, 0.99).
    symbol : str
        Optional identifier.
        
    Returns
    -------
    pd.DataFrame
        DataFrame with columns ["var_limit", "expected_shortfall"] aligned to df.index.
    """
    if df.empty or "close" not in df.columns:
        return pd.DataFrame(columns=["var_limit", "expected_shortfall"])
        
    n = len(df)
    
    # Calculate returns for risk analysis
    returns_arr = pd.to_numeric(df["close"], errors="coerce").pct_change().fillna(0.0).values
    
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
    risk_arr = _causal_var_es_kernel(
        returns_arr=returns_arr,
        W_t_arr=W_t_arr,
        eps_arr=eps_arr
    )
    
    # Transport boundary
    result_df = pd.DataFrame(
        risk_arr,
        index=df.index,
        columns=["var_limit", "expected_shortfall"]
    )
    logger.info(f"[POINT_64] Completed VaR & ES Mapping for {symbol}")
    
    return result_df


if __name__ == "__main__":
    print("=== Point 64 V5 VaR & ES Smoke Test ===")
    
    np.random.seed(64)
    n = 500
    
    # Generate prices with heavy tails (jump diffusion proxy)
    rets = np.random.normal(0.0005, 0.01, n)
    # Add a few massive crashes
    rets[100] = -0.15
    rets[200] = -0.22
    rets[300] = -0.18
    
    prices = 100 * np.exp(np.cumsum(rets))
    idx = pd.date_range("2021-01-01", periods=n)
    df = pd.DataFrame({"close": prices}, index=idx)
    
    # Execute Adapter
    # 95% Confidence, 100 period lookback
    risk_df = compute_point_64_override(df, W_t=100, epsilon_t=0.95, symbol="SYNTH")
    
    print("\n--- Tail of Risk DataFrame ---")
    print(risk_df.tail(10))
    
    # Smoke Test Verification: ES >= VaR strictly
    valid_mask = risk_df["var_limit"] > 0
    valid_risk = risk_df[valid_mask]
    
    es_greater_var = (valid_risk["expected_shortfall"] >= valid_risk["var_limit"]).all()
    
    print(f"\nOperational Check: Is Expected Shortfall strictly >= VaR? {es_greater_var}")
    if not es_greater_var:
        failed_rows = valid_risk[valid_risk["expected_shortfall"] < valid_risk["var_limit"]]
        print("Failures:")
        print(failed_rows)