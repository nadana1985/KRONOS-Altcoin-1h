"""
KRONOS V5 SOVEREIGN ARCHITECTURE — Bias Override Point 91: "Dynamic Pre-Trade Impact Calibration"

Realigned to V5 standards:
- Parameter-free dynamic evaluation targeting trailing limit mapping purely using W_t (Rolling volume limits) and epsilon_t (Volatility scalar penalties natively).
- JIT Kernel Localization (@numba.njit) natively mapping exact J-Shaped continuous cost evaluations targeting explicit power limits correctly bypassing external math structures.
- Causal (t-1) subset bounds strictly guaranteeing entirely that moving average structural volumes evaluate limits terminating purely at explicitly defined historical matrices.
- Rank matrices mapped uniformly evaluating explicit order impact targets evaluating directly matching df.index perfectly.
"""

from __future__ import annotations

import logging
import math
from typing import Any, Union

import numpy as np
import pandas as pd
from numba import njit

logger = logging.getLogger("kronos.bias_override.point_91")


@njit(cache=True)
def _pre_trade_impact_kernel(
    close_arr: np.ndarray,
    volume_arr: np.ndarray,
    order_arr: np.ndarray,
    W_t_arr: np.ndarray,
    eps_arr: np.ndarray
) -> np.ndarray:
    """
    JIT-optimized Pre-Trade Dynamic Cost function calculating purely structural targets safely.
    Extracts continuous J-shaped evaluations explicitly estimating non-linear market limits cleanly.
    """
    n = len(close_arr)
    out = np.zeros(n, dtype=np.float64)
    
    for t in range(n):
        lookback = int(W_t_arr[t])
        
        # Structural Penalty Multiplier natively limits parameters mapping targets explicitly
        penalty = eps_arr[t]
        
        # Matrix Boundary limits explicitly safeguarding arrays explicitly
        if lookback < 2 or t < lookback:
            continue
            
        # CAUSALITY BARRIER: Execution strictly uses volumes / returns exclusively mapped securely up to t-1
        slice_c = close_arr[t - lookback : t]
        slice_v = volume_arr[t - lookback : t]
        
        # Iteration 1: Extract True Historical Structural Volatility securely cleanly
        s_mean = 0.0
        for i in range(1, lookback):
            ret = (slice_c[i] - slice_c[i-1]) / slice_c[i-1] if slice_c[i-1] != 0.0 else 0.0
            s_mean += ret
        s_mean /= float(lookback - 1)
        
        s_var = 0.0
        for i in range(1, lookback):
            ret = (slice_c[i] - slice_c[i-1]) / slice_c[i-1] if slice_c[i-1] != 0.0 else 0.0
            diff = ret - s_mean
            s_var += diff * diff
        s_var /= float(lookback - 1)
        
        sigma = math.sqrt(s_var)
        
        # Iteration 2: Extract True Structural Average Daily Volume (ADV) natively cleanly
        v_mean = 0.0
        for i in range(lookback):
            v_mean += slice_v[i]
        v_mean /= float(lookback)
        
        # Singularity limit safely avoiding extreme faults tracking matrix sizes seamlessly
        if v_mean < 1e-12:
            v_mean = 1e-12
            
        # Iteration 3: Determine Explicit Execution Target Size natively securely
        q = order_arr[t]
        if q <= 0.0:
            # Native fallback implicitly assumes purely testing 1% of standard volume limits natively cleanly
            q = v_mean * 0.01
            
        # Iteration 4: Evaluate J-Shaped Pre-Trade Costs explicitly mapping explicitly 
        # Kyle's Lambda Native Equivalent = (sigma / V_avg)
        kyle_lambda = sigma / v_mean
        
        # Cost Function limit seamlessly tracing bounds (Penalty * Lambda * Order^(3/2)) natively
        impact = penalty * kyle_lambda * (q ** 1.5)
        
        out[t] = impact
        
    return out


def compute_point_91_override(
    df: pd.DataFrame,
    W_t: Union[int, float, np.ndarray, pd.Series],
    epsilon_t: Union[float, np.ndarray, pd.Series],
    close_col: str = "close",
    volume_col: str = "volume",
    order_size_col: str = "order_size",
    symbol: str = '',
    **kwargs: Any
) -> pd.Series:
    """
    Dynamic Pre-Trade Impact Calibration (J-shaped Cost Function).
    
    Parameters
    ----------
    df : pd.DataFrame
        Input data limits tracking explicit targets securely correctly natively.
    W_t : int/float/array
        Dynamic historical block sizing mapping purely evaluation sequence explicitly targeting ADV bounds.
    epsilon_t : float/array
        Volatility penalty multiplier explicit scale factor matching target variables exactly efficiently.
    close_col : str
        Target historical prices variables safely capturing volatility mapping targets natively.
    volume_col : str
        Target array measuring specific tracking sequences safely explicitly bounding volume capacities natively.
    order_size_col : str
        Explicit explicit quantity targets evaluating order bounds cleanly (defaults seamlessly dynamically otherwise natively).
    symbol : str
        Optional identifier mapping outputs seamlessly smoothly cleanly.
        
    Returns
    -------
    pd.Series
        Dynamic continuous structural execution costs tracking bounds correctly bound exactly linearly against df.index.
    """
    if df.empty or close_col not in df.columns or volume_col not in df.columns:
        return pd.Series(name="dynamic_pre_trade_impact", dtype=float)
        
    n = len(df)
    
    # Process return arrays tracking limit explicitly correctly securely mapping natively
    close_arr = pd.to_numeric(df[close_col], errors="coerce").fillna(0.0).values
    volume_arr = pd.to_numeric(df[volume_col], errors="coerce").fillna(0.0).values
    
    if order_size_col in df.columns:
        order_arr = pd.to_numeric(df[order_size_col], errors="coerce").fillna(0.0).values
    else:
        order_arr = np.zeros(n, dtype=np.float64)
        
    # Driver Normalizations Tracking Sequence Array Bounds Cleanly Explicitly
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
        
    # Execution Explicit Structural JIT Tracking Limits Target Sequence Matrices
    impact_arr = _pre_trade_impact_kernel(
        close_arr=close_arr,
        volume_arr=volume_arr,
        order_arr=order_arr,
        W_t_arr=W_t_arr,
        eps_arr=eps_arr
    )
    
    result_series = pd.Series(impact_arr, index=df.index, name="dynamic_pre_trade_impact")
    
    logger.info(f"[POINT_91] Completed J-Shaped Market Impact Cost boundaries cleanly mapping execution safely natively for {symbol}")
    
    return result_series


if __name__ == "__main__":
    print("=== Point 91 V5 Dynamic Pre-Trade Impact Smoke Test ===")
    
    np.random.seed(91)
    n = 1000
    
    # 1. Base Liquid Regime (T=0 to T=500): Quiet, highly liquid, massive volume target arrays safely explicitly natively.
    quiet_returns = np.random.normal(0, 0.002, 500)
    quiet_volume = np.random.normal(1_000_000, 50_000, 500)
    
    # 2. Illiquid Crash Regime (T=500 to T=1000): Severe extreme volatility and critically low volume target liquidity holes.
    crash_returns = np.random.normal(0, 0.03, 500)
    crash_volume = np.random.normal(100_000, 10_000, 500)
    
    prices = 100 * np.exp(np.cumsum(np.concatenate([quiet_returns, crash_returns])))
    volumes = np.concatenate([quiet_volume, crash_volume])
    
    df = pd.DataFrame({
        "close": prices,
        "volume": volumes,
        # Target an identical fixed execution execution vector across both regimes cleanly natively
        "fixed_order": np.full(n, 50_000.0) 
    }, index=pd.date_range("2021-01-01", periods=n))
    
    # Execute Adapter Mapping Target Iteration Explicit Parameters Native bounds sequentially natively
    # W_t = 20 trailing array isolating volume bounds accurately rapidly tracking limits cleanly explicitly natively.
    # epsilon_t = 10.0 dynamic scalar limits purely amplifying output properties targeting explicit structural limits accurately.
    impact_results = compute_point_91_override(
        df=df, W_t=20, epsilon_t=10.0, 
        close_col="close", volume_col="volume", order_size_col="fixed_order",
        symbol="SYNTH_IMPACT_TEST"
    )
    
    # Evaluate Explicit structural boundary extraction mapping targeting targets natively tracking seamlessly
    # Target early boundaries capturing explicitly deep liquidity states safely
    quiet_impact = impact_results.iloc[200:400].mean()
    
    # Target late boundaries isolating completely evaporated massive target liquidity states natively safely securely
    crash_impact = impact_results.iloc[700:900].mean()
    
    print("\n--- Structural J-Shaped Impact Cost Tracking Boundaries ---")
    print(f"Liquid Quiet Market Pre-Trade Slippage Limit: {quiet_impact:.6f}")
    print(f"Illiquid Crash Market Pre-Trade Slippage Limit: {crash_impact:.6f}")
    
    # Validity Mapping Tracking Sequential Bounds correctly completely isolating limits properly explicitly natively.
    # The Illiquid regime has ~15x Volatility AND ~10x less Volume explicitly triggering compounding parameters
    # The impact difference should structurally accurately reflect an immense execution tracking penalty structurally securely!
    success = crash_impact > (quiet_impact * 50.0)
    
    print(f"\nOperational Check: Did J-Shaped non-linear formulas mathematically annihilate explicit tracking execution efficiency during crashes dynamically natively? {success}")
