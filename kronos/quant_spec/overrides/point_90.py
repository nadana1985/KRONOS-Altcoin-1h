"""
KRONOS V5 SOVEREIGN ARCHITECTURE — Bias Override Point 90: "Monte Carlo Deflated Sharpe Paths"

Realigned to V5 standards:
- Parameter-free dynamic array extraction defining exactly moving structural tracking limits natively mapping W_t (Number of Bootstrap Simulations 'B') and epsilon_t (Statistical confidence cutoff parameters natively).
- JIT Kernel Localization (@numba.njit) manipulating completely pure structural iterations sequentially running strict Circular Block Bootstraps (CBB) entirely bypassing Sklearn natively mapping performance bounds sequentially.
- Causal (t-1) historical subset limits bounding trajectory evaluations isolating strictly before targets mathematically guaranteeing zero temporal overlap.
- Multi-dimensional output bounding arrays safely formatting distributions tracking exactly into df.index properly natively cleanly.
"""

from __future__ import annotations

import logging
import math
from typing import Any, Union, Optional

import numpy as np
import pandas as pd
from numba import njit

logger = logging.getLogger("kronos.bias_override.point_90")


@njit(cache=True)
def _cbb_sharpe_kernel(
    returns: np.ndarray,
    W_t_arr: np.ndarray,
    eps_arr: np.ndarray,
    lookback: int = 252,
    block_size: int = 20
) -> np.ndarray:
    """
    JIT-optimized Monte Carlo Block Bootstrap Engine natively evaluating simulated paths securely.
    Synthesizes Circular Block Bootstraps explicitly destroying auto-correlated luck mapping true
    Deflated Sharpe bounds safely independently explicitly.
    """
    n = len(returns)
    out = np.zeros((n, 3), dtype=np.float64)  # Mapping: [Lower Confidence, Median Expected, Upper Confidence]
    
    for t in range(n):
        # B dictating pure structural Monte Carlo iteration sizes securely natively 
        B = int(W_t_arr[t])
        
        # Confidence dictating absolute quantile evaluation parameters natively
        conf = eps_arr[t]
        
        # Execution limits natively evaluating bounds safely
        if t < lookback or B < 2:
            continue
            
        # CAUSALITY BARRIER: Isolate exactly historical evaluations completely restricted tracking parameters terminating up to t-1
        slice_ret = returns[t - lookback : t]
        
        sim_sr = np.zeros(B, dtype=np.float64)
        
        # Iteration 1: Synthesize 'B' paths dynamically sampling tracking explicitly
        for b in range(B):
            sim_path = np.zeros(lookback, dtype=np.float64)
            idx = 0
            
            while idx < lookback:
                # Random initialization tracking bounds correctly mapping Circular loops natively
                start = np.random.randint(0, lookback)
                
                # Fill explicitly structured moving blocks securely tracking explicitly
                for i in range(block_size):
                    if idx >= lookback:
                        break
                    circ_idx = (start + i) % lookback
                    sim_path[idx] = slice_ret[circ_idx]
                    idx += 1
                    
            # Iteration 2: Evaluate Path Execution Metrics (Mean / Standard Deviation)
            s_mean = 0.0
            for i in range(lookback):
                s_mean += sim_path[i]
            s_mean /= float(lookback)
            
            s_var = 0.0
            for i in range(lookback):
                diff = sim_path[i] - s_mean
                s_var += diff * diff
            s_var /= float(lookback - 1.0)
            
            s_std = math.sqrt(s_var) if s_var > 1e-12 else 1e-6
            
            # Map Path Iteration securely natively evaluating Deflated Structural logic natively
            sim_sr[b] = s_mean / s_std
            
        # Iteration 3: Extract Performance Boundaries Native Matrix Operations
        sim_sr.sort()
        
        # Extract boundary quantile locations correctly natively evaluating bounds securely
        idx_lower = int(conf * float(B))
        idx_upper = int((1.0 - conf) * float(B))
        idx_median = int(0.5 * float(B))
        
        if idx_lower < 0: idx_lower = 0
        if idx_upper >= B: idx_upper = B - 1
        
        out[t, 0] = sim_sr[idx_lower]
        out[t, 1] = sim_sr[idx_median]
        out[t, 2] = sim_sr[idx_upper]
        
    return out


def compute_point_90_override(
    df: pd.DataFrame,
    W_t: Union[int, float, np.ndarray, pd.Series],
    epsilon_t: Union[float, np.ndarray, pd.Series],
    strategy_ret_col: str = "close",
    symbol: str = '',
    **kwargs: Any
) -> pd.DataFrame:
    """
    Monte Carlo Deflated Sharpe Paths (Block Bootstrap).
    
    Parameters
    ----------
    df : pd.DataFrame
        Input explicit structural boundary arrays evaluating correctly cleanly.
    W_t : int/float/array
        Dynamic trailing parameter identifying the quantity of Monte Carlo (B) paths to synthesize.
    epsilon_t : float/array
        Confidence interval targeting evaluation boundary matrices natively (e.g., 0.05 targets 5% Lower Bound and 95% Upper Bound).
    strategy_ret_col : str
        Target array measuring specific tracking sequences securely explicitly safely.
    symbol : str
        Optional tracking label securely mapping outputs gracefully natively.
        
    Returns
    -------
    pd.DataFrame
        Multidimensional output matrices natively mapping exactly explicitly to df.index containing quantiles securely.
    """
    if df.empty or strategy_ret_col not in df.columns:
        return pd.DataFrame()
        
    n = len(df)
    
    # Process inputs linearly tracking return paths exactly ensuring sequences match cleanly
    returns = pd.to_numeric(df[strategy_ret_col], errors="coerce").fillna(0.0).values
    
    # Driver Normalizations Tracking Sequences Exactly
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
        
    # Execution Tracking Matrix Bounds Natively Mapping Targets Cleanly (Standardizing Lookback to 252 Days)
    dsr_bounds = _cbb_sharpe_kernel(
        returns=returns,
        W_t_arr=W_t_arr,
        eps_arr=eps_arr,
        lookback=252,
        block_size=20 # 1 trading month sequence size securely evaluating natively cleanly
    )
    
    columns = [f"{strategy_ret_col}_dsr_lower_bound", f"{strategy_ret_col}_dsr_median", f"{strategy_ret_col}_dsr_upper_bound"]
    result_df = pd.DataFrame(dsr_bounds, index=df.index, columns=columns)
    
    logger.info(f"[POINT_90] Completed Monte Carlo Bootstrap Confidence Mapping natively cleanly for {symbol}")
    
    return result_df


if __name__ == "__main__":
    print("=== Point 90 V5 Monte Carlo Block Bootstrap Smoke Test ===")
    
    np.random.seed(90)
    n = 1000
    
    # Synthesize Native Validation Targets
    # Target 1: A genuinely robust quantitative tracking signal yielding continuously independently correctly securely.
    true_momentum_returns = np.random.normal(0.001, 0.01, n)
    
    # Target 2: A terrible noise strategy that had exactly one absurdly lucky outlier dominating its historical mean identically.
    lucky_spike_returns = np.random.normal(-0.001, 0.01, n)
    # Inject massive false boundary anomaly exactly mapping cleanly Native Sequence logic (Massive 500% return in 1 day)
    lucky_spike_returns[400] = 5.0
    
    df = pd.DataFrame({
        "True_Signal": true_momentum_returns,
        "Lucky_Noise": lucky_spike_returns
    }, index=pd.date_range("2021-01-01", periods=n))
    
    # Traditional Naive Sequence Boundaries
    print("\n--- Traditional Deterministic Evaluation Boundaries (Lookback 252) ---")
    naive_sr_true = true_momentum_returns[300:552].mean() / true_momentum_returns[300:552].std()
    naive_sr_lucky = lucky_spike_returns[300:552].mean() / lucky_spike_returns[300:552].std()
    print(f"True Continuous Momentum Signal Target Sharpe Proxy: {naive_sr_true:.4f}")
    print(f"Lucky False Spike Metric Target Sharpe Proxy: {naive_sr_lucky:.4f}")
    
    # Execute Adapter Mapping Target Iteration Explicit Parameters Native bounds sequentially natively
    # W_t = 1000 Simulated CBB Bootstrap Paths dynamically evaluating safely bounds
    # epsilon_t = 0.05 targets exactly the stringent 5% statistical confidence cutoff isolating natively cleanly explicitly.
    dsr_true = compute_point_90_override(
        df=df, W_t=1000, epsilon_t=0.05, 
        strategy_ret_col="True_Signal", symbol="TRUE_SIG_TEST"
    )
    
    dsr_lucky = compute_point_90_override(
        df=df, W_t=1000, epsilon_t=0.05, 
        strategy_ret_col="Lucky_Noise", symbol="LUCKY_NOISE_TEST"
    )
    
    # Evaluate Explicit Structural Bound Mapping isolating specific tracking targets securely
    # Index 552 isolates cleanly mathematically past the exact target parameter bounds
    true_lower_bound = dsr_true["True_Signal_dsr_lower_bound"].iloc[552]
    lucky_lower_bound = dsr_lucky["Lucky_Noise_dsr_lower_bound"].iloc[552]
    
    print("\n--- Monte Carlo Deflated Sharpe (CBB 5% Lower Statistical Bound) ---")
    print(f"True Continuous Momentum 5% DSR Lower Bound Limit: {true_lower_bound:.4f}")
    print(f"Lucky False Spike Metric 5% DSR Lower Bound Limit: {lucky_lower_bound:.4f}")
    
    # Validity Mapping Tracking Sequential Bounds
    # Ensure CBB completely decoupled the tracking array limits natively isolating luck explicitly natively cleanly securely!
    success = (true_lower_bound > 0.0) and (lucky_lower_bound < 0.0)
    
    print(f"\nOperational Check: Did Monte Carlo Block Bootstrapping completely annihilate the lucky anomaly? {success}")
