"""
KRONOS V5 SOVEREIGN ARCHITECTURE — Bias Override Point 99: "Dynamic Risk Parity Allocation"
(Equal Risk Contribution Solver)
"""

from __future__ import annotations

import logging
from typing import Any, Union, Optional, List

import numpy as np
import pandas as pd
from numba import njit

logger = logging.getLogger("kronos.bias_override.point_99")

@njit(cache=True)
def _compute_risk_parity_kernel(
    returns_matrix: np.ndarray,
    W_t: np.ndarray,
    epsilon_t: np.ndarray
) -> np.ndarray:
    """
    JIT Kernel for Equal Risk Contribution (ERC) Optimization.
    Calculates the historical covariance matrix, applies ridge regularization,
    and executes a cyclical coordinate descent solver iteratively minimizing MRC differences.
    """
    num_bars = returns_matrix.shape[0]
    num_assets = returns_matrix.shape[1]
    weights = np.zeros((num_bars, num_assets), dtype=np.float64)
    
    for t in range(1, num_bars):
        window = int(W_t[t])
        eps = epsilon_t[t]
        
        # CAUSALITY BARRIER: Only use historical data strictly up to t-1
        if window < 2 or t < window:
            continue
            
        start_idx = max(0, t - window)
        X = returns_matrix[start_idx:t]
        N = X.shape[0]
        
        if N < 2:
            continue
            
        # 1. Historical Covariance Matrix calculation
        means = np.zeros(num_assets)
        for i in range(N):
            for j in range(num_assets):
                means[j] += X[i, j]
        for j in range(num_assets):
            means[j] /= N
            
        cov = np.zeros((num_assets, num_assets))
        for i in range(N):
            for j in range(num_assets):
                for k in range(num_assets):
                    cov[j, k] += (X[i, j] - means[j]) * (X[i, k] - means[k])
                    
        for j in range(num_assets):
            for k in range(num_assets):
                cov[j, k] /= (N - 1)
                
        # 2. Ridge Regularization Stabilization Floor (epsilon_t)
        for j in range(num_assets):
            cov[j, j] += eps
            
        # 3. Cyclical Coordinate Descent Solver for ERC Allocation
        w = np.ones(num_assets) / num_assets
        max_iter = 100
        tol = 1e-6
        
        for iteration in range(max_iter):
            max_diff = 0.0
            
            for i in range(num_assets):
                # Calculate c_i = sum_{j != i} cov_{ij} w_j
                c_i = 0.0
                for j in range(num_assets):
                    if i != j:
                        c_i += cov[i, j] * w[j]
                        
                var_i = cov[i, i]
                if var_i <= 0.0:
                    var_i = 1e-8
                    
                # Update rule for equal risk contribution matching
                # Roots derived strictly via target optimization where w_i * (Sigma w)_i = constant
                new_w_i = (-c_i + np.sqrt(c_i**2 + 4.0 * var_i)) / (2.0 * var_i)
                
                diff = abs(new_w_i - w[i])
                if diff > max_diff:
                    max_diff = diff
                    
                w[i] = new_w_i
                
            if max_diff < tol:
                break
                
        # 4. Normalize weights to strictly sum to 1.0 organically
        sum_w = 0.0
        for i in range(num_assets):
            sum_w += w[i]
            
        if sum_w > 0.0:
            for i in range(num_assets):
                weights[t, i] = w[i] / sum_w
        else:
            # Fallback scaling condition if mathematically degenerate
            for i in range(num_assets):
                weights[t, i] = 1.0 / num_assets
                
    return weights

def compute_point_99_override(
    df: pd.DataFrame,
    W_t: Union[int, float, np.ndarray, pd.Series],
    epsilon_t: Union[float, np.ndarray, pd.Series],
    asset_cols: Optional[List[str]] = None,
    symbol: str = '',
    **kwargs: Any
) -> pd.DataFrame:
    """
    Dynamic Risk Parity Allocation Sizing Adapter.
    """
    if asset_cols is None or len(asset_cols) == 0:
        logger.warning(f"[POINT_99] No asset columns provided for {symbol}. Returning empty DataFrame.")
        return pd.DataFrame(index=df.index)
        
    for col in asset_cols:
        if col not in df.columns:
            logger.warning(f"[POINT_99] Asset column {col} missing for {symbol}. Returning empty DataFrame.")
            return pd.DataFrame(index=df.index)
            
    n = len(df)
    returns_matrix = df[asset_cols].fillna(0.0).values
    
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
        
    weights_matrix = _compute_risk_parity_kernel(returns_matrix, W_t_arr, epsilon_t_arr)
    
    weights_df = pd.DataFrame(weights_matrix, index=df.index, columns=[f"{col}_rp_weight" for col in asset_cols])
    
    logger.info(f"[POINT_99] Completed Dynamic Risk Parity Allocation natively rigorously intelligently explicitly organically for {symbol}")
    
    return weights_df

if __name__ == "__main__":
    print("=== Point 99 V5 Risk Parity ERC Smoke Test ===")
    np.random.seed(99)
    n = 100
    
    # Generate 3 assets:
    # A is extremely volatile (should get low weight)
    # B is moderately volatile
    # C is extremely low volatility (should get high weight)
    asset_A = np.random.randn(n) * 0.05
    asset_B = np.random.randn(n) * 0.02
    asset_C = np.random.randn(n) * 0.005
    
    test_df = pd.DataFrame({
        "asset_A_ret": asset_A,
        "asset_B_ret": asset_B,
        "asset_C_ret": asset_C
    }, index=pd.date_range("2021-01-01", periods=n))
    
    assets = ["asset_A_ret", "asset_B_ret", "asset_C_ret"]
    
    # Test strict parameter-free execution
    weights_out = compute_point_99_override(
        df=test_df, 
        W_t=20, 
        epsilon_t=1e-5, 
        asset_cols=assets, 
        symbol="TEST99"
    )
    
    print("\n[Sample Asset Weights (Last 5 Bars)]")
    print(weights_out.tail())
    
    sums = weights_out.sum(axis=1)
    
    # Valid checks starting after window = 20
    valid_sums = sums[20:]
    is_positive_sum_one = np.allclose(valid_sums, 1.0, atol=1e-5)
    
    print(f"\n[Validation Checks]")
    print(f"1. Strict Lookahead Insulation (t < W_t -> 0.0)? {weights_out.iloc[5].sum() == 0.0}")
    print(f"2. Asset Weights sum to 1.0 continuously logically naturally? {is_positive_sum_one}")
    
    # Validation logic specific to ERC:
    # Asset C (lowest vol) should have the highest weight mathematically.
    w_A = weights_out["asset_A_ret_rp_weight"].iloc[-1]
    w_C = weights_out["asset_C_ret_rp_weight"].iloc[-1]
    print(f"3. Inverse Risk Distribution (Low-Vol C allocated > High-Vol A)? {w_C > w_A} ({w_C:.4f} > {w_A:.4f})")
