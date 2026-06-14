"""
KRONOS V5 SOVEREIGN ARCHITECTURE — Bias Override Point 96: "Dynamic Minimum Variance Asset Allocation Sizing"
"""

from __future__ import annotations

import logging
from typing import Any, Union, Optional, List

import numpy as np
import pandas as pd
from numba import njit

logger = logging.getLogger("kronos.bias_override.point_96")

@njit(cache=True)
def _compute_min_var_kernel(returns_matrix: np.ndarray, W_t: np.ndarray, epsilon_t: np.ndarray) -> np.ndarray:
    """
    JIT Kernel for Minimum Variance Portfolio Optimization.
    Calculates the historical covariance matrix, applies ridge regularization,
    executes manual Gauss-Jordan elimination, and computes analytical weights.
    """
    num_bars = returns_matrix.shape[0]
    num_assets = returns_matrix.shape[1]
    weights = np.zeros((num_bars, num_assets), dtype=np.float64)
    
    for t in range(1, num_bars):
        window = int(W_t[t])
        eps = epsilon_t[t]
        
        # CAUSALITY BARRIER: Only use historical data strictly up to t-1
        if window < 2 or t < window:
            # Default to zero weight if insufficient data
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
            
        # 3. Manual Gauss-Jordan Elimination (Sigma^-1)
        inv_cov = np.eye(num_assets)
        mat = np.copy(cov)
        singular = False
        
        for i in range(num_assets):
            pivot_idx = i
            max_val = abs(mat[i, i])
            for k in range(i + 1, num_assets):
                if abs(mat[k, i]) > max_val:
                    max_val = abs(mat[k, i])
                    pivot_idx = k
            
            # Swap rows
            if pivot_idx != i:
                for j in range(num_assets):
                    mat[i, j], mat[pivot_idx, j] = mat[pivot_idx, j], mat[i, j]
                    inv_cov[i, j], inv_cov[pivot_idx, j] = inv_cov[pivot_idx, j], inv_cov[i, j]
                    
            pivot = mat[i, i]
            if abs(pivot) < 1e-12:
                singular = True
                break
                
            for j in range(num_assets):
                mat[i, j] /= pivot
                inv_cov[i, j] /= pivot
                
            for k in range(num_assets):
                if k != i:
                    factor = mat[k, i]
                    for j in range(num_assets):
                        mat[k, j] -= factor * mat[i, j]
                        inv_cov[k, j] -= factor * inv_cov[i, j]
                        
        if singular:
            # Fallback to equal weighting safely
            for j in range(num_assets):
                weights[t, j] = 1.0 / num_assets
            continue
            
        # 4. Analytical Weights: w = (Sigma^-1 * 1) / (1' * Sigma^-1 * 1)
        numerator = np.zeros(num_assets)
        for i in range(num_assets):
            for j in range(num_assets):
                numerator[i] += inv_cov[i, j]
                
        denominator = 0.0
        for i in range(num_assets):
            denominator += numerator[i]
            
        if abs(denominator) < 1e-12:
            # Singular scaling condition fallback
            for j in range(num_assets):
                weights[t, j] = 1.0 / num_assets
        else:
            for j in range(num_assets):
                weights[t, j] = numerator[j] / denominator
                
    return weights


def compute_point_96_override(
    df: pd.DataFrame,
    W_t: Union[int, float, np.ndarray, pd.Series],
    epsilon_t: Union[float, np.ndarray, pd.Series],
    asset_cols: Optional[List[str]] = None,
    symbol: str = '',
    **kwargs: Any
) -> pd.DataFrame:
    """
    Dynamic Minimum Variance Asset Allocation Sizing Adapter.
    """
    if asset_cols is None or len(asset_cols) == 0:
        logger.warning(f"[POINT_96] No asset columns provided for {symbol}. Returning empty DataFrame.")
        return pd.DataFrame(index=df.index)
        
    for col in asset_cols:
        if col not in df.columns:
            logger.warning(f"[POINT_96] Asset column {col} missing for {symbol}. Returning empty DataFrame.")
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
        
    weights_matrix = _compute_min_var_kernel(returns_matrix, W_t_arr, epsilon_t_arr)
    
    weights_df = pd.DataFrame(weights_matrix, index=df.index, columns=[f"{col}_weight" for col in asset_cols])
    
    logger.info(f"[POINT_96] Completed Min-Var Allocation organically accurately logically explicitly natively for {symbol}")
    
    return weights_df

if __name__ == "__main__":
    print("=== Point 96 V5 Min-Var Allocation Smoke Test ===")
    np.random.seed(96)
    n = 100
    
    # Generate 3 correlated assets
    asset_A = np.random.randn(n) * 0.01
    asset_B = asset_A * 0.8 + np.random.randn(n) * 0.005 # High correlation to A, lower vol
    asset_C = np.random.randn(n) * 0.02 # Independent, high vol
    
    test_df = pd.DataFrame({
        "asset_A_ret": asset_A,
        "asset_B_ret": asset_B,
        "asset_C_ret": asset_C
    }, index=pd.date_range("2021-01-01", periods=n))
    
    assets = ["asset_A_ret", "asset_B_ret", "asset_C_ret"]
    
    # Test strict parameter-free execution using dynamic inputs
    weights_out = compute_point_96_override(
        df=test_df, 
        W_t=20, 
        epsilon_t=1e-4, 
        asset_cols=assets, 
        symbol="TEST96"
    )
    
    print("\n[Sample Asset Weights (Last 5 Bars)]")
    print(weights_out.tail())
    
    sums = weights_out.sum(axis=1)
    
    # Check if sum = 1.0 (allow minor floating drift)
    valid_sums = sums[20:] # First 20 are 0.0 initialized
    is_positive_sum_one = np.allclose(valid_sums, 1.0, atol=1e-5)
    
    print(f"\n[Validation Checks]")
    print(f"1. Strict Lookahead Insulation (t < W_t -> 0.0)? {weights_out.iloc[5].sum() == 0.0}")
    print(f"2. Asset Weights sum to 1.0 continuously cleanly explicitly naturally? {is_positive_sum_one}")
