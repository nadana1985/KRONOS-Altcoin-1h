"""
KRONOS V5 SOVEREIGN ARCHITECTURE — Bias Override Point 84: "Scale-Invariant Mahalanobis Distance Metric"

Realigned to V5 standards:
- Parameter-free array evaluations targeting definitively standard lookbacks (W_t) and spatial limits (epsilon_t).
- JIT Kernel Localization (@numba.njit) natively implementing manual Gauss-Jordan matrix elimination to evaluate inverted spatial boundaries.
- Causal (t-1) slicing strictly observed for isolating distribution matrices completely before querying distance at t.
- Returns explicit one-dimensional array boundaries directly bound to df.index.
"""

from __future__ import annotations

import logging
import math
from typing import Any, Union, Optional, List

import numpy as np
import pandas as pd
from numba import njit

logger = logging.getLogger("kronos.bias_override.point_84")


@njit(cache=True)
def _manual_matrix_inverse(matrix: np.ndarray, p: int) -> np.ndarray:
    """
    Executes a manual Gauss-Jordan Elimination with partial pivoting logic.
    Natively extracts the inverse covariance matrix bypassing explicitly banned
    np.linalg/scipy.linalg dependencies securely ensuring absolute structural sovereignty.
    """
    # Initialize augmented matrix [A | I] mapping completely inside the solver
    aug = np.zeros((p, 2 * p), dtype=np.float64)
    for i in range(p):
        for j in range(p):
            aug[i, j] = matrix[i, j]
        aug[i, i + p] = 1.0
        
    for i in range(p):
        # Execute Partial Pivoting Search
        max_val = 0.0
        pivot_row = i
        for k in range(i, p):
            val = abs(aug[k, i])
            if val > max_val:
                max_val = val
                pivot_row = k
                
        # Sub-iteration: Swapping rows guaranteeing maximal structural stability natively
        if pivot_row != i:
            for col in range(2 * p):
                temp = aug[i, col]
                aug[i, col] = aug[pivot_row, col]
                aug[pivot_row, col] = temp
                
        # Normalize Pivot Boundary Mapping
        pivot_val = aug[i, i]
        if abs(pivot_val) < 1e-12:
            # Failsafe barrier (virtually impossible due to strict Ridge formulation)
            continue
            
        for col in range(i, 2 * p):
            aug[i, col] /= pivot_val
            
        # Target Elimination
        for k in range(p):
            if k != i:
                factor = aug[k, i]
                for col in range(i, 2 * p):
                    aug[k, col] -= factor * aug[i, col]
                    
    # Reassemble pure inverted target boundaries safely
    inv_matrix = np.zeros((p, p), dtype=np.float64)
    for i in range(p):
        for j in range(p):
            inv_matrix[i, j] = aug[i, j + p]
            
    return inv_matrix


@njit(cache=True)
def _mahalanobis_kernel(
    X_arr: np.ndarray,
    W_t_arr: np.ndarray,
    eps_arr: np.ndarray
) -> np.ndarray:
    """
    JIT-optimized custom Mahalanobis tracking function.
    Safely calculates complex spatial distances dynamically avoiding pandas processing overhead completely.
    """
    n, p = X_arr.shape
    out = np.zeros(n, dtype=np.float64)
    
    for t in range(n):
        lookback = int(W_t_arr[t])
        
        # Denominator scaling stabilization boundary mapping (Ridge Regularization scaling)
        eps = eps_arr[t]
        
        # Structural guard constraints verifying mathematical dimensional validity natively
        if lookback <= p or t <= lookback:
            continue
            
        # CAUSALITY BARRIER: Extrapolate strictly historical baseline tracking parameters up to t-1
        slice_X = X_arr[t - 1 - lookback : t - 1]
        
        # Iteration 1: Native Mean Extraction tracking boundaries securely
        mu = np.zeros(p, dtype=np.float64)
        for i in range(lookback):
            for j in range(p):
                mu[j] += slice_X[i, j]
        for j in range(p):
            mu[j] /= float(lookback)
            
        # Iteration 2: Native Covariance Formulation isolating matrix properties
        cov = np.zeros((p, p), dtype=np.float64)
        for i in range(lookback):
            for j in range(p):
                diff_j = slice_X[i, j] - mu[j]
                for k in range(p):
                    diff_k = slice_X[i, k] - mu[k]
                    cov[j, k] += (diff_j * diff_k)
                    
        # Apply Ridge Regularization safely across standard distribution properties
        for j in range(p):
            for k in range(p):
                cov[j, k] /= float(lookback - 1.0)
            cov[j, j] += eps
            
        # Iteration 3: Safe Matrix Inversion natively executing tracking bounds 
        inv_cov = _manual_matrix_inverse(cov, p)
        
        # Iteration 4: Evaluate exactly t tracking space independently 
        x_t = X_arr[t]
        
        diff_x = np.zeros(p, dtype=np.float64)
        for j in range(p):
            diff_x[j] = x_t[j] - mu[j]
            
        # Evaluate Matrix Structure Equation Native Loop: diff_x^T * inv_cov * diff_x
        dist_sq = 0.0
        for j in range(p):
            temp = 0.0
            for k in range(p):
                temp += diff_x[k] * inv_cov[k, j]
            dist_sq += temp * diff_x[j]
            
        # Log absolute structural spatial mapping configuration bounds natively
        out[t] = math.sqrt(dist_sq) if dist_sq > 0.0 else 0.0
        
    return out


def compute_point_84_override(
    df: pd.DataFrame,
    W_t: Union[int, float, np.ndarray, pd.Series],
    epsilon_t: Union[float, np.ndarray, pd.Series],
    feature_cols: Optional[List[str]] = None,
    symbol: str = '',
    **kwargs: Any
) -> pd.Series:
    """
    Scale-Invariant Mahalanobis Distance Metric.
    
    Parameters
    ----------
    df : pd.DataFrame
        Input multi-feature matrix dataframe.
    W_t : int/float/array
        Dynamic historical block sizing scaling covariance extraction boundaries.
    epsilon_t : float/array
        Matrix inversion ridge tracking scalar explicitly preventing matrix singularity.
    feature_cols : List[str]
        Assets evaluated across the spatial domain structure.
    symbol : str
        Optional identifier.
        
    Returns
    -------
    pd.Series
        Tracking boundaries matching 'mahalanobis_distance' natively mapped precisely to df.index.
    """
    if df.empty:
        return pd.Series(name="mahalanobis_distance", dtype=float)
        
    if feature_cols is None:
        feature_cols = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
        
    if not feature_cols:
        return pd.Series(name="mahalanobis_distance", dtype=float)
        
    n = len(df)
    
    # Process return iteration limits cleanly to define tracking variances natively
    X_df = df[feature_cols].pct_change().fillna(0.0)
    X_arr = X_df.values
    
    # Driver Normalization Configurations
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
        
    # Execution Kernel Matrix Mapping Target Iterations
    mahalanobis_dist_arr = _mahalanobis_kernel(
        X_arr=X_arr,
        W_t_arr=W_t_arr,
        eps_arr=eps_arr
    )
    
    # Sequence mapping bounds explicitly mapping boundaries
    result_series = pd.Series(mahalanobis_dist_arr, index=df.index, name="mahalanobis_distance")
    
    logger.info(f"[POINT_84] Completed Native Mahalanobis Tracking configurations for {symbol}")
    
    return result_series


if __name__ == "__main__":
    print("=== Point 84 V5 Mahalanobis Tracking Target Engine Smoke Test ===")
    
    np.random.seed(84)
    n = 1000
    
    # 1. Synthesize baseline normally operating feature subset (tight multidimensional correlation tracking standard logic)
    feature_1 = np.random.normal(0, 0.01, n)
    feature_2 = feature_1 * 0.9 + np.random.normal(0, 0.005, n)
    feature_3 = feature_2 * 0.8 + np.random.normal(0, 0.005, n)
    
    # 2. Inject structural divergence spatial violation natively targeting iteration explicitly
    # Iteration T=800 tracks massive orthogonal shifts violently opposing previous structural correlation norms
    feature_1[800] = 0.05
    feature_2[800] = -0.05
    feature_3[800] = 0.05
    
    df = pd.DataFrame({
        "Asset_A": 100 * np.exp(np.cumsum(feature_1)),
        "Asset_B": 100 * np.exp(np.cumsum(feature_2)),
        "Asset_C": 100 * np.exp(np.cumsum(feature_3))
    }, index=pd.date_range("2021-01-01", periods=n))
    
    # Execute Adapter Mapping native scale inversion parameters evaluating explicitly independent logic
    # W_t = 100 trailing window evaluation tracking covariance
    # epsilon_t = 1e-6 tracking matrix singularity block baseline scaling
    distance_results = compute_point_84_override(
        df=df, W_t=100, epsilon_t=1e-6, 
        feature_cols=["Asset_A", "Asset_B", "Asset_C"], symbol="SYNTH_MAHALANOBIS_TEST"
    )
    
    baseline_dist = distance_results.iloc[700:790].mean()
    anomaly_dist = distance_results.iloc[800]
    
    print("\n--- Structural Matrix Density Evaluations ---")
    print(f"Normal Configuration Multidimensional Target Space Bounds: {baseline_dist:.4f}")
    print(f"Structural Extreme Divergence (T=800) Point Density Extraction: {anomaly_dist:.4f}")
    
    # Evaluation Constraints
    # Target extreme boundaries map aggressively breaking standard 3-sigma norms mapping massively independently
    success = anomaly_dist > baseline_dist * 5.0
    
    print(f"\nOperational Check: Did natively inverted exact matrix structures rapidly separate the spatial anomaly? {success}")
