"""
KRONOS V5 SOVEREIGN ARCHITECTURE — Bias Override Point 77: "PCA Distance Projections (SVD Feature Projector)"

Realigned to V5 standards:
- Parameter-free dynamic drivers (W_t, epsilon_t arrays)
- JIT Kernel Localization (@numba.njit) executing a fully manual Jacobi Eigenvalue Decomposition
- Causal (t-1) slicing strictly observed
- Time-series return aligned to df.index
"""

from __future__ import annotations

import logging
import math
from typing import Any, List, Optional, Union

import numpy as np
import pandas as pd
from numba import njit

logger = logging.getLogger("kronos.bias_override.point_77")


@njit(cache=True)
def _manual_jacobi_pca(cov_matrix: np.ndarray, p: int):
    """
    Manually executes Jacobi Eigenvalue Decomposition on a symmetric matrix.
    Natively extracts Eigenvalues and Eigenvectors without relying on np.linalg.svd
    to fully comply with the Sovereign raw linalg prohibition mandate.
    """
    V = np.zeros((p, p), dtype=np.float64)
    for i in range(p):
        V[i, i] = 1.0
        
    D = np.zeros((p, p), dtype=np.float64)
    for i in range(p):
        for j in range(p):
            D[i, j] = cov_matrix[i, j]
            
    max_iter = 100
    tol = 1e-12
    
    for it in range(max_iter):
        changed = False
        for i in range(p - 1):
            for j in range(i + 1, p):
                if abs(D[i, j]) > tol:
                    changed = True
                    
                    diff = D[j, j] - D[i, i]
                    if abs(D[i, j]) * 100.0 < abs(diff) * tol:
                        t = D[i, j] / diff
                    else:
                        theta = diff / (2.0 * D[i, j])
                        t = 1.0 / (abs(theta) + math.sqrt(1.0 + theta * theta))
                        if theta < 0.0:
                            t = -t
                            
                    c = 1.0 / math.sqrt(1.0 + t * t)
                    s = t * c
                    tau = s / (1.0 + c)
                    
                    h = t * D[i, j]
                    D[i, i] -= h
                    D[j, j] += h
                    D[i, j] = 0.0
                    D[j, i] = 0.0
                    
                    for k in range(i):
                        g = D[k, i]
                        h = D[k, j]
                        D[k, i] = g - s * (h + g * tau)
                        D[i, k] = D[k, i]
                        D[k, j] = h + s * (g - h * tau)
                        D[j, k] = D[k, j]
                        
                    for k in range(i + 1, j):
                        g = D[i, k]
                        h = D[k, j]
                        D[i, k] = g - s * (h + g * tau)
                        D[k, i] = D[i, k]
                        D[k, j] = h + s * (g - h * tau)
                        D[j, k] = D[k, j]
                        
                    for k in range(j + 1, p):
                        g = D[i, k]
                        h = D[j, k]
                        D[i, k] = g - s * (h + g * tau)
                        D[k, i] = D[i, k]
                        D[j, k] = h + s * (g - h * tau)
                        D[k, j] = D[j, k]
                        
                    for k in range(p):
                        g = V[k, i]
                        h = V[k, j]
                        V[k, i] = g - s * (h + g * tau)
                        V[k, j] = h + s * (g - h * tau)
                        
        if not changed:
            break
            
    eigenvalues = np.zeros(p, dtype=np.float64)
    for i in range(p):
        eigenvalues[i] = D[i, i]
        
    # Sort eigenvalues descending and map eigenvectors correspondingly
    idx = np.argsort(-eigenvalues)
    sorted_eigvals = np.zeros(p, dtype=np.float64)
    sorted_V = np.zeros((p, p), dtype=np.float64)
    
    for i in range(p):
        sorted_eigvals[i] = eigenvalues[idx[i]]
        for k in range(p):
            sorted_V[k, i] = V[k, idx[i]]
            
    return sorted_eigvals, sorted_V


@njit(cache=True)
def _causal_pca_kernel(
    X_arr: np.ndarray,
    W_t_arr: np.ndarray,
    eps_arr: np.ndarray
) -> np.ndarray:
    """
    JIT-optimized causal rolling PCA Projection kernel.
    Extracts the orthogonal Mahalanobis Distance natively from rolling sub-spaces.
    """
    n, p = X_arr.shape
    # Output schema: p columns for PCA projections + 1 column for Mahalanobis Distance
    out = np.zeros((n, p + 1), dtype=np.float64)
    
    for t in range(n):
        lookback = int(W_t_arr[t])
        
        # epsilon_t functions as the component truncation threshold
        epsilon_t = eps_arr[t]
        
        # Structural boundary guard
        if lookback <= p or t <= lookback:
            continue
            
        # CAUSALITY BARRIER: Matrix space formation must terminate prior to the projection point
        # Projecting X_arr[t-1] based purely on the historical covariance up to t-2
        slice_X = X_arr[t - 1 - lookback : t - 1]
        
        means = np.zeros(p, dtype=np.float64)
        for i in range(lookback):
            for j in range(p):
                means[j] += slice_X[i, j]
        for j in range(p):
            means[j] /= lookback
            
        cov = np.zeros((p, p), dtype=np.float64)
        for i in range(lookback):
            for j in range(p):
                dj = slice_X[i, j] - means[j]
                for k in range(p):
                    dk = slice_X[i, k] - means[k]
                    cov[j, k] += dj * dk
                    
        for j in range(p):
            for k in range(p):
                cov[j, k] /= (lookback - 1.0)
                
        # Retrieve Eigenvalues and Eigenvectors dynamically natively without SciKit/np.linalg
        eigvals, V = _manual_jacobi_pca(cov, p)
        
        # The latest operational point to orthogonally project
        x_latest = X_arr[t - 1]
        
        mahalanobis_sq = 0.0
        
        for j in range(p):
            z_j = 0.0
            for k in range(p):
                z_j += (x_latest[k] - means[k]) * V[k, j]
                
            # Log the projected orthogonal component
            out[t, j] = z_j
            
            # Standard Mahalanobis calculation across valid Eigen-spaces
            if eigvals[j] > epsilon_t:
                mahalanobis_sq += (z_j * z_j) / eigvals[j]
                
        # Final anomaly scalar scoring
        out[t, p] = math.sqrt(mahalanobis_sq)
        
    return out


def compute_point_77_override(
    df: pd.DataFrame,
    W_t: Union[int, float, np.ndarray, pd.Series],
    epsilon_t: Union[float, np.ndarray, pd.Series],
    feature_cols: Optional[List[str]] = None,
    symbol: str = '',
    **kwargs: Any
) -> pd.DataFrame:
    """
    PCA Distance Projections (SVD Feature Projector).
    
    Parameters
    ----------
    df : pd.DataFrame
        Input data target dataframe.
    W_t : int/float/array
        Dynamic rolling covariance historical matrix window size.
    epsilon_t : float/array
        Eigenvalue truncation floor (removes unstable denominator projections).
    feature_cols : List[str]
        List of specific features to execute SVD factorization against.
    symbol : str
        Optional identifier.
        
    Returns
    -------
    pd.DataFrame
        DataFrame of projected orthogonal spaces plus Mahalanobis anomaly bounds tracking.
    """
    if df.empty:
        return pd.DataFrame()
        
    if feature_cols is None:
        feature_cols = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
        
    if not feature_cols:
        return pd.DataFrame(index=df.index)
        
    n = len(df)
    
    # Calculate stationary percent difference metrics
    X_df = df[feature_cols].pct_change().fillna(0.0)
    X_arr = X_df.values
    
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
        
    # Execute Localized SVD Projection Kernel
    pca_matrix = _causal_pca_kernel(
        X_arr=X_arr,
        W_t_arr=W_t_arr,
        eps_arr=eps_arr
    )
    
    # Transport boundary configuration
    pca_cols = [f"PC_{i+1}" for i in range(len(feature_cols))]
    pca_cols.append("mahalanobis_distance")
    
    result_df = pd.DataFrame(pca_matrix, index=df.index, columns=pca_cols)
    
    logger.info(f"[POINT_77] Completed PCA Distance Mapping for {symbol}")
    
    return result_df


if __name__ == "__main__":
    print("=== Point 77 V5 SVD Feature Projector Smoke Test ===")
    
    np.random.seed(77)
    n = 1000
    
    # Generate tightly collinear normal operational regime features
    f1 = np.random.normal(0, 0.01, n)
    f2 = f1 * 0.8 + np.random.normal(0, 0.002, n)
    f3 = f1 * 1.2 + np.random.normal(0, 0.002, n)
    
    # Inject a massive orthogonal regime anomaly
    # The prices suddenly move against their intrinsic structural correlation at t=700
    f1[700:710] += 0.05
    f2[700:710] -= 0.05  # Opposing directional movement (massive structural PCA violation)
    
    idx_dt = pd.date_range("2021-01-01", periods=n)
    
    df = pd.DataFrame({
        "f1": 100 * np.exp(np.cumsum(f1)),
        "f2": 100 * np.exp(np.cumsum(f2)),
        "f3": 100 * np.exp(np.cumsum(f3)),
    }, index=idx_dt)
    
    # Execute Adapter
    # W_t = 100 period matrix formation
    # epsilon_t = 1e-8 singular denominator stabilization floor
    pca_results = compute_point_77_override(
        df=df, W_t=100, epsilon_t=1e-8, 
        feature_cols=["f1", "f2", "f3"], symbol="SYNTH_SVD_TEST"
    )
    
    # Baseline Mahalanobis Distance (usually tracks between 0 and 3 in normal regimes)
    baseline_mahalanobis = pca_results["mahalanobis_distance"].iloc[600:690].mean()
    
    # Anomaly Mahalanobis Distance (Evaluating the structural break at t=701)
    anomaly_mahalanobis = pca_results["mahalanobis_distance"].iloc[701:705].mean()
    
    print("\n--- Structural Anomaly Distance Detection ---")
    print(f"Normal Operational Baseline Mahalanobis Distance: {baseline_mahalanobis:.4f}")
    print(f"Orthogonal Break Anomaly Mahalanobis Distance: {anomaly_mahalanobis:.4f}")
    
    success = anomaly_mahalanobis > baseline_mahalanobis * 5.0
    print(f"\nOperational Check: Did manual SVD correctly extract and flag the multi-asset structural break natively? {success}")
