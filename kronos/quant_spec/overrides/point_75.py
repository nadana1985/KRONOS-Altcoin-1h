"""
KRONOS V5 SOVEREIGN ARCHITECTURE — Bias Override Point 75: "Variance Inflation Factor (VIF)"

Realigned to V5 standards:
- Parameter-free dynamic drivers (W_t, epsilon_t arrays)
- JIT Kernel Localization (@numba.njit) for multi-feature correlation matrix inversion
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

logger = logging.getLogger("kronos.bias_override.point_75")


@njit(cache=True)
def _causal_vif_kernel(
    X_arr: np.ndarray,
    W_t_arr: np.ndarray,
    eps_arr: np.ndarray
) -> np.ndarray:
    """
    JIT-optimized causal rolling Variance Inflation Factor (VIF) kernel.
    Calculates the exact linear algebraic cross-correlation inversion to extract VIF coefficients.
    """
    n, p = X_arr.shape
    out = np.zeros((n, p), dtype=np.float64)
    
    for t in range(n):
        lookback = int(W_t_arr[t])
        epsilon_t = eps_arr[t]
        
        # Structural Boundary: Inverse mapping mathematically requires observations > features
        if lookback <= p or t < lookback:
            continue
            
        # Causality barrier: historical slice strictly bounded up to t-1
        slice_X = X_arr[t - lookback : t]
        
        # 1. Feature Means
        means = np.zeros(p, dtype=np.float64)
        for i in range(lookback):
            for j in range(p):
                means[j] += slice_X[i, j]
        for j in range(p):
            means[j] /= lookback
            
        # 2. Feature Standard Deviations and Centering
        stds = np.zeros(p, dtype=np.float64)
        centered = np.zeros((lookback, p), dtype=np.float64)
        
        for i in range(lookback):
            for j in range(p):
                diff = slice_X[i, j] - means[j]
                centered[i, j] = diff
                stds[j] += diff * diff
                
        # Variance zero-lock check
        valid = True
        for j in range(p):
            if stds[j] < 1e-12:
                valid = False
            else:
                stds[j] = math.sqrt(stds[j] / (lookback - 1.0))
                
        if not valid:
            continue
            
        # 3. Covariance to Correlation Matrix Transformation
        corr_matrix = np.zeros((p, p), dtype=np.float64)
        for i in range(lookback):
            for j in range(p):
                for k in range(p):
                    # Cross-Product of standardized scores
                    val_j = centered[i, j] / stds[j]
                    val_k = centered[i, k] / stds[k]
                    corr_matrix[j, k] += (val_j * val_k)
                    
        for j in range(p):
            for k in range(p):
                corr_matrix[j, k] /= (lookback - 1.0)
                
        # 4. Matrix Ridge Regularization (epsilon_t stabilization floor)
        # Guarantees Numba native LinAlg matrix inversion safety against singularity
        for j in range(p):
            corr_matrix[j, j] += epsilon_t
            
        # 5. Execute Exact Matrix Inversion
        inv_matrix = np.linalg.inv(corr_matrix)
        
        # 6. Extract VIF Vectors (Diagonal map = 1 / (1 - R^2_j))
        for j in range(p):
            out[t, j] = inv_matrix[j, j]
            
    return out


def compute_point_75_override(
    df: pd.DataFrame,
    W_t: Union[int, float, np.ndarray, pd.Series],
    epsilon_t: Union[float, np.ndarray, pd.Series],
    feature_cols: Optional[List[str]] = None,
    symbol: str = '',
    **kwargs: Any
) -> pd.DataFrame:
    """
    Variance Inflation Factor (VIF) Multi-Feature Filtering Engine.
    
    Parameters
    ----------
    df : pd.DataFrame
        Input data containing the specific target feature matrices.
    W_t : int/float/array
        Dynamic rolling regression correlation window size.
    epsilon_t : float/array
        Matrix inverse regularization stabilization ridge floor.
    feature_cols : List[str]
        List of specific features to run collinearity checks across.
    symbol : str
        Optional identifier.
        
    Returns
    -------
    pd.DataFrame
        DataFrame of tracking VIF coefficients cleanly matching feature headers, mapped to df.index.
    """
    if df.empty:
        return pd.DataFrame()
        
    if feature_cols is None:
        # Fallback dynamically maps all strictly numeric floats if columns are unspecified
        feature_cols = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
        
    # Isolate matrix array block safely
    X_df = df[feature_cols].copy()
    
    # Calculate explicit returns for stationary evaluation
    X_df = X_df.pct_change().fillna(0.0)
    X_arr = X_df.values
    
    n = len(df)
    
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
        
    # Execute Multicollinearity JIT Kernel
    vif_matrix = _causal_vif_kernel(
        X_arr=X_arr,
        W_t_arr=W_t_arr,
        eps_arr=eps_arr
    )
    
    # Transport boundary
    vif_cols = [f"{col}_vif" for col in feature_cols]
    result_df = pd.DataFrame(vif_matrix, index=df.index, columns=vif_cols)
    
    logger.info(f"[POINT_75] Completed VIF Multi-Feature tracking for {symbol}")
    
    return result_df


if __name__ == "__main__":
    print("=== Point 75 V5 VIF Filter Engine Smoke Test ===")
    
    np.random.seed(75)
    n = 1000
    
    # Generate Independent Features
    feature_1 = np.random.normal(0, 0.01, n)
    feature_2 = np.random.normal(0, 0.01, n)
    
    # Generate Highly Collinear Feature (feature_3 perfectly shadows feature_1 + noise)
    feature_3 = feature_1 + np.random.normal(0, 0.0005, n)
    
    idx_dt = pd.date_range("2021-01-01", periods=n)
    
    # Recreate artificial stationary series
    df = pd.DataFrame({
        "f1": 100 * np.exp(np.cumsum(feature_1)),
        "f2": 100 * np.exp(np.cumsum(feature_2)),
        "f3": 100 * np.exp(np.cumsum(feature_3)),
    }, index=idx_dt)
    
    # Execute Adapter
    # W_t = 100 rolling matrix window
    # epsilon_t = 1e-5 matrix ridge stabilizer to strictly cap perfect singularity crashing
    vif_results = compute_point_75_override(
        df=df, W_t=100, epsilon_t=1e-5, 
        feature_cols=["f1", "f2", "f3"], symbol="SYNTH_FEATURES"
    )
    
    # Evaluation target at entrenched iteration (e.g. t=900)
    target = vif_results.iloc[900]
    
    print("\n--- VIF Coefficient Matrix Check ---")
    print(f"F1 (Collinear Target) VIF: {target['f1_vif']:.4f}")
    print(f"F2 (Independent Feature) VIF: {target['f2_vif']:.4f}")
    print(f"F3 (Collinear Shadow) VIF: {target['f3_vif']:.4f}")
    
    # True multi-collinear targets exceed VIF scores of 10.0+
    # Independent vectors typically hover close to ~1.0
    success = (target["f1_vif"] > 10.0) and (target["f3_vif"] > 10.0) and (target["f2_vif"] < 3.0)
    print(f"\nOperational Check: Did VIF accurately separate collinear structural bloat from independence? {success}")
