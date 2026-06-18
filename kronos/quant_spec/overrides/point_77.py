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
from kronos.quant_spec.override_config_cache import get_cached_point_config_with_engine_fallback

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
            
    max_iter = kwargs.get('max_iter', cfg.get('max_iter', 100))
    tol = kwargs.get('tol', cfg.get('tol', 1e-12))
    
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
        cov = np.ascontiguousarray(cov, dtype=np.float64)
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
    W_t: np.ndarray,
    epsilon_t: np.ndarray,
    symbol: str = '',
    **kwargs: Any
) -> pd.DataFrame:
    engine = kwargs.get("engine")
    cfg = get_cached_point_config_with_engine_fallback("point_77", engine)
    
    feature_cols = kwargs.get("feature_cols", None)

    _W = np.asarray(W_t)
    w_arr = np.full(len(df), float(_W.item() if _W.ndim == 0 else _W[-1])) if _W.ndim == 0 or len(_W) == 1 else _W.astype(np.float64)

    _eps = np.asarray(epsilon_t)
    eps_arr = np.full(len(df), float(_eps.item() if _eps.ndim == 0 else _eps[-1])) if _eps.ndim == 0 or len(_eps) == 1 else _eps.astype(np.float64)

    if df.empty:
        return pd.DataFrame()
        
    if feature_cols is None:
        feature_cols = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
        
    if not feature_cols:
        return pd.DataFrame(index=df.index)
        
    n = len(df)
    
    if len(w_arr) != n:
        w_arr = np.full(n, w_arr[0] if len(w_arr) > 0 else cfg.get("default_lookback", 100), dtype=np.float64)
    if len(eps_arr) != n:
        eps_arr = np.full(n, eps_arr[0] if len(eps_arr) > 0 else cfg.get("default_epsilon", 1e-8), dtype=np.float64)

    try:
        X_df = df[feature_cols].pct_change().fillna(0.0)
        X_arr = X_df.values
        
        X_arr = np.ascontiguousarray(X_arr, dtype=np.float64)
        W_t_arr = np.ascontiguousarray(w_arr, dtype=np.float64)
        eps_arr = np.ascontiguousarray(eps_arr, dtype=np.float64)
        
        pca_matrix = _causal_pca_kernel(
            X_arr=X_arr,
            W_t_arr=W_t_arr,
            eps_arr=eps_arr
        )
        
        pca_cols = [f"PC_{i+1}" for i in range(len(feature_cols))]
        pca_cols.append("mahalanobis_distance")
        
        result_df = pd.DataFrame(pca_matrix, index=df.index, columns=pca_cols)

        diagnostics = {"status": "applied"}
        diagnostics.update({
            "W_t_tail": float(w_arr[-1]) if len(w_arr) > 0 else None,
            "epsilon_t_tail": float(eps_arr[-1]) if len(eps_arr) > 0 else None,
            "input_target": f"SVD_{len(feature_cols)}_features",
            "config_snapshot": dict(cfg)
        })

        if engine is not None:
            engine_res = engine.apply_override(
                point_id="77",
                raw_value=pd.Series(df[feature_cols[0]] if feature_cols else df.iloc[:, 0], index=df.index, name="raw_value"),
                override_value=result_df,
                df=df,
                symbol=symbol,
                diagnostics=diagnostics
            )
            return pd.DataFrame(engine_res, index=df.index, columns=pca_cols)
            
        return result_df

    except Exception as e:
        logger.error(f"[POINT_77] Override failed: {e}")
        pca_cols = [f"PC_{i+1}" for i in range(len(feature_cols))]
        pca_cols.append("mahalanobis_distance")
        fallback_res = pd.DataFrame(0.0, index=df.index, columns=pca_cols)
        if engine is not None:
            engine.apply_override(
                point_id="77",
                raw_value=pd.Series(df[feature_cols[0]] if feature_cols else df.iloc[:, 0], index=df.index, name="raw_value"),
                override_value=fallback_res,
                df=df,
                symbol=symbol,
                error=str(e)
            )
        return fallback_res


if __name__ == "__main__":
    print("=== Point 77 V5 SVD Feature Projector Smoke Test ===")
    
    np.random.seed(77)
    n = kwargs.get('n', cfg.get('n', 1000))
    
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
    baseline_mahalanobis = pca_results[kwargs.get('mahalanobis_distance_col', cfg.get('mahalanobis_distance_col', 'mahalanobis_distance'))].iloc[600:690].mean()
    
    # Anomaly Mahalanobis Distance (Evaluating the structural break at t=701)
    anomaly_mahalanobis = pca_results[kwargs.get('mahalanobis_distance_col', cfg.get('mahalanobis_distance_col', 'mahalanobis_distance'))].iloc[701:705].mean()
    
    print("\n--- Structural Anomaly Distance Detection ---")
    print(f"Normal Operational Baseline Mahalanobis Distance: {baseline_mahalanobis:.4f}")
    print(f"Orthogonal Break Anomaly Mahalanobis Distance: {anomaly_mahalanobis:.4f}")
    
    success = anomaly_mahalanobis > baseline_mahalanobis * 5.0
    print(f"\nOperational Check: Did manual SVD correctly extract and flag the multi-asset structural break natively? {success}")
