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
from kronos.quant_spec.override_config_cache import get_cached_point_config_with_engine_fallback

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
    W_t: np.ndarray,
    epsilon_t: np.ndarray,
    symbol: str = '',
    **kwargs: Any
) -> pd.DataFrame:
    engine = kwargs.get("engine")
    cfg = get_cached_point_config_with_engine_fallback("point_75", engine)
    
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
        eps_arr = np.full(n, eps_arr[0] if len(eps_arr) > 0 else cfg.get("default_epsilon", 1e-5), dtype=np.float64)

    try:
        X_df = df[feature_cols].copy()
        X_df = X_df.pct_change().fillna(0.0)
        X_arr = X_df.values
        
        X_arr = np.ascontiguousarray(X_arr, dtype=np.float64)
        W_t_arr = np.ascontiguousarray(w_arr, dtype=np.float64)
        eps_arr = np.ascontiguousarray(eps_arr, dtype=np.float64)
        
        vif_matrix = _causal_vif_kernel(
            X_arr=X_arr,
            W_t_arr=W_t_arr,
            eps_arr=eps_arr
        )
        
        vif_cols = [f"{col}_vif" for col in feature_cols]
        result_df = pd.DataFrame(vif_matrix, index=df.index, columns=vif_cols)

        diagnostics = {"status": "applied"}
        diagnostics.update({
            "W_t_tail": float(w_arr[-1]) if len(w_arr) > 0 else None,
            "epsilon_t_tail": float(eps_arr[-1]) if len(eps_arr) > 0 else None,
            "input_target": f"{len(feature_cols)}_features",
            "config_snapshot": dict(cfg)
        })

        if engine is not None:
            engine_res = engine.apply_override(
                point_id="75",
                raw_value=pd.Series(df[feature_cols[0]] if feature_cols else df.iloc[:, 0], index=df.index, name="raw_value"),
                override_value=result_df,
                df=df,
                symbol=symbol,
                diagnostics=diagnostics
            )
            return pd.DataFrame(engine_res, index=df.index, columns=vif_cols)
            
        return result_df

    except Exception as e:
        logger.error(f"[POINT_75] Override failed: {e}")
        vif_cols = [f"{col}_vif" for col in feature_cols]
        fallback_res = pd.DataFrame(0.0, index=df.index, columns=vif_cols)
        if engine is not None:
            engine.apply_override(
                point_id="75",
                raw_value=pd.Series(df[feature_cols[0]] if feature_cols else df.iloc[:, 0], index=df.index, name="raw_value"),
                override_value=fallback_res,
                df=df,
                symbol=symbol,
                error=str(e)
            )
        return fallback_res


if __name__ == "__main__":
    print("=== Point 75 V5 VIF Filter Engine Smoke Test ===")
    
    np.random.seed(75)
    n = kwargs.get('n', cfg.get('n', 1000))
    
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
    print(f"F1 (Collinear Target) VIF: {target[kwargs.get('f1_vif_col', cfg.get('f1_vif_col', 'f1_vif'))]:.4f}")
    print(f"F2 (Independent Feature) VIF: {target[kwargs.get('f2_vif_col', cfg.get('f2_vif_col', 'f2_vif'))]:.4f}")
    print(f"F3 (Collinear Shadow) VIF: {target[kwargs.get('f3_vif_col', cfg.get('f3_vif_col', 'f3_vif'))]:.4f}")
    
    # True multi-collinear targets exceed VIF scores of 10.0+
    # Independent vectors typically hover close to ~1.0
    success = (target[kwargs.get('f1_vif_col', cfg.get('f1_vif_col', 'f1_vif'))] > 10.0) and (target[kwargs.get('f3_vif_col', cfg.get('f3_vif_col', 'f3_vif'))] > 10.0) and (target[kwargs.get('f2_vif_col', cfg.get('f2_vif_col', 'f2_vif'))] < 3.0)
    print(f"\nOperational Check: Did VIF accurately separate collinear structural bloat from independence? {success}")
