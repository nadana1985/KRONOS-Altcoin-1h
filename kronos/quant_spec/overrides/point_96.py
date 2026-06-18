"""
KRONOS V5 SOVEREIGN ARCHITECTURE — Bias Override Point 96: "Dynamic Minimum Variance Asset Allocation Sizing"
"""

from __future__ import annotations

import logging
from typing import Any, Union, Optional, List

import numpy as np
import pandas as pd
from numba import njit
from kronos.quant_spec.override_config_cache import get_cached_point_config_with_engine_fallback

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
    W_t: np.ndarray,
    epsilon_t: np.ndarray,
    symbol: str = '',
    **kwargs: Any
) -> pd.DataFrame:
    engine = kwargs.get("engine")
    cfg = get_cached_point_config_with_engine_fallback("point_96", engine)
    
    asset_cols = kwargs.get("asset_cols", None)

    if df is None or df.empty:
        return pd.DataFrame(index=df.index if df is not None else [])
        
    if asset_cols is None:
        asset_cols = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
        
    if not asset_cols:
        return pd.DataFrame(index=df.index)
        
    for col in asset_cols:
        if col not in df.columns:
            return pd.DataFrame(index=df.index)

    n = len(df)

    _W = np.asarray(W_t, dtype=np.float64)
    if _W.ndim == 0 or len(_W) == 1:
        w_arr = np.full(n, float(_W.item() if _W.ndim == 0 else _W[0]))
    elif len(_W) != n:
        w_arr = np.full(n, float(_W[-1]) if len(_W) > 0 else float(cfg.get("default_lookback", 20.0)))
    else:
        w_arr = _W

    _eps = np.asarray(epsilon_t, dtype=np.float64)
    if _eps.ndim == 0 or len(_eps) == 1:
        eps_arr = np.full(n, float(_eps.item() if _eps.ndim == 0 else _eps[0]))
    elif len(_eps) != n:
        eps_arr = np.full(n, float(_eps[-1]) if len(_eps) > 0 else float(cfg.get("default_epsilon", 1e-4)))
    else:
        eps_arr = _eps

    try:
        returns_matrix = df[asset_cols].fillna(0.0).values
        
        returns_matrix = np.ascontiguousarray(returns_matrix, dtype=np.float64)
        W_t_arr = np.ascontiguousarray(w_arr, dtype=np.float64)
        eps_arr = np.ascontiguousarray(eps_arr, dtype=np.float64)
        
        weights_matrix = _compute_min_var_kernel(returns_matrix, W_t_arr, eps_arr)
        
        weight_cols = [f"{col}_weight" for col in asset_cols]
        result_df = pd.DataFrame(weights_matrix, index=df.index, columns=weight_cols)

        diagnostics = {"status": "applied"}
        diagnostics.update({
            "W_t_tail": float(w_arr[-1]) if n > 0 else None,
            "epsilon_t_tail": float(eps_arr[-1]) if n > 0 else None,
            "input_target": f"MinVar_{len(asset_cols)}_assets",
            "config_snapshot": dict(cfg)
        })

        if engine is not None:
            engine_res = engine.apply_override(
                point_id="96",
                raw_value=pd.Series(df[asset_cols[0]] if asset_cols else df.iloc[:, 0], index=df.index, name="raw_value"),
                override_value=result_df,
                df=df,
                symbol=symbol,
                diagnostics=diagnostics
            )
            return pd.DataFrame(engine_res, index=df.index, columns=weight_cols)
            
        return result_df

    except Exception as e:
        logger.error(f"[POINT_96] Override failed: {e}")
        weight_cols = [f"{col}_weight" for col in asset_cols]
        fallback_res = pd.DataFrame(1.0 / len(asset_cols), index=df.index, columns=weight_cols)
        if engine is not None:
            engine.apply_override(
                point_id="96",
                raw_value=pd.Series(df[asset_cols[0]] if asset_cols else df.iloc[:, 0], index=df.index, name="raw_value"),
                override_value=fallback_res,
                df=df,
                symbol=symbol,
                error=str(e)
            )
        return fallback_res

if __name__ == "__main__":
    print("=== Point 96 V5 Min-Var Allocation Smoke Test ===")
    np.random.seed(96)
    n = kwargs.get('n', cfg.get('n', 100))
    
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
        W_t=np.full(n, 20.0), 
        epsilon_t=np.full(n, 1e-4), 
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
