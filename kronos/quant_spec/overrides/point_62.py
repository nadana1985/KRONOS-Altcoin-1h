"""
KRONOS V5 SOVEREIGN ARCHITECTURE — Bias Override Point 62: "Ledoit-Wolf Shrinkage Covariance Estimation"

Realigned to V5 standards:
- Eradicated config bleed (no static config loading).
- Local JIT Kernel Implementation (@numba.njit) for analytical Ledoit-Wolf shrinkage.
- Causality Barrier (The t-1 Lock): Strict `[:-1]` truncation.
- Transport Boundary: Returns pd.DataFrame with index and columns mapped to asset_cols.
"""

from __future__ import annotations

import logging
from typing import List

import numpy as np
import pandas as pd
from numba import njit

logger = logging.getLogger("kronos.bias_override.point_62")


@njit(cache=True)
def _causal_ledoit_wolf_kernel(returns: np.ndarray, W_t: int, epsilon_t: float) -> np.ndarray:
    """
    Localized Numba JIT kernel for computing the Ledoit-Wolf shrinkage matrix.
    Computes S, F, and the analytical shrinkage weight (delta).
    """
    n, p = returns.shape
    
    # Enforce rolling window bound if more history than W_t is provided
    if n > W_t:
        X = returns[n - W_t:n]
        n_eff = W_t
    else:
        X = returns
        n_eff = n
        
    if n_eff <= 1 or p == 0:
        out = np.zeros((p, p), dtype=np.float64)
        for i in range(p):
            out[i, i] = 1e-4
        return out
        
    # Center X
    mu = np.zeros(p, dtype=np.float64)
    for j in range(p):
        s = 0.0
        for i in range(n_eff):
            s += X[i, j]
        mu[j] = s / n_eff
        
    X_centered = np.zeros((n_eff, p), dtype=np.float64)
    for i in range(n_eff):
        for j in range(p):
            X_centered[i, j] = X[i, j] - mu[j]
            
    # Sample Covariance S
    S = np.zeros((p, p), dtype=np.float64)
    for i in range(n_eff):
        for j in range(p):
            for k in range(p):
                S[j, k] += X_centered[i, j] * X_centered[i, k]
    S = S / (n_eff - 1)
    
    # Target Matrix F (Constant Correlation / Scaled Identity)
    trace_S = 0.0
    for j in range(p):
        trace_S += S[j, j]
    mean_var = trace_S / p
    
    F = np.zeros((p, p), dtype=np.float64)
    for j in range(p):
        F[j, j] = mean_var
        
    # Frobenius norm proxy components: Tr(S) and Tr(S^2)
    tr_S2 = 0.0
    for j in range(p):
        for k in range(p):
            tr_S2 += S[j, k] * S[k, j]
            
    # Analytical shrinkage weight (delta)
    num = (1.0 - 2.0 / p) * tr_S2 + trace_S**2
    den = (n_eff + 1.0 - 2.0 / p) * (tr_S2 - (trace_S**2) / p)
    
    if den <= 0.0:
        delta = 1.0
    else:
        delta = num / den
        if delta < 0.0:
            delta = 0.0
        elif delta > 1.0:
            delta = 1.0
            
    # Apply epsilon_t as a target modifier scaling (minimum shrinkage floor)
    if delta < epsilon_t:
        delta = epsilon_t
        
    # Compute Final Shrunk Covariance
    Sigma_shrunk = np.zeros((p, p), dtype=np.float64)
    for j in range(p):
        for k in range(p):
            Sigma_shrunk[j, k] = delta * F[j, k] + (1.0 - delta) * S[j, k]
            
    return Sigma_shrunk


def compute_point_62_override(
    df: pd.DataFrame,
    W_t: int,
    epsilon_t: float,
    asset_cols: List[str]
) -> pd.DataFrame:
    """
    Adapter signature for Point 62 Ledoit-Wolf Shrinkage.
    
    Parameters
    ----------
    df : pd.DataFrame
        Historical price dataframe for the active asset universe.
    W_t : int
        Rolling lookback window.
    epsilon_t : float
        Shrinkage target modifier scaling (floor for analytical delta).
    asset_cols : List[str]
        List of asset columns to include in the covariance matrix.
        
    Returns
    -------
    pd.DataFrame
        Shrunk covariance matrix explicitly aligned to asset_cols.
    """
    if df.empty or not asset_cols:
        return pd.DataFrame()
        
    # Extract asset price vectors
    df_assets = df[asset_cols].copy()
    
    # Convert asset price columns into log returns vectors cleanly
    # (Using shift to compute logarithmic differentiation, handling zeros)
    with np.errstate(divide='ignore', invalid='ignore'):
        price_ratio = df_assets / df_assets.shift(1).replace(0, np.nan)
        log_rets = np.log(price_ratio).fillna(0.0)
    
    # Harden Causality Barrier (The t-1 Lock)
    # Apply [:-1] to isolate the matrix up to exactly the previous bar t-1.
    # The contemporary bar t never leaks into the covariance matrix.
    causal_returns = log_rets.iloc[:-1].values
    
    # Execute Numba Kernel
    shrunk_cov = _causal_ledoit_wolf_kernel(
        returns=causal_returns,
        W_t=W_t,
        epsilon_t=epsilon_t
    )
    
    # Transport Boundary Matrix Alignment
    cov_df = pd.DataFrame(shrunk_cov, index=asset_cols, columns=asset_cols)
    
    logger.info(f"[POINT_62] Shrunk Covariance Generated for {len(asset_cols)} assets.")
    return cov_df


if __name__ == "__main__":
    print("=== Point 62 V5 Ledoit-Wolf Covariance Smoke Test ===")
    
    np.random.seed(62)
    n_days = 252
    assets = ["BTC", "ETH", "SOL", "ADA"]
    p = len(assets)
    
    # Generate a synthetic correlated multi-asset return array
    market_factor = np.random.normal(0.0005, 0.02, n_days)
    returns = np.zeros((n_days, p))
    
    # Create exposures to the market factor plus idiosyncratic noise
    betas = [1.0, 1.2, 1.5, 0.8]
    for i in range(p):
        returns[:, i] = betas[i] * market_factor + np.random.normal(0, 0.01, n_days)
        
    prices = 100 * np.exp(np.cumsum(returns, axis=0))
    idx = pd.date_range("2022-01-01", periods=n_days)
    df = pd.DataFrame(prices, index=idx, columns=assets)
    
    # Add some dummy non-asset columns to verify filtering
    df["market_volume"] = 100000
    df["funding_rate"] = 0.001
    
    # Execute the adapter
    print("\nExecuting compute_point_62_override...")
    cov_matrix = compute_point_62_override(
        df=df,
        W_t=100,
        epsilon_t=0.1,
        asset_cols=assets
    )
    
    print("\n--- Transport Boundary Matrix Integrity ---")
    print("Index:", cov_matrix.index.tolist())
    print("Columns:", cov_matrix.columns.tolist())
    print("\nCovariance DataFrame:")
    print(cov_matrix)
    
    print("\n--- Positive Semi-Definiteness (Eigenvalue Verification) ---")
    eigenvalues = np.linalg.eigvals(cov_matrix.values)
    print("Eigenvalues:", eigenvalues)
    is_psd = np.all(eigenvalues >= -1e-10)
    print(f"Is PSD? {is_psd}")
    
    print("\n--- NaN Propagation Check ---")
    has_nans = cov_matrix.isna().sum().sum() > 0
    print(f"Contains NaNs? {has_nans}")
