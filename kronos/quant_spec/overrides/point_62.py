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
from typing import Any, List

import numpy as np
import pandas as pd
from numba import njit
from kronos.quant_spec.override_config_cache import get_cached_point_config_with_engine_fallback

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
    W_t: np.ndarray,
    epsilon_t: np.ndarray,
    symbol: str = '',
    **kwargs: Any
) -> pd.DataFrame:
    engine = kwargs.get("engine")
    cfg = get_cached_point_config_with_engine_fallback("point_62", engine)
    
    asset_cols = kwargs.get("asset_cols", df.columns.tolist())
    
    _W = np.asarray(W_t)
    w_arr = np.full(len(df), float(_W.item() if _W.ndim == 0 else _W[-1])) if _W.ndim == 0 or len(_W) == 1 else _W.astype(np.float64)

    _eps = np.asarray(epsilon_t)
    eps_arr = np.full(len(df), float(_eps.item() if _eps.ndim == 0 else _eps[-1])) if _eps.ndim == 0 or len(_eps) == 1 else _eps.astype(np.float64)

    w = int(w_arr[-1]) if len(w_arr) > 0 else cfg.get("default_window", 100)
    eps = float(eps_arr[-1]) if len(eps_arr) > 0 else cfg.get("default_shrinkage", 0.1)

    if df.empty or not asset_cols:
        return pd.DataFrame()
        
    try:
        df_assets = df[asset_cols].copy()
        
        with np.errstate(divide='ignore', invalid='ignore'):
            price_ratio = df_assets / df_assets.shift(1).replace(0, np.nan)
            log_rets = np.log(price_ratio).fillna(0.0)
        
        causal_returns = log_rets.iloc[:-1].values
        causal_returns = np.ascontiguousarray(causal_returns, dtype=np.float64)
        
        shrunk_cov = _causal_ledoit_wolf_kernel(
            returns=causal_returns,
            W_t=w,
            epsilon_t=eps
        )
        
        cov_df = pd.DataFrame(shrunk_cov, index=asset_cols, columns=asset_cols)
        
        diagnostics = {"status": "applied"}
        diagnostics.update({
            "W_t_tail": w,
            "epsilon_t_tail": eps,
            "input_target": "asset_cols",
            "config_snapshot": dict(cfg)
        })

        if engine is not None:
            engine_res = engine.apply_override(
                point_id="62",
                raw_value=pd.Series(df[asset_cols].iloc[-1], index=df.index, name="raw_value"), # Snapshot as surrogate for matrix operation history
                override_value=cov_df,
                df=df,
                symbol=symbol,
                diagnostics=diagnostics
            )
            return cov_df # DataFrame covariance matrix
            
        return cov_df
        
    except Exception as e:
        logger.error(f"[POINT_62] Shrinkage error: {e}")
        fallback_df = pd.DataFrame(np.eye(len(asset_cols)), index=asset_cols, columns=asset_cols)
        if engine is not None:
            engine.apply_override(
                point_id="62",
                raw_value=pd.Series(df[asset_cols].iloc[-1] if not df.empty else None, index=df.index, name="raw_value"),
                override_value=fallback_df,
                df=df,
                symbol=symbol,
                error=str(e)
            )
        return fallback_df


if __name__ == "__main__":
    print("=== Point 62 V5 Ledoit-Wolf Covariance Smoke Test ===")
    
    np.random.seed(62)
    n_days = kwargs.get('n_days', cfg.get('n_days', 252))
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
    df[kwargs.get('market_volume_col', cfg.get('market_volume_col', 'market_volume'))] = 100000
    df[kwargs.get('funding_rate_col', cfg.get('funding_rate_col', 'funding_rate'))] = 0.001
    
    # Execute the adapter
    print("\nExecuting compute_point_62_override...")
    cov_matrix = compute_point_62_override(
        df=df,
        W_t=np.array([100]),
        epsilon_t=np.array([0.1]),
        asset_cols=assets,
        symbol="TEST"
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
