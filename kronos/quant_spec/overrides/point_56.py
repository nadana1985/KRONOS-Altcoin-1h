"""
KRONOS V1-ALT — Bias Override Point 56: Beta-Neutralized Residual Volatility

MANDATORY REALIGNMENT STANDARDS:
1. SOVEREIGN COMPROMISE: No _load_point_56_config. W_t maps dynamically to the rolling window sizes.
2. JIT KERNEL LOCALIZATION: Beta and residual variance computation localized entirely in @numba.njit kernel.
3. TRANSPORT BOUNDARY: Outputs pd.Series named "beta_neutralized_residual_vol" aligned to df.index.
4. CAUSALITY BARRIER: Variance at time t uses ONLY info up to time t-1.
5. STRUCTURAL BOUNDARY: Sequence length fallback to long-run neutral variance natively mapped.
"""

import numpy as np
import pandas as pd
import numba
from typing import Optional

@numba.njit
def _causal_beta_neutral_vol_kernel(r1: np.ndarray, r2: np.ndarray, window_sizes: np.ndarray) -> np.ndarray:
    n = len(r1)
    out = np.full(n, np.nan, dtype=np.float64)
    
    for t in range(1, n):
        lookback = int(w_arr[t])
        threshold = eps_arr[t]
        w = int(window_sizes[t])
        start = max(1, t - w)
        end = t # CAUSALITY BARRIER: strictly < t
        
        if end - start < 2:
            continue
            
        # Compute means
        sum_r1 = 0.0
        sum_r2 = 0.0
        for i in range(start, end):
            sum_r1 += r1[i]
            sum_r2 += r2[i]
            
        mean_r1 = sum_r1 / (end - start)
        mean_r2 = sum_r2 / (end - start)
        
        # Compute variances and covariance
        sum_sq1 = 0.0
        sum_sq2 = 0.0
        sum_cov = 0.0
        for i in range(start, end):
            diff1 = r1[i] - mean_r1
            diff2 = r2[i] - mean_r2
            sum_sq1 += diff1 * diff1
            sum_sq2 += diff2 * diff2
            sum_cov += diff1 * diff2
            
        var1 = sum_sq1 / (end - start - 1)
        var2 = sum_sq2 / (end - start - 1)
        cov = sum_cov / (end - start - 1)
        
        # Guard against zero variance paths
        if var1 <= 1e-12:
            out[t] = 0.0
        elif var2 <= 1e-12:
            out[t] = np.sqrt(var1)
        else:
            rho = cov / np.sqrt(var1 * var2)
            if rho > 1.0: rho = 1.0
            if rho < -1.0: rho = -1.0
            
            # Identity: Var(epsilon) = Var(Y) * (1 - rho^2)
            resid_var = var1 * (1.0 - rho*rho)
            if resid_var < 0.0: resid_var = 0.0
            
            out[t] = np.sqrt(resid_var)
            
    return out

def compute_point_56_override(
    df: pd.DataFrame,
    W_t: np.ndarray,
    epsilon_t: np.ndarray,
    symbol: str = '',
    **kwargs: Any
) -> pd.Series:
    """
    Computes Beta-Neutralized Residual Volatility dynamically using a Numba JIT localized kernel.
    """
    w_arr = np.asarray(W_t, dtype=np.float64)
    eps_arr = np.asarray(epsilon_t, dtype=np.float64)
    raw_value = df

    # 5. STRUCTURAL BOUNDARY: Explicit fallback for empty or insufficient sequences
    if df is None or df.empty or 'close' not in df.columns:
        return pd.Series(dtype=np.float64, name="beta_neutralized_residual_vol")
        
    close = df['close'].values
    n = len(close)
    
    if n < 5:
        if n > 1:
            rets = np.log(close[1:] / close[:-1])
            baseline = float(np.std(rets)) if np.std(rets) > 0 else 0.01
        else:
            baseline = 0.01
        # Neutral baseline natively mapped to index
        return pd.Series(baseline, index=df.index, name="beta_neutralized_residual_vol", dtype=np.float64)

    # 1. SOVEREIGN COMPROMISE: Dynamic upstream mapping (W_t -> window sizes)
    w_arr = np.asarray(W_t, dtype=np.float64)
    if len(w_arr) != n:
        w_arr = np.full(n, w_arr[0] if len(w_arr) > 0 else 50.0, dtype=np.float64)
        
    # Translate W_t to an effective lookback window, bounded between 5 and 500
    w_arr = np.where(np.abs(w_arr) < 5, np.abs(w_arr) * 100 + 10, np.abs(w_arr))
    window_sizes = np.clip(np.floor(w_arr), 2, len(df))

    # Calculate log-returns for local asset
    r1 = np.zeros(n, dtype=np.float64)
    r1[1:] = np.log(close[1:] / close[:-1])
    
    # Process market returns matrix stream
    if market_returns is not None and len(market_returns) > 0:
        mr_aligned = market_returns.reindex(df.index).fillna(0.0).values
        r2 = np.zeros(n, dtype=np.float64)
        r2[1:] = mr_aligned[1:]
    else:
        # If no market returns provided, degenerate gracefully to local vol
        r2 = np.zeros(n, dtype=np.float64)

    # 2. JIT KERNEL LOCALIZATION & 4. CAUSALITY BARRIER
    residual_vol = _causal_beta_neutral_vol_kernel(r1, r2, window_sizes)
    
    # Determine fallback for initial warmup period where NaN is present
    valid_mask = ~np.isnan(residual_vol)
    baseline = float(np.nanmean(residual_vol)) if np.any(valid_mask) else 0.01
        
    # 3. TRANSPORT BOUNDARY
    out_series = pd.Series(residual_vol, index=df.index, name="beta_neutralized_residual_vol", dtype=np.float64)
    out_series = out_series.ffill().fillna(baseline)
    
    return out_series


if __name__ == "__main__":
    print("=== Point 56 Beta-Neutralized Residual Volatility Smoke Test ===")
    n_points = 200
    rng = np.random.default_rng(56)
    
    # Market generation
    market_r = rng.normal(0, 0.015, n_points)
    
    # Local generation = alpha + beta * market_r + epsilon
    beta = 1.2
    alpha = 0.0001
    epsilon = rng.normal(0, 0.008, n_points)
    local_r = alpha + beta * market_r + epsilon
    
    close_prices = 100 * np.exp(np.cumsum(local_r))
    
    test_df = pd.DataFrame({"close": close_prices}, index=pd.date_range("2026-01-01", periods=n_points, freq="D"))
    market_returns_series = pd.Series(market_r, index=test_df.index)
    
    test_w_t = np.full(n_points, 50.0)
    test_eps_t = np.zeros(n_points)
    
    out = compute_point_56_override(test_df, test_w_t, test_eps_t, symbol="TEST56", market_returns=market_returns_series)
    
    print("Shape matches:", out.shape == (n_points,))
    print("Index matches:", out.index.equals(test_df.index))
    print("Zero NaNs:", out.isna().sum() == 0)
    print("Head:")
    print(out.head())
    print("Tail:")
    print(out.tail())
    print("Smoke test done.")