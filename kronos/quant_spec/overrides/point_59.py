"""
KRONOS V1-ALT — Bias Override Point 59: Hurst-Adaptive Memory

MANDATORY REALIGNMENT STANDARDS:
1. SOVEREIGN COMPROMISE: No _load_point_59_config. W_t and epsilon_t map to window sizes and base lambda.
2. JIT KERNEL LOCALIZATION: Hurst Exponent (R/S formulation) localized entirely in @numba.njit kernel.
3. TRANSPORT BOUNDARY: Outputs pd.Series named "hurst_adaptive_memory" aligned to df.index.
4. CAUSALITY BARRIER: Hurst estimation at time t uses ONLY info up to time t-1.
5. STRUCTURAL BOUNDARY: Sequence length fallback to long-run neutral decay natively mapped.
"""

import numpy as np
import pandas as pd
import numba

@numba.njit
def _causal_hurst_adaptive_lambda(returns: np.ndarray, window_sizes: np.ndarray, base_lambdas: np.ndarray) -> np.ndarray:
    n = len(returns)
    out = np.full(n, np.nan, dtype=np.float64)
    
    for t in range(1, n):
        lookback = int(w_arr[t])
        threshold = eps_arr[t]
        w = int(window_sizes[t])
        if w < 5:
            w = 50
            
        start = max(0, t - w)
        end = t # CAUSALITY BARRIER: strictly < t
        
        length = end - start
        if length < 5:
            continue
            
        # Rescaled Range (R/S) Hurst Proxy
        sum_r = 0.0
        for i in range(start, end):
            sum_r += returns[i]
        mean_r = sum_r / length
        
        sum_sq = 0.0
        for i in range(start, end):
            diff = returns[i] - mean_r
            sum_sq += diff * diff
            
        if sum_sq < 1e-12:
            out[t] = base_lambdas[t]
            continue
            
        # S (Standard Deviation)
        S = np.sqrt(sum_sq / length)
        
        # R (Range of cumulative deviations)
        max_Z = -np.inf
        min_Z = np.inf
        Z = 0.0
        for i in range(start, end):
            Z += (returns[i] - mean_r)
            if Z > max_Z: max_Z = Z
            if Z < min_Z: min_Z = Z
            
        R = max_Z - min_Z
        if R < 1e-12:
            out[t] = base_lambdas[t]
            continue
            
        # H (Hurst Exponent)
        H = np.log(R / S) / np.log(float(length))
        
        # Decay scaling lambda_t = lambda_base * e ^ -(H_t - 0.5)
        lam = base_lambdas[t] * np.exp(-(H - 0.5))
        
        # Bounded limits
        if lam < 0.01: lam = 0.01
        if lam > 0.99: lam = 0.99
        
        out[t] = lam
        
    return out

def compute_point_59_override(
    df: pd.DataFrame,
    W_t: np.ndarray,
    epsilon_t: np.ndarray,
    symbol: str = '',
    **kwargs: Any
) -> pd.Series:
    """
    Computes Hurst-Adaptive Volatility Memory half-life dynamically using a Numba JIT localized kernel.
    """
    w_arr = np.asarray(W_t, dtype=np.float64)
    eps_arr = np.asarray(epsilon_t, dtype=np.float64)
    raw_value = df

    # 5. STRUCTURAL BOUNDARY: Explicit fallback for empty or insufficient sequences
    if df is None or df.empty or 'close' not in df.columns:
        return pd.Series(dtype=np.float64, name="hurst_adaptive_memory")
        
    close = df['close'].values
    n = len(close)
    
    if n < 5:
        baseline = 0.1
        # Neutral baseline natively mapped to index
        return pd.Series(baseline, index=df.index, name="hurst_adaptive_memory", dtype=np.float64)

    # 1. SOVEREIGN COMPROMISE: Dynamic upstream mapping (W_t -> window sizes, epsilon_t -> base lambda)
    w_arr = np.asarray(W_t, dtype=np.float64)
    if len(w_arr) != n:
        w_arr = np.full(n, w_arr[0] if len(w_arr) > 0 else 50.0, dtype=np.float64)
        
    # Translate W_t to an effective lookback window, bounded between 5 and 500
    w_arr = np.where(np.abs(w_arr) < 5, np.abs(w_arr) * 100 + 10, np.abs(w_arr))
    window_sizes = np.clip(np.floor(w_arr), 2, len(df))

    eps_arr = np.asarray(epsilon_t, dtype=np.float64)
    if len(eps_arr) != n:
        eps_arr = np.full(n, eps_arr[0] if len(eps_arr) > 0 else 0.1, dtype=np.float64)
        
    base_lambdas = np.clip(np.abs(eps_arr), 0.01, 0.5)

    returns = np.zeros(n, dtype=np.float64)
    returns[1:] = np.log(close[1:] / close[:-1])
    
    # 2. JIT KERNEL LOCALIZATION & 4. CAUSALITY BARRIER
    adaptive_lambda = _causal_hurst_adaptive_lambda(returns, window_sizes, base_lambdas)
    
    # Determine fallback for initial warmup period where NaN is present
    valid_mask = ~np.isnan(adaptive_lambda)
    baseline = float(np.nanmean(adaptive_lambda)) if np.any(valid_mask) else 0.1
        
    # 3. TRANSPORT BOUNDARY
    out_series = pd.Series(adaptive_lambda, index=df.index, name="hurst_adaptive_memory", dtype=np.float64)
    out_series = out_series.ffill().fillna(baseline)
    
    return out_series


if __name__ == "__main__":
    print("=== Point 59 Hurst-Adaptive Memory Smoke Test ===")
    n_points = 200
    rng = np.random.default_rng(59)
    
    # Generate persistent series (trending)
    rets = rng.normal(0.005, 0.01, n_points)
    close_prices = 100 * np.exp(np.cumsum(rets))
    
    test_df = pd.DataFrame({"close": close_prices}, index=pd.date_range("2026-01-01", periods=n_points, freq="D"))
    
    test_w_t = np.full(n_points, 50.0)
    test_eps_t = np.full(n_points, 0.1) # Base lambda
    
    out = compute_point_59_override(test_df, test_w_t, test_eps_t, symbol="TEST59")
    
    print("Shape matches:", out.shape == (n_points,))
    print("Index matches:", out.index.equals(test_df.index))
    print("Zero NaNs:", out.isna().sum() == 0)
    print("Head:")
    print(out.head())
    print("Tail:")
    print(out.tail())
    print("Smoke test done.")
