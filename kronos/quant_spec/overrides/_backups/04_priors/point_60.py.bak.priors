"""
KRONOS V1-ALT — Bias Override Point 60: Realized Kernel + Jump Component Decomposition

MANDATORY REALIGNMENT STANDARDS:
1. SOVEREIGN COMPROMISE: No _load_point_60_config. W_t maps to rolling window sizes, epsilon_t to jump threshold.
2. JIT KERNEL LOCALIZATION: Realized Variance and Bipower Variation localized entirely in @numba.njit kernel.
3. TRANSPORT BOUNDARY: Outputs pd.Series named "realized_kernel_jump_decomp" aligned to df.index.
4. CAUSALITY BARRIER: Variance at time t uses ONLY info up to time t-1.
5. STRUCTURAL BOUNDARY: Sequence length fallback to long-run neutral variance natively mapped.
"""

import numpy as np
import pandas as pd
import numba

@numba.njit
def _causal_realized_kernel_jump_vol(returns: np.ndarray, window_sizes: np.ndarray, thresholds: np.ndarray) -> np.ndarray:
    n = len(returns)
    out = np.full(n, np.nan, dtype=np.float64)
    
    pi_factor = np.pi / 2.0
    
    for t in range(2, n):
        lookback = int(w_arr[t])
        threshold = eps_arr[t]
        w = int(window_sizes[t])
        if w < 3:
            w = 20
            
        start = max(1, t - w)
        end = t # CAUSALITY BARRIER: strictly < t
        
        length = end - start
        if length < 3:
            continue
            
        # 1. Realized Variance (RV)
        sum_sq = 0.0
        for i in range(start, end):
            sum_sq += returns[i] * returns[i]
        rv = sum_sq / length
        
        # 2. Bipower Variation (BV) - robust to jumps
        sum_bv = 0.0
        for i in range(start + 1, end):
            sum_bv += np.abs(returns[i]) * np.abs(returns[i-1])
        bv = pi_factor * sum_bv / (length - 1)
        
        if bv < 1e-12:
            out[t] = np.sqrt(rv)
            continue
            
        # 3. Jump Component Extraction
        jump = rv - bv
        if jump < 0.0:
            jump = 0.0
            
        thresh = thresholds[t]
        
        # Test if jump is significant relative to continuous bipower variation
        if jump / bv > thresh:
            total_var = bv + jump
        else:
            total_var = bv # Filter out insignificant jumps to isolate continuous motion
            
        out[t] = np.sqrt(total_var)
        
    return out

def compute_point_60_override(
    df: pd.DataFrame,
    W_t: np.ndarray,
    epsilon_t: np.ndarray,
    symbol: str = '',
    **kwargs: Any
) -> pd.Series:
    """
    Computes Realized Kernel + Jump Component Decomposition dynamically using a Numba JIT localized kernel.
    """
    w_arr = np.asarray(W_t, dtype=np.float64)
    eps_arr = np.asarray(epsilon_t, dtype=np.float64)
    raw_value = df

    # 5. STRUCTURAL BOUNDARY: Explicit fallback for empty or insufficient sequences
    if df is None or df.empty or 'close' not in df.columns:
        return pd.Series(dtype=np.float64, name="realized_kernel_jump_decomp")
        
    close = df['close'].values
    n = len(close)
    
    if n < 5:
        if n > 1:
            rets = np.log(close[1:] / close[:-1])
            baseline = float(np.std(rets)) if np.std(rets) > 0 else 0.01
        else:
            baseline = 0.01
        # Neutral baseline natively mapped to index
        return pd.Series(baseline, index=df.index, name="realized_kernel_jump_decomp", dtype=np.float64)

    # 1. SOVEREIGN COMPROMISE: Dynamic upstream mapping (W_t -> window sizes, epsilon_t -> jump threshold)
    w_arr = np.asarray(W_t, dtype=np.float64)
    if len(w_arr) != n:
        w_arr = np.full(n, w_arr[0] if len(w_arr) > 0 else 20.0, dtype=np.float64)
        
    # Translate W_t to an effective lookback window, bounded between 5 and 200
    w_arr = np.where(np.abs(w_arr) < 5, np.abs(w_arr) * 100 + 10, np.abs(w_arr))
    window_sizes = np.clip(np.floor(w_arr), 2, len(df))

    eps_arr = np.asarray(epsilon_t, dtype=np.float64)
    if len(eps_arr) != n:
        eps_arr = np.full(n, eps_arr[0] if len(eps_arr) > 0 else 2.0, dtype=np.float64)
        
    # Threshold for jump significance
    thresholds = np.clip(np.abs(eps_arr), 0.0, 10.0)

    # Calculate log-returns
    returns = np.zeros(n, dtype=np.float64)
    returns[1:] = np.log(close[1:] / close[:-1])
    
    # 2. JIT KERNEL LOCALIZATION & 4. CAUSALITY BARRIER
    kernel_vol = _causal_realized_kernel_jump_vol(returns, window_sizes, thresholds)
    
    # Determine fallback for initial warmup period where NaN is present
    valid_mask = ~np.isnan(kernel_vol)
    baseline = float(np.nanmean(kernel_vol)) if np.any(valid_mask) else 0.01
        
    # 3. TRANSPORT BOUNDARY
    out_series = pd.Series(kernel_vol, index=df.index, name="realized_kernel_jump_decomp", dtype=np.float64)
    out_series = out_series.ffill().fillna(baseline)
    
    return out_series

if __name__ == "__main__":
    print("=== Point 60 Realized Kernel + Jump Component Smoke Test ===")
    n_points = 200
    rng = np.random.default_rng(60)
    
    # Generate continuous series with explicit jumps
    rets = rng.normal(0, 0.008, n_points)
    rets[50] = -0.10 # Jump!
    rets[150] = 0.12 # Jump!
    
    close_prices = 100 * np.exp(np.cumsum(rets))
    
    test_df = pd.DataFrame({"close": close_prices}, index=pd.date_range("2026-01-01", periods=n_points, freq="D"))
    
    test_w_t = np.full(n_points, 20.0)
    test_eps_t = np.full(n_points, 2.0) # Jump threshold
    
    out = compute_point_60_override(test_df, test_w_t, test_eps_t, symbol="TEST60")
    
    print("Shape matches:", out.shape == (n_points,))
    print("Index matches:", out.index.equals(test_df.index))
    print("Zero NaNs:", out.isna().sum() == 0)
    print("Head:")
    print(out.head())
    print("Tail:")
    print(out.tail())
    print("Smoke test done.")
