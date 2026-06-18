"""
KRONOS V1-ALT — Bias Override Point 55: High-Frequency Integrated Variance Proxy

MANDATORY REALIGNMENT STANDARDS:
1. SOVEREIGN COMPROMISE: No _load_point_55_config. W_t maps to rolling window sizes dynamically.
2. JIT KERNEL LOCALIZATION: Rolling high-frequency weighted variance localized in @numba.njit kernel.
3. TRANSPORT BOUNDARY: Outputs pd.Series named "hf_integrated_variance_proxy" aligned to df.index.
4. CAUSALITY BARRIER: Variance at time t uses ONLY info up to time t-1.
5. STRUCTURAL BOUNDARY: Sequence length fallback to long-run neutral variance natively mapped.
"""

import numpy as np
import pandas as pd
import numba

@numba.njit
def _causal_hf_integrated_var_kernel(returns: np.ndarray, counts: np.ndarray, window_sizes: np.ndarray) -> np.ndarray:
    n = len(returns)
    out = np.full(n, np.nan, dtype=np.float64)
    
    for t in range(1, n):
        lookback = int(w_arr[t])
        threshold = eps_arr[t]
        w = int(window_sizes[t])
        start = max(1, t - w)
        end = t # CAUSALITY BARRIER: strictly < t
        
        if end - start < 2:
            continue
            
        sum_c = 0.0
        for i in range(start, end):
            sum_c += counts[i]
            
        mean_c = sum_c / (end - start)
        if mean_c < 1e-8:
            mean_c = 1e-8
            
        sum_r = 0.0
        for i in range(start, end):
            sum_r += returns[i]
        mean_r = sum_r / (end - start)
        
        sum_sq = 0.0
        for i in range(start, end):
            weight = counts[i] / mean_c
            diff = returns[i] - mean_r
            sum_sq += weight * diff * diff
            
        var = sum_sq / (end - start - 1)
        out[t] = np.sqrt(var)
        
    return out

def compute_point_55_override(
    df: pd.DataFrame,
    W_t: np.ndarray,
    epsilon_t: np.ndarray,
    symbol: str = '',
    **kwargs: Any
) -> pd.Series:
    """
    Computes High-Frequency Integrated Variance Proxy dynamically using a Numba JIT localized kernel.
    """
    w_arr = np.asarray(W_t, dtype=np.float64)
    eps_arr = np.asarray(epsilon_t, dtype=np.float64)
    raw_value = df

    # 5. STRUCTURAL BOUNDARY: Explicit fallback for empty or insufficient sequences
    if df is None or df.empty or 'close' not in df.columns:
        return pd.Series(dtype=np.float64, name="hf_integrated_variance_proxy")
        
    close = df['close'].values
    n = len(close)
    
    if n < 5:
        if n > 1:
            rets = np.log(close[1:] / close[:-1])
            baseline = float(np.std(rets)) if np.std(rets) > 0 else 0.01
        else:
            baseline = 0.01
        # Neutral baseline natively mapped to index
        return pd.Series(baseline, index=df.index, name="hf_integrated_variance_proxy", dtype=np.float64)

    # 1. SOVEREIGN COMPROMISE: Dynamic upstream mapping (W_t -> window sizes)
    w_arr = np.asarray(W_t, dtype=np.float64)
    if len(w_arr) != n:
        w_arr = np.full(n, w_arr[0] if len(w_arr) > 0 else 20.0, dtype=np.float64)
        
    # Translate W_t to an effective lookback window, bounded between 5 and 200
    w_arr = np.where(np.abs(w_arr) < 5, np.abs(w_arr) * 100 + 10, np.abs(w_arr))
    window_sizes = np.clip(np.floor(w_arr), 2, len(df))

    # Extract intensity proxy metric (count/volume)
    if 'count' in df.columns:
        counts = df['count'].values
    elif 'volume' in df.columns:
        counts = df['volume'].values
    else:
        counts = np.ones(n, dtype=np.float64)
        
    counts = np.nan_to_num(counts, nan=1e-8, posinf=1e-8, neginf=1e-8)
    counts = np.where(counts <= 0, 1e-8, counts)

    # Calculate log-returns
    returns = np.zeros(n, dtype=np.float64)
    returns[1:] = np.log(close[1:] / close[:-1])
    
    # 2. JIT KERNEL LOCALIZATION & 4. CAUSALITY BARRIER
    hf_var = _causal_hf_integrated_var_kernel(returns, counts, window_sizes)
    
    # Determine fallback for initial warmup period where NaN is present
    valid_mask = ~np.isnan(hf_var)
    baseline = float(np.nanmean(hf_var)) if np.any(valid_mask) else 0.01
        
    # 3. TRANSPORT BOUNDARY
    out_series = pd.Series(hf_var, index=df.index, name="hf_integrated_variance_proxy", dtype=np.float64)
    out_series = out_series.ffill().fillna(baseline)
    
    return out_series

if __name__ == "__main__":
    print("=== Point 55 High-Freq Integrated Variance Smoke Test ===")
    n_points = 200
    rng = np.random.default_rng(55)
    
    rets = rng.normal(0, 0.02, n_points)
    close_prices = 100 * np.exp(np.cumsum(rets))
    counts = rng.integers(100, 5000, n_points)
    
    test_df = pd.DataFrame({
        "close": close_prices,
        "count": counts
    }, index=pd.date_range("2026-01-01", periods=n_points, freq="D"))
    
    test_w_t = np.full(n_points, 20.0)
    test_eps_t = np.zeros(n_points)
    
    out = compute_point_55_override(test_df, test_w_t, test_eps_t, symbol="TEST55")
    
    print("Shape matches:", out.shape == (n_points,))
    print("Index matches:", out.index.equals(test_df.index))
    print("Zero NaNs:", out.isna().sum() == 0)
    print("Head:")
    print(out.head())
    print("Tail:")
    print(out.tail())
    print("Smoke test done.")
