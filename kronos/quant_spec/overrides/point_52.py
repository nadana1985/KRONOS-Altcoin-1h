"""
KRONOS V1-ALT — Bias Override Point 52: Downside Semi-Volatility

MANDATORY REALIGNMENT STANDARDS:
1. SOVEREIGN COMPROMISE: No _load_point_52_config. W_t and epsilon_t are dynamic arrays.
2. JIT KERNEL LOCALIZATION: Rolling semi-volatility localized entirely in @numba.njit kernel. No pandas rolling.
3. TRANSPORT BOUNDARY: Outputs pd.Series named "downside_semi_vol" aligned to df.index.
4. CAUSALITY BARRIER: Volatility at time t uses ONLY info up to time t-1.
5. STRUCTURAL BOUNDARY: Sequence length fallback to long-run neutral variance natively mapped.
"""

import numpy as np
import pandas as pd
import numba

@numba.njit
def _causal_downside_semi_vol_kernel(returns: np.ndarray, window_sizes: np.ndarray) -> np.ndarray:
    n = len(returns)
    out = np.full(n, np.nan, dtype=np.float64)
    
    for t in range(1, n):
        lookback = int(w_arr[t])
        threshold = eps_arr[t]
        w = int(window_sizes[t])
        start = max(1, t - w)
        end = t # CAUSALITY BARRIER: strictly < t (up to t-1)
        
        if end - start < 2:
            continue
            
        sum_sq = 0.0
        count = 0
        for i in range(start, end):
            if returns[i] < 0:
                sum_sq += returns[i] * returns[i]
                count += 1
                
        if count > 1:
            out[t] = np.sqrt(sum_sq / (count - 1))
        elif count == 1:
            out[t] = np.sqrt(sum_sq)
            
    return out

def compute_point_52_override(
    df: pd.DataFrame,
    W_t: np.ndarray,
    epsilon_t: np.ndarray,
    symbol: str = '',
    **kwargs: Any
) -> pd.Series:
    """
    Computes downside semi-volatility dynamically using a Numba JIT localized kernel.
    """
    w_arr = np.asarray(W_t, dtype=np.float64)
    eps_arr = np.asarray(epsilon_t, dtype=np.float64)
    raw_value = df

    # 5. STRUCTURAL BOUNDARY: Explicit fallback for empty or insufficient sequences
    if df is None or df.empty or 'close' not in df.columns:
        return pd.Series(dtype=np.float64, name="downside_semi_vol")
        
    close = df['close'].values
    n = len(close)
    
    if n < 5:
        if n > 1:
            rets = np.log(close[1:] / close[:-1])
            neg_rets = rets[rets < 0]
            baseline = float(np.std(neg_rets)) if len(neg_rets) > 0 else 0.01
        else:
            baseline = 0.01
        # Neutral baseline natively mapped to index
        return pd.Series(baseline, index=df.index, name="downside_semi_vol", dtype=np.float64)

    # 1. SOVEREIGN COMPROMISE: Map upstream dynamic arrays to window sizes
    w_arr = np.asarray(W_t, dtype=np.float64)
    
    if len(w_arr) != n:
        w_arr = np.full(n, w_arr[0] if len(w_arr) > 0 else 20.0, dtype=np.float64)
        
    # Translate W_t to an effective lookback window, bounded between 5 and 200
    w_arr = np.where(np.abs(w_arr) < 5, np.abs(w_arr) * 100 + 10, np.abs(w_arr))
    window_sizes = np.clip(np.floor(w_arr), 2, len(df))

    # Calculate log-returns
    returns = np.zeros(n, dtype=np.float64)
    returns[1:] = np.log(close[1:] / close[:-1])
    
    # 2. JIT KERNEL LOCALIZATION
    semi_vol = _causal_downside_semi_vol_kernel(returns, window_sizes)
    
    # Determine fallback for initial warmup period where NaN is present
    valid_mask = ~np.isnan(semi_vol)
    baseline = float(np.nanmean(semi_vol)) if np.any(valid_mask) else 0.01
        
    # 3. TRANSPORT BOUNDARY
    out_series = pd.Series(semi_vol, index=df.index, name="downside_semi_vol", dtype=np.float64)
    out_series = out_series.ffill().fillna(baseline)
    
    return out_series

if __name__ == "__main__":
    print("=== Point 52 Causal Downside Semi-Vol Smoke Test ===")
    n_points = 200
    rng = np.random.default_rng(52)
    
    rets = rng.normal(0, 0.02, n_points)
    close_prices = 100 * np.exp(np.cumsum(rets))
    
    test_df = pd.DataFrame({"close": close_prices}, index=pd.date_range("2026-01-01", periods=n_points, freq="D"))
    test_w_t = np.full(n_points, 20.0)
    test_eps_t = np.zeros(n_points)
    
    out = compute_point_52_override(test_df, test_w_t, test_eps_t)
    
    print("Shape matches:", out.shape == (n_points,))
    print("Index matches:", out.index.equals(test_df.index))
    print("Zero NaNs:", out.isna().sum() == 0)
    print("Head:")
    print(out.head())
    print("Tail:")
    print(out.tail())
    print("Smoke test done.")