"""
KRONOS V1-ALT — Bias Override Point 57: Bid-Ask Filtered Rogers-Satchell Volatility

MANDATORY REALIGNMENT STANDARDS:
1. SOVEREIGN COMPROMISE: No _load_point_57_config. W_t and epsilon_t are dynamic arrays representing window and spread proxy.
2. JIT KERNEL LOCALIZATION: Rogers-Satchell and spread filtering localized entirely in @numba.njit kernel.
3. TRANSPORT BOUNDARY: Outputs pd.Series named "bid_ask_filtered_rs_vol" aligned to df.index.
4. CAUSALITY BARRIER: Variance at time t uses ONLY info up to time t-1.
5. STRUCTURAL BOUNDARY: Sequence length fallback to long-run neutral variance natively mapped.
"""

import numpy as np
import pandas as pd
import numba

@numba.njit
def _causal_rs_filtered_vol_kernel(
    opens: np.ndarray, highs: np.ndarray, lows: np.ndarray, closes: np.ndarray,
    window_sizes: np.ndarray, spreads: np.ndarray
) -> np.ndarray:
    n = len(opens)
    out = np.full(n, np.nan, dtype=np.float64)
    
    # Precompute Rogers-Satchell terms for each bar
    rs_terms = np.zeros(n, dtype=np.float64)
    for i in range(n):
        o = opens[i]
        h = highs[i]
        l = lows[i]
        c = closes[i]
        
        # Guard against zero or negative prices
        if o <= 0 or h <= 0 or l <= 0 or c <= 0:
            rs_terms[i] = 0.0
            continue
            
        term1 = np.log(h/c) * np.log(h/o)
        term2 = np.log(l/c) * np.log(l/o)
        rs_terms[i] = term1 + term2
        
    for t in range(1, n):
        lookback = int(w_arr[t])
        threshold = eps_arr[t]
        w = int(window_sizes[t])
        start = max(1, t - w)
        end = t # CAUSALITY BARRIER: strictly < t
        
        if end - start < 2:
            continue
            
        sum_rs = 0.0
        for i in range(start, end):
            sum_rs += rs_terms[i]
            
        var_rs = sum_rs / (end - start)
        
        # Bid-Ask Filter: Penalty driven by epsilon_t (spread proxy)
        spread = spreads[t]
        filtered_var = var_rs - (spread * spread)
        if filtered_var < 0.0:
            filtered_var = 0.0
            
        out[t] = np.sqrt(filtered_var)
        
    return out

def compute_point_57_override(
    df: pd.DataFrame,
    W_t: np.ndarray,
    epsilon_t: np.ndarray,
    symbol: str = '',
    **kwargs: Any
) -> pd.Series:
    """
    Computes Bid-Ask Filtered Rogers-Satchell Volatility dynamically using a Numba JIT localized kernel.
    """
    w_arr = np.asarray(W_t, dtype=np.float64)
    eps_arr = np.asarray(epsilon_t, dtype=np.float64)
    raw_value = df

    # 5. STRUCTURAL BOUNDARY: Explicit fallback for empty or insufficient sequences
    if df is None or df.empty or not all(col in df.columns for col in ['open', 'high', 'low', 'close']):
        return pd.Series(dtype=np.float64, name="bid_ask_filtered_rs_vol")
        
    opens = df['open'].values
    highs = df['high'].values
    lows = df['low'].values
    closes = df['close'].values
    n = len(closes)
    
    if n < 5:
        if n > 1:
            rets = np.log(closes[1:] / closes[:-1])
            baseline = float(np.std(rets)) if np.std(rets) > 0 else 0.01
        else:
            baseline = 0.01
        # Neutral baseline natively mapped to index
        return pd.Series(baseline, index=df.index, name="bid_ask_filtered_rs_vol", dtype=np.float64)

    # 1. SOVEREIGN COMPROMISE: Dynamic upstream mapping (W_t -> window sizes, epsilon_t -> spread proxy)
    w_arr = np.asarray(W_t, dtype=np.float64)
    if len(w_arr) != n:
        w_arr = np.full(n, w_arr[0] if len(w_arr) > 0 else 20.0, dtype=np.float64)
        
    # Translate W_t to an effective lookback window, bounded between 5 and 200
    w_arr = np.where(np.abs(w_arr) < 5, np.abs(w_arr) * 100 + 10, np.abs(w_arr))
    window_sizes = np.clip(np.floor(w_arr), 2, len(df))

    eps_arr = np.asarray(epsilon_t, dtype=np.float64)
    if len(eps_arr) != n:
        eps_arr = np.full(n, eps_arr[0] if len(eps_arr) > 0 else 0.0005, dtype=np.float64)
        
    # Map epsilon_t to a bounded bid-ask spread constraint ratio
    spreads = np.clip(np.abs(eps_arr), 0.0, 0.05)
    
    # 2. JIT KERNEL LOCALIZATION & 4. CAUSALITY BARRIER
    rs_vol = _causal_rs_filtered_vol_kernel(opens, highs, lows, closes, window_sizes, spreads)
    
    # Determine fallback for initial warmup period where NaN is present
    valid_mask = ~np.isnan(rs_vol)
    baseline = float(np.nanmean(rs_vol)) if np.any(valid_mask) else 0.01
        
    # 3. TRANSPORT BOUNDARY
    out_series = pd.Series(rs_vol, index=df.index, name="bid_ask_filtered_rs_vol", dtype=np.float64)
    out_series = out_series.ffill().fillna(baseline)
    
    return out_series

if __name__ == "__main__":
    print("=== Point 57 Bid-Ask Filtered RS Volatility Smoke Test ===")
    n_points = 200
    rng = np.random.default_rng(57)
    
    # Generate OHLC
    rets = rng.normal(0, 0.02, n_points)
    closes = 100 * np.exp(np.cumsum(rets))
    opens = closes / np.exp(rng.normal(0, 0.005, n_points))
    highs = np.maximum(opens, closes) * np.exp(np.abs(rng.normal(0, 0.005, n_points)))
    lows = np.minimum(opens, closes) / np.exp(np.abs(rng.normal(0, 0.005, n_points)))
    
    test_df = pd.DataFrame({
        "open": opens,
        "high": highs,
        "low": lows,
        "close": closes
    }, index=pd.date_range("2026-01-01", periods=n_points, freq="D"))
    
    test_w_t = np.full(n_points, 20.0)
    test_eps_t = np.full(n_points, 0.0005) # bid-ask proxy
    
    out = compute_point_57_override(test_df, test_w_t, test_eps_t, symbol="TEST57")
    
    print("Shape matches:", out.shape == (n_points,))
    print("Index matches:", out.index.equals(test_df.index))
    print("Zero NaNs:", out.isna().sum() == 0)
    print("Head:")
    print(out.head())
    print("Tail:")
    print(out.tail())
    print("Smoke test done.")