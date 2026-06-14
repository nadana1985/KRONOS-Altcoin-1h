"""
KRONOS V1-ALT — Bias Override Point 58: DFA Volatility Scaling

MANDATORY REALIGNMENT STANDARDS:
1. SOVEREIGN COMPROMISE: No _load_point_58_config. W_t and epsilon_t are dynamic arrays (window and DFA scale).
2. JIT KERNEL LOCALIZATION: Detrended Fluctuation Analysis (DFA) localized entirely in @numba.njit kernel.
3. TRANSPORT BOUNDARY: Outputs pd.Series named "dfa_volatility_scaling" aligned to df.index.
4. CAUSALITY BARRIER: Variance at time t uses ONLY info up to time t-1.
5. STRUCTURAL BOUNDARY: Sequence length fallback to long-run neutral variance natively mapped.
"""

import numpy as np
import pandas as pd
import numba

@numba.njit
def _causal_dfa_vol_kernel(log_prices: np.ndarray, window_sizes: np.ndarray, scales: np.ndarray) -> np.ndarray:
    n = len(log_prices)
    out = np.full(n, np.nan, dtype=np.float64)
    
    for t in range(1, n):
        lookback = int(w_arr[t])
        threshold = eps_arr[t]
        w = int(window_sizes[t])
        if w < 3:
            w = 50
            
        start = max(0, t - w)
        end = t # CAUSALITY BARRIER: strictly < t
        
        length = end - start
        if length < 3:
            continue
            
        sum_x = 0.0
        sum_y = 0.0
        for i in range(start, end):
            # Localized independent variable starting from 0
            x = i - start
            sum_x += x
            sum_y += log_prices[i]
            
        mean_x = sum_x / length
        mean_y = sum_y / length
        
        sum_cov = 0.0
        sum_var_x = 0.0
        for i in range(start, end):
            x = i - start
            dx = x - mean_x
            dy = log_prices[i] - mean_y
            sum_cov += dx * dy
            sum_var_x += dx * dx
            
        if sum_var_x < 1e-12:
            out[t] = 0.0
            continue
            
        # Linear Regression: Y = alpha + beta * X
        beta = sum_cov / sum_var_x
        alpha = mean_y - beta * mean_x
        
        # Fluctuation magnitude (F(s))
        sum_sq_resid = 0.0
        for i in range(start, end):
            x = i - start
            y_pred = alpha + beta * x
            resid = log_prices[i] - y_pred
            sum_sq_resid += resid * resid
            
        f_s = np.sqrt(sum_sq_resid / length)
        
        # Scale to unit-period volatility proxy via epsilon_t scale coefficient
        scale = scales[t]
        
        # DFA fluctuation scales with sqrt(s) for a standard random walk
        # Normalize back to unit period Volatility proxy
        out[t] = f_s * scale / np.sqrt(length)
        
    return out

def compute_point_58_override(
    df: pd.DataFrame,
    W_t: np.ndarray,
    epsilon_t: np.ndarray,
    symbol: str = '',
    **kwargs: Any
) -> pd.Series:
    """
    Computes Detrended Fluctuation Analysis (DFA) Volatility Scaling dynamically using a Numba JIT localized kernel.
    """
    w_arr = np.asarray(W_t, dtype=np.float64)
    eps_arr = np.asarray(epsilon_t, dtype=np.float64)
    raw_value = df

    # 5. STRUCTURAL BOUNDARY: Explicit fallback for empty or insufficient sequences
    if df is None or df.empty or 'close' not in df.columns:
        return pd.Series(dtype=np.float64, name="dfa_volatility_scaling")
        
    close = df['close'].values
    n = len(close)
    
    if n < 5:
        if n > 1:
            rets = np.log(close[1:] / close[:-1])
            baseline = float(np.std(rets)) if np.std(rets) > 0 else 0.01
        else:
            baseline = 0.01
        # Neutral baseline natively mapped to index
        return pd.Series(baseline, index=df.index, name="dfa_volatility_scaling", dtype=np.float64)

    # 1. SOVEREIGN COMPROMISE: Dynamic upstream mapping (W_t -> window sizes, epsilon_t -> scale proxy)
    w_arr = np.asarray(W_t, dtype=np.float64)
    if len(w_arr) != n:
        w_arr = np.full(n, w_arr[0] if len(w_arr) > 0 else 50.0, dtype=np.float64)
        
    # Translate W_t to an effective lookback window, bounded between 5 and 500
    w_arr = np.where(np.abs(w_arr) < 5, np.abs(w_arr) * 100 + 10, np.abs(w_arr))
    window_sizes = np.clip(np.floor(w_arr), 2, len(df))

    eps_arr = np.asarray(epsilon_t, dtype=np.float64)
    if len(eps_arr) != n:
        eps_arr = np.full(n, eps_arr[0] if len(eps_arr) > 0 else 3.5, dtype=np.float64)
        
    # Map epsilon_t to the theoretical variance scalar (approx 3.5 for standard translation)
    scales = np.clip(np.abs(eps_arr), 0.01, 20.0)
    
    # Process inputs
    log_prices = np.log(np.maximum(close, 1e-12))
    
    # 2. JIT KERNEL LOCALIZATION & 4. CAUSALITY BARRIER
    dfa_vol = _causal_dfa_vol_kernel(log_prices, window_sizes, scales)
    
    # Determine fallback for initial warmup period where NaN is present
    valid_mask = ~np.isnan(dfa_vol)
    baseline = float(np.nanmean(dfa_vol)) if np.any(valid_mask) else 0.01
        
    # 3. TRANSPORT BOUNDARY
    out_series = pd.Series(dfa_vol, index=df.index, name="dfa_volatility_scaling", dtype=np.float64)
    out_series = out_series.ffill().fillna(baseline)
    
    return out_series


if __name__ == "__main__":
    print("=== Point 58 DFA Volatility Scaling Smoke Test ===")
    n_points = 200
    rng = np.random.default_rng(58)
    
    # Generate Trending Series (Artificial Inflated Volatility Target)
    trend = np.linspace(0, 10, n_points)
    rets = rng.normal(0, 0.01, n_points)
    
    close_prices = 100 * np.exp(np.cumsum(rets) + trend)
    
    test_df = pd.DataFrame({"close": close_prices}, index=pd.date_range("2026-01-01", periods=n_points, freq="D"))
    
    test_w_t = np.full(n_points, 50.0)
    test_eps_t = np.full(n_points, 3.5) # theoretical dfa_scale
    
    out = compute_point_58_override(test_df, test_w_t, test_eps_t, symbol="TEST58")
    
    print("Shape matches:", out.shape == (n_points,))
    print("Index matches:", out.index.equals(test_df.index))
    print("Zero NaNs:", out.isna().sum() == 0)
    print("Head:")
    print(out.head())
    print("Tail:")
    print(out.tail())
    print("Smoke test done.")
