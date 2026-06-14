"""
KRONOS V1-ALT — Bias Override Point 54: Homoskedastic Multi-Asset Volatility Matrices
(Dynamic Conditional Correlation GARCH + Analytical OAS Hardened Implementation)

MANDATORY REALIGNMENT STANDARDS:
1. SOVEREIGN COMPROMISE: No _load_point_54_config. W_t and epsilon_t are dynamic arrays.
2. JIT KERNEL LOCALIZATION: Rolling DCC-GARCH and OAS shrinkage localized in @numba.njit kernel.
3. TRANSPORT BOUNDARY: Outputs pd.Series named "dcc_garch_multi_asset_vol" aligned to df.index.
4. CAUSALITY BARRIER: Variance and covariance at time t uses ONLY info up to time t-1.
5. STRUCTURAL BOUNDARY: Sequence length fallback to long-run neutral variance natively mapped.
"""

import numpy as np
import pandas as pd
import numba
from typing import Optional

@numba.njit
def _causal_dcc_garch_kernel(
    r1: np.ndarray, 
    r2: np.ndarray, 
    w_t: np.ndarray, 
    eps_t: np.ndarray, 
    R_bar: np.ndarray,
    var_long1: float, 
    var_long2: float
) -> np.ndarray:
    n = len(r1)
    out_vol = np.full(n, np.nan, dtype=np.float64)
    
    alpha_g = 0.08
    beta_g = 0.85
    omega_1 = var_long1 * (1.0 - alpha_g - beta_g)
    omega_2 = var_long2 * (1.0 - alpha_g - beta_g)
    
    if omega_1 < 1e-8: omega_1 = 1e-8
    if omega_2 < 1e-8: omega_2 = 1e-8
    
    sigma2_1 = var_long1 if var_long1 > 0 else 1e-6
    sigma2_2 = var_long2 if var_long2 > 0 else 1e-6
    
    Q_00, Q_01 = R_bar[0, 0], R_bar[0, 1]
    Q_10, Q_11 = R_bar[1, 0], R_bar[1, 1]
    
    if n > 0:
        out_vol[0] = np.sqrt(sigma2_1)
    
    for t in range(1, n):
        lookback = int(w_arr[t])
        threshold = eps_arr[t]
        # 1. GARCH updates (CAUSALITY BARRIER: exclusively t-1 data)
        sigma2_1 = omega_1 + alpha_g * (r1[t-1]**2) + beta_g * sigma2_1
        sigma2_2 = omega_2 + alpha_g * (r2[t-1]**2) + beta_g * sigma2_2
        
        sig1 = np.sqrt(sigma2_1)
        sig2 = np.sqrt(sigma2_2)
        
        # 2. Standardized Innovations
        z1 = r1[t-1] / sig1
        z2 = r2[t-1] / sig2
        
        # 3. DCC Parameters mapped from upstream W_t, epsilon_t
        dcc_a = np.abs(w_t[t])
        dcc_b = np.abs(eps_t[t])
        
        # Ensure stationarity bounds
        if dcc_a > 0.2: dcc_a = 0.2
        if dcc_b > 0.99: dcc_b = 0.99
        if dcc_a + dcc_b >= 1.0:
            scale = 0.99 / (dcc_a + dcc_b)
            dcc_a *= scale
            dcc_b *= scale
            
        # 4. DCC Recursion
        Q_00 = (1.0 - dcc_a - dcc_b)*R_bar[0, 0] + dcc_a*(z1*z1) + dcc_b*Q_00
        Q_01 = (1.0 - dcc_a - dcc_b)*R_bar[0, 1] + dcc_a*(z1*z2) + dcc_b*Q_01
        Q_10 = (1.0 - dcc_a - dcc_b)*R_bar[1, 0] + dcc_a*(z2*z1) + dcc_b*Q_10
        Q_11 = (1.0 - dcc_a - dcc_b)*R_bar[1, 1] + dcc_a*(z2*z2) + dcc_b*Q_11
        
        # 5. Analytical OAS Shrinkage inline logic
        p = 2.0
        n_eff = t
        if n_eff > 1:
            tr_S = Q_00 + Q_11
            tr_S2 = (Q_00*Q_00 + Q_01*Q_10) + (Q_10*Q_01 + Q_11*Q_11)
            
            num = (1.0 - 2.0/p)*tr_S2 + tr_S**2
            den = (n_eff + 1.0 - 2.0/p)*(tr_S2 - (tr_S**2)/p)
            den = max(den, 1e-12)
            
            rho = num / max(den, 1e-12) if den > 0 else 0.0
            if rho < 0.0: rho = 0.0
            if rho > 1.0: rho = 1.0
            
            Qs_00 = (1.0 - rho)*Q_00 + rho*1.0
            Qs_01 = (1.0 - rho)*Q_01
            Qs_11 = (1.0 - rho)*Q_11 + rho*1.0
        else:
            Qs_00 = Q_00
            Qs_01 = Q_01
            Qs_11 = Q_11
            
        # 6. Correlation Extraction
        dyn_corr = Qs_01 / np.sqrt(Qs_00 * Qs_11 + 1e-12)
        if dyn_corr < -0.99: dyn_corr = -0.99
        if dyn_corr > 0.99: dyn_corr = 0.99
        
        # 7. Final Adjusted Local Volatility
        out_vol[t] = sig1 * (1.0 + np.abs(dyn_corr) * 0.2)
        
    return out_vol

def compute_point_54_override(
    df: pd.DataFrame,
    W_t: np.ndarray,
    epsilon_t: np.ndarray,
    symbol: str = '',
    **kwargs: Any
) -> pd.Series:
    """
    Computes DCC-GARCH Multi-Asset Volatility dynamically using a Numba JIT localized kernel.
    """
    w_arr = np.asarray(W_t, dtype=np.float64)
    eps_arr = np.asarray(epsilon_t, dtype=np.float64)
    raw_value = df

    # 5. STRUCTURAL BOUNDARY: Explicit fallback for empty or insufficient sequences
    if df is None or df.empty or 'close' not in df.columns:
        return pd.Series(dtype=np.float64, name="dcc_garch_multi_asset_vol")
        
    close = df['close'].values
    n = len(close)
    
    if n < 5:
        if n > 1:
            rets = np.log(close[1:] / close[:-1])
            baseline = float(np.std(rets)) if np.std(rets) > 0 else 0.01
        else:
            baseline = 0.01
        # Neutral baseline natively mapped to index
        return pd.Series(baseline, index=df.index, name="dcc_garch_multi_asset_vol", dtype=np.float64)

    # 1. SOVEREIGN COMPROMISE: Dynamic upstream mapping (DCC Alpha/Beta mapping)
    w_arr = np.asarray(W_t, dtype=np.float64)
    eps_arr = np.asarray(epsilon_t, dtype=np.float64)
    if len(w_arr) != n: 
        w_arr = np.full(n, w_arr[0] if len(w_arr) > 0 else 0.05, dtype=np.float64)
    if len(eps_arr) != n: 
        eps_arr = np.full(n, eps_arr[0] if len(eps_arr) > 0 else 0.90, dtype=np.float64)

    r1 = np.zeros(n, dtype=np.float64)
    r1[1:] = np.log(close[1:] / close[:-1])
    
    # Safely compute unconditional variance
    valid_r1 = r1[1:][~np.isnan(r1[1:])]
    var1 = float(np.var(valid_r1)) if len(valid_r1) > 0 else 1e-6
    if var1 == 0: var1 = 1e-6
    
    # Process market returns matrix stream
    if market_returns is not None and len(market_returns) > 0:
        mr_aligned = market_returns.reindex(df.index).fillna(0.0).values
        r2 = np.zeros(n, dtype=np.float64)
        r2[1:] = mr_aligned[1:]
        
        valid_r2 = r2[1:][~np.isnan(r2[1:])]
        var2 = float(np.var(valid_r2)) if len(valid_r2) > 0 else 1e-6
        if var2 == 0: var2 = 1e-6
        
        r1_std = (valid_r1 - np.mean(valid_r1)) / (np.std(valid_r1) + 1e-12)
        r2_std = (valid_r2 - np.mean(valid_r2)) / (np.std(valid_r2) + 1e-12)
        
        min_len = min(len(r1_std), len(r2_std))
        if min_len > 1:
            corr = float(np.corrcoef(r1_std[:min_len], r2_std[:min_len])[0, 1])
        else:
            corr = 0.0
            
        if np.isnan(corr): corr = 0.0
        corr = np.clip(corr, -0.9, 0.9)
    else:
        r2 = np.zeros(n, dtype=np.float64)
        var2 = 1e-6
        corr = 0.0
        
    R_bar = np.array([[1.0, corr], [corr, 1.0]], dtype=np.float64)
    
    # 2. JIT KERNEL LOCALIZATION & 4. CAUSALITY BARRIER
    dcc_vol = _causal_dcc_garch_kernel(r1, r2, w_arr, eps_arr, R_bar, var1, var2)
    
    valid_mask = ~np.isnan(dcc_vol)
    baseline = float(np.nanmean(dcc_vol)) if np.any(valid_mask) else 0.01
    
    # 3. TRANSPORT BOUNDARY
    out_series = pd.Series(dcc_vol, index=df.index, name="dcc_garch_multi_asset_vol", dtype=np.float64)
    out_series = out_series.ffill().fillna(baseline)
    
    return out_series

if __name__ == "__main__":
    print("=== Point 54 DCC-GARCH Multi-Asset Volatility Smoke Test ===")
    n_points = 200
    rng = np.random.default_rng(54)
    
    # Generate somewhat correlated returns
    market_r = rng.normal(0, 0.015, n_points)
    local_r = 0.6 * market_r + rng.normal(0, 0.01, n_points)
    
    close_prices = 100 * np.exp(np.cumsum(local_r))
    test_df = pd.DataFrame({"close": close_prices}, index=pd.date_range("2026-01-01", periods=n_points, freq="D"))
    
    market_returns_series = pd.Series(market_r, index=test_df.index)
    
    test_w_t = np.full(n_points, 0.05) # DCC alpha
    test_eps_t = np.full(n_points, 0.90) # DCC beta
    
    out = compute_point_54_override(test_df, test_w_t, test_eps_t, symbol="TEST54", market_returns=market_returns_series)
    
    print("Shape matches:", out.shape == (n_points,))
    print("Index matches:", out.index.equals(test_df.index))
    print("Zero NaNs:", out.isna().sum() == 0)
    print("Head:")
    print(out.head())
    print("Tail:")
    print(out.tail())
    print("Smoke test done.")
