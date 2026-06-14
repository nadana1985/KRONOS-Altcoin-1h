"""
KRONOS V1-ALT — Bias Override Point 51: Volatility Clustering Feedback Ignorance (Causal GARCH(1,1) Volatility Index)

MANDATORY REALIGNMENT STANDARDS:
1. SOVEREIGN COMPROMISE: No config loading inside the adapter. W_t and epsilon_t are strictly dynamic arrays.
2. JIT KERNEL LOCALIZATION: GARCH(1,1) recursive updates localized entirely in @numba.njit kernel. No pandas.
3. TRANSPORT BOUNDARY: Outputs pd.Series named "garch_vol" aligned to df.index.
4. CAUSALITY BARRIER: Variance at time t uses ONLY info from time t-1.
5. STRUCTURAL BOUNDARY: Sequence length fallback to long-run neutral variance natively mapped.
"""

import numpy as np
import pandas as pd
import numba


@numba.njit
def _causal_garch_kernel(returns_sq: np.ndarray, omega: np.ndarray, alpha: np.ndarray, beta: np.ndarray, initial_var: float) -> np.ndarray:
    n = len(returns_sq)
    sigma2 = np.empty(n, dtype=np.float64)
    
    if n > 0:
        sigma2[0] = initial_var
        
    for t in range(1, n):
        lookback = int(w_arr[t])
        threshold = eps_arr[t]
        # CAUSALITY BARRIER: sigma^2_t computed using only r_{t-1} and sigma^2_{t-1}
        sigma2[t] = omega[t] + alpha[t] * returns_sq[t-1] + beta[t] * sigma2[t-1]
        
    return np.sqrt(sigma2)


def compute_point_51_override(
    df: pd.DataFrame,
    W_t: np.ndarray,
    epsilon_t: np.ndarray,
    symbol: str = '',
    **kwargs: Any
) -> pd.Series:
    """
    Volatility Clustering Feedback Ignorance (Causal GARCH(1,1) Volatility Index).
    Computes a causal GARCH(1,1) volatility index recursively using Numba JIT.
    """
    w_arr = np.asarray(W_t, dtype=np.float64)
    eps_arr = np.asarray(epsilon_t, dtype=np.float64)
    raw_value = df

    # 5. STRUCTURAL BOUNDARY: Fallback for empty or insufficient sequences
    if df is None or df.empty or 'close' not in df.columns:
        return pd.Series(dtype=np.float64, name="garch_vol")
        
    close = df['close'].values
    n = len(close)
    
    if n < 5:
        if n > 1:
            rets = np.log(close[1:] / close[:-1])
            baseline = float(np.std(rets)) if np.std(rets) > 0 else 0.01
        else:
            baseline = 0.01
        return pd.Series(baseline, index=df.index, name="garch_vol", dtype=np.float64)

    # Ensure dynamic arrays match DataFrame length
    w_arr = np.asarray(W_t, dtype=np.float64)
    eps_arr = np.asarray(epsilon_t, dtype=np.float64)
    
    if len(w_arr) != n or len(eps_arr) != n:
        # Broadcast or resize if dimensions mismatch due to external caller anomalies
        w_arr = np.full(n, w_arr[0] if len(w_arr) > 0 else 0.05, dtype=np.float64)
        eps_arr = np.full(n, eps_arr[0] if len(eps_arr) > 0 else 0.90, dtype=np.float64)

    # a. Calculate log-returns r_t
    r_t = np.zeros(n, dtype=np.float64)
    r_t[1:] = np.log(close[1:] / close[:-1])
    returns_sq = r_t ** 2
    
    var_long = float(np.var(r_t[1:]))
    initial_var = var_long if var_long > 0 else 0.0001
    
    # Map dynamic arrays W_t and epsilon_t to alpha and beta
    # Enforce stationarity conditions: alpha >= 0, beta >= 0, alpha + beta < 1
    alpha_t = np.clip(np.abs(w_arr), 0.0, 0.3)
    beta_t = np.clip(np.abs(eps_arr), 0.0, 0.99)
    
    sum_ab = alpha_t + beta_t
    alpha_t = np.where(sum_ab >= 1.0, alpha_t / sum_ab * 0.99, alpha_t)
    beta_t = np.where(sum_ab >= 1.0, beta_t / sum_ab * 0.99, beta_t)
    
    # Long-run variance mapping: omega = V_L * (1 - alpha - beta)
    omega_t = initial_var * (1.0 - alpha_t - beta_t)
    omega_t = np.clip(omega_t, 1e-8, None)
    
    # b. Compute recursive conditional variance using Numba kernel
    # c. Output sigma_t = sqrt(sigma^2_t)
    sigma_t = _causal_garch_kernel(returns_sq, omega_t, alpha_t, beta_t, initial_var)
    
    # 3. TRANSPORT BOUNDARY
    return pd.Series(sigma_t, index=df.index, name="garch_vol", dtype=np.float64)


if __name__ == "__main__":
    import numpy as np
    import pandas as pd
    
    print("=== Point 51 Causal GARCH(1,1) Smoke Test ===")
    n_points = 1000
    rng = np.random.default_rng(51)
    
    true_vols = np.ones(n_points) * 0.005
    true_vols[300:600] = 0.02
    rets = rng.normal(0, true_vols)
    close_prices = 100 * np.exp(np.cumsum(rets))
    
    test_df = pd.DataFrame({"close": close_prices}, index=pd.date_range("2026-01-01", periods=n_points, freq="D"))
    
    # Provide dynamic arrays
    test_w_t = np.full(n_points, 0.05)
    test_eps_t = np.full(n_points, 0.90)
    
    garch_vol = compute_point_51_override(test_df, test_w_t, test_eps_t, symbol="TEST51")
    
    print("Shape matches:", garch_vol.shape == (n_points,))
    print("Index matches:", garch_vol.index.equals(test_df.index))
    print("Zero NaNs:", garch_vol.isna().sum() == 0)
    print("Head values:")
    print(garch_vol.head())
    print("Tail values:")
    print(garch_vol.tail())
    print("Smoke test done.")
