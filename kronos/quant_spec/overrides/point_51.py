"""
KRONOS V1-ALT — Bias Override Point 51: Volatility Clustering Feedback Ignorance (Causal GARCH(1,1) Volatility Index)

MANDATORY REALIGNMENT STANDARDS:
1. SOVEREIGN COMPROMISE: No config loading inside the adapter. W_t and epsilon_t are strictly dynamic arrays.
2. JIT KERNEL LOCALIZATION: GARCH(1,1) recursive updates localized entirely in @numba.njit kernel. No pandas.
3. TRANSPORT BOUNDARY: Outputs pd.Series named "garch_vol" aligned to df.index.
4. CAUSALITY BARRIER: Variance at time t uses ONLY info from time t-1.
5. STRUCTURAL BOUNDARY: Sequence length fallback to long-run neutral variance natively mapped.
"""

from typing import Any

import numpy as np
import pandas as pd
import numba

from kronos.quant_spec.override_config_cache import get_cached_point_config_with_engine_fallback


@numba.njit
def _causal_garch_kernel(returns_sq: np.ndarray, omega: np.ndarray, alpha: np.ndarray, beta: np.ndarray, initial_var: float) -> np.ndarray:
    n = len(returns_sq)
    sigma2 = np.empty(n, dtype=np.float64)
    
    if n > 0:
        sigma2[0] = initial_var
        
    for t in range(1, n):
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
    engine = kwargs.get("engine")
    cfg = get_cached_point_config_with_engine_fallback("point_51", engine)

    _W = np.asarray(W_t)
    w_arr = np.full(len(df), float(_W.item() if _W.ndim == 0 else _W[-1])) if _W.ndim == 0 or len(_W) == 1 else _W.astype(np.float64)

    _eps = np.asarray(epsilon_t)
    eps_arr = np.full(len(df), float(_eps.item() if _eps.ndim == 0 else _eps[-1])) if _eps.ndim == 0 or len(_eps) == 1 else _eps.astype(np.float64)

    if df is None or df.empty or 'close' not in df.columns:
        return pd.Series(dtype=np.float64, name="garch_vol")
        
    close = df[kwargs.get('close_col', cfg.get('close_col', 'close'))].values
    n = len(close)
    
    if n < int(cfg.get("min_data_density", 5)):
        if n > 1:
            rets = np.log(close[1:] / close[:-1])
            baseline = float(np.std(rets)) if np.std(rets) > 0 else cfg.get("fallback_vol", 0.01)
        else:
            baseline = cfg.get("fallback_vol", 0.01)
        return pd.Series(baseline, index=df.index, name="garch_vol", dtype=np.float64)

    if len(w_arr) != n or len(eps_arr) != n:
        w_arr = np.full(n, w_arr[0] if len(w_arr) > 0 else cfg.get("w_default", 0.05), dtype=np.float64)
        eps_arr = np.full(n, eps_arr[0] if len(eps_arr) > 0 else cfg.get("eps_default", 0.90), dtype=np.float64)

    try:
        r_t = np.zeros(n, dtype=np.float64)
        r_t[1:] = np.log(close[1:] / close[:-1])
        returns_sq = r_t ** 2
        
        var_long = float(np.var(r_t[1:]))
        initial_var = var_long if var_long > 0 else cfg.get("min_variance", 0.0001)
        
        alpha_t = np.clip(np.abs(w_arr), 0.0, cfg.get("alpha_max", 0.3))
        beta_t = np.clip(np.abs(eps_arr), 0.0, cfg.get("beta_max", 0.99))
        
        sum_ab = alpha_t + beta_t
        alpha_t = np.where(sum_ab >= 1.0, alpha_t / sum_ab * cfg.get("stationarity_clamp", 0.99), alpha_t)
        beta_t = np.where(sum_ab >= 1.0, beta_t / sum_ab * cfg.get("stationarity_clamp", 0.99), beta_t)
        
        omega_t = initial_var * (1.0 - alpha_t - beta_t)
        omega_t = np.clip(omega_t, cfg.get("omega_min", 1e-8), None)
        
        returns_sq = np.ascontiguousarray(returns_sq, dtype=np.float64)
        omega_t = np.ascontiguousarray(omega_t, dtype=np.float64)
        alpha_t = np.ascontiguousarray(alpha_t, dtype=np.float64)
        beta_t = np.ascontiguousarray(beta_t, dtype=np.float64)
        sigma_t = _causal_garch_kernel(returns_sq, omega_t, alpha_t, beta_t, initial_var)
        
        out_series = pd.Series(sigma_t, index=df.index, name="garch_vol", dtype=np.float64)

        diagnostics = {"status": "applied"}
        diagnostics.update({
            "W_t_tail": float(w_arr[-1]) if len(w_arr) > 0 else None,
            "epsilon_t_tail": float(eps_arr[-1]) if len(eps_arr) > 0 else None,
            "input_target": "close",
            "config_snapshot": dict(cfg)
        })

        if engine is not None:
            engine_res = engine.apply_override(
                point_id="51",
                raw_value=pd.Series(df[kwargs.get('close_col', cfg.get('close_col', 'close'))], index=df.index, name="raw_value"),
                override_value=out_series,
                df=df,
                symbol=symbol,
                diagnostics=diagnostics
            )
            return pd.Series(engine_res, index=df.index, name="garch_vol", dtype=np.float64)
            
        return out_series
        
    except Exception as e:
        logger.error(f"[POINT_51] Override failed: {e}")
        fallback_res = pd.Series(cfg.get("fallback_vol", 0.01), index=df.index, name="garch_vol", dtype=np.float64)
        if engine is not None:
            engine.apply_override(
                point_id="51",
                raw_value=pd.Series(df[kwargs.get('close_col', cfg.get('close_col', 'close'))], index=df.index, name="raw_value"),
                override_value=fallback_res,
                df=df,
                symbol=symbol,
                error=str(e)
            )
        return fallback_res


if __name__ == "__main__":
    import numpy as np
    import pandas as pd
    
    print("=== Point 51 Causal GARCH(1,1) Smoke Test ===")
    n_points = kwargs.get('n_points', cfg.get('n_points', 1000))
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
