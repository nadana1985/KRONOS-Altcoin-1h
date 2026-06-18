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
from kronos.quant_spec.override_config_cache import get_cached_point_config_with_engine_fallback
from typing import Any

@numba.njit
def _causal_hurst_adaptive_lambda(returns: np.ndarray, window_sizes: np.ndarray, base_lambdas: np.ndarray) -> np.ndarray:
    n = len(returns)
    out = np.full(n, np.nan, dtype=np.float64)
    
    for t in range(1, n):
        w = int(window_sizes[t])
        if w < 5:
            w = kwargs.get('w', cfg.get('w', 50))
            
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
        if lam < 0.01: lam = kwargs.get('lam', cfg.get('lam', 0.01))
        if lam > 0.99: lam = kwargs.get('lam', cfg.get('lam', 0.99))
        
        out[t] = lam
        
    return out

def compute_point_59_override(
    df: pd.DataFrame,
    W_t: np.ndarray,
    epsilon_t: np.ndarray,
    symbol: str = '',
    **kwargs: Any
) -> pd.Series:
    engine = kwargs.get("engine")
    cfg = get_cached_point_config_with_engine_fallback("point_59", engine)

    _W = np.asarray(W_t)
    w_arr = np.full(len(df), float(_W.item() if _W.ndim == 0 else _W[-1])) if _W.ndim == 0 or len(_W) == 1 else _W.astype(np.float64)

    _eps = np.asarray(epsilon_t)
    eps_arr = np.full(len(df), float(_eps.item() if _eps.ndim == 0 else _eps[-1])) if _eps.ndim == 0 or len(_eps) == 1 else _eps.astype(np.float64)

    if df is None or df.empty or 'close' not in df.columns:
        return pd.Series(dtype=np.float64, name="hurst_adaptive_memory")
        
    close = df[kwargs.get('close_col', cfg.get('close_col', 'close'))].values
    n = len(close)
    
    if n < int(cfg.get("min_data_density", 5)):
        baseline = cfg.get("fallback_lambda", 0.1)
        return pd.Series(baseline, index=df.index, name="hurst_adaptive_memory", dtype=np.float64)

    if len(w_arr) != n:
        w_arr = np.full(n, w_arr[0] if len(w_arr) > 0 else cfg.get("fallback_window", 50.0), dtype=np.float64)
        
    w_arr = np.where(np.abs(w_arr) < cfg.get("min_window", 5), np.abs(w_arr) * cfg.get("window_scaling_factor", 100.0) + cfg.get("window_min_offset", 10), np.abs(w_arr))
    window_sizes = np.clip(np.floor(w_arr), cfg.get("window_lower", 2), len(df))

    if len(eps_arr) != n:
        eps_arr = np.full(n, eps_arr[0] if len(eps_arr) > 0 else cfg.get("base_lambda", 0.1), dtype=np.float64)
        
    base_lambdas = np.clip(np.abs(eps_arr), cfg.get("min_lambda", 0.01), cfg.get("max_lambda", 0.5))

    try:
        returns = np.zeros(n, dtype=np.float64)
        returns[1:] = np.log(close[1:] / close[:-1])
        
        returns = np.ascontiguousarray(returns, dtype=np.float64)
        window_sizes = np.ascontiguousarray(window_sizes, dtype=np.float64)
        base_lambdas = np.ascontiguousarray(base_lambdas, dtype=np.float64)
        adaptive_lambda = _causal_hurst_adaptive_lambda(returns, window_sizes, base_lambdas)
        
        valid_mask = ~np.isnan(adaptive_lambda)
        baseline = float(np.nanmean(adaptive_lambda)) if np.any(valid_mask) else cfg.get("fallback_lambda", 0.1)
            
        out_series = pd.Series(adaptive_lambda, index=df.index, name="hurst_adaptive_memory", dtype=np.float64)
        out_series = out_series.ffill().fillna(baseline)

        diagnostics = {"status": "applied"}
        diagnostics.update({
            "W_t_tail": float(w_arr[-1]) if len(w_arr) > 0 else None,
            "epsilon_t_tail": float(eps_arr[-1]) if len(eps_arr) > 0 else None,
            "input_target": "close",
            "config_snapshot": dict(cfg)
        })

        if engine is not None:
            engine_res = engine.apply_override(
                point_id="59",
                raw_value=pd.Series(df[kwargs.get('close_col', cfg.get('close_col', 'close'))], index=df.index, name="raw_value"),
                override_value=out_series,
                df=df,
                symbol=symbol,
                diagnostics=diagnostics
            )
            return pd.Series(engine_res, index=df.index, name="hurst_adaptive_memory", dtype=np.float64)
            
        return out_series

    except Exception as e:
        logger.error(f"[POINT_59] Override failed: {e}")
        fallback_res = pd.Series(cfg.get("fallback_lambda", 0.1), index=df.index, name="hurst_adaptive_memory", dtype=np.float64)
        if engine is not None:
            engine.apply_override(
                point_id="59",
                raw_value=pd.Series(df[kwargs.get('close_col', cfg.get('close_col', 'close'))], index=df.index, name="raw_value"),
                override_value=fallback_res,
                df=df,
                symbol=symbol,
                error=str(e)
            )
        return fallback_res


if __name__ == "__main__":
    print("=== Point 59 Hurst-Adaptive Memory Smoke Test ===")
    n_points = kwargs.get('n_points', cfg.get('n_points', 200))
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
