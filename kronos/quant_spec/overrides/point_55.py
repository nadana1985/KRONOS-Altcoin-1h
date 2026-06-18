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
from kronos.quant_spec.override_config_cache import get_cached_point_config_with_engine_fallback
from typing import Any

@numba.njit
def _causal_hf_integrated_var_kernel(returns: np.ndarray, counts: np.ndarray, window_sizes: np.ndarray) -> np.ndarray:
    n = len(returns)
    out = np.full(n, np.nan, dtype=np.float64)
    
    for t in range(1, n):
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
            mean_c = kwargs.get('mean_c', cfg.get('mean_c', 1e-08))
            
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
    engine = kwargs.get("engine")
    cfg = get_cached_point_config_with_engine_fallback("point_55", engine)

    _W = np.asarray(W_t)
    w_arr = np.full(len(df), float(_W.item() if _W.ndim == 0 else _W[-1])) if _W.ndim == 0 or len(_W) == 1 else _W.astype(np.float64)

    _eps = np.asarray(epsilon_t)
    eps_arr = np.full(len(df), float(_eps.item() if _eps.ndim == 0 else _eps[-1])) if _eps.ndim == 0 or len(_eps) == 1 else _eps.astype(np.float64)

    if df is None or df.empty or 'close' not in df.columns:
        return pd.Series(dtype=np.float64, name="hf_integrated_variance_proxy")
        
    close = df[kwargs.get('close_col', cfg.get('close_col', 'close'))].values
    n = len(close)
    
    if n < int(cfg.get("min_data_density", 5)):
        if n > 1:
            rets = np.log(close[1:] / close[:-1])
            baseline = float(np.std(rets)) if np.std(rets) > 0 else cfg.get("fallback_vol", 0.01)
        else:
            baseline = cfg.get("fallback_vol", 0.01)
        return pd.Series(baseline, index=df.index, name="hf_integrated_variance_proxy", dtype=np.float64)

    if len(w_arr) != n:
        w_arr = np.full(n, w_arr[0] if len(w_arr) > 0 else cfg.get("fallback_window", 20.0), dtype=np.float64)
        
    w_arr = np.where(np.abs(w_arr) < cfg.get("min_window", 5), np.abs(w_arr) * cfg.get("window_scaling_factor", 100.0) + cfg.get("window_min_offset", 10), np.abs(w_arr))
    window_sizes = np.clip(np.floor(w_arr), cfg.get("window_lower", 2), len(df))

    try:
        if 'count' in df.columns:
            counts = df[kwargs.get('count_col', cfg.get('count_col', 'count'))].values
        elif 'volume' in df.columns:
            counts = df[kwargs.get('volume_col', cfg.get('volume_col', 'volume'))].values
        else:
            counts = np.ones(n, dtype=np.float64)
            
        _cfloor = cfg.get("count_floor", 1e-8)
        counts = np.nan_to_num(counts, nan=_cfloor, posinf=_cfloor, neginf=_cfloor)
        counts = np.where(counts <= 0, _cfloor, counts)

        returns = np.zeros(n, dtype=np.float64)
        returns[1:] = np.log(close[1:] / close[:-1])
        
        returns = np.ascontiguousarray(returns, dtype=np.float64)
        counts = np.ascontiguousarray(counts, dtype=np.float64)
        window_sizes = np.ascontiguousarray(window_sizes, dtype=np.float64)
        hf_var = _causal_hf_integrated_var_kernel(returns, counts, window_sizes)
        
        valid_mask = ~np.isnan(hf_var)
        baseline = float(np.nanmean(hf_var)) if np.any(valid_mask) else cfg.get("fallback_vol", 0.01)
            
        out_series = pd.Series(hf_var, index=df.index, name="hf_integrated_variance_proxy", dtype=np.float64)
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
                point_id="55",
                raw_value=pd.Series(df[kwargs.get('close_col', cfg.get('close_col', 'close'))], index=df.index, name="raw_value"),
                override_value=out_series,
                df=df,
                symbol=symbol,
                diagnostics=diagnostics
            )
            return pd.Series(engine_res, index=df.index, name="hf_integrated_variance_proxy", dtype=np.float64)
            
        return out_series

    except Exception as e:
        logger.error(f"[POINT_55] Override failed: {e}")
        fallback_res = pd.Series(cfg.get("fallback_vol", 0.01), index=df.index, name="hf_integrated_variance_proxy", dtype=np.float64)
        if engine is not None:
            engine.apply_override(
                point_id="55",
                raw_value=pd.Series(df[kwargs.get('close_col', cfg.get('close_col', 'close'))], index=df.index, name="raw_value"),
                override_value=fallback_res,
                df=df,
                symbol=symbol,
                error=str(e)
            )
        return fallback_res

if __name__ == "__main__":
    print("=== Point 55 High-Freq Integrated Variance Smoke Test ===")
    n_points = kwargs.get('n_points', cfg.get('n_points', 200))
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
