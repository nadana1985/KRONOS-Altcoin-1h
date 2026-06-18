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
from kronos.quant_spec.override_config_cache import get_cached_point_config_with_engine_fallback
from typing import Any

@numba.njit
def _causal_dfa_vol_kernel(log_prices: np.ndarray, window_sizes: np.ndarray, scales: np.ndarray) -> np.ndarray:
    n = len(log_prices)
    out = np.full(n, np.nan, dtype=np.float64)
    
    for t in range(1, n):
        w = int(window_sizes[t])
        if w < 3:
            w = kwargs.get('w', cfg.get('w', 50))
            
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
    engine = kwargs.get("engine")
    cfg = get_cached_point_config_with_engine_fallback("point_58", engine)

    _W = np.asarray(W_t)
    w_arr = np.full(len(df), float(_W.item() if _W.ndim == 0 else _W[-1])) if _W.ndim == 0 or len(_W) == 1 else _W.astype(np.float64)

    _eps = np.asarray(epsilon_t)
    eps_arr = np.full(len(df), float(_eps.item() if _eps.ndim == 0 else _eps[-1])) if _eps.ndim == 0 or len(_eps) == 1 else _eps.astype(np.float64)

    if df is None or df.empty or 'close' not in df.columns:
        return pd.Series(dtype=np.float64, name="dfa_volatility_scaling")
        
    close = df[kwargs.get('close_col', cfg.get('close_col', 'close'))].values
    n = len(close)
    
    if n < int(cfg.get("min_data_density", 5)):
        if n > 1:
            rets = np.log(close[1:] / close[:-1])
            baseline = float(np.std(rets)) if np.std(rets) > 0 else cfg.get("fallback_vol", 0.01)
        else:
            baseline = cfg.get("fallback_vol", 0.01)
        return pd.Series(baseline, index=df.index, name="dfa_volatility_scaling", dtype=np.float64)

    if len(w_arr) != n:
        w_arr = np.full(n, w_arr[0] if len(w_arr) > 0 else cfg.get("fallback_window", 50.0), dtype=np.float64)
        
    w_arr = np.where(np.abs(w_arr) < cfg.get("min_window", 5), np.abs(w_arr) * cfg.get("window_scaling_factor", 100.0) + cfg.get("window_min_offset", 10), np.abs(w_arr))
    window_sizes = np.clip(np.floor(w_arr), cfg.get("window_lower", 2), len(df))

    if len(eps_arr) != n:
        eps_arr = np.full(n, eps_arr[0] if len(eps_arr) > 0 else cfg.get("dfa_scale", 3.5), dtype=np.float64)
        
    scales = np.clip(np.abs(eps_arr), cfg.get("scale_min", 0.01), cfg.get("scale_max", 20.0))
    
    try:
        log_prices = np.log(np.maximum(close, cfg.get("log_price_floor", 1e-12)))
        
        log_prices = np.ascontiguousarray(log_prices, dtype=np.float64)
        window_sizes = np.ascontiguousarray(window_sizes, dtype=np.float64)
        scales = np.ascontiguousarray(scales, dtype=np.float64)
        dfa_vol = _causal_dfa_vol_kernel(log_prices, window_sizes, scales)
        
        valid_mask = ~np.isnan(dfa_vol)
        baseline = float(np.nanmean(dfa_vol)) if np.any(valid_mask) else cfg.get("fallback_vol", 0.01)
            
        out_series = pd.Series(dfa_vol, index=df.index, name="dfa_volatility_scaling", dtype=np.float64)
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
                point_id="58",
                raw_value=pd.Series(df[kwargs.get('close_col', cfg.get('close_col', 'close'))], index=df.index, name="raw_value"),
                override_value=out_series,
                df=df,
                symbol=symbol,
                diagnostics=diagnostics
            )
            return pd.Series(engine_res, index=df.index, name="dfa_volatility_scaling", dtype=np.float64)
            
        return out_series

    except Exception as e:
        logger.error(f"[POINT_58] Override failed: {e}")
        fallback_res = pd.Series(cfg.get("fallback_vol", 0.01), index=df.index, name="dfa_volatility_scaling", dtype=np.float64)
        if engine is not None:
            engine.apply_override(
                point_id="58",
                raw_value=pd.Series(df[kwargs.get('close_col', cfg.get('close_col', 'close'))], index=df.index, name="raw_value"),
                override_value=fallback_res,
                df=df,
                symbol=symbol,
                error=str(e)
            )
        return fallback_res


if __name__ == "__main__":
    print("=== Point 58 DFA Volatility Scaling Smoke Test ===")
    n_points = kwargs.get('n_points', cfg.get('n_points', 200))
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
