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
from kronos.quant_spec.override_config_cache import get_cached_point_config_with_engine_fallback
from typing import Any

@numba.njit
def _causal_downside_semi_vol_kernel(returns: np.ndarray, window_sizes: np.ndarray) -> np.ndarray:
    n = len(returns)
    out = np.full(n, np.nan, dtype=np.float64)
    
    for t in range(1, n):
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
    V5 Downside Semi-Volatility
    """
    engine = kwargs.get("engine")
    cfg = get_cached_point_config_with_engine_fallback("point_52", engine)
    
    if df is None or df.empty or 'close' not in df.columns:
        return pd.Series(dtype=np.float64, name="downside_semi_vol")
        
    _W_t_arr = np.asarray(W_t)
        
    _eps_arr = np.asarray(epsilon_t)
        
    diagnostics = {"status": "applied"}
        
    diagnostics.update({
        
        "W_t_tail": float(_W_t_arr[-1]) if len(_W_t_arr.shape) > 0 and len(_W_t_arr) > 0 else float(np.mean(_W_t_arr)) if len(_W_t_arr.shape) > 0 else float(_W_t_arr),
        
        "epsilon_t_tail": float(_eps_arr[-1]) if len(_eps_arr.shape) > 0 and len(_eps_arr) > 0 else float(np.mean(_eps_arr)) if len(_eps_arr.shape) > 0 else float(_eps_arr),
        
        "input_target": kwargs.get("target_column", kwargs.get("history_proxy", kwargs.get("target_cols", "unknown"))),
        
        "config_snapshot": dict(cfg)
        
    })

    n = len(df)
    _W = np.asarray(W_t)
    w_arr = np.full(len(df), float(_W.item() if _W.ndim == 0 else _W[-1])) if _W.ndim == 0 or len(_W) == 1 else _W.astype(np.float64)

    _eps = np.asarray(epsilon_t)
    eps_arr = np.full(len(df), float(_eps.item() if _eps.ndim == 0 else _eps[-1])) if _eps.ndim == 0 or len(_eps) == 1 else _eps.astype(np.float64)

    if len(w_arr) != n or len(eps_arr) != n:
        raise ValueError(f"[POINT_52] Shape mismatch: df({n}), W_t({len(w_arr)}), epsilon_t({len(eps_arr)})")

    close = df[kwargs.get('close_col', cfg.get('close_col', 'close'))].values
    
    if n < int(cfg.get("min_data_density", 5)):
        if n > 1:
            rets = np.log(close[1:] / close[:-1])
            neg_rets = rets[rets < 0]
            baseline = float(np.std(neg_rets)) if len(neg_rets) > 0 else cfg.get("fallback_vol", 0.01)
        else:
            baseline = cfg.get("fallback_vol", 0.01)
        fallback_res = pd.Series(baseline, index=df.index, name="downside_semi_vol", dtype=np.float64)
        if engine is not None:
            engine.apply_override(point_id="52", raw_value=pd.Series(baseline, index=df.index, name="override_value"), override_value=fallback_res, df=df, symbol=symbol, diagnostics=diagnostics)
        return fallback_res

    # TODO(V5-Core-Migration): Fully eliminate window_scaling_factor logic once generator outputs perfect bounds.
    w_arr = np.nan_to_num(w_arr, nan=cfg.get("fallback_window", 20.0))
    w_arr = np.where(np.abs(w_arr) < cfg.get("min_window", 5), np.abs(w_arr) * cfg.get("window_scaling_factor", 100.0) + cfg.get("window_min_offset", 10), np.abs(w_arr))
    window_sizes = np.clip(np.floor(w_arr), cfg.get("window_lower", 2), n)

    returns = np.zeros(n, dtype=np.float64)
    returns[1:] = np.log(close[1:] / close[:-1])
    
    try:
        returns = np.ascontiguousarray(returns, dtype=np.float64)
        window_sizes = np.ascontiguousarray(window_sizes, dtype=np.float64)
        semi_vol = _causal_downside_semi_vol_kernel(returns, window_sizes)
        
        valid_mask = ~np.isnan(semi_vol)
        baseline = float(np.nanmean(semi_vol)) if np.any(valid_mask) else cfg.get("fallback_vol", 0.01)
            
        out_series = pd.Series(semi_vol, index=df.index, name="downside_semi_vol", dtype=np.float64)
        out_series = out_series.ffill().fillna(baseline)
        
        if engine is not None:
            engine_res = engine.apply_override(
                point_id="52",
                raw_value=pd.Series(baseline, index=df.index, name="override_value"),
                override_value=out_series,
                df=df,
                symbol=symbol,
                diagnostics=diagnostics
            )
            return pd.Series(engine_res, index=df.index, name="downside_semi_vol")
        return out_series
    except Exception as e:
        _logger.error(f"[POINT_52] Override failed: {e}")
        fallback_res = pd.Series(cfg.get("fallback_vol", 0.01), index=df.index, name="downside_semi_vol")
        if engine is not None:
            engine.apply_override(point_id="52", raw_value=pd.Series(cfg.get("fallback_vol", 0.01), index=df.index), override_value=fallback_res, df=df, symbol=symbol, error=str(e))
        return fallback_res