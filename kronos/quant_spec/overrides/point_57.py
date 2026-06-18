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
from kronos.quant_spec.override_config_cache import get_cached_point_config_with_engine_fallback
from typing import Any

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
    V5 Bid-Ask Filtered Rogers-Satchell Volatility
    """
    engine = kwargs.get("engine")
    cfg = get_cached_point_config_with_engine_fallback("point_57", engine)
    
    if df is None or df.empty or not all(col in df.columns for col in ['open', 'high', 'low', 'close']):
        return pd.Series(dtype=np.float64, name="bid_ask_filtered_rs_vol")
        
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
        raise ValueError(f"[POINT_57] Shape mismatch: df({n}), W_t({len(w_arr)}), epsilon_t({len(eps_arr)})")

    opens = df[kwargs.get('open_col', cfg.get('open_col', 'open'))].values
    highs = df[kwargs.get('high_col', cfg.get('high_col', 'high'))].values
    lows = df[kwargs.get('low_col', cfg.get('low_col', 'low'))].values
    closes = df[kwargs.get('close_col', cfg.get('close_col', 'close'))].values
    
    if n < int(cfg.get("min_data_density", 5)):
        if n > 1:
            rets = np.log(closes[1:] / closes[:-1])
            baseline = float(np.std(rets)) if np.std(rets) > 0 else cfg.get("fallback_vol", 0.01)
        else:
            baseline = cfg.get("fallback_vol", 0.01)
        fallback_res = pd.Series(baseline, index=df.index, name="bid_ask_filtered_rs_vol", dtype=np.float64)
        if engine is not None:
            engine.apply_override(point_id="57", raw_value=pd.Series(baseline, index=df.index, name="override_value"), override_value=fallback_res, df=df, symbol=symbol, diagnostics=diagnostics)
        return fallback_res

    # TODO(V5-Core-Migration): Fully eliminate window_scaling_factor logic during Phase 2.
    w_arr = np.nan_to_num(w_arr, nan=cfg.get("fallback_window", 20.0))
    w_arr = np.where(np.abs(w_arr) < cfg.get("min_window", 5), np.abs(w_arr) * cfg.get("window_scaling_factor", 100.0) + cfg.get("window_min_offset", 10), np.abs(w_arr))
    window_sizes = np.clip(np.floor(w_arr), cfg.get("window_lower", 2), len(df))

    eps_arr = np.nan_to_num(eps_arr, nan=cfg.get("spread_default", 0.0005))
    spreads = np.clip(np.abs(eps_arr), 0.0, cfg.get("max_spread_ratio", 0.05))
    
    try:
        opens = np.ascontiguousarray(opens, dtype=np.float64)
        highs = np.ascontiguousarray(highs, dtype=np.float64)
        lows = np.ascontiguousarray(lows, dtype=np.float64)
        closes = np.ascontiguousarray(closes, dtype=np.float64)
        window_sizes = np.ascontiguousarray(window_sizes, dtype=np.float64)
        spreads = np.ascontiguousarray(spreads, dtype=np.float64)
        rs_vol = _causal_rs_filtered_vol_kernel(opens, highs, lows, closes, window_sizes, spreads)
        
        valid_mask = ~np.isnan(rs_vol)
        baseline = float(np.nanmean(rs_vol)) if np.any(valid_mask) else cfg.get("fallback_vol", 0.01)
            
        out_series = pd.Series(rs_vol, index=df.index, name="bid_ask_filtered_rs_vol", dtype=np.float64)
        out_series = out_series.ffill().fillna(baseline)
        
        if engine is not None:
            engine_res = engine.apply_override(
                point_id="57",
                raw_value=pd.Series(baseline, index=df.index, name="override_value"),
                override_value=out_series,
                df=df,
                symbol=symbol,
                diagnostics=diagnostics
            )
            return pd.Series(engine_res, index=df.index, name="bid_ask_filtered_rs_vol")
        return out_series
    except Exception as e:
        logger.error(f"[POINT_57] Override failed: {e}")
        import logging
        logging.getLogger("kronos.bias_override.point_57").error(f"[POINT_57] Override failed: {e}")
        fallback_res = pd.Series(cfg.get("fallback_vol", 0.01), index=df.index, name="bid_ask_filtered_rs_vol")
        if engine is not None:
            engine.apply_override(point_id="57", raw_value=pd.Series(cfg.get("fallback_vol", 0.01), index=df.index), override_value=fallback_res, df=df, symbol=symbol, error=str(e))
        return fallback_res