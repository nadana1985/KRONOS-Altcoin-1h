"""
KRONOS V5 SOVEREIGN ARCHITECTURE — Bias Override Point 61: "Normal Distribution Assumptions"

Manual description:
  "Assuming altcoin returns follow a symmetric normal distribution leads to severe model underestimations of downside risk."

Quant replacement:
  "Extreme Value Theory (EVT) Generalized Pareto Distribution (GPD). Parameterize distribution tails using GPD parameters."

Realigned to V5 standards:
- JIT Kernel Localization (@numba.njit)
- Causal (t-1) slicing
- Time-series return aligned to df.index
- Upstream drivers (W_t, epsilon_t) replace static configs
"""

from __future__ import annotations

import logging
from typing import Dict, Optional

import numpy as np
import pandas as pd
from numba import njit

from kronos.quant_spec.bias_override_engine import BiasOverrideEngine
from kronos.quant_spec.override_config_cache import get_cached_point_config_with_engine_fallback

logger = logging.getLogger("kronos.bias_override.point_61")


@njit(cache=True)
def _causal_evt_gpd_kernel(
    close_arr: np.ndarray,
    threshold_quantile: float,
    window: int,
    baseline_vol: float
) -> np.ndarray:
    """
    JIT-optimized, causal rolling EVT GPD tail risk estimator.
    Causality barrier: Computes using [t-window : t] which only includes data up to t-1.
    """
    n = len(close_arr)
    out = np.full(n, baseline_vol, dtype=np.float64)
    
    if n < window + 1:
        return out
        
    for t in range(window + 1, n):
        # Causality barrier: slice ends at t, meaning last element is at t-1
        slice_t = close_arr[t - window : t]
        
        # Calculate returns
        rets = np.zeros(window - 1, dtype=np.float64)
        for i in range(1, window):
            if slice_t[i-1] != 0:
                rets[i-1] = (slice_t[i] - slice_t[i-1]) / slice_t[i-1]
            else:
                rets[i-1] = 0.0
                
        # Extreme Value Theory Focuses on the downside (negative returns)
        neg_rets = -rets
        
        # Calculate threshold using quantile
        sorted_rets = np.sort(neg_rets)
        idx = int(threshold_quantile * len(sorted_rets))
        if idx >= len(sorted_rets):
            idx = len(sorted_rets) - 1
        threshold = sorted_rets[idx]
        
        # Extract exceedances
        exceedances_count = 0
        for r in neg_rets:
            if r > threshold:
                exceedances_count += 1
                
        if exceedances_count < 2:
            out[t] = out[t-1]
            continue
            
        exceed_arr = np.zeros(exceedances_count, dtype=np.float64)
        ex_idx = 0
        for r in neg_rets:
            if r > threshold:
                exceed_arr[ex_idx] = r - threshold
                ex_idx += 1
                
        # Simplified moment-based GPD scale proxy for tail volatility
        mean_ex = np.mean(exceed_arr)
        var_ex = np.var(exceed_arr)
        
        if mean_ex == 0 or var_ex == 0:
            out[t] = out[t-1]
            continue
            
        # Tail vol estimate from GPD moments proxy
        tail_vol = np.sqrt(var_ex + mean_ex**2)
        if np.isnan(tail_vol) or tail_vol <= 0:
            out[t] = out[t-1]
        else:
            out[t] = tail_vol
            
    return out


def compute_point_61_override(
    df: pd.DataFrame,
    W_t: np.ndarray,
    epsilon_t: np.ndarray,
    symbol: str = '',
    **kwargs: Any
) -> pd.Series:
    engine = kwargs.get("engine")
    cfg = get_cached_point_config_with_engine_fallback("point_61", engine)
    
    _W = np.asarray(W_t)
    w_arr = np.full(len(df), float(_W.item() if _W.ndim == 0 else _W[-1])) if _W.ndim == 0 or len(_W) == 1 else _W.astype(np.float64)

    _eps = np.asarray(epsilon_t)
    eps_arr = np.full(len(df), float(_eps.item() if _eps.ndim == 0 else _eps[-1])) if _eps.ndim == 0 or len(_eps) == 1 else _eps.astype(np.float64)
        
    raw_vol = kwargs.get("raw_vol", None)
    baseline_fallback = cfg.get("fallback_tail_vol", 0.02)
    
    if df is None or df.empty or "close" not in df.columns:
        logger.warning(f"[POINT_61] Missing 'close' in df for {symbol}. Returning fallback.")
        return raw_vol if isinstance(raw_vol, pd.Series) else pd.Series(baseline_fallback, dtype=np.float64, name="evt_gpd_tail_vol")
        
    n = len(df)
    c = df[kwargs.get('close_col', cfg.get('close_col', 'close'))].values
    
    if len(w_arr) != n:
        w_arr = np.full(n, w_arr[0] if len(w_arr) > 0 else cfg.get("default_threshold_quantile", 0.95), dtype=np.float64)
    if len(eps_arr) != n:
        eps_arr = np.full(n, eps_arr[0] if len(eps_arr) > 0 else cfg.get("default_window", 100.0), dtype=np.float64)
        
    w_tail = float(w_arr[-1]) if len(w_arr) > 0 else cfg.get("default_threshold_quantile", 0.95)
    eps_tail = int(eps_arr[-1]) if len(eps_arr) > 0 else int(cfg.get("default_window", 100))

    try:
        c = np.ascontiguousarray(c, dtype=np.float64)
        tail_vol_arr = _causal_evt_gpd_kernel(
            close_arr=c,
            threshold_quantile=w_tail,
            window=eps_tail,
            baseline_vol=baseline_fallback
        )
        
        tail_vol_series = pd.Series(tail_vol_arr, index=df.index, name="evt_gpd_tail_vol", dtype=np.float64)
        
        diagnostics = {"status": "applied"}
        diagnostics.update({
            "W_t_tail": w_tail,
            "epsilon_t_tail": eps_tail,
            "input_target": "close",
            "config_snapshot": dict(cfg)
        })

        if engine is not None:
            engine_res = engine.apply_override(
                point_id="61",
                raw_value=pd.Series(df[kwargs.get('close_col', cfg.get('close_col', 'close'))], index=df.index, name="raw_value"),
                override_value=tail_vol_series,
                df=df,
                symbol=symbol,
                diagnostics=diagnostics
            )
            return pd.Series(engine_res, index=df.index, name="evt_gpd_tail_vol", dtype=np.float64)
            
        return tail_vol_series

    except Exception as e:
        logger.error(f"[POINT_61] Override failed: {e}")
        fallback_res = raw_vol if isinstance(raw_vol, pd.Series) else pd.Series(baseline_fallback, index=df.index, name="evt_gpd_tail_vol", dtype=np.float64)
        if engine is not None:
            engine.apply_override(
                point_id="61",
                raw_value=pd.Series(df[kwargs.get('close_col', cfg.get('close_col', 'close'))], index=df.index, name="raw_value"),
                override_value=fallback_res,
                df=df,
                symbol=symbol,
                error=str(e)
            )
        return fallback_res


if __name__ == "__main__":
    print("=== Point 61 V5 EVT GPD Smoke ===")
    n = kwargs.get('n', cfg.get('n', 200))
    rng = np.random.default_rng(61)
    rets = rng.normal(0.0005, 0.006, n)
    rets[100:120] = rng.normal(-0.05, 0.03, 20)
    c = 100 * np.exp(np.cumsum(rets))
    
    idx = pd.date_range("2020-01-01", periods=n)
    df = pd.DataFrame({"close": c}, index=idx)
    raw_vol = pd.Series(0.01, index=idx, name="override_value")
    
    final_series = compute_point_61_override(raw_vol, df, "TEST61", W_t=0.95, epsilon_t=50)
    print("Tail Results:")
    print(final_series.tail(20))
