"""
KRONOS V5 SOVEREIGN ARCHITECTURE — Bias Override Point 93: "Microstructure Latency Arbitrage Guard"

Realigned to V5 standards:
- Parameter-free dynamic threshold tracking target boundaries using W_t (Rolling queue variance windows natively) and epsilon_t (Dynamic threshold latency cutoff directly targeting exponential boundaries seamlessly).
- JIT Kernel Localization (@numba.njit) manipulating explicit microburst tracking limit equations natively bypassing standard SciPy distribution arrays correctly generating high-speed bounds.
- Causal (t-1) historical subset boundaries explicitly isolating tracking sequences isolating strictly zero temporal crossover cleanly.
- Explicit pd.Series arrays dynamically mapping probability density metrics natively strictly bound completely to df.index cleanly identically securely.
"""

from __future__ import annotations

import logging
import math
from typing import Any, Union

import numpy as np
import pandas as pd
from numba import njit
from kronos.quant_spec.override_config_cache import get_cached_point_config_with_engine_fallback

logger = logging.getLogger("kronos.bias_override.point_93")


@njit(cache=True)
def _latency_guard_kernel(
    ts_arr: np.ndarray,
    W_t_arr: np.ndarray,
    eps_arr: np.ndarray
) -> np.ndarray:
    """
    JIT-optimized Microstructure Network Latency Jitter extraction limit cleanly mathematically structurally.
    Calculates execution rolling timestamp distributions tracking bounds naturally evaluating informed
    latency arbitrage toxicity tracking probabilities securely explicitly seamlessly.
    """
    n = len(ts_arr)
    out = np.zeros(n, dtype=np.float64)
    
    # Pre-compute explicit instantaneous sequential timestamp deltas tracking safely limits efficiently natively.
    delta_t = np.zeros(n, dtype=np.float64)
    for i in range(1, n):
        diff = ts_arr[i] - ts_arr[i-1]
        delta_t[i] = diff if diff > 0.0 else 0.0
        
    for t in range(n):
        lookback = int(W_t_arr[t])
        
        # Limit boundary multiplier matrix ceiling target tracking explicitly safely mapping dynamically.
        cutoff = eps_arr[t]
        
        if lookback < 2 or t < lookback:
            continue
            
        # CAUSALITY BARRIER: Evaluate exactly trailing target properties executing accurately terminating at strictly t-1.
        slice_dt = delta_t[t - lookback : t]
        
        # Iteration 1: Mean Arrival Delay
        dt_mean = 0.0
        for i in range(lookback):
            dt_mean += slice_dt[i]
        dt_mean /= float(lookback)
        
        # Iteration 2: Arrival Delay Variance (Network Jitter Proxy)
        dt_var = 0.0
        for i in range(lookback):
            diff = slice_dt[i] - dt_mean
            dt_var += diff * diff
        dt_var /= float(lookback - 1.0)
        
        sigma_dt = math.sqrt(dt_var)
        
        # Iteration 3: Determine Explicit Toxic Probability bounds mapping limits correctly explicitly naturally safely natively
        if cutoff <= 0.0:
            cutoff = kwargs.get('cutoff', cfg.get('cutoff', 1e-06))
            
        # Evaluates informed toxic execution presence directly via structural continuous probabilities natively
        # P(Toxic) = 1 - exp(-sigma_dt / cutoff)
        # When jitter is low -> Probability approaches 0.
        # When jitter explodes (Microbursts) -> Probability approaches 1.
        
        prob_toxic = 1.0 - math.exp(-sigma_dt / cutoff)
        
        out[t] = prob_toxic
        
    return out


def compute_point_93_override(
    df: pd.DataFrame,
    W_t: np.ndarray,
    epsilon_t: np.ndarray,
    symbol: str = '',
    **kwargs: Any
) -> pd.Series:
    """
    V5 Microstructure Latency Arbitrage Guard.
    """
    engine = kwargs.get("engine")
    cfg = get_cached_point_config_with_engine_fallback("point_93", engine)
    
    timestamp_col = kwargs.get("timestamp_col", cfg.get("timestamp_col", "timestamp_ms"))
    if df is None or df.empty:
        return pd.Series(name="latency_arbitrage_guard", dtype=np.float64)
        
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
        raise ValueError(f"[POINT_93] Shape mismatch: df({n}), W_t({len(w_arr)}), epsilon_t({len(eps_arr)})")
        
    try:
        if timestamp_col in df.columns:
            ts_arr = pd.to_numeric(df[timestamp_col], errors="coerce").fillna(0.0).values
        else:
            if pd.api.types.is_datetime64_any_dtype(df.index):
                ts_arr = df.index.view(np.int64) / cfg.get("ns_to_ms_divisor", 1_000_000.0)
            else:
                ts_arr = np.arange(n, dtype=np.float64) * cfg.get("dummy_ts_step_ms", 10.0)
                
        ts_arr = np.ascontiguousarray(ts_arr, dtype=np.float64)
        W_t_arr = np.ascontiguousarray(w_arr, dtype=np.float64)
        eps_arr_contig = np.ascontiguousarray(eps_arr, dtype=np.float64)
        
        latency_guard_arr = _latency_guard_kernel(
            ts_arr=ts_arr,
            W_t_arr=W_t_arr,
            eps_arr=eps_arr_contig
        )
        
        result_series = pd.Series(latency_guard_arr, index=df.index, name="latency_arbitrage_guard")
        
        if engine is not None:
            engine_res = engine.apply_override(
                point_id="93",
                raw_value=pd.Series(0.0, index=df.index, name="override_value"),
                override_value=result_series,
                df=df,
                symbol=symbol,
                diagnostics=diagnostics
            )
            return pd.Series(engine_res, index=df.index, name="latency_arbitrage_guard")
            
        return result_series
    except Exception as e:
        logger.error(f"[POINT_93] Override failed: {e}")
        fallback_res = pd.Series(0.0, index=df.index, name="latency_arbitrage_guard")
        if engine is not None:
            engine.apply_override(
                point_id="93",
                raw_value=pd.Series(0.0, index=df.index, name="override_value"),
                override_value=fallback_res,
                df=df,
                symbol=symbol,
                error=str(e)
            )
        return fallback_res
