"""
KRONOS V5 SOVEREIGN ARCHITECTURE — Bias Override Point 74: "CUSUM Structural Break Detector"

Realigned to V5 standards:
- Parameter-free dynamic drivers (W_t, epsilon_t arrays)
- JIT Kernel Localization (@numba.njit) for recursive CUSUM state tracking
- Causal (t-1) slicing strictly observed
- Time-series return aligned to df.index
"""

from __future__ import annotations

import logging
import math
from typing import Any, Union

import numpy as np
import pandas as pd
from numba import njit
from kronos.quant_spec.override_config_cache import get_cached_point_config_with_engine_fallback

logger = logging.getLogger("kronos.bias_override.point_74")


@njit(cache=True)
def _causal_cusum_kernel(
    y_arr: np.ndarray,
    W_t_arr: np.ndarray,
    eps_arr: np.ndarray
) -> np.ndarray:
    """
    JIT-optimized causal recursive CUSUM Structural Break Detector.
    Tracks standardized return anomalies to detect significant regime shifts.
    """
    n = len(y_arr)
    out = np.zeros(n, dtype=np.float64)
    
    # Persistent recursive state variables
    S_pos = 0.0
    S_neg = 0.0
    
    # Standard CUSUM drift allowance (target threshold for standard deviations)
    target_drift = kwargs.get('target_drift', cfg.get('target_drift', 0.5))
    
    for t in range(n):
        lookback = int(W_t_arr[t])
        
        # Epsilon_t dictates the critical filter threshold value 'h'
        h = eps_arr[t]
        
        # Structural boundary check
        # We need 'lookback' elements before t-1 to establish the baseline regime
        if lookback < 2 or t <= lookback:
            out[t] = 0.0
            continue
            
        # CAUSALITY BARRIER: Operational isolation
        # To evaluate the anomaly at t-1, establish the baseline using strictly [t - 1 - lookback : t - 1]
        slice_baseline = y_arr[t - 1 - lookback : t - 1]
        
        # Pass 1: Baseline Mean
        mu = 0.0
        for i in range(lookback):
            mu += slice_baseline[i]
        mu /= lookback
        
        # Pass 2: Baseline Volatility
        var = 0.0
        for i in range(lookback):
            diff = slice_baseline[i] - mu
            var += diff * diff
        var /= (lookback - 1.0)
        
        sigma = math.sqrt(var) if var > 1e-12 else 1e-6
        
        # The latest observed event at t-1
        r_prev = y_arr[t - 1]
        
        # Standardize the event against the baseline
        z = (r_prev - mu) / sigma
        
        # CUSUM Recursive Equations
        S_pos = max(0.0, S_pos + z - target_drift)
        S_neg = min(0.0, S_neg + z + target_drift)
        
        # Threshold Check
        signal = 0.0
        if S_pos > h:
            signal = 1.0       # Positive Structural Break
            S_pos = 0.0        # Reset state upon break
        elif S_neg < -h:
            signal = -1.0      # Negative Structural Break
            S_neg = 0.0        # Reset state upon break
            
        # Store break signal ready for consumption at time t
        out[t] = signal
        
    return out


def compute_point_74_override(
    df: pd.DataFrame,
    W_t: np.ndarray,
    epsilon_t: np.ndarray,
    symbol: str = '',
    **kwargs: Any
) -> pd.Series:
    engine = kwargs.get("engine")
    cfg = get_cached_point_config_with_engine_fallback("point_74", engine)
    
    target_col = kwargs.get("target_col", "close")

    _W = np.asarray(W_t)
    w_arr = np.full(len(df), float(_W.item() if _W.ndim == 0 else _W[-1])) if _W.ndim == 0 or len(_W) == 1 else _W.astype(np.float64)

    _eps = np.asarray(epsilon_t)
    eps_arr = np.full(len(df), float(_eps.item() if _eps.ndim == 0 else _eps[-1])) if _eps.ndim == 0 or len(_eps) == 1 else _eps.astype(np.float64)

    if df.empty or target_col not in df.columns:
        return pd.Series(name="cusum_break_signal", dtype=np.float64)
        
    n = len(df)
    
    if len(w_arr) != n:
        w_arr = np.full(n, w_arr[0] if len(w_arr) > 0 else cfg.get("default_lookback", 100), dtype=np.float64)
    if len(eps_arr) != n:
        eps_arr = np.full(n, eps_arr[0] if len(eps_arr) > 0 else cfg.get("default_epsilon", 3.0), dtype=np.float64)

    try:
        returns_arr = pd.to_numeric(df[target_col], errors="coerce").pct_change().fillna(0.0).values
        
        returns_arr = np.ascontiguousarray(returns_arr, dtype=np.float64)
        W_t_arr = np.ascontiguousarray(w_arr, dtype=np.float64)
        eps_arr = np.ascontiguousarray(eps_arr, dtype=np.float64)
        
        cusum_signal_arr = _causal_cusum_kernel(
            y_arr=returns_arr,
            W_t_arr=W_t_arr,
            eps_arr=eps_arr
        )
        
        result_series = pd.Series(cusum_signal_arr, index=df.index, name="cusum_break_signal", dtype=np.float64)

        diagnostics = {"status": "applied"}
        diagnostics.update({
            "W_t_tail": float(w_arr[-1]) if len(w_arr) > 0 else None,
            "epsilon_t_tail": float(eps_arr[-1]) if len(eps_arr) > 0 else None,
            "input_target": target_col,
            "config_snapshot": dict(cfg)
        })

        if engine is not None:
            engine_res = engine.apply_override(
                point_id="74",
                raw_value=pd.Series(df[target_col], index=df.index, name="raw_value"),
                override_value=result_series,
                df=df,
                symbol=symbol,
                diagnostics=diagnostics
            )
            return pd.Series(engine_res, index=df.index, name="cusum_break_signal", dtype=np.float64)
            
        return result_series

    except Exception as e:
        logger.error(f"[POINT_74] Override failed: {e}")
        fallback_res = pd.Series(0.0, index=df.index, name="cusum_break_signal", dtype=np.float64)
        if engine is not None:
            engine.apply_override(
                point_id="74",
                raw_value=pd.Series(df[target_col], index=df.index, name="raw_value"),
                override_value=fallback_res,
                df=df,
                symbol=symbol,
                error=str(e)
            )
        return fallback_res


if __name__ == "__main__":
    print("=== Point 74 V5 CUSUM Structural Break Smoke Test ===")
    
    np.random.seed(74)
    n = kwargs.get('n', cfg.get('n', 1000))
    
    # Baseline normal regime
    rets = np.random.normal(0, 0.01, n)
    
    # Inject massive asymmetric drift shift (Structural Break at t=500)
    # The regime suddenly experiences heavy positive anomalous drift
    rets[500:520] += 0.035
    
    # Inject a secondary negative break at t=800
    rets[800:820] -= 0.035
    
    prices = 100 * np.exp(np.cumsum(rets))
    idx_dt = pd.date_range("2021-01-01", periods=n)
    df = pd.DataFrame({"close": prices}, index=idx_dt)
    
    # Execute Adapter
    # W_t = 100 (Establish 100 period baseline)
    # epsilon_t = 3.0 (CUSUM threshold 'h': requires roughly cumulative 3 stdev anomaly post-drift)
    break_signals = compute_point_74_override(df, W_t=100, epsilon_t=3.0, symbol="SYNTH")
    
    print("\nTotal Positive Breaks Detected:", (break_signals == 1.0).sum())
    print("Total Negative Breaks Detected:", (break_signals == -1.0).sum())
    
    # Verify exact causality and detection speed
    # Break started at 500. Let's see if a +1 signal appeared between 500 and 510.
    post_break_1 = break_signals.iloc[500:510]
    detected_pos = (post_break_1 == 1.0).any()
    
    post_break_2 = break_signals.iloc[800:810]
    detected_neg = (post_break_2 == -1.0).any()
    
    print(f"\nPositive break rapidly captured within window [500:510]: {detected_pos}")
    print(f"Negative break rapidly captured within window [800:810]: {detected_neg}")
    
    success = detected_pos and detected_neg
    print(f"\nOperational Check: Did CUSUM efficiently map structural boundaries? {success}")
