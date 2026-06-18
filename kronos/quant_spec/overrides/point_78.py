"""
KRONOS V5 SOVEREIGN ARCHITECTURE — Bias Override Point 78: "Volatility-Symmetric Triple-Barrier Labeling Engine"

Realigned to V5 standards:
- Parameter-free dynamic drivers (W_t, epsilon_t arrays)
- JIT Kernel Localization (@numba.njit) executing forward-path triple barrier checking
- Causal (t-1) slicing strictly observed for threshold volatility definitions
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

logger = logging.getLogger("kronos.bias_override.point_78")


@njit(cache=True)
def _triple_barrier_kernel(
    price_arr: np.ndarray,
    W_t_arr: np.ndarray,
    eps_arr: np.ndarray,
    vol_window: int = 50
) -> np.ndarray:
    """
    JIT-optimized Triple-Barrier Labeling mechanism.
    Evaluates strictly historical volatility to dynamically size symmetric horizontal stop-loss
    and profit-take thresholds, then scans forward to label the precise regime outcome natively.
    """
    n = len(price_arr)
    # Target Matrix: [label, ret_at_breach, bars_held]
    out = np.zeros((n, 3), dtype=np.float64)
    
    for t in range(n):
        horizon = int(W_t_arr[t])
        multiplier = eps_arr[t]
        
        # Structural boundary guard
        # Requires enough lookback to construct stable baseline historical volatility
        if t < vol_window or horizon < 1:
            out[t, 0] = 0.0
            out[t, 1] = 0.0
            out[t, 2] = 0.0
            continue
            
        # CAUSALITY BARRIER: Historical Volatility Estimation
        # Must only ingest information strictly terminating at t-1
        slice_p = price_arr[t - vol_window : t]
        
        # Manual Trailing standard deviation over the slice
        var_sum = 0.0
        mean_ret = 0.0
        
        for i in range(1, vol_window):
            ret = (slice_p[i] - slice_p[i-1]) / slice_p[i-1]
            mean_ret += ret
        mean_ret /= (vol_window - 1.0)
        
        for i in range(1, vol_window):
            ret = (slice_p[i] - slice_p[i-1]) / slice_p[i-1]
            diff = ret - mean_ret
            var_sum += diff * diff
            
        # Standard deviation normalized bounds
        vol = math.sqrt(var_sum / (vol_window - 2.0)) if var_sum > 0 else 1e-6
        
        # Execute Triple Barrier Formulation relative to standard price iteration point 't'
        p_t = price_arr[t]
        upper_barrier = p_t * (1.0 + multiplier * vol)
        lower_barrier = p_t * (1.0 - multiplier * vol)
        
        # End constraint bounds (Vertical Expiration Barrier)
        end_idx = min(t + horizon, n - 1)
        
        hit_label = 0.0
        hit_ret = 0.0
        bars_held = 0.0
        
        # FORWARD LABELING SCAN
        # Crucial: Evaluates strictly future data [t+1 : t+horizon] to capture exact class distribution
        for forward_t in range(t + 1, end_idx + 1):
            p_fwd = price_arr[forward_t]
            bars_held = float(forward_t - t)
            
            if p_fwd >= upper_barrier:
                hit_label = 1.0  # Horizontal Profit Barrier breached
                hit_ret = (p_fwd - p_t) / p_t
                break
            elif p_fwd <= lower_barrier:
                hit_label = -1.0 # Horizontal Loss Barrier breached
                hit_ret = (p_fwd - p_t) / p_t
                break
                
        # Vertical Expiration fallback behavior (No Horizontal Breach)
        if hit_label == 0.0 and bars_held > 0.0:
            p_end = price_arr[end_idx]
            hit_ret = (p_end - p_t) / p_t
            hit_label = 0.0  # Structural Trinary 'Neutral' Class
            
        out[t, 0] = hit_label
        out[t, 1] = hit_ret
        out[t, 2] = bars_held
        
    return out


def compute_point_78_override(
    df: pd.DataFrame,
    W_t: np.ndarray,
    epsilon_t: np.ndarray,
    symbol: str = '',
    **kwargs: Any
) -> pd.DataFrame:
    engine = kwargs.get("engine")
    cfg = get_cached_point_config_with_engine_fallback("point_78", engine)

    _W = np.asarray(W_t)
    w_arr = np.full(len(df), float(_W.item() if _W.ndim == 0 else _W[-1])) if _W.ndim == 0 or len(_W) == 1 else _W.astype(np.float64)

    _eps = np.asarray(epsilon_t)
    eps_arr = np.full(len(df), float(_eps.item() if _eps.ndim == 0 else _eps[-1])) if _eps.ndim == 0 or len(_eps) == 1 else _eps.astype(np.float64)

    if df.empty or "close" not in df.columns:
        return pd.DataFrame(columns=["label", "ret_at_breach", "bars_held"])
        
    n = len(df)
    
    if len(w_arr) != n:
        w_arr = np.full(n, w_arr[0] if len(w_arr) > 0 else cfg.get("default_horizon", 15), dtype=np.float64)
    if len(eps_arr) != n:
        eps_arr = np.full(n, eps_arr[0] if len(eps_arr) > 0 else cfg.get("default_multiplier", 2.0), dtype=np.float64)

    try:
        price_arr = pd.to_numeric(df[kwargs.get('close_col', cfg.get('close_col', 'close'))], errors="coerce").ffill().values
        price_arr = np.where(price_arr <= 0, cfg.get("min_price", 1e-6), price_arr)
        
        price_arr = np.ascontiguousarray(price_arr, dtype=np.float64)
        W_t_arr = np.ascontiguousarray(w_arr, dtype=np.float64)
        eps_arr = np.ascontiguousarray(eps_arr, dtype=np.float64)
        
        tb_matrix = _triple_barrier_kernel(
            price_arr=price_arr,
            W_t_arr=W_t_arr,
            eps_arr=eps_arr,
            vol_window=cfg.get("vol_window", 50)
        )
        
        result_df = pd.DataFrame(tb_matrix, index=df.index, columns=["label", "ret_at_breach", "bars_held"])

        diagnostics = {"status": "applied"}
        diagnostics.update({
            "W_t_tail": float(w_arr[-1]) if len(w_arr) > 0 else None,
            "epsilon_t_tail": float(eps_arr[-1]) if len(eps_arr) > 0 else None,
            "input_target": "close",
            "config_snapshot": dict(cfg)
        })

        if engine is not None:
            engine_res = engine.apply_override(
                point_id="78",
                raw_value=pd.Series(df[kwargs.get('close_col', cfg.get('close_col', 'close'))], index=df.index, name="raw_value"),
                override_value=result_df,
                df=df,
                symbol=symbol,
                diagnostics=diagnostics
            )
            return pd.DataFrame(engine_res, index=df.index, columns=["label", "ret_at_breach", "bars_held"])
            
        return result_df

    except Exception as e:
        logger.error(f"[POINT_78] Override failed: {e}")
        fallback_res = pd.DataFrame(0.0, index=df.index, columns=["label", "ret_at_breach", "bars_held"])
        if engine is not None:
            engine.apply_override(
                point_id="78",
                raw_value=pd.Series(df[kwargs.get('close_col', cfg.get('close_col', 'close'))], index=df.index, name="raw_value"),
                override_value=fallback_res,
                df=df,
                symbol=symbol,
                error=str(e)
            )
        return fallback_res


if __name__ == "__main__":
    print("=== Point 78 V5 Triple-Barrier Labeling Smoke Test ===")
    
    np.random.seed(78)
    n = kwargs.get('n', cfg.get('n', 1000))
    
    # Synthesize price sequence featuring varying volatility
    rets = np.random.normal(0, 0.015, n)
    
    # Inject an absolute bullish momentum tear targeting horizontal upper boundaries
    rets[600:615] = 0.04
    
    # Inject a vicious drawdown triggering horizontal lower boundaries
    rets[800:810] = -0.05
    
    prices = 100 * np.exp(np.cumsum(rets))
    idx_dt = pd.date_range("2021-01-01", periods=n)
    df = pd.DataFrame({"close": prices}, index=idx_dt)
    
    # Execute Adapter
    # W_t (Vertical Expiration) = 15 bars forward
    # epsilon_t (Horizontal Target Volatility Scaling) = 2.0x standard deviations
    tb_results = compute_point_78_override(df, W_t=15, epsilon_t=2.0, symbol="SYNTH_TB_TEST")
    
    labels = tb_results[kwargs.get('label_col', cfg.get('label_col', 'label'))]
    
    # Test Space Boundary Distribution
    dist = labels.value_counts().to_dict()
    
    print("\n--- Discrete Target Labeling Distribution ---")
    print(f"Positive Triggers (+1): {dist.get(1.0, 0)}")
    print(f"Negative Triggers (-1): {dist.get(-1.0, 0)}")
    print(f"Neutral Expirations (0): {dist.get(0.0, 0)}")
    
    # Analyze Specific Injection Zones
    # The absolute momentum run starting around t=600 should yield heavily positive mapping
    momentum_segment = labels.iloc[590:600]
    # The massive drawdown starting around t=800 should force negative label mapping prior to it
    drawdown_segment = labels.iloc[790:800]
    
    print("\n--- Structural Edge Mapping Effectiveness ---")
    print(f"Post-600 Bull Matrix contains +1 class? {(momentum_segment == 1.0).any()}")
    print(f"Post-800 Bear Matrix contains -1 class? {(drawdown_segment == -1.0).any()}")
    
    # Verification condition
    valid_space = all(v in [-1.0, 0.0, 1.0] for v in labels.unique() if not pd.isna(v))
    success = valid_space and (dist.get(1.0, 0) > 0) and (dist.get(-1.0, 0) > 0)
    
    print(f"\nOperational Check: Did algorithm strictly bind bounds inside trinary label distribution accurately? {success}")
