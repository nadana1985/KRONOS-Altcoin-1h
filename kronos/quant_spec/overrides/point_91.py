"""
KRONOS V5 SOVEREIGN ARCHITECTURE — Bias Override Point 91: "Dynamic Pre-Trade Impact Calibration"

Realigned to V5 standards:
- Parameter-free dynamic evaluation targeting trailing limit mapping purely using W_t (Rolling volume limits) and epsilon_t (Volatility scalar penalties natively).
- JIT Kernel Localization (@numba.njit) natively mapping exact J-Shaped continuous cost evaluations targeting explicit power limits correctly bypassing external math structures.
- Causal (t-1) subset bounds strictly guaranteeing entirely that moving average structural volumes evaluate limits terminating purely at explicitly defined historical matrices.
- Rank matrices mapped uniformly evaluating explicit order impact targets evaluating directly matching df.index perfectly.
"""

from __future__ import annotations

import logging
import math
from typing import Any, Union

import numpy as np
import pandas as pd
from numba import njit
from kronos.quant_spec.override_config_cache import get_cached_point_config_with_engine_fallback

logger = logging.getLogger("kronos.bias_override.point_91")


@njit(cache=True)
def _pre_trade_impact_kernel(
    close_arr: np.ndarray,
    volume_arr: np.ndarray,
    order_arr: np.ndarray,
    W_t_arr: np.ndarray,
    eps_arr: np.ndarray
) -> np.ndarray:
    """
    JIT-optimized Pre-Trade Dynamic Cost function calculating purely structural targets safely.
    Extracts continuous J-shaped evaluations explicitly estimating non-linear market limits cleanly.
    """
    n = len(close_arr)
    out = np.zeros(n, dtype=np.float64)
    
    for t in range(n):
        lookback = int(W_t_arr[t])
        
        # Structural Penalty Multiplier natively limits parameters mapping targets explicitly
        penalty = eps_arr[t]
        
        # Matrix Boundary limits explicitly safeguarding arrays explicitly
        if lookback < 2 or t < lookback:
            continue
            
        # CAUSALITY BARRIER: Execution strictly uses volumes / returns exclusively mapped securely up to t-1
        slice_c = close_arr[t - lookback : t]
        slice_v = volume_arr[t - lookback : t]
        
        # Iteration 1: Extract True Historical Structural Volatility securely cleanly
        s_mean = 0.0
        for i in range(1, lookback):
            ret = (slice_c[i] - slice_c[i-1]) / slice_c[i-1] if slice_c[i-1] != 0.0 else 0.0
            s_mean += ret
        s_mean /= float(lookback - 1)
        
        s_var = 0.0
        for i in range(1, lookback):
            ret = (slice_c[i] - slice_c[i-1]) / slice_c[i-1] if slice_c[i-1] != 0.0 else 0.0
            diff = ret - s_mean
            s_var += diff * diff
        s_var /= float(lookback - 1)
        
        sigma = math.sqrt(s_var)
        
        # Iteration 2: Extract True Structural Average Daily Volume (ADV) natively cleanly
        v_mean = 0.0
        for i in range(lookback):
            v_mean += slice_v[i]
        v_mean /= float(lookback)
        
        # Singularity limit safely avoiding extreme faults tracking matrix sizes seamlessly
        if v_mean < 1e-12:
            v_mean = kwargs.get('v_mean', cfg.get('v_mean', 1e-12))
            
        # Iteration 3: Determine Explicit Execution Target Size natively securely
        q = order_arr[t]
        if q <= 0.0:
            # Native fallback implicitly assumes purely testing 1% of standard volume limits natively cleanly
            q = v_mean * 0.01
            
        # Iteration 4: Evaluate J-Shaped Pre-Trade Costs explicitly mapping explicitly 
        # Kyle's Lambda Native Equivalent = (sigma / V_avg)
        kyle_lambda = sigma / v_mean
        
        # Cost Function limit seamlessly tracing bounds (Penalty * Lambda * Order^(3/2)) natively
        impact = penalty * kyle_lambda * (q ** 1.5)
        
        out[t] = impact
        
    return out


def compute_point_91_override(
    df: pd.DataFrame,
    W_t: np.ndarray,
    epsilon_t: np.ndarray,
    symbol: str = '',
    **kwargs: Any
) -> pd.Series:
    engine = kwargs.get("engine")
    cfg = get_cached_point_config_with_engine_fallback("point_91", engine)
    
    close_col = kwargs.get("close_col", "close")
    volume_col = kwargs.get("volume_col", "volume")
    order_size_col = kwargs.get("order_size_col", "order_size")

    _W = np.asarray(W_t)
    w_arr = np.full(len(df), float(_W.item() if _W.ndim == 0 else _W[-1])) if _W.ndim == 0 or len(_W) == 1 else _W.astype(np.float64)

    _eps = np.asarray(epsilon_t)
    eps_arr = np.full(len(df), float(_eps.item() if _eps.ndim == 0 else _eps[-1])) if _eps.ndim == 0 or len(_eps) == 1 else _eps.astype(np.float64)

    if df.empty or close_col not in df.columns or volume_col not in df.columns:
        return pd.Series(name="dynamic_pre_trade_impact", dtype=np.float64)
        
    n = len(df)
    
    if len(w_arr) != n:
        w_arr = np.full(n, w_arr[0] if len(w_arr) > 0 else cfg.get("default_lookback", 20), dtype=np.float64)
    if len(eps_arr) != n:
        eps_arr = np.full(n, eps_arr[0] if len(eps_arr) > 0 else cfg.get("default_epsilon", 10.0), dtype=np.float64)

    try:
        close_arr = pd.to_numeric(df[close_col], errors="coerce").fillna(0.0).values
        volume_arr = pd.to_numeric(df[volume_col], errors="coerce").fillna(0.0).values
        
        if order_size_col in df.columns:
            order_arr = pd.to_numeric(df[order_size_col], errors="coerce").fillna(0.0).values
        else:
            order_arr = np.zeros(n, dtype=np.float64)
            
        close_arr = np.ascontiguousarray(close_arr, dtype=np.float64)
        volume_arr = np.ascontiguousarray(volume_arr, dtype=np.float64)
        order_arr = np.ascontiguousarray(order_arr, dtype=np.float64)
        W_t_arr = np.ascontiguousarray(w_arr, dtype=np.float64)
        eps_arr = np.ascontiguousarray(eps_arr, dtype=np.float64)
        
        impact_arr = _pre_trade_impact_kernel(
            close_arr=close_arr,
            volume_arr=volume_arr,
            order_arr=order_arr,
            W_t_arr=W_t_arr,
            eps_arr=eps_arr
        )
        
        result_series = pd.Series(impact_arr, index=df.index, name="dynamic_pre_trade_impact", dtype=np.float64)

        diagnostics = {"status": "applied"}
        diagnostics.update({
            "W_t_tail": float(w_arr[-1]) if len(w_arr) > 0 else None,
            "epsilon_t_tail": float(eps_arr[-1]) if len(eps_arr) > 0 else None,
            "input_target": f"{close_col}_{volume_col}",
            "config_snapshot": dict(cfg)
        })

        if engine is not None:
            engine_res = engine.apply_override(
                point_id="91",
                raw_value=pd.Series(df[close_col], index=df.index, name="raw_value"),
                override_value=result_series,
                df=df,
                symbol=symbol,
                diagnostics=diagnostics
            )
            return pd.Series(engine_res, index=df.index, name="dynamic_pre_trade_impact", dtype=np.float64)
            
        return result_series

    except Exception as e:
        logger.error(f"[POINT_91] Override failed: {e}")
        fallback_res = pd.Series(0.0, index=df.index, name="dynamic_pre_trade_impact", dtype=np.float64)
        if engine is not None:
            engine.apply_override(
                point_id="91",
                raw_value=pd.Series(df[close_col], index=df.index, name="raw_value"),
                override_value=fallback_res,
                df=df,
                symbol=symbol,
                error=str(e)
            )
        return fallback_res


if __name__ == "__main__":
    print("=== Point 91 V5 Dynamic Pre-Trade Impact Smoke Test ===")
    
    np.random.seed(91)
    n = kwargs.get('n', cfg.get('n', 1000))
    
    # 1. Base Liquid Regime (T=0 to T=500): Quiet, highly liquid, massive volume target arrays safely explicitly natively.
    quiet_returns = np.random.normal(0, 0.002, 500)
    quiet_volume = np.random.normal(1_000_000, 50_000, 500)
    
    # 2. Illiquid Crash Regime (T=500 to T=1000): Severe extreme volatility and critically low volume target liquidity holes.
    crash_returns = np.random.normal(0, 0.03, 500)
    crash_volume = np.random.normal(100_000, 10_000, 500)
    
    prices = 100 * np.exp(np.cumsum(np.concatenate([quiet_returns, crash_returns])))
    volumes = np.concatenate([quiet_volume, crash_volume])
    
    df = pd.DataFrame({
        "close": prices,
        "volume": volumes,
        # Target an identical fixed execution execution vector across both regimes cleanly natively
        "fixed_order": np.full(n, 50_000.0) 
    }, index=pd.date_range("2021-01-01", periods=n))
    
    # Execute Adapter Mapping Target Iteration Explicit Parameters Native bounds sequentially natively
    # W_t = 20 trailing array isolating volume bounds accurately rapidly tracking limits cleanly explicitly natively.
    # epsilon_t = 10.0 dynamic scalar limits purely amplifying output properties targeting explicit structural limits accurately.
    impact_results = compute_point_91_override(
        df=df, W_t=20, epsilon_t=10.0, 
        close_col="close", volume_col="volume", order_size_col="fixed_order",
        symbol="SYNTH_IMPACT_TEST"
    )
    
    # Evaluate Explicit structural boundary extraction mapping targeting targets natively tracking seamlessly
    # Target early boundaries capturing explicitly deep liquidity states safely
    quiet_impact = impact_results.iloc[200:400].mean()
    
    # Target late boundaries isolating completely evaporated massive target liquidity states natively safely securely
    crash_impact = impact_results.iloc[700:900].mean()
    
    print("\n--- Structural J-Shaped Impact Cost Tracking Boundaries ---")
    print(f"Liquid Quiet Market Pre-Trade Slippage Limit: {quiet_impact:.6f}")
    print(f"Illiquid Crash Market Pre-Trade Slippage Limit: {crash_impact:.6f}")
    
    # Validity Mapping Tracking Sequential Bounds correctly completely isolating limits properly explicitly natively.
    # The Illiquid regime has ~15x Volatility AND ~10x less Volume explicitly triggering compounding parameters
    # The impact difference should structurally accurately reflect an immense execution tracking penalty structurally securely!
    success = crash_impact > (quiet_impact * 50.0)
    
    print(f"\nOperational Check: Did J-Shaped non-linear formulas mathematically annihilate explicit tracking execution efficiency during crashes dynamically natively? {success}")
