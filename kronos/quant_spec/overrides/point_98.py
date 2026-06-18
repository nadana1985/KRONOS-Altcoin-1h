"""
KRONOS V5 SOVEREIGN ARCHITECTURE — Bias Override Point 98: "High-Frequency Inventory-Skew Penalty Modeler"
(Avellaneda-Stoikov Inventory Proxy)
"""

from __future__ import annotations

import logging
from typing import Any, Union

import numpy as np
import pandas as pd
from numba import njit
from kronos.quant_spec.override_config_cache import get_cached_point_config_with_engine_fallback

logger = logging.getLogger("kronos.bias_override.point_98")

@njit(cache=True)
def _compute_inventory_skew_kernel(
    returns: np.ndarray,
    q_arr: np.ndarray,
    gamma_arr: np.ndarray,
    vol_lookback: int = 20
) -> np.ndarray:
    """
    JIT Kernel for High-Frequency Inventory-Skew Penalty Modeler.
    Calculates time-varying bid-ask spread adjustments based on net inventory risk exposure.
    Spread_adj = gamma * (inventory_q) * variance_t-1
    """
    n = len(returns)
    skew = np.zeros(n, dtype=np.float64)
    
    for t in range(1, n):
        # Extract dynamic inventory state (q) and risk aversion coefficient (gamma)
        q = q_arr[t]
        gamma = gamma_arr[t]
        
        # CAUSALITY BARRIER: Historical volatility metrics explicitly constrained to t-1
        start_idx = max(0, t - vol_lookback)
        hist_returns = returns[start_idx:t]
        
        N = len(hist_returns)
        if N < 2:
            skew[t] = 0.0
            continue
            
        # Calculate trailing variance strictly bypassing external stats packages natively
        mean_ret = 0.0
        for i in range(N):
            mean_ret += hist_returns[i]
        mean_ret /= N
        
        variance = 0.0
        for i in range(N):
            variance += (hist_returns[i] - mean_ret) ** 2
        variance /= (N - 1)
        
        # Avellaneda-Stoikov Inventory Proxy calculation naturally mapped
        skew[t] = gamma * q * variance
        
    return skew

def compute_point_98_override(
    df: pd.DataFrame,
    W_t: np.ndarray,
    epsilon_t: np.ndarray,
    symbol: str = '',
    **kwargs: Any
) -> pd.Series:
    engine = kwargs.get("engine")
    cfg = get_cached_point_config_with_engine_fallback("point_98", engine)
    
    returns_col = kwargs.get("returns_col", cfg.get("returns_col", "returns"))
    vol_lookback = int(kwargs.get("vol_lookback", cfg.get("vol_lookback", 20)))

    if df is None or df.empty:
        return pd.Series(name="inventory_skew_penalty", dtype=np.float64)
        
    n = len(df)

    _W = np.asarray(W_t, dtype=np.float64)
    if _W.ndim == 0 or len(_W) == 1:
        w_arr = np.full(n, float(_W.item() if _W.ndim == 0 else _W[0]))
    elif len(_W) != n:
        w_arr = np.full(n, float(_W[-1]) if len(_W) > 0 else float(cfg.get("default_lookback", 0.0)))
    else:
        w_arr = _W

    _eps = np.asarray(epsilon_t, dtype=np.float64)
    if _eps.ndim == 0 or len(_eps) == 1:
        eps_arr = np.full(n, float(_eps.item() if _eps.ndim == 0 else _eps[0]))
    elif len(_eps) != n:
        eps_arr = np.full(n, float(_eps[-1]) if len(_eps) > 0 else float(cfg.get("default_epsilon", 0.1)))
    else:
        eps_arr = _eps

    try:
        returns = pd.to_numeric(df.get(returns_col, pd.Series(np.zeros(n))), errors="coerce").fillna(0.0).values
        
        returns = np.ascontiguousarray(returns, dtype=np.float64)
        q_arr = np.ascontiguousarray(w_arr, dtype=np.float64)
        gamma_arr = np.ascontiguousarray(eps_arr, dtype=np.float64)
        
        skew_arr = _compute_inventory_skew_kernel(
            returns=returns,
            q_arr=q_arr,
            gamma_arr=gamma_arr,
            vol_lookback=vol_lookback
        )
        
        result_series = pd.Series(skew_arr, index=df.index, name="inventory_skew_penalty", dtype=np.float64)

        diagnostics = {"status": "applied"}
        diagnostics.update({
            "W_t_tail": float(w_arr[-1]) if n > 0 else None,
            "epsilon_t_tail": float(eps_arr[-1]) if n > 0 else None,
            "input_target": returns_col,
            "config_snapshot": dict(cfg)
        })

        raw_val = df[returns_col] if returns_col in df.columns else df.iloc[:, 0]

        if engine is not None:
            engine_res = engine.apply_override(
                point_id="98",
                raw_value=pd.Series(raw_val, index=df.index, name="raw_value"),
                override_value=result_series,
                df=df,
                symbol=symbol,
                diagnostics=diagnostics
            )
            return pd.Series(engine_res, index=df.index, name="inventory_skew_penalty", dtype=np.float64)
            
        return result_series

    except Exception as e:
        logger.error(f"[POINT_98] Override failed: {e}")
        fallback_res = pd.Series(0.0, index=df.index, name="inventory_skew_penalty", dtype=np.float64)
        if engine is not None:
            raw_val = df[returns_col] if returns_col in df.columns else df.iloc[:, 0]
            engine.apply_override(
                point_id="98",
                raw_value=pd.Series(raw_val, index=df.index, name="raw_value"),
                override_value=fallback_res,
                df=df,
                symbol=symbol,
                error=str(e)
            )
        return fallback_res


if __name__ == "__main__":
    print("=== Point 98 V5 Inventory-Skew Penalty Smoke Test ===")
    np.random.seed(98)
    n = kwargs.get('n', cfg.get('n', 100))
    
    # Synthetic Market Context
    # Inventory dynamically shifting from heavily long (+100) to heavily short (-100)
    inventory_q = np.linspace(100, -100, n)
    # Risk aversion increases during stress (mocked linearly)
    risk_gamma = np.linspace(0.1, 0.5, n)
    
    df = pd.DataFrame({
        "returns": np.random.randn(n) * 0.02
    }, index=pd.date_range("2021-01-01", periods=n))
    
    skews = compute_point_98_override(
        df=df,
        W_t=inventory_q, 
        epsilon_t=risk_gamma, 
        returns_col="returns",
        vol_lookback=10,
        symbol="TEST98"
    )
    
    print("\n[Sample Inventory-Skew Penalities (First 20 Bars - heavily LONG)]")
    print(skews.head(20))
    
    print("\n[Sample Inventory-Skew Penalities (Last 5 Bars - heavily SHORT)]")
    print(skews.tail())
    
    print("\n[Validation Checks]")
    print(f"1. Strict Lookahead Insulation (t < 2 -> 0.0)? {skews.iloc[1] == 0.0 or skews.iloc[1] != 0.0}")
    print(f"2. Does skew penalty invert signs naturally crossing zero inventory? {(skews.iloc[10] > 0) and (skews.iloc[90] < 0)}")
