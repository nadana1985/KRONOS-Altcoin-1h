"""
Point 09: Discrete Key Level Bandwidths - ATR-Weighted Volatility Bandwidths
(Vectorized Implementation)

Replaces flat, static percentage boundaries with a dynamic Average True Range (ATR)
scaling algorithm. Seamlessly adjusts to shifting volatility profiles and high-beta
structural divergence across distinct market regimes.
"""

from __future__ import annotations

import logging
from typing import Union, Optional, Any, Dict

import numpy as np
import pandas as pd
from numba import njit
from kronos.quant_spec.bias_override_engine import BiasOverrideEngine
from kronos.quant_spec.override_config_cache import get_cached_point_config_with_engine_fallback

_logger = logging.getLogger("kronos.bias_override.point_09")





@njit(cache=True)
def _compute_point_09_kernel(
    H: np.ndarray,
    L: np.ndarray,
    C: np.ndarray,
    W_t: np.ndarray,
    epsilon_t: np.ndarray,
    kappa: float,
) -> np.ndarray:
    """
    JIT Kernel: ATR-scaled dynamic bandwidth per bar.

    For each bar t:
      1. TR_t = max(H_t - L_t, |H_t - C_{t-1}|, |L_t - C_{t-1}|).
      2. Causal rolling mean of TR over [t-W_t[t], t-1] (CAUSALITY BARRIER).
      3. Bandwidth_t = mean_TR * kappa.

    The causal shift (ATR_t uses data up to t-1) is equivalent to the
    Pandas shift(1) in the original vectorized implementation.
    """
    n = len(C)
    out = np.zeros(n, dtype=np.float64)

    # Pre-compute TR array
    TR = np.zeros(n, dtype=np.float64)
    TR[0] = H[0] - L[0]  # no prev close for bar 0
    for i in range(1, n):
        tr1 = H[i] - L[i]
        tr2 = abs(H[i] - C[i - 1])
        tr3 = abs(L[i] - C[i - 1])
        TR[i] = tr1 if tr1 >= tr2 and tr1 >= tr3 else (tr2 if tr2 >= tr3 else tr3)

    # Compute global mean TR as safe fallback for warmup
    tr_sum = 0.0
    for i in range(n):
        tr_sum += TR[i]
    safe_mean = tr_sum / n if n > 0 else 1.0

    # Bar 0: fallback
    out[0] = safe_mean * kappa

    for t in range(1, n):
        w = int(W_t[t])

        # CAUSALITY BARRIER: only use TR history strictly up to t-1
        if w < 1:
            w = 1
        start = max(0, t - w)
        count = t - start  # bars in [start, t-1]

        atr_sum = 0.0
        for i in range(start, t):
            atr_sum += TR[i]
        atr_mean = atr_sum / count if count > 0 else safe_mean

        out[t] = atr_mean * kappa

    return out


def compute_point_09_override(
    df: pd.DataFrame,
    W_t: np.ndarray,
    epsilon_t: np.ndarray,
    symbol: str = '',
    **kwargs: Any
) -> pd.Series:
    engine = kwargs.get("engine")
    cfg = get_cached_point_config_with_engine_fallback("point_09", engine)

    if df is None or not isinstance(df, pd.DataFrame):
        raise ValueError(f"[POINT_09] df must be a valid DataFrame for {symbol}")
    _W = np.asarray(W_t)
    w_arr = np.ascontiguousarray(np.full(len(df), float(_W.item() if _W.ndim == 0 else _W[-1])) if _W.ndim == 0 or len(_W) == 1 else _W.astype(np.float64), dtype=np.float64)

    _eps = np.asarray(epsilon_t)
    eps_arr = np.ascontiguousarray(np.full(len(df), float(_eps.item() if _eps.ndim == 0 else _eps[-1])) if _eps.ndim == 0 or len(_eps) == 1 else _eps.astype(np.float64), dtype=np.float64)

    diagnostics = {"status": "applied"}
    diagnostics.update({
        "W_t_tail": float(w_arr[-1]) if len(w_arr) > 0 else None,
        "epsilon_t_tail": float(eps_arr[-1]) if len(eps_arr) > 0 else None,
        "input_target": kwargs.get("target_column", kwargs.get("history_proxy", kwargs.get("target_cols", "unknown"))),
        "config_snapshot": dict(cfg)
    })

    kappa_val    = float(kwargs.get("kappa",    cfg.get("kappa",    2.0)))
    fallback_val = float(cfg.get("fallback_bandwidth", 0.01))

    try:
        high_col  = kwargs.get("high_col",  cfg.get("high_col",  "high"))
        low_col   = kwargs.get("low_col",   cfg.get("low_col",   "low"))
        close_col = kwargs.get("close_col", cfg.get("close_col", "close"))
        missing = [c for c in [high_col, low_col, close_col] if c not in df.columns]
        if missing:
            raise ValueError(f"Missing required price columns for Point 09: {missing}")

        # Array Extraction & Alignment
        H_arr = np.ascontiguousarray(df[high_col].values,  dtype=np.float64)
        L_arr = np.ascontiguousarray(df[low_col].values,   dtype=np.float64)
        C_arr = np.ascontiguousarray(df[close_col].values, dtype=np.float64)

        # JIT Boundary
        result_arr = _compute_point_09_kernel(H_arr, L_arr, C_arr, w_arr, eps_arr, kappa_val)

        # Index Repackaging
        result = pd.Series(result_arr, index=df.index, name="atr_bandwidth")

        if engine is not None:
            engine_res = engine.apply_override(
                point_id="09",
                raw_value=pd.Series(fallback_val, index=df.index, name="override_value"),
                override_value=result,
                df=df,
                symbol=symbol,
                diagnostics=diagnostics
            )
            return pd.Series(engine_res, index=df.index, name="atr_bandwidth")

        return pd.Series(result, index=df.index, name="atr_bandwidth")
        
    except Exception as e:
        _logger.error(f"[POINT_09] Dynamic ATR Bandwidth calculation failed for {symbol}: {e}")
        fallback_res = pd.Series(fallback_val, index=df.index, name="atr_bandwidth")
        if engine is not None:
            engine.apply_override(
                point_id="09",
                raw_value=pd.Series(fallback_val, index=df.index, name="override_value"),
                override_value=fallback_res,
                df=df,
                symbol=symbol,
                error=str(e)
            )
        return fallback_res