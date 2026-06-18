"""
Point 26: Linear Proximity Modeling Bias - Continuous Cauchy Proximity Kernel
(Vectorized Implementation)
"""

from __future__ import annotations

import logging
from typing import Union, Optional, Any, Dict

import numpy as np
import pandas as pd
from numba import njit

from kronos.quant_spec.bias_override_engine import BiasOverrideEngine
from kronos.quant_spec.override_config_cache import get_cached_point_config_with_engine_fallback

_logger = logging.getLogger("kronos.bias_override.point_26")





@njit(cache=True)
def _compute_point_26_kernel(
    H: np.ndarray,
    L: np.ndarray,
    C: np.ndarray,
    L_key: np.ndarray,
    W_t: np.ndarray,
    epsilon_t: np.ndarray,
    kappa: float,
    gamma_min: float,
) -> np.ndarray:
    """
    JIT Kernel: Continuous Cauchy Proximity Kernel per bar.

    For each bar t:
      TR[t]   = max(H[t]-L[t], |H[t]-C[t-1]|, |L[t]-C[t-1]|)
      ATR_t   = causal rolling mean of TR over [t-W:t-1]  (shift-1)
      gamma_t = max(ATR_t * kappa, gamma_min)
      K_t     = 1 / (1 + ((C[t] - L_key[t]) / (gamma_t + eps))^2)
      K_t     = clip(K_t, 0, 1)

    Equivalent to: original shift(1) of rolling_mean(TR) approach.
    """
    n = len(C)
    out = np.zeros(n, dtype=np.float64)

    # Pre-compute True Range
    TR = np.empty(n, dtype=np.float64)
    TR[0] = H[0] - L[0]
    for t in range(1, n):
        tr1 = H[t] - L[t]
        tr2 = H[t] - C[t - 1]
        if tr2 < 0.0:
            tr2 = -tr2
        tr3 = L[t] - C[t - 1]
        if tr3 < 0.0:
            tr3 = -tr3
        TR[t] = tr1 if tr1 > tr2 else tr2
        if tr3 > TR[t]:
            TR[t] = tr3

    # Global mean of TR for warmup fallback
    g_sum = 0.0
    for i in range(n):
        g_sum += TR[i]
    g_mean_tr = g_sum / n if n > 0 else 1.0

    for t in range(n):
        eps = epsilon_t[t]
        w   = int(W_t[t])
        if w < 1:
            w = 1
        start = max(0, t - w)
        count = t - start  # [start, t-1] strictly causal

        if count < 1:
            atr = g_mean_tr
        else:
            s = 0.0
            for i in range(start, t):
                s += TR[i]
            atr = s / count

        gamma = atr * kappa
        if gamma < gamma_min:
            gamma = gamma_min

        denom = gamma + eps
        dist  = (C[t] - L_key[t]) / denom
        k_val = 1.0 / (1.0 + dist * dist)

        if k_val != k_val or k_val > 1.0:
            k_val = 1.0
        if k_val < 0.0:
            k_val = 0.0
        out[t] = k_val

    return out


def compute_point_26_override(
    df: pd.DataFrame,
    W_t: np.ndarray,
    epsilon_t: np.ndarray,
    symbol: str = '',
    **kwargs: Any
) -> pd.Series:
    engine = kwargs.get("engine")
    cfg = get_cached_point_config_with_engine_fallback("point_26", engine)

    if df is None or not isinstance(df, pd.DataFrame):
        raise ValueError(f"[POINT_26] df must be a valid DataFrame for {symbol}")

    _W = np.asarray(W_t)
    w_arr = np.ascontiguousarray(np.full(len(df), float(_W.item() if _W.ndim == 0 else _W[-1])) if _W.ndim == 0 or len(_W) == 1 else _W.astype(np.float64), dtype=np.float64)

    _eps = np.asarray(epsilon_t)
    eps_arr = np.ascontiguousarray(np.full(len(df), float(_eps.item() if _eps.ndim == 0 else _eps[-1])) if _eps.ndim == 0 or len(_eps) == 1 else _eps.astype(np.float64), dtype=np.float64)

    high_col  = kwargs.get("high_col",      cfg.get("high_col",      "high"))
    low_col   = kwargs.get("low_col",       cfg.get("low_col",       "low"))
    close_col = kwargs.get("close_col",     cfg.get("close_col",     "close"))
    col_name  = kwargs.get("key_level_col", cfg.get("key_level_col", "support_line"))
    col_to_use = col_name if col_name in df.columns else ("support" if "support" in df.columns else "close")

    diagnostics = {"status": "applied"}
    diagnostics.update({
        "W_t_tail": float(w_arr[-1]) if len(w_arr) > 0 else None,
        "epsilon_t_tail": float(eps_arr[-1]) if len(eps_arr) > 0 else None,
        "input_target": col_to_use,
        "config_snapshot": dict(cfg)
    })

    kappa_val     = float(kwargs.get("kappa",     cfg.get("kappa",     0.5)))
    gamma_min_val = float(kwargs.get("gamma_min", cfg.get("gamma_min", 1e-4)))

    try:
        missing = [c for c in [high_col, low_col, close_col, col_to_use] if c not in df.columns]
        if missing:
            raise ValueError(f"Missing required columns for Point 26: {missing}")

        # Array Extraction & Alignment
        H_arr     = np.ascontiguousarray(df[high_col].values,   dtype=np.float64)
        L_arr     = np.ascontiguousarray(df[low_col].values,    dtype=np.float64)
        C_arr     = np.ascontiguousarray(df[close_col].values,  dtype=np.float64)
        Lkey_arr  = np.ascontiguousarray(df[col_to_use].values, dtype=np.float64)

        # JIT Boundary
        result_arr = _compute_point_26_kernel(
            H_arr, L_arr, C_arr, Lkey_arr, w_arr, eps_arr, kappa_val, gamma_min_val
        )

        # Index Repackaging
        result = pd.Series(result_arr, index=df.index, name="cauchy_proximity")

        if engine is not None:
            engine_res = engine.apply_override(
                point_id="26",
                raw_value=pd.Series(df[col_to_use], index=df.index, name="raw_value"),
                override_value=result,
                df=df,
                symbol=symbol,
                diagnostics=diagnostics
            )
            return pd.Series(engine_res, index=df.index, name="cauchy_proximity")

        return pd.Series(result, index=df.index, name="cauchy_proximity")
    except Exception as e:
        _logger.error(f"[POINT_26] Continuous Cauchy Proximity mapping failed for {symbol}: {e}")
        fallback_res = pd.Series(0.0, index=df.index, name="cauchy_proximity")
        if engine is not None:
            engine.apply_override(
                point_id="26",
                raw_value=pd.Series(0.0, index=df.index, name="override_value"),
                override_value=fallback_res,
                df=df,
                symbol=symbol,
                error=str(e)
            )
        return fallback_res