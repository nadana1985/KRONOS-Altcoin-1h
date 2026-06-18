"""
Point 27: Static Order Slicing Metrics - Power-Law Slicing Exponent Estimator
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

_logger = logging.getLogger("kronos.bias_override.point_27")





@njit(cache=True)
def _compute_point_27_kernel(
    V: np.ndarray,
    Count: np.ndarray,
    W_t: np.ndarray,
    epsilon_t: np.ndarray,
) -> np.ndarray:
    """
    JIT Kernel: Hill Estimator Power-Law Slicing Exponent per bar.

    S_bar[t] = V[t] / max(Count[t], eps)   -- avg trade size

    For each bar t (causal window [t-W:t-1], shift-1):
      S_min   = min(S_bar[start:t])
      sum_log = sum(log(S_bar[k] / S_min) for k in [start:t])
      alpha[t] = count / max(sum_log, eps)  -- Hill estimator

    Equivalent to: original shift(1) of rolling Hill estimator.
    Bar 0 fallback: global alpha (mean over all bars after warm-up).
    """
    n = len(V)
    out = np.ones(n, dtype=np.float64)  # default = 1.0 (neutral Pareto)

    # Pre-compute S_bar
    S_bar = np.empty(n, dtype=np.float64)
    for i in range(n):
        eps = epsilon_t[i]
        cnt = Count[i] if Count[i] > eps else eps
        sb  = V[i] / cnt
        S_bar[i] = sb if sb > eps else eps

    # Global alpha for warmup (mean of all per-bar estimates)
    # We compute it via the full-series Hill on a W=n window
    g_s_min = S_bar[0]
    for i in range(1, n):
        if S_bar[i] < g_s_min:
            g_s_min = S_bar[i]
    g_sum_log = 0.0
    eps0 = epsilon_t[0]
    for i in range(n):
        ratio = S_bar[i] / g_s_min if g_s_min > eps0 else 1.0
        if ratio > 1.0:
            g_sum_log += np.log(ratio)
    g_alpha = n / g_sum_log if g_sum_log > eps0 else 1.0

    for t in range(n):
        eps = epsilon_t[t]
        w   = int(W_t[t])
        if w < 2:
            w = 2
        start = max(0, t - w)
        count = t - start  # [start, t-1] strictly causal

        if count < 2:
            out[t] = g_alpha
            continue

        # Find S_min in window
        s_min = S_bar[start]
        for i in range(start + 1, t):
            if S_bar[i] < s_min:
                s_min = S_bar[i]
        if s_min < eps:
            s_min = eps

        # sum(log(S_bar / S_min))
        sum_log = 0.0
        for i in range(start, t):
            ratio = S_bar[i] / s_min
            if ratio > 1.0:
                sum_log += np.log(ratio)
        if sum_log < eps:
            sum_log = eps

        alpha = count / sum_log
        # NaN/Inf guard: clamp to [1, 1e6]
        if alpha != alpha or alpha > 1e6 or alpha < 1.0:
            alpha = g_alpha
        out[t] = alpha

    return out


def compute_point_27_override(
    df: pd.DataFrame,
    W_t: np.ndarray,
    epsilon_t: np.ndarray,
    symbol: str = '',
    **kwargs: Any
) -> pd.Series:
    engine = kwargs.get("engine")
    cfg = get_cached_point_config_with_engine_fallback("point_27", engine)

    if df is None or not isinstance(df, pd.DataFrame):
        raise ValueError(f"[POINT_27] df must be a valid DataFrame for {symbol}")

    _W = np.asarray(W_t)
    w_arr = np.ascontiguousarray(np.full(len(df), float(_W.item() if _W.ndim == 0 else _W[-1])) if _W.ndim == 0 or len(_W) == 1 else _W.astype(np.float64), dtype=np.float64)

    _eps = np.asarray(epsilon_t)
    eps_arr = np.ascontiguousarray(np.full(len(df), float(_eps.item() if _eps.ndim == 0 else _eps[-1])) if _eps.ndim == 0 or len(_eps) == 1 else _eps.astype(np.float64), dtype=np.float64)

    vol_name  = kwargs.get("volume_col",      cfg.get("volume_col",      "volume"))
    tc_name   = kwargs.get("trade_count_col", cfg.get("trade_count_col", "trade_count"))
    actual_vol = vol_name if vol_name in df.columns else ("volume" if "volume" in df.columns else None)
    actual_cnt = tc_name  if tc_name  in df.columns else ("number_of_trades" if "number_of_trades" in df.columns else ("count" if "count" in df.columns else None))

    diagnostics = {"status": "applied"}
    diagnostics.update({
        "W_t_tail": float(w_arr[-1]) if len(w_arr) > 0 else None,
        "epsilon_t_tail": float(eps_arr[-1]) if len(eps_arr) > 0 else None,
        "input_target": actual_vol,
        "config_snapshot": dict(cfg)
    })

    try:
        if actual_vol is None or actual_cnt is None:
            raise ValueError(f"Missing required columns for Point 27: volume_col={vol_name}, trade_count_col={tc_name}")

        # Array Extraction & Alignment
        V_arr   = np.ascontiguousarray(df[actual_vol].values, dtype=np.float64)
        Cnt_arr = np.ascontiguousarray(df[actual_cnt].values, dtype=np.float64)

        # JIT Boundary
        result_arr = _compute_point_27_kernel(V_arr, Cnt_arr, w_arr, eps_arr)

        # Index Repackaging
        result = pd.Series(result_arr, index=df.index, name="power_law_exponent")

        if engine is not None:
            engine_res = engine.apply_override(
                point_id="27",
                raw_value=pd.Series(df[actual_vol], index=df.index, name="raw_value"),
                override_value=result,
                df=df,
                symbol=symbol,
                diagnostics=diagnostics
            )
            return pd.Series(engine_res, index=df.index, name="power_law_exponent")

        return pd.Series(result, index=df.index, name="power_law_exponent")
    except Exception as e:
        _logger.error(f"[POINT_27] Power-Law Slicing Exponent Extraction failed for {symbol}: {e}")
        fallback_res = pd.Series(1.0, index=df.index, name="power_law_exponent")
        if engine is not None:
            engine.apply_override(
                point_id="27",
                raw_value=pd.Series(1.0, index=df.index, name="override_value"),
                override_value=fallback_res,
                df=df,
                symbol=symbol,
                error=str(e)
            )
        return fallback_res
