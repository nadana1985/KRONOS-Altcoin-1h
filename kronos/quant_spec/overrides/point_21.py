"""
Point 21: Order Book Depth Ignorance - Amihud Illiquidity Volume Impact Proxy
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

_logger = logging.getLogger("kronos.bias_override.point_21")





@njit(cache=True)
def _compute_point_21_kernel(
    O: np.ndarray,
    C: np.ndarray,
    Q: np.ndarray,
    W_t: np.ndarray,
    epsilon_t: np.ndarray,
    eps_scale: float,
    eps_min: float,
) -> np.ndarray:
    """
    JIT Kernel: Amihud Illiquidity Proxy per bar.

    For each bar t (causal window [t-W:t-1], shift-1):
      abs_log_ret[t] = abs(log(max(C[t], eps) / max(O[t], eps)))
      sum_ret  = sum(abs_log_ret[start:t])
      sum_Q    = sum(Q[start:t])
      std_Q    = std(Q[start:t], ddof=1)  via Welford
      eps_dyn  = max(std_Q * eps_scale, eps_min)
      Lambda   = sum_ret / (sum_Q + eps_dyn)

    Bar 0 fallback: global mean * W and global std as warmup values.
    Equivalent to: sliding_window_view + sum/std + shift(1) approach.
    """
    n = len(C)
    out = np.zeros(n, dtype=np.float64)

    # Pre-compute abs_log_ret
    abs_ret = np.empty(n, dtype=np.float64)
    for i in range(n):
        eps = epsilon_t[i]
        o_s = O[i] if O[i] > eps else eps
        c_s = C[i] if C[i] > eps else eps
        abs_ret[i] = abs(np.log(c_s / o_s))

    # Global safe stats for warmup fallback
    g_sum_ret = 0.0
    g_sum_q   = 0.0
    for i in range(n):
        g_sum_ret += abs_ret[i]
        g_sum_q   += Q[i]
    g_mean_ret = g_sum_ret / n if n > 0 else 0.0
    g_mean_q   = g_sum_q   / n if n > 0 else 1.0
    g_m2_q = 0.0
    for i in range(n):
        d = Q[i] - g_mean_q
        g_m2_q += d * d
    g_std_q = (g_m2_q / (n - 1)) ** 0.5 if n > 1 else 1.0

    for t in range(n):
        eps = epsilon_t[t]
        w   = int(W_t[t])
        if w < 2:
            w = 2
        start = max(0, t - w)
        count = t - start  # [start, t-1] strictly causal

        if count < 2:
            # Warmup: use global stats scaled to W
            sum_ret  = g_mean_ret * w
            sum_q    = g_mean_q   * w
            std_q    = g_std_q
        else:
            sum_ret = 0.0
            mean_q  = 0.0
            m2_q    = 0.0
            c       = 0
            for i in range(start, t):
                sum_ret += abs_ret[i]
                c += 1
                delta   = Q[i] - mean_q
                mean_q += delta / c
                delta2  = Q[i] - mean_q
                m2_q   += delta * delta2
            sum_q = mean_q * count
            std_q = (m2_q / (c - 1)) ** 0.5 if c > 1 else g_std_q

        eps_dyn = std_q * eps_scale
        if eps_dyn < eps_min:
            eps_dyn = eps_min

        denom = sum_q + eps_dyn
        lam = sum_ret / denom
        if lam != lam or lam > 1e18 or lam < 0.0:
            lam = 0.0
        out[t] = lam

    return out


def compute_point_21_override(
    df: pd.DataFrame,
    W_t: np.ndarray,
    epsilon_t: np.ndarray,
    symbol: str = '',
    **kwargs: Any
) -> pd.Series:
    engine = kwargs.get("engine")
    cfg = get_cached_point_config_with_engine_fallback("point_21", engine)

    if df is None or not isinstance(df, pd.DataFrame):
        raise ValueError(f"[POINT_21] df must be a valid DataFrame for {symbol}")

    _W = np.asarray(W_t)
    w_arr = np.ascontiguousarray(np.full(len(df), float(_W.item() if _W.ndim == 0 else _W[-1])) if _W.ndim == 0 or len(_W) == 1 else _W.astype(np.float64), dtype=np.float64)

    _eps = np.asarray(epsilon_t)
    eps_arr = np.ascontiguousarray(np.full(len(df), float(_eps.item() if _eps.ndim == 0 else _eps[-1])) if _eps.ndim == 0 or len(_eps) == 1 else _eps.astype(np.float64), dtype=np.float64)

    vol_col   = kwargs.get("volume_col", cfg.get("volume_col", "volume"))
    open_col  = kwargs.get("open_col",   cfg.get("open_col",   "open"))
    close_col = kwargs.get("close_col",  cfg.get("close_col",  "close"))
    col_to_use = vol_col if vol_col in df.columns else "volume"

    diagnostics = {"status": "applied"}
    diagnostics.update({
        "W_t_tail": float(w_arr[-1]) if len(w_arr) > 0 else None,
        "epsilon_t_tail": float(eps_arr[-1]) if len(eps_arr) > 0 else None,
        "input_target": col_to_use,
        "config_snapshot": dict(cfg)
    })

    eps_scale_val = float(kwargs.get("eps_scale", cfg.get("eps_scale", 1.0)))
    eps_min_val   = float(kwargs.get("eps_min",   cfg.get("eps_min",   1e-8)))

    try:
        missing = [c for c in [open_col, close_col, col_to_use] if c not in df.columns]
        if missing:
            raise ValueError(f"Missing required columns for Point 21: {missing}")

        # Array Extraction & Alignment
        O_arr = np.ascontiguousarray(df[open_col].values,   dtype=np.float64)
        C_arr = np.ascontiguousarray(df[close_col].values,  dtype=np.float64)
        Q_arr = np.ascontiguousarray(df[col_to_use].values, dtype=np.float64)

        # JIT Boundary
        result_arr = _compute_point_21_kernel(
            O_arr, C_arr, Q_arr, w_arr, eps_arr, eps_scale_val, eps_min_val
        )

        # Index Repackaging
        result = pd.Series(result_arr, index=df.index, name="amihud_illiquidity")

        if engine is not None:
            engine_res = engine.apply_override(
                point_id="21",
                raw_value=pd.Series(df[col_to_use], index=df.index, name="raw_value"),
                override_value=result,
                df=df,
                symbol=symbol,
                diagnostics=diagnostics
            )
            return pd.Series(engine_res, index=df.index, name="amihud_illiquidity")

        return pd.Series(result, index=df.index, name="amihud_illiquidity")
    except Exception as e:
        _logger.error(f"[POINT_21] Amihud Illiquidity Scaling failed for {symbol}: {e}")
        fallback_res = pd.Series(0.0, index=df.index, name="amihud_illiquidity")
        if engine is not None:
            engine.apply_override(
                point_id="21",
                raw_value=pd.Series(0.0, index=df.index, name="override_value"),
                override_value=fallback_res,
                df=df,
                symbol=symbol,
                error=str(e)
            )
        return fallback_res