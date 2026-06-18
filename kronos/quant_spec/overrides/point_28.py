"""
Point 28: Homogeneous Volume Profile Lifespans - Hurst-Adaptive Profile Lifespans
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

_logger = logging.getLogger("kronos.bias_override.point_28")





@njit(cache=True)
def _compute_point_28_kernel(
    C: np.ndarray,
    W_t: np.ndarray,
    epsilon_t: np.ndarray,
    N_min: int,
    N_max: int,
) -> np.ndarray:
    """
    JIT Kernel: Hurst-Adaptive Volume Profile Lifespan per bar.

    For each bar t (causal window [t-W:t-1], shift-1):
      log_ret[t] = log(max(C[t], eps) / max(C[t-1], eps))
      Window = log_ret[start:t]
      Y = window - mean(window)
      Z = cumsum(Y)  (tracked in-loop)
      R = max(Z) - min(Z)
      S = std(window, ddof=1)  via Welford
      H = log(max(R/S, eps)) / log(W)
      N_adaptive = round(clip(N_min + (N_max - N_min) * (1 - H), N_min, N_max))

    Equivalent to: original shift(1) sliding_window_view R/S approach.
    Returns float64; caller casts to int64.
    """
    n = len(C)
    out = np.empty(n, dtype=np.float64)
    mid = 0.5 * (N_min + N_max)  # neutral fallback

    # Pre-compute log_ret
    log_ret = np.zeros(n, dtype=np.float64)
    for i in range(1, n):
        eps = epsilon_t[i]
        c0 = C[i - 1] if C[i - 1] > eps else eps
        c1 = C[i]     if C[i]     > eps else eps
        log_ret[i] = np.log(c1 / c0)

    for t in range(n):
        eps = epsilon_t[t]
        w   = int(W_t[t])
        if w < 2:
            w = 2
        start = max(0, t - w)
        count = t - start  # [start, t-1] strictly causal

        if count < 2:
            out[t] = mid
            continue

        # Pass 1: mean of window (needed for Y = window - mean)
        s = 0.0
        for i in range(start, t):
            s += log_ret[i]
        mean_r = s / count

        # Pass 2: single-pass cumsum range (R) + Welford std (S)
        # Z is the cumulative sum of deviations from mean
        z = 0.0
        z_max = 0.0
        z_min = 0.0
        wf_m  = 0.0
        wf_m2 = 0.0
        c = 0
        for i in range(start, t):
            dev = log_ret[i] - mean_r
            z  += dev
            if z > z_max:
                z_max = z
            if z < z_min:
                z_min = z
            # Welford std
            c += 1
            delta  = log_ret[i] - wf_m
            wf_m  += delta / c
            delta2 = log_ret[i] - wf_m
            wf_m2 += delta * delta2

        R = z_max - z_min
        S = (wf_m2 / (c - 1)) ** 0.5 if c > 1 else eps

        rs = R / S if S > eps else eps
        if rs < eps:
            rs = eps
        log_w = np.log(float(w)) if w > 1 else 1.0
        H = np.log(rs) / log_w

        # Clip H to [0, 1]
        if H < 0.0:
            H = 0.0
        if H > 1.0:
            H = 1.0
        if H != H:  # NaN
            H = 0.5

        n_raw = N_min + (N_max - N_min) * (1.0 - H)
        # Round and clip
        n_int = int(n_raw + 0.5)  # manual round
        if n_int < N_min:
            n_int = N_min
        if n_int > N_max:
            n_int = N_max
        out[t] = float(n_int)

    return out


def compute_point_28_override(
    df: pd.DataFrame,
    W_t: np.ndarray,
    epsilon_t: np.ndarray,
    symbol: str = '',
    **kwargs: Any
) -> pd.Series:
    """
    V5 Hurst-Adaptive Profile Lifespans
    Strictly returns a Series.
    """
    engine = kwargs.get("engine")
    cfg = get_cached_point_config_with_engine_fallback("point_28", engine)
    
    if df is None or not isinstance(df, pd.DataFrame):
        raise ValueError(f"[POINT_28] df must be a valid DataFrame for {symbol}")

    _W = np.asarray(W_t)
    w_arr = np.ascontiguousarray(np.full(len(df), float(_W.item() if _W.ndim == 0 else _W[-1])) if _W.ndim == 0 or len(_W) == 1 else _W.astype(np.float64), dtype=np.float64)

    _eps = np.asarray(epsilon_t)
    eps_arr = np.ascontiguousarray(np.full(len(df), float(_eps.item() if _eps.ndim == 0 else _eps[-1])) if _eps.ndim == 0 or len(_eps) == 1 else _eps.astype(np.float64), dtype=np.float64)

    close_col = kwargs.get("close_col", cfg.get("close_col", "close"))
    n_min_val = int(kwargs.get("N_min",   cfg.get("N_min",   10)))
    n_max_val = int(kwargs.get("N_max",   cfg.get("N_max",   100)))

    diagnostics = {"status": "applied"}
    diagnostics.update({
        "W_t_tail": float(w_arr[-1]) if len(w_arr) > 0 else None,
        "epsilon_t_tail": float(eps_arr[-1]) if len(eps_arr) > 0 else None,
        "input_target": close_col,
        "config_snapshot": dict(cfg)
    })

    try:
        if close_col not in df.columns:
            raise ValueError(f"Missing required '{close_col}' column for Point 28")

        # Array Extraction & Alignment
        C_arr = np.ascontiguousarray(df[close_col].values, dtype=np.float64)

        # JIT Boundary
        result_float = _compute_point_28_kernel(C_arr, w_arr, eps_arr, n_min_val, n_max_val)

        # Index Repackaging — kernel returns float; cast to int for downstream
        result = pd.Series(result_float.astype(np.int64), index=df.index, name="adaptive_profile_lifespan")

        if engine is not None:
            engine_res = engine.apply_override(
                point_id="28",
                raw_value=pd.Series((n_min_val + n_max_val) / 2, index=df.index),
                override_value=result,
                df=df,
                symbol=symbol,
                diagnostics=diagnostics
            )
            return pd.Series(engine_res, index=df.index, name="adaptive_profile_lifespan")

        return pd.Series(result, index=df.index, name="adaptive_profile_lifespan")
    except Exception as e:
        _logger.error(f"[POINT_28] Hurst-Adaptive Profile Extrapolation failed for {symbol}: {e}")
        median_N = int((n_min_val + n_max_val) / 2)
        fallback_res = pd.Series(median_N, index=df.index, name="adaptive_profile_lifespan")
        if engine is not None:
            engine.apply_override(
                point_id="28",
                raw_value=pd.Series(median_N, index=df.index, name="override_value"),
                override_value=fallback_res,
                df=df,
                symbol=symbol,
                error=str(e)
            )
        return fallback_res