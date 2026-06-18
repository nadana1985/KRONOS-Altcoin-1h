"""
Point 18: Linear Volume Impact Scaling - Logarithmic Volume Z-Score Normalization
(Vectorized Implementation)

Replaces naive linear volume metrics with a statistically robust, non-stationary 
normal distribution. Prevents massive capitalization variances across cross-sectional 
high-beta tokens from distorting standard volume flow algorithms.
"""

from __future__ import annotations

import logging
from typing import Union, Optional, Any, Dict

import numpy as np
import pandas as pd
from numba import njit
from kronos.quant_spec.bias_override_engine import BiasOverrideEngine
from kronos.quant_spec.override_config_cache import get_cached_point_config_with_engine_fallback

_logger = logging.getLogger("kronos.bias_override.point_18")





@njit(cache=True)
def _compute_point_18_kernel(
    Q: np.ndarray,
    W_t: np.ndarray,
    epsilon_t: np.ndarray,
) -> np.ndarray:
    """
    JIT Kernel: Logarithmic Volume Z-Score per bar.

    For each bar t:
      1. log_Q[t] = log(max(Q[t], eps))
      2. Causal Welford mean+std(ddof=1) of log_Q over window [t-W_t[t], t-1].
      3. Z[t] = (log_Q[t] - mu[t-1]) / max(sigma[t-1], eps).
      4. NaN/Inf -> 0.0.

    Bar 0 fallback: global mean/std of entire log_Q array (matches original
    `safe_mean = np.mean(log_Q)` / `safe_std = np.std(log_Q)` initialisation).

    Equivalent to: sliding_window_view + mean + std(ddof=1) + shift(1) approach.
    """
    n = len(Q)
    out = np.zeros(n, dtype=np.float64)

    # Pre-compute log_Q
    log_Q = np.empty(n, dtype=np.float64)
    for i in range(n):
        eps = epsilon_t[i]
        q_safe = Q[i] if Q[i] > eps else eps
        log_Q[i] = np.log(q_safe)

    # Global safe_mean / safe_std for warmup fallback (matches original)
    g_sum = 0.0
    for i in range(n):
        g_sum += log_Q[i]
    g_mean = g_sum / n if n > 0 else 0.0
    g_m2 = 0.0
    for i in range(n):
        d = log_Q[i] - g_mean
        g_m2 += d * d
    g_std = (g_m2 / (n - 1)) ** 0.5 if n > 1 else 1.0

    # Bar 0: use global stats (matches mu_t[0]=safe_mean, sigma_t[0]=safe_std)
    eps0 = epsilon_t[0]
    sigma_safe = g_std if g_std > eps0 else eps0
    z = (log_Q[0] - g_mean) / sigma_safe
    if z != z or z > 1e18 or z < -1e18:
        z = 0.0
    out[0] = z

    for t in range(1, n):
        eps = epsilon_t[t]
        w   = int(W_t[t])
        if w < 2:
            w = 2
        start = max(0, t - w)
        count = t - start  # bars [start, t-1], strictly causal

        if count < 2:
            mu    = g_mean
            sigma = g_std
        else:
            # Welford mean + M2 for ddof=1 std over log_Q[start:t]
            mean = 0.0
            m2   = 0.0
            c    = 0
            for i in range(start, t):
                c += 1
                delta  = log_Q[i] - mean
                mean  += delta / c
                delta2 = log_Q[i] - mean
                m2    += delta * delta2
            mu    = mean
            sigma = (m2 / (c - 1)) ** 0.5 if c > 1 else g_std

        sigma_safe = sigma if sigma > eps else eps
        z = (log_Q[t] - mu) / sigma_safe
        if z != z or z > 1e18 or z < -1e18:
            z = 0.0
        out[t] = z

    return out


def compute_point_18_override(
    df: pd.DataFrame,
    W_t: np.ndarray,
    epsilon_t: np.ndarray,
    symbol: str = '',
    **kwargs: Any
) -> pd.Series:
    engine = kwargs.get("engine")
    cfg = get_cached_point_config_with_engine_fallback("point_18", engine)

    if df is None or not isinstance(df, pd.DataFrame):
        raise ValueError(f"[POINT_18] df must be a valid DataFrame for {symbol}")

    _W = np.asarray(W_t)
    w_arr = np.ascontiguousarray(np.full(len(df), float(_W.item() if _W.ndim == 0 else _W[-1])) if _W.ndim == 0 or len(_W) == 1 else _W.astype(np.float64), dtype=np.float64)

    _eps = np.asarray(epsilon_t)
    eps_arr = np.ascontiguousarray(np.full(len(df), float(_eps.item() if _eps.ndim == 0 else _eps[-1])) if _eps.ndim == 0 or len(_eps) == 1 else _eps.astype(np.float64), dtype=np.float64)

    vol_col    = kwargs.get("volume_col", cfg.get("volume_col", "volume"))
    col_to_use = vol_col if vol_col in df.columns else "volume"

    diagnostics = {"status": "applied"}
    diagnostics.update({
        "W_t_tail": float(w_arr[-1]) if len(w_arr) > 0 else None,
        "epsilon_t_tail": float(eps_arr[-1]) if len(eps_arr) > 0 else None,
        "input_target": col_to_use,
        "config_snapshot": dict(cfg)
    })

    try:
        if col_to_use not in df.columns:
            raise ValueError(f"Required volume column '{col_to_use}' missing.")

        # Array Extraction & Alignment
        Q_arr = np.ascontiguousarray(df[col_to_use].values, dtype=np.float64)

        # JIT Boundary
        result_arr = _compute_point_18_kernel(Q_arr, w_arr, eps_arr)

        # Index Repackaging
        result = pd.Series(result_arr, index=df.index, name="log_volume_z_score")

        if engine is not None:
            engine_res = engine.apply_override(
                point_id="18",
                raw_value=pd.Series(df[col_to_use], index=df.index, name="raw_value"),
                override_value=result,
                df=df,
                symbol=symbol,
                diagnostics=diagnostics
            )
            return pd.Series(engine_res, index=df.index, name="log_volume_z_score")

        return pd.Series(result, index=df.index, name="log_volume_z_score")
    except Exception as e:
        _logger.error(f"[POINT_18] Logarithmic Volume Normalization failed for {symbol}: {e}")
        fallback_res = pd.Series(0.0, index=df.index, name="log_volume_z_score")
        if engine is not None:
            engine.apply_override(
                point_id="18",
                raw_value=pd.Series(0.0, index=df.index, name="override_value"),
                override_value=fallback_res,
                df=df,
                symbol=symbol,
                error=str(e)
            )
        return fallback_res
