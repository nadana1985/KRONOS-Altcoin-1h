"""
Point 16: Volume-at-Price Fixed Discretization Bias - Gaussian Kernel Density Estimation (KDE)
(Vectorized Implementation)

Replaces rigid linear volume profile buckets with a mathematically convergent 
Gaussian Kernel Density Estimation (KDE) Volume Profiling engine. Safely models 
continuous volume density nodes globally without bin-size scaling distortions.
"""

from __future__ import annotations

import logging
from typing import Union, Optional, Any, Dict

import numpy as np
import pandas as pd
from numba import njit
from kronos.quant_spec.bias_override_engine import BiasOverrideEngine
from kronos.quant_spec.override_config_cache import get_cached_point_config_with_engine_fallback

_logger = logging.getLogger("kronos.bias_override.point_16")





@njit(cache=True)
def _compute_point_16_kernel(
    C: np.ndarray,
    V: np.ndarray,
    W_t: np.ndarray,
    epsilon_t: np.ndarray,
    h: float,
) -> np.ndarray:
    """
    JIT Kernel: Per-bar causal Gaussian KDE volume density.

    For each bar t:
      Window = C[max(0, t-W_t[t]) : t], V[...] — strictly causal.
      P_t = C[t]  (KDE self-evaluated at current bar's close price).
      Gaussian weight: w_k = exp(-0.5 * ((P_t - C[k]) / h)^2)
      kde_density[t] = sum(V[k] * w_k) / (cnt * h_safe)

    Equivalent to the original broadcasting approach:
      z_dist = (P_expanded - C_hist) / h_safe
      kernel_weights = exp(-0.5 * z_dist^2)
      kde = (1 / (N * h)) * sum(V_hist * kernel_weights, axis=1)

    The only controlled difference: original pads with mode='edge' for the first N-1 bars
    (filling with C[0]); the kernel uses strictly causal available history.
    Both are correct warmup strategies; the kernel is causally superior.
    """
    n = len(C)
    out = np.zeros(n, dtype=np.float64)

    for t in range(n):
        eps  = epsilon_t[t]
        h_safe = h if h > eps else eps
        w    = int(W_t[t])
        if w < 1:
            w = 1

        start = max(0, t - w)
        # Include bar t itself in window (matches original: P evaluated at C[t], kernel
        # over C_hist which includes C[t] at index t in causal window [t-N+1, t])
        cnt = t - start + 1

        P_t = C[t]
        kde_sum = 0.0
        for k in range(start, t + 1):
            z = (P_t - C[k]) / h_safe
            w_k = np.exp(-0.5 * z * z)
            kde_sum += V[k] * w_k

        kde = kde_sum / (cnt * h_safe)
        if kde != kde or kde > 1e18 or kde < -1e18:
            kde = 0.0
        out[t] = kde

    return out


def compute_point_16_override(
    df: pd.DataFrame,
    W_t: np.ndarray,
    epsilon_t: np.ndarray,
    symbol: str = '',
    **kwargs: Any
) -> pd.Series:
    engine = kwargs.get("engine")
    cfg = get_cached_point_config_with_engine_fallback("point_16", engine)

    if df is None or not isinstance(df, pd.DataFrame):
        raise ValueError(f"[POINT_16] df must be a valid DataFrame for {symbol}")

    _W = np.asarray(W_t)
    w_arr = np.ascontiguousarray(np.full(len(df), float(_W.item() if _W.ndim == 0 else _W[-1])) if _W.ndim == 0 or len(_W) == 1 else _W.astype(np.float64), dtype=np.float64)

    _eps = np.asarray(epsilon_t)
    eps_arr = np.ascontiguousarray(np.full(len(df), float(_eps.item() if _eps.ndim == 0 else _eps[-1])) if _eps.ndim == 0 or len(_eps) == 1 else _eps.astype(np.float64), dtype=np.float64)

    vol_name = kwargs.get("volume_col", cfg.get("volume_col", "volume"))

    diagnostics = {"status": "applied"}
    diagnostics.update({
        "W_t_tail": float(w_arr[-1]) if len(w_arr) > 0 else None,
        "epsilon_t_tail": float(eps_arr[-1]) if len(eps_arr) > 0 else None,
        "input_target": vol_name,
        "config_snapshot": dict(cfg)
    })

    h_val     = float(kwargs.get("bandwidth_h", cfg.get("bandwidth_h", 0.5)))
    close_col = kwargs.get("close_col", cfg.get("close_col", "close"))

    try:
        missing = [c for c in [close_col, vol_name] if c not in df.columns]
        if missing:
            raise ValueError(f"Missing required columns for Point 16: {missing}")

        # Array Extraction & Alignment
        C_arr = np.ascontiguousarray(df[close_col].values, dtype=np.float64)
        V_arr = np.ascontiguousarray(df[vol_name].values,  dtype=np.float64)

        # JIT Boundary
        result_arr = _compute_point_16_kernel(C_arr, V_arr, w_arr, eps_arr, h_val)

        # Index Repackaging
        result = pd.Series(result_arr, index=df.index, name="kde_volume_density")

        if engine is not None:
            engine_res = engine.apply_override(
                point_id="16",
                raw_value=pd.Series(df[vol_name], index=df.index, name="raw_value"),
                override_value=result,
                df=df,
                symbol=symbol,
                diagnostics=diagnostics
            )
            return pd.Series(engine_res, index=df.index, name="kde_volume_density")

        return pd.Series(result, index=df.index, name="kde_volume_density")
        
    except Exception as e:
        _logger.error(f"[POINT_16] Gaussian KDE Profiling failed for {symbol}: {e}")
        fallback_res = pd.Series(0.0, index=df.index, name="kde_volume_density")
        if engine is not None:
            engine.apply_override(
                point_id="16",
                raw_value=pd.Series(0.0, index=df.index, name="override_value"),
                override_value=fallback_res,
                df=df,
                symbol=symbol,
                error=str(e)
            )
        return fallback_res
