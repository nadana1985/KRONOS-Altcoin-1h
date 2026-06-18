"""
Point 12: Binary Volatility Regime Boundaries - Continuous Variance Mixture Z-Scores
(Vectorized Implementation)

Replaces rigid binary state partitioning (e.g., ADX > 50) with continuous normalized
volatility Z-scores. Identifies and scales structural regime shifts probabilistically
without forcing continuous variance data into artificial categorical bins.
"""

from __future__ import annotations

import logging
from typing import Union, Optional, Any, Dict

import numpy as np
import pandas as pd
from numba import njit
from kronos.quant_spec.bias_override_engine import BiasOverrideEngine
from kronos.quant_spec.override_config_cache import get_cached_point_config_with_engine_fallback

_logger = logging.getLogger("kronos.bias_override.point_12")





@njit(cache=True)
def _welford_var_ddof1(arr: np.ndarray, start: int, end: int) -> float:
    """
    Inline Welford variance (ddof=1) over arr[start:end].
    Returns 0.0 if fewer than 2 elements.
    """
    count = 0
    mean  = 0.0
    m2    = 0.0
    for i in range(start, end):
        count += 1
        delta  = arr[i] - mean
        mean  += delta / count
        delta2 = arr[i] - mean
        m2    += delta * delta2
    return m2 / (count - 1) if count > 1 else 0.0


@njit(cache=True)
def _welford_mean_std_ddof1(arr: np.ndarray, start: int, end: int):
    """
    Returns (mean, std_ddof1) over arr[start:end].
    Returns (arr[start], 1.0) as safe fallback if fewer than 2 elements.
    """
    count = 0
    mean  = 0.0
    m2    = 0.0
    for i in range(start, end):
        count += 1
        delta  = arr[i] - mean
        mean  += delta / count
        delta2 = arr[i] - mean
        m2    += delta * delta2
    if count < 2:
        return mean, 1.0
    return mean, (m2 / (count - 1)) ** 0.5


@njit(cache=True)
def _compute_point_12_kernel(
    C: np.ndarray,
    W_t: np.ndarray,
    epsilon_t: np.ndarray,
    W_short: int,
    W_long: int,
    W_anchor: int,
) -> np.ndarray:
    """
    JIT Kernel: Continuous Variance Mixture Z-Score per bar.

    Pass 1: log_ret[t] = log(C[t] / C[t-1]).
    Pass 2: sigma2_short[t] = causal Welford var(log_ret, W_short, ddof=1) over [t-W_short, t-1].
    Pass 3: sigma2_long[t]  = causal Welford var(log_ret, W_long,  ddof=1) over [t-W_long,  t-1].
    Pass 4: R_t = sigma2_short[t] / max(sigma2_long[t], eps).
    Pass 5: Z_t = (R_t - mu_R[t-1]) / max(sigma_R[t-1], eps)
            where mu_R, sigma_R are causal Welford mean+std of R over W_anchor.

    Equivalent to the sliding_window_view + np.var(ddof=1) + shift(1) approach.
    All ddof=1 to match pandas/numpy convention.
    """
    n = len(C)
    out = np.zeros(n, dtype=np.float64)

    # Pass 1: log returns
    log_ret = np.zeros(n, dtype=np.float64)
    for t in range(1, n):
        eps = epsilon_t[t]
        c_prev = C[t - 1] if C[t - 1] > eps else eps
        c_curr = C[t]     if C[t]     > eps else eps
        log_ret[t] = np.log(c_curr / c_prev)

    # Passes 2-3: per-bar variance ratio R_t
    R = np.zeros(n, dtype=np.float64)
    for t in range(n):
        # sigma2_short: causal [t-W_short, t-1]
        s_start = max(0, t - W_short)
        s2_short = _welford_var_ddof1(log_ret, s_start, t)

        # sigma2_long: causal [t-W_long, t-1]
        l_start = max(0, t - W_long)
        s2_long  = _welford_var_ddof1(log_ret, l_start, t)

        eps = epsilon_t[t]
        denom = s2_long if s2_long > eps else eps
        R[t] = s2_short / denom

    # Pass 5: Z-normalise R using causal Welford mean+std over W_anchor
    for t in range(n):
        a_start = max(0, t - W_anchor)
        # Use [a_start, t-1] for mu/sigma (shift-1 causality)
        if t == 0:
            mu_prev    = 1.0
            sigma_prev = 1.0
        else:
            mu_prev, sigma_prev = _welford_mean_std_ddof1(R, a_start, t)
            if sigma_prev < epsilon_t[t]:
                sigma_prev = epsilon_t[t]

        Z = (R[t] - mu_prev) / sigma_prev
        # NaN/Inf guard
        if Z != Z or Z > 1e18 or Z < -1e18:
            Z = 0.0
        out[t] = Z

    return out


def compute_point_12_override(
    df: pd.DataFrame,
    W_t: np.ndarray,
    epsilon_t: np.ndarray,
    symbol: str = '',
    **kwargs: Any
) -> pd.Series:
    engine = kwargs.get("engine")
    cfg = get_cached_point_config_with_engine_fallback("point_12", engine)

    if df is None or not isinstance(df, pd.DataFrame):
        raise ValueError(f"[POINT_12] df must be a valid DataFrame for {symbol}")

    _W = np.asarray(W_t)
    w_arr = np.ascontiguousarray(np.full(len(df), float(_W.item() if _W.ndim == 0 else _W[-1])) if _W.ndim == 0 or len(_W) == 1 else _W.astype(np.float64), dtype=np.float64)

    _eps = np.asarray(epsilon_t)
    eps_arr = np.ascontiguousarray(np.full(len(df), float(_eps.item() if _eps.ndim == 0 else _eps[-1])) if _eps.ndim == 0 or len(_eps) == 1 else _eps.astype(np.float64), dtype=np.float64)

    diagnostics = {"status": "applied"}
    diagnostics.update({
        "W_t_tail": float(w_arr[-1]) if len(w_arr) > 0 else None,
        "epsilon_t_tail": float(eps_arr[-1]) if len(eps_arr) > 0 else None,
        "input_target": "close",
        "config_snapshot": dict(cfg)
    })

    w_tail       = int(w_arr[-1]) if len(w_arr) > 0 else 20
    w_short_val  = int(kwargs.get("W_short",  cfg.get("W_short",  w_tail)))
    w_long_val   = int(kwargs.get("W_long",   cfg.get("W_long",   w_tail * 4)))
    w_anchor_val = int(kwargs.get("W_anchor", cfg.get("W_anchor", w_tail * 2)))
    close_col    = kwargs.get("close_col",   cfg.get("close_col", "close"))

    try:
        if close_col not in df.columns:
            raise ValueError(f"DataFrame must contain a '{close_col}' column to compute Volatility Z-Scores.")

        # Array Extraction & Alignment
        C_arr = np.ascontiguousarray(df[close_col].values, dtype=np.float64)

        # JIT Boundary
        result_arr = _compute_point_12_kernel(
            C_arr, w_arr, eps_arr,
            w_short_val, w_long_val, w_anchor_val
        )

        # Index Repackaging
        result = pd.Series(result_arr, index=df.index, name="vol_z_score")

        if engine is not None:
            engine_res = engine.apply_override(
                point_id="12",
                raw_value=pd.Series(df[close_col], index=df.index, name="raw_value"),
                override_value=result,
                df=df,
                symbol=symbol,
                diagnostics=diagnostics
            )
            return pd.Series(engine_res, index=df.index, name="vol_z_score")

        return pd.Series(result, index=df.index, name="vol_z_score")
        
    except Exception as e:
        _logger.error(f"[POINT_12] Variance Mixture Z-Score failed for {symbol}: {e}")
        fallback_res = pd.Series(0.0, index=df.index, name="vol_z_score")
        if engine is not None:
            engine.apply_override(
                point_id="12",
                raw_value=pd.Series(df.get("close", pd.Series(0.0, index=df.index, name="override_value")), index=df.index, name="raw_value"),
                override_value=fallback_res,
                df=df,
                symbol=symbol,
                error=str(e)
            )
        return fallback_res
