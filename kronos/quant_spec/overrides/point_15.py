"""
Point 15: Symmetric Path-Risk Target Boundaries - Skewness-Weighted Asymmetric Barriers
(Vectorized & Scalar Hardened Implementation)
"""

from __future__ import annotations

import logging
from typing import Union, Optional, Any, Tuple, Dict

import numpy as np
import pandas as pd
from numba import njit
from kronos.quant_spec.bias_override_engine import BiasOverrideEngine
from kronos.quant_spec.override_config_cache import get_cached_point_config_with_engine_fallback

_logger = logging.getLogger("kronos.bias_override.point_15")





@njit(cache=True)
def _compute_point_15_kernel(
    C: np.ndarray,
    W_t: np.ndarray,
    epsilon_t: np.ndarray,
    phi: float,
    min_scale: float,
) -> tuple:
    """
    JIT Kernel: Skewness-Weighted Asymmetric Barriers per bar.

    For each bar t (using causal window [t-W:t-1], shift-1):
      Pass A: Welford std (ddof=1) of log_ret -> sigma_t
      Pass B: Two-pass Fisher-Pearson adjusted skewness of log_ret -> gamma_skew_t
        Formula (validated vs pandas.Series.skew()):
          adj = n / ((n-1)(n-2))
          skew = adj * sum((x-mean)^3) / std^3
      Pass C:
        barrier_upper = max(phi*sigma*(1+skew), phi*sigma*min_scale)
        barrier_lower = min(-phi*sigma*(1-skew), -phi*sigma*min_scale)

    Equivalent to:
      sigma_t = rolling(W).std(ddof=1).shift(1)
      gamma_skew_t = rolling(W).skew().shift(1)
    """
    n = len(C)
    upper = np.zeros(n, dtype=np.float64)
    lower = np.zeros(n, dtype=np.float64)

    # Pre-compute log returns
    log_ret = np.zeros(n, dtype=np.float64)
    for t in range(1, n):
        eps = epsilon_t[t]
        c_prev = C[t - 1] if C[t - 1] > eps else eps
        c_curr = C[t]     if C[t]     > eps else eps
        log_ret[t] = np.log(c_curr / c_prev)

    for t in range(n):
        eps = epsilon_t[t]
        w   = int(W_t[t])
        if w < 3:
            w = 3  # minimum for skewness to be defined

        # CAUSALITY BARRIER: window [t-w, t-1]
        start = max(0, t - w)
        cnt   = t - start  # number of causal bars

        if cnt < 2:
            # Not enough data: emit zeros
            upper[t] = 0.0
            lower[t] = 0.0
            continue

        # Pass A: Welford mean + M2 + M3
        mean = 0.0
        c    = 0
        for i in range(start, t):
            c += 1
            delta  = log_ret[i] - mean
            mean  += delta / c

        m2 = 0.0
        m3 = 0.0
        for i in range(start, t):
            d   = log_ret[i] - mean
            d2  = d * d
            m2 += d2
            m3 += d2 * d

        # ddof=1 std
        sigma = (m2 / (cnt - 1)) ** 0.5 if cnt > 1 else 0.0

        # Pass B: Fisher-Pearson adjusted skewness
        if cnt >= 3 and sigma > eps:
            adj   = float(cnt) / ((cnt - 1) * (cnt - 2))
            skew  = adj * m3 / (sigma ** 3)
            # NaN/Inf guard
            if skew != skew or skew > 1e6 or skew < -1e6:
                skew = 0.0
        else:
            skew = 0.0

        # Pass C: Asymmetric barriers
        raw_upper =  phi * sigma * (1.0 + skew)
        raw_lower = -phi * sigma * (1.0 - skew)
        floor_u   =  phi * sigma * min_scale
        floor_l   = -phi * sigma * min_scale

        bu = raw_upper if raw_upper > floor_u else floor_u
        bl = raw_lower if raw_lower < floor_l else floor_l

        # NaN/Inf guard
        if bu != bu or bu > 1e18 or bu < -1e18:
            bu = 0.0
        if bl != bl or bl > 1e18 or bl < -1e18:
            bl = 0.0

        upper[t] = bu
        lower[t] = bl

    return upper, lower


def compute_point_15_override(
    df: pd.DataFrame,
    W_t: np.ndarray,
    epsilon_t: np.ndarray,
    symbol: str = '',
    **kwargs: Any
) -> pd.DataFrame:
    """
    V5 Skewness-Weighted Asymmetric Barriers
    Strictly returns a DataFrame with 'barrier_upper' and 'barrier_lower'.
    """
    engine = kwargs.get("engine")
    cfg = get_cached_point_config_with_engine_fallback("point_15", engine)
    
    if df is None or not isinstance(df, pd.DataFrame) or "close" not in df.columns:
        return pd.DataFrame(index=df.index if df is not None else None)
        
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

    phi_val       = float(cfg.get("phi",       2.0))
    min_scale_val = float(cfg.get("min_scale", 0.1))
    close_col     = kwargs.get("close_col", cfg.get("close_col", "close"))

    try:
        if close_col not in df.columns:
            return pd.DataFrame(index=df.index)

        # Array Extraction & Alignment
        C_arr = np.ascontiguousarray(df[close_col].values, dtype=np.float64)

        # JIT Boundary
        upper_arr, lower_arr = _compute_point_15_kernel(
            C_arr, w_arr, eps_arr, phi_val, min_scale_val
        )

        # Index Repackaging
        upper = pd.Series(upper_arr, index=df.index, name="barrier_upper")
        lower = pd.Series(lower_arr, index=df.index, name="barrier_lower")

        result_df = pd.DataFrame({"barrier_upper": upper, "barrier_lower": lower}, index=df.index)

        if engine is not None:
            engine_res_u = engine.apply_override(
                point_id="15_u",
                raw_value=pd.Series(0.02, index=df.index, name="override_value"),
                override_value=upper,
                df=df,
                symbol=symbol,
                diagnostics=diagnostics
            )
            engine_res_l = engine.apply_override(
                point_id="15_l",
                raw_value=pd.Series(-0.02, index=df.index, name="override_value"),
                override_value=lower,
                df=df,
                symbol=symbol,
                diagnostics=diagnostics
            )
            return pd.DataFrame({
                "barrier_upper": pd.Series(engine_res_u, index=df.index, name="override_value"),
                "barrier_lower": pd.Series(engine_res_l, index=df.index, name="override_value")
            })

        return result_df
        
    except Exception as e:
        _logger.error(f"[POINT_15] Asymmetric Barrier calculation failed for {symbol}: {e}")
        fallback_df = pd.DataFrame({
            "barrier_upper": pd.Series(0.02, index=df.index, name="override_value"),
            "barrier_lower": pd.Series(-0.02, index=df.index, name="override_value")
        })
        if engine is not None:
            engine.apply_override(
                point_id="15",
                raw_value=pd.Series(0.02, index=df.index, name="override_value"),
                override_value=fallback_df,
                df=df,
                symbol=symbol,
                error=str(e)
            )
        return fallback_df