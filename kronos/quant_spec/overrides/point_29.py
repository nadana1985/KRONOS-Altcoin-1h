"""
Point 29: Linear Trend-Exhaustion Proxies - Non-Parametric Kendall's Tau Momentum Exhaustion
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

_logger = logging.getLogger("kronos.bias_override.point_29")





@njit(cache=True)
def _compute_point_29_kernel(
    C: np.ndarray,
    W_t: np.ndarray,
    epsilon_t: np.ndarray,
) -> np.ndarray:
    """
    JIT Kernel: Rolling Kendall's Tau Momentum Exhaustion per bar.

    For each bar t (causal window [t-W:t-1], shift-1):
      concordance = sum(sign(C[j] - C[i]) for all j > i in [start, t))
      denom       = 0.5 * count * (count - 1)
      tau[t]      = concordance / denom   (in [-1, 1])

    O(W^2) per bar.  Equivalent to: original np.triu_indices vectorised approach.
    Bar 0 / insufficient warmup: tau = 0.0 (neutral).
    """
    n = len(C)
    out = np.zeros(n, dtype=np.float64)

    for t in range(n):
        w     = int(W_t[t])
        if w < 2:
            w = 2
        start = max(0, t - w)
        count = t - start  # [start, t-1] strictly causal

        if count < 2:
            out[t] = 0.0
            continue

        concordance = 0
        for j in range(start, t):
            for i in range(start, j):
                diff = C[j] - C[i]
                if diff > 0.0:
                    concordance += 1
                elif diff < 0.0:
                    concordance -= 1

        denom = 0.5 * count * (count - 1.0)
        tau   = concordance / denom if denom > 0.0 else 0.0

        if tau > 1.0:
            tau = 1.0
        if tau < -1.0:
            tau = -1.0
        if tau != tau:
            tau = 0.0
        out[t] = tau

    return out


def compute_point_29_override(
    df: pd.DataFrame,
    W_t: np.ndarray,
    epsilon_t: np.ndarray,
    symbol: str = '',
    **kwargs: Any
) -> pd.Series:
    """
    V5 Linear Trend-Exhaustion Proxies - Non-Parametric Kendall's Tau Momentum Exhaustion
    """
    engine = kwargs.get("engine")
    cfg = get_cached_point_config_with_engine_fallback("point_29", engine)
    
    if df is None or df.empty:
        return pd.Series(name="kendall_tau_exhaustion", dtype=np.float64)
        
    _W = np.asarray(W_t)
    w_arr = np.ascontiguousarray(np.full(len(df), float(_W.item() if _W.ndim == 0 else _W[-1])) if _W.ndim == 0 or len(_W) == 1 else _W.astype(np.float64), dtype=np.float64)

    _eps = np.asarray(epsilon_t)
    eps_arr = np.ascontiguousarray(np.full(len(df), float(_eps.item() if _eps.ndim == 0 else _eps[-1])) if _eps.ndim == 0 or len(_eps) == 1 else _eps.astype(np.float64), dtype=np.float64)

    n = len(df)
    if len(w_arr) != n or len(eps_arr) != n:
        raise ValueError(f"[POINT_29] Shape mismatch: df({n}), W_t({len(w_arr)}), epsilon_t({len(eps_arr)})")

    close_col = kwargs.get("close_col", cfg.get("close_col", "close"))

    diagnostics = {"status": "applied"}
    diagnostics.update({
        "W_t_tail": float(w_arr[-1]) if len(w_arr) > 0 else None,
        "epsilon_t_tail": float(eps_arr[-1]) if len(eps_arr) > 0 else None,
        "input_target": close_col,
        "config_snapshot": dict(cfg)
    })

    try:
        if close_col not in df.columns:
            raise ValueError("Missing required column 'close' for Point 29.")

        # Array Extraction & Alignment
        C_arr = np.ascontiguousarray(df[close_col].values, dtype=np.float64)

        # JIT Boundary
        result_arr = _compute_point_29_kernel(C_arr, w_arr, eps_arr)

        # Index Repackaging
        result = pd.Series(result_arr, index=df.index, name="kendall_tau_exhaustion")

        if engine is not None:
            engine_res = engine.apply_override(
                point_id="29",
                raw_value=pd.Series(0.0, index=df.index, name="raw_value"),
                override_value=result,
                df=df,
                symbol=symbol,
                diagnostics=diagnostics
            )
            return pd.Series(engine_res, index=df.index, name="kendall_tau_exhaustion")

        return pd.Series(result, index=df.index, name="kendall_tau_exhaustion")
    except Exception as e:
        _logger.error(f"[POINT_29] Non-Parametric Kendall's Tau calculation failed for {symbol}: {e}")
        fallback_res = pd.Series(0.0, index=df.index, name="kendall_tau_exhaustion")
        if engine is not None:
            engine.apply_override(
                point_id="29",
                raw_value=pd.Series(0.0, index=df.index, name="override_value"),
                override_value=fallback_res,
                df=df,
                symbol=symbol,
                error=str(e)
            )
        return fallback_res