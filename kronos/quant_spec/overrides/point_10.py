"""
Point 10: Sessional Latency Bias - Systemic Timestamp Latency Truncation
(Vectorized Implementation)
"""

from __future__ import annotations

import time
import logging
from typing import Union, Optional, Any, Dict

import numpy as np
import pandas as pd
from numba import njit
from kronos.quant_spec.bias_override_engine import BiasOverrideEngine
from kronos.quant_spec.override_config_cache import get_cached_point_config_with_engine_fallback

_logger = logging.getLogger("kronos.bias_override.point_10")





@njit(cache=True)
def _compute_point_10_kernel(
    CT_arr: np.ndarray,
    W_t: np.ndarray,
    epsilon_t: np.ndarray,
    system_time_ms: float,
    tau: float,
) -> np.ndarray:
    """
    JIT Kernel: per-bar boolean latency truncation mask.
    truncate_mask[t] = (system_time_ms - CT_arr[t]) >= tau

    Mathematically identical to the original vectorised expression:
      (system_time_ms - CT_arr) >= tau_measured_latency
    W_t and epsilon_t are accepted for Sovereign interface uniformity.
    """
    n = len(CT_arr)
    out = np.zeros(n, dtype=np.bool_)
    for t in range(n):
        out[t] = (system_time_ms - CT_arr[t]) >= tau
    return out


def compute_point_10_override(
    df: pd.DataFrame,
    W_t: np.ndarray,
    epsilon_t: np.ndarray,
    symbol: str = '',
    **kwargs: Any
) -> pd.Series:
    engine = kwargs.get("engine")
    cfg = get_cached_point_config_with_engine_fallback("point_10", engine)

    if df is None or not isinstance(df, pd.DataFrame):
        raise ValueError(f"[POINT_10] df must be a valid DataFrame for {symbol}")
    _W = np.asarray(W_t)
    w_arr = np.full(len(df), float(_W.item() if _W.ndim == 0 else _W[-1])) if _W.ndim == 0 or len(_W) == 1 else _W.astype(np.float64)
    
    _eps = np.asarray(epsilon_t)
    eps_arr = np.full(len(df), float(_eps.item() if _eps.ndim == 0 else _eps[-1])) if _eps.ndim == 0 or len(_eps) == 1 else _eps.astype(np.float64)

    _W = np.asarray(W_t)
    w_arr = np.ascontiguousarray(np.full(len(df), float(_W.item() if _W.ndim == 0 else _W[-1])) if _W.ndim == 0 or len(_W) == 1 else _W.astype(np.float64), dtype=np.float64)

    _eps = np.asarray(epsilon_t)
    eps_arr = np.ascontiguousarray(np.full(len(df), float(_eps.item() if _eps.ndim == 0 else _eps[-1])) if _eps.ndim == 0 or len(_eps) == 1 else _eps.astype(np.float64), dtype=np.float64)

    diagnostics = {"status": "applied"}
    diagnostics.update({
        "W_t_tail": float(w_arr[-1]) if len(w_arr) > 0 else None,
        "epsilon_t_tail": float(eps_arr[-1]) if len(eps_arr) > 0 else None,
        "input_target": kwargs.get("timestamp_col", cfg.get("timestamp_col", "timestamp")),
        "config_snapshot": dict(cfg)
    })

    t_col   = kwargs.get("timestamp_col", cfg.get("timestamp_col", "timestamp"))
    tau_val = float(kwargs.get("tau_measured_latency", cfg.get("tau_measured_latency", 500.0)))
    sys_time = float(kwargs.get("system_time_ms") or time.time() * 1000.0)

    try:
        if t_col not in df.columns:
            fallback_col = cfg.get("fallback_timestamp_col", "timestamp")
            t_col = fallback_col if fallback_col in df.columns else None
            if t_col is None:
                raise ValueError(f"Required millisecond timestamp column missing.")

        # Array Extraction & Alignment
        CT_arr = np.ascontiguousarray(df[t_col].values, dtype=np.float64)

        # JIT Boundary
        result_arr = _compute_point_10_kernel(CT_arr, w_arr, eps_arr, sys_time, tau_val)

        # Index Repackaging
        result = pd.Series(result_arr, index=df.index, name="latency_truncate_mask")

        if engine is not None:
            engine_res = engine.apply_override(
                point_id="10",
                raw_value=pd.Series(df[t_col], index=df.index, name="raw_value"),
                override_value=result.astype(float),
                df=df,
                symbol=symbol,
                diagnostics=diagnostics
            )
            return pd.Series(engine_res, index=df.index, name="latency_truncate_mask")

        return pd.Series(result, index=df.index, name="latency_truncate_mask")
    except Exception as e:
        _logger.error(f"[POINT_10] Systemic Timestamp Latency Truncation failed for {symbol}: {e}")
        fallback_res = pd.Series(1.0, index=df.index, name="latency_truncate_mask")
        if engine is not None:
            engine.apply_override(
                point_id="10",
                raw_value=pd.Series(df[t_col] if 't_col' in locals() and t_col in df.columns else pd.Series(0.0, index=df.index, name="override_value"), index=df.index, name="raw_value"),
                override_value=fallback_res,
                df=df,
                symbol=symbol,
                error=str(e)
            )
        return fallback_res
