"""
Point 06: Discrete Liquidity Filtering Bias - Continuous Amihud Decay Adjuster
(Vectorized & Scalar Hardened Implementation)
"""

from __future__ import annotations

import logging
from typing import Union, Optional, Any, Dict

import numpy as np
import pandas as pd
from numba import njit
from kronos.quant_spec.bias_override_engine import BiasOverrideEngine
from kronos.quant_spec.override_config_cache import get_cached_point_config_with_engine_fallback

_logger = logging.getLogger("kronos.bias_override.point_06")





@njit(cache=True)
def _compute_point_06_kernel(
    C: np.ndarray,
    O: np.ndarray,
    Q: np.ndarray,
    W_t: np.ndarray,
    epsilon_t: np.ndarray,
    lambda_decay: float,
    eps_scale: float,
    eps_min: float,
) -> np.ndarray:
    """
    JIT Kernel: Continuous Amihud Decay weight per bar.

    For each bar t:
      1. Use causal window [t-W_t[t], t-1] strictly (CAUSALITY BARRIER).
      2. Compute |log(C/O)| ratio for each bar in window.
      3. Compute std(Q_window) -> eps_t = max(std * eps_scale, eps_min).
      4. fraction_i = |log(C_i/O_i)| / (Q_i + eps_t).
      5. Rliq_t = mean(fractions_window).
      6. decay_weight = exp(-lambda_decay * Rliq_t).

    Mathematically equivalent to the vectorized sliding_window_view approach.
    """
    n = len(C)
    w_t = np.ones(n, dtype=np.float64)

    for t in range(1, n):
        w = int(W_t[t])
        eps = epsilon_t[t]

        # CAUSALITY BARRIER: only use history strictly up to t-1
        if w < 2 or t < w:
            continue

        start = t - w

        # Compute |log(C/O)| per bar in window
        # Also compute rolling std of Q for dynamic eps_t
        q_mean = 0.0
        for i in range(start, t):
            q_mean += Q[i]
        q_mean /= w

        q_var = 0.0
        for i in range(start, t):
            diff = Q[i] - q_mean
            q_var += diff * diff
        q_var /= w  # population std (matches np.std default)
        q_std = q_var ** 0.5

        eps_t_dyn = q_std * eps_scale
        if eps_t_dyn < eps_min:
            eps_t_dyn = eps_min

        # Compute mean Amihud fraction over window
        rliq = 0.0
        for i in range(start, t):
            o_safe = O[i] if O[i] > eps else eps
            c_safe = C[i] if C[i] > eps else eps
            abs_log_ret = abs(np.log(c_safe / o_safe))
            rliq += abs_log_ret / (Q[i] + eps_t_dyn)
        rliq /= w

        decay = np.exp(-lambda_decay * rliq)
        # Clip to [eps, 1.0]
        if decay < eps:
            decay = eps
        if decay > 1.0:
            decay = 1.0
        w_t[t] = decay

    return w_t


def compute_point_06_override(
    df: pd.DataFrame,
    W_t: np.ndarray,
    epsilon_t: np.ndarray,
    symbol: str = '',
    **kwargs: Any
) -> pd.Series:
    """
    V5 Continuous Amihud Decay Adjuster
    """
    engine = kwargs.get("engine")
    cfg = get_cached_point_config_with_engine_fallback("point_06", engine)
    
    if df is None or not isinstance(df, pd.DataFrame):
        raise ValueError(f"[POINT_06] df must be a valid DataFrame for {symbol}")
        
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
    lambda_val   = float(kwargs.get("lambda_decay", cfg.get("lambda_decay", 2.0)))
    eps_scale_val = float(cfg.get("eps_scale", 1.0))
    eps_min_val  = float(cfg.get("eps_min", 1e-8))
    eps_val      = float(cfg.get("epsilon", eps_arr[-1] if len(eps_arr) > 0 else 1e-8))
    
    try:
        close_col  = kwargs.get("close_col",  cfg.get("close_col",  "close"))
        open_col   = kwargs.get("open_col",   cfg.get("open_col",   "open"))
        vol_col    = kwargs.get("vol_col",    cfg.get("vol_col",    "quote_asset_volume"))
        actual_vol = vol_col if vol_col in df.columns else ("volume" if "volume" in df.columns else None)

        if close_col not in df.columns or open_col not in df.columns or actual_vol is None:
            raise ValueError("Missing required OHLCV columns.")

        # Array Extraction & Alignment
        C_arr = np.ascontiguousarray(df[close_col].values, dtype=np.float64)
        O_arr = np.ascontiguousarray(df[open_col].values, dtype=np.float64)
        Q_arr = np.ascontiguousarray(df[actual_vol].values, dtype=np.float64)

        # JIT Boundary
        result_arr = _compute_point_06_kernel(
            C_arr, O_arr, Q_arr,
            w_arr, eps_arr,
            lambda_val, eps_scale_val, eps_min_val
        )

        # Index Repackaging
        decay_series = pd.Series(result_arr, index=df.index, name="amihud_decay_weight")

        if engine is not None:
            engine_res = engine.apply_override(
                point_id="06",
                raw_value=pd.Series(1.0, index=df.index, name="override_value"),
                override_value=decay_series,
                df=df,
                symbol=symbol,
                diagnostics=diagnostics
            )
            return pd.Series(engine_res, index=df.index, name="amihud_decay_weight")

        return decay_series
        
    except Exception as e:
        _logger.error(f"[POINT_06] Continuous Amihud Decay failed for {symbol}: {e}")
        fallback_res = pd.Series(1.0, index=df.index, name="amihud_decay_weight")
        if engine is not None:
            engine.apply_override(
                point_id="06",
                raw_value=pd.Series(1.0, index=df.index, name="override_value"),
                override_value=fallback_res,
                df=df,
                symbol=symbol,
                error=str(e)
            )
        return fallback_res