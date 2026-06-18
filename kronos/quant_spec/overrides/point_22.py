"""
Point 22: Linear Bid-Ask Absorption Scaling - Spread-Weighted Directional Delta Absorption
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

_logger = logging.getLogger("kronos.bias_override.point_22")





@njit(cache=True)
def _compute_point_22_kernel(
    H: np.ndarray,
    L: np.ndarray,
    C: np.ndarray,
    V: np.ndarray,
    IDV: np.ndarray,
    W_t: np.ndarray,
    epsilon_t: np.ndarray,
    eps_scale: float,
    eps_min: float,
) -> np.ndarray:
    """
    JIT Kernel: Spread-Weighted Directional Delta Absorption per bar.

    For each bar t:
      Pass A: Causal Welford std(V, ddof=1) over [t-W:t-1] → std_V
      Pass B: eps_dyn = max(std_V * eps_scale, eps_min)
      Pass C:
        dist_bottom = C[t] - L[t]
        dist_top    = H[t] - C[t]
        total_range = H[t] - L[t]
        maker_sell  = V[t] - IDV[t]
        num   = IDV[t]*dist_bottom - maker_sell*dist_top
        denom = (total_range + eps_dyn) * max(V[t], eps_dyn)
        Absorp[t] = clip(num / denom, -1, 1)

    Equivalent to original sliding_window_view std + shift(1) approach.
    """
    n = len(C)
    out = np.zeros(n, dtype=np.float64)

    # Global safe_std of V for warmup fallback
    g_mean = 0.0
    for i in range(n):
        g_mean += V[i]
    g_mean /= n if n > 0 else 1.0
    g_m2 = 0.0
    for i in range(n):
        d = V[i] - g_mean
        g_m2 += d * d
    g_std = (g_m2 / (n - 1)) ** 0.5 if n > 1 else 1.0

    for t in range(n):
        eps = epsilon_t[t]
        w   = int(W_t[t])
        if w < 2:
            w = 2
        start = max(0, t - w)
        count = t - start  # [start, t-1] strictly causal

        # Causal Welford std(V, ddof=1)
        if count < 2:
            std_V = g_std
        else:
            mean = 0.0
            m2   = 0.0
            c    = 0
            for i in range(start, t):
                c += 1
                delta  = V[i] - mean
                mean  += delta / c
                delta2 = V[i] - mean
                m2    += delta * delta2
            std_V = (m2 / (c - 1)) ** 0.5 if c > 1 else g_std

        eps_dyn = std_V * eps_scale
        if eps_dyn < eps_min:
            eps_dyn = eps_min

        dist_bottom = C[t] - L[t]
        dist_top    = H[t] - C[t]
        total_range = H[t] - L[t]
        maker_sell  = V[t] - IDV[t]

        v_safe = V[t] if V[t] > eps else eps
        denom  = (total_range + eps_dyn) * v_safe
        if denom == 0.0:
            denom = eps_dyn

        num   = IDV[t] * dist_bottom - maker_sell * dist_top
        absorp = num / denom

        # clip(-1, 1) + NaN/Inf guard
        if absorp != absorp or absorp > 1e18 or absorp < -1e18:
            absorp = 0.0
        if absorp > 1.0:
            absorp = 1.0
        if absorp < -1.0:
            absorp = -1.0

        out[t] = absorp

    return out


def compute_point_22_override(
    df: pd.DataFrame,
    W_t: np.ndarray,
    epsilon_t: np.ndarray,
    symbol: str = '',
    **kwargs: Any
) -> pd.Series:
    engine = kwargs.get("engine")
    cfg = get_cached_point_config_with_engine_fallback("point_22", engine)

    if df is None or not isinstance(df, pd.DataFrame):
        raise ValueError(f"[POINT_22] df must be a valid DataFrame for {symbol}")

    _W = np.asarray(W_t)
    w_arr = np.ascontiguousarray(np.full(len(df), float(_W.item() if _W.ndim == 0 else _W[-1])) if _W.ndim == 0 or len(_W) == 1 else _W.astype(np.float64), dtype=np.float64)

    _eps = np.asarray(epsilon_t)
    eps_arr = np.ascontiguousarray(np.full(len(df), float(_eps.item() if _eps.ndim == 0 else _eps[-1])) if _eps.ndim == 0 or len(_eps) == 1 else _eps.astype(np.float64), dtype=np.float64)

    vol_name  = kwargs.get("volume_col",        cfg.get("volume_col",        "volume"))
    tb_name   = kwargs.get("taker_buy_vol_col", cfg.get("taker_buy_vol_col", "taker_buy_base_asset_volume"))
    high_col  = kwargs.get("high_col",          cfg.get("high_col",          "high"))
    low_col   = kwargs.get("low_col",           cfg.get("low_col",           "low"))
    close_col = kwargs.get("close_col",         cfg.get("close_col",         "close"))

    col_to_use = vol_name if vol_name in df.columns else "volume"
    tb_to_use  = tb_name  if tb_name  in df.columns else "taker_buy_base_asset_volume"

    diagnostics = {"status": "applied"}
    diagnostics.update({
        "W_t_tail": float(w_arr[-1]) if len(w_arr) > 0 else None,
        "epsilon_t_tail": float(eps_arr[-1]) if len(eps_arr) > 0 else None,
        "input_target": tb_to_use,
        "config_snapshot": dict(cfg)
    })

    eps_scale_val = float(kwargs.get("eps_scale", cfg.get("eps_scale", 1.0)))
    eps_min_val   = float(kwargs.get("eps_min",   cfg.get("eps_min",   1e-8)))

    try:
        missing = [c for c in [high_col, low_col, close_col, col_to_use, tb_to_use] if c not in df.columns]
        if missing:
            raise ValueError(f"Missing required columns for Point 22: {missing}")

        # Array Extraction & Alignment
        H_arr   = np.ascontiguousarray(df[high_col].values,   dtype=np.float64)
        L_arr   = np.ascontiguousarray(df[low_col].values,    dtype=np.float64)
        C_arr   = np.ascontiguousarray(df[close_col].values,  dtype=np.float64)
        V_arr   = np.ascontiguousarray(df[col_to_use].values, dtype=np.float64)
        IDV_arr = np.ascontiguousarray(df[tb_to_use].values,  dtype=np.float64)

        # JIT Boundary
        result_arr = _compute_point_22_kernel(
            H_arr, L_arr, C_arr, V_arr, IDV_arr,
            w_arr, eps_arr, eps_scale_val, eps_min_val
        )

        # Index Repackaging
        result = pd.Series(result_arr, index=df.index, name="delta_absorption")

        if engine is not None:
            engine_res = engine.apply_override(
                point_id="22",
                raw_value=pd.Series(df[tb_to_use], index=df.index, name="raw_value"),
                override_value=result,
                df=df,
                symbol=symbol,
                diagnostics=diagnostics
            )
            return pd.Series(engine_res, index=df.index, name="delta_absorption")

        return pd.Series(result, index=df.index, name="delta_absorption")
    except Exception as e:
        _logger.error(f"[POINT_22] Spread-Weighted Directional Delta Absorption failed for {symbol}: {e}")
        fallback_res = pd.Series(0.0, index=df.index, name="delta_absorption")
        if engine is not None:
            engine.apply_override(
                point_id="22",
                raw_value=pd.Series(0.0, index=df.index, name="override_value"),
                override_value=fallback_res,
                df=df,
                symbol=symbol,
                error=str(e)
            )
        return fallback_res