"""
Point 13: Fixed Order Flow Proxy Splits - Trade-Intensity Weighted Imbalance (OFI)
(Vectorized Implementation)

Replaces crude symmetrical volume assumptions with a dynamic order flow intensity 
model. Scales net aggressor imbalances synchronously to log-transformed transaction density.
"""

from __future__ import annotations

import logging
from typing import Union, Optional, Any, Dict

import numpy as np
import pandas as pd
from numba import njit
from kronos.quant_spec.bias_override_engine import BiasOverrideEngine
from kronos.quant_spec.override_config_cache import get_cached_point_config_with_engine_fallback

_logger = logging.getLogger("kronos.bias_override.point_13")





@njit(cache=True)
def _compute_point_13_kernel(
    V: np.ndarray,
    TBV: np.ndarray,
    Count: np.ndarray,
    W_t: np.ndarray,
    epsilon_t: np.ndarray,
    eps_scale: float,
    eps_min: float,
) -> np.ndarray:
    """
    JIT Kernel: Trade-Intensity Weighted Imbalance (OFI) per bar.

    For each bar t:
      1. net_taker[t] = 2 * TBV[t] - V[t]
      2. Causal Welford std(Count, ddof=1) over W_t[t] window [t-W:t-1].
      3. eps_t = max(std_count * eps_scale, eps_min).
      4. V_safe = max(V[t], epsilon_t[t]).
      5. OFI[t] = net_taker[t] * log(V_safe / (Count[t] + eps_t)).
      6. NaN/Inf guarded to 0.0.

    Equivalent to the original sliding_window_view + std(ddof=1) vectorized approach.
    """
    n = len(V)
    out = np.zeros(n, dtype=np.float64)

    # Global safe_std of Count for warmup fallback
    g_mean = 0.0
    for i in range(n):
        g_mean += Count[i]
    g_mean /= n if n > 0 else 1.0
    g_m2 = 0.0
    for i in range(n):
        d = Count[i] - g_mean
        g_m2 += d * d
    safe_std = (g_m2 / (n - 1)) ** 0.5 if n > 1 else 1.0

    for t in range(n):
        eps = epsilon_t[t]
        net_taker = 2.0 * TBV[t] - V[t]

        w = int(W_t[t])
        if w < 2:
            w = 2
        start = max(0, t - w)
        count = t - start  # bars [start, t-1], strictly causal

        if count < 2:
            std_count = safe_std
        else:
            # Welford ddof=1 std over Count[start:t]
            mean = 0.0
            m2   = 0.0
            c    = 0
            for i in range(start, t):
                c += 1
                delta  = Count[i] - mean
                mean  += delta / c
                delta2 = Count[i] - mean
                m2    += delta * delta2
            std_count = (m2 / (c - 1)) ** 0.5 if c > 1 else safe_std

        eps_t_dyn = std_count * eps_scale
        if eps_t_dyn < eps_min:
            eps_t_dyn = eps_min

        v_safe = V[t] if V[t] > eps else eps
        denom  = Count[t] + eps_t_dyn
        if denom <= 0.0:
            denom = eps_t_dyn

        ratio = v_safe / denom
        if ratio <= 0.0:
            ratio = eps
        ofi = net_taker * np.log(ratio)

        # NaN/Inf guard
        if ofi != ofi or ofi > 1e18 or ofi < -1e18:
            ofi = 0.0
        out[t] = ofi

    return out


def compute_point_13_override(
    df: pd.DataFrame,
    W_t: np.ndarray,
    epsilon_t: np.ndarray,
    symbol: str = '',
    **kwargs: Any
) -> pd.Series:
    engine = kwargs.get("engine")
    cfg = get_cached_point_config_with_engine_fallback("point_13", engine)

    if df is None or not isinstance(df, pd.DataFrame):
        raise ValueError(f"[POINT_13] df must be a valid DataFrame for {symbol}")

    _W = np.asarray(W_t)
    w_arr = np.ascontiguousarray(np.full(len(df), float(_W.item() if _W.ndim == 0 else _W[-1])) if _W.ndim == 0 or len(_W) == 1 else _W.astype(np.float64), dtype=np.float64)

    _eps = np.asarray(epsilon_t)
    eps_arr = np.ascontiguousarray(np.full(len(df), float(_eps.item() if _eps.ndim == 0 else _eps[-1])) if _eps.ndim == 0 or len(_eps) == 1 else _eps.astype(np.float64), dtype=np.float64)

    vol_name = kwargs.get("volume_col",       cfg.get("volume_col",       "volume"))
    tb_name  = kwargs.get("taker_buy_vol_col", cfg.get("taker_buy_vol_col", "taker_buy_base_asset_volume"))
    tc_name  = kwargs.get("trade_count_col",   cfg.get("trade_count_col",   "trade_count"))

    diagnostics = {"status": "applied"}
    diagnostics.update({
        "W_t_tail": float(w_arr[-1]) if len(w_arr) > 0 else None,
        "epsilon_t_tail": float(eps_arr[-1]) if len(eps_arr) > 0 else None,
        "input_target": tb_name,
        "config_snapshot": dict(cfg)
    })

    scale_val = float(kwargs.get("eps_scale", cfg.get("eps_scale", 1.0)))
    min_val   = float(kwargs.get("eps_min",   cfg.get("eps_min",   1e-8)))

    try:
        missing = [c for c in [vol_name, tb_name, tc_name] if c not in df.columns]
        if missing:
            raise ValueError(f"Missing required execution flow columns for Point 13: {missing}")

        # Array Extraction & Alignment
        V_arr   = np.ascontiguousarray(df[vol_name].values, dtype=np.float64)
        TBV_arr = np.ascontiguousarray(df[tb_name].values,  dtype=np.float64)
        TC_arr  = np.ascontiguousarray(df[tc_name].values,  dtype=np.float64)

        # JIT Boundary
        result_arr = _compute_point_13_kernel(
            V_arr, TBV_arr, TC_arr, w_arr, eps_arr, scale_val, min_val
        )

        # Index Repackaging
        result = pd.Series(result_arr, index=df.index, name="trade_weighted_ofi")

        if engine is not None:
            engine_res = engine.apply_override(
                point_id="13",
                raw_value=pd.Series(df[tb_name], index=df.index, name="raw_value"),
                override_value=result,
                df=df,
                symbol=symbol,
                diagnostics=diagnostics
            )
            return pd.Series(engine_res, index=df.index, name="trade_weighted_ofi")

        return pd.Series(result, index=df.index, name="trade_weighted_ofi")
        
    except Exception as e:
        _logger.error(f"[POINT_13] Trade-Intensity Weighted Imbalance calculation failed for {symbol}: {e}")
        fallback_res = pd.Series(0.0, index=df.index, name="trade_weighted_ofi")
        if engine is not None:
            engine.apply_override(
                point_id="13",
                raw_value=pd.Series(0.0, index=df.index, name="override_value"),
                override_value=fallback_res,
                df=df,
                symbol=symbol,
                error=str(e)
            )
        return fallback_res
