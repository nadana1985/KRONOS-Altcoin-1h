"""
Point 02: Rigid Feature Window Bias - Dynamic Volatility-Scaled Lookback Adaptation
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

_logger = logging.getLogger("kronos.bias_override.point_02")


@njit(cache=True)
def _vol_scaled_window_scalar(
    base_window: float,
    sigma_rel: float,
    gamma: float,
    min_lookback: float,
    max_lookback: float,
) -> int:
    """
    Private inlined scalar helper for volatility-scaled window.
    Formula matches compute_dynamic_lookback_windows exactly:
      W = round( base * (1 + sigma_rel) ** (-gamma) )
    NOTE: This is different from utils.compute_volatility_scaled_window which uses
      base * (1 + rel_vol**(-gamma)). We match the Pandas vectorized formula here.
    """
    if sigma_rel <= 0.0 or sigma_rel != sigma_rel:  # isnan check via NaN != NaN
        sigma_rel = 1.0
    factor = (1.0 + sigma_rel) ** (-gamma)
    scaled = int(round(base_window * factor))
    if scaled < int(min_lookback):
        scaled = int(min_lookback)
    if scaled > int(max_lookback):
        scaled = int(max_lookback)
    return scaled


@njit(cache=True)
def _compute_point_02_kernel(
    close_arr: np.ndarray,
    W_t: np.ndarray,
    epsilon_t: np.ndarray,
    W_base: float,
    gamma: float,
    short_w: int,
    long_w: int,
    W_min: int,
    W_max: int,
) -> np.ndarray:
    """
    JIT Kernel: causal volatility-scaled dynamic lookback window per bar.

    For each bar t:
      1. Compute log returns up to t-1 (strictly causal).
      2. Compute rolling std over short_w and long_w windows using Welford online variance.
      3. sigma_rel = sigma_short / sigma_long (safe: defaults to 1.0 when sigma_long <= 0).
      4. W_t_raw = round(W_base * (1 + sigma_rel) ** (-gamma)).
      5. Clip to [W_min, W_max].

    Mathematically equivalent to the Pandas rolling std approach with shift(1).
    """
    n = len(close_arr)
    out = np.full(n, W_base, dtype=np.float64)

    for t in range(1, n):
        eps = epsilon_t[t]

        # CAUSALITY BARRIER: log returns strictly up to t-1
        # Need at least long_w+1 bars to compute both windows
        if t < long_w + 1:
            out[t] = W_base
            continue

        # Compute short std using Welford (bars [t-short_w, t-1])
        s_start = max(0, t - short_w)
        s_count = 0
        s_mean = 0.0
        s_M2 = 0.0
        for i in range(s_start, t):
            if close_arr[i] <= 0.0 or close_arr[i - 1] <= 0.0:
                continue
            ret = close_arr[i] / close_arr[i - 1]
            if ret <= eps:
                ret = eps
            r = ret  # log approx: use ratio directly; log computed below
            # We need log(close[i]/close[i-1])
            # Numba supports math.log but not np.log inside loop cleanly
            # Use Newton approximation: ln(x) ≈ 2*(x-1)/(x+1) for x near 1
            # For precision, compute via: ln(ratio) using series
            # Numba does support np.log on scalars:
            log_r = np.log(r)
            s_count += 1
            delta = log_r - s_mean
            s_mean += delta / s_count
            delta2 = log_r - s_mean
            s_M2 += delta * delta2

        sigma_short = np.sqrt(s_M2 / s_count) if s_count >= 2 else 0.0

        # Compute long std using Welford (bars [t-long_w, t-1])
        l_start = max(0, t - long_w)
        l_count = 0
        l_mean = 0.0
        l_M2 = 0.0
        for i in range(l_start, t):
            if close_arr[i] <= 0.0 or close_arr[i - 1] <= 0.0:
                continue
            ret = close_arr[i] / close_arr[i - 1]
            if ret <= eps:
                ret = eps
            log_r = np.log(ret)
            l_count += 1
            delta = log_r - l_mean
            l_mean += delta / l_count
            delta2 = log_r - l_mean
            l_M2 += delta * delta2

        sigma_long = np.sqrt(l_M2 / l_count) if l_count >= 2 else 0.0

        # sigma_rel = sigma_short / sigma_long, fallback to 1.0
        if sigma_long <= 0.0:
            sigma_rel = 1.0
        else:
            sigma_rel = sigma_short / sigma_long
            if sigma_rel != sigma_rel or sigma_rel <= 0.0:  # nan or inf guard
                sigma_rel = 1.0

        # Apply vol-scaling formula
        w_raw = _vol_scaled_window_scalar(
            W_base, sigma_rel, gamma,
            float(W_min), float(W_max)
        )
        out[t] = float(w_raw)

    return out





def compute_point_02_override(
    df: pd.DataFrame,
    W_t: np.ndarray,
    epsilon_t: np.ndarray,
    symbol: str = '',
    **kwargs: Any
) -> pd.Series:
    """
    Standardized entrypoint routing to Dynamic Volatility-Scaled Lookback calculations.
    
    V5 Sovereign Contract:
    - W_t and epsilon_t are mandatory for forward compatibility.
    - Operates strictly on DataFrames (vectorized).
    - Always returns a pd.Series to maintain a consistent downstream contract.
    """
    engine = kwargs.get("engine")
    cfg = get_cached_point_config_with_engine_fallback("point_02", engine)
    
    # === STRICT MANDATORY VALIDATION ===
    if df is None or not isinstance(df, pd.DataFrame):
        _logger.error(f"[POINT_02_MIGRATION] Legacy scalar/non-DataFrame call detected for {symbol}. V5 requires vectorized DataFrame.")
        raise ValueError(f"[POINT_02] df must be a valid DataFrame for {symbol}")

    price_col = kwargs.get("price_col", cfg.get("price_col", "close"))
    if price_col not in df.columns:
        raise ValueError(f"[POINT_02] '{price_col}' column missing in df for {symbol}")

    if W_t is None or epsilon_t is None:
        _logger.error(f"[POINT_02_MIGRATION] Missing W_t or epsilon_t for {symbol}. V5 Sovereign Contract requires these.")
        raise ValueError(f"[POINT_02] W_t and epsilon_t are mandatory for {symbol}")

    _W = np.asarray(W_t)
    w_arr = np.ascontiguousarray(np.full(len(df), float(_W.item() if _W.ndim == 0 else _W[-1])) if _W.ndim == 0 or len(_W) == 1 else _W.astype(np.float64), dtype=np.float64)

    _eps = np.asarray(epsilon_t)
    eps_arr = np.ascontiguousarray(np.full(len(df), float(_eps.item() if _eps.ndim == 0 else _eps[-1])) if _eps.ndim == 0 or len(_eps) == 1 else _eps.astype(np.float64), dtype=np.float64)

    W_base = int(kwargs.get("base_window") or cfg.get("base_window", 100))
    g = float(kwargs.get("gamma") or cfg.get("gamma", 0.5))
    short_w = int(kwargs.get("short_window") or cfg.get("vectorized_short_window", 20))
    long_w = int(kwargs.get("long_window") or cfg.get("vectorized_long_window", 100))
    W_min = int(kwargs.get("W_min") or cfg.get("vectorized_min_window", 10))
    W_max = int(kwargs.get("W_max") or cfg.get("vectorized_max_window", 500))

    try:
        # Array Extraction & Alignment
        close_arr = np.ascontiguousarray(df[price_col].values, dtype=np.float64)

        # JIT Boundary
        result_arr = _compute_point_02_kernel(
            close_arr, w_arr, eps_arr,
            float(W_base), g, short_w, long_w, W_min, W_max
        )

        # Index Repackaging
        new_val_series = pd.Series(result_arr, index=df.index, name="dynamic_window")

        if engine is not None:
            engine.apply_override(
                point_id="02",
                raw_value=pd.Series(float(W_base), index=df.index, name="raw_value"),
                override_value=new_val_series,
                df=df,
                symbol=symbol,
                diagnostics={"status": "success", "contract": "V5_strict"}
            )

        return new_val_series

    except Exception as e:
        _logger.error(f"[POINT_02] Failed for {symbol}: {e}")
        fallback_series = pd.Series(np.full(len(df), W_base, dtype=float), index=df.index, name="dynamic_window")

        if engine is not None:
            engine.apply_override(
                point_id="02",
                raw_value=pd.Series(float(W_base), index=df.index, name="raw_value"),
                override_value=fallback_series,
                df=df,
                symbol=symbol,
                error=str(e)
            )
        return fallback_series