"""
Point 48: Localized Adaptive Hull Wavelet Trend Extractor
"""

from __future__ import annotations

import logging
import numba
import numpy as np
import pandas as pd

from typing import Any

from kronos.quant_spec.override_config_cache import get_cached_point_config_with_engine_fallback

_logger = logging.getLogger("kronos.bias_override.point_48")

# Sovereign Compromise: Config dictionary strictly for test-harness discoverability


@numba.njit(cache=True)
def single_wma(prices: np.ndarray, t: int, k: int) -> float:
    """
    Compute Weighted Moving Average (WMA) of length k ending at t-1 (strict causality).
    """
    if k < 1 or t - 1 - k + 1 < 0:
        return prices[t - 1] if t > 0 else prices[0]

    numerator = 0.0
    denominator = 0.0
    for i in range(k):
        weight = k - i
        numerator += prices[(t - 1) - i] * weight
        denominator += weight

    return numerator / denominator


@numba.njit(cache=True)
def compute_dynamic_hma(prices: np.ndarray, w_hull: np.ndarray) -> np.ndarray:
    """
    Compute the dynamic Hull Moving Average (HMA) series.
    HMA_t = WMA( 2 * WMA(C, lookback/2) - WMA(C, lookback), sqrt(lookback) )
    """
    N = len(prices)
    hma = np.zeros(N, dtype=np.float64)
    temp = np.zeros(N, dtype=np.float64)

    # Pre-calculate intermediate WMA difference series
    for t in range(N):
        w = w_hull[t]
        w_half = max(1, int(w // 2))

        prices = np.ascontiguousarray(prices, dtype=np.float64)
        wma_half = single_wma(prices, t, w_half)
        prices = np.ascontiguousarray(prices, dtype=np.float64)
        wma_full = single_wma(prices, t, w)

        temp[t] = 2.0 * wma_half - wma_full

    # Final WMA smooth on intermediate temp series using sqrt(lookback)
    for t in range(N):
        w = w_hull[t]
        w_sqrt = max(1, int(np.round(np.sqrt(w))))
        temp = np.ascontiguousarray(temp, dtype=np.float64)
        hma[t] = single_wma(temp, t, w_sqrt)

    return hma


def compute_point_48_override(
    df: pd.DataFrame,
    W_t: np.ndarray,
    epsilon_t: np.ndarray,
    symbol: str = '',
    **kwargs: Any
) -> pd.Series:
    """
    V5 Localized Adaptive Hull Wavelet Trend Extractor.
    """
    engine = kwargs.get("engine")
    cfg = get_cached_point_config_with_engine_fallback("point_48", engine)
    
    if df is None or df.empty or "close" not in df.columns:
        return pd.Series(dtype=np.float64, name="hma_wavelet")

    _W_t_arr = np.asarray(W_t)

    _eps_arr = np.asarray(epsilon_t)

    diagnostics = {"status": "applied"}

    diagnostics.update({

        "W_t_tail": float(_W_t_arr[-1]) if len(_W_t_arr.shape) > 0 and len(_W_t_arr) > 0 else float(np.mean(_W_t_arr)) if len(_W_t_arr.shape) > 0 else float(_W_t_arr),

        "epsilon_t_tail": float(_eps_arr[-1]) if len(_eps_arr.shape) > 0 and len(_eps_arr) > 0 else float(np.mean(_eps_arr)) if len(_eps_arr.shape) > 0 else float(_eps_arr),

        "input_target": kwargs.get("target_column", kwargs.get("history_proxy", kwargs.get("target_cols", "unknown"))),

        "config_snapshot": dict(cfg)

    })

    n = len(df)
    _W = np.asarray(W_t)
    w_arr = np.full(len(df), float(_W.item() if _W.ndim == 0 else _W[-1])) if _W.ndim == 0 or len(_W) == 1 else _W.astype(np.float64)

    _eps = np.asarray(epsilon_t)
    eps_arr = np.full(len(df), float(_eps.item() if _eps.ndim == 0 else _eps[-1])) if _eps.ndim == 0 or len(_eps) == 1 else _eps.astype(np.float64)

    if len(w_arr) != n or len(eps_arr) != n:
        raise ValueError(f"[POINT_48] Shape mismatch: df({n}), W_t({len(w_arr)}), epsilon_t({len(eps_arr)})")

    lambda_t_series = kwargs.get("lambda_t_series", None)
    if lambda_t_series is not None:
        lambda_t = lambda_t_series.reindex(df.index).fillna(pd.Series(w_arr, index=df.index, name="override_value")).values
    else:
        lambda_t = w_arr.copy()

    prices = df[kwargs.get('close_col', cfg.get('close_col', 'close'))].values.astype(float)
    prices = np.nan_to_num(prices, nan=0.0)

    lambda_t = np.nan_to_num(lambda_t, nan=10.0)
    lambda_t = np.clip(lambda_t, 2.0, 1000.0)

    # TODO(V5-Core-Migration): Update w_hull dynamic typing during Phase 2.
    w_hull = np.maximum(2, np.round(lambda_t / 2.0)).astype(np.int32)

    prices = np.ascontiguousarray(prices, dtype=np.float64)
    w_hull = np.ascontiguousarray(w_hull, dtype=np.float64)
    
    try:
        hma_vals = compute_dynamic_hma(prices, w_hull)
        out_series = pd.Series(hma_vals, index=df.index, name="hma_wavelet")
        
        if engine is not None:
            engine_res = engine.apply_override(
                point_id="48",
                raw_value=pd.Series(0.0, index=df.index, name="override_value"),
                override_value=out_series,
                df=df,
                symbol=symbol,
                diagnostics=diagnostics
            )
            return pd.Series(engine_res, index=df.index, name="hma_wavelet")
            
        return out_series
    except Exception as e:
        _logger.error(f"[POINT_48] Override failed: {e}")
        fallback_res = pd.Series(0.0, index=df.index, name="hma_wavelet")
        if engine is not None:
            engine.apply_override(point_id="48", raw_value=pd.Series(0.0, index=df.index, name="override_value"), override_value=fallback_res, df=df, symbol=symbol, error=str(e))
        return fallback_res
