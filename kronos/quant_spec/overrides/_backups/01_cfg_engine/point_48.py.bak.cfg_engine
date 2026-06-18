"""
Point 48: Localized Adaptive Hull Wavelet Trend Extractor
"""

from __future__ import annotations

import logging
import numba
import numpy as np
import pandas as pd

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
        lookback = int(w_arr[t])
        threshold = eps_arr[t]
        w = w_hull[t]
        w_half = max(1, int(w // 2))

        wma_half = single_wma(prices, t, w_half)
        wma_full = single_wma(prices, t, w)

        temp[t] = 2.0 * wma_half - wma_full

    # Final WMA smooth on intermediate temp series using sqrt(lookback)
    for t in range(N):
        lookback = int(w_arr[t])
        threshold = eps_arr[t]
        w = w_hull[t]
        w_sqrt = max(1, int(np.round(np.sqrt(w))))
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
    Adapter for KRONOS V1-ALT BiasOverrideEngine.

    ACCESS PATTERN NOTE:
    Uses the Hybrid Pragmatic Standard for config access:
    - Direct subscripting cfg["key"] is preferred for internal paths as keys are guaranteed by the loader.
    - Low-level helpers called standalone use _DEFAULT_CONFIG references for isolated safety.

    UPSTREAM DOCUMENTATION NOTE:
    This module has a hard dependency on the dominant wavelength series Lambda_t computed in Point 08.
    """
    w_arr = np.asarray(W_t, dtype=np.float64)
    eps_arr = np.asarray(epsilon_t, dtype=np.float64)
    raw_value = df

    N = len(df)

    # 1. Transport boundary checking & alignment
    lambda_t = lambda_t_series.reindex(df.index).values
    prices = df[target_col].values.astype(float)

    # Derive fallbacks from dynamic inputs to maintain sovereignty
    med_lambda = float(np.nanmedian(W_t)) if len(W_t) > 0 and not np.all(np.isnan(W_t)) else max(2.0, float(N) * 0.1)
    if len(lambda_t) > 0 and not np.all(np.isnan(lambda_t)):
        med_lambda = float(np.nanmedian(lambda_t))

    lambda_t = np.nan_to_num(lambda_t, nan=med_lambda)
    
    # Clip to upstream W_t bounds implicitly
    min_w = float(np.nanmin(W_t)) if len(W_t) > 0 else 2.0
    max_w = float(np.nanmax(W_t)) if len(W_t) > 0 else 1000.0
    lambda_t = np.clip(lambda_t, min_w, max_w)

    prices = np.nan_to_num(prices, nan=0.0)

    # 2. Compute Hull window: W_hull,t = max(2, round(Lambda_t / 2.0))
    w_hull = np.maximum(2, np.round(lambda_t / 2.0)).astype(np.int32)

    # 3. Compute HMA using the JIT C-backend layer
    hma_vals = compute_dynamic_hma(prices, w_hull)

    # 4. Transport Boundary: cast raw NumPy array back to pd.Series strictly aligned to df.index
    return pd.Series(hma_vals, index=df.index, name="hma_wavelet")
