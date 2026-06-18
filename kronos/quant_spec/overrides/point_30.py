"""
Point 30: Sessional Liquidity Cluster Rigidities - HDBSCAN-Density Liquidity Clustering
(Optimized NumPy Implementation)
"""

from __future__ import annotations

import logging
from typing import Union, Optional, Any, Dict

import numpy as np
import pandas as pd
from numba import njit

from kronos.quant_spec.bias_override_engine import BiasOverrideEngine
from kronos.quant_spec.override_config_cache import get_cached_point_config_with_engine_fallback

_logger = logging.getLogger("kronos.bias_override.point_30")





@njit(cache=True)
def _insertion_sort_by_key(keys: np.ndarray, vals: np.ndarray, n: int) -> None:
    """In-place insertion sort of keys[0:n] and vals[0:n] by ascending keys."""
    for i in range(1, n):
        k = keys[i]
        v = vals[i]
        j = i - 1
        while j >= 0 and keys[j] > k:
            keys[j + 1] = keys[j]
            vals[j + 1] = vals[j]
            j -= 1
        keys[j + 1] = k
        vals[j + 1] = v


@njit(cache=True)
def _median_sorted(arr: np.ndarray, n: int) -> float:
    """Median of arr[0:n] — assumes arr is already sorted."""
    if n == 0:
        return 0.0
    if n % 2 == 1:
        return arr[n // 2]
    return 0.5 * (arr[n // 2 - 1] + arr[n // 2])


@njit(cache=True)
def _compute_point_30_kernel(
    C: np.ndarray,
    V: np.ndarray,
    W_t: np.ndarray,
    epsilon_t: np.ndarray,
    min_samples: int,
    eps_scale: float,
) -> np.ndarray:
    """
    JIT Kernel: Gap-based HDBSCAN Liquidity Cluster Medoid per bar.

    For each bar t, causal window [t-W:t-1] (strictly prior bars):
      1. Find median(V_win)  -> vol threshold
      2. Mask: active = bars where V > median_V
      3. eps_reach = std(C_win) * eps_scale + eps
      4. Sort active_c / active_v by price (insertion sort)
      5. Gap-split into clusters where price_gap > eps_reach
      6. Find cluster with max vol_sum (if len >= min_samples)
      7. medoid[t] = median(best_cluster_prices)
      8. Fallback: medoid[t] = medoid[t-1]  (carry-forward)

    Equivalent to: original Python loop + np.median/np.argsort/np.split.
    """
    n = len(C)
    out = np.empty(n, dtype=np.float64)
    out[0] = C[0]

    # Scratch buffers sized to max W
    max_w = 0
    for i in range(n):
        wi = int(W_t[i])
        if wi > max_w:
            max_w = wi
    if max_w < 1:
        max_w = 1

    buf_c  = np.empty(max_w, dtype=np.float64)  # sorted active prices
    buf_v  = np.empty(max_w, dtype=np.float64)  # sorted active volumes
    tmp_v  = np.empty(max_w, dtype=np.float64)  # unsorted volumes for median

    for t in range(1, n):
        eps = epsilon_t[t]
        w   = int(W_t[t])
        if w < 1:
            w = 1
        start = max(0, t - w)
        count = t - start  # bars [start, t-1] strictly causal

        if count < min_samples:
            out[t] = out[t - 1]
            continue

        # Compute median(V_win) for volume threshold
        # Copy to tmp_v for sorting
        for i in range(count):
            tmp_v[i] = V[start + i]
        # Insertion sort tmp_v[0:count]
        for i in range(1, count):
            k = tmp_v[i]
            j = i - 1
            while j >= 0 and tmp_v[j] > k:
                tmp_v[j + 1] = tmp_v[j]
                j -= 1
            tmp_v[j + 1] = k
        median_v = _median_sorted(tmp_v, count)

        # Compute std(C_win) for eps_reach
        c_mean = 0.0
        for i in range(start, t):
            c_mean += C[i]
        c_mean /= count
        c_m2 = 0.0
        for i in range(start, t):
            d = C[i] - c_mean
            c_m2 += d * d
        c_std = (c_m2 / (count - 1)) ** 0.5 if count > 1 else eps
        eps_reach = c_std * eps_scale + eps

        # Collect active bars (V > median_v) into buf_c, buf_v
        n_active = 0
        for i in range(start, t):
            if V[i] > median_v:
                buf_c[n_active] = C[i]
                buf_v[n_active] = V[i]
                n_active += 1

        if n_active < min_samples:
            out[t] = out[t - 1]
            continue

        # Sort active bars by price (insertion sort on buf_c, buf_v)
        _insertion_sort_by_key(buf_c, buf_v, n_active)

        # Gap-based cluster scan: find cluster with max volume sum
        best_medoid = -1e18  # sentinel for "not found"
        max_vol     = -1.0

        cl_start = 0
        i = 1
        while i <= n_active:
            # End of cluster: gap > eps_reach OR last element
            if i == n_active or (buf_c[i] - buf_c[i - 1]) > eps_reach:
                cl_len = i - cl_start
                if cl_len >= min_samples:
                    vol_sum = 0.0
                    for k in range(cl_start, i):
                        vol_sum += buf_v[k]
                    if vol_sum > max_vol:
                        max_vol = vol_sum
                        # Median of sorted cluster prices
                        best_medoid = _median_sorted(buf_c[cl_start:i], cl_len)
                cl_start = i
            i += 1

        if best_medoid < -1e17:  # sentinel: no valid cluster found
            out[t] = out[t - 1]
        else:
            out[t] = best_medoid

    return out


def compute_point_30_override(
    df: pd.DataFrame,
    W_t: np.ndarray,
    epsilon_t: np.ndarray,
    symbol: str = '',
    **kwargs: Any
) -> pd.Series:
    engine = kwargs.get("engine")
    cfg = get_cached_point_config_with_engine_fallback("point_30", engine)

    if df is None or not isinstance(df, pd.DataFrame):
        raise ValueError(f"[POINT_30] df must be a valid DataFrame for {symbol}")

    _W = np.asarray(W_t)
    w_arr = np.ascontiguousarray(np.full(len(df), float(_W.item() if _W.ndim == 0 else _W[-1])) if _W.ndim == 0 or len(_W) == 1 else _W.astype(np.float64), dtype=np.float64)

    _eps = np.asarray(epsilon_t)
    eps_arr = np.ascontiguousarray(np.full(len(df), float(_eps.item() if _eps.ndim == 0 else _eps[-1])) if _eps.ndim == 0 or len(_eps) == 1 else _eps.astype(np.float64), dtype=np.float64)

    vol_name   = kwargs.get("volume_col", cfg.get("volume_col", "volume"))
    close_col  = kwargs.get("close_col",  cfg.get("close_col",  "close"))
    col_to_use = vol_name if vol_name in df.columns else "volume"

    diagnostics = {"status": "applied"}
    diagnostics.update({
        "W_t_tail": float(w_arr[-1]) if len(w_arr) > 0 else None,
        "epsilon_t_tail": float(eps_arr[-1]) if len(eps_arr) > 0 else None,
        "input_target": close_col,
        "config_snapshot": dict(cfg)
    })

    min_samp  = int(kwargs.get("min_samples", cfg.get("min_samples", 3)))
    scale_eps = float(kwargs.get("eps_scale",  cfg.get("eps_scale",  0.5)))

    try:
        missing = [c for c in [close_col, col_to_use] if c not in df.columns]
        if missing:
            raise ValueError(f"Missing required columns for Point 30: {missing}")

        # Array Extraction & Alignment
        C_arr = np.ascontiguousarray(df[close_col].values,  dtype=np.float64)
        V_arr = np.ascontiguousarray(df[col_to_use].values, dtype=np.float64)

        # JIT Boundary
        result_arr = _compute_point_30_kernel(
            C_arr, V_arr, w_arr, eps_arr, min_samp, scale_eps
        )

        # Index Repackaging
        result = pd.Series(result_arr, index=df.index, name="liquidity_cluster_medoid")

        if engine is not None:
            engine_res = engine.apply_override(
                point_id="30",
                raw_value=pd.Series(df[close_col], index=df.index, name="raw_value"),
                override_value=result,
                df=df,
                symbol=symbol,
                diagnostics=diagnostics
            )
            return pd.Series(engine_res, index=df.index, name="liquidity_cluster_medoid")

        return pd.Series(result, index=df.index, name="liquidity_cluster_medoid")
    except Exception as e:
        _logger.error(f"[POINT_30] HDBSCAN Liquidity Clustering failed for {symbol}: {e}")
        fallback_res = df[kwargs.get('close_col', cfg.get('close_col', 'close'))] if "close" in df.columns else pd.Series(0.0, index=df.index, name="override_value")
        fallback_res.name = "liquidity_cluster_medoid"
        if engine is not None:
            engine.apply_override(
                point_id="30",
                raw_value=pd.Series(df.get("close", pd.Series(0.0, index=df.index, name="override_value")), index=df.index, name="raw_value"),
                override_value=fallback_res,
                df=df,
                symbol=symbol,
                error=str(e)
            )
        return fallback_res
