"""
Point 47: Rolling Non-Parametric Dynamic Time Warping (DTW) Alignment Matrix
"""

from __future__ import annotations

import logging
from typing import Any

import numba
import numpy as np
import pandas as pd
from kronos.quant_spec.override_config_cache import get_cached_point_config_with_engine_fallback

_logger = logging.getLogger("kronos.bias_override.point_47")


@numba.njit(cache=True)
def dtw_sakoe_chiba(x: np.ndarray, y: np.ndarray, r: int) -> float:
    """
     Sakoe-Chiba constrained Accumulated Cost Matrix for DTW.
    """
    M = len(x)
    N = len(y)

    dp = np.full((M + 1, N + 1), np.inf)
    dp[0, 0] = 0.0

    for i in range(1, M + 1):
        j_start = max(1, i - r)
        j_end = min(N, i + r)
        for j in range(j_start, j_end + 1):
            cost = abs(x[i - 1] - y[j - 1])
            min_prev = min(dp[i - 1, j], dp[i, j - 1], dp[i - 1, j - 1])
            dp[i, j] = cost + min_prev

    return dp[M, N]


def compute_point_47_override(
    df: pd.DataFrame,
    target_x_col: str,
    target_y_col: str,
    W_t: np.ndarray,
    epsilon_t: np.ndarray,
    symbol: str = '',
    **kwargs: Any
) -> pd.DataFrame:
    engine = kwargs.get("engine")
    cfg = get_cached_point_config_with_engine_fallback("point_47", engine)
    
    N = len(df)
    w_arr = np.clip(W_t.astype(int), 2, N)
    eps_arr = np.maximum(epsilon_t.astype(float), cfg.get("epsilon_floor", 1e-15))

    diagnostics = {"status": "applied"}
    diagnostics.update({
        "W_t_tail": float(w_arr[-1]) if len(w_arr) > 0 else None,
        "epsilon_t_tail": float(eps_arr[-1]) if len(eps_arr) > 0 else None,
        "input_target_x": target_x_col,
        "input_target_y": target_y_col,
        "config_snapshot": dict(cfg)
    })

    try:
        X_vals = df[target_x_col].values
        Y_vals = df[target_y_col].values

        similarity = np.zeros(N, dtype=float)

        for t in range(N):
            w = w_arr[t]
            eps = eps_arr[t]

            if t < w:
                similarity[t] = 0.0
                continue

            start_idx = t - w
            end_idx = t - 1

            x_slice = X_vals[start_idx:end_idx + 1]
            y_slice = Y_vals[start_idx:end_idx + 1]

            r = max(1, int(w * cfg.get("dtw_elasticity", 0.15)))

            x_slice = np.ascontiguousarray(x_slice, dtype=np.float64)
            y_slice = np.ascontiguousarray(y_slice, dtype=np.float64)
            dtw_dist = dtw_sakoe_chiba(x_slice, y_slice, r)

            if not np.isfinite(dtw_dist):
                similarity[t] = 0.0
            else:
                similarity[t] = np.exp(-(dtw_dist / (w + eps)))

        result_df = pd.DataFrame({"dtw_similarity": similarity}, index=df.index)

        if engine is not None:
            engine_res = engine.apply_override(
                point_id="47",
                raw_value=pd.Series(df[target_x_col], index=df.index, name="raw_value"),
                override_value=result_df,
                df=df,
                symbol=symbol,
                diagnostics=diagnostics
            )
            if isinstance(engine_res, (pd.DataFrame, np.ndarray, pd.Series)):
                return pd.DataFrame(engine_res, index=df.index, columns=["dtw_similarity"])
                
        return result_df

    except Exception as e:
        _logger.error(f"[POINT_47] Rolling DTW Alignment failed for {symbol}: {e}")
        fallback_res = pd.DataFrame({"dtw_similarity": 0.0}, index=df.index)
        if engine is not None:
            engine.apply_override(
                point_id="47",
                raw_value=pd.Series(df[target_x_col], index=df.index, name="raw_value"),
                override_value=fallback_res,
                df=df,
                symbol=symbol,
                error=str(e)
            )
        return fallback_res
