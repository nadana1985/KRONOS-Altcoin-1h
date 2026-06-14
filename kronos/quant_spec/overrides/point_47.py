"""
Point 47: Rolling Non-Parametric Dynamic Time Warping (DTW) Alignment Matrix
"""

from __future__ import annotations

import logging
import numba
import numpy as np
import pandas as pd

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
    symbol: str = ''
) -> pd.DataFrame:
    """
    Adapter for KRONOS V1-ALT BiasOverrideEngine.
    """
    N = len(df)

    # Cast to ensure proper numeric formats
    w_arr = np.clip(W_t.astype(int), 2, N)
    eps_arr = np.maximum(epsilon_t.astype(float), 1e-15)

    X_vals = df[target_x_col].values
    Y_vals = df[target_y_col].values

    similarity = np.zeros(N, dtype=float)

    for t in range(N):
        w = w_arr[t]
        eps = eps_arr[t]

        # 1. Structural Boundary Exit
        if t < w:
            similarity[t] = 0.0
            continue

        # 2. STRICT CAUSALITY BARRIER: Evaluate strictly on X[t-w : t-1] and Y[t-w : t-1]
        start_idx = t - w
        end_idx = t - 1

        x_slice = X_vals[start_idx:end_idx + 1]
        y_slice = Y_vals[start_idx:end_idx + 1]

        # Dynamic warping limit: 15% elasticity
        r = max(1, int(w * 0.15))

        dtw_dist = dtw_sakoe_chiba(x_slice, y_slice, r)

        if not np.isfinite(dtw_dist):
            similarity[t] = 0.0
        else:
            similarity[t] = np.exp(-(dtw_dist / (w + eps)))

    # 3. Transport Boundary: cast raw NumPy array back to pd.DataFrame strictly aligned to df.index
    return pd.DataFrame({"dtw_similarity": similarity}, index=df.index)