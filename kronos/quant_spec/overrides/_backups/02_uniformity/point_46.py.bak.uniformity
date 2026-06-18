"""
Point 46: Cross-Sectional Information-Gain Feature Selection
"""

from __future__ import annotations

import logging
from typing import List

import numba
import numpy as np
import pandas as pd

_logger = logging.getLogger("kronos.bias_override.point_46")


def get_freedman_diaconis_bins(u: np.ndarray, epsilon: float) -> int:
    """
    Calculate the optimal number of bins using Freedman-Diaconis rule.
    h = 2 * IQR(u) / n^(1/3)
    bins = ceil((max(u) - min(u)) / h)
    """
    n = len(u)
    if n < 2:
        return 2
    q75, q25 = np.percentile(u, [75, 25])
    iqr = q75 - q25
    if iqr < epsilon:
        # Avoid static fallback of 10 bins; scale with unique values count
        unique_vals = len(np.unique(u))
        return max(2, min(unique_vals, 50))
    h = 2.0 * iqr / (n ** (1.0 / 3.0))
    if h < epsilon:
        unique_vals = len(np.unique(u))
        return max(2, min(unique_vals, 50))
    r = np.max(u) - np.min(u)
    if r < epsilon:
        return 2
    bins = int(np.ceil(r / h))
    return max(2, min(bins, 50))


@numba.njit(cache=True)
def _mi_kernel(p_xy: np.ndarray, epsilon: float) -> float:
    """JIT compiled mutual information calculation from joint probabilities."""
    n_x, n_y = p_xy.shape
    
    p_x = np.zeros((n_x, 1))
    for i in range(n_x):
        for j in range(n_y):
            p_x[i, 0] += p_xy[i, j]
            
    p_y = np.zeros((1, n_y))
    for i in range(n_x):
        for j in range(n_y):
            p_y[0, j] += p_xy[i, j]
            
    p_x_p_y = np.dot(p_x, p_y)
    
    mi = 0.0
    for i in range(n_x):
        for j in range(n_y):
            if p_xy[i, j] > 0:
                denom = max(p_x_p_y[i, j], epsilon)
                mi += p_xy[i, j] * np.log(p_xy[i, j] / denom)
                
    return max(0.0, mi)

def compute_mutual_information(X: np.ndarray, Y: np.ndarray, epsilon: float) -> float:
    """
    Computes non-parametric Mutual Information (MI) score between 1D arrays X and Y.
    MI(X; Y) = sum_{x,y} P(x,y) * ln( P(x,y) / (P(x)*P(y)) )
    """
    n = len(X)
    if n < 2:
        return 0.0

    bins_x = get_freedman_diaconis_bins(X, epsilon)
    bins_y = get_freedman_diaconis_bins(Y, epsilon)

    # Compute joint histogram
    hist, _, _ = np.histogram2d(X, Y, bins=[bins_x, bins_y])
    p_xy = hist / n

    return float(_mi_kernel(p_xy, epsilon))


def compute_point_46_override(
    df: pd.DataFrame,
    feature_cols: List[str],
    target_col: str,
    W_t: np.ndarray,
    epsilon_t: np.ndarray,
    symbol: str = ''
) -> pd.DataFrame:
    """
    Adapter for KRONOS V1-ALT BiasOverrideEngine.
    """
    N = len(df)
    D = len(feature_cols)

    # Cast to ensure proper numeric formats
    w_arr = np.clip(W_t.astype(int), 2, N)
    eps_arr = np.maximum(epsilon_t.astype(float), 1e-15)

    X_vals = df[feature_cols].values
    Y_vals = df[target_col].values

    # Output mask of shape (N, D)
    mask = np.zeros((N, D), dtype=float)

    for t in range(N):
        w = w_arr[t]
        eps = eps_arr[t]

        # 1. Structural Boundary Exit for warm-up period
        if t < w:
            mask[t] = 1.0
            continue

        # 2. STRICT CAUSALITY BARRIER: Evaluate X[t-w : t-1] against Y[t-w : t-1]
        start_idx = t - w
        end_idx = t - 1

        x_slice = X_vals[start_idx:end_idx + 1]
        y_slice = Y_vals[start_idx:end_idx + 1]

        mi_scores = np.zeros(D)
        for j in range(D):
            mi_scores[j] = compute_mutual_information(x_slice[:, j], y_slice, eps)

        total_mi = np.sum(mi_scores)
        if total_mi <= eps:
            mask[t] = 1.0
            continue

        # Sort features descending by MI score
        sorted_idx = np.argsort(mi_scores)[::-1]
        sorted_mi = mi_scores[sorted_idx]
        cum_mi = np.cumsum(sorted_mi)
        threshold = 0.85 * total_mi

        # Find features capturing at least 85% of Cumulative Information Gain
        selected_count = np.searchsorted(cum_mi, threshold) + 1
        selected_indices = sorted_idx[:selected_count]

        step_mask = np.zeros(D, dtype=float)
        step_mask[selected_indices] = 1.0
        mask[t] = step_mask

    # 3. The Transport Boundary: cast raw NumPy array back to pd.DataFrame aligned to df.index
    return pd.DataFrame(mask, index=df.index, columns=feature_cols)

