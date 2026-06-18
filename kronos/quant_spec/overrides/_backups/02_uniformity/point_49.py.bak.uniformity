"""
Point 49: Asymmetric Sign-Information Logarithmic Scale Normalizer
"""

from __future__ import annotations

import logging

import numba
import numpy as np
import pandas as pd

_logger = logging.getLogger("kronos.bias_override.point_49")

@numba.njit(cache=True)
def _compute_asym_z_score(
    r: np.ndarray,
    w_arr: np.ndarray,
    eps_arr: np.ndarray,
    eps_min: float
) -> np.ndarray:
    n = len(r)
    z_asym = np.zeros(n, dtype=np.float64)

    for t in range(n):
        w = w_arr[t]
        eps = eps_arr[t]

        # 1. Structural Boundary Exit
        if t < w:
            z_asym[t] = 0.0
            continue

        # 2. STRICT CAUSALITY BARRIER: Evaluate strictly on r[t-w : t-1]
        start_idx = t - w
        end_idx = t - 1

        r_slice = r[start_idx : end_idx + 1]
        
        sum_pos_sq = 0.0
        sum_neg_sq = 0.0
        n_up = 0.0
        n_down = 0.0
        
        for val in r_slice:
            if val > 0:
                sum_pos_sq += val * val
                n_up += 1.0
            elif val < 0:
                sum_neg_sq += val * val
                n_down += 1.0
                
        var_up = sum_pos_sq / max(n_up, 1.0)
        var_down = sum_neg_sq / max(n_down, 1.0)
        
        denom_up = np.sqrt(var_up) + max(eps, eps_min)
        denom_down = np.sqrt(var_down) + max(eps, eps_min)
        
        abs_r_t = np.abs(r[t])
        log_r_t = np.log(1.0 + abs_r_t)
        
        if r[t] > 0:
            z_asym[t] = log_r_t / max(denom_up, eps_min)
        elif r[t] < 0:
            z_asym[t] = -log_r_t / max(denom_down, eps_min)
        else:
            z_asym[t] = 0.0

    return z_asym

def compute_point_49_override(
    df: pd.DataFrame,
    W_t: np.ndarray,
    epsilon_t: np.ndarray,
    target_col: str = "close",
    symbol: str = ''
) -> pd.Series:
    """
    Adapter for KRONOS V1-ALT BiasOverrideEngine.
    """
    N = len(df)

    w_arr = np.clip(W_t.astype(int), 2, N)
    eps_arr = np.maximum(epsilon_t.astype(float), 1e-15)

    close = df[target_col].values.astype(float)
    close = np.nan_to_num(close, nan=1e-12)

    # Compute log returns R_t
    r = np.zeros(N)
    r[1:] = np.log(close[1:] / np.maximum(close[:-1], 1e-12))
    
    z_asym = _compute_asym_z_score(r, w_arr, eps_arr, 1e-12)

    # 5. Transport Boundary: cast back to pd.Series strictly aligned to df.index
    return pd.Series(z_asym, index=df.index, name="z_asym")
