"""
Point 17: Constant Spread Assumptions - Corwin-Schultz High-Low Range Spread Estimator
(Vectorized Implementation)

Replaces rigid, static spread assumptions by continuously extracting implied 
bid-ask execution frictions natively from high-low price extremes. Eradicates 
cheap, single-period technical proxies to enforce exact mathematical compliance.
"""

from __future__ import annotations

import logging
from typing import Union, Optional, Any, Dict

import numpy as np
import pandas as pd
from numba import njit
from kronos.quant_spec.bias_override_engine import BiasOverrideEngine
from kronos.quant_spec.override_config_cache import get_cached_point_config_with_engine_fallback

_logger = logging.getLogger("kronos.bias_override.point_17")





@njit(cache=True)
def _compute_point_17_kernel(
    H: np.ndarray,
    L: np.ndarray,
    epsilon_t: np.ndarray,
) -> np.ndarray:
    """
    JIT Kernel: Corwin-Schultz (2012) implied bid-ask spread per bar.

    For each bar t:
      local_var[t]  = log(H[t] / L[t])^2
      beta[t]       = local_var[t] + local_var[t-1]          (1-bar lag)
      joint_H[t]    = max(H[t], H[t-1])
      joint_L[t]    = min(L[t], L[t-1])
      gamma[t]      = log(joint_H[t] / joint_L[t])^2
      alpha[t]      = (sqrt(2*beta) - sqrt(beta)) / k - sqrt(gamma/k)
      spread[t]     = max((2*(exp(alpha)-1)) / (1+exp(alpha)), 0.0)

    k_denom = 3 - 2*sqrt(2)  (Corwin-Schultz constant, precomputed).
    Mathematically identical to the original vectorised shift(1) approach.
    """
    n = len(H)
    out = np.zeros(n, dtype=np.float64)
    K = 3.0 - 2.0 * 2.0 ** 0.5  # Corwin-Schultz constant

    for t in range(n):
        eps = epsilon_t[t]
        h_safe = H[t] if H[t] > eps else eps
        l_safe = L[t] if L[t] > eps else eps

        lv = np.log(h_safe / l_safe) ** 2

        if t == 0:
            # Bar 0: no previous bar — use self as prev (matches original local_var_prev[0] = local_var[0])
            lv_prev   = lv
            h_prev    = h_safe
            l_prev    = l_safe
        else:
            h_prev_raw = H[t - 1] if H[t - 1] > eps else eps
            l_prev_raw = L[t - 1] if L[t - 1] > eps else eps
            lv_prev = np.log(h_prev_raw / l_prev_raw) ** 2
            h_prev  = h_prev_raw
            l_prev  = l_prev_raw

        beta = lv + lv_prev
        beta_safe = beta if beta > 0.0 else 0.0

        j_h = h_safe if h_safe > h_prev else h_prev
        j_l = l_safe if l_safe < l_prev else l_prev
        if j_l <= 0.0:
            j_l = eps
        gamma = np.log(j_h / j_l) ** 2
        gamma_safe = gamma if gamma > 0.0 else 0.0

        alpha = ((2.0 * beta_safe) ** 0.5 - beta_safe ** 0.5) / K - (gamma_safe / K) ** 0.5
        exp_a = np.exp(alpha)
        spread = (2.0 * (exp_a - 1.0)) / (1.0 + exp_a)
        if spread < 0.0:
            spread = 0.0
        # NaN/Inf guard
        if spread != spread or spread > 1e18:
            spread = 0.0
        out[t] = spread

    return out


def compute_point_17_override(
    df: pd.DataFrame,
    W_t: np.ndarray,
    epsilon_t: np.ndarray,
    symbol: str = '',
    **kwargs: Any
) -> pd.Series:
    engine = kwargs.get("engine")
    cfg = get_cached_point_config_with_engine_fallback("point_17", engine)

    if df is None or not isinstance(df, pd.DataFrame):
        raise ValueError(f"[POINT_17] df must be a valid DataFrame for {symbol}")

    _W = np.asarray(W_t)
    w_arr = np.ascontiguousarray(np.full(len(df), float(_W.item() if _W.ndim == 0 else _W[-1])) if _W.ndim == 0 or len(_W) == 1 else _W.astype(np.float64), dtype=np.float64)

    _eps = np.asarray(epsilon_t)
    eps_arr = np.ascontiguousarray(np.full(len(df), float(_eps.item() if _eps.ndim == 0 else _eps[-1])) if _eps.ndim == 0 or len(_eps) == 1 else _eps.astype(np.float64), dtype=np.float64)

    diagnostics = {"status": "applied"}
    diagnostics.update({
        "W_t_tail": float(w_arr[-1]) if len(w_arr) > 0 else None,
        "epsilon_t_tail": float(eps_arr[-1]) if len(eps_arr) > 0 else None,
        "input_target": "high_low_spread",
        "config_snapshot": dict(cfg)
    })

    high_col = kwargs.get("high_col", cfg.get("high_col", "high"))
    low_col  = kwargs.get("low_col",  cfg.get("low_col",  "low"))

    try:
        missing = [c for c in [high_col, low_col] if c not in df.columns]
        if missing:
            raise ValueError(f"Missing required columns for Point 17: {missing}")

        # Array Extraction & Alignment
        H_arr = np.ascontiguousarray(df[high_col].values, dtype=np.float64)
        L_arr = np.ascontiguousarray(df[low_col].values,  dtype=np.float64)

        # JIT Boundary
        result_arr = _compute_point_17_kernel(H_arr, L_arr, eps_arr)

        # Index Repackaging
        result = pd.Series(result_arr, index=df.index, name="corwin_schultz_spread")

        raw_spread = kwargs.get("raw_spread")
        if raw_spread is not None and isinstance(raw_spread, (pd.Series, np.ndarray)):
            base_raw = pd.Series(raw_spread, index=df.index, name="raw_value")
        else:
            base_raw = pd.Series(df[high_col] - df[low_col], index=df.index, name="raw_value")

        if engine is not None:
            engine_res = engine.apply_override(
                point_id="17",
                raw_value=base_raw,
                override_value=result,
                df=df,
                symbol=symbol,
                diagnostics=diagnostics
            )
            return pd.Series(engine_res, index=df.index, name="corwin_schultz_spread")

        return pd.Series(result, index=df.index, name="corwin_schultz_spread")
    except Exception as e:
        _logger.error(f"[POINT_17] Corwin-Schultz Implied Spread failed for {symbol}: {e}")
        fallback_res = pd.Series(0.0, index=df.index, name="corwin_schultz_spread")
        if engine is not None:
            engine.apply_override(
                point_id="17",
                raw_value=pd.Series(0.0, index=df.index, name="override_value"),
                override_value=fallback_res,
                df=df,
                symbol=symbol,
                error=str(e)
            )
        return fallback_res