"""
Point 23: Equal-Weighted Divergence Indices - Eigenvalue-Driven Covariance Weighting
(Vectorized Implementation)
"""

from __future__ import annotations

import logging
from typing import Union, Optional, Any, Dict

import numpy as np
import pandas as pd
from numba import njit

from kronos.quant_spec.bias_override_engine import BiasOverrideEngine
from kronos.quant_spec.override_config_cache import get_cached_point_config_with_engine_fallback

_logger = logging.getLogger("kronos.bias_override.point_23")





@njit(cache=True)
def _compute_point_23_kernel(
    C: np.ndarray,
    V: np.ndarray,
    W_t: np.ndarray,
    epsilon_t: np.ndarray,
    delta_shrinkage: float,
) -> np.ndarray:
    """
    JIT Kernel: Eigenvalue-Driven Covariance Weighting via analytic 2x2 formula.

    For each bar t (causal window [t-W:t-1]):
      A_p = diff(log_ret)  — acceleration of log-returns
      A_v = diff(log_vol)  — acceleration of log-volumes
      Causal Welford var(A_p), var(A_v), cov(A_p, A_v) over [t-W:t-1]

      Sigma = [[var_p + eps, cov*shrink],
               [cov*shrink, var_v + eps]]

      Analytic 2x2 symmetric eigenvalues:
        a = var_p + eps,  b = var_v + eps,  c = cov*shrink
        trace = a + b
        disc  = sqrt(max((a-b)^2 + 4*c^2, 0))
        lambda_max = 0.5*(trace + disc)
        lambda_min = 0.5*(trace - disc)

        w_div = lambda_max / (lambda_max + lambda_min)
              = (trace + disc) / (2 * trace)
              = 0.5 + disc / (2 * trace)

    Mathematically exact for 2x2 PSD symmetric matrices. No LAPACK required.
    Equivalent to np.linalg.eigh result when trace > 0 (guaranteed by eps regularisation).
    """
    n = len(C)
    out = np.full(n, 0.5, dtype=np.float64)  # default = 0.5 (equal weight)

    # Pre-compute log_ret and log_vol (length n)
    C_safe = np.empty(n, dtype=np.float64)
    V_safe = np.empty(n, dtype=np.float64)
    for i in range(n):
        eps = epsilon_t[i]
        C_safe[i] = C[i] if C[i] > eps else eps
        V_safe[i] = V[i] if V[i] > eps else eps

    log_ret = np.zeros(n, dtype=np.float64)
    log_vol = np.zeros(n, dtype=np.float64)
    for i in range(1, n):
        log_ret[i] = np.log(C_safe[i] / C_safe[i - 1])
        log_vol[i] = np.log(V_safe[i] / V_safe[i - 1])

    # A_p, A_v = second differences (acceleration)
    A_p = np.zeros(n, dtype=np.float64)
    A_v = np.zeros(n, dtype=np.float64)
    for i in range(1, n):
        A_p[i] = log_ret[i] - log_ret[i - 1]
        A_v[i] = log_vol[i] - log_vol[i - 1]

    # Global var(A_p), var(A_v), cov(A_p, A_v) for warmup fallback
    g_var_p = 1e-6
    g_var_v = 1e-6
    g_cov   = 0.0
    if n > 1:
        g_mp, g_mv = 0.0, 0.0
        for i in range(n):
            g_mp += A_p[i]
            g_mv += A_v[i]
        g_mp /= n
        g_mv /= n
        s_pp, s_vv, s_pv = 0.0, 0.0, 0.0
        for i in range(n):
            dp = A_p[i] - g_mp
            dv = A_v[i] - g_mv
            s_pp += dp * dp
            s_vv += dv * dv
            s_pv += dp * dv
        denom = n - 1
        g_var_p = s_pp / denom
        g_var_v = s_vv / denom
        g_cov   = s_pv / denom

    for t in range(n):
        eps = epsilon_t[t]
        w   = int(W_t[t])
        if w < 2:
            w = 2
        start = max(0, t - w)
        count = t - start  # bars [start, t-1] strictly causal

        if count < 2:
            var_p = g_var_p
            var_v = g_var_v
            cov   = g_cov
        else:
            # Joint Welford for (A_p, A_v) — single pass
            mp, mv = 0.0, 0.0
            m2_pp, m2_vv, m2_pv = 0.0, 0.0, 0.0
            c = 0
            for i in range(start, t):
                c += 1
                d_ap = A_p[i] - mp
                d_av = A_v[i] - mv
                mp  += d_ap / c
                mv  += d_av / c
                m2_pp += d_ap * (A_p[i] - mp)
                m2_vv += d_av * (A_v[i] - mv)
                m2_pv += d_ap * (A_v[i] - mv)  # cross-term
            inv = 1.0 / (c - 1)
            var_p = m2_pp * inv
            var_v = m2_vv * inv
            cov   = m2_pv * inv

        # Sigma = [[a, c_], [c_, b]]  with c_ = cov * (1 - delta_shrinkage)
        a   = var_p + eps
        b   = var_v + eps
        c_  = cov * (1.0 - delta_shrinkage)

        # Analytic 2x2 symmetric eigenvalues
        trace = a + b  # always > 0 (eps regularised)
        diff  = a - b
        disc  = (diff * diff + 4.0 * c_ * c_) ** 0.5

        # w_div = lambda_max / (lambda_max + lambda_min) = (trace + disc) / (2 * trace)
        w_div = 0.5 + disc / (2.0 * trace)

        # Guard: clip to [0, 1] and NaN
        if w_div != w_div or w_div > 1.0:
            w_div = 1.0
        if w_div < 0.0:
            w_div = 0.0

        out[t] = w_div

    return out


def compute_point_23_override(
    df: pd.DataFrame,
    W_t: np.ndarray,
    epsilon_t: np.ndarray,
    symbol: str = '',
    **kwargs: Any
) -> pd.Series:
    """
    V5 Equal-Weighted Divergence Indices - Eigenvalue-Driven Covariance Weighting
    """
    engine = kwargs.get("engine")
    cfg = get_cached_point_config_with_engine_fallback("point_23", engine)
    
    if df is None or df.empty:
        return pd.Series(name="eigen_divergence_weight", dtype=np.float64)
        
    _W = np.asarray(W_t)
    w_arr = np.ascontiguousarray(np.full(len(df), float(_W.item() if _W.ndim == 0 else _W[-1])) if _W.ndim == 0 or len(_W) == 1 else _W.astype(np.float64), dtype=np.float64)

    _eps = np.asarray(epsilon_t)
    eps_arr = np.ascontiguousarray(np.full(len(df), float(_eps.item() if _eps.ndim == 0 else _eps[-1])) if _eps.ndim == 0 or len(_eps) == 1 else _eps.astype(np.float64), dtype=np.float64)

    n = len(df)
    if len(w_arr) != n or len(eps_arr) != n:
        raise ValueError(f"[POINT_23] Shape mismatch: df({n}), W_t({len(w_arr)}), epsilon_t({len(eps_arr)})")

    diagnostics = {"status": "applied"}
    diagnostics.update({
        "W_t_tail": float(w_arr[-1]) if len(w_arr) > 0 else None,
        "epsilon_t_tail": float(eps_arr[-1]) if len(eps_arr) > 0 else None,
        "input_target": kwargs.get("target_column", "close_volume"),
        "config_snapshot": dict(cfg)
    })

    close_col  = kwargs.get("close_col",  cfg.get("close_col",  "close"))
    volume_col = kwargs.get("volume_col", cfg.get("volume_col", "volume"))
    delta_val  = float(cfg.get("delta_shrinkage", 0.5))

    try:
        missing = [c for c in [close_col, volume_col] if c not in df.columns]
        if missing:
            raise ValueError(f"Missing required columns for Point 23: {missing}")

        # Array Extraction & Alignment
        C_arr = np.ascontiguousarray(df[close_col].values,  dtype=np.float64)
        V_arr = np.ascontiguousarray(df[volume_col].values, dtype=np.float64)

        # JIT Boundary — analytic 2x2 eigenvalue kernel (no LAPACK)
        result_arr = _compute_point_23_kernel(C_arr, V_arr, w_arr, eps_arr, delta_val)

        # Index Repackaging
        result = pd.Series(result_arr, index=df.index, name="eigen_divergence_weight")

        if engine is not None:
            engine_res = engine.apply_override(
                point_id="23",
                raw_value=pd.Series(0.5, index=df.index, name="raw_value"),
                override_value=result,
                df=df,
                symbol=symbol,
                diagnostics=diagnostics
            )
            return pd.Series(engine_res, index=df.index, name="eigen_divergence_weight")

        return pd.Series(result, index=df.index, name="eigen_divergence_weight")
    except Exception as e:
        _logger.error(f"[POINT_23] Eigenvalue Covariance Weighting failed for {symbol}: {e}")
        fallback_res = pd.Series(0.5, index=df.index, name="eigen_divergence_weight")
        if engine is not None:
            engine.apply_override(
                point_id="23",
                raw_value=pd.Series(0.5, index=df.index, name="override_value"),
                override_value=fallback_res,
                df=df,
                symbol=symbol,
                error=str(e)
            )
        return fallback_res