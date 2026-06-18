"""
Point 25: Static S/R Memory Decay Parameters - Information-Entropy Adaptive Memory Half-Life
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

_logger = logging.getLogger("kronos.bias_override.point_25")





@njit(cache=True)
def _compute_point_25_kernel(
    Entropy: np.ndarray,
    W_t: np.ndarray,
    epsilon_t: np.ndarray,
    lambda_base: float,
) -> np.ndarray:
    """
    JIT Kernel: Information-Entropy Adaptive Memory Decay per bar.

    For each bar t (causal window [t-W:t-1], shift-1):
      1. rolling_min[t] = min(Entropy[start:t])   (strictly causal)
      2. rolling_max[t] = max(Entropy[start:t])
      3. H_norm[t] = clip((Entropy[t] - min) / (max - min + eps), 0, 1)
      4. lambda_t  = clip(lambda_base * (1 - H_norm[t]), 0, 1)

    Bar 0 fallback: global min/max of entire Entropy array.
    Equivalent to: sliding_window_view min/max + shift(1) approach.
    """
    n = len(Entropy)
    out = np.empty(n, dtype=np.float64)

    # Global min/max for warmup fallback (matches original)
    g_min = Entropy[0] if n > 0 else 0.0
    g_max = Entropy[0] if n > 0 else 1.0
    for i in range(1, n):
        if Entropy[i] < g_min:
            g_min = Entropy[i]
        if Entropy[i] > g_max:
            g_max = Entropy[i]

    for t in range(n):
        eps = epsilon_t[t]
        w   = int(W_t[t])
        if w < 1:
            w = 1
        start = max(0, t - w)
        count = t - start  # bars [start, t-1] strictly causal

        if count < 1:
            # Warmup: use global stats
            e_min = g_min
            e_max = g_max
        else:
            e_min = Entropy[start]
            e_max = Entropy[start]
            for i in range(start + 1, t):
                if Entropy[i] < e_min:
                    e_min = Entropy[i]
                if Entropy[i] > e_max:
                    e_max = Entropy[i]

        rng = e_max - e_min + eps
        h_norm = (Entropy[t] - e_min) / rng
        if h_norm < 0.0:
            h_norm = 0.0
        if h_norm > 1.0:
            h_norm = 1.0

        lam = lambda_base * (1.0 - h_norm)
        # NaN guard: revert to lambda_base
        if lam != lam or lam > 1e18 or lam < -1e18:
            lam = lambda_base
        if lam < 0.0:
            lam = 0.0
        if lam > 1.0:
            lam = 1.0

        out[t] = lam

    return out


def compute_point_25_override(
    df: pd.DataFrame,
    W_t: np.ndarray,
    epsilon_t: np.ndarray,
    symbol: str = '',
    **kwargs: Any
) -> pd.Series:
    """
    V5 Static S/R Memory Decay Parameters - Information-Entropy Adaptive Memory Half-Life
    """
    engine = kwargs.get("engine")
    cfg = get_cached_point_config_with_engine_fallback("point_25", engine)
    
    if df is None or df.empty:
        return pd.Series(name="adaptive_memory_decay", dtype=np.float64)
        
    _W = np.asarray(W_t)
    w_arr = np.ascontiguousarray(np.full(len(df), float(_W.item() if _W.ndim == 0 else _W[-1])) if _W.ndim == 0 or len(_W) == 1 else _W.astype(np.float64), dtype=np.float64)

    _eps = np.asarray(epsilon_t)
    eps_arr = np.ascontiguousarray(np.full(len(df), float(_eps.item() if _eps.ndim == 0 else _eps[-1])) if _eps.ndim == 0 or len(_eps) == 1 else _eps.astype(np.float64), dtype=np.float64)

    n = len(df)
    if len(w_arr) != n or len(eps_arr) != n:
        raise ValueError(f"[POINT_25] Shape mismatch: df({n}), W_t({len(w_arr)}), epsilon_t({len(eps_arr)})")

    diagnostics = {"status": "applied"}
    diagnostics.update({
        "W_t_tail": float(w_arr[-1]) if len(w_arr) > 0 else None,
        "epsilon_t_tail": float(eps_arr[-1]) if len(eps_arr) > 0 else None,
        "input_target": kwargs.get("target_column", "shannon_entropy"),
        "config_snapshot": dict(cfg)
    })

    col_name = cfg.get("entropy_col", "shannon_entropy")
    l_base   = float(cfg.get("lambda_base", 0.5))

    try:
        col_to_use = col_name if col_name in df.columns else "shannon_entropy"
        if col_to_use not in df.columns:
            # Sovereign fallback: compute entropy inline via JIT kernel from point_20
            _logger.warning(f"[POINT_25] '{col_to_use}' not precomputed. Computing Shannon entropy inline via JIT kernel.")
            from kronos.quant_spec.overrides.point_20 import _rolling_shannon_entropy_numba
            if "volume" not in df.columns or "number_of_trades" not in df.columns:
                raise ValueError(
                    f"[POINT_25] Missing '{col_to_use}' and fallback prerequisites "
                    "('volume', 'number_of_trades') not found in df."
                )
            V_fb  = np.ascontiguousarray(df["volume"].values, dtype=np.float64)
            TC_fb = np.ascontiguousarray(df["number_of_trades"].values, dtype=np.float64)
            eps_fb = float(eps_arr[-1]) if len(eps_arr) > 0 else 1e-10
            n_bins = int(cfg.get("n_bins", 10))
            w_eps  = int(w_arr[-1]) if len(w_arr) > 0 else 30
            trade_sizes = V_fb / np.maximum(TC_fb, eps_fb)
            trade_sizes = np.nan_to_num(trade_sizes, nan=0.0, posinf=0.0, neginf=0.0)
            trade_sizes = np.ascontiguousarray(trade_sizes, dtype=np.float64)
            ent_arr = _rolling_shannon_entropy_numba(trade_sizes, w_eps, n_bins)
            entropy_arr = np.ascontiguousarray(
                np.clip(np.nan_to_num(ent_arr, nan=0.0, posinf=0.0, neginf=0.0), 0.0, 1.0),
                dtype=np.float64
            )
        else:
            entropy_arr = np.ascontiguousarray(df[col_to_use].values, dtype=np.float64)

        # JIT Boundary
        result_arr = _compute_point_25_kernel(entropy_arr, w_arr, eps_arr, l_base)

        # Index Repackaging
        result = pd.Series(result_arr, index=df.index, name="adaptive_memory_decay")

        if engine is not None:
            engine_res = engine.apply_override(
                point_id="25",
                raw_value=pd.Series(l_base, index=df.index, name="override_value"),
                override_value=result,
                df=df,
                symbol=symbol,
                diagnostics=diagnostics
            )
            return pd.Series(engine_res, index=df.index, name="adaptive_memory_decay")

        return pd.Series(result, index=df.index, name="adaptive_memory_decay")
    except Exception as e:
        _logger.error(f"[POINT_25] Adaptive Entropy Memory Decay failed for {symbol}: {e}")
        fallback_res = pd.Series(l_base, index=df.index, name="adaptive_memory_decay")
        if engine is not None:
            engine.apply_override(
                point_id="25",
                raw_value=pd.Series(l_base, index=df.index, name="override_value"),
                override_value=fallback_res,
                df=df,
                symbol=symbol,
                error=str(e)
            )
        return fallback_res