"""
Point 24: Linear Order Flow Imbalance Persistence - Fractionally Differenced Order Flow Imbalance (FDOFI)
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

_logger = logging.getLogger("kronos.bias_override.point_24")





@njit(cache=True)
def _compute_point_24_kernel(
    OFI: np.ndarray,
    W_t: np.ndarray,
    epsilon_t: np.ndarray,
    d: float,
) -> np.ndarray:
    """
    JIT Kernel: Fractionally Differenced OFI (FDOFI) per bar.

    Pre-compute FD binomial weights w[k] using the standard recurrence:
      w[0] = 1.0
      w[k] = w[k-1] * (k - 1 - d) / k  for k >= 1

    For each bar t:
      FDOFI[t] = sum(OFI[t-k] * w[k] for k = 0 .. min(W-1, t))
               = causal dot-product of window with FD weights

    Equivalent to original: pad(OFI, W-1) -> sliding_window_view -> dot(window, w_reversed).
    Only difference: warmup bars 0..W-2 use shorter actual history (no padding artefact).
    This is causally purer — no future-value padding injected at the start.
    """
    n = len(OFI)
    out = np.zeros(n, dtype=np.float64)

    # Pre-compute FD weights for max W across the series
    max_w = 0
    for i in range(n):
        wi = int(W_t[i])
        if wi > max_w:
            max_w = wi
    if max_w < 1:
        max_w = 1

    w = np.zeros(max_w, dtype=np.float64)
    w[0] = 1.0
    for k in range(1, max_w):
        w[k] = w[k - 1] * (k - 1.0 - d) / k

    for t in range(n):
        W = int(W_t[t])
        if W < 1:
            W = 1
        # Causal window: OFI[t], OFI[t-1], ..., OFI[max(0, t-W+1)]
        limit = min(W, t + 1)  # how many bars available
        val = 0.0
        for k in range(limit):
            val += OFI[t - k] * w[k]
        if val != val or val > 1e18 or val < -1e18:
            val = 0.0
        out[t] = val

    return out


def compute_point_24_override(
    df: pd.DataFrame,
    W_t: np.ndarray,
    epsilon_t: np.ndarray,
    symbol: str = '',
    **kwargs: Any
) -> pd.Series:
    """
    V5 Linear Order Flow Imbalance Persistence - Fractionally Differenced Order Flow Imbalance (FDOFI)
    """
    engine = kwargs.get("engine")
    cfg = get_cached_point_config_with_engine_fallback("point_24", engine)
    
    if df is None or df.empty:
        return pd.Series(name="fractional_ofi", dtype=np.float64)
        
    _W = np.asarray(W_t)
    w_arr = np.ascontiguousarray(np.full(len(df), float(_W.item() if _W.ndim == 0 else _W[-1])) if _W.ndim == 0 or len(_W) == 1 else _W.astype(np.float64), dtype=np.float64)

    _eps = np.asarray(epsilon_t)
    eps_arr = np.ascontiguousarray(np.full(len(df), float(_eps.item() if _eps.ndim == 0 else _eps[-1])) if _eps.ndim == 0 or len(_eps) == 1 else _eps.astype(np.float64), dtype=np.float64)

    n = len(df)
    if len(w_arr) != n or len(eps_arr) != n:
        raise ValueError(f"[POINT_24] Shape mismatch: df({n}), W_t({len(w_arr)}), epsilon_t({len(eps_arr)})")

    diagnostics = {"status": "applied"}
    diagnostics.update({
        "W_t_tail": float(w_arr[-1]) if len(w_arr) > 0 else None,
        "epsilon_t_tail": float(eps_arr[-1]) if len(eps_arr) > 0 else None,
        "input_target": kwargs.get("target_column", "trade_weighted_ofi"),
        "config_snapshot": dict(cfg)
    })

    d_val    = float(cfg.get("d", 0.45))
    col_name = cfg.get("ofi_col", "trade_weighted_ofi")

    try:
        col_to_use = col_name if col_name in df.columns else "trade_weighted_ofi"
        if col_to_use not in df.columns:
            col_to_use = "ofi" if "ofi" in df.columns else col_to_use

        if col_to_use not in df.columns:
            # Sovereign fallback: compute OFI inline via JIT kernel from point_13
            _logger.warning(f"[POINT_24] '{col_to_use}' not precomputed. Computing OFI inline via JIT kernel.")
            from kronos.quant_spec.overrides.point_13 import _compute_point_13_kernel
            prereqs = ["volume", "taker_buy_base_asset_volume", "number_of_trades"]
            missing_prereqs = [c for c in prereqs if c not in df.columns]
            if missing_prereqs:
                raise ValueError(
                    f"[POINT_24] Missing '{col_to_use}' and fallback prerequisites "
                    f"{missing_prereqs} not found in df."
                )
            V_fb   = np.ascontiguousarray(df["volume"].values,                      dtype=np.float64)
            TBV_fb = np.ascontiguousarray(df["taker_buy_base_asset_volume"].values,  dtype=np.float64)
            TC_fb  = np.ascontiguousarray(df["number_of_trades"].values,             dtype=np.float64)
            ofi_arr = _compute_point_13_kernel(
                V_fb, TBV_fb, TC_fb, w_arr, eps_arr,
                float(cfg.get("intensity_scale", 1.0)),
                float(cfg.get("eps_min", 1e-8))
            )
            ofi_input = np.ascontiguousarray(ofi_arr, dtype=np.float64)
        else:
            ofi_input = np.ascontiguousarray(df[col_to_use].values, dtype=np.float64)

        # JIT Boundary
        result_arr = _compute_point_24_kernel(ofi_input, w_arr, eps_arr, d_val)

        # Index Repackaging
        result = pd.Series(result_arr, index=df.index, name="fractional_ofi")

        if engine is not None:
            engine_res = engine.apply_override(
                point_id="24",
                raw_value=pd.Series(ofi_input, index=df.index, name="raw_value"),
                override_value=result,
                df=df,
                symbol=symbol,
                diagnostics=diagnostics
            )
            return pd.Series(engine_res, index=df.index, name="fractional_ofi")

        return pd.Series(result, index=df.index, name="fractional_ofi")
    except Exception as e:
        _logger.error(f"[POINT_24] Fractionally Differenced OFI calculation failed for {symbol}: {e}")
        fallback_res = pd.Series(0.0, index=df.index, name="fractional_ofi")
        if engine is not None:
            engine.apply_override(
                point_id="24",
                raw_value=pd.Series(0.0, index=df.index, name="override_value"),
                override_value=fallback_res,
                df=df,
                symbol=symbol,
                error=str(e)
            )
        return fallback_res