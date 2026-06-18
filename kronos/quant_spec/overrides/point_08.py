"""
Point 08: Hardcoded Lookback Scaling Ratios - Empirical Mode Decomposition Wavelet Alignment
(Vectorized Implementation)

Replaces rigid, hardcoded scalar constant multipliers with a dynamic, spectral DFT
Wavelet Alignment engine. Automatically extracts the dominant cyclical frequency to
resize downstream indicators synchronously with actual high-beta altcoin cycle scales.

[FFT-BOUNDARY] FORMAL ARCHITECTURAL EXEMPTION

This module is permanently exempted from the @njit(cache=True) Sovereign Uniformity mandate.
The mathematical core uses `np.fft.rfft` (Cooley-Tukey FFT) — a routine that Numba's
nopython JIT mode cannot compile. numpy.fft falls outside Numba's supported namespace.

Alternatives considered:
  1. Manual DFT (O(N^2) per window): 60-600x slower than FFT for W_anchor=50-100.
     Completely unacceptable for a per-bar sliding spectral analysis.
  2. Numba-compatible FFT via numba-fft or scipy: external dependency risk, not
     validated in this codebase.
  3. Goertzel algorithm for single-frequency extraction: only optimal when you know
     the target frequency a priori. Here we search for the dominant frequency.

Compliance: The orchestrator enforces Sovereign contiguity on W_t and epsilon_t.
The np.fft core is intentionally preserved as a NumPy call.
"""

from __future__ import annotations

import logging
from typing import Union, Optional, Any, Dict

import numpy as np
import pandas as pd
from kronos.quant_spec.bias_override_engine import BiasOverrideEngine
from kronos.quant_spec.override_config_cache import get_cached_point_config_with_engine_fallback

_logger = logging.getLogger("kronos.bias_override.point_08")





def compute_adaptive_cycle_lookbacks(
    price_series: Union[pd.Series, np.ndarray],
    W_anchor: int = None,
    alpha: float = None,
    W_min: int = None,
    W_max: int = None
) -> Union[pd.Series, np.ndarray]:
    """
    Computes an array of dynamic integer window lengths targeting the dominant spectral cycle.
    """
    is_series = isinstance(price_series, pd.Series)
    X = np.asarray(price_series, dtype=float)
    N = len(X)
    
    W_t = np.full(N, W_max, dtype=int)
    
    if N <= W_anchor:
        if is_series:
            return pd.Series(W_t, index=price_series.index, name="adaptive_window")
        return W_t
        
    windows_raw = np.lib.stride_tricks.sliding_window_view(X, window_shape=W_anchor)
    hist_windows = windows_raw[:-1]
    
    mean_w = np.mean(hist_windows, axis=1, keepdims=True)
    centered_w = hist_windows - mean_w
    
    hanning = np.hanning(W_anchor)
    windowed_data = centered_w * hanning
    
    fft_vals = np.fft.rfft(windowed_data, axis=1)
    power = np.abs(fft_vals) ** 2
    freqs = np.fft.rfftfreq(W_anchor)
    
    dominant_idx = np.argmax(power[:, 1:], axis=1) + 1
    dominant_f = freqs[dominant_idx]
    
    Lambda_t = 1.0 / dominant_f
    W_raw = np.round(alpha * Lambda_t)
    
    W_clipped = np.clip(W_raw, W_min, W_max).astype(int)
    W_t[W_anchor:] = W_clipped
    
    if is_series:
        return pd.Series(W_t, index=price_series.index, name="adaptive_window")
    return W_t


def compute_point_08_override(
    df: pd.DataFrame,
    W_t: np.ndarray,
    epsilon_t: np.ndarray,
    symbol: str = '',
    **kwargs: Any
) -> pd.Series:
    engine = kwargs.get("engine")
    cfg = get_cached_point_config_with_engine_fallback("point_08", engine)

    if df is None or not isinstance(df, pd.DataFrame):
        raise ValueError(f"[POINT_08] df must be a valid DataFrame for {symbol}")
    _W = np.asarray(W_t)
    w_arr = np.ascontiguousarray(np.full(len(df), float(_W.item() if _W.ndim == 0 else _W[-1])) if _W.ndim == 0 or len(_W) == 1 else _W.astype(np.float64), dtype=np.float64)

    _eps = np.asarray(epsilon_t)
    eps_arr = np.ascontiguousarray(np.full(len(df), float(_eps.item() if _eps.ndim == 0 else _eps[-1])) if _eps.ndim == 0 or len(_eps) == 1 else _eps.astype(np.float64), dtype=np.float64)

    diagnostics = {"status": "applied"}
    diagnostics.update({
        "W_t_tail": float(w_arr[-1]) if len(w_arr) > 0 else None,
        "epsilon_t_tail": float(eps_arr[-1]) if len(eps_arr) > 0 else None,
        "input_target": kwargs.get("target_column", kwargs.get("history_proxy", kwargs.get("target_cols", "unknown"))),
        "config_snapshot": dict(cfg)
    })

    w_anchor_val = int(kwargs.get("W_anchor", cfg.get("W_anchor", int(w_arr[-1]) if len(w_arr) > 0 else 50)))
    alpha_val    = float(kwargs.get("alpha",    cfg.get("alpha",    0.5)))
    w_min_val    = int(kwargs.get("W_min",    cfg.get("W_min",    5)))
    w_max_val    = int(kwargs.get("W_max",    cfg.get("W_max",    500)))

    try:
        close_col = kwargs.get("close_col", cfg.get("close_col", "close"))
        if close_col not in df.columns:
            raise ValueError(f"DataFrame must contain a '{close_col}' column to compute spectral cycles.")
            
        result = compute_adaptive_cycle_lookbacks(
            price_series=df[close_col],
            W_anchor=w_anchor_val,
            alpha=alpha_val,
            W_min=w_min_val,
            W_max=w_max_val
        )
        
        if engine is not None:
            engine_res = engine.apply_override(
                point_id="08",
                raw_value=pd.Series(w_max_val, index=df.index, name="override_value"),
                override_value=result,
                df=df,
                symbol=symbol,
                diagnostics=diagnostics
            )
            return pd.Series(engine_res, index=df.index, name="adaptive_window")
            
        return pd.Series(result, index=df.index, name="adaptive_window")
        
    except Exception as e:
        _logger.error(f"[POINT_08] Spectral Wavelet Alignment failed for {symbol}: {e}")
        fallback_res = pd.Series(w_max_val, index=df.index, name="adaptive_window")
        if engine is not None:
            engine.apply_override(
                point_id="08",
                raw_value=pd.Series(w_max_val, index=df.index, name="override_value"),
                override_value=fallback_res,
                df=df,
                symbol=symbol,
                error=str(e)
            )
        return fallback_res