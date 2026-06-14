"""
Point 08: Hardcoded Lookback Scaling Ratios - Empirical Mode Decomposition Wavelet Alignment
(Vectorized Implementation)

Replaces rigid, hardcoded scalar constant multipliers with a dynamic, spectral DFT 
Wavelet Alignment engine. Automatically extracts the dominant cyclical frequency to 
resize downstream indicators synchronously with actual high-beta altcoin cycle scales.
"""

from __future__ import annotations

import logging
from typing import Union, Optional, Any, Dict

import numpy as np
import pandas as pd
from kronos.quant_spec.bias_override_engine import BiasOverrideEngine
from kronos.quant_spec.override_config_cache import get_cached_point_config_with_engine_fallback

_logger = logging.getLogger("kronos.bias_override.point_08")

_DEFAULT_CONFIG = {
    "W_anchor": 400,
    "alpha": 0.5,
    "W_min": 12,
    "W_max": 168,
    "epsilon": 1e-12
}


def _load_point_08_config(engine: Optional[BiasOverrideEngine] = None) -> Dict[str, Any]:
    cfg = get_cached_point_config_with_engine_fallback("point_08", engine)
    merged = dict(_DEFAULT_CONFIG)
    if cfg:
        merged.update(cfg)
    return merged


def compute_adaptive_cycle_lookbacks(
    price_series: Union[pd.Series, np.ndarray],
    W_anchor: int = _DEFAULT_CONFIG["W_anchor"],
    alpha: float = _DEFAULT_CONFIG["alpha"],
    W_min: int = _DEFAULT_CONFIG["W_min"],
    W_max: int = _DEFAULT_CONFIG["W_max"]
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
    raw_value: Optional[Union[pd.DataFrame, float, np.ndarray]] = None,
    df: Optional[pd.DataFrame] = None,
    symbol: str = '',
    engine: Optional[BiasOverrideEngine] = None,
    **kwargs
) -> Union[Dict[str, Any], Any]:
    """
    Adapter for KRONOS V1-ALT BiasOverrideEngine.
    Processes the entire DataFrame in a single, highly optimized rolling DFT pass.
    
    ACCESS PATTERN NOTE:
    Uses the Hybrid Pragmatic Standard for config access:
    - Direct subscripting cfg["key"] is preferred for internal paths as keys are guaranteed by the loader.
    - Low-level helpers called standalone use _DEFAULT_CONFIG references for isolated safety.
    """
    df_in = df if df is not None else (raw_value if isinstance(raw_value, pd.DataFrame) else None)
    cfg = _load_point_08_config(engine)
    diagnostics = {"status": "applied", "config_used": dict(cfg)}

    w_anchor_val = kwargs.get("W_anchor")
    if w_anchor_val is None:
        if isinstance(raw_value, (int, float)) and not isinstance(raw_value, bool):
            w_anchor_val = int(raw_value)
        else:
            w_anchor_val = int(cfg["W_anchor"])
    else:
        w_anchor_val = int(w_anchor_val)

    alpha_val = float(kwargs.get("alpha", cfg["alpha"]))
    w_min_val = int(kwargs.get("W_min", cfg["W_min"]))
    w_max_val = int(kwargs.get("W_max", cfg["W_max"]))

    try:
        if df_in is None:
            raise ValueError("DataFrame input required for Point 08 adaptive cycle.")
        if "close" not in df_in.columns:
            raise ValueError("DataFrame must contain a 'close' column to compute spectral cycles.")
            
        result = compute_adaptive_cycle_lookbacks(
            price_series=df_in["close"],
            W_anchor=w_anchor_val,
            alpha=alpha_val,
            W_min=w_min_val,
            W_max=w_max_val
        )
        
        if engine is not None:
            final = engine.apply_override(
                point_id="08",
                raw_value=float(w_max_val),
                override_value=float(result.iloc[-1]) if hasattr(result, "iloc") and len(result) > 0 else float(w_max_val),
                df=df_in,
                symbol=symbol,
                diagnostics=diagnostics
            )
            return pd.Series(np.full(len(df_in), final, dtype=int), index=df_in.index, name="adaptive_window")
            
        return {"override": result, "diagnostics": diagnostics}
    except Exception as e:
        _logger.error(f"[POINT_08] Spectral Wavelet Alignment failed for {symbol}: {e}")
        fallback_res = pd.Series(w_max_val, index=df_in.index, name="adaptive_window") if df_in is not None else np.array([])
        if engine is not None:
            try:
                return engine.apply_override(
                    point_id="08",
                    raw_value=float(w_max_val),
                    override_value=float(w_max_val),
                    df=df_in,
                    symbol=symbol,
                    error=str(e)
                )
            except Exception:
                return fallback_res
        return {"override": fallback_res, "diagnostics": {"status": "failed", "error": str(e)}}