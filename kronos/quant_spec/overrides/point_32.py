"""
Point 32: Fourier Spectral Leakage - Causal Hanning-Tapered Rolling DFT Filter
(Vectorized Implementation)
"""

from __future__ import annotations

import logging
from typing import Union, Optional, Any, Dict

import numpy as np
import pandas as pd

from kronos.quant_spec.bias_override_engine import BiasOverrideEngine
from kronos.quant_spec.override_config_cache import get_cached_point_config_with_engine_fallback

_logger = logging.getLogger("kronos.bias_override.point_32")

_DEFAULT_CONFIG = {
    "W": 128,
    "keep_bins": 10,
    "target_col": "close",
    "epsilon": 1e-12
}


def _load_point_32_config(engine: Optional[BiasOverrideEngine] = None) -> Dict[str, Any]:
    cfg = get_cached_point_config_with_engine_fallback("point_32", engine)
    merged = dict(_DEFAULT_CONFIG)
    if cfg:
        merged.update(cfg)
    return merged


def compute_hanning_tapered_dft_filter(
    feature_series: Union[pd.Series, np.ndarray],
    W: int = _DEFAULT_CONFIG["W"],
    keep_bins: int = _DEFAULT_CONFIG["keep_bins"]
) -> pd.Series:
    """
    Computes a strictly causal, denoised signal projection utilizing Hanning-Tapered FFT arrays.
    """
    is_series = isinstance(feature_series, pd.Series)
    index = feature_series.index if is_series else None
    
    X = np.asarray(feature_series, dtype=float)
    N = len(X)
    
    if N == 0:
        return pd.Series(dtype=float, index=index, name="fourier_dft_signal")
        
    safe_mean = np.mean(X) if N > 0 else 0.0
    
    pad_X = np.pad(X, (W - 1, 0), mode='constant', constant_values=safe_mean)
    windows_raw = np.lib.stride_tricks.sliding_window_view(pad_X, window_shape=W)
    
    windows_t = np.empty_like(windows_raw)
    windows_t[0] = windows_raw[0]
    windows_t[1:] = windows_raw[:-1]
    
    n_idx = np.arange(W)
    w_hanning = 0.5 * (1.0 - np.cos(2.0 * np.pi * n_idx / (W - 1.0)))
    
    mean_win = np.mean(windows_t, axis=1, keepdims=True)
    X_tapered = (windows_t - mean_win) * w_hanning
    
    fft_matrix = np.fft.rfft(X_tapered, axis=1)
    
    if keep_bins < fft_matrix.shape[1]:
        fft_matrix[:, keep_bins:] = 0.0
        
    reconstructed = np.fft.irfft(fft_matrix, n=W, axis=1)
    reconstructed_signal = reconstructed + mean_win
    
    denoised_t = reconstructed_signal[:, -1]
    denoised_t = np.nan_to_num(denoised_t, nan=safe_mean)
    
    return pd.Series(denoised_t, index=index, name="fourier_dft_signal")


def compute_point_32_override(
    raw_value: Optional[Union[pd.DataFrame, float]] = None,
    df: Optional[pd.DataFrame] = None,
    symbol: str = '',
    engine: Optional[BiasOverrideEngine] = None,
    target_col: Optional[str] = None,
    W: Optional[int] = None,
    keep_bins: Optional[int] = None,
    *args,
    **kwargs
) -> Union[pd.Series, Dict[str, Any], Any]:
    """
    Adapter for KRONOS V1-ALT BiasOverrideEngine.
    
    ACCESS PATTERN NOTE:
    Uses the Hybrid Pragmatic Standard for config access:
    - Direct subscripting cfg["key"] is preferred for internal paths as keys are guaranteed by the loader.
    - Low-level helpers called standalone use _DEFAULT_CONFIG references for isolated safety.
    """
    if isinstance(raw_value, pd.DataFrame):
        df_in = raw_value
        raw_val = 0.0
    else:
        df_in = df
        raw_val = raw_value if raw_value is not None else 0.0

    cfg = _load_point_32_config(engine)
    diagnostics = {"status": "applied", "config_used": dict(cfg)}

    col_name = target_col if target_col is not None else cfg["target_col"]
    w_val = W if W is not None else int(cfg["W"])
    bins_val = keep_bins if keep_bins is not None else int(cfg["keep_bins"])

    try:
        if df_in is None:
            fallback_res = float(raw_val)
            if engine is not None:
                return engine.apply_override(point_id="32", raw_value=float(raw_val), override_value=fallback_res, df=df_in, symbol=symbol, diagnostics=diagnostics)
            return {"override": fallback_res, "diagnostics": diagnostics}

        col_to_use = col_name if col_name in df_in.columns else "close"
        if col_to_use not in df_in.columns:
            raise ValueError(f"Missing required target column '{col_name}' for Point 32.")
            
        result = compute_hanning_tapered_dft_filter(
            feature_series=df_in[col_to_use],
            W=w_val,
            keep_bins=bins_val
        )
        
        if engine is not None:
            final = engine.apply_override(
                point_id="32",
                raw_value=float(raw_val),
                override_value=float(result.iloc[-1]) if len(result) > 0 else float(raw_val),
                df=df_in,
                symbol=symbol,
                diagnostics=diagnostics
            )
            if isinstance(raw_value, (pd.Series, np.ndarray)):
                return pd.Series(np.full(len(df_in), final, dtype=float), index=df_in.index, name="fourier_dft_signal")
            return final
            
        return {"override": result, "diagnostics": diagnostics}
    except Exception as e:
        _logger.error(f"[POINT_32] Fourier Hanning DFT calculation failed for {symbol}: {e}")
        fallback_res = pd.Series(0.0, index=df_in.index, name="fourier_dft_signal") if df_in is not None else np.array([])
        if engine is not None:
            return engine.apply_override(
                point_id="32",
                raw_value=float(raw_val),
                override_value=0.0,
                df=df_in,
                symbol=symbol,
                error=str(e)
            )
        return {"override": fallback_res, "diagnostics": {"status": "failed", "error": str(e)}}
