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





def compute_hanning_tapered_dft_filter(
    feature_series: Union[pd.Series, np.ndarray],
    W: int = None,
    keep_bins: int = None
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
    df: pd.DataFrame,
    W_t: np.ndarray,
    epsilon_t: np.ndarray,
    symbol: str = '',
    **kwargs: Any
) -> pd.Series:
    engine = kwargs.get("engine")
    cfg = get_cached_point_config_with_engine_fallback("point_32", engine)

    if df is None or not isinstance(df, pd.DataFrame):
        raise ValueError(f"[POINT_32] df must be a valid DataFrame for {symbol}")

    _W = np.asarray(W_t)
    w_arr = np.full(len(df), float(_W.item() if _W.ndim == 0 else _W[-1])) if _W.ndim == 0 or len(_W) == 1 else _W.astype(np.float64)

    _eps = np.asarray(epsilon_t)
    eps_arr = np.full(len(df), float(_eps.item() if _eps.ndim == 0 else _eps[-1])) if _eps.ndim == 0 or len(_eps) == 1 else _eps.astype(np.float64)

    col_name = kwargs.get("target_col", cfg.get("target_col", "close"))
    col_to_use = col_name if col_name in df.columns else "close"

    diagnostics = {"status": "applied"}
    diagnostics.update({
        "W_t_tail": float(w_arr[-1]) if len(w_arr) > 0 else None,
        "epsilon_t_tail": float(eps_arr[-1]) if len(eps_arr) > 0 else None,
        "input_target": col_to_use,
        "config_snapshot": dict(cfg)
    })

    w_val = int(kwargs.get("W", cfg.get("W", w_arr[-1] if len(w_arr) > 0 else 50)))
    bins_val = int(kwargs.get("keep_bins", cfg.get("keep_bins", 3)))

    try:
        if col_to_use not in df.columns:
            raise ValueError(f"Missing required target column '{col_name}' for Point 32.")
            
        result = compute_hanning_tapered_dft_filter(
            feature_series=df[col_to_use],
            W=w_val,
            keep_bins=bins_val
        )
        
        if engine is not None:
            engine_res = engine.apply_override(
                point_id="32",
                raw_value=pd.Series(df[col_to_use], index=df.index, name="raw_value"),
                override_value=result,
                df=df,
                symbol=symbol,
                diagnostics=diagnostics
            )
            return pd.Series(engine_res, index=df.index, name="fourier_dft_signal")
            
        return pd.Series(result, index=df.index, name="fourier_dft_signal")
    except Exception as e:
        _logger.error(f"[POINT_32] Fourier Hanning DFT calculation failed for {symbol}: {e}")
        fallback_res = pd.Series(0.0, index=df.index, name="fourier_dft_signal")
        if engine is not None:
            engine.apply_override(
                point_id="32",
                raw_value=pd.Series(0.0, index=df.index, name="override_value"),
                override_value=fallback_res,
                df=df,
                symbol=symbol,
                error=str(e)
            )
        return fallback_res
