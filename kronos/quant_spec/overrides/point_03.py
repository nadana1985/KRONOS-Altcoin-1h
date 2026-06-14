"""
Point 03: Spatial Dimension Inflation Bias - SVD-Based Orthogonal Bottleneck Compression
(Vectorized & Scalar Hardened Implementation)
"""

from __future__ import annotations

import logging
from typing import Union, Optional, Any, Dict

import numpy as np
import pandas as pd
from kronos.quant_spec.bias_override_engine import BiasOverrideEngine
from kronos.quant_spec.override_config_cache import get_cached_point_config_with_engine_fallback
from kronos.quant_spec.overrides.utils import compute_svd_bottleneck_compression

_logger = logging.getLogger("kronos.bias_override.point_03")

_DEFAULT_CONFIG = {
    "n_components": 3,
    "noise_std": 0.01,
    "W": 100,
    "epsilon": 1e-12
}


def _load_point_03_config(engine: Optional[BiasOverrideEngine] = None) -> Dict[str, Any]:
    cfg = get_cached_point_config_with_engine_fallback("point_03", engine)
    merged = dict(_DEFAULT_CONFIG)
    if cfg:
        merged.update(cfg)
    return merged


def compute_orthogonal_bottleneck_compression(
    X: Union[pd.DataFrame, np.ndarray],
    W: int = 100,
    k: int = 3,
) -> Union[pd.DataFrame, np.ndarray]:
    """
    Computes a strict out-of-sample SVD orthogonal projection to eliminate spatial dimension inflation.
    """
    is_df = isinstance(X, pd.DataFrame)
    X_arr = X.to_numpy() if is_df else np.asarray(X, dtype=float)
    
    N, D = X_arr.shape
    
    if k > D:
        k = D
        
    X_ortho = np.full((N, k), np.nan)
    
    if N <= W:
        if is_df:
            cols = [f"ortho_pc_{i+1}" for i in range(k)]
            return pd.DataFrame(X_ortho, index=X.index, columns=cols)
        return X_ortho
        
    windows_raw = np.lib.stride_tricks.sliding_window_view(X_arr, window_shape=W, axis=0)
    windows = np.swapaxes(windows_raw, 1, 2)
    hist_windows = windows[:-1]
    
    mean_w = np.mean(hist_windows, axis=1, keepdims=True)
    centered_w = hist_windows - mean_w
    
    std_w = np.std(centered_w, axis=1, keepdims=True) + 1e-12
    scaled_w = centered_w / std_w
    
    try:
        U, S, Vh = np.linalg.svd(scaled_w, full_matrices=False)
    except np.linalg.LinAlgError as e:
        _logger.error(f"[POINT_03] Batch SVD failed to converge: {e}.")
        if is_df:
            cols = [f"ortho_pc_{i+1}" for i in range(k)]
            return pd.DataFrame(X_ortho, index=X.index, columns=cols)
        return X_ortho

    V = np.swapaxes(Vh, 1, 2)
    W_L = V[:, :, :k]
    
    X_t = X_arr[W:]
    mean_t = mean_w[:, 0, :]
    std_t = std_w[:, 0, :]
    
    X_t_scaled = (X_t - mean_t) / std_t
    X_ortho_t = np.einsum('md,mdk->mk', X_t_scaled, W_L)
    
    X_ortho[W:] = X_ortho_t
    
    if is_df:
        cols = [f"ortho_pc_{i+1}" for i in range(k)]
        return pd.DataFrame(X_ortho, index=X.index, columns=cols)
        
    return X_ortho


def compute_point_03_override(
    raw_value: Optional[Union[pd.DataFrame, float, np.ndarray]] = None,
    df: Optional[pd.DataFrame] = None,
    symbol: str = '',
    engine: Optional[BiasOverrideEngine] = None,
    **kwargs
) -> Union[Dict[str, Any], Any]:
    """
    Standardized entrypoint routing to SVD Bottleneck compression.
    
    ACCESS PATTERN NOTE:
    Uses the Hybrid Pragmatic Standard for config access:
    - Direct subscripting cfg["key"] is preferred for internal paths as keys are guaranteed by the loader.
    - Low-level helpers called standalone use _DEFAULT_CONFIG references for isolated safety.
    """
    X = raw_value if raw_value is not None else kwargs.get("neural_vector", kwargs.get("X_matrix"))
    
    if X is None:
        fallback_empty = np.array([], dtype=float)
        if engine is not None:
            return engine.apply_override(point_id="03", raw_value=fallback_empty, override_value=fallback_empty, df=df, symbol=symbol)
        return {"override": fallback_empty, "diagnostics": {"status": "empty_input"}}

    cfg = _load_point_03_config(engine)
    diagnostics = {"status": "applied", "config_used": dict(cfg)}
    
    rank = int(kwargs.get("target_rank", kwargs.get("target_components", kwargs.get("k", cfg["n_components"]))))
    
    try:
        if isinstance(X, np.ndarray) and X.ndim <= 2 and not isinstance(kwargs.get("X_matrix"), pd.DataFrame):
            # Scalar vector compression path
            matrix = X if X.ndim == 2 else X.reshape(1, -1)
            noise_std = float(kwargs.get("noise_std", cfg["noise_std"]))
            res = compute_svd_bottleneck_compression(matrix, rank, noise_std)
            if "compressed" in res:
                compressed = res["compressed"]
                override_val = compressed.flatten() if X.ndim == 1 else compressed
            else:
                override_val = X
                
            if engine is not None:
                return engine.apply_override(point_id="03", raw_value=X, override_value=override_val, df=df, symbol=symbol, diagnostics=diagnostics)
            return override_val
            
        else:
            # Matrix vectorized compression path
            window = int(kwargs.get("W", cfg["W"]))
            override_val = compute_orthogonal_bottleneck_compression(X, W=window, k=rank)
            
            if engine is not None:
                return engine.apply_override(point_id="03", raw_value=X, override_value=override_val, df=df, symbol=symbol, diagnostics=diagnostics)
            return override_val
            
    except Exception as e:
        _logger.error(f"[POINT_03] Orthogonal bottleneck compression failed: {e}")
        if engine is not None:
            try:
                return engine.apply_override(point_id="03", raw_value=X, override_value=X, df=df, symbol=symbol, error=str(e))
            except Exception:
                return X
        return {"override": X, "diagnostics": {"status": "failed", "error": str(e)}}