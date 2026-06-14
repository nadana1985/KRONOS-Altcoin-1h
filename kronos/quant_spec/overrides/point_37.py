"""
Point 37: Pearson Correlation Collinearity Failures - Causal Rolling Distance Correlation Matrix
(Vectorized Implementation)
"""

from __future__ import annotations

import logging
from typing import Union, Optional, Any, Dict

import numpy as np
import pandas as pd

from kronos.quant_spec.bias_override_engine import BiasOverrideEngine
from kronos.quant_spec.override_config_cache import get_cached_point_config_with_engine_fallback

_logger = logging.getLogger("kronos.bias_override.point_37")

_DEFAULT_CONFIG = {
    "W": 24,
    "eps_scale": 1e-7,
    "eps_min": 1e-12,
    "col_x": "close",
    "col_y": "volume",
    "epsilon": 1e-12
}


def _load_point_37_config(engine: Optional[BiasOverrideEngine] = None) -> Dict[str, Any]:
    cfg = get_cached_point_config_with_engine_fallback("point_37", engine)
    merged = dict(_DEFAULT_CONFIG)
    if cfg:
        merged.update(cfg)
    return merged


def compute_causal_distance_correlation(
    target_x: Union[pd.Series, np.ndarray],
    target_y: Union[pd.Series, np.ndarray],
    W: int = _DEFAULT_CONFIG["W"],
    eps_scale: float = _DEFAULT_CONFIG["eps_scale"],
    eps_min: float = _DEFAULT_CONFIG["eps_min"],
    eps: float = _DEFAULT_CONFIG["epsilon"]
) -> pd.Series:
    """
    Computes completely localized rolling Distance Correlation mapping absolute non-linear dependencies.
    """
    is_series = isinstance(target_x, pd.Series)
    index = target_x.index if is_series else None
    
    X = np.asarray(target_x, dtype=float)
    Y = np.asarray(target_y, dtype=float)
    N = len(X)
    
    if N == 0:
        return pd.Series(dtype=float, index=index, name="distance_correlation")
        
    safe_mean_x = np.mean(X) if N > 0 else 0.0
    safe_mean_y = np.mean(Y) if N > 0 else 0.0
    
    pad_X = np.pad(X, (W - 1, 0), mode='constant', constant_values=safe_mean_x)
    pad_Y = np.pad(Y, (W - 1, 0), mode='constant', constant_values=safe_mean_y)
    
    win_X_raw = np.lib.stride_tricks.sliding_window_view(pad_X, window_shape=W)
    win_Y_raw = np.lib.stride_tricks.sliding_window_view(pad_Y, window_shape=W)
    
    win_X = np.empty_like(win_X_raw)
    win_Y = np.empty_like(win_Y_raw)
    
    win_X[0] = win_X_raw[0]
    win_Y[0] = win_Y_raw[0]
    win_X[1:] = win_X_raw[:-1]
    win_Y[1:] = win_Y_raw[:-1]
    
    A = np.abs(win_X[:, :, None] - win_X[:, None, :])
    B = np.abs(win_Y[:, :, None] - win_Y[:, None, :])
    
    mean_row_A = np.mean(A, axis=2, keepdims=True)
    mean_col_A = np.mean(A, axis=1, keepdims=True)
    mean_grand_A = np.mean(A, axis=(1, 2), keepdims=True)
    A_tilde = A - mean_row_A - mean_col_A + mean_grand_A
    
    mean_row_B = np.mean(B, axis=2, keepdims=True)
    mean_col_B = np.mean(B, axis=1, keepdims=True)
    mean_grand_B = np.mean(B, axis=(1, 2), keepdims=True)
    B_tilde = B - mean_row_B - mean_col_B + mean_grand_B
    
    dCov2_XY = np.mean(A_tilde * B_tilde, axis=(1, 2))
    dCov2_XX = np.mean(A_tilde * A_tilde, axis=(1, 2))
    dCov2_YY = np.mean(B_tilde * B_tilde, axis=(1, 2))
    
    std_X = np.std(win_X, axis=1, ddof=1)
    std_Y = np.std(win_Y, axis=1, ddof=1)
    std_X = np.nan_to_num(std_X, nan=0.0)
    std_Y = np.nan_to_num(std_Y, nan=0.0)
    
    epsilon_t = np.maximum(std_X * std_Y * eps_scale, eps_min)
    denominator = dCov2_XX * dCov2_YY + epsilon_t
    
    ratio = np.maximum(dCov2_XY / denominator, 0.0)
    dCorr = np.sqrt(ratio)
    
    dCorr = np.nan_to_num(dCorr, nan=0.0, posinf=1.0, neginf=0.0)
    dCorr = np.clip(dCorr, 0.0, 1.0)
    
    return pd.Series(dCorr, index=index, name="distance_correlation")


def compute_point_37_override(
    raw_value: Optional[Union[pd.DataFrame, float]] = None,
    df: Optional[pd.DataFrame] = None,
    symbol: str = '',
    engine: Optional[BiasOverrideEngine] = None,
    col_x: Optional[str] = None,
    col_y: Optional[str] = None,
    W: Optional[int] = None,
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

    cfg = _load_point_37_config(engine)
    diagnostics = {"status": "applied", "config_used": dict(cfg)}

    col_x_name = col_x if col_x is not None else cfg["col_x"]
    col_y_name = col_y if col_y is not None else cfg["col_y"]
    w_val = W if W is not None else int(cfg["W"])
    eps_scale = float(cfg["eps_scale"])
    eps_min = float(cfg["eps_min"])
    eps = float(cfg["epsilon"])

    try:
        if df_in is None:
            fallback_res = float(raw_val)
            if engine is not None:
                return engine.apply_override(point_id="37", raw_value=float(raw_val), override_value=fallback_res, df=df_in, symbol=symbol, diagnostics=diagnostics)
            return {"override": fallback_res, "diagnostics": diagnostics}

        col_x_to_use = col_x_name if col_x_name in df_in.columns else "close"
        col_y_to_use = col_y_name if col_y_name in df_in.columns else "volume"

        req_cols = [col_x_to_use, col_y_to_use]
        missing = [c for c in req_cols if c not in df_in.columns]
        
        if missing:
            raise ValueError(f"Missing required target columns for Point 37: {missing}")
            
        result = compute_causal_distance_correlation(
            target_x=df_in[col_x_to_use],
            target_y=df_in[col_y_to_use],
            W=w_val,
            eps_scale=eps_scale,
            eps_min=eps_min,
            eps=eps
        )
        
        if engine is not None:
            final = engine.apply_override(
                point_id="37",
                raw_value=float(raw_val),
                override_value=float(result.iloc[-1]) if len(result) > 0 else float(raw_val),
                df=df_in,
                symbol=symbol,
                diagnostics=diagnostics
            )
            if isinstance(raw_value, (pd.Series, np.ndarray)):
                return pd.Series(np.full(len(df_in), final, dtype=float), index=df_in.index, name="distance_correlation")
            return final
            
        return {"override": result, "diagnostics": diagnostics}
    except Exception as e:
        _logger.error(f"[POINT_37] Causal Distance Correlation generation failed for {symbol}: {e}")
        fallback_res = pd.Series(0.0, index=df_in.index, name="distance_correlation") if df_in is not None else np.array([])
        if engine is not None:
            return engine.apply_override(
                point_id="37",
                raw_value=float(raw_val),
                override_value=0.0,
                df=df_in,
                symbol=symbol,
                error=str(e)
            )
        return {"override": fallback_res, "diagnostics": {"status": "failed", "error": str(e)}}
