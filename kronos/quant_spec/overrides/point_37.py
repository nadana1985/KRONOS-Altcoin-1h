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





def compute_causal_distance_correlation(
    target_x: Union[pd.Series, np.ndarray],
    target_y: Union[pd.Series, np.ndarray],
    W: int = None,
    eps_scale: float = None,
    eps_min: float = None,
    eps: float = None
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
    df: pd.DataFrame,
    W_t: np.ndarray,
    epsilon_t: np.ndarray,
    symbol: str = '',
    **kwargs: Any
) -> pd.Series:
    engine = kwargs.get("engine")
    cfg = get_cached_point_config_with_engine_fallback("point_37", engine)

    if df is None or not isinstance(df, pd.DataFrame):
        raise ValueError(f"[POINT_37] df must be a valid DataFrame for {symbol}")

    _W = np.asarray(W_t)
    w_arr = np.full(len(df), float(_W.item() if _W.ndim == 0 else _W[-1])) if _W.ndim == 0 or len(_W) == 1 else _W.astype(np.float64)

    _eps = np.asarray(epsilon_t)
    eps_arr = np.full(len(df), float(_eps.item() if _eps.ndim == 0 else _eps[-1])) if _eps.ndim == 0 or len(_eps) == 1 else _eps.astype(np.float64)

    col_x_name = kwargs.get("col_x", cfg.get("col_x", "close"))
    col_y_name = kwargs.get("col_y", cfg.get("col_y", "volume"))
    
    col_x_to_use = col_x_name if col_x_name in df.columns else "close"
    col_y_to_use = col_y_name if col_y_name in df.columns else "volume"

    diagnostics = {"status": "applied"}
    diagnostics.update({
        "W_t_tail": float(w_arr[-1]) if len(w_arr) > 0 else None,
        "epsilon_t_tail": float(eps_arr[-1]) if len(eps_arr) > 0 else None,
        "input_target_x": col_x_to_use,
        "input_target_y": col_y_to_use,
        "config_snapshot": dict(cfg)
    })

    w_val = int(kwargs.get("W", cfg.get("W", w_arr[-1] if len(w_arr) > 0 else 50)))
    eps_scale = float(kwargs.get("eps_scale", cfg[kwargs.get('eps_scale_col', cfg.get('eps_scale_col', 'eps_scale'))]))
    eps_min = float(kwargs.get("eps_min", cfg[kwargs.get('eps_min_col', cfg.get('eps_min_col', 'eps_min'))]))
    eps = float(cfg[kwargs.get('epsilon_col', cfg.get('epsilon_col', 'epsilon'))])

    try:
        req_cols = [col_x_to_use, col_y_to_use]
        missing = [c for c in req_cols if c not in df.columns]
        
        if missing:
            raise ValueError(f"Missing required target columns for Point 37: {missing}")
            
        result = compute_causal_distance_correlation(
            target_x=df[col_x_to_use],
            target_y=df[col_y_to_use],
            W=w_val,
            eps_scale=eps_scale,
            eps_min=eps_min,
            eps=eps
        )
        
        if engine is not None:
            engine_res = engine.apply_override(
                point_id="37",
                raw_value=pd.Series(df[col_x_to_use], index=df.index, name="raw_value"),
                override_value=result,
                df=df,
                symbol=symbol,
                diagnostics=diagnostics
            )
            return pd.Series(engine_res, index=df.index, name="distance_correlation")
            
        return pd.Series(result, index=df.index, name="distance_correlation")
    except Exception as e:
        _logger.error(f"[POINT_37] Causal Distance Correlation generation failed for {symbol}: {e}")
        fallback_res = pd.Series(0.0, index=df.index, name="distance_correlation")
        if engine is not None:
            engine.apply_override(
                point_id="37",
                raw_value=pd.Series(0.0, index=df.index, name="override_value"),
                override_value=fallback_res,
                df=df,
                symbol=symbol,
                error=str(e)
            )
        return fallback_res
