"""
Point 07: Unverified Arbitrary Mathematics Bias - GP Evolved Parsimonious Polynomial Mapping
(Vectorized Implementation)
"""

from __future__ import annotations

import logging
from typing import Union, Optional, Any, Dict

import numpy as np
import pandas as pd
from kronos.quant_spec.bias_override_engine import BiasOverrideEngine
from kronos.quant_spec.override_config_cache import get_cached_point_config_with_engine_fallback

_logger = logging.getLogger("kronos.bias_override.point_07")

_DEFAULT_CONFIG = {
    "W": 100,
    "max_degree": 3,
    "alpha": 0.05,
    "forward_return_col": "forward_returns",
    "epsilon": 1e-12,
    "ridge_penalty": 1e-8
}


def _load_point_07_config(engine: Optional[BiasOverrideEngine] = None) -> Dict[str, Any]:
    cfg = get_cached_point_config_with_engine_fallback("point_07", engine)
    merged = dict(_DEFAULT_CONFIG)
    if cfg:
        merged.update(cfg)
    return merged


def compute_evolved_parsimonious_polynomial(
    X: Union[pd.DataFrame, np.ndarray],
    Y: Union[pd.Series, np.ndarray],
    W: int = _DEFAULT_CONFIG["W"],
    max_degree: int = _DEFAULT_CONFIG["max_degree"],
    alpha: float = _DEFAULT_CONFIG["alpha"],
    eps: float = _DEFAULT_CONFIG["epsilon"],
    ridge: float = _DEFAULT_CONFIG["ridge_penalty"]
) -> Union[pd.Series, np.ndarray]:
    """
    Computes a dynamically evolved polynomial mapping using out-of-sample GP approximation.
    """
    is_df = isinstance(X, pd.DataFrame)
    X_arr = X.to_numpy(dtype=float) if is_df else np.asarray(X, dtype=float)
    Y_arr = np.asarray(Y, dtype=float).flatten()
    
    N = X_arr.shape[0]
    
    if X_arr.ndim == 1:
        X_arr = X_arr.reshape(-1, 1)
        
    out_feature = np.zeros(N, dtype=float)
    
    if N <= W:
        if is_df:
            return pd.Series(out_feature, index=X.index, name="evolved_gp_feature")
        return out_feature

    M = N - W
    best_obj = np.full(M, np.inf)
    best_pred = np.zeros(M, dtype=float)
    
    Y_windows_raw = np.lib.stride_tricks.sliding_window_view(Y_arr, window_shape=W)
    Y_hist = Y_windows_raw[:-1]
    
    valid_mask = ~np.any(np.isnan(Y_hist), axis=1)
    
    for d in range(1, max_degree + 1):
        X_d_list = [X_arr ** deg for deg in range(1, d + 1)]
        X_d_full = np.concatenate(X_d_list, axis=1)
        
        bias_col = np.ones((N, 1), dtype=float)
        X_d_bias = np.hstack([bias_col, X_d_full])
        K = X_d_bias.shape[1]
        
        X_windows_raw = np.lib.stride_tricks.sliding_window_view(X_d_bias, window_shape=W, axis=0)
        X_windows = np.swapaxes(X_windows_raw, 1, 2)
        X_hist = X_windows[:-1]
        
        X_hist_valid = X_hist[valid_mask]
        Y_hist_valid = Y_hist[valid_mask]
        
        if len(X_hist_valid) == 0:
            continue
            
        XT = np.swapaxes(X_hist_valid, 1, 2)
        XTX = XT @ X_hist_valid
        
        ridge_penalty = np.eye(K) * ridge
        XTX_reg = XTX + ridge_penalty
        
        try:
            Beta = np.linalg.solve(XTX_reg, XT @ Y_hist_valid[:, :, np.newaxis])
        except np.linalg.LinAlgError:
            continue
            
        X_current = X_d_bias[W:][valid_mask]
        if len(X_current) == 0:
            continue
            
        pred = np.einsum('md,md->m', X_current, Beta[:, :, 0])
        
        errors = Y_hist_valid - np.einsum('mnd,md->mn', X_hist_valid, Beta[:, :, 0])
        rss = np.sum(errors ** 2, axis=1)
        
        aic = W * np.log(rss / W + eps) + 2.0 * K
        
        better = aic < best_obj[valid_mask]
        best_obj[valid_mask] = np.where(better, aic, best_obj[valid_mask])
        best_pred[valid_mask] = np.where(better, pred, best_pred[valid_mask])
        
    out_feature[W:] = best_pred
    
    if is_df:
        return pd.Series(out_feature, index=X.index, name="evolved_gp_feature")
    return out_feature


def compute_point_07_override(
    raw_value: Optional[Union[pd.DataFrame, float, np.ndarray]] = None,
    df: Optional[pd.DataFrame] = None,
    symbol: str = '',
    engine: Optional[BiasOverrideEngine] = None,
    **kwargs
) -> Union[Dict[str, Any], Any]:
    """
    Standardized entrypoint routing to GP Evolved Parsimonious Polynomial Mapping.
    
    ACCESS PATTERN NOTE:
    Uses the Hybrid Pragmatic Standard for config access:
    - Direct subscripting cfg["key"] is preferred for internal paths as keys are guaranteed by the loader.
    - Low-level helpers called standalone use _DEFAULT_CONFIG references for isolated safety.
    """
    df_in = df if df is not None else (raw_value if isinstance(raw_value, pd.DataFrame) else None)
    
    cfg = _load_point_07_config(engine)
    diagnostics = {"status": "applied", "config_used": dict(cfg)}

    ret_col = kwargs.get("forward_return_col", cfg["forward_return_col"])
    w_val = int(kwargs.get("W", cfg["W"]))
    deg_val = int(kwargs.get("max_degree", cfg["max_degree"]))
    alpha_val = float(kwargs.get("alpha", cfg["alpha"]))
    eps = float(cfg["epsilon"])
    ridge = float(cfg["ridge_penalty"])

    try:
        if df_in is None:
            raise ValueError("DataFrame input required for Point 07 polynomial calculation.")
            
        target_columns = kwargs.get("target_columns", kwargs.get("target_cols"))
        if target_columns is None:
            raise ValueError("Target columns must be specified for Point 07.")

        missing = [c for c in target_columns if c not in df_in.columns]
        if missing:
            raise ValueError(f"Missing feature columns for Point 07: {missing}")
            
        if ret_col not in df_in.columns:
            close = pd.to_numeric(df_in.get("close", pd.Series(1.0, index=df_in.index)), errors="coerce")
            Y = (close.shift(-1) / close - 1.0).fillna(0.0)
        else:
            Y = df_in[ret_col]
            
        # Extract features matrix X
        X = kwargs.get("X", df_in[target_columns])
            
        result = compute_evolved_parsimonious_polynomial(
            X=X,
            Y=Y,
            W=w_val,
            max_degree=deg_val,
            alpha=alpha_val,
            eps=eps,
            ridge=ridge
        )
        
        if engine is not None:
            final = engine.apply_override(
                point_id="07",
                raw_value=float(result.iloc[-1]) if hasattr(result, "iloc") and len(result) > 0 else 0.0,
                override_value=float(result.iloc[-1]) if hasattr(result, "iloc") and len(result) > 0 else 0.0,
                df=df_in,
                symbol=symbol,
                diagnostics=diagnostics
            )
            return pd.Series(np.full(len(df_in), final, dtype=float), index=df_in.index, name="evolved_gp_feature")
            
        return {"override": result, "diagnostics": diagnostics}
    except Exception as e:
        _logger.error(f"[POINT_07] GP Evolution failed for {symbol}: {e}")
        fallback_res = pd.Series(0.0, index=df_in.index, name="evolved_gp_feature") if df_in is not None else np.array([])
        if engine is not None:
            try:
                return engine.apply_override(
                    point_id="07",
                    raw_value=0.0,
                    override_value=0.0,
                    df=df_in,
                    symbol=symbol,
                    error=str(e)
                )
            except Exception:
                return fallback_res
        return {"override": fallback_res, "diagnostics": {"status": "failed", "error": str(e)}}
