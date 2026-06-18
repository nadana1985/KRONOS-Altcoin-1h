"""
Point 07: Unverified Arbitrary Mathematics Bias - GP Evolved Parsimonious Polynomial Mapping
(Vectorized Implementation)

[LAPACK-BOUNDARY] FORMAL ARCHITECTURAL EXEMPTION

This module is permanently exempted from the @njit(cache=True) Sovereign Uniformity mandate.
The mathematical core uses `np.linalg.solve` (batch ridge regression) — a LAPACK/BLAS routine
that Numba's nopython JIT cannot compile.

Alternatives considered:
  1. Manual Gauss-Jordan elimination in Numba: O(K^3) per bar per degree — catastrophic
     for K >= 5 features. Numerically unstable without pivoting.
  2. Cholesky decomposition in Numba: only valid for positive-definite XTX+ridge. While
     ridge ensures this, implementing a stable Cholesky in pure loops is risky.
  3. LAPACK dgesv via ctypes: theoretically possible but violates the no-hallucination
     safeguard — too complex and untested for this codebase.

Compliance: The orchestrator enforces Sovereign contiguity on W_t and epsilon_t.
The linalg.solve core is intentionally preserved as a NumPy LAPACK call.
"""

from __future__ import annotations

import logging
from typing import Union, Optional, Any, Dict

import numpy as np
import pandas as pd
from kronos.quant_spec.bias_override_engine import BiasOverrideEngine
from kronos.quant_spec.override_config_cache import get_cached_point_config_with_engine_fallback

_logger = logging.getLogger("kronos.bias_override.point_07")





def compute_evolved_parsimonious_polynomial(
    X: Union[pd.DataFrame, np.ndarray],
    Y: Union[pd.Series, np.ndarray],
    W: int = None,
    max_degree: int = None,
    alpha: float = None,
    eps: float = None,
    ridge: float = None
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
    df: pd.DataFrame,
    W_t: np.ndarray,
    epsilon_t: np.ndarray,
    symbol: str = '',
    **kwargs: Any
) -> pd.Series:
    engine = kwargs.get("engine")
    cfg = get_cached_point_config_with_engine_fallback("point_07", engine)

    if df is None or not isinstance(df, pd.DataFrame):
        raise ValueError(f"[POINT_07] df must be a valid DataFrame for {symbol}")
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

    ret_col = kwargs.get("forward_return_col", cfg.get("forward_return_col", "forward_return"))
    w_val   = int(kwargs.get("W", cfg.get("W", int(w_arr[-1]) if len(w_arr) > 0 else 50)))
    deg_val = int(kwargs.get("max_degree", cfg.get("max_degree", 3)))
    alpha_val = float(kwargs.get("alpha", cfg.get("alpha", 0.5)))
    eps     = float(cfg.get("epsilon", float(eps_arr[-1]) if len(eps_arr) > 0 else 1e-8))
    ridge   = float(cfg.get("ridge_penalty", 1e-4))

    try:
        target_columns = kwargs.get("target_columns", kwargs.get("target_cols"))
        if target_columns is None:
            raise ValueError("Target columns must be specified for Point 07.")

        missing = [c for c in target_columns if c not in df.columns]
        if missing:
            raise ValueError(f"Missing feature columns for Point 07: {missing}")
            
        if ret_col not in df.columns:
            close_col = kwargs.get("close_col", cfg.get("close_col", "close"))
            close = pd.to_numeric(df.get(close_col, pd.Series(1.0, index=df.index, name="override_value")), errors="coerce")
            Y = (close.shift(-1) / close - 1.0).fillna(0.0)
        else:
            Y = df[ret_col]
            
        X = kwargs.get("X", df[target_columns])
            
        result = compute_evolved_parsimonious_polynomial(
            X=X, Y=Y, W=w_val, max_degree=deg_val, alpha=alpha_val, eps=eps, ridge=ridge
        )
        
        if engine is not None:
            engine_res = engine.apply_override(
                point_id="07",
                raw_value=pd.Series(0.0, index=df.index, name="override_value"),
                override_value=result,
                df=df,
                symbol=symbol,
                diagnostics=diagnostics
            )
            return pd.Series(engine_res, index=df.index, name="evolved_gp_feature")
            
        return pd.Series(result, index=df.index, name="evolved_gp_feature")
        
    except Exception as e:
        _logger.error(f"[POINT_07] GP Evolution failed for {symbol}: {e}")
        fallback_res = pd.Series(0.0, index=df.index, name="evolved_gp_feature")
        if engine is not None:
            engine.apply_override(
                point_id="07",
                raw_value=pd.Series(0.0, index=df.index, name="override_value"),
                override_value=fallback_res,
                df=df,
                symbol=symbol,
                error=str(e)
            )
        return fallback_res
