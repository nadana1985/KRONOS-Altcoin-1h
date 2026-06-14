"""
Point 23: Equal-Weighted Divergence Indices - Eigenvalue-Driven Covariance Weighting
(Vectorized Implementation)
"""

from __future__ import annotations

import logging
from typing import Union, Optional, Any, Dict

import numpy as np
import pandas as pd

from kronos.quant_spec.bias_override_engine import BiasOverrideEngine
from kronos.quant_spec.override_config_cache import get_cached_point_config_with_engine_fallback

_logger = logging.getLogger("kronos.bias_override.point_23")

_DEFAULT_CONFIG = {
    "W": 24,
    "delta_shrinkage": 0.05,
    "epsilon": 1e-12
}


def _load_point_23_config(engine: Optional[BiasOverrideEngine] = None) -> Dict[str, Any]:
    cfg = get_cached_point_config_with_engine_fallback("point_23", engine)
    merged = dict(_DEFAULT_CONFIG)
    if cfg:
        merged.update(cfg)
    return merged


def compute_eigenvalue_covariance_weighting(
    close: Union[pd.Series, np.ndarray],
    volume: Union[pd.Series, np.ndarray],
    W: int = _DEFAULT_CONFIG["W"],
    delta_shrinkage: float = _DEFAULT_CONFIG["delta_shrinkage"],
    eps: float = _DEFAULT_CONFIG["epsilon"]
) -> pd.Series:
    """
    Computes dynamic divergence weights natively via Eigenvalue Decomposition.
    """
    is_series = isinstance(close, pd.Series)
    index = close.index if is_series else None
    
    C = np.asarray(close, dtype=float)
    V = np.asarray(volume, dtype=float)
    N = len(C)
    
    if N == 0:
        return pd.Series(dtype=float, index=index, name="eigen_divergence_weight")
        
    C_safe = np.maximum(C, eps)
    V_safe = np.maximum(V, eps)
    
    log_ret = np.zeros(N)
    log_ret[1:] = np.log(C_safe[1:] / C_safe[:-1])
    
    A_p = np.zeros(N)
    A_p[1:] = log_ret[1:] - log_ret[:-1]
    
    log_v = np.log(V_safe)
    A_v = np.zeros(N)
    A_v[1:] = log_v[1:] - log_v[:-1]
    
    safe_mean_p = np.mean(A_p) if N > 0 else 0.0
    safe_mean_v = np.mean(A_v) if N > 0 else 0.0
    
    pad_A_p = np.pad(A_p, (W - 1, 0), mode='constant', constant_values=safe_mean_p)
    pad_A_v = np.pad(A_v, (W - 1, 0), mode='constant', constant_values=safe_mean_v)
    
    win_p = np.lib.stride_tricks.sliding_window_view(pad_A_p, window_shape=W)
    win_v = np.lib.stride_tricks.sliding_window_view(pad_A_v, window_shape=W)
    
    mean_p = np.mean(win_p, axis=1, keepdims=True)
    mean_v = np.mean(win_v, axis=1, keepdims=True)
    
    dev_p = win_p - mean_p
    dev_v = win_v - mean_v
    
    var_p_raw = np.sum(dev_p ** 2, axis=1) / (W - 1)
    var_v_raw = np.sum(dev_v ** 2, axis=1) / (W - 1)
    cov_pv_raw = np.sum(dev_p * dev_v, axis=1) / (W - 1)
    
    var_p_t = np.empty_like(var_p_raw)
    var_v_t = np.empty_like(var_v_raw)
    cov_pv_t = np.empty_like(cov_pv_raw)
    
    var_p_t[0] = np.var(A_p, ddof=1) if N > 1 else 1e-6
    var_v_t[0] = np.var(A_v, ddof=1) if N > 1 else 1e-6
    cov_pv_t[0] = 0.0
    
    var_p_t[1:] = var_p_raw[:-1]
    var_v_t[1:] = var_v_raw[:-1]
    cov_pv_t[1:] = cov_pv_raw[:-1]
    
    Sigma_t = np.zeros((N, 2, 2))
    
    Sigma_t[:, 0, 0] = var_p_t + eps
    Sigma_t[:, 1, 1] = var_v_t + eps
    
    shrunk_cov = cov_pv_t * (1.0 - delta_shrinkage)
    Sigma_t[:, 0, 1] = shrunk_cov
    Sigma_t[:, 1, 0] = shrunk_cov
    
    evals, _ = np.linalg.eigh(Sigma_t)
    
    lambda_PC2 = evals[:, 0]
    lambda_PC1 = evals[:, 1]
    
    lambda_PC1 = np.maximum(lambda_PC1, eps)
    lambda_PC2 = np.maximum(lambda_PC2, eps)
    
    w_div = lambda_PC1 / (lambda_PC1 + lambda_PC2)
    
    w_div = np.nan_to_num(w_div, nan=0.5, posinf=1.0, neginf=0.0)
    w_div = np.clip(w_div, 0.0, 1.0)
    
    return pd.Series(w_div, index=index, name="eigen_divergence_weight")


def compute_point_23_override(
    raw_value: Optional[Union[pd.DataFrame, float]] = None,
    df: Optional[pd.DataFrame] = None,
    symbol: str = '',
    engine: Optional[BiasOverrideEngine] = None,
    W: Optional[int] = None,
    delta_shrinkage: Optional[float] = None,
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
        raw_val = 0.5
    else:
        df_in = df
        raw_val = raw_value if raw_value is not None else 0.5

    cfg = _load_point_23_config(engine)
    diagnostics = {"status": "applied", "config_used": dict(cfg)}

    w_val = W if W is not None else int(cfg["W"])
    delta_val = delta_shrinkage if delta_shrinkage is not None else float(cfg["delta_shrinkage"])
    eps = float(cfg["epsilon"])

    try:
        if df_in is None:
            fallback_res = float(raw_val)
            if engine is not None:
                return engine.apply_override(point_id="23", raw_value=float(raw_val), override_value=fallback_res, df=df_in, symbol=symbol, diagnostics=diagnostics)
            return {"override": fallback_res, "diagnostics": diagnostics}

        req_cols = ["close", "volume"]
        missing = [c for c in req_cols if c not in df_in.columns]
        
        if missing:
            raise ValueError(f"Missing required columns for Point 23: {missing}")
            
        result = compute_eigenvalue_covariance_weighting(
            close=df_in["close"],
            volume=df_in["volume"],
            W=w_val,
            delta_shrinkage=delta_val,
            eps=eps
        )
        
        if engine is not None:
            final = engine.apply_override(
                point_id="23",
                raw_value=float(raw_val),
                override_value=float(result.iloc[-1]) if len(result) > 0 else float(raw_val),
                df=df_in,
                symbol=symbol,
                diagnostics=diagnostics
            )
            if isinstance(raw_value, (pd.Series, np.ndarray)):
                return pd.Series(np.full(len(df_in), final, dtype=float), index=df_in.index, name="eigen_divergence_weight")
            return final
            
        return {"override": result, "diagnostics": diagnostics}
    except Exception as e:
        _logger.error(f"[POINT_23] Eigenvalue Covariance Weighting failed for {symbol}: {e}")
        fallback_res = pd.Series(0.5, index=df_in.index, name="eigen_divergence_weight") if df_in is not None else np.array([])
        if engine is not None:
            return engine.apply_override(
                point_id="23",
                raw_value=float(raw_val),
                override_value=0.5,
                df=df_in,
                symbol=symbol,
                error=str(e)
            )
        return {"override": fallback_res, "diagnostics": {"status": "failed", "error": str(e)}}