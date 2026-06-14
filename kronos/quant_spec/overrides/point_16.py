"""
Point 16: Volume-at-Price Fixed Discretization Bias - Gaussian Kernel Density Estimation (KDE)
(Vectorized Implementation)

Replaces rigid linear volume profile buckets with a mathematically convergent 
Gaussian Kernel Density Estimation (KDE) Volume Profiling engine. Safely models 
continuous volume density nodes globally without bin-size scaling distortions.
"""

from __future__ import annotations

import logging
from typing import Union, Optional, Any, Dict

import numpy as np
import pandas as pd
from kronos.quant_spec.bias_override_engine import BiasOverrideEngine
from kronos.quant_spec.override_config_cache import get_cached_point_config_with_engine_fallback

_logger = logging.getLogger("kronos.bias_override.point_16")

_DEFAULT_CONFIG = {
    "N_lookback": 100,
    "bandwidth_h": 0.05,
    "volume_col": "volume",
    "epsilon": 1e-8
}


def _load_point_16_config(engine: Optional[BiasOverrideEngine] = None) -> Dict[str, Any]:
    cfg = get_cached_point_config_with_engine_fallback("point_16", engine)
    merged = dict(_DEFAULT_CONFIG)
    if cfg:
        merged.update(cfg)
    return merged


def compute_gaussian_kde_volume_profile(
    close: Union[pd.Series, np.ndarray],
    volume: Union[pd.Series, np.ndarray],
    P_target: Optional[Union[pd.Series, np.ndarray]] = None,
    N: int = _DEFAULT_CONFIG["N_lookback"],
    h: float = _DEFAULT_CONFIG["bandwidth_h"],
    eps: float = _DEFAULT_CONFIG["epsilon"]
) -> pd.Series:
    """
    Computes continuous Gaussian KDE volume densities natively via multi-dimensional broadcasting.
    """
    is_series = isinstance(close, pd.Series)
    index = close.index if is_series else None
    
    C = np.asarray(close, dtype=float)
    V = np.asarray(volume, dtype=float)
    T = len(C)
    
    if P_target is None:
        P = C.copy()
    else:
        P = np.asarray(P_target, dtype=float)
        
    if T == 0:
        return pd.Series(dtype=float, index=index, name="kde_volume_density")
        
    h_safe = max(h, eps)
    
    C_padded = np.pad(C, (N - 1, 0), mode='edge')
    V_padded = np.pad(V, (N - 1, 0), mode='constant', constant_values=0.0)
    
    C_hist = np.lib.stride_tricks.sliding_window_view(C_padded, window_shape=N)
    V_hist = np.lib.stride_tricks.sliding_window_view(V_padded, window_shape=N)
    
    P_expanded = P[:, np.newaxis]
    z_dist = (P_expanded - C_hist) / h_safe
    kernel_weights = np.exp(-0.5 * (z_dist ** 2))
    
    weighted_volumes = V_hist * kernel_weights
    kde_density_surface = (1.0 / (N * h_safe)) * np.sum(weighted_volumes, axis=1)
    kde_density_surface = np.nan_to_num(kde_density_surface, nan=0.0, posinf=0.0, neginf=0.0)
    
    return pd.Series(kde_density_surface, index=index, name="kde_volume_density")


def compute_point_16_override(
    raw_value: Optional[Union[pd.DataFrame, float]] = None,
    df: Optional[pd.DataFrame] = None,
    symbol: str = '',
    engine: Optional[BiasOverrideEngine] = None,
    N_lookback: Optional[int] = None,
    bandwidth_h: Optional[float] = None,
    volume_col: Optional[str] = None,
    *args,
    **kwargs
) -> Union[Dict[str, Any], Any]:
    """
    Adapter for KRONOS V1-ALT BiasOverrideEngine.
    Erases fixed discretization proxies and models the true KDE profile density.
    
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

    cfg = _load_point_16_config(engine)
    diagnostics = {"status": "applied", "config_used": dict(cfg)}

    n_val = N_lookback if N_lookback is not None else int(cfg["N_lookback"])
    h_val = bandwidth_h if bandwidth_h is not None else float(cfg["bandwidth_h"])
    vol_name = volume_col if volume_col is not None else cfg["volume_col"]
    eps = float(cfg["epsilon"])

    try:
        if df_in is None:
            fallback_res = float(raw_val)
            if engine is not None:
                return engine.apply_override(point_id="16", raw_value=float(raw_val), override_value=fallback_res, df=df_in, symbol=symbol, diagnostics=diagnostics)
            return {"override": fallback_res, "diagnostics": diagnostics}

        req_cols = ["close", vol_name]
        missing = [c for c in req_cols if c not in df_in.columns]
        
        if missing:
            raise ValueError(f"Missing required columns for Point 16: {missing}")
            
        result = compute_gaussian_kde_volume_profile(
            close=df_in["close"],
            volume=df_in[vol_name],
            N=n_val,
            h=h_val,
            eps=eps
        )
        
        poc_val = float(df_in["close"].iloc[result.values.argmax()]) if len(result) > 0 else 0.0
        price_levels = df_in["close"].values.tolist()

        if engine is not None:
            final = engine.apply_override(
                point_id="16",
                raw_value=float(raw_val),
                override_value=poc_val,
                df=df_in,
                symbol=symbol,
                diagnostics=diagnostics
            )
            if isinstance(raw_value, (pd.Series, np.ndarray)):
                return pd.Series(np.full(len(df_in), final, dtype=float), index=df_in.index, name="kde_volume_density")
            return {
                "engine_final_poc": final,
                "price_levels": price_levels,
                "override": pd.Series(np.full(len(df_in), final, dtype=float), index=df_in.index, name="kde_volume_density"),
                "diagnostics": diagnostics
            }
            
        return {
            "engine_final_poc": poc_val,
            "price_levels": price_levels,
            "override": result,
            "diagnostics": diagnostics
        }
    except Exception as e:
        _logger.error(f"[POINT_16] Gaussian KDE Profiling failed for {symbol}: {e}")
        fallback_res = pd.Series(0.0, index=df_in.index, name="kde_volume_density") if df_in is not None else np.array([])
        if engine is not None:
            return engine.apply_override(
                point_id="16",
                raw_value=float(raw_val),
                override_value=0.0,
                df=df_in,
                symbol=symbol,
                error=str(e)
            )
        return {"override": fallback_res, "diagnostics": {"status": "failed", "error": str(e)}}
