"""
Point 30: Sessional Liquidity Cluster Rigidities - HDBSCAN-Density Liquidity Clustering
(Optimized NumPy Implementation)
"""

from __future__ import annotations

import logging
from typing import Union, Optional, Any, Dict

import numpy as np
import pandas as pd

from kronos.quant_spec.bias_override_engine import BiasOverrideEngine
from kronos.quant_spec.override_config_cache import get_cached_point_config_with_engine_fallback

_logger = logging.getLogger("kronos.bias_override.point_30")

_DEFAULT_CONFIG = {
    "W": 100,
    "min_samples": 5,
    "eps_scale": 0.1,
    "volume_col": "volume",
    "epsilon": 1e-12
}


def _load_point_30_config(engine: Optional[BiasOverrideEngine] = None) -> Dict[str, Any]:
    cfg = get_cached_point_config_with_engine_fallback("point_30", engine)
    merged = dict(_DEFAULT_CONFIG)
    if cfg:
        merged.update(cfg)
    return merged


def compute_hdbscan_liquidity_clusters(
    close: Union[pd.Series, np.ndarray],
    volume: Union[pd.Series, np.ndarray],
    W: int = _DEFAULT_CONFIG["W"],
    min_samples: int = _DEFAULT_CONFIG["min_samples"],
    eps_scale: float = _DEFAULT_CONFIG["eps_scale"],
    eps: float = _DEFAULT_CONFIG["epsilon"]
) -> pd.Series:
    """
    Extracts explicit unsupervised microstructural key levels natively out-of-sample.
    """
    is_series = isinstance(close, pd.Series)
    index = close.index if is_series else None
    
    C = np.asarray(close, dtype=float)
    V = np.asarray(volume, dtype=float)
    N = len(C)
    
    if N == 0:
        return pd.Series(dtype=float, index=index, name="liquidity_cluster_medoid")
        
    medoids = np.empty(N, dtype=float)
    medoids[0] = C[0]
    
    for t in range(1, N):
        start_idx = max(0, t - W)
        
        c_win = C[start_idx:t]
        v_win = V[start_idx:t]
        
        median_v = np.median(v_win)
        
        mask = v_win > median_v
        active_c = c_win[mask]
        active_v = v_win[mask]
        
        if len(active_c) < min_samples:
            medoids[t] = medoids[t - 1]
            continue
            
        eps_reach = np.std(c_win) * eps_scale + eps
        
        sort_idx = np.argsort(active_c)
        c_sorted = active_c[sort_idx]
        v_sorted = active_v[sort_idx]
        
        gaps = np.diff(c_sorted)
        split_indices = np.where(gaps > eps_reach)[0] + 1
        
        c_clusters = np.split(c_sorted, split_indices)
        v_clusters = np.split(v_sorted, split_indices)
        
        best_medoid = np.nan
        max_vol = -1.0
        
        for c_cl, v_cl in zip(c_clusters, v_clusters):
            if len(c_cl) >= min_samples:
                vol_sum = np.sum(v_cl)
                if vol_sum > max_vol:
                    max_vol = vol_sum
                    best_medoid = np.median(c_cl)
                    
        if np.isnan(best_medoid):
            medoids[t] = medoids[t - 1]
        else:
            medoids[t] = best_medoid
            
    medoids = np.nan_to_num(medoids, nan=C[0])
    
    return pd.Series(medoids, index=index, name="liquidity_cluster_medoid")


def compute_point_30_override(
    raw_value: Optional[Union[pd.DataFrame, float]] = None,
    df: Optional[pd.DataFrame] = None,
    symbol: str = '',
    engine: Optional[BiasOverrideEngine] = None,
    volume_col: Optional[str] = None,
    W: Optional[int] = None,
    min_samples: Optional[int] = None,
    eps_scale: Optional[float] = None,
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

    cfg = _load_point_30_config(engine)
    diagnostics = {"status": "applied", "config_used": dict(cfg)}

    vol_name = volume_col if volume_col is not None else cfg["volume_col"]
    w_val = W if W is not None else int(cfg["W"])
    min_samp = min_samples if min_samples is not None else int(cfg["min_samples"])
    scale_eps = eps_scale if eps_scale is not None else float(cfg["eps_scale"])
    eps = float(cfg["epsilon"])

    try:
        if df_in is None:
            fallback_res = float(raw_val)
            if engine is not None:
                return engine.apply_override(point_id="30", raw_value=float(raw_val), override_value=fallback_res, df=df_in, symbol=symbol, diagnostics=diagnostics)
            return {"override": fallback_res, "diagnostics": diagnostics}

        col_to_use = vol_name if vol_name in df_in.columns else "volume"
        req_cols = ["close", col_to_use]
        missing = [c for c in req_cols if c not in df_in.columns]
        
        if missing:
            raise ValueError(f"Missing required columns for Point 30: {missing}")
            
        result = compute_hdbscan_liquidity_clusters(
            close=df_in["close"],
            volume=df_in[col_to_use],
            W=w_val,
            min_samples=min_samp,
            eps_scale=scale_eps,
            eps=eps
        )
        
        if engine is not None:
            final = engine.apply_override(
                point_id="30",
                raw_value=float(raw_val),
                override_value=float(result.iloc[-1]) if len(result) > 0 else float(raw_val),
                df=df_in,
                symbol=symbol,
                diagnostics=diagnostics
            )
            if isinstance(raw_value, (pd.Series, np.ndarray)):
                return pd.Series(np.full(len(df_in), final, dtype=float), index=df_in.index, name="liquidity_cluster_medoid")
            return final
            
        return {"override": result, "diagnostics": diagnostics}
    except Exception as e:
        _logger.error(f"[POINT_30] HDBSCAN Liquidity Clustering failed for {symbol}: {e}")
        fallback_res = pd.Series(df_in["close"], index=df_in.index, name="liquidity_cluster_medoid") if df_in is not None else np.array([])
        if engine is not None:
            return engine.apply_override(
                point_id="30",
                raw_value=float(raw_val),
                override_value=float(df_in["close"].iloc[-1]) if df_in is not None and len(df_in) > 0 else float(raw_val),
                df=df_in,
                symbol=symbol,
                error=str(e)
            )
        return {"override": fallback_res, "diagnostics": {"status": "failed", "error": str(e)}}
