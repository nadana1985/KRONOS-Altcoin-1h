"""
Point 04: Manual Linear Multiplier Bias - Strict Rolling Percentile Rank Transform
(Vectorized Implementation)

Eliminates arbitrary manual linear multipliers. Maps feature signals into a dynamic
non-parametric percentile space bound in [0.0, 1.0], using a strict causality barrier.
"""

from __future__ import annotations

import logging
from typing import Union, Optional, Any, Dict

import numpy as np
import pandas as pd
from kronos.quant_spec.bias_override_engine import BiasOverrideEngine
from kronos.quant_spec.override_config_cache import get_cached_point_config_with_engine_fallback

_logger = logging.getLogger("kronos.bias_override.point_04")

_DEFAULT_CONFIG = {
    "W": 100,
    "warmup_rank": 0.5
}


def _load_point_04_config(engine: Optional[BiasOverrideEngine] = None) -> Dict[str, Any]:
    cfg = get_cached_point_config_with_engine_fallback("point_04", engine)
    merged = dict(_DEFAULT_CONFIG)
    if cfg:
        merged.update(cfg)
    return merged


def compute_strict_rolling_percentile_rank(
    X: Union[pd.Series, np.ndarray],
    W: int,
    warmup_rank: float = _DEFAULT_CONFIG["warmup_rank"],
) -> Union[pd.Series, np.ndarray]:
    """
    Computes a strictly causal rolling percentile rank.
    """
    is_series = isinstance(X, pd.Series)
    X_arr = np.asarray(X, dtype=float)
    
    N = len(X_arr)
    
    # Initialize output array with the neutral warmup_rank baseline for warm-up index 't' < W
    R = np.full(N, warmup_rank, dtype=float)
    
    if N > W:
        windows = np.lib.stride_tricks.sliding_window_view(X_arr, window_shape=W)
        X_hist = windows[:-1]  # shape: (N - W, W)
        X_t = X_arr[W:]  # shape: (N - W,)
        X_t_expanded = X_t[:, np.newaxis]  # shape: (N - W, 1)
        
        indicators = (X_hist <= X_t_expanded)
        valid_hist = ~np.isnan(X_hist)
        indicators = indicators & valid_hist
        valid_counts = valid_hist.sum(axis=1)
        
        valid_counts = np.maximum(valid_counts, 1)
        rank_t = indicators.sum(axis=1) / valid_counts
        rank_t = np.where(np.isnan(X_t), warmup_rank, rank_t)
        
        R[W:] = rank_t
        
    R = np.clip(R, 0.0, 1.0)
        
    if is_series:
        return pd.Series(R, index=X.index, name="rank_transform")
        
    return R


def compute_point_04_override(
    raw_value: Optional[Union[pd.DataFrame, float, np.ndarray]] = None,
    df: Optional[pd.DataFrame] = None,
    symbol: str = '',
    engine: Optional[BiasOverrideEngine] = None,
    **kwargs
) -> Union[Dict[str, Any], Any]:
    """
    Adapter for KRONOS V1-ALT BiasOverrideEngine.
    
    ACCESS PATTERN NOTE:
    Uses the Hybrid Pragmatic Standard for config access:
    - Direct subscripting cfg["key"] is preferred for internal paths as keys are guaranteed by the loader.
    - Low-level helpers called standalone use _DEFAULT_CONFIG references for isolated safety.
    """
    df_in = df if df is not None else (raw_value if isinstance(raw_value, pd.DataFrame) else None)
    cfg = _load_point_04_config(engine)
    diagnostics = {"status": "applied", "config_used": dict(cfg)}
    window = int(kwargs.get("W", kwargs.get("window", cfg["W"])))
    warmup_rank = float(cfg["warmup_rank"])
    
    try:
        # Determine the signal/history proxy to rank
        signal = kwargs.get("history_proxy", kwargs.get("signal"))
        if signal is None:
            target_column = kwargs.get("target_column")
            if target_column is not None and df_in is not None and target_column in df_in.columns:
                signal = df_in[target_column]
            elif df_in is not None:
                if "close" in df_in.columns:
                    signal = df_in["close"]
                else:
                    signal = df_in.iloc[:, 0]
            elif isinstance(raw_value, (pd.Series, np.ndarray)):
                signal = raw_value
            else:
                raise ValueError("No historical signal/proxy/DataFrame available for Point 04 rank computation.")
                
        result = compute_strict_rolling_percentile_rank(signal, W=window, warmup_rank=warmup_rank)
        
        if engine is not None:
            raw_scalar = float(raw_value) if isinstance(raw_value, (int, float)) else 0.0
            val_out = result.iloc[-1] if hasattr(result, "iloc") and len(result) > 0 else float(result[-1]) if hasattr(result, "__len__") and len(result) > 0 else float(result)
            return engine.apply_override(
                point_id="04",
                raw_value=raw_scalar,
                override_value=val_out,
                df=df_in,
                symbol=symbol,
                diagnostics=diagnostics
            )
        return {"override": result, "diagnostics": diagnostics}
    except Exception as e:
        _logger.error(f"[POINT_04] Rolling Rank Transform failed for {symbol}: {e}")
        fallback_val = pd.Series(warmup_rank, index=df_in.index, name="rank_transform") if df_in is not None else np.array([])
        if engine is not None:
            return engine.apply_override(
                point_id="04",
                raw_value=raw_value if isinstance(raw_value, (int, float)) else 0.0,
                override_value=warmup_rank,
                df=df_in,
                symbol=symbol,
                error=str(e)
            )
        return {"override": fallback_val, "diagnostics": {"status": "failed", "error": str(e)}}