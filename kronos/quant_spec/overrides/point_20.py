"""
Point 20: Trade-Count Uniform Weighting - Normalized Shannon Count Entropy
(Vectorized & Numba-Compiled Hardened Implementation)
"""

from __future__ import annotations

import logging
from typing import Union, Optional, Any, Dict
import numpy as np
import pandas as pd
import numba

from kronos.quant_spec.bias_override_engine import BiasOverrideEngine
from kronos.quant_spec.override_config_cache import get_cached_point_config_with_engine_fallback

_logger = logging.getLogger("kronos.bias_override.point_20")

_DEFAULT_CONFIG = {
    "W_eps": 24,
    "n_bins": 10,
    "volume_col": "volume",
    "trade_count_col": "number_of_trades",
    "epsilon": 1e-12
}


def _load_point_20_config(engine: Optional[BiasOverrideEngine] = None) -> Dict[str, Any]:
    cfg = get_cached_point_config_with_engine_fallback("point_20", engine)
    merged = dict(_DEFAULT_CONFIG)
    if cfg:
        merged.update(cfg)
    return merged


@numba.njit(cache=True)
def _rolling_shannon_entropy_numba(V: np.ndarray, W: int, n_bins: int) -> np.ndarray:
    """
    Numba-compiled rolling histogram-based Shannon Entropy calculator.
    Guarantees a mathematically sound PMF (simplex constraints) for every window.
    """
    n = len(V)
    out = np.zeros(n, dtype=np.float64)
    if n < W:
        return out
        
    for t in range(W - 1, n):
        window_data = V[t - W + 1 : t + 1]
        
        # Determine range for localized quantile state bins
        v_min = window_data[0]
        v_max = window_data[0]
        for val in window_data:
            if val < v_min:
                v_min = val
            if val > v_max:
                v_max = val
                
        # Handle zero-variance window
        if v_max == v_min or np.isnan(v_min) or np.isnan(v_max):
            out[t] = 0.0
            continue
            
        counts = np.zeros(n_bins, dtype=np.float64)
        bin_width = (v_max - v_min) / n_bins
        if bin_width <= 0:
            out[t] = 0.0
            continue
            
        for val in window_data:
            if np.isnan(val):
                continue
            bin_idx = int((val - v_min) / bin_width)
            if bin_idx >= n_bins:
                bin_idx = n_bins - 1
            elif bin_idx < 0:
                bin_idx = 0
            counts[bin_idx] += 1.0
            
        total = np.sum(counts)
        if total <= 0:
            out[t] = 0.0
            continue
            
        # PMF normalization: satisfies sum(p) == 1.0
        p = counts / total
        
        entropy = 0.0
        for pi in p:
            if pi > 0.0:
                entropy -= pi * np.log(pi)
                
        max_entropy = np.log(n_bins)
        out[t] = entropy / max_entropy if max_entropy > 0.0 else 0.0
        
    # Backfill warm-up period
    for t in range(W - 1):
        out[t] = out[W - 1]
        
    return out


def compute_normalized_shannon_count_entropy(
    volume: Union[pd.Series, np.ndarray],
    trade_count: Union[pd.Series, np.ndarray],
    W_eps: int = _DEFAULT_CONFIG["W_eps"],
    n_bins: int = _DEFAULT_CONFIG["n_bins"],
    eps: float = _DEFAULT_CONFIG["epsilon"]
) -> pd.Series:
    """
    Computes Shannon Count Entropy based on trade sizes normalized to a valid PMF rolling window.
    """
    is_series = isinstance(volume, pd.Series)
    index = volume.index if is_series else None
    
    V_t = np.asarray(volume, dtype=float)
    Count_t = np.asarray(trade_count, dtype=float)
    
    # Calculate trade sizes equivalent (V_t / Count_t)
    trade_sizes = V_t / np.maximum(Count_t, eps)
    trade_sizes = np.nan_to_num(trade_sizes, nan=0.0, posinf=0.0, neginf=0.0)
    
    entropy_arr = _rolling_shannon_entropy_numba(trade_sizes, W_eps, n_bins)
    
    # Scrub outputs from potential floating point irregularities
    entropy_arr = np.nan_to_num(entropy_arr, nan=0.0, posinf=0.0, neginf=0.0)
    entropy_arr = np.clip(entropy_arr, 0.0, 1.0)
    
    return pd.Series(entropy_arr, index=index, name="shannon_entropy")


def compute_point_20_override(
    raw_value: Optional[Union[pd.DataFrame, float]] = None,
    df: Optional[pd.DataFrame] = None,
    symbol: str = '',
    engine: Optional[BiasOverrideEngine] = None,
    volume_col: Optional[str] = None,
    trade_count_col: Optional[str] = None,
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

    cfg = _load_point_20_config(engine)
    diagnostics = {"status": "applied", "config_used": dict(cfg)}
    
    v_col = volume_col if volume_col is not None else cfg["volume_col"]
    tc_col = trade_count_col if trade_count_col is not None else cfg["trade_count_col"]
    w_eps = int(cfg["W_eps"])
    n_bins = int(cfg["n_bins"])
    eps = float(cfg["epsilon"])
    
    try:
        if df_in is None:
            fallback_res = float(raw_val)
            if engine is not None:
                return engine.apply_override(point_id="20", raw_value=float(raw_val), override_value=fallback_res, df=df_in, symbol=symbol, diagnostics=diagnostics)
            return {"override": fallback_res, "diagnostics": diagnostics}

        # Map fields if standard columns are missing but alternative exists
        actual_vol = v_col if v_col in df_in.columns else ("volume" if "volume" in df_in.columns else None)
        actual_cnt = tc_col if tc_col in df_in.columns else ("number_of_trades" if "number_of_trades" in df_in.columns else None)
        
        if actual_vol is None or actual_cnt is None:
            raise ValueError(f"Missing required columns for Point 20: volume_col={v_col}, trade_count_col={tc_col}")
            
        new_val = compute_normalized_shannon_count_entropy(
            volume=df_in[actual_vol],
            trade_count=df_in[actual_cnt],
            W_eps=w_eps,
            n_bins=n_bins,
            eps=eps
        )
        
        if engine is not None:
            final = engine.apply_override(
                point_id="20",
                raw_value=float(raw_val),
                override_value=float(new_val.iloc[-1]) if len(new_val) > 0 else float(raw_val),
                df=df_in,
                symbol=symbol,
                diagnostics=diagnostics
            )
            if isinstance(raw_value, (pd.Series, np.ndarray)):
                return pd.Series(np.full(len(df_in), final, dtype=float), index=df_in.index, name="shannon_entropy")
            return final
            
        return {"override": new_val, "diagnostics": diagnostics}
    except Exception as e:
        _logger.error(f"[POINT_20] Normalized Shannon Count Entropy failed for {symbol}: {e}")
        fallback_res = pd.Series(0.0, index=df_in.index, name="shannon_entropy") if df_in is not None else np.array([])
        if engine is not None:
            return engine.apply_override(
                point_id="20",
                raw_value=float(raw_val),
                override_value=0.0,
                df=df_in,
                symbol=symbol,
                error=str(e)
            )
        return {"override": fallback_res, "diagnostics": {"status": "failed", "error": str(e)}}
