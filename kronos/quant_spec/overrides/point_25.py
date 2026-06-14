"""
Point 25: Static S/R Memory Decay Parameters - Information-Entropy Adaptive Memory Half-Life
(Vectorized Implementation)
"""

from __future__ import annotations

import logging
from typing import Union, Optional, Any, Dict

import numpy as np
import pandas as pd

from kronos.quant_spec.bias_override_engine import BiasOverrideEngine
from kronos.quant_spec.override_config_cache import get_cached_point_config_with_engine_fallback

_logger = logging.getLogger("kronos.bias_override.point_25")

_DEFAULT_CONFIG = {
    "lambda_base": 0.99,
    "W": 24,
    "entropy_col": "shannon_entropy",
    "epsilon": 1e-12
}


def _load_point_25_config(engine: Optional[BiasOverrideEngine] = None) -> Dict[str, Any]:
    cfg = get_cached_point_config_with_engine_fallback("point_25", engine)
    merged = dict(_DEFAULT_CONFIG)
    if cfg:
        merged.update(cfg)
    return merged


def compute_entropy_adaptive_memory_decay(
    entropy_series: Union[pd.Series, np.ndarray],
    lambda_base: float = _DEFAULT_CONFIG["lambda_base"],
    W: int = _DEFAULT_CONFIG["W"],
    eps: float = _DEFAULT_CONFIG["epsilon"]
) -> pd.Series:
    """
    Computes an adaptive memory decay factor scaled strictly against order-flow entropy natively.
    """
    is_series = isinstance(entropy_series, pd.Series)
    index = entropy_series.index if is_series else None
    
    Entropy = np.asarray(entropy_series, dtype=float)
    N = len(Entropy)
    
    if N == 0:
        return pd.Series(dtype=float, index=index, name="adaptive_memory_decay")
        
    safe_mean = np.mean(Entropy) if N > 0 else 0.5
    pad_Entropy = np.pad(Entropy, (W - 1, 0), mode='constant', constant_values=safe_mean)
    windows = np.lib.stride_tricks.sliding_window_view(pad_Entropy, window_shape=W)
    
    min_raw = np.min(windows, axis=1)
    max_raw = np.max(windows, axis=1)
    
    min_t = np.empty_like(min_raw)
    max_t = np.empty_like(max_raw)
    
    min_t[0] = np.min(Entropy) if N > 0 else 0.0
    max_t[0] = np.max(Entropy) if N > 0 else 1.0
    
    min_t[1:] = min_raw[:-1]
    max_t[1:] = max_raw[:-1]
    
    H_norm_raw = (Entropy - min_t) / (max_t - min_t + eps)
    H_norm_t = np.clip(H_norm_raw, 0.0, 1.0)
    
    lambda_t = lambda_base * (1.0 - H_norm_t)
    
    lambda_t = np.nan_to_num(lambda_t, nan=lambda_base, posinf=lambda_base, neginf=0.0)
    lambda_t = np.clip(lambda_t, 0.0, 1.0)
    
    return pd.Series(lambda_t, index=index, name="adaptive_memory_decay")


def compute_point_25_override(
    raw_value: Optional[Union[pd.DataFrame, float]] = None,
    df: Optional[pd.DataFrame] = None,
    symbol: str = '',
    engine: Optional[BiasOverrideEngine] = None,
    entropy_col: Optional[str] = None,
    lambda_base: Optional[float] = None,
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
        raw_val = float(_DEFAULT_CONFIG["lambda_base"])
    else:
        df_in = df
        raw_val = raw_value if raw_value is not None else float(_DEFAULT_CONFIG["lambda_base"])

    cfg = _load_point_25_config(engine)
    diagnostics = {"status": "applied", "config_used": dict(cfg)}

    col_name = entropy_col if entropy_col is not None else cfg["entropy_col"]
    l_base = lambda_base if lambda_base is not None else float(cfg["lambda_base"])
    w_val = W if W is not None else int(cfg["W"])
    eps = float(cfg["epsilon"])

    try:
        if df_in is None:
            fallback_res = float(raw_val)
            if engine is not None:
                return engine.apply_override(point_id="25", raw_value=float(raw_val), override_value=fallback_res, df=df_in, symbol=symbol, diagnostics=diagnostics)
            return {"override": fallback_res, "diagnostics": diagnostics}

        col_to_use = col_name if col_name in df_in.columns else "shannon_entropy"
        if col_to_use not in df_in.columns:
            # Inline failsafe: Natively invoke Point 20 module processing safely inside the pipeline
            from kronos.quant_spec.overrides.point_20 import compute_normalized_shannon_count_entropy
            if "volume" in df_in.columns and "number_of_trades" in df_in.columns:
                entropy_series = compute_normalized_shannon_count_entropy(
                    df_in["volume"], df_in["number_of_trades"]
                )
            else:
                raise ValueError(f"Missing required target column '{col_name}' or prerequisites for Point 25.")
        else:
            entropy_series = df_in[col_to_use]
            
        result = compute_entropy_adaptive_memory_decay(
            entropy_series=entropy_series,
            lambda_base=l_base,
            W=w_val,
            eps=eps
        )
        
        if engine is not None:
            final = engine.apply_override(
                point_id="25",
                raw_value=float(raw_val),
                override_value=float(result.iloc[-1]) if len(result) > 0 else float(raw_val),
                df=df_in,
                symbol=symbol,
                diagnostics=diagnostics
            )
            if isinstance(raw_value, (pd.Series, np.ndarray)):
                return pd.Series(np.full(len(df_in), final, dtype=float), index=df_in.index, name="adaptive_memory_decay")
            return final
            
        return {"override": result, "diagnostics": diagnostics}
    except Exception as e:
        _logger.error(f"[POINT_25] Adaptive Entropy Memory Decay failed for {symbol}: {e}")
        fallback_res = pd.Series(l_base, index=df_in.index, name="adaptive_memory_decay") if df_in is not None else np.array([])
        if engine is not None:
            return engine.apply_override(
                point_id="25",
                raw_value=float(raw_val),
                override_value=l_base,
                df=df_in,
                symbol=symbol,
                error=str(e)
            )
        return {"override": fallback_res, "diagnostics": {"status": "failed", "error": str(e)}}