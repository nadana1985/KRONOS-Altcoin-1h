"""
Point 17: Constant Spread Assumptions - Corwin-Schultz High-Low Range Spread Estimator
(Vectorized Implementation)

Replaces rigid, static spread assumptions by continuously extracting implied 
bid-ask execution frictions natively from high-low price extremes. Eradicates 
cheap, single-period technical proxies to enforce exact mathematical compliance.
"""

from __future__ import annotations

import logging
from typing import Union, Optional, Any, Dict

import numpy as np
import pandas as pd
from kronos.quant_spec.bias_override_engine import BiasOverrideEngine
from kronos.quant_spec.override_config_cache import get_cached_point_config_with_engine_fallback

_logger = logging.getLogger("kronos.bias_override.point_17")

_DEFAULT_CONFIG = {
    "epsilon": 1e-12
}


def _load_point_17_config(engine: Optional[BiasOverrideEngine] = None) -> Dict[str, Any]:
    cfg = get_cached_point_config_with_engine_fallback("point_17", engine)
    merged = dict(_DEFAULT_CONFIG)
    if cfg:
        merged.update(cfg)
    return merged


def compute_corwin_schultz_spread(
    high: Union[pd.Series, np.ndarray],
    low: Union[pd.Series, np.ndarray],
    eps: float = _DEFAULT_CONFIG["epsilon"]
) -> pd.Series:
    """
    Computes a continuous Corwin-Schultz (2012) implied spread natively across arrays.
    """
    is_series = isinstance(high, pd.Series)
    index = high.index if is_series else None
    
    H = np.asarray(high, dtype=float)
    L = np.asarray(low, dtype=float)
    
    N = len(H)
    
    if N == 0:
        return pd.Series(dtype=float, index=index, name="corwin_schultz_spread")
        
    H_safe = np.maximum(H, eps)
    L_safe = np.maximum(L, eps)
    
    local_var = np.log(H_safe / L_safe) ** 2
    
    local_var_prev = np.empty_like(local_var)
    local_var_prev[0] = local_var[0]
    local_var_prev[1:] = local_var[:-1]
    
    H_prev = np.empty_like(H_safe)
    H_prev[0] = H_safe[0]
    H_prev[1:] = H_safe[:-1]
    
    L_prev = np.empty_like(L_safe)
    L_prev[0] = L_safe[0]
    L_prev[1:] = L_safe[:-1]
    
    beta = local_var + local_var_prev
    joint_high = np.maximum(H_safe, H_prev)
    joint_low = np.minimum(L_safe, L_prev)
    
    gamma_joint = np.log(joint_high / joint_low) ** 2
    
    k_denom = 3.0 - 2.0 * np.sqrt(2.0)
    
    beta_safe = np.maximum(beta, 0.0)
    gamma_safe = np.maximum(gamma_joint, 0.0)
    
    alpha = ((np.sqrt(2.0 * beta_safe) - np.sqrt(beta_safe)) / k_denom) - np.sqrt(gamma_safe / k_denom)
    
    exp_alpha = np.exp(alpha)
    Spread_t = (2.0 * (exp_alpha - 1.0)) / (1.0 + exp_alpha)
    
    Spread_t = np.maximum(Spread_t, 0.0)
    Spread_t = np.nan_to_num(Spread_t, nan=0.0, posinf=0.0, neginf=0.0)
    
    return pd.Series(Spread_t, index=index, name="corwin_schultz_spread")


def compute_point_17_override(
    raw_value: Optional[Union[pd.DataFrame, float, np.ndarray]] = None,
    df: Optional[pd.DataFrame] = None,
    symbol: str = '',
    engine: Optional[BiasOverrideEngine] = None,
    **kwargs
) -> Union[Dict[str, Any], Any]:
    """
    Adapter for KRONOS V1-ALT BiasOverrideEngine.
    Extracts explicit, mathematically exact implied frictions directly from exchange data streams.
    
    ACCESS PATTERN NOTE:
    Uses the Hybrid Pragmatic Standard for config access:
    - Direct subscripting cfg["key"] is preferred for internal paths as keys are guaranteed by the loader.
    - Low-level helpers called standalone use _DEFAULT_CONFIG references for isolated safety.
    """
    df_in = df if df is not None else (raw_value if isinstance(raw_value, pd.DataFrame) else None)
    cfg = _load_point_17_config(engine)
    diagnostics = {"status": "applied", "config_used": dict(cfg)}
    eps = float(cfg["epsilon"])

    # raw_spread is raw_value if it's float/int, else we get it from kwargs, or fallback to 0.0
    raw_spread = kwargs.get("raw_spread")
    if raw_spread is None:
        if isinstance(raw_value, (int, float)) and not isinstance(raw_value, bool):
            raw_spread = float(raw_value)
        else:
            raw_spread = 0.0
    else:
        raw_spread = float(raw_spread)

    try:
        if df_in is None:
            raise ValueError("DataFrame input required for Point 17 Corwin-Schultz spread.")
            
        req_cols = ["high", "low"]
        missing = [c for c in req_cols if c not in df_in.columns]
        
        if missing:
            raise ValueError(f"Missing required columns for Point 17: {missing}")
            
        result = compute_corwin_schultz_spread(
            high=df_in["high"],
            low=df_in["low"],
            eps=eps
        )
        
        if engine is not None:
            final = engine.apply_override(
                point_id="17",
                raw_value=raw_spread,
                override_value=float(result.iloc[-1]) if len(result) > 0 else raw_spread,
                df=df_in,
                symbol=symbol,
                diagnostics=diagnostics
            )
            return pd.Series(np.full(len(df_in), final, dtype=float), index=df_in.index, name="corwin_schultz_spread")
            
        return {"override": result, "diagnostics": diagnostics}
    except Exception as e:
        _logger.error(f"[POINT_17] Corwin-Schultz Implied Spread failed for {symbol}: {e}")
        fallback_res = pd.Series(raw_spread, index=df_in.index, name="corwin_schultz_spread") if df_in is not None else np.array([])
        if engine is not None:
            try:
                return engine.apply_override(
                    point_id="17",
                    raw_value=raw_spread,
                    override_value=raw_spread,
                    df=df_in,
                    symbol=symbol,
                    error=str(e)
                )
            except Exception:
                return fallback_res
        return {"override": fallback_res, "diagnostics": {"status": "failed", "error": str(e)}}