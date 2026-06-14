"""
KRONOS V1-ALT — Bias Override Point 01
Dynamic Quantile Veto (Vectorized Implementation)

This module implements the Point 01 bias override. It supports both the vectorized
lookback veto on slot_15 series, and the legacy scalar-return proxy override pattern.
"""

from __future__ import annotations

import logging
from typing import Union, Optional, Dict, Any

import numpy as np
import pandas as pd
from kronos.quant_spec.bias_override_engine import BiasOverrideEngine
from kronos.quant_spec.override_config_cache import get_cached_point_config_with_engine_fallback

logger = logging.getLogger("kronos.overrides.point_01")

_DEFAULT_CONFIG = {
    "lookback": 100,
    "quantile": 0.30,
    "min_periods": 20,
    "fallback_pass_through": True,
    "vectorized_quantile": 0.65,
    "epsilon": 1e-12
}


def _load_point_01_config(engine: Optional[BiasOverrideEngine] = None) -> Dict[str, Any]:
    cfg = get_cached_point_config_with_engine_fallback("point_01", engine)
    merged = dict(_DEFAULT_CONFIG)
    if cfg:
        merged.update(cfg)
    return merged


def compute_vectorized_quantile_veto(
    slot_15: Union[pd.Series, np.ndarray],
    W: int,
    vectorized_quantile: float = _DEFAULT_CONFIG["vectorized_quantile"],
) -> Union[pd.Series, np.ndarray]:
    """
    Computes a boolean veto mask for slot_15 values based on a rolling empirical quantile.
    """
    arr = np.asarray(slot_15, dtype=float)
    n = len(arr)
    veto_mask = np.ones(n, dtype=bool)
    
    if n > W:
        windows = np.lib.stride_tricks.sliding_window_view(arr, window_shape=W)
        quantiles = np.nanquantile(windows, vectorized_quantile, axis=1)
        T_t = quantiles[:-1]
        current_obs = arr[W:]
        veto_condition = (current_obs < T_t)
        invalid_context = np.isnan(T_t)
        veto_mask[W:] = veto_condition | invalid_context
        
    if isinstance(slot_15, pd.Series):
        return pd.Series(veto_mask, index=slot_15.index, name="veto_mask")
    return veto_mask


def compute_point_01_override(
    raw_value: Optional[Union[pd.DataFrame, float, np.ndarray]] = None,
    df: Optional[pd.DataFrame] = None,
    symbol: str = '',
    engine: Optional[BiasOverrideEngine] = None,
    **kwargs
) -> Union[Dict[str, Any], Any]:
    """
    Unified entry point routing to either vectorized series veto or legacy scalar veto.
    
    ACCESS PATTERN NOTE:
    Uses the Hybrid Pragmatic Standard for config access:
    - Direct subscripting cfg["key"] is preferred for internal paths as keys are guaranteed by the loader.
    - Low-level helpers called standalone use _DEFAULT_CONFIG references for isolated safety.
    """
    cfg = _load_point_01_config(engine)
    
    # Check if we are running in vectorized or scalar mode
    if isinstance(raw_value, pd.DataFrame):
        df_in = raw_value
        is_scalar_call = False
        val = 0.0
    else:
        df_in = df
        # If raw_value is pd.Series or np.ndarray (excluding DataFrame), treat as vectorized
        if isinstance(raw_value, (pd.Series, np.ndarray)):
            is_scalar_call = False
            val = 0.0
        else:
            is_scalar_call = True
            # Handle possible names passed via kwargs or raw_value
            if raw_value is not None:
                val = float(raw_value)
            elif "current_slot15" in kwargs:
                val = float(kwargs["current_slot15"])
            elif "slot_15" in kwargs:
                val = float(kwargs["slot_15"])
            else:
                val = 0.0

    try:
        if is_scalar_call:
            # Legacy/scalar logic
            try:
                from kronos.quant_spec.bias_override_engine import OVERRIDES_ENABLED
                if not OVERRIDES_ENABLED:
                    result = val
                else:
                    lb = kwargs.get("lookback", int(cfg["lookback"]))
                    quantile = float(cfg["quantile"])
                    min_periods = int(cfg["min_periods"])
                    fallback_pass = bool(cfg["fallback_pass_through"])

                    if df_in is None:
                        result = val if fallback_pass else 0.0
                    else:
                        close = pd.to_numeric(df_in["close"], errors="coerce").dropna()
                        if len(close) < min_periods:
                            result = val if fallback_pass else 0.0
                        else:
                            recent = close.iloc[-lb:] if len(close) > lb else close
                            log_rets = np.abs(np.log(recent / recent.shift(1)).dropna().values)

                            if len(log_rets) < min_periods:
                                result = val if fallback_pass else 0.0
                            else:
                                rolling_q = float(np.quantile(log_rets, quantile))
                                if val < rolling_q:
                                    result = 0.0
                                else:
                                    result = val
            except Exception as exc:
                logger.warning("[P01] Error computing quantile veto for %s: %s", symbol, exc)
                result = val
                
            raw_val = val
        else:
            # Vectorized array/series mode
            slot_15_data = raw_value if isinstance(raw_value, (pd.Series, np.ndarray)) else kwargs.get("slot_15")
            if slot_15_data is None:
                raise ValueError("Missing slot_15 series/array for vectorized Point 01 calculation.")
            
            window = kwargs.get("W", kwargs.get("lookback"))
            if window is None:
                window = int(cfg["lookback"])
            
            vectorized_quantile = float(cfg["vectorized_quantile"])
            result = compute_vectorized_quantile_veto(slot_15_data, window, vectorized_quantile=vectorized_quantile)
            raw_val = slot_15_data

        diagnostics = {"status": "applied", "config_used": dict(cfg)}
        if engine is not None:
            return engine.apply_override(
                point_id="01",
                raw_value=raw_val,
                override_value=result,
                df=df_in,
                symbol=symbol,
                diagnostics=diagnostics
            )
        return {"override": result, "diagnostics": diagnostics}

    except Exception as e:
        logger.error(f"[POINT_01] Override failed: {e}")
        fallback_val = val if is_scalar_call else np.array([])
        if engine is not None:
            return engine.apply_override(
                point_id="01",
                raw_value=fallback_val,
                override_value=fallback_val,
                df=df_in,
                symbol=symbol,
                error=str(e)
            )
        return {"override": fallback_val, "diagnostics": {"status": "failed", "error": str(e)}}
