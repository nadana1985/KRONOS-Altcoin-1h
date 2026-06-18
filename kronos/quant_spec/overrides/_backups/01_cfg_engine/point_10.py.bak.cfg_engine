"""
Point 10: Sessional Latency Bias - Systemic Timestamp Latency Truncation
(Vectorized Implementation)
"""

from __future__ import annotations

import time
import logging
from typing import Union, Optional, Any, Dict

import numpy as np
import pandas as pd
from kronos.quant_spec.bias_override_engine import BiasOverrideEngine
from kronos.quant_spec.override_config_cache import get_cached_point_config_with_engine_fallback

_logger = logging.getLogger("kronos.bias_override.point_10")





def compute_systemic_timestamp_latency_truncation(
    CT: Union[pd.Series, np.ndarray],
    system_time_ms: Optional[float] = None,
    tau_measured_latency: float = None
) -> pd.Series:
    """
    Computes a high-speed boolean mask array filter for data settlement.
    """
    is_series = isinstance(CT, pd.Series)
    index = CT.index if is_series else None
    
    CT_arr = np.asarray(CT, dtype=np.int64)
    
    if system_time_ms is None:
        system_time_ms = time.time() * 1000.0
        
    truncate_mask = (system_time_ms - CT_arr) >= tau_measured_latency
    return pd.Series(truncate_mask, index=index, name="latency_truncate_mask")


def compute_point_10_override(
    df: pd.DataFrame,
    W_t: np.ndarray,
    epsilon_t: np.ndarray,
    symbol: str = '',
    **kwargs: Any
) -> pd.Series:
    """
    Standardized entrypoint routing to Systemic Timestamp Latency Truncation.
    
    ACCESS PATTERN NOTE:
    Uses the Hybrid Pragmatic Standard for config access:
    - Direct subscripting cfg["key"] is preferred for internal paths as keys are guaranteed by the loader.
    - Low-level helpers called standalone use _DEFAULT_CONFIG references for isolated safety.
    """
    w_arr = np.asarray(W_t, dtype=np.float64)
    eps_arr = np.asarray(epsilon_t, dtype=np.float64)
    raw_value = df

    if isinstance(raw_value, pd.DataFrame):
        df_in = raw_value
        raw_val = 0.0
    else:
        df_in = df
        raw_val = float(raw_value) if raw_value is not None else 0.0
    diagnostics = {"status": "applied", "config_used": dict(cfg)}

    t_col = kwargs.get("timestamp_col", cfg["timestamp_col"])
    tau_val = float(kwargs.get("tau_measured_latency", cfg["tau_measured_latency"]))
    sys_time = kwargs.get("system_time_ms")

    try:
        if df_in is None:
            raise ValueError("DataFrame input required for latency check.")

        if t_col not in df_in.columns:
            fallback_col = "timestamp" if "timestamp" in df_in.columns else None
            if fallback_col:
                CT = df_in[fallback_col]
            else:
                raise ValueError(f"Required millisecond timestamp column '{t_col}' missing.")
        else:
            CT = df_in[t_col]
            
        result = compute_systemic_timestamp_latency_truncation(
            CT=CT,
            system_time_ms=sys_time,
            tau_measured_latency=tau_val
        )
        
        if engine is not None:
            last_val = bool(result.iloc[-1]) if len(result) > 0 else True
            final = engine.apply_override(
                point_id="10",
                raw_value=raw_val,
                override_value=raw_val if last_val else 0.0,
                df=df_in,
                symbol=symbol,
                diagnostics=diagnostics
            )
            return pd.Series(np.full(len(df_in), final, dtype=float), index=df_in.index, name="latency_truncate_mask")
            
        return {"override": result, "diagnostics": diagnostics}
    except Exception as e:
        _logger.error(f"[POINT_10] Systemic Timestamp Latency Truncation failed for {symbol}: {e}")
        fallback_res = pd.Series(True, index=df_in.index, name="latency_truncate_mask") if df_in is not None else np.array([])
        if engine is not None:
            try:
                return engine.apply_override(
                    point_id="10",
                    raw_value=raw_val,
                    override_value=raw_val,
                    df=df_in,
                    symbol=symbol,
                    error=str(e)
                )
            except Exception:
                return fallback_res
        return {"override": fallback_res, "diagnostics": {"status": "failed", "error": str(e)}}
