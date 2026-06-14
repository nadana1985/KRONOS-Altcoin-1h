"""
Point 34: High-Pass Wavelet Phase Distortion - Causal MODWT Daubechies (db4) Filter Matrix
(Numba Optimized / Vectorized Implementation)
"""

from __future__ import annotations

import logging
from typing import Union, Optional, Any, Dict

import numpy as np
import pandas as pd

from kronos.quant_spec.bias_override_engine import BiasOverrideEngine
from kronos.quant_spec.override_config_cache import get_cached_point_config_with_engine_fallback

try:
    from numba import njit
    NUMBA_AVAILABLE = True
except ImportError:
    NUMBA_AVAILABLE = False
    
_logger = logging.getLogger("kronos.bias_override.point_34")

DB4_H = np.array([
    0.1629017140256247,
    0.5054728575456494,
    0.4461037731306634,
    -0.0197875131178601,
    -0.1322535836843666,
    0.0218081502373977,
    0.0232518005356403,
    -0.0074934070624003
])

_DEFAULT_CONFIG = {
    "levels": 3,
    "target_col": "close",
    "epsilon": 1e-12
}


def _load_point_34_config(engine: Optional[BiasOverrideEngine] = None) -> Dict[str, Any]:
    cfg = get_cached_point_config_with_engine_fallback("point_34", engine)
    merged = dict(_DEFAULT_CONFIG)
    if cfg:
        merged.update(cfg)
    return merged


if NUMBA_AVAILABLE:
    @njit
    def _causal_modwt_db4_lowpass_core(X: np.ndarray, levels: int) -> np.ndarray:
        N = len(X)
        V = np.copy(X)
        V_next = np.zeros(N)
        
        for j in range(levels):
            step = 2 ** j
            V_next[:] = 0.0
            
            for t in range(N):
                val = 0.0
                for k in range(8):
                    idx = t - k * step
                    if idx >= 0:
                        val += DB4_H[k] * V[idx]
                    else:
                        val += DB4_H[k] * V[0]
                        
                V_next[t] = val
                
            V[:] = V_next[:]
            
        return V
else:
    def _causal_modwt_db4_lowpass_core(X: np.ndarray, levels: int) -> np.ndarray:
        N = len(X)
        V = np.copy(X)
        V_next = np.zeros(N)
        
        for j in range(levels):
            step = 2 ** j
            V_next[:] = 0.0
            
            for k in range(8):
                shifted_V = np.roll(V, k * step)
                if k * step > 0:
                    shifted_V[:k * step] = V[0]
                    
                V_next += DB4_H[k] * shifted_V
                
            V[:] = V_next[:]
            
        return V


def compute_modwt_db4_trend_reconstruction(
    target_series: Union[pd.Series, np.ndarray],
    levels: int = _DEFAULT_CONFIG["levels"]
) -> pd.Series:
    """
    Computes a strictly causal low-frequency microstructural sequence via MODWT extraction organically.
    """
    is_series = isinstance(target_series, pd.Series)
    index = target_series.index if is_series else None
    
    X = np.asarray(target_series, dtype=float)
    N = len(X)
    
    if N == 0:
        return pd.Series(dtype=float, index=index, name="modwt_db4_trend")
        
    X_shifted = np.empty_like(X)
    X_shifted[0] = X[0]
    X_shifted[1:] = X[:-1]
    
    trend_t = _causal_modwt_db4_lowpass_core(X_shifted, levels=levels)
    trend_t = np.nan_to_num(trend_t, nan=X[0])
    
    return pd.Series(trend_t, index=index, name="modwt_db4_trend")


def compute_point_34_override(
    raw_value: Optional[Union[pd.DataFrame, float]] = None,
    df: Optional[pd.DataFrame] = None,
    symbol: str = '',
    engine: Optional[BiasOverrideEngine] = None,
    target_col: Optional[str] = None,
    levels: Optional[int] = None,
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

    cfg = _load_point_34_config(engine)
    diagnostics = {"status": "applied", "config_used": dict(cfg)}

    col_name = target_col if target_col is not None else cfg["target_col"]
    levels_val = levels if levels is not None else int(cfg["levels"])

    try:
        if df_in is None:
            fallback_res = float(raw_val)
            if engine is not None:
                return engine.apply_override(point_id="34", raw_value=float(raw_val), override_value=fallback_res, df=df_in, symbol=symbol, diagnostics=diagnostics)
            return {"override": fallback_res, "diagnostics": diagnostics}

        col_to_use = col_name if col_name in df_in.columns else "close"
        if col_to_use not in df_in.columns:
            raise ValueError(f"Missing required target column '{col_name}' for Point 34.")
            
        result = compute_modwt_db4_trend_reconstruction(
            target_series=df_in[col_to_use],
            levels=levels_val
        )
        
        if engine is not None:
            final = engine.apply_override(
                point_id="34",
                raw_value=float(raw_val),
                override_value=float(result.iloc[-1]) if len(result) > 0 else float(raw_val),
                df=df_in,
                symbol=symbol,
                diagnostics=diagnostics
            )
            if isinstance(raw_value, (pd.Series, np.ndarray)):
                return pd.Series(np.full(len(df_in), final, dtype=float), index=df_in.index, name="modwt_db4_trend")
            return final
            
        return {"override": result, "diagnostics": diagnostics}
    except Exception as e:
        _logger.error(f"[POINT_34] MODWT db4 Trend Reconstruction failed for {symbol}: {e}")
        fallback_res = pd.Series(0.0, index=df_in.index, name="modwt_db4_trend") if df_in is not None else np.array([])
        if engine is not None:
            return engine.apply_override(
                point_id="34",
                raw_value=float(raw_val),
                override_value=0.0,
                df=df_in,
                symbol=symbol,
                error=str(e)
            )
        return {"override": fallback_res, "diagnostics": {"status": "failed", "error": str(e)}}
