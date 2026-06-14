"""
Point 15: Symmetric Path-Risk Target Boundaries - Skewness-Weighted Asymmetric Barriers
(Vectorized & Scalar Hardened Implementation)
"""

from __future__ import annotations

import logging
from typing import Union, Optional, Any, Tuple, Dict

import numpy as np
import pandas as pd
from kronos.quant_spec.bias_override_engine import BiasOverrideEngine
from kronos.quant_spec.override_config_cache import get_cached_point_config_with_engine_fallback

_logger = logging.getLogger("kronos.bias_override.point_15")

_DEFAULT_CONFIG = {
    "W": 100,
    "phi": 2.0,
    "min_scale": 0.1,
    "fallback_barrier": 0.02,
    "epsilon": 1e-12
}


def _load_point_15_config(engine: Optional[BiasOverrideEngine] = None) -> Dict[str, Any]:
    cfg = get_cached_point_config_with_engine_fallback("point_15", engine)
    merged = dict(_DEFAULT_CONFIG)
    if cfg:
        merged.update(cfg)
    return merged


def compute_skewness_weighted_asymmetric_barriers(
    close: Union[pd.Series, np.ndarray],
    W: int = _DEFAULT_CONFIG["W"],
    phi: float = _DEFAULT_CONFIG["phi"],
    min_scale: float = _DEFAULT_CONFIG["min_scale"],
    eps: float = _DEFAULT_CONFIG["epsilon"]
) -> Tuple[pd.Series, pd.Series]:
    """
    Computes rolling dynamic Skewness-Weighted Asymmetric Barriers for Risk Management.
    """
    is_series = isinstance(close, pd.Series)
    index = close.index if is_series else None
    
    C = np.asarray(close, dtype=float)
    N = len(C)
    
    if N == 0:
        empty = pd.Series(dtype=float, index=index)
        return empty, empty
        
    log_ret = np.zeros(N, dtype=float)
    C_prev = np.maximum(C[:-1], eps)
    C_curr = np.maximum(C[1:], eps)
    log_ret[1:] = np.log(C_curr / C_prev)
    
    log_ret_s = pd.Series(log_ret)
    
    sigma_t = log_ret_s.rolling(window=W, min_periods=max(2, W//2)).std(ddof=1).shift(1)
    gamma_skew_t = log_ret_s.rolling(window=W, min_periods=max(2, W//2)).skew().shift(1)
    
    sigma_t = sigma_t.fillna(sigma_t.mean() if len(sigma_t.dropna()) > 0 else 0.0).to_numpy()
    gamma_skew_t = gamma_skew_t.fillna(0.0).to_numpy()
    
    raw_barrier_upper = phi * sigma_t * (1.0 + gamma_skew_t)
    raw_barrier_lower = -phi * sigma_t * (1.0 - gamma_skew_t)
    
    Barrier_upper = np.maximum(raw_barrier_upper, phi * sigma_t * min_scale)
    Barrier_lower = np.minimum(raw_barrier_lower, -phi * sigma_t * min_scale)
    
    Barrier_upper = np.nan_to_num(Barrier_upper, nan=0.0, posinf=0.0, neginf=0.0)
    Barrier_lower = np.nan_to_num(Barrier_lower, nan=0.0, posinf=0.0, neginf=0.0)
    
    s_upper = pd.Series(Barrier_upper, index=index, name="barrier_upper")
    s_lower = pd.Series(Barrier_lower, index=index, name="barrier_lower")
    
    return s_upper, s_lower


def compute_point_15_override(
    raw_barrier: Optional[float] = None,
    df: Optional[pd.DataFrame] = None,
    symbol: str = '',
    engine: Optional[BiasOverrideEngine] = None,
    W: Optional[int] = None,
    phi: Optional[float] = None,
    *args,
    **kwargs
) -> Union[Dict[str, Any], Any]:
    """
    Adapter for KRONOS V1-ALT BiasOverrideEngine.
    Accepts both:
    1. df, W=100, phi=2.0 (standard dataframe return)
    2. raw_barrier=0.02, df=df, symbol=symbol, engine=engine (dict-like return for scalar mining evaluation)
    
    ACCESS PATTERN NOTE:
    Uses the Hybrid Pragmatic Standard for config access:
    - Direct subscripting cfg["key"] is preferred for internal paths as keys are guaranteed by the loader.
    - Low-level helpers called standalone use _DEFAULT_CONFIG references for isolated safety.
    """
    if len(args) > 0 and isinstance(args[0], pd.DataFrame):
        df_in = args[0]
    elif df is not None:
        df_in = df
    elif isinstance(raw_barrier, pd.DataFrame):
        df_in = raw_barrier
    else:
        df_in = None

    cfg = _load_point_15_config(engine)
    diagnostics = {"status": "applied", "config_used": dict(cfg)}

    r_bar = raw_barrier if not isinstance(raw_barrier, pd.DataFrame) else float(cfg["fallback_barrier"])
    if r_bar is None:
        r_bar = float(cfg["fallback_barrier"])
        
    w_val = W if W is not None else int(cfg["W"])
    phi_val = phi if phi is not None else float(cfg["phi"])
    min_scale_val = float(cfg["min_scale"])
    eps = float(cfg["epsilon"])

    try:
        if df_in is None:
            fallback_res = {"barrier_upper": float(r_bar), "barrier_lower": -float(r_bar)}
            if engine is not None:
                return engine.apply_override(point_id="15", raw_value=float(r_bar), override_value=fallback_res, df=df_in, symbol=symbol, diagnostics=diagnostics)
            return {"override": fallback_res, "diagnostics": diagnostics}
            
        if "close" not in df_in.columns:
            raise ValueError("DataFrame must contain a 'close' column.")
            
        upper, lower = compute_skewness_weighted_asymmetric_barriers(
            close=df_in["close"],
            W=w_val,
            phi=phi_val,
            min_scale=min_scale_val,
            eps=eps
        )
        
        close_s = pd.Series(np.asarray(df_in["close"], dtype=float))
        log_ret_s = np.zeros(len(close_s))
        if len(close_s) > 1:
            log_ret_s[1:] = np.log(close_s.values[1:] / np.maximum(close_s.values[:-1], eps))
        skew_series = pd.Series(log_ret_s).rolling(window=w_val, min_periods=max(2, w_val//2)).skew().fillna(0.0)
        skew_val = float(skew_series.iloc[-1]) if len(skew_series) > 0 else 0.0

        is_scalar_style = raw_barrier is not None and not isinstance(raw_barrier, pd.DataFrame)
        
        if is_scalar_style:
            u_val = float(upper.iloc[-1]) if len(upper) > 0 else float(r_bar)
            l_val = float(lower.iloc[-1]) if len(lower) > 0 else -float(r_bar)
            
            if engine is not None:
                u_val = float(engine.apply_override(
                    point_id="15",
                    raw_value=r_bar,
                    override_value=u_val,
                    df=df_in,
                    symbol=symbol,
                    diagnostics=diagnostics
                ))
                l_val = float(engine.apply_override(
                    point_id="15",
                    raw_value=-r_bar,
                    override_value=l_val,
                    df=df_in,
                    symbol=symbol,
                    diagnostics=diagnostics
                ))
            return {"barrier_upper": u_val, "barrier_lower": l_val, "skew": skew_val}
            
        if engine is not None:
            final_u = engine.apply_override(
                point_id="15",
                raw_value=float(r_bar),
                override_value=float(upper.iloc[-1]) if len(upper) > 0 else float(r_bar),
                df=df_in,
                symbol=symbol,
                diagnostics=diagnostics
            )
            final_l = engine.apply_override(
                point_id="15",
                raw_value=-float(r_bar),
                override_value=float(lower.iloc[-1]) if len(lower) > 0 else -float(r_bar),
                df=df_in,
                symbol=symbol,
                diagnostics=diagnostics
            )
            return pd.DataFrame({
                "barrier_upper": pd.Series(np.full(len(df_in), final_u, dtype=float), index=df_in.index),
                "barrier_lower": pd.Series(np.full(len(df_in), final_l, dtype=float), index=df_in.index)
            }, index=df_in.index)
            
        return {"override": pd.DataFrame({
            "barrier_upper": upper,
            "barrier_lower": lower
        }, index=df_in.index), "diagnostics": diagnostics}
        
    except Exception as e:
        _logger.error(f"[POINT_15] Asymmetric Barrier calculation failed for {symbol}: {e}")
        fallback_res = {"barrier_upper": float(r_bar), "barrier_lower": -float(r_bar)}
        if engine is not None:
            return engine.apply_override(
                point_id="15",
                raw_value=float(r_bar),
                override_value=fallback_res,
                df=df_in,
                symbol=symbol,
                error=str(e)
            )
        return {"override": fallback_res, "diagnostics": {"status": "failed", "error": str(e)}}