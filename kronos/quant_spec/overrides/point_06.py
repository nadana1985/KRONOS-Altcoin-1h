"""
Point 06: Discrete Liquidity Filtering Bias - Continuous Amihud Decay Adjuster
(Vectorized & Scalar Hardened Implementation)
"""

from __future__ import annotations

import logging
from typing import Union, Optional, Any, Dict

import numpy as np
import pandas as pd
from kronos.quant_spec.bias_override_engine import BiasOverrideEngine
from kronos.quant_spec.override_config_cache import get_cached_point_config_with_engine_fallback

_logger = logging.getLogger("kronos.bias_override.point_06")

_DEFAULT_CONFIG = {
    "W": 24,
    "lambda_decay": 2.0,
    "eps_scale": 0.1,
    "eps_min": 1e-6,
    "epsilon": 1e-12
}


def _load_point_06_config(engine: Optional[BiasOverrideEngine] = None) -> Dict[str, Any]:
    cfg = get_cached_point_config_with_engine_fallback("point_06", engine)
    merged = dict(_DEFAULT_CONFIG)
    if cfg:
        merged.update(cfg)
    return merged


def compute_continuous_amihud_decay(
    close: Union[pd.Series, np.ndarray],
    open_price: Union[pd.Series, np.ndarray],
    quote_volume: Union[pd.Series, np.ndarray],
    W: int = _DEFAULT_CONFIG["W"],
    lambda_decay: float = _DEFAULT_CONFIG["lambda_decay"],
    eps_scale: float = _DEFAULT_CONFIG["eps_scale"],
    eps_min: float = _DEFAULT_CONFIG["eps_min"],
    eps: float = _DEFAULT_CONFIG["epsilon"]
) -> Union[pd.Series, np.ndarray]:
    """
    Computes the Continuous Amihud Decay weight for each bar.
    """
    is_series = isinstance(close, pd.Series)
    
    C = np.asarray(close, dtype=float)
    O = np.asarray(open_price, dtype=float)
    Q = np.asarray(quote_volume, dtype=float)
    
    N = len(C)
    w_t = np.ones(N, dtype=float)
    
    if N >= W:
        O_safe = np.maximum(O, eps)
        C_safe = np.maximum(C, eps)
        
        abs_log_ret = np.abs(np.log(C_safe / O_safe))
        
        Q_windows = np.lib.stride_tricks.sliding_window_view(Q, window_shape=W)
        num_windows = np.lib.stride_tricks.sliding_window_view(abs_log_ret, window_shape=W)
        
        Q_std = np.std(Q_windows, axis=1)
        eps_t = np.maximum(Q_std * eps_scale, eps_min)
        
        eps_t_expanded = eps_t[:, np.newaxis]
        fractions = num_windows / (Q_windows + eps_t_expanded)
        
        Rliq_t = np.mean(fractions, axis=1)
        decay_weights = np.exp(-lambda_decay * Rliq_t)
        
        w_t[W - 1:] = decay_weights
        
    w_t = np.clip(w_t, eps, 1.0)
    
    if is_series:
        return pd.Series(w_t, index=close.index, name="amihud_decay_weight")
        
    return w_t


def compute_point_06_override(
    raw_weight: Optional[float] = None,
    df: Optional[pd.DataFrame] = None,
    symbol: str = '',
    engine: Optional[BiasOverrideEngine] = None,
    W: Optional[int] = None,
    lambda_decay: Optional[float] = None,
    *args,
    **kwargs
) -> Union[Dict[str, Any], Any]:
    """
    Adapter for KRONOS V1-ALT BiasOverrideEngine.
    Accepts both:
    1. df, W=24, lambda_decay=2.0 (returns full Series)
    2. raw_weight=1.0, df=df, symbol=symbol, engine=engine (returns scalar float weight)
    
    ACCESS PATTERN NOTE:
    Uses the Hybrid Pragmatic Standard for config access:
    - Direct subscripting cfg["key"] is preferred for internal paths as keys are guaranteed by the loader.
    - Low-level helpers called standalone use _DEFAULT_CONFIG references for isolated safety.
    """
    if len(args) > 0 and isinstance(args[0], pd.DataFrame):
        df_in = args[0]
    elif df is not None:
        df_in = df
    elif isinstance(raw_weight, pd.DataFrame):
        df_in = raw_weight
    else:
        df_in = None

    r_w = raw_weight if not isinstance(raw_weight, pd.DataFrame) else 1.0
    if r_w is None:
        r_w = 1.0

    cfg = _load_point_06_config(engine)
    diagnostics = {"status": "applied", "config_used": dict(cfg)}
    
    w_val = W if W is not None else int(cfg["W"])
    lambda_val = lambda_decay if lambda_decay is not None else float(cfg["lambda_decay"])
    eps_scale_val = float(cfg["eps_scale"])
    eps_min_val = float(cfg["eps_min"])
    eps = float(cfg["epsilon"])

    try:
        if df_in is None:
            fallback_res = float(r_w)
            if engine is not None:
                return engine.apply_override(point_id="06", raw_value=float(r_w), override_value=fallback_res, df=df_in, symbol=symbol, diagnostics=diagnostics)
            return {"override": fallback_res, "diagnostics": diagnostics}
            
        req_cols = ["close", "open", "quote_asset_volume"]
        actual_vol = "quote_asset_volume" if "quote_asset_volume" in df_in.columns else ("volume" if "volume" in df_in.columns else None)
        
        if "close" not in df_in.columns or "open" not in df_in.columns or actual_vol is None:
            raise ValueError("Missing required OHLCV columns.")
            
        decay_series = compute_continuous_amihud_decay(
            close=df_in["close"],
            open_price=df_in["open"],
            quote_volume=df_in[actual_vol],
            W=w_val,
            lambda_decay=lambda_val,
            eps_scale=eps_scale_val,
            eps_min=eps_min_val,
            eps=eps
        )
        
        is_scalar_style = raw_weight is not None and not isinstance(raw_weight, pd.DataFrame)
        
        if is_scalar_style:
            new_val = float(decay_series.iloc[-1]) if len(decay_series) > 0 else float(r_w)
            if engine is not None:
                final = engine.apply_override(
                    point_id="06",
                    raw_value=float(r_w),
                    override_value=new_val,
                    df=df_in,
                    symbol=symbol,
                    diagnostics=diagnostics
                )
                return float(final)
            return {"override": new_val, "diagnostics": diagnostics}
            
        if engine is not None:
            # Replaces raw weight tracking with full series last-element override behavior
            final = engine.apply_override(
                point_id="06",
                raw_value=float(r_w),
                override_value=float(decay_series.iloc[-1]) if len(decay_series) > 0 else float(r_w),
                df=df_in,
                symbol=symbol,
                diagnostics=diagnostics
            )
            return pd.Series(np.full(len(df_in), final, dtype=float), index=df_in.index, name="amihud_decay_weight")
            
        return {"override": decay_series, "diagnostics": diagnostics}
        
    except Exception as e:
        _logger.error(f"[POINT_06] Continuous Amihud Decay failed for {symbol}: {e}")
        fallback_res = float(r_w)
        if engine is not None:
            return engine.apply_override(
                point_id="06",
                raw_value=fallback_res,
                override_value=fallback_res,
                df=df_in,
                symbol=symbol,
                error=str(e)
            )
        return {"override": fallback_res, "diagnostics": {"status": "failed", "error": str(e)}}