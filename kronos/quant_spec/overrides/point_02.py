"""
Point 02: Rigid Feature Window Bias - Dynamic Volatility-Scaled Lookback Adaptation
(Vectorized & Scalar Hardened Implementation)
"""

from __future__ import annotations

import logging
from typing import Union, Optional, Any, Dict

import numpy as np
import pandas as pd
from kronos.quant_spec.bias_override_engine import BiasOverrideEngine
from kronos.quant_spec.override_config_cache import get_cached_point_config_with_engine_fallback
from kronos.quant_spec.overrides.utils import compute_volatility_scaled_window

_logger = logging.getLogger("kronos.bias_override.point_02")

_DEFAULT_CONFIG = {
    "gamma": 0.5,
    "vol_short_window": 20,
    "vol_reference_window": 100,
    "vol_reference_method": "median",
    "min_lookback": 20,
    "max_lookback": 500,
    "min_data_density": 30,
    "fallback_multiplier": 1.0,
    "slot15_history_base": 100,
    "vpin_base": 100,
    "ofi_base": 50,
    
    # Vectorized / Dynamic lookback defaults
    "vectorized_base_window": 168,
    "vectorized_short_window": 24,
    "vectorized_long_window": 168,
    "vectorized_min_window": 24,
    "vectorized_max_window": 336,
    "epsilon": 1e-12
}


def _load_point_02_config(engine: Optional[BiasOverrideEngine] = None) -> Dict[str, Any]:
    cfg = get_cached_point_config_with_engine_fallback("point_02", engine)
    merged = dict(_DEFAULT_CONFIG)
    if cfg:
        merged.update(cfg)
    return merged


def _compute_relative_volatility(df: pd.DataFrame, cfg: Dict[str, Any]) -> float:
    ref_window = cfg.get("vol_reference_window", _DEFAULT_CONFIG["vol_reference_window"])
    if df is None or len(df) < ref_window:
        return 1.0
    try:
        close = pd.to_numeric(df["close"], errors="coerce")
        eps = float(cfg.get("epsilon", _DEFAULT_CONFIG["epsilon"]))
        ret = np.log((close / close.shift(1).clip(lower=eps)).clip(lower=eps)).dropna()
        short_vol = ret.tail(cfg.get("vol_short_window", _DEFAULT_CONFIG["vol_short_window"])).std()
        ref_vol = ret.tail(ref_window).std()
        
        if not np.isfinite(short_vol) or not np.isfinite(ref_vol) or ref_vol <= 0:
            return 1.0
        return float(short_vol / ref_vol)
    except Exception as e:
        _logger.debug(f"[POINT_02] Rel vol error: {e}")
        return 1.0


def get_volatility_scaled_window(base_window: int, df: pd.DataFrame, symbol: str, engine: Optional[BiasOverrideEngine] = None, **kwargs) -> int:
    cfg = _load_point_02_config(engine)
    rel_vol = _compute_relative_volatility(df, cfg)
    return int(compute_volatility_scaled_window(
        base_window, 
        rel_vol, 
        cfg["gamma"], 
        cfg["min_lookback"], 
        cfg["max_lookback"]
    ))


def get_slot15_history_lookback(df: pd.DataFrame, symbol: str, engine: Optional[BiasOverrideEngine] = None, **kwargs) -> int:
    cfg = _load_point_02_config(engine)
    return get_volatility_scaled_window(cfg["slot15_history_base"], df, symbol, engine, **kwargs)


def get_vpin_lookback(df: pd.DataFrame, symbol: str, engine: Optional[BiasOverrideEngine] = None, **kwargs) -> int:
    cfg = _load_point_02_config(engine)
    return get_volatility_scaled_window(cfg["vpin_base"], df, symbol, engine, **kwargs)


def get_ofi_lookback(df: pd.DataFrame, symbol: str, engine: Optional[BiasOverrideEngine] = None, **kwargs) -> int:
    cfg = _load_point_02_config(engine)
    return get_volatility_scaled_window(cfg["ofi_base"], df, symbol, engine, **kwargs)


def compute_dynamic_lookback_windows(
    close: Union[pd.Series, np.ndarray],
    W_base: int,
    gamma: float,
    short_window: int,
    long_window: int,
    W_min: int,
    W_max: int,
    eps: float = _DEFAULT_CONFIG["epsilon"]
) -> Union[pd.Series, np.ndarray]:
    is_series = isinstance(close, pd.Series)
    s = pd.Series(close) if not is_series else close
    
    s_float = s.astype(float)
    rets = np.log((s_float / s_float.shift(1).clip(lower=eps)).clip(lower=eps))
    
    sigma_short = rets.rolling(window=short_window, min_periods=2).std().shift(1)
    sigma_long = rets.rolling(window=long_window, min_periods=2).std().shift(1)
    
    sigma_long_safe = sigma_long.replace(0.0, np.nan)
    sigma_rel = (sigma_short / sigma_long_safe).fillna(1.0)
    sigma_rel = sigma_rel.replace([np.inf, -np.inf], 1.0)
    
    W_t_raw = np.round(W_base * (1.0 + sigma_rel) ** (-gamma))
    W_t = W_t_raw.clip(lower=W_min, upper=W_max).fillna(W_base).astype(int)
    
    if is_series:
        return pd.Series(W_t, index=s.index, name="dynamic_window")
    return W_t.to_numpy()


def compute_point_02_override(
    raw_value: Optional[Union[pd.DataFrame, float, np.ndarray]] = None,
    df: Optional[pd.DataFrame] = None,
    symbol: str = '',
    engine: Optional[BiasOverrideEngine] = None,
    **kwargs
) -> Union[Dict[str, Any], Any]:
    """
    Standardized entrypoint routing to Dynamic Volatility-Scaled Lookback calculations.
    
    ACCESS PATTERN NOTE:
    Uses the Hybrid Pragmatic Standard for config access:
    - Direct subscripting cfg["key"] is preferred for internal paths as keys are guaranteed by the loader.
    - Low-level helpers called standalone use _DEFAULT_CONFIG references for isolated safety.
    """
    if isinstance(raw_value, pd.DataFrame):
        df_in = raw_value
        is_vectorized_call = True
        W_base = int(kwargs.get("base_window", _DEFAULT_CONFIG["vectorized_base_window"]))
    else:
        df_in = df
        is_vectorized_call = isinstance(raw_value, (pd.Series, np.ndarray))
        W_base = int(raw_value) if raw_value is not None else int(kwargs.get("base_window", _DEFAULT_CONFIG["slot15_history_base"]))
        
    cfg = _load_point_02_config(engine)
    diagnostics = {"status": "applied", "config_used": dict(cfg)}

    try:
        if is_vectorized_call:
            if df_in is None:
                raise ValueError("DataFrame required for vectorized lookback adaptation.")
            if "close" not in df_in.columns:
                raise ValueError("DataFrame must contain a 'close' column.")
            
            g = float(kwargs.get("gamma", cfg["gamma"]))
            new_val = compute_dynamic_lookback_windows(
                close=df_in["close"],
                W_base=W_base,
                gamma=g,
                short_window=int(kwargs.get("short_window", cfg["vectorized_short_window"])),
                long_window=int(kwargs.get("long_window", cfg["vectorized_long_window"])),
                W_min=int(kwargs.get("W_min", cfg["vectorized_min_window"])),
                W_max=int(kwargs.get("W_max", cfg["vectorized_max_window"])),
                eps=float(cfg["epsilon"])
            )
            
            if engine is not None:
                final = engine.apply_override(
                    point_id="02",
                    raw_value=float(W_base),
                    override_value=new_val.iloc[-1] if hasattr(new_val, "iloc") else W_base,
                    df=df_in,
                    symbol=symbol,
                    diagnostics=diagnostics
                )
                return pd.Series(np.full(len(df_in), final, dtype=int), index=df_in.index, name="dynamic_window")
                
            return {"override": new_val, "diagnostics": diagnostics}
        else:
            # Scalar / single lookback mode
            if df_in is None:
                raise ValueError("DataFrame required for volatility lookup.")
            
            override_val = float(get_volatility_scaled_window(W_base, df_in, symbol, engine))
            if engine is not None:
                return float(engine.apply_override(
                    point_id="02",
                    raw_value=float(W_base),
                    override_value=override_val,
                    df=df_in,
                    symbol=symbol,
                    diagnostics=diagnostics
                ))
            return override_val

    except Exception as e:
        _logger.error(f"[POINT_02] Override failed: {e}")
        fallback_val = W_base
        if engine is not None:
            return engine.apply_override(
                point_id="02",
                raw_value=float(W_base),
                override_value=float(fallback_val),
                df=df_in,
                symbol=symbol,
                error=str(e)
            )
        return {"override": fallback_val, "diagnostics": {"status": "failed", "error": str(e)}}