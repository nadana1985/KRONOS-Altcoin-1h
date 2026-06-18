"""
Point 19: Static Wick Prominence Scaling - Rolling Non-Parametric Beta-CDF Mapping
(Vectorized Implementation)

[SCIPY-BOUNDARY] — betainc (scipy.special) is the regularised incomplete beta function.
Manual Numba implementation via Lentz continued-fraction would require ~150 lines and
replicates 40+ years of scipy numerical hardening. Formal exemption granted.
The orchestrator is Sovereign-compliant (ascontiguousarray upcasters). Only betainc
is intentionally preserved as a SciPy call.
"""

from __future__ import annotations

import logging
from typing import Union, Optional, Any, Dict

import numpy as np
import pandas as pd
from scipy.special import betainc

from kronos.quant_spec.bias_override_engine import BiasOverrideEngine
from kronos.quant_spec.override_config_cache import get_cached_point_config_with_engine_fallback

_logger = logging.getLogger("kronos.bias_override.point_19")





def compute_beta_cdf_wick_exhaustion(
    open_price: Union[pd.Series, np.ndarray],
    high: Union[pd.Series, np.ndarray],
    low: Union[pd.Series, np.ndarray],
    close: Union[pd.Series, np.ndarray],
    W: int = None,
    eps: float = None
) -> pd.Series:
    """
    Computes a dynamically adaptive Wick Prominence probability score natively.
    """
    is_series = isinstance(close, pd.Series)
    index = close.index if is_series else None
    
    O = np.asarray(open_price, dtype=float)
    H = np.asarray(high, dtype=float)
    L = np.asarray(low, dtype=float)
    C = np.asarray(close, dtype=float)
    
    N = len(C)
    
    if N == 0:
        return pd.Series(dtype=float, index=index, name="beta_wick_exhaustion")
        
    upper_wick = H - np.maximum(O, C)
    lower_wick = np.minimum(O, C) - L
    total_wick = upper_wick + lower_wick
    total_range = H - L
    
    wick_ratio = total_wick / (total_range + eps)
    wick_ratio = np.clip(wick_ratio, eps, 1.0 - eps)
    
    safe_mean = np.mean(wick_ratio) if N > 0 else 0.5
    pad_ratio = np.pad(wick_ratio, (W - 1, 0), mode='constant', constant_values=safe_mean)
    
    windows = np.lib.stride_tricks.sliding_window_view(pad_ratio, window_shape=W)
    
    mu_raw = np.mean(windows, axis=1)
    v_raw = np.var(windows, axis=1, ddof=1)
    
    mu_t = np.empty_like(mu_raw)
    v_t = np.empty_like(v_raw)
    
    mu_t[0] = 0.5
    v_t[0] = 1.0 / 12.0
    
    mu_t[1:] = mu_raw[:-1]
    v_t[1:] = v_raw[:-1]
    
    mu_safe = np.clip(mu_t, 1e-4, 1.0 - 1e-4)
    v_limit = mu_safe * (1.0 - mu_safe)
    v_safe = np.clip(v_t, 1e-8, v_limit - 1e-8)
    
    temp = (v_limit / v_safe) - 1.0
    temp = np.maximum(temp, 1e-6)
    
    alpha_t = mu_safe * temp
    beta_t = (1.0 - mu_safe) * temp
    
    alpha_t = np.maximum(alpha_t, 1e-6)
    beta_t = np.maximum(beta_t, 1e-6)
    
    wick_exh_t = betainc(alpha_t, beta_t, wick_ratio)
    wick_exh_t = np.nan_to_num(wick_exh_t, nan=0.5, posinf=1.0, neginf=0.0)
    wick_exh_t = np.clip(wick_exh_t, 0.0, 1.0)
    
    return pd.Series(wick_exh_t, index=index, name="beta_wick_exhaustion")


def compute_point_19_override(
    df: pd.DataFrame,
    W_t: np.ndarray,
    epsilon_t: np.ndarray,
    symbol: str = '',
    **kwargs: Any
) -> pd.Series:
    """
    V5 Static Wick Prominence Scaling - Rolling Non-Parametric Beta-CDF Mapping
    """
    engine = kwargs.get("engine")
    cfg = get_cached_point_config_with_engine_fallback("point_19", engine)
    
    if df is None or df.empty:
        return pd.Series(name="beta_wick_exhaustion", dtype=np.float64)
        
    _W = np.asarray(W_t)
    w_arr = np.ascontiguousarray(np.full(len(df), float(_W.item() if _W.ndim == 0 else _W[-1])) if _W.ndim == 0 or len(_W) == 1 else _W.astype(np.float64), dtype=np.float64)

    _eps = np.asarray(epsilon_t)
    eps_arr = np.ascontiguousarray(np.full(len(df), float(_eps.item() if _eps.ndim == 0 else _eps[-1])) if _eps.ndim == 0 or len(_eps) == 1 else _eps.astype(np.float64), dtype=np.float64)

    diagnostics = {"status": "applied"}
    diagnostics.update({
        "W_t_tail": float(w_arr[-1]) if len(w_arr) > 0 else None,
        "epsilon_t_tail": float(eps_arr[-1]) if len(eps_arr) > 0 else None,
        "input_target": kwargs.get("target_column", "open_high_low_close"),
        "config_snapshot": dict(cfg)
    })

    n = len(df)
    if len(w_arr) != n or len(eps_arr) != n:
        raise ValueError(f"[POINT_19] Shape mismatch: df({n}), W_t({len(w_arr)}), epsilon_t({len(eps_arr)})")

    w_val   = int(w_arr[-1]) if n > 0 else int(cfg.get("W", 50))
    eps_val = float(eps_arr[-1]) if n > 0 else float(cfg.get("epsilon", 1e-10))

    try:
        req_cols = ["open", "high", "low", "close"]
        missing = [c for c in req_cols if c not in df.columns]
        
        if missing:
            raise ValueError(f"Missing required columns for Point 19: {missing}")
            
        result = compute_beta_cdf_wick_exhaustion(
            open_price=df[kwargs.get('open_col', cfg.get('open_col', 'open'))],
            high=df[kwargs.get('high_col', cfg.get('high_col', 'high'))],
            low=df[kwargs.get('low_col', cfg.get('low_col', 'low'))],
            close=df[kwargs.get('close_col', cfg.get('close_col', 'close'))],
            W=w_val,
            eps=eps_val
        )
        
        if engine is not None:
            engine_res = engine.apply_override(
                point_id="19",
                raw_value=pd.Series(0.5, index=df.index, name="override_value"),
                override_value=result,
                df=df,
                symbol=symbol,
                diagnostics=diagnostics
            )
            return pd.Series(engine_res, index=df.index, name="beta_wick_exhaustion")
            
        return result
    except Exception as e:
        _logger.error(f"[POINT_19] Beta CDF Wick Exhaustion failed for {symbol}: {e}")
        fallback_res = pd.Series(0.5, index=df.index, name="beta_wick_exhaustion")
        if engine is not None:
            engine.apply_override(
                point_id="19",
                raw_value=pd.Series(0.5, index=df.index, name="override_value"),
                override_value=fallback_res,
                df=df,
                symbol=symbol,
                error=str(e)
            )
        return fallback_res