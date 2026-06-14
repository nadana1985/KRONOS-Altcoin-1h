"""
Point 24: Linear Order Flow Imbalance Persistence - Fractionally Differenced Order Flow Imbalance (FDOFI)
(Vectorized Implementation)
"""

from __future__ import annotations

import logging
from typing import Union, Optional, Any, Dict

import numpy as np
import pandas as pd

from kronos.quant_spec.bias_override_engine import BiasOverrideEngine
from kronos.quant_spec.override_config_cache import get_cached_point_config_with_engine_fallback

_logger = logging.getLogger("kronos.bias_override.point_24")

_DEFAULT_CONFIG = {
    "d": 0.45,
    "W_expansion": 50,
    "ofi_col": "trade_weighted_ofi",
    "epsilon": 1e-12
}


def _load_point_24_config(engine: Optional[BiasOverrideEngine] = None) -> Dict[str, Any]:
    cfg = get_cached_point_config_with_engine_fallback("point_24", engine)
    merged = dict(_DEFAULT_CONFIG)
    if cfg:
        merged.update(cfg)
    return merged


def compute_fractionally_differenced_ofi(
    ofi_series: Union[pd.Series, np.ndarray],
    d: float = _DEFAULT_CONFIG["d"],
    W_expansion: int = _DEFAULT_CONFIG["W_expansion"]
) -> pd.Series:
    """
    Computes Fractionally Differenced Order Flow Imbalance (FDOFI) natively via matrix multiplication.
    """
    is_series = isinstance(ofi_series, pd.Series)
    index = ofi_series.index if is_series else None
    
    OFI = np.asarray(ofi_series, dtype=float)
    N = len(OFI)
    
    if N == 0:
        return pd.Series(dtype=float, index=index, name="fractional_ofi")
        
    w = np.zeros(W_expansion, dtype=float)
    w[0] = 1.0
    for k in range(1, W_expansion):
        w[k] = w[k - 1] * (k - 1.0 - d) / k
        
    safe_mean = np.mean(OFI) if N > 0 else 0.0
    pad_OFI = np.pad(OFI, (W_expansion - 1, 0), mode='constant', constant_values=safe_mean)
    windows = np.lib.stride_tricks.sliding_window_view(pad_OFI, window_shape=W_expansion)
    w_reversed = w[::-1]
    
    FDOFI_t = np.dot(windows, w_reversed)
    FDOFI_t = np.nan_to_num(FDOFI_t, nan=0.0, posinf=0.0, neginf=0.0)
    
    return pd.Series(FDOFI_t, index=index, name="fractional_ofi")


def compute_point_24_override(
    raw_value: Optional[Union[pd.DataFrame, float]] = None,
    df: Optional[pd.DataFrame] = None,
    symbol: str = '',
    engine: Optional[BiasOverrideEngine] = None,
    ofi_col: Optional[str] = None,
    d: Optional[float] = None,
    W_expansion: Optional[int] = None,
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

    cfg = _load_point_24_config(engine)
    diagnostics = {"status": "applied", "config_used": dict(cfg)}

    col_name = ofi_col if ofi_col is not None else cfg["ofi_col"]
    d_val = d if d is not None else float(cfg["d"])
    w_exp = W_expansion if W_expansion is not None else int(cfg["W_expansion"])

    try:
        if df_in is None:
            fallback_res = float(raw_val)
            if engine is not None:
                final = engine.apply_override(point_id="24", raw_value=float(raw_val), override_value=fallback_res, df=df_in, symbol=symbol, diagnostics=diagnostics)
                return {
                    "d": d_val,
                    "fdoi_latest": final,
                    "override": fallback_res,
                    "diagnostics": diagnostics
                }
            return {
                "d": d_val,
                "fdoi_latest": fallback_res,
                "override": fallback_res,
                "diagnostics": diagnostics
            }

        col_to_use = col_name if col_name in df_in.columns else "trade_weighted_ofi"
        if col_to_use not in df_in.columns:
            col_to_use = "ofi" if "ofi" in df_in.columns else col_to_use
            
        if col_to_use not in df_in.columns:
            from kronos.quant_spec.overrides.point_13 import compute_trade_intensity_weighted_imbalance
            if "volume" in df_in.columns and "taker_buy_base_asset_volume" in df_in.columns and "number_of_trades" in df_in.columns:
                ofi_series = compute_trade_intensity_weighted_imbalance(
                    df_in["volume"], df_in["taker_buy_base_asset_volume"], df_in["number_of_trades"]
                )
            else:
                raise ValueError(f"Missing required OFI target column '{col_name}' or prerequisites for Point 24.")
        else:
            ofi_series = df_in[col_to_use]
            
        result = compute_fractionally_differenced_ofi(
            ofi_series=ofi_series,
            d=d_val,
            W_expansion=w_exp
        )
        
        fdoi_latest = float(result.iloc[-1]) if len(result) > 0 else float(raw_val)
        
        if engine is not None:
            final = engine.apply_override(
                point_id="24",
                raw_value=float(raw_val),
                override_value=fdoi_latest,
                df=df_in,
                symbol=symbol,
                diagnostics=diagnostics
            )
            if isinstance(raw_value, (pd.Series, np.ndarray)):
                return pd.Series(np.full(len(df_in), final, dtype=float), index=df_in.index, name="fractional_ofi")
            return {
                "d": d_val,
                "fdoi_latest": final,
                "override": pd.Series(np.full(len(df_in), final, dtype=float), index=df_in.index, name="fractional_ofi"),
                "diagnostics": diagnostics
            }
            
        return {
            "d": d_val,
            "fdoi_latest": fdoi_latest,
            "override": result,
            "diagnostics": diagnostics
        }
    except Exception as e:
        _logger.error(f"[POINT_24] Fractionally Differenced OFI calculation failed for {symbol}: {e}")
        fallback_res = pd.Series(0.0, index=df_in.index, name="fractional_ofi") if df_in is not None else np.array([])
        if engine is not None:
            final = engine.apply_override(
                point_id="24",
                raw_value=float(raw_val),
                override_value=0.0,
                df=df_in,
                symbol=symbol,
                error=str(e)
            )
            return {
                "d": d_val,
                "fdoi_latest": final,
                "override": fallback_res,
                "diagnostics": {"status": "failed", "error": str(e)}
            }
        return {
            "d": d_val,
            "fdoi_latest": 0.0,
            "override": fallback_res,
            "diagnostics": {"status": "failed", "error": str(e)}
        }