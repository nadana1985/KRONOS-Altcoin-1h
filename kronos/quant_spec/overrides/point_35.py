"""
Point 35: Overlapping Label Autocorrelation Smearing - Causal Purged and Embargoed Cross-Validation
(Scikit-Learn Compliant Implementation)
"""

from __future__ import annotations

import logging
from typing import Generator, Iterable, Optional, Tuple, Any, Union, Dict

import numpy as np
import pandas as pd
from sklearn.model_selection import TimeSeriesSplit

from kronos.quant_spec.bias_override_engine import BiasOverrideEngine
from kronos.quant_spec.override_config_cache import get_cached_point_config_with_engine_fallback

_logger = logging.getLogger("kronos.bias_override.point_35")





class PurgedEmbargoedTimeSeriesSplit:
    """
    Scikit-Learn compliant generator natively enforcing strict out-of-sample temporal cross-validation.
    """
    
    def __init__(self, n_splits: int = 5, h: int = 4, v: int = 24):
        self.n_splits = n_splits
        self.h = h
        self.v = v

    def split(
        self, 
        X: Union[pd.DataFrame, np.ndarray], 
        y: Any = None, 
        groups: Any = None
    ) -> Iterable[Tuple[np.ndarray, np.ndarray]]:
        N = len(X)
        tscv = TimeSeriesSplit(n_splits=self.n_splits)
        
        for train_idx, test_idx in tscv.split(X):
            if len(test_idx) == 0:
                continue
                
            test_start = test_idx[0]
            test_end = test_idx[-1]
            
            purge_start = test_start - self.h
            embargo_end = test_end + self.v
            
            train_mask = np.ones_like(train_idx, dtype=bool)
            
            mask_purge = (train_idx >= purge_start) & (train_idx <= test_end)
            mask_embargo = (train_idx > test_end) & (train_idx <= embargo_end)
            
            train_mask = train_mask & ~mask_purge & ~mask_embargo
            safe_train_idx = train_idx[train_mask]
            
            yield safe_train_idx, test_idx

    def get_n_splits(self, X: Any = None, y: Any = None, groups: Any = None) -> int:
        return self.n_splits


def compute_purged_embargoed_mask(
    total_length: int,
    test_start: int,
    test_end: int,
    h: int = 4,
    v: int = 24
) -> np.ndarray:
    """
    Computes a raw boolean mask extracting mathematically pure training bounds explicitly.
    """
    mask = np.ones(total_length, dtype=bool)
    mask[test_start:test_end + 1] = False
    
    purge_start = max(0, test_start - h)
    mask[purge_start:test_start] = False
    
    embargo_end = min(total_length, test_end + v + 1)
    mask[test_end + 1:embargo_end] = False
    
    return mask


def compute_point_35_override(
    df: pd.DataFrame,
    W_t: np.ndarray,
    epsilon_t: np.ndarray,
    symbol: str = '',
    **kwargs: Any
) -> pd.Series:
    """
    V5 Causal Purged and Embargoed CV size adjuster.
    """
    engine = kwargs.get("engine")
    cfg = get_cached_point_config_with_engine_fallback("point_35", engine)
    
    if df is None or not isinstance(df, pd.DataFrame):
        return pd.Series(dtype=np.float64, index=df.index if df is not None else None, name="purged_cv_size")
        
    _W_t_arr = np.asarray(W_t)
        
    _eps_arr = np.asarray(epsilon_t)
        
    diagnostics = {"status": "applied"}
        
    diagnostics.update({
        
        "W_t_tail": float(_W_t_arr[-1]) if len(_W_t_arr.shape) > 0 and len(_W_t_arr) > 0 else float(np.mean(_W_t_arr)) if len(_W_t_arr.shape) > 0 else float(_W_t_arr),
        
        "epsilon_t_tail": float(_eps_arr[-1]) if len(_eps_arr.shape) > 0 and len(_eps_arr) > 0 else float(np.mean(_eps_arr)) if len(_eps_arr.shape) > 0 else float(_eps_arr),
        
        "input_target": kwargs.get("target_column", kwargs.get("history_proxy", kwargs.get("target_cols", "unknown"))),
        
        "config_snapshot": dict(cfg)
        
    })
    
    _W = np.asarray(W_t)
    w_arr = np.full(len(df), float(_W.item() if _W.ndim == 0 else _W[-1])) if _W.ndim == 0 or len(_W) == 1 else _W.astype(np.float64)

    _eps = np.asarray(epsilon_t)
    eps_arr = np.full(len(df), float(_eps.item() if _eps.ndim == 0 else _eps[-1])) if _eps.ndim == 0 or len(_eps) == 1 else _eps.astype(np.float64)
    
    raw_train_size = kwargs.get("raw_train_size")
    if raw_train_size is None:
        raw_val = max(int(cfg.get("min_train_size", 10)), len(df) // int(cfg.get("train_split_divisor", 3)))
    elif isinstance(raw_train_size, (int, float)):
        raw_val = int(raw_train_size)
    else:
        raw_val = int(len(raw_train_size))
        
    purge_ratio = float(cfg.get("fallback_purge_ratio", 0.1))
    
    try:
        # TODO(V5-Core): Compute actual temporal bounds using W_t lengths
        override_val = int(raw_val * (1.0 - purge_ratio))
        override_series = pd.Series(override_val, index=df.index, name="purged_cv_size")
        
        if engine is not None:
            engine_res = engine.apply_override(
                point_id="35",
                raw_value=pd.Series(raw_val, index=df.index, name="override_value"),
                override_value=override_series,
                df=df,
                symbol=symbol,
                diagnostics=diagnostics
            )
            return pd.Series(engine_res, index=df.index, name="purged_cv_size")
            
        return override_series
    except Exception as e:
        logger.error(f"[POINT_35] Override failed: {e}")
        _logger.debug(f"[POINT_35] Error: {e}")
        return pd.Series(raw_val, index=df.index, name="purged_cv_size")