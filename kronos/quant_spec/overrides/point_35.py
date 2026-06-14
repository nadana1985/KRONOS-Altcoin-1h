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

_DEFAULT_CONFIG = {
    "fallback_purge_ratio": 0.15,
    "epsilon": 1e-12
}


def _load_point_35_config(engine: Optional[BiasOverrideEngine] = None) -> Dict[str, Any]:
    cfg = get_cached_point_config_with_engine_fallback("point_35", engine)
    merged = dict(_DEFAULT_CONFIG)
    if cfg:
        merged.update(cfg)
    return merged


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
    raw_train_size: Optional[Union[pd.DataFrame, int]] = None,
    event_index: Optional[int] = None,
    horizon: Optional[int] = None,
    df: Optional[pd.DataFrame] = None,
    symbol: str = '',
    engine: Optional[BiasOverrideEngine] = None,
    *args,
    **kwargs
) -> Union[int, Dict[str, Any], Any]:
    """
    Adapter for KRONOS V1-ALT BiasOverrideEngine.
    
    ACCESS PATTERN NOTE:
    Uses the Hybrid Pragmatic Standard for config access:
    - Direct subscripting cfg["key"] is preferred for internal paths as keys are guaranteed by the loader.
    - Low-level helpers called standalone use _DEFAULT_CONFIG references for isolated safety.
    """
    if isinstance(raw_train_size, pd.DataFrame):
        df_in = raw_train_size
        raw_val = max(10, len(df_in) // 3)
    else:
        df_in = df
        raw_val = raw_train_size if raw_train_size is not None else max(10, len(df_in) // 3)

    cfg = _load_point_35_config(engine)
    diagnostics = {"status": "applied", "config_used": dict(cfg)}

    try:
        purge_ratio = float(cfg["fallback_purge_ratio"])
        override_val = int(int(raw_val) * (1.0 - purge_ratio))
        
        if engine is not None:
            return engine.apply_override(
                point_id="35",
                raw_value=int(raw_val),
                override_value=override_val,
                df=df_in,
                symbol=symbol,
                diagnostics=diagnostics
            )
        return override_val
    except Exception as e:
        _logger.debug(f"[POINT_35] Error: {e}")
        return int(raw_val)