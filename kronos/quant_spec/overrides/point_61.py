"""
KRONOS V5 SOVEREIGN ARCHITECTURE — Bias Override Point 61: "Normal Distribution Assumptions"

Manual description:
  "Assuming altcoin returns follow a symmetric normal distribution leads to severe model underestimations of downside risk."

Quant replacement:
  "Extreme Value Theory (EVT) Generalized Pareto Distribution (GPD). Parameterize distribution tails using GPD parameters."

Realigned to V5 standards:
- JIT Kernel Localization (@numba.njit)
- Causal (t-1) slicing
- Time-series return aligned to df.index
- Upstream drivers (W_t, epsilon_t) replace static configs
"""

from __future__ import annotations

import logging
from typing import Any, Dict, Optional

import numpy as np
import pandas as pd
from numba import njit

from kronos.quant_spec.bias_override_engine import BiasOverrideEngine

logger = logging.getLogger("kronos.bias_override.point_61")


@njit(cache=True)
def _causal_evt_gpd_kernel(
    close_arr: np.ndarray,
    threshold_quantile: float,
    window: int,
    baseline_vol: float
) -> np.ndarray:
    """
    JIT-optimized, causal rolling EVT GPD tail risk estimator.
    Causality barrier: Computes using [t-window : t] which only includes data up to t-1.
    """
    n = len(close_arr)
    out = np.full(n, baseline_vol, dtype=np.float64)
    
    if n < window + 1:
        return out
        
    for t in range(window + 1, n):
        # Causality barrier: slice ends at t, meaning last element is at t-1
        slice_t = close_arr[t - window : t]
        
        # Calculate returns
        rets = np.zeros(window - 1, dtype=np.float64)
        for i in range(1, window):
            if slice_t[i-1] != 0:
                rets[i-1] = (slice_t[i] - slice_t[i-1]) / slice_t[i-1]
            else:
                rets[i-1] = 0.0
                
        # Extreme Value Theory Focuses on the downside (negative returns)
        neg_rets = -rets
        
        # Calculate threshold using quantile
        sorted_rets = np.sort(neg_rets)
        idx = int(threshold_quantile * len(sorted_rets))
        if idx >= len(sorted_rets):
            idx = len(sorted_rets) - 1
        threshold = sorted_rets[idx]
        
        # Extract exceedances
        exceedances_count = 0
        for r in neg_rets:
            if r > threshold:
                exceedances_count += 1
                
        if exceedances_count < 2:
            out[t] = out[t-1]
            continue
            
        exceed_arr = np.zeros(exceedances_count, dtype=np.float64)
        ex_idx = 0
        for r in neg_rets:
            if r > threshold:
                exceed_arr[ex_idx] = r - threshold
                ex_idx += 1
                
        # Simplified moment-based GPD scale proxy for tail volatility
        mean_ex = np.mean(exceed_arr)
        var_ex = np.var(exceed_arr)
        
        if mean_ex == 0 or var_ex == 0:
            out[t] = out[t-1]
            continue
            
        # Tail vol estimate from GPD moments proxy
        tail_vol = np.sqrt(var_ex + mean_ex**2)
        if np.isnan(tail_vol) or tail_vol <= 0:
            out[t] = out[t-1]
        else:
            out[t] = tail_vol
            
    return out


def compute_point_61_override(
    raw_vol: pd.Series,
    df: pd.DataFrame,
    symbol: str,
    W_t: float = 0.95,      # Dynamic threshold quantile driver
    epsilon_t: int = 100,   # Dynamic window driver
    engine: Optional[BiasOverrideEngine] = None,
    **kwargs,
) -> pd.Series:
    """
    EVT/GPD Tail Risk Adjustment.
    
    Parameters
    ----------
    raw_vol : pd.Series
        The base volatility estimate.
    df : pd.DataFrame
        Must contain 'close'.
    symbol : str
        Asset symbol.
    W_t : float
        Threshold quantile driver (e.g., 0.95). Replaces static threshold_quantile config.
    epsilon_t : int
        Window driver (e.g., 100). Replaces static min_data_density config.
    engine : BiasOverrideEngine, optional
        For logging purposes.
        
    Returns
    -------
    pd.Series
        Tail risk volatility series strictly aligned to df.index.
    """
    
    if "close" not in df.columns:
        logger.warning(f"[POINT_61] Missing 'close' in df for {symbol}. Returning fallback.")
        return raw_vol if isinstance(raw_vol, pd.Series) else pd.Series(0.02, index=df.index)
        
    # Transport boundary: Handle input to numpy array safely
    c = pd.to_numeric(df["close"], errors="coerce").ffill().values
    
    # Structural Boundary: explicit warm-up fallback value
    baseline_fallback = 0.02
    
    # Execute localized JIT kernel with causal boundaries
    tail_vol_arr = _causal_evt_gpd_kernel(
        close_arr=c,
        threshold_quantile=W_t,
        window=epsilon_t,
        baseline_vol=baseline_fallback
    )
    
    # Transport boundary: Output strictly aligned to DataFrame index
    tail_vol_series = pd.Series(tail_vol_arr, index=df.index)
    
    logger.info(f"[POINT_61] Completed EVT/GPD override for {symbol} | W_t={W_t}, epsilon_t={epsilon_t}")
    return tail_vol_series


if __name__ == "__main__":
    print("=== Point 61 V5 EVT GPD Smoke ===")
    n = 200
    rng = np.random.default_rng(61)
    rets = rng.normal(0.0005, 0.006, n)
    rets[100:120] = rng.normal(-0.05, 0.03, 20)
    c = 100 * np.exp(np.cumsum(rets))
    
    idx = pd.date_range("2020-01-01", periods=n)
    df = pd.DataFrame({"close": c}, index=idx)
    raw_vol = pd.Series(0.01, index=idx)
    
    final_series = compute_point_61_override(raw_vol, df, "TEST61", W_t=0.95, epsilon_t=50)
    print("Tail Results:")
    print(final_series.tail(20))
