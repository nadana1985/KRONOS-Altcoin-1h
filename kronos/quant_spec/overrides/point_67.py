"""
KRONOS V5 SOVEREIGN ARCHITECTURE — Bias Override Point 67: "White's HC0 Standard Error Estimator"

Realigned to V5 standards:
- Parameter-free dynamic drivers (W_t, epsilon_t arrays)
- JIT Kernel Localization (@numba.njit) for OLS and HC0 Sandwich Covariance
- Causal (t-1) slicing strictly observed
- Time-series return aligned to df.index
"""

from __future__ import annotations

import logging
import math
from typing import Any, Optional, Union

import numpy as np
import pandas as pd
from numba import njit
from kronos.quant_spec.override_config_cache import get_cached_point_config_with_engine_fallback

logger = logging.getLogger("kronos.bias_override.point_67")


@njit(cache=True)
def _causal_white_hc0_kernel(
    y_arr: np.ndarray,
    X_arr: np.ndarray,
    W_t_arr: np.ndarray,
    eps_arr: np.ndarray
) -> np.ndarray:
    """
    JIT-optimized causal rolling HC0 Sandwich Standard Error Estimator.
    X_arr shape: (N, P). Col 0 is the primary regressor.
    """
    n, p = X_arr.shape
    out = np.zeros(n, dtype=np.float64)
    
    for t in range(n):
        lookback = int(W_t_arr[t])
        epsilon_t = eps_arr[t]
        
        # Structural Boundary: warm-up period zeroes
        if lookback <= p or t < lookback:
            out[t] = 0.0
            continue
            
        # Causality barrier: historical slice strictly up to t-1
        Y_slice = y_arr[t - lookback : t]
        X_slice = X_arr[t - lookback : t]
        
        # 1. Compute X'X
        XtX = np.zeros((p, p), dtype=np.float64)
        for i in range(lookback):
            for j in range(p):
                for k in range(p):
                    XtX[j, k] += X_slice[i, j] * X_slice[i, k]
                    
        # 2. Ridge Matrix Stabilization (epsilon_t as the floor)
        # Guarantees invertibility of multi-collinear pathways
        for j in range(p):
            XtX[j, j] += epsilon_t
            
        # 3. Invert (X'X)
        # (Numba safely executes np.linalg.inv on 2D arrays; guaranteed by ridge)
        XtX_inv = np.linalg.inv(XtX)
        
        # 4. Compute X'Y
        XtY = np.zeros(p, dtype=np.float64)
        for i in range(lookback):
            for j in range(p):
                XtY[j] += X_slice[i, j] * Y_slice[i]
                
        # 5. OLS Beta = (X'X)^-1 X'Y
        beta = np.zeros(p, dtype=np.float64)
        for j in range(p):
            for k in range(p):
                beta[j] += XtX_inv[j, k] * XtY[k]
                
        # 6. Extract Residuals (e)
        e = np.zeros(lookback, dtype=np.float64)
        for i in range(lookback):
            pred = 0.0
            for j in range(p):
                pred += X_slice[i, j] * beta[j]
            e[i] = Y_slice[i] - pred
            
        # 7. Construct S = X' * diag(e^2) * X (Meat of the Sandwich)
        S = np.zeros((p, p), dtype=np.float64)
        for i in range(lookback):
            e2 = e[i] * e[i]
            for j in range(p):
                for k in range(p):
                    S[j, k] += e2 * X_slice[i, j] * X_slice[i, k]
                    
        # 8. Compute HC0 Covariance Matrix = (X'X)^-1 * S * (X'X)^-1
        temp = np.zeros((p, p), dtype=np.float64)
        for j in range(p):
            for k in range(p):
                for m in range(p):
                    temp[j, k] += XtX_inv[j, m] * S[m, k]
                    
        hc0_cov = np.zeros((p, p), dtype=np.float64)
        for j in range(p):
            for k in range(p):
                for m in range(p):
                    hc0_cov[j, k] += temp[j, m] * XtX_inv[m, k]
                    
        # 9. Extract Standard Error of the primary coefficient (index 0)
        var_coef = hc0_cov[0, 0]
        if var_coef > 0:
            out[t] = math.sqrt(var_coef)
        else:
            out[t] = 0.0
            
    return out


def compute_point_67_override(
    df: pd.DataFrame,
    W_t: np.ndarray,
    epsilon_t: np.ndarray,
    symbol: str = '',
    **kwargs: Any
) -> pd.Series:
    engine = kwargs.get("engine")
    cfg = get_cached_point_config_with_engine_fallback("point_67", engine)
    
    benchmark_df = kwargs.get("benchmark_df", None)

    _W = np.asarray(W_t)
    w_arr = np.full(len(df), float(_W.item() if _W.ndim == 0 else _W[-1])) if _W.ndim == 0 or len(_W) == 1 else _W.astype(np.float64)

    _eps = np.asarray(epsilon_t)
    eps_arr = np.full(len(df), float(_eps.item() if _eps.ndim == 0 else _eps[-1])) if _eps.ndim == 0 or len(_eps) == 1 else _eps.astype(np.float64)

    if df.empty or "close" not in df.columns:
        return pd.Series(name="heteroskedastic_se", dtype=np.float64)
        
    n = len(df)
    
    if len(w_arr) != n:
        w_arr = np.full(n, w_arr[0] if len(w_arr) > 0 else cfg.get("default_lookback", 100), dtype=np.float64)
    if len(eps_arr) != n:
        eps_arr = np.full(n, eps_arr[0] if len(eps_arr) > 0 else cfg.get("default_ridge", 1e-5), dtype=np.float64)

    try:
        y_arr = pd.to_numeric(df[kwargs.get('close_col', cfg.get('close_col', 'close'))], errors="coerce").pct_change().fillna(0.0).values
        
        if benchmark_df is not None and not benchmark_df.empty:
            b_col = benchmark_df.columns[0]
            b_arr = pd.to_numeric(benchmark_df[b_col], errors="coerce").pct_change().fillna(0.0).values
        elif "benchmark" in df.columns:
            b_arr = pd.to_numeric(df[kwargs.get('benchmark_col', cfg.get('benchmark_col', 'benchmark'))], errors="coerce").pct_change().fillna(0.0).values
        else:
            logger.warning(f"[POINT_67] No benchmark provided for {symbol}. Using zeros.")
            b_arr = np.zeros(n)
            
        X_arr = np.column_stack((b_arr, np.ones(n, dtype=np.float64)))
        
        y_arr = np.ascontiguousarray(y_arr, dtype=np.float64)
        X_arr = np.ascontiguousarray(X_arr, dtype=np.float64)
        W_t_arr = np.ascontiguousarray(w_arr, dtype=np.float64)
        eps_arr = np.ascontiguousarray(eps_arr, dtype=np.float64)
        
        hc0_se_arr = _causal_white_hc0_kernel(
            y_arr=y_arr,
            X_arr=X_arr,
            W_t_arr=W_t_arr,
            eps_arr=eps_arr
        )
        
        result_series = pd.Series(hc0_se_arr, index=df.index, name="heteroskedastic_se", dtype=np.float64)

        diagnostics = {"status": "applied"}
        diagnostics.update({
            "W_t_tail": float(w_arr[-1]) if len(w_arr) > 0 else None,
            "epsilon_t_tail": float(eps_arr[-1]) if len(eps_arr) > 0 else None,
            "input_target": "close",
            "config_snapshot": dict(cfg)
        })

        if engine is not None:
            engine_res = engine.apply_override(
                point_id="67",
                raw_value=pd.Series(df[kwargs.get('close_col', cfg.get('close_col', 'close'))], index=df.index, name="raw_value"),
                override_value=result_series,
                df=df,
                symbol=symbol,
                diagnostics=diagnostics
            )
            return pd.Series(engine_res, index=df.index, name="heteroskedastic_se", dtype=np.float64)
            
        return result_series

    except Exception as e:
        logger.error(f"[POINT_67] Override failed: {e}")
        fallback_res = pd.Series(0.0, index=df.index, name="heteroskedastic_se", dtype=np.float64)
        if engine is not None:
            engine.apply_override(
                point_id="67",
                raw_value=pd.Series(df[kwargs.get('close_col', cfg.get('close_col', 'close'))], index=df.index, name="raw_value"),
                override_value=fallback_res,
                df=df,
                symbol=symbol,
                error=str(e)
            )
        return fallback_res


if __name__ == "__main__":
    print("=== Point 67 V5 HC0 Standard Error Smoke Test ===")
    
    np.random.seed(67)
    n = kwargs.get('n', cfg.get('n', 300))
    
    # Generate Benchmark Returns
    market_ret = np.random.normal(0.0005, 0.01, n)
    
    # Generate Heteroskedastic Target Returns
    # Volatility scales with time to simulate heteroskedasticity
    vol_scale = np.linspace(0.5, 3.0, n)
    idiosyncratic_noise = np.random.normal(0, 0.01, n) * vol_scale
    
    target_ret = 1.2 * market_ret + idiosyncratic_noise
    
    # Convert to price series
    market_price = 100 * np.exp(np.cumsum(market_ret))
    target_price = 100 * np.exp(np.cumsum(target_ret))
    
    idx_dt = pd.date_range("2023-01-01", periods=n)
    
    df_asset = pd.DataFrame({"close": target_price}, index=idx_dt)
    df_bench = pd.DataFrame({"close": market_price}, index=idx_dt)
    
    # Execute Adapter with multi-collinear stabilization (epsilon_t)
    hc0_se_series = compute_point_67_override(
        df=df_asset,
        W_t=50,
        epsilon_t=1e-5,  # Ridge floor
        benchmark_df=df_bench,
        symbol="HETERO_ASSET"
    )
    
    print("\n--- Tail of HC0 Standard Error Series ---")
    print(hc0_se_series.tail(10))
    
    # Verify that SE exists and tracks successfully without crashing from singular matrices
    valid_count = hc0_se_series[hc0_se_series > 0].count()
    success = valid_count == (n - 50)
    
    print(f"\nOperational Check: Did HC0 kernel compute completely without LinAlg crash? {success}")
