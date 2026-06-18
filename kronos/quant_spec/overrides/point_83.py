"""
KRONOS V5 SOVEREIGN ARCHITECTURE — Bias Override Point 83: "Information-Weighted Loss Training Engine"

Realigned to V5 standards:
- Parameter-free dynamic array extraction natively mapping W_t (historical error window) and epsilon_t (scaling stabilizer floor).
- JIT Kernel Localization (@numba.njit) manipulating probability distribution matrices for instantaneous Shannon entropy extraction natively over residuals.
- Causal barrier strictly bounds all information distribution checks up to iteration t-1 safely protecting target losses.
- Output arrays cleanly bound into structural target series mapped to df.index natively.
"""

from __future__ import annotations

import logging
import math
from typing import Any, Union

import numpy as np
import pandas as pd
from numba import njit
from kronos.quant_spec.override_config_cache import get_cached_point_config_with_engine_fallback

logger = logging.getLogger("kronos.bias_override.point_83")


@njit(cache=True)
def _info_weighted_loss_kernel(
    preds: np.ndarray,
    actuals: np.ndarray,
    W_t_arr: np.ndarray,
    eps_arr: np.ndarray
) -> np.ndarray:
    """
    JIT-optimized custom loss function dynamically extracting Shannon entropy from residual structures.
    Applies inverse-entropy weighting penalty scalars dynamically against standard MSE functions
    natively tracking time-series states sequentially.
    """
    n = len(preds)
    out = np.zeros(n, dtype=np.float64)
    
    # Static extraction of raw structural residuals natively
    err = np.zeros(n, dtype=np.float64)
    for i in range(n):
        err[i] = preds[i] - actuals[i]
        
    for t in range(n):
        lookback = int(W_t_arr[t])
        
        # Denominator scaling stabilization boundary mapping
        eps = eps_arr[t]
        
        if lookback < 5 or t < lookback:
            # Baseline warm-up state standard initialization (1.0 weight)
            out[t] = err[t] * err[t]
            continue
            
        # CAUSALITY BARRIER: Isolate historical error properties strictly up to t-1
        slice_err = err[t - lookback : t]
        
        # Iteration 1: Empirical Structural Bounds Check
        min_err = slice_err[0]
        max_err = slice_err[0]
        for i in range(1, lookback):
            if slice_err[i] < min_err:
                min_err = slice_err[i]
            if slice_err[i] > max_err:
                max_err = slice_err[i]
                
        err_range = max_err - min_err
        
        if err_range < 1e-12:
            # Total error convergence (Zero Structural Entropy)
            H = 0.0
        else:
            # Dynamic bin sizing logic extraction mapping
            K = int(max(5.0, math.sqrt(lookback)))
            counts = np.zeros(K, dtype=np.float64)
            
            for i in range(lookback):
                idx = int((slice_err[i] - min_err) / err_range * K)
                if idx == K:
                    idx = K - 1
                counts[idx] += 1.0
                
            # Iteration 2: Shannon Entropy (H) formulation
            H = 0.0
            for i in range(K):
                if counts[i] > 0.0:
                    p = counts[i] / lookback
                    H -= p * math.log(p)
                    
        # Weight Formula Configuration
        # Highly predictable errors (Low Entropy) generate massive weighting scalars
        # White noise structural errors (High Entropy) dilute weighting scalars
        weight = 1.0 / (H + eps)
        
        # Operational Loss Target Mapping
        out[t] = weight * (err[t] * err[t])
        
    return out


def compute_point_83_override(
    df: pd.DataFrame,
    W_t: np.ndarray,
    epsilon_t: np.ndarray,
    symbol: str = '',
    **kwargs: Any
) -> pd.Series:
    engine = kwargs.get("engine")
    cfg = get_cached_point_config_with_engine_fallback("point_83", engine)
    
    pred_col = kwargs.get("pred_col", "prediction")
    actual_col = kwargs.get("actual_col", "actual")

    _W = np.asarray(W_t)
    w_arr = np.full(len(df), float(_W.item() if _W.ndim == 0 else _W[-1])) if _W.ndim == 0 or len(_W) == 1 else _W.astype(np.float64)

    _eps = np.asarray(epsilon_t)
    eps_arr = np.full(len(df), float(_eps.item() if _eps.ndim == 0 else _eps[-1])) if _eps.ndim == 0 or len(_eps) == 1 else _eps.astype(np.float64)

    if df.empty or pred_col not in df.columns or actual_col not in df.columns:
        return pd.Series(name="info_weighted_loss", dtype=np.float64)
        
    n = len(df)
    
    if len(w_arr) != n:
        w_arr = np.full(n, w_arr[0] if len(w_arr) > 0 else cfg.get("default_lookback", 100), dtype=np.float64)
    if len(eps_arr) != n:
        eps_arr = np.full(n, eps_arr[0] if len(eps_arr) > 0 else cfg.get("default_epsilon", 0.5), dtype=np.float64)

    try:
        preds_arr = pd.to_numeric(df[pred_col], errors="coerce").fillna(0.0).values
        actuals_arr = pd.to_numeric(df[actual_col], errors="coerce").fillna(0.0).values
        
        preds_arr = np.ascontiguousarray(preds_arr, dtype=np.float64)
        actuals_arr = np.ascontiguousarray(actuals_arr, dtype=np.float64)
        W_t_arr = np.ascontiguousarray(w_arr, dtype=np.float64)
        eps_arr = np.ascontiguousarray(eps_arr, dtype=np.float64)
        
        loss_matrix_arr = _info_weighted_loss_kernel(
            preds=preds_arr,
            actuals=actuals_arr,
            W_t_arr=W_t_arr,
            eps_arr=eps_arr
        )
        
        result_series = pd.Series(loss_matrix_arr, index=df.index, name="info_weighted_loss", dtype=np.float64)

        diagnostics = {"status": "applied"}
        diagnostics.update({
            "W_t_tail": float(w_arr[-1]) if len(w_arr) > 0 else None,
            "epsilon_t_tail": float(eps_arr[-1]) if len(eps_arr) > 0 else None,
            "input_target": f"{pred_col}_vs_{actual_col}",
            "config_snapshot": dict(cfg)
        })

        if engine is not None:
            engine_res = engine.apply_override(
                point_id="83",
                raw_value=pd.Series(df[pred_col], index=df.index, name="raw_value"),
                override_value=result_series,
                df=df,
                symbol=symbol,
                diagnostics=diagnostics
            )
            return pd.Series(engine_res, index=df.index, name="info_weighted_loss", dtype=np.float64)
            
        return result_series

    except Exception as e:
        logger.error(f"[POINT_83] Override failed: {e}")
        fallback_res = pd.Series(0.0, index=df.index, name="info_weighted_loss", dtype=np.float64)
        if engine is not None:
            engine.apply_override(
                point_id="83",
                raw_value=pd.Series(df[pred_col], index=df.index, name="raw_value"),
                override_value=fallback_res,
                df=df,
                symbol=symbol,
                error=str(e)
            )
        return fallback_res


if __name__ == "__main__":
    print("=== Point 83 V5 Information-Weighted Loss Smoke Test ===")
    
    np.random.seed(83)
    n = kwargs.get('n', cfg.get('n', 1000))
    
    # Simulate valid actual asset behaviors tracking randomly securely
    actuals = np.random.normal(0, 0.01, n)
    
    # Model Predictions Configuration State Mapping
    # 1. First 500 bars: Model errors track purely random white noise accurately
    # 2. Final 500 bars: Model suffers structural bias producing non-stationary constant regime error
    
    preds = np.copy(actuals)
    
    # In the white noise section, we introduce random standard error (~0.005)
    preds[:500] += np.random.normal(0, 0.005, 500)
    
    # In the structural bias section, we introduce identical magnitude error but strictly predictable bias (~0.005 constant)
    preds[500:] += 0.005
    
    df = pd.DataFrame({
        "actual": actuals,
        "prediction": preds
    }, index=pd.date_range("2021-01-01", periods=n))
    
    # Compare Traditional Mean-Squared Error Base Metrics explicitly natively
    mse_white_noise = ((preds[400:490] - actuals[400:490])**2).mean()
    mse_structural_bias = ((preds[900:990] - actuals[900:990])**2).mean()
    
    print("\n--- Standard Mean Squared Error (MSE) Control Comparison ---")
    print(f"White Noise Error MSE (Target Random): {mse_white_noise:.6f}")
    print(f"Structural Bias Error MSE (Consistent): {mse_structural_bias:.6f}")
    print(f"Traditional Loss Difference Penalty Mapping: {mse_structural_bias / mse_white_noise:.2f}x multiplier")
    
    # Execute Adapter Mapping native loss configurations targeting variables
    # W_t = 100 rolling target bounds analyzing structural entropy error configurations
    # epsilon_t = 0.5 singularity scalar protection threshold native arrays
    info_loss_results = compute_point_83_override(
        df=df, W_t=100, epsilon_t=0.5, 
        pred_col="prediction", actual_col="actual", symbol="SYNTH_LOSS_TEST"
    )
    
    info_white_noise = info_loss_results.iloc[400:490].mean()
    info_structural_bias = info_loss_results.iloc[900:990].mean()
    
    print("\n--- KRONOS V5 Information-Weighted Loss Extraction ---")
    print(f"White Noise Error Evaluated Mapping: {info_white_noise:.6f}")
    print(f"Structural Bias Error Evaluated Mapping: {info_structural_bias:.6f}")
    print(f"Information Loss Exponential Penalty Mapping: {info_structural_bias / info_white_noise:.2f}x multiplier")
    
    # Evaluation Constraints
    # Ensure standard MSE is largely identical natively regardless of tracking entropy structures
    # Ensure Information Loss massively penalizes strictly structural predictable errors explicitly exponentially harder
    success = (info_structural_bias / info_white_noise) > (mse_structural_bias / mse_white_noise) * 2.5
    
    print(f"\nOperational Check: Did Information Entropy Loss exponentially penalize non-stationary valid bias mapping securely? {success}")
