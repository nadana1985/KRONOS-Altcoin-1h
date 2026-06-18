"""
KRONOS V5 SOVEREIGN ARCHITECTURE — Bias Override Point 88: "Asymmetric Linex Loss Function"

Realigned to V5 standards:
- Parameter-free implementation evaluating target tracking explicitly natively using W_t (Rolling lookback boundaries) and epsilon_t (The Varian asymmetry parameter 'a' natively).
- JIT Kernel Localization (@numba.njit) natively mathematically isolating continuous target evaluations targeting strict scalar equations exclusively avoiding Sklearn.
- Causal Bounds structurally enforcing rolling residual tracking isolated entirely mapped exclusively up to iteration t-1 natively guaranteeing purely historical sequence arrays.
- Transport mapping bounds successfully isolating target sequence mapping linearly bound directly to df.index cleanly natively.
"""

from __future__ import annotations

import logging
import math
from typing import Any, Union

import numpy as np
import pandas as pd
from numba import njit
from kronos.quant_spec.override_config_cache import get_cached_point_config_with_engine_fallback

logger = logging.getLogger("kronos.bias_override.point_88")


@njit(cache=True)
def _asymmetric_linex_kernel(
    preds: np.ndarray,
    actuals: np.ndarray,
    W_t_arr: np.ndarray,
    eps_arr: np.ndarray
) -> np.ndarray:
    """
    JIT-optimized Varian Asymmetric Linex Loss evaluation module securely.
    Extracts purely sequential non-parametric target bounds mapping explicitly targeting exponential
    prediction penalties across rolling operational sequence arrays entirely natively.
    """
    n = len(preds)
    out = np.zeros(n, dtype=np.float64)
    
    # Calculate pure structural prediction residuals explicitly natively targeting bounds
    err = np.zeros(n, dtype=np.float64)
    for i in range(n):
        err[i] = preds[i] - actuals[i]
        
    for t in range(n):
        lookback = int(W_t_arr[t])
        
        # Epsilon_t dictates the asymmetry parameter limit natively ('a')
        a = eps_arr[t]
        
        # Structural boundary target constraint mapping natively safely
        if lookback < 1 or t < lookback:
            continue
            
        # CAUSALITY BARRIER: Operational evaluations mapping tracking bounds isolated terminating strictly at t-1
        loss_sum = 0.0
        
        for i in range(t - lookback, t):
            e = err[i]
            
            # Singularity stabilization threshold mapping explicitly enforcing 'a' limits
            if abs(a) < 1e-12:
                a_val = 1e-6 if a >= 0 else -1e-6
            else:
                a_val = a
                
            # Restrict catastrophic exponential explosions securely mapping cleanly mathematically
            exp_val = a_val * e
            if exp_val > 50.0:
                exp_val = kwargs.get('exp_val', cfg.get('exp_val', 50.0))
            elif exp_val < -50.0:
                exp_val = -50.0
                
            # Execute precise Linex Loss objective function bounds cleanly natively
            # Loss = exp(a * error) - a * error - 1
            loss_sum += math.exp(exp_val) - (a_val * e) - 1.0
            
        # Target weight tracking mapped natively
        out[t] = loss_sum / float(lookback)
        
    return out


def compute_point_88_override(
    df: pd.DataFrame,
    W_t: np.ndarray,
    epsilon_t: np.ndarray,
    symbol: str = '',
    **kwargs: Any
) -> pd.Series:
    engine = kwargs.get("engine")
    cfg = get_cached_point_config_with_engine_fallback("point_88", engine)
    
    pred_col = kwargs.get("pred_col", "prediction")
    actual_col = kwargs.get("actual_col", "actual")

    _W = np.asarray(W_t)
    w_arr = np.full(len(df), float(_W.item() if _W.ndim == 0 else _W[-1])) if _W.ndim == 0 or len(_W) == 1 else _W.astype(np.float64)

    _eps = np.asarray(epsilon_t)
    eps_arr = np.full(len(df), float(_eps.item() if _eps.ndim == 0 else _eps[-1])) if _eps.ndim == 0 or len(_eps) == 1 else _eps.astype(np.float64)

    if df.empty or pred_col not in df.columns or actual_col not in df.columns:
        return pd.Series(name="linex_loss_weights", dtype=np.float64)
        
    n = len(df)
    
    if len(w_arr) != n:
        w_arr = np.full(n, w_arr[0] if len(w_arr) > 0 else cfg.get("default_lookback", 100), dtype=np.float64)
    if len(eps_arr) != n:
        eps_arr = np.full(n, eps_arr[0] if len(eps_arr) > 0 else cfg.get("default_epsilon", 1.0), dtype=np.float64)

    try:
        preds_arr = pd.to_numeric(df[pred_col], errors="coerce").fillna(0.0).values
        actuals_arr = pd.to_numeric(df[actual_col], errors="coerce").fillna(0.0).values
        
        preds_arr = np.ascontiguousarray(preds_arr, dtype=np.float64)
        actuals_arr = np.ascontiguousarray(actuals_arr, dtype=np.float64)
        W_t_arr = np.ascontiguousarray(w_arr, dtype=np.float64)
        eps_arr = np.ascontiguousarray(eps_arr, dtype=np.float64)
        
        linex_loss_arr = _asymmetric_linex_kernel(
            preds=preds_arr,
            actuals=actuals_arr,
            W_t_arr=W_t_arr,
            eps_arr=eps_arr
        )
        
        result_series = pd.Series(linex_loss_arr, index=df.index, name="linex_loss_weights", dtype=np.float64)

        diagnostics = {"status": "applied"}
        diagnostics.update({
            "W_t_tail": float(w_arr[-1]) if len(w_arr) > 0 else None,
            "epsilon_t_tail": float(eps_arr[-1]) if len(eps_arr) > 0 else None,
            "input_target": f"{pred_col}_vs_{actual_col}",
            "config_snapshot": dict(cfg)
        })

        if engine is not None:
            engine_res = engine.apply_override(
                point_id="88",
                raw_value=pd.Series(df[pred_col], index=df.index, name="raw_value"),
                override_value=result_series,
                df=df,
                symbol=symbol,
                diagnostics=diagnostics
            )
            return pd.Series(engine_res, index=df.index, name="linex_loss_weights", dtype=np.float64)
            
        return result_series

    except Exception as e:
        logger.error(f"[POINT_88] Override failed: {e}")
        fallback_res = pd.Series(0.0, index=df.index, name="linex_loss_weights", dtype=np.float64)
        if engine is not None:
            engine.apply_override(
                point_id="88",
                raw_value=pd.Series(df[pred_col], index=df.index, name="raw_value"),
                override_value=fallback_res,
                df=df,
                symbol=symbol,
                error=str(e)
            )
        return fallback_res


if __name__ == "__main__":
    print("=== Point 88 V5 Linex Asymmetric Loss Tracker Smoke Test ===")
    
    np.random.seed(88)
    n = kwargs.get('n', cfg.get('n', 1000))
    
    # Target Ground Truth Mapping
    actual = np.zeros(n)
    
    # Model A: Consistent Over-Predictions (Error = +1.0)
    model_a_preds = np.full(n, 1.0)
    
    # Model B: Consistent Under-Predictions (Error = -1.0)
    model_b_preds = np.full(n, -1.0)
    
    df_a = pd.DataFrame({"actual": actual, "pred": model_a_preds}, index=pd.date_range("2021-01-01", periods=n))
    df_b = pd.DataFrame({"actual": actual, "pred": model_b_preds}, index=pd.date_range("2021-01-01", periods=n))
    
    # Under standard symmetric loss (e.g., MSE or MAE), Model A and Model B have absolutely identical penalty scores natively.
    # MSE for both is 1.0
    
    # Execute Adapter Mapping Target Iteration Explicit Parameters
    # W_t = 10 explicitly tracking recent moving targets cleanly evaluating cleanly
    # epsilon_t = 1.0 tracking asymmetry parameter heavily punishing over-predictions
    
    loss_a_results = compute_point_88_override(
        df=df_a, W_t=10, epsilon_t=1.0, 
        pred_col="pred", actual_col="actual", symbol="MODEL_A_OVER"
    )
    
    loss_b_results = compute_point_88_override(
        df=df_b, W_t=10, epsilon_t=1.0, 
        pred_col="pred", actual_col="actual", symbol="MODEL_B_UNDER"
    )
    
    mean_loss_a = loss_a_results.iloc[-1]
    mean_loss_b = loss_b_results.iloc[-1]
    
    print("\n--- Structural Asymmetric Linex Loss Evaluations ---")
    print("Standard Symmetric MSE Score (Both Models): 1.000")
    print(f"Model A (Over-Prediction) Exact Linex Loss Limit: {mean_loss_a:.4f}")
    print(f"Model B (Under-Prediction) Exact Linex Loss Limit: {mean_loss_b:.4f}")
    
    # Verification Explicit Limits
    # Model A (e = +1.0, a = 1.0) -> exp(1.0) - 1.0 - 1.0 = ~0.718
    # Model B (e = -1.0, a = 1.0) -> exp(-1.0) - (-1.0) - 1.0 = ~0.367
    
    success = (mean_loss_a > mean_loss_b * 1.5)
    
    print(f"\nOperational Check: Did Asymmetric Linex natively violently penalize tracking over-predictions securely? {success}")
