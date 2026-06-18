"""
KRONOS V5 SOVEREIGN ARCHITECTURE — Bias Override Point 85: "Bayesian Model Averaging (BMA) Ensemble"

Realigned to V5 standards:
- Parameter-free dynamic array extraction defining W_t (historical likelihood evaluation limits) and epsilon_t (posterior absorbing-state stabilizer).
- JIT Kernel Localization (@numba.njit) natively mapping localized Gaussian likelihood formulations recursively against continuous sequential matrices.
- Causal boundary strictly evaluating error bounds and likelihood weights terminating explicitly at t-1 mathematically guaranteeing zero lookahead into step t mapping.
- Returns explicit structural mapping matrices directly bound to df.index cleanly identifying model iteration subsets natively.
"""

from __future__ import annotations

import logging
import math
from typing import Any, Union, Optional, List

import numpy as np
import pandas as pd
from numba import njit
from kronos.quant_spec.override_config_cache import get_cached_point_config_with_engine_fallback

logger = logging.getLogger("kronos.bias_override.point_85")


@njit(cache=True)
def _bma_kernel(
    preds_arr: np.ndarray,
    actuals_arr: np.ndarray,
    W_t_arr: np.ndarray,
    eps_arr: np.ndarray
) -> np.ndarray:
    """
    JIT-optimized recursive Bayesian update solver.
    Extracts rolling multidimensional target prediction matrices and maps exact localized 
    Gaussian likelihood distributions natively avoiding SciPy overhead directly.
    """
    n, p = preds_arr.shape
    out_weights = np.zeros((n, p), dtype=np.float64)
    
    # Step 1: Base State Initialization
    priors = np.zeros(p, dtype=np.float64)
    for j in range(p):
        priors[j] = 1.0 / p
        out_weights[0, j] = priors[j]
        
    for t in range(1, n):
        lookback = int(W_t_arr[t])
        
        # epsilon_t dynamically prevents weights from collapsing to 0.0 natively
        # Re-injects prior model weight distributions safety stabilizing minimums continually
        eps = eps_arr[t]
        
        # Structural sequence bounds validation
        if t <= lookback + 1 or lookback < 2:
            for j in range(p):
                out_weights[t, j] = priors[j]
            continue
            
        # Step 2: Extract Safety Bounds (Absorbing State Prevention)
        prior_sum = 0.0
        for j in range(p):
            priors[j] += eps
            prior_sum += priors[j]
            
        for j in range(p):
            priors[j] /= prior_sum
            
        # Step 3: Empirical Gaussian Likelihood Extraction Map
        likelihoods = np.zeros(p, dtype=np.float64)
        
        for j in range(p):
            # CAUSALITY BARRIER: Historical error distribution isolated strictly before iteration event
            err_mean = 0.0
            for i in range(t - 1 - lookback, t - 1):
                err_mean += (preds_arr[i, j] - actuals_arr[i])
            err_mean /= float(lookback)
            
            err_var = 0.0
            for i in range(t - 1 - lookback, t - 1):
                diff = (preds_arr[i, j] - actuals_arr[i]) - err_mean
                err_var += diff * diff
            err_var /= float(lookback - 1.0)
            
            # Singularity stabilization threshold mapping
            if err_var < 1e-12:
                err_var = kwargs.get('err_var', cfg.get('err_var', 1e-12))
                
            # Operational Observation exactly bounded at t-1
            err_t_minus_1 = preds_arr[t - 1, j] - actuals_arr[t - 1]
            
            # Localized Gaussian Configuration mapping natively mathematically
            l_val = math.exp(-(err_t_minus_1 * err_t_minus_1) / (2.0 * err_var)) / math.sqrt(2.0 * math.pi * err_var)
            likelihoods[j] = l_val
            
        # Step 4: Recursive Posterior Update Formula
        # Posterior_i = (Likelihood_i * Prior_i) / sum(Likelihood_j * Prior_j)
        post_sum = 0.0
        for j in range(p):
            post_val = likelihoods[j] * priors[j]
            out_weights[t, j] = post_val
            post_sum += post_val
            
        # Step 5: Iteration Finalization and Output Tracing
        if post_sum < 1e-12:
            # Contingency boundary
            for j in range(p):
                out_weights[t, j] = priors[j]
        else:
            for j in range(p):
                out_weights[t, j] /= post_sum
                
        # Inject standard posterior back into structural boundaries for next state sequence `t+1`
        for j in range(p):
            priors[j] = out_weights[t, j]
            
    return out_weights


def compute_point_85_override(
    df: pd.DataFrame,
    W_t: np.ndarray,
    epsilon_t: np.ndarray,
    symbol: str = '',
    **kwargs: Any
) -> pd.DataFrame:
    engine = kwargs.get("engine")
    cfg = get_cached_point_config_with_engine_fallback("point_85", engine)
    
    model_pred_cols = kwargs.get("model_pred_cols", None)
    target_col = kwargs.get("target_col", "close")

    _W = np.asarray(W_t)
    w_arr = np.full(len(df), float(_W.item() if _W.ndim == 0 else _W[-1])) if _W.ndim == 0 or len(_W) == 1 else _W.astype(np.float64)

    _eps = np.asarray(epsilon_t)
    eps_arr = np.full(len(df), float(_eps.item() if _eps.ndim == 0 else _eps[-1])) if _eps.ndim == 0 or len(_eps) == 1 else _eps.astype(np.float64)

    if df.empty or target_col not in df.columns:
        return pd.DataFrame()
        
    if model_pred_cols is None:
        model_pred_cols = [c for c in df.columns if c != target_col and pd.api.types.is_numeric_dtype(df[c])]
        
    if not model_pred_cols:
        return pd.DataFrame()
        
    n = len(df)
    
    if len(w_arr) != n:
        w_arr = np.full(n, w_arr[0] if len(w_arr) > 0 else cfg.get("default_lookback", 50), dtype=np.float64)
    if len(eps_arr) != n:
        eps_arr = np.full(n, eps_arr[0] if len(eps_arr) > 0 else cfg.get("default_epsilon", 0.001), dtype=np.float64)

    try:
        preds_arr = pd.to_numeric(df[model_pred_cols].stack(), errors="coerce").unstack().fillna(0.0).values
        actuals_arr = pd.to_numeric(df[target_col], errors="coerce").fillna(0.0).values
        
        preds_arr = np.ascontiguousarray(preds_arr, dtype=np.float64)
        actuals_arr = np.ascontiguousarray(actuals_arr, dtype=np.float64)
        W_t_arr = np.ascontiguousarray(w_arr, dtype=np.float64)
        eps_arr = np.ascontiguousarray(eps_arr, dtype=np.float64)
        
        posterior_weights_arr = _bma_kernel(
            preds_arr=preds_arr,
            actuals_arr=actuals_arr,
            W_t_arr=W_t_arr,
            eps_arr=eps_arr
        )
        
        weight_cols = [f"{col}_bma_weight" for col in model_pred_cols]
        result_df = pd.DataFrame(posterior_weights_arr, index=df.index, columns=weight_cols)

        diagnostics = {"status": "applied"}
        diagnostics.update({
            "W_t_tail": float(w_arr[-1]) if len(w_arr) > 0 else None,
            "epsilon_t_tail": float(eps_arr[-1]) if len(eps_arr) > 0 else None,
            "input_target": f"BMA_{len(model_pred_cols)}_models",
            "config_snapshot": dict(cfg)
        })

        if engine is not None:
            engine_res = engine.apply_override(
                point_id="85",
                raw_value=pd.Series(df[target_col], index=df.index, name="raw_value"),
                override_value=result_df,
                df=df,
                symbol=symbol,
                diagnostics=diagnostics
            )
            return pd.DataFrame(engine_res, index=df.index, columns=weight_cols)
            
        return result_df

    except Exception as e:
        logger.error(f"[POINT_85] Override failed: {e}")
        weight_cols = [f"{col}_bma_weight" for col in model_pred_cols]
        fallback_res = pd.DataFrame(1.0 / len(model_pred_cols), index=df.index, columns=weight_cols)
        if engine is not None:
            engine.apply_override(
                point_id="85",
                raw_value=pd.Series(df[target_col], index=df.index, name="raw_value"),
                override_value=fallback_res,
                df=df,
                symbol=symbol,
                error=str(e)
            )
        return fallback_res


if __name__ == "__main__":
    print("=== Point 85 V5 Bayesian Model Averaging Smoke Test ===")
    
    np.random.seed(85)
    n = kwargs.get('n', cfg.get('n', 1000))
    
    # Valid Actual Trajectory Execution Sequence
    actual = np.random.normal(0, 0.01, n)
    
    # Sub-Model 1: Highly Accurate Baseline tracking natively across all vectors early
    # But collapses structurally heavily losing predictive validity at T=600 natively.
    model_1 = np.copy(actual)
    model_1[:600] += np.random.normal(0, 0.002, 600)
    model_1[600:] += np.random.normal(0, 0.02, 400) # Structural failure (High noise)
    
    # Sub-Model 2: Mediocre early trajectory performance but retains tracking perfectly
    # Outperforms Sub-Model 1 flawlessly specifically only post T=600.
    model_2 = np.copy(actual)
    model_2 += np.random.normal(0, 0.008, n) # Consistent steady moderate noise
    
    df = pd.DataFrame({
        "actual_target": actual,
        "Model_1": model_1,
        "Model_2": model_2
    }, index=pd.date_range("2021-01-01", periods=n))
    
    # Execute Adapter Mapping native scale inversion parameters evaluating explicitly independent logic
    # W_t = 50 Trailing standard rolling probability likelihood bounding variance limit
    # epsilon_t = 0.001 prior weighting minimums preventing structural zero absorption collapse
    bma_results = compute_point_85_override(
        df=df, W_t=50, epsilon_t=0.001, 
        model_pred_cols=["Model_1", "Model_2"], target_col="actual_target", symbol="SYNTH_BMA_TEST"
    )
    
    # Evaluate early allocation tracking bounds mapping Model 1 absolute dominance
    early_m1_weight = bma_results[kwargs.get('Model_1_bma_weight_col', cfg.get('Model_1_bma_weight_col', 'Model_1_bma_weight'))].iloc[400:500].mean()
    early_m2_weight = bma_results[kwargs.get('Model_2_bma_weight_col', cfg.get('Model_2_bma_weight_col', 'Model_2_bma_weight'))].iloc[400:500].mean()
    
    # Evaluate post-regime adjustment bounds mapping Model 2 absolute rescue shift natively
    late_m1_weight = bma_results[kwargs.get('Model_1_bma_weight_col', cfg.get('Model_1_bma_weight_col', 'Model_1_bma_weight'))].iloc[800:900].mean()
    late_m2_weight = bma_results[kwargs.get('Model_2_bma_weight_col', cfg.get('Model_2_bma_weight_col', 'Model_2_bma_weight'))].iloc[800:900].mean()
    
    print("\n--- Pre-Regime Distribution Target Density (Model 1 Dominance) ---")
    print(f"Model 1 (Accurate) Base Posterior Weight Limit: {early_m1_weight:.4f}")
    print(f"Model 2 (Mediocre) Base Posterior Weight Limit: {early_m2_weight:.4f}")
    
    print("\n--- Post-Regime Bayesian Shift Transition (Model 2 Ascendance) ---")
    print(f"Model 1 (Collapsing) Adjusted Posterior Weight Limit: {late_m1_weight:.4f}")
    print(f"Model 2 (Steady) Adjusted Posterior Weight Limit: {late_m2_weight:.4f}")
    
    # Verify strict structural survival tracking metrics seamlessly flipping allocations completely
    survival_shift_success = (early_m1_weight > 0.8) and (late_m2_weight > 0.8)
    
    print(f"\nOperational Check: Did BMA recursively isolate failing distributions to shield ensemble survival dynamically? {survival_shift_success}")
