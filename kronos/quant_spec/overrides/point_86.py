"""
KRONOS V5 SOVEREIGN ARCHITECTURE — Bias Override Point 86: "Max-Relevance Min-Redundancy (mRMR) Feature Selection Engine"

Realigned to V5 standards:
- Parameter-free dynamic evaluation targeting trailing MI bounds explicitly via W_t (lookback) and epsilon_t (redundancy penalty scalar).
- JIT Kernel Localization (@numba.njit) natively estimating 2D joint distribution histograms and executing greedy algorithmic sets natively bypassing SciPy/Sklearn.
- Causal (t-1) subset iteration explicitly shielding prediction boundaries natively guaranteeing strictly historical MI metrics.
- Rank matrices mapped uniformly evaluating explicit feature subset priorities correctly against df.index.
"""

from __future__ import annotations

import logging
import math
from typing import Any, Union, Optional, List

import numpy as np
import pandas as pd
from numba import njit
from kronos.quant_spec.override_config_cache import get_cached_point_config_with_engine_fallback

logger = logging.getLogger("kronos.bias_override.point_86")


@njit(cache=True)
def _calc_mi(X: np.ndarray, Y: np.ndarray, lookback: int) -> float:
    """
    JIT-optimized instantaneous Mutual Information (MI) histogram approximation scalar.
    Extrapolates joint and marginal distributions recursively to estimate Shannon continuous variables naturally.
    """
    min_x = X[0]
    max_x = X[0]
    min_y = Y[0]
    max_y = Y[0]
    
    # Boundary tracking mapping iterations safely
    for i in range(1, lookback):
        if X[i] < min_x: min_x = X[i]
        if X[i] > max_x: max_x = X[i]
        if Y[i] < min_y: min_y = Y[i]
        if Y[i] > max_y: max_y = Y[i]
        
    range_x = max_x - min_x
    range_y = max_y - min_y
    
    # Zero-variance Singularity safeguard natively returning 0 MI bounds
    if range_x < 1e-12 or range_y < 1e-12:
        return 0.0
        
    # Scale bin distribution dynamically scaling histogram resolution safely
    K = int(max(5.0, math.sqrt(lookback)))
    
    joint = np.zeros((K, K), dtype=np.float64)
    marg_x = np.zeros(K, dtype=np.float64)
    marg_y = np.zeros(K, dtype=np.float64)
    
    for i in range(lookback):
        idx_x = int((X[i] - min_x) / range_x * K)
        if idx_x == K: idx_x = K - 1
        
        idx_y = int((Y[i] - min_y) / range_y * K)
        if idx_y == K: idx_y = K - 1
        
        joint[idx_x, idx_y] += 1.0
        marg_x[idx_x] += 1.0
        marg_y[idx_y] += 1.0
        
    # Iterate Shannon Equations natively tracking joint probabilities safely
    mi = 0.0
    for i in range(K):
        for j in range(K):
            if joint[i, j] > 0.0:
                p_xy = joint[i, j] / lookback
                p_x = marg_x[i] / lookback
                p_y = marg_y[j] / lookback
                
                # MI = P(x,y) * ln(P(x,y) / (P(x)*P(y)))
                mi += p_xy * math.log(p_xy / (p_x * p_y))
                
    return mi


@njit(cache=True)
def _mrmr_kernel(
    X_arr: np.ndarray,
    Y_arr: np.ndarray,
    W_t_arr: np.ndarray,
    eps_arr: np.ndarray
) -> np.ndarray:
    """
    JIT-optimized Max-Relevance Min-Redundancy Greedy Solver recursively selecting
    non-redundant maximum correlation vector mappings sequentially.
    """
    n, p = X_arr.shape
    out_rank = np.zeros((n, p), dtype=np.float64)
    
    for t in range(n):
        lookback = int(W_t_arr[t])
        
        # Redundancy stabilization scalar (Trade-off Parameter)
        eps = eps_arr[t]
        
        if lookback < 10 or t < lookback:
            continue
            
        # CAUSALITY BARRIER: Extrapolate strictly historical variables exclusively up to t-1
        slice_x = X_arr[t - lookback : t]
        slice_y = Y_arr[t - lookback : t]
        
        # Iteration 1: Global Relevance Target Estimation
        rel = np.zeros(p, dtype=np.float64)
        for j in range(p):
            x_j = np.zeros(lookback, dtype=np.float64)
            for i in range(lookback):
                x_j[i] = slice_x[i, j]
            x_j = np.ascontiguousarray(x_j, dtype=np.float64)
            slice_y = np.ascontiguousarray(slice_y, dtype=np.float64)
            rel[j] = _calc_mi(x_j, slice_y, lookback)
            
        # Iteration 2: Greedy Selection Tracking Metrics
        selected = np.zeros(p, dtype=np.bool_)
        order = np.zeros(p, dtype=np.int32)
        
        for step in range(p):
            if step == 0:
                # Initialization: Target absolute maximum pure Relevance
                best_score = -1e9
                best_idx = -1
                for j in range(p):
                    if rel[j] > best_score:
                        best_score = rel[j]
                        best_idx = j
                
                selected[best_idx] = True
                order[step] = best_idx
                
                # Extract Rank Target (Rank 1 mapped to P limit explicitly)
                out_rank[t, best_idx] = float(p - step)
            else:
                # Target Greedy Iteration: Maximize (Relevance - eps * Redundancy)
                best_score = -1e9
                best_idx = -1
                
                for j in range(p):
                    if not selected[j]:
                        x_j = np.zeros(lookback, dtype=np.float64)
                        for i in range(lookback):
                            x_j[i] = slice_x[i, j]
                            
                        # Extract pairwise internal feature Redundancy penalty subset natively
                        red_sum = 0.0
                        for k in range(step):
                            s_idx = order[k]
                            x_s = np.zeros(lookback, dtype=np.float64)
                            for i in range(lookback):
                                x_s[i] = slice_x[i, s_idx]
                            
                            x_j = np.ascontiguousarray(x_j, dtype=np.float64)
                            x_s = np.ascontiguousarray(x_s, dtype=np.float64)
                            red_sum += _calc_mi(x_j, x_s, lookback)
                            
                        red = red_sum / float(step)
                        
                        # Objective Target Metric mapping directly targeting explicit bounds
                        mrmr_obj = rel[j] - eps * red
                        
                        if mrmr_obj > best_score:
                            best_score = mrmr_obj
                            best_idx = j
                            
                selected[best_idx] = True
                order[step] = best_idx
                out_rank[t, best_idx] = float(p - step)
                
    return out_rank


def compute_point_86_override(
    df: pd.DataFrame,
    W_t: np.ndarray,
    epsilon_t: np.ndarray,
    symbol: str = '',
    **kwargs: Any
) -> pd.DataFrame:
    engine = kwargs.get("engine")
    cfg = get_cached_point_config_with_engine_fallback("point_86", engine)
    
    feature_cols = kwargs.get("feature_cols", None)
    target_col = kwargs.get("target_col", "close")

    _W = np.asarray(W_t)
    w_arr = np.full(len(df), float(_W.item() if _W.ndim == 0 else _W[-1])) if _W.ndim == 0 or len(_W) == 1 else _W.astype(np.float64)

    _eps = np.asarray(epsilon_t)
    eps_arr = np.full(len(df), float(_eps.item() if _eps.ndim == 0 else _eps[-1])) if _eps.ndim == 0 or len(_eps) == 1 else _eps.astype(np.float64)

    if df.empty or target_col not in df.columns:
        return pd.DataFrame()
        
    if feature_cols is None:
        feature_cols = [c for c in df.columns if c != target_col and pd.api.types.is_numeric_dtype(df[c])]
        
    if not feature_cols:
        return pd.DataFrame()
        
    n = len(df)
    
    if len(w_arr) != n:
        w_arr = np.full(n, w_arr[0] if len(w_arr) > 0 else cfg.get("default_lookback", 200), dtype=np.float64)
    if len(eps_arr) != n:
        eps_arr = np.full(n, eps_arr[0] if len(eps_arr) > 0 else cfg.get("default_epsilon", 1.0), dtype=np.float64)

    try:
        X_arr = pd.to_numeric(df[feature_cols].stack(), errors="coerce").unstack().fillna(0.0).values
        Y_arr = pd.to_numeric(df[target_col], errors="coerce").fillna(0.0).values
        
        X_arr = np.ascontiguousarray(X_arr, dtype=np.float64)
        Y_arr = np.ascontiguousarray(Y_arr, dtype=np.float64)
        W_t_arr = np.ascontiguousarray(w_arr, dtype=np.float64)
        eps_arr = np.ascontiguousarray(eps_arr, dtype=np.float64)
        
        mrmr_rank_arr = _mrmr_kernel(
            X_arr=X_arr,
            Y_arr=Y_arr,
            W_t_arr=W_t_arr,
            eps_arr=eps_arr
        )
        
        rank_cols = [f"{col}_mrmr_score" for col in feature_cols]
        result_df = pd.DataFrame(mrmr_rank_arr, index=df.index, columns=rank_cols)

        diagnostics = {"status": "applied"}
        diagnostics.update({
            "W_t_tail": float(w_arr[-1]) if len(w_arr) > 0 else None,
            "epsilon_t_tail": float(eps_arr[-1]) if len(eps_arr) > 0 else None,
            "input_target": target_col,
            "config_snapshot": dict(cfg)
        })

        if engine is not None:
            engine_res = engine.apply_override(
                point_id="86",
                raw_value=pd.Series(df[target_col], index=df.index, name="raw_value"),
                override_value=result_df,
                df=df,
                symbol=symbol,
                diagnostics=diagnostics
            )
            return pd.DataFrame(engine_res, index=df.index, columns=rank_cols)
            
        return result_df

    except Exception as e:
        logger.error(f"[POINT_86] Override failed: {e}")
        rank_cols = [f"{col}_mrmr_score" for col in feature_cols]
        fallback_res = pd.DataFrame(0.0, index=df.index, columns=rank_cols)
        if engine is not None:
            engine.apply_override(
                point_id="86",
                raw_value=pd.Series(df[target_col], index=df.index, name="raw_value"),
                override_value=fallback_res,
                df=df,
                symbol=symbol,
                error=str(e)
            )
        return fallback_res


if __name__ == "__main__":
    print("=== Point 86 V5 mRMR Feature Selection Rank Smoke Test ===")
    
    np.random.seed(86)
    n = kwargs.get('n', cfg.get('n', 500))
    
    # Target
    target_returns = np.random.normal(0, 0.01, n)
    
    # Feature 1: Highly relevant to target tracking cleanly mapped directly natively
    feature_1 = target_returns + np.random.normal(0, 0.005, n)
    
    # Feature 2: Highly Redundant mapping tracking identically purely mirroring Feature 1 natively
    feature_2 = feature_1 + np.random.normal(0, 0.001, n)
    
    # Feature 3: Moderate Relevance mapped completely orthogonally targeting structure sequentially bypassing redundancy
    feature_3 = target_returns * 0.5 + np.random.normal(0, 0.01, n)
    
    df = pd.DataFrame({
        "target": target_returns,
        "Feature_HighlyRelevant": feature_1,
        "Feature_HighlyRedundant": feature_2,
        "Feature_ModerateIndependent": feature_3
    }, index=pd.date_range("2021-01-01", periods=n))
    
    # Execute Adapter Mapping Target Iteration Explicit Parameters
    # W_t = 200 Trailing distribution bounds explicitly checking probabilities natively
    # epsilon_t = 1.0 (Direct absolute Redundancy tracking scalar explicitly punishing correlated sequences equally)
    rank_results = compute_point_86_override(
        df=df, W_t=200, epsilon_t=1.0, 
        feature_cols=["Feature_HighlyRelevant", "Feature_HighlyRedundant", "Feature_ModerateIndependent"], 
        target_col="target", symbol="SYNTH_MRMR_TEST"
    )
    
    # Evaluate Terminal Rank Selection Metric explicitly (Highest Score == Selected First / Rank 1)
    f1_score = rank_results[kwargs.get('Feature_HighlyRelevant_mrmr_score_col', cfg.get('Feature_HighlyRelevant_mrmr_score_col', 'Feature_HighlyRelevant_mrmr_score'))].iloc[-1]
    f2_score = rank_results[kwargs.get('Feature_HighlyRedundant_mrmr_score_col', cfg.get('Feature_HighlyRedundant_mrmr_score_col', 'Feature_HighlyRedundant_mrmr_score'))].iloc[-1]
    f3_score = rank_results[kwargs.get('Feature_ModerateIndependent_mrmr_score_col', cfg.get('Feature_ModerateIndependent_mrmr_score_col', 'Feature_ModerateIndependent_mrmr_score'))].iloc[-1]
    
    print("\n--- Terminal Greedy Sequence Bounds Selection Ranking (Highest is First) ---")
    print(f"Feature 1 (Highly Relevant): Score Rank {f1_score:.1f}")
    print(f"Feature 2 (Highly Redundant): Score Rank {f2_score:.1f}")
    print(f"Feature 3 (Moderate Independent): Score Rank {f3_score:.1f}")
    
    # Validate Structural Algorithm Mapping
    # Standard metrics without Redundancy would evaluate Rank: F1 -> F2 -> F3.
    # mRMR explicitly severely penalizes F2 forcing Rank: F1 -> F3 -> F2.
    mrmr_success = (f1_score == 3.0) and (f3_score == 2.0) and (f2_score == 1.0)
    
    print(f"\nOperational Check: Did mRMR natively penalize identical tracking sequences forcing structural diversification? {mrmr_success}")
