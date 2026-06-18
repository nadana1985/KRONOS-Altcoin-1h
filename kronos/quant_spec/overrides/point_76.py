"""
KRONOS V5 SOVEREIGN ARCHITECTURE — Bias Override Point 76: "Mutual Information Feature Weighting Engine"

Realigned to V5 standards:
- Parameter-free dynamic drivers (W_t, epsilon_t arrays)
- JIT Kernel Localization (@numba.njit) for rolling probability histograms and entropy vectors
- Causal (t-1) slicing strictly observed
- Time-series return aligned to df.index
"""

from __future__ import annotations

import logging
import math
from typing import Any, List, Optional, Union

import numpy as np
import pandas as pd
from numba import njit
from kronos.quant_spec.override_config_cache import get_cached_point_config_with_engine_fallback

logger = logging.getLogger("kronos.bias_override.point_76")


@njit(cache=True)
def _causal_mi_kernel(
    X_arr: np.ndarray,
    y_arr: np.ndarray,
    W_t_arr: np.ndarray,
    eps_arr: np.ndarray
) -> np.ndarray:
    """
    JIT-optimized causal rolling Mutual Information kernel.
    Calculates 1D and 2D probability distributions dynamically, extracting Marginal and Joint Entropy vectors
    to score complex, non-linear relationships.
    """
    n, p = X_arr.shape
    out = np.zeros((n, p), dtype=np.float64)
    
    for t in range(n):
        lookback = int(W_t_arr[t])
        
        # epsilon_t dynamically represents the histogram bin sizing (e.g., number of discrete bins 'K')
        K = int(eps_arr[t])
        
        # Structural boundary checks
        if lookback < 5 or t < lookback or K < 2:
            continue
            
        # Causality Barrier: Strictly historical matrix extraction mapped to exactly t-1
        slice_X = X_arr[t - lookback : t]
        slice_y = y_arr[t - lookback : t]
        
        # --- Marginal Entropy of Target: H(Y) ---
        min_y = slice_y[0]
        max_y = slice_y[0]
        for i in range(1, lookback):
            if slice_y[i] < min_y:
                min_y = slice_y[i]
            if slice_y[i] > max_y:
                max_y = slice_y[i]
                
        range_y = max_y - min_y
        
        # Short-circuit zero variance targets
        if range_y <= 1e-12:
            continue
            
        y_bins = np.zeros(lookback, dtype=np.int32)
        count_Y = np.zeros(K, dtype=np.float64)
        
        for i in range(lookback):
            idx_y = int((slice_y[i] - min_y) / range_y * K)
            if idx_y == K:
                idx_y = K - 1
            y_bins[i] = idx_y
            count_Y[idx_y] += 1.0
            
        HY = 0.0
        for b in range(K):
            if count_Y[b] > 0.0:
                p_y = count_Y[b] / lookback
                HY -= p_y * math.log(p_y)
                
        # --- Cross-Evaluation over all Features: H(X) and H(X,Y) ---
        for j in range(p):
            min_x = slice_X[0, j]
            max_x = slice_X[0, j]
            for i in range(1, lookback):
                if slice_X[i, j] < min_x:
                    min_x = slice_X[i, j]
                if slice_X[i, j] > max_x:
                    max_x = slice_X[i, j]
                    
            range_x = max_x - min_x
            
            # Short-circuit zero variance features
            if range_x <= 1e-12:
                out[t, j] = 0.0
                continue
                
            count_X = np.zeros(K, dtype=np.float64)
            count_XY = np.zeros((K, K), dtype=np.float64)
            
            for i in range(lookback):
                idx_x = int((slice_X[i, j] - min_x) / range_x * K)
                if idx_x == K:
                    idx_x = K - 1
                    
                idx_y = y_bins[i]
                
                count_X[idx_x] += 1.0
                count_XY[idx_x, idx_y] += 1.0
                
            HX = 0.0
            for b in range(K):
                if count_X[b] > 0.0:
                    p_x = count_X[b] / lookback
                    HX -= p_x * math.log(p_x)
                    
            HXY = 0.0
            for bx in range(K):
                for by in range(K):
                    if count_XY[bx, by] > 0.0:
                        p_xy = count_XY[bx, by] / lookback
                        HXY -= p_xy * math.log(p_xy)
                        
            # Mutual Information Calculation
            # MI(X, Y) = H(X) + H(Y) - H(X,Y)
            mi = HX + HY - HXY
            
            # Floating point floor precision safeguarding
            if mi < 0.0:
                mi = 0.0
                
            out[t, j] = mi
            
    return out


def compute_point_76_override(
    df: pd.DataFrame,
    W_t: np.ndarray,
    epsilon_t: np.ndarray,
    symbol: str = '',
    **kwargs: Any
) -> pd.DataFrame:
    engine = kwargs.get("engine")
    cfg = get_cached_point_config_with_engine_fallback("point_76", engine)
    
    feature_cols = kwargs.get("feature_cols", None)
    target_col = kwargs.get("target_col", "close")

    _W = np.asarray(W_t)
    w_arr = np.full(len(df), float(_W.item() if _W.ndim == 0 else _W[-1])) if _W.ndim == 0 or len(_W) == 1 else _W.astype(np.float64)

    _eps = np.asarray(epsilon_t)
    eps_arr = np.full(len(df), float(_eps.item() if _eps.ndim == 0 else _eps[-1])) if _eps.ndim == 0 or len(_eps) == 1 else _eps.astype(np.float64)

    if df.empty or target_col not in df.columns:
        return pd.DataFrame()
        
    if feature_cols is None:
        feature_cols = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c]) and c != target_col]
        
    if not feature_cols:
        return pd.DataFrame(index=df.index)
        
    n = len(df)
    
    if len(w_arr) != n:
        w_arr = np.full(n, w_arr[0] if len(w_arr) > 0 else cfg.get("default_lookback", 100), dtype=np.float64)
    if len(eps_arr) != n:
        eps_arr = np.full(n, eps_arr[0] if len(eps_arr) > 0 else cfg.get("default_bins", 15), dtype=np.float64)

    try:
        y_df = df[target_col].pct_change().fillna(0.0)
        X_df = df[feature_cols].pct_change().fillna(0.0)
        
        y_arr = y_df.values
        X_arr = X_df.values
        
        X_arr = np.ascontiguousarray(X_arr, dtype=np.float64)
        y_arr = np.ascontiguousarray(y_arr, dtype=np.float64)
        W_t_arr = np.ascontiguousarray(w_arr, dtype=np.float64)
        eps_arr = np.ascontiguousarray(eps_arr, dtype=np.float64)
        
        mi_matrix = _causal_mi_kernel(
            X_arr=X_arr,
            y_arr=y_arr,
            W_t_arr=W_t_arr,
            eps_arr=eps_arr
        )
        
        mi_cols = [f"{col}_mi_weight" for col in feature_cols]
        result_df = pd.DataFrame(mi_matrix, index=df.index, columns=mi_cols)

        diagnostics = {"status": "applied"}
        diagnostics.update({
            "W_t_tail": float(w_arr[-1]) if len(w_arr) > 0 else None,
            "epsilon_t_tail": float(eps_arr[-1]) if len(eps_arr) > 0 else None,
            "input_target": target_col,
            "config_snapshot": dict(cfg)
        })

        if engine is not None:
            engine_res = engine.apply_override(
                point_id="76",
                raw_value=pd.Series(df[target_col], index=df.index, name="raw_value"),
                override_value=result_df,
                df=df,
                symbol=symbol,
                diagnostics=diagnostics
            )
            return pd.DataFrame(engine_res, index=df.index, columns=mi_cols)
            
        return result_df

    except Exception as e:
        logger.error(f"[POINT_76] Override failed: {e}")
        mi_cols = [f"{col}_mi_weight" for col in feature_cols]
        fallback_res = pd.DataFrame(0.0, index=df.index, columns=mi_cols)
        if engine is not None:
            engine.apply_override(
                point_id="76",
                raw_value=pd.Series(df[target_col], index=df.index, name="raw_value"),
                override_value=fallback_res,
                df=df,
                symbol=symbol,
                error=str(e)
            )
        return fallback_res


if __name__ == "__main__":
    print("=== Point 76 V5 Mutual Information Engine Smoke Test ===")
    
    np.random.seed(76)
    n = kwargs.get('n', cfg.get('n', 1000))
    
    # 1. Feature 1: Completely random noise (Decoupled)
    f1_rets = np.random.normal(0, 0.01, n)
    
    # 2. Target Generation (Dependent on entirely non-linear structural properties)
    # The target return is purely derived via a non-linear absolute periodic relationship 
    # relative to a hidden sinusoidal feature.
    hidden_sine = np.sin(np.linspace(0, 50, n))
    target_rets = np.abs(hidden_sine) * 0.01 + np.random.normal(0, 0.001, n)
    
    # 3. Feature 2: Tracks the hidden structural non-linear property explicitly
    # Linear correlation to Target will evaluate ~0.0 due to absolute transformation,
    # but Mutual Information MUST heavily link them.
    f2_rets = hidden_sine * 0.01
    
    # Sequence mappings into price paths
    df = pd.DataFrame({
        "close": 100 * np.exp(np.cumsum(target_rets)),
        "f1_noise": 100 * np.exp(np.cumsum(f1_rets)),
        "f2_nonlinear": 100 * np.exp(np.cumsum(f2_rets))
    }, index=pd.date_range("2021-01-01", periods=n))
    
    # Pearson Check
    pearson_f1 = pd.Series(f1_rets).corr(pd.Series(target_rets))
    pearson_f2 = pd.Series(f2_rets).corr(pd.Series(target_rets))
    print("\n--- Traditional Linear Pearson Correlation ---")
    print(f"Random Noise (F1) vs Target: {pearson_f1:.4f}")
    print(f"Non-Linear Feature (F2) vs Target: {pearson_f2:.4f}")
    
    # Execute Adapter
    # W_t = 200 observation window sizing
    # epsilon_t = 15 histogram bins structure size
    mi_weights = compute_point_76_override(
        df=df, W_t=200, epsilon_t=15, 
        feature_cols=["f1_noise", "f2_nonlinear"], symbol="SYNTH_MI_TEST"
    )
    
    # Target heavily entrenched iteration block (e.g. t=900)
    extracted_weights = mi_weights.iloc[900]
    
    print("\n--- V5 Causal Mutual Information Matrix ---")
    print(f"Random Noise (F1) MI Weight: {extracted_weights[kwargs.get('f1_noise_mi_weight_col', cfg.get('f1_noise_mi_weight_col', 'f1_noise_mi_weight'))]:.4f}")
    print(f"Non-Linear Feature (F2) MI Weight: {extracted_weights[kwargs.get('f2_nonlinear_mi_weight_col', cfg.get('f2_nonlinear_mi_weight_col', 'f2_nonlinear_mi_weight'))]:.4f}")
    
    success = (extracted_weights[kwargs.get('f2_nonlinear_mi_weight_col', cfg.get('f2_nonlinear_mi_weight_col', 'f2_nonlinear_mi_weight'))] > extracted_weights[kwargs.get('f1_noise_mi_weight_col', cfg.get('f1_noise_mi_weight_col', 'f1_noise_mi_weight'))] * 2.0)
    print(f"\nOperational Check: Did MI successfully bypass linear-dependency blindness and extract the hidden non-linear structure? {success}")
