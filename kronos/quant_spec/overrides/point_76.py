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
    W_t: Union[int, float, np.ndarray, pd.Series],
    epsilon_t: Union[int, float, np.ndarray, pd.Series],
    feature_cols: Optional[List[str]] = None,
    target_col: str = "close",
    symbol: str = '',
    **kwargs: Any
) -> pd.DataFrame:
    """
    Mutual Information Feature Weighting Engine.
    
    Parameters
    ----------
    df : pd.DataFrame
        Input data containing the specific target feature matrices.
    W_t : int/float/array
        Dynamic rolling matrix historical slice boundary width.
    epsilon_t : int/float/array
        Histogram bin sizing parameter 'K' scaling precision.
    feature_cols : List[str]
        List of specific features to evaluate mutual information against the target.
    target_col : str
        The specific dependent response target column.
    symbol : str
        Optional identifier.
        
    Returns
    -------
    pd.DataFrame
        DataFrame of tracking MI coefficients mapped to df.index cleanly separated by feature logic headers.
    """
    if df.empty or target_col not in df.columns:
        return pd.DataFrame()
        
    if feature_cols is None:
        feature_cols = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c]) and c != target_col]
        
    if not feature_cols:
        return pd.DataFrame(index=df.index)
        
    n = len(df)
    
    # Isolate targets and features into numerical arrays based on periodic difference (stationarity transforms)
    y_df = df[target_col].pct_change().fillna(0.0)
    X_df = df[feature_cols].pct_change().fillna(0.0)
    
    y_arr = y_df.values
    X_arr = X_df.values
    
    # Driver Normalization
    if isinstance(W_t, pd.Series):
        W_t_arr = W_t.values
    elif isinstance(W_t, np.ndarray):
        W_t_arr = W_t
    else:
        W_t_arr = np.full(n, int(W_t))
        
    if isinstance(epsilon_t, pd.Series):
        eps_arr = epsilon_t.values
    elif isinstance(epsilon_t, np.ndarray):
        eps_arr = epsilon_t
    else:
        eps_arr = np.full(n, float(epsilon_t))
        
    # Execute Localized Probability Estimation Kernel
    mi_matrix = _causal_mi_kernel(
        X_arr=X_arr,
        y_arr=y_arr,
        W_t_arr=W_t_arr,
        eps_arr=eps_arr
    )
    
    # Transport boundary
    mi_cols = [f"{col}_mi_weight" for col in feature_cols]
    result_df = pd.DataFrame(mi_matrix, index=df.index, columns=mi_cols)
    
    logger.info(f"[POINT_76] Completed Mutual Information Weighting loop for {symbol}")
    
    return result_df


if __name__ == "__main__":
    print("=== Point 76 V5 Mutual Information Engine Smoke Test ===")
    
    np.random.seed(76)
    n = 1000
    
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
    print(f"Random Noise (F1) MI Weight: {extracted_weights['f1_noise_mi_weight']:.4f}")
    print(f"Non-Linear Feature (F2) MI Weight: {extracted_weights['f2_nonlinear_mi_weight']:.4f}")
    
    success = (extracted_weights['f2_nonlinear_mi_weight'] > extracted_weights['f1_noise_mi_weight'] * 2.0)
    print(f"\nOperational Check: Did MI successfully bypass linear-dependency blindness and extract the hidden non-linear structure? {success}")
