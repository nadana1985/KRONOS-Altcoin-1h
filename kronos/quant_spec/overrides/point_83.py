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
    W_t: Union[int, float, np.ndarray, pd.Series],
    epsilon_t: Union[float, np.ndarray, pd.Series],
    pred_col: str,
    actual_col: str,
    symbol: str = '',
    **kwargs: Any
) -> pd.Series:
    """
    Information-Weighted Loss Training Engine.
    
    Parameters
    ----------
    df : pd.DataFrame
        Input multi-feature matrix dataframe.
    W_t : int/float/array
        Dynamic historical block sizing scaling structural entropy window array logic.
    epsilon_t : float/array
        Inverse-entropy target calculation stabilizer explicitly preventing 
        singularity over zero-entropy structural error faults.
    pred_col : str
        Algorithm predictions iteration mapped sequence.
    actual_col : str
        Valid target ground truth values mapping array sequence.
    symbol : str
        Optional identifier.
        
    Returns
    -------
    pd.Series
        Series array matching 'info_weighted_loss' explicitly bound mathematically to df.index.
    """
    if df.empty or pred_col not in df.columns or actual_col not in df.columns:
        return pd.Series(name="info_weighted_loss", dtype=float)
        
    n = len(df)
    
    preds_arr = pd.to_numeric(df[pred_col], errors="coerce").fillna(0.0).values
    actuals_arr = pd.to_numeric(df[actual_col], errors="coerce").fillna(0.0).values
    
    # Driver Normalization Configurations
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
        
    # Execution Kernel Matrix
    loss_matrix_arr = _info_weighted_loss_kernel(
        preds=preds_arr,
        actuals=actuals_arr,
        W_t_arr=W_t_arr,
        eps_arr=eps_arr
    )
    
    # Sequence mapping bounds explicitly output format target logic
    result_series = pd.Series(loss_matrix_arr, index=df.index, name="info_weighted_loss")
    
    logger.info(f"[POINT_83] Completed Information-Weighted Matrix loss calculations for {symbol}")
    
    return result_series


if __name__ == "__main__":
    print("=== Point 83 V5 Information-Weighted Loss Smoke Test ===")
    
    np.random.seed(83)
    n = 1000
    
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
