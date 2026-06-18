"""
KRONOS V5 SOVEREIGN ARCHITECTURE — Bias Override Point 82: "Causal Lagged Cross-Sectional Priors"

Realigned to V5 standards:
- Parameter-free dynamic array integration extracting causal structural lag offsets (W_t) natively.
- JIT Kernel Localization (@numba.njit) manipulating index structures completely decoupled from pandas shift logic.
- Causal (t - W_t) strictly bounding all cross-sectional variance mappings to destroy cross-asset predictive leakage natively.
- Matrix dimensions securely bounded returning cleanly mapped components matching df.index.
"""

from __future__ import annotations

import logging
import math
from typing import Any, Union, Optional, List

import numpy as np
import pandas as pd
from numba import njit
from kronos.quant_spec.override_config_cache import get_cached_point_config_with_engine_fallback

logger = logging.getLogger("kronos.bias_override.point_82")


@njit(cache=True)
def _causal_lagged_cs_kernel(
    X_arr: np.ndarray,
    W_t_arr: np.ndarray,
    eps_arr: np.ndarray
) -> np.ndarray:
    """
    JIT-optimized cross-sectional standardizer extracting lagged metrics statically.
    Avoids expensive Pandas native shift manipulations and prevents array memory bloat.
    """
    n, p = X_arr.shape
    out = np.zeros((n, p), dtype=np.float64)
    
    for t in range(n):
        lag = int(W_t_arr[t])
        
        # Epsilon natively operates as the structural variance zero-safety limit 
        # (Numerical volatility safety floor multiplier)
        eps = eps_arr[t]
        
        # CAUSALITY BARRIER: Native multi-bar structural lag boundary check
        # Absolutely enforces offset barrier isolation prior to evaluating ANY cross-sectional state variables.
        t_lag = t - lag
        if t_lag < 0:
            continue
            
        row = X_arr[t_lag]
        
        # 1. Target Iteration: Native Cross-Sectional Mean Extraction
        mean_val = 0.0
        for j in range(p):
            mean_val += row[j]
        mean_val /= float(p)
        
        # 2. Target Iteration: Native Cross-Sectional Variance Formulation
        var_val = 0.0
        for j in range(p):
            diff = row[j] - mean_val
            var_val += diff * diff
            
        # Standard deviation normalized bounds via degrees of freedom (N-1)
        std_val = math.sqrt(var_val / (p - 1.0)) if p > 1 else 0.0
        
        # 3. Z-Score Trajectory Mapping
        for j in range(p):
            out[t, j] = (row[j] - mean_val) / (std_val + eps)
            
    return out


def compute_point_82_override(
    df: pd.DataFrame,
    W_t: np.ndarray,
    epsilon_t: np.ndarray,
    symbol: str = '',
    **kwargs: Any
) -> pd.DataFrame:
    engine = kwargs.get("engine")
    cfg = get_cached_point_config_with_engine_fallback("point_82", engine)
    
    feature_cols = kwargs.get("feature_cols", None)

    _W = np.asarray(W_t)
    w_arr = np.full(len(df), float(_W.item() if _W.ndim == 0 else _W[-1])) if _W.ndim == 0 or len(_W) == 1 else _W.astype(np.float64)

    _eps = np.asarray(epsilon_t)
    eps_arr = np.full(len(df), float(_eps.item() if _eps.ndim == 0 else _eps[-1])) if _eps.ndim == 0 or len(_eps) == 1 else _eps.astype(np.float64)

    if df.empty:
        return pd.DataFrame()
        
    if feature_cols is None:
        feature_cols = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
        
    if not feature_cols:
        return pd.DataFrame()
        
    n = len(df)
    
    if len(w_arr) != n:
        w_arr = np.full(n, w_arr[0] if len(w_arr) > 0 else cfg.get("default_lag", 1), dtype=np.float64)
    if len(eps_arr) != n:
        eps_arr = np.full(n, eps_arr[0] if len(eps_arr) > 0 else cfg.get("default_epsilon", 1e-6), dtype=np.float64)

    try:
        X_df = df[feature_cols].pct_change().fillna(0.0)
        X_arr = X_df.values
        
        X_arr = np.ascontiguousarray(X_arr, dtype=np.float64)
        W_t_arr = np.ascontiguousarray(w_arr, dtype=np.float64)
        eps_arr = np.ascontiguousarray(eps_arr, dtype=np.float64)
        
        cs_matrix = _causal_lagged_cs_kernel(
            X_arr=X_arr,
            W_t_arr=W_t_arr,
            eps_arr=eps_arr
        )
        
        lag_cols = [f"{col}_lagged_cs_z" for col in feature_cols]
        result_df = pd.DataFrame(cs_matrix, index=df.index, columns=lag_cols)

        diagnostics = {"status": "applied"}
        diagnostics.update({
            "W_t_tail": float(w_arr[-1]) if len(w_arr) > 0 else None,
            "epsilon_t_tail": float(eps_arr[-1]) if len(eps_arr) > 0 else None,
            "input_target": f"CS_{len(feature_cols)}_assets",
            "config_snapshot": dict(cfg)
        })

        if engine is not None:
            engine_res = engine.apply_override(
                point_id="82",
                raw_value=pd.Series(df[feature_cols[0]] if feature_cols else df.iloc[:, 0], index=df.index, name="raw_value"),
                override_value=result_df,
                df=df,
                symbol=symbol,
                diagnostics=diagnostics
            )
            return pd.DataFrame(engine_res, index=df.index, columns=lag_cols)
            
        return result_df

    except Exception as e:
        logger.error(f"[POINT_82] Override failed: {e}")
        lag_cols = [f"{col}_lagged_cs_z" for col in feature_cols]
        fallback_res = pd.DataFrame(0.0, index=df.index, columns=lag_cols)
        if engine is not None:
            engine.apply_override(
                point_id="82",
                raw_value=pd.Series(df[feature_cols[0]] if feature_cols else df.iloc[:, 0], index=df.index, name="raw_value"),
                override_value=fallback_res,
                df=df,
                symbol=symbol,
                error=str(e)
            )
        return fallback_res


if __name__ == "__main__":
    print("=== Point 82 V5 Causal Cross-Sectional Lag Smoke Test ===")
    
    np.random.seed(82)
    n = kwargs.get('n', cfg.get('n', 100))
    
    # Map a standard interconnected multi-asset regime block cleanly tracking neutral yields
    asset_A = np.random.normal(0, 0.01, n)
    asset_B = np.random.normal(0, 0.01, n)
    asset_C = np.random.normal(0, 0.01, n)
    
    # CAUSALITY INJECTION TEST
    # At exact index T=50, Asset B experiences a monumental shock spike.
    # Without strict causality, this would artificially drag the cross-sectional mean at T=50 aggressively upwards,
    # falsely deflating the standard metrics of Asset A and Asset C dynamically before predicting the target boundary.
    asset_B[50] = 5.0
    
    idx_dt = pd.date_range("2021-01-01", periods=n)
    
    df = pd.DataFrame({
        "Asset_A": 100 * np.exp(np.cumsum(asset_A)),
        "Asset_B": 100 * np.exp(np.cumsum(asset_B)),
        "Asset_C": 100 * np.exp(np.cumsum(asset_C))
    }, index=idx_dt)
    
    # Execute Adapter
    # W_t = 1 bar explicit historical multi-bar target boundary offset
    # epsilon_t = 1e-6 cross-sectional array singularity protection 
    cs_results = compute_point_82_override(
        df=df, W_t=1, epsilon_t=1e-6, 
        feature_cols=["Asset_A", "Asset_B", "Asset_C"], symbol="SYNTH_CS_TEST"
    )
    
    # Track evaluation directly over the shock threshold window (T=49 to T=51)
    val_t49_A = cs_results[kwargs.get('Asset_A_lagged_cs_z_col', cfg.get('Asset_A_lagged_cs_z_col', 'Asset_A_lagged_cs_z'))].iloc[49]
    val_t50_A = cs_results[kwargs.get('Asset_A_lagged_cs_z_col', cfg.get('Asset_A_lagged_cs_z_col', 'Asset_A_lagged_cs_z'))].iloc[50]  # Contemporaneous shock evaluated here
    val_t51_A = cs_results[kwargs.get('Asset_A_lagged_cs_z_col', cfg.get('Asset_A_lagged_cs_z_col', 'Asset_A_lagged_cs_z'))].iloc[51]  # Legitimate reaction explicitly offset tracking 
    
    print("\n--- Cross-Sectional Contemporaneous Isolation Tracking ---")
    print(f"Index T=49 (Normal Boundary): {val_t49_A:.4f}")
    print(f"Index T=50 (Contemporaneous Shock Barrier): {val_t50_A:.4f}")
    print(f"Index T=51 (Valid Historical Offset Mapping): {val_t51_A:.4f}")
    
    # The output at T=50 for Asset A must strictly evaluate using T=49 matrices.
    # The massive perturbation of Asset B at T=50 CANNOT influence Asset A's evaluation mapping natively until T=51 at minimum.
    
    # The extreme shift happens dynamically inside T=51 natively.
    # For N=3 assets, an extreme shock in one asset forces the other two into a z-score of exactly -1/sqrt(3) ~= -0.577.
    success = abs(val_t50_A - val_t49_A) < 0.5 and abs(val_t51_A - (-0.577)) < 0.01
    
    print(f"\nOperational Check: Did lagged causality successfully shield cross-sectional mapping metrics? {success}")