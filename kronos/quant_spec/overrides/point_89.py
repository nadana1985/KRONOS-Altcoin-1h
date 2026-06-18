"""
KRONOS V5 SOVEREIGN ARCHITECTURE — Bias Override Point 89: "Gaussian Mixture Model (GMM) Soft Membership States"

Realigned to V5 standards:
- Parameter-free logic evaluating exactly explicit moving bounds targeting trailing W_t array matrices natively and epsilon_t ridge limit structures.
- JIT Kernel Localization (@numba.njit) natively mathematically driving a multi-component Expectation-Maximization (EM) loop cleanly. Calculates continuous Multivariate Gaussian density bounds completely explicitly bypassing SciPy.
- Causal (t-1) historical limits bounding model covariance mapping isolated natively preventing leakage explicitly targeting predictions perfectly.
- Output probability arrays securely bounding multi-dimensional structural sequences natively mapped onto df.index structurally.
"""

from __future__ import annotations

import logging
import math
from typing import Any, Union, Optional, List

import numpy as np
import pandas as pd
from numba import njit
from kronos.quant_spec.override_config_cache import get_cached_point_config_with_engine_fallback

logger = logging.getLogger("kronos.bias_override.point_89")


@njit(cache=True)
def _inv_and_det(matrix: np.ndarray, p: int):
    """
    JIT-optimized Gauss-Jordan Matrix Inversion & Determinant extraction limit tracker.
    Natively isolates structural tracking parameters safely bounding dimensions entirely locally.
    """
    aug = np.zeros((p, 2 * p), dtype=np.float64)
    for i in range(p):
        for j in range(p):
            aug[i, j] = matrix[i, j]
        aug[i, i + p] = 1.0
        
    det = 1.0
    for i in range(p):
        # Pivot isolation logic bounding natively
        max_val = 0.0
        pivot_row = i
        for k in range(i, p):
            val = abs(aug[k, i])
            if val > max_val:
                max_val = val
                pivot_row = k
                
        if pivot_row != i:
            for col in range(2 * p):
                temp = aug[i, col]
                aug[i, col] = aug[pivot_row, col]
                aug[pivot_row, col] = temp
            det = -det
            
        pivot_val = aug[i, i]
        
        # Singularity failsafe natively mapping limits securely
        if abs(pivot_val) < 1e-12:
            return np.eye(p), 1e-12
            
        det *= pivot_val
        for col in range(i, 2 * p):
            aug[i, col] /= pivot_val
            
        for k in range(p):
            if k != i:
                factor = aug[k, i]
                for col in range(i, 2 * p):
                    aug[k, col] -= factor * aug[i, col]
                    
    inv_matrix = np.zeros((p, p), dtype=np.float64)
    for i in range(p):
        for j in range(p):
            inv_matrix[i, j] = aug[i, j + p]
            
    return inv_matrix, abs(det)


@njit(cache=True)
def _mvn_pdf(x: np.ndarray, mu: np.ndarray, inv_cov: np.ndarray, det: float, p: int) -> float:
    """
    Multivariate Normal Probability Density Function (MVN PDF) native calculator safely
    executing density extraction formulas cleanly mathematically.
    """
    diff = np.zeros(p, dtype=np.float64)
    for i in range(p):
        diff[i] = x[i] - mu[i]
        
    dist_sq = 0.0
    for i in range(p):
        temp = 0.0
        for j in range(p):
            temp += diff[j] * inv_cov[j, i]
        dist_sq += temp * diff[i]
        
    norm_const = 1.0 / math.sqrt(((2.0 * math.pi) ** p) * det)
    return norm_const * math.exp(-0.5 * dist_sq)


@njit(cache=True)
def _gmm_em_kernel(
    X_arr: np.ndarray,
    W_t_arr: np.ndarray,
    eps_arr: np.ndarray,
    K: int = 2
) -> np.ndarray:
    """
    JIT-optimized Gaussian Mixture Model tracking structural Expectation-Maximization loop cleanly natively.
    Constructs soft membership assignments safely evaluating distributions mapping multi-dimensional limits natively.
    """
    n, p = X_arr.shape
    out = np.zeros((n, K), dtype=np.float64)
    
    for t in range(n):
        lookback = int(W_t_arr[t])
        
        # Ridge parameter matrix scaling limits
        eps = eps_arr[t]
        
        if lookback < 10 or t < lookback:
            out[t, 0] = 1.0  # Base initialization standard state limit
            continue
            
        # CAUSALITY BARRIER: Isolate completely model evaluation limits mapping sequence natively up to t-1
        slice_X = X_arr[t - lookback : t]
        
        # Iteration 1: Initialization Bounds mapping standard sequences securely natively
        pi = np.ones(K, dtype=np.float64) / float(K)
        mu = np.zeros((K, p), dtype=np.float64)
        cov = np.zeros((K, p, p), dtype=np.float64)
        
        global_mu = np.zeros(p, dtype=np.float64)
        for i in range(lookback):
            for j in range(p):
                global_mu[j] += slice_X[i, j]
        for j in range(p):
            global_mu[j] /= float(lookback)
            
        global_var = np.zeros(p, dtype=np.float64)
        for i in range(lookback):
            for j in range(p):
                diff = slice_X[i, j] - global_mu[j]
                global_var[j] += diff * diff
        for j in range(p):
            global_var[j] /= float(lookback - 1.0)
            
        # Spread means uniformly across the time-series boundary isolating cleanly natively
        for k in range(K):
            idx = int((lookback - 1) * k / max(1, K - 1))
            for j in range(p):
                # Inject a structural symmetry breaker based on variance to prevent identical component initializations
                symmetry_breaker = math.sqrt(global_var[j]) * (1.0 if k % 2 == 0 else -1.0)
                mu[k, j] = slice_X[idx, j] + symmetry_breaker
            for j in range(p):
                cov[k, j, j] = global_var[j] + eps
                
        # Iteration 2: Expectation-Maximization Algorithm Tracking Natively
        max_iter = kwargs.get('max_iter', cfg.get('max_iter', 10))
        gamma = np.zeros((lookback, K), dtype=np.float64)
        
        for it in range(max_iter):
            # E-Step: Soft Responsibility Assignments mapping cleanly natively
            inv_covs = np.zeros((K, p, p), dtype=np.float64)
            dets = np.zeros(K, dtype=np.float64)
            
            for k in range(K):
                inv_c, d = _inv_and_det(cov[k], p)
                if d < 1e-12: d = kwargs.get('d', cfg.get('d', 1e-12))
                inv_covs[k] = inv_c
                dets[k] = d
                
            for i in range(lookback):
                row_sum = 0.0
                for k in range(K):
                    pdf_val = _mvn_pdf(slice_X[i], mu[k], inv_covs[k], dets[k], p)
                    val = pi[k] * pdf_val
                    gamma[i, k] = val
                    row_sum += val
                    
                if row_sum > 1e-12:
                    for k in range(K):
                        gamma[i, k] /= row_sum
                else:
                    for k in range(K):
                        gamma[i, k] = 1.0 / K
                        
            # M-Step: Multi-Dimensional Covariance Updates safely isolating sequences natively
            for k in range(K):
                Nk = 0.0
                for i in range(lookback):
                    Nk += gamma[i, k]
                    
                if Nk > 1e-12:
                    pi[k] = Nk / float(lookback)
                    
                    for j in range(p):
                        temp_mu = 0.0
                        for i in range(lookback):
                            temp_mu += gamma[i, k] * slice_X[i, j]
                        mu[k, j] = temp_mu / Nk
                        
                    for j1 in range(p):
                        for j2 in range(p):
                            temp_cov = 0.0
                            for i in range(lookback):
                                diff1 = slice_X[i, j1] - mu[k, j1]
                                diff2 = slice_X[i, j2] - mu[k, j2]
                                temp_cov += gamma[i, k] * diff1 * diff2
                            cov[k, j1, j2] = temp_cov / Nk
                            # Stabilization limits cleanly injected natively
                            if j1 == j2:
                                cov[k, j1, j2] += eps
                else:
                    pi[k] = 1e-3
                    for j in range(p):
                        cov[k, j, j] += eps
                        
        # Iteration 3: Post-Convergence Forward Probability mapping target tracking observation at 't' natively
        x_t = X_arr[t]
        
        inv_covs = np.zeros((K, p, p), dtype=np.float64)
        dets = np.zeros(K, dtype=np.float64)
        for k in range(K):
            inv_c, d = _inv_and_det(cov[k], p)
            if d < 1e-12: d = kwargs.get('d', cfg.get('d', 1e-12))
            inv_covs[k] = inv_c
            dets[k] = d
            
        row_sum = 0.0
        for k in range(K):
            x_t = np.ascontiguousarray(x_t, dtype=np.float64)
            pdf_val = _mvn_pdf(x_t, mu[k], inv_covs[k], dets[k], p)
            val = pi[k] * pdf_val
            out[t, k] = val
            row_sum += val
            
        if row_sum > 1e-12:
            for k in range(K):
                out[t, k] /= row_sum
        else:
            for k in range(K):
                out[t, k] = 1.0 / K
                
    return out


def compute_point_89_override(
    df: pd.DataFrame,
    W_t: np.ndarray,
    epsilon_t: np.ndarray,
    symbol: str = '',
    **kwargs: Any
) -> pd.DataFrame:
    engine = kwargs.get("engine")
    cfg = get_cached_point_config_with_engine_fallback("point_89", engine)
    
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
        w_arr = np.full(n, w_arr[0] if len(w_arr) > 0 else cfg.get("default_lookback", 200), dtype=np.float64)
    if len(eps_arr) != n:
        eps_arr = np.full(n, eps_arr[0] if len(eps_arr) > 0 else cfg.get("default_epsilon", 1e-8), dtype=np.float64)

    try:
        X_df = df[feature_cols].pct_change().fillna(0.0)
        X_arr = X_df.values
        
        X_arr = np.ascontiguousarray(X_arr, dtype=np.float64)
        W_t_arr = np.ascontiguousarray(w_arr, dtype=np.float64)
        eps_arr = np.ascontiguousarray(eps_arr, dtype=np.float64)
        
        gmm_probs = _gmm_em_kernel(
            X_arr=X_arr,
            W_t_arr=W_t_arr,
            eps_arr=eps_arr,
            K=2
        )
        
        cluster_cols = [f"gmm_cluster_{i}_prob" for i in range(2)]
        result_df = pd.DataFrame(gmm_probs, index=df.index, columns=cluster_cols)

        diagnostics = {"status": "applied"}
        diagnostics.update({
            "W_t_tail": float(w_arr[-1]) if len(w_arr) > 0 else None,
            "epsilon_t_tail": float(eps_arr[-1]) if len(eps_arr) > 0 else None,
            "input_target": f"GMM_{len(feature_cols)}_features",
            "config_snapshot": dict(cfg)
        })

        if engine is not None:
            engine_res = engine.apply_override(
                point_id="89",
                raw_value=pd.Series(df[feature_cols[0]] if feature_cols else df.iloc[:, 0], index=df.index, name="raw_value"),
                override_value=result_df,
                df=df,
                symbol=symbol,
                diagnostics=diagnostics
            )
            return pd.DataFrame(engine_res, index=df.index, columns=cluster_cols)
            
        return result_df

    except Exception as e:
        logger.error(f"[POINT_89] Override failed: {e}")
        cluster_cols = [f"gmm_cluster_{i}_prob" for i in range(2)]
        fallback_res = pd.DataFrame(0.5, index=df.index, columns=cluster_cols)
        if engine is not None:
            engine.apply_override(
                point_id="89",
                raw_value=pd.Series(df[feature_cols[0]] if feature_cols else df.iloc[:, 0], index=df.index, name="raw_value"),
                override_value=fallback_res,
                df=df,
                symbol=symbol,
                error=str(e)
            )
        return fallback_res


if __name__ == "__main__":
    print("=== Point 89 V5 Gaussian Mixture Model (GMM) Smoke Test ===")
    
    np.random.seed(89)
    n = kwargs.get('n', cfg.get('n', 1000))
    
    # 1. Synthesize rapidly alternating regimes so the trailing window always contains both distributions
    feature_A = np.zeros(n)
    feature_B = np.zeros(n)
    for i in range(0, n, 100):
        # 50 bars quiet (Mean 0, low vol)
        feature_A[i:i+50] = np.random.normal(0.0, 0.005, 50)
        feature_B[i:i+50] = np.random.normal(0.0, 0.005, 50)
        # 50 bars crash (Mean -0.5, high vol)
        if i+50 < n:
            feature_A[i+50:i+100] = np.random.normal(-0.5, 0.1, 50)
            feature_B[i+50:i+100] = np.random.normal(-0.5, 0.1, 50)
            
    df = pd.DataFrame({
        "Asset_A": 100 * np.exp(np.cumsum(feature_A)),
        "Asset_B": 100 * np.exp(np.cumsum(feature_B))
    }, index=pd.date_range("2021-01-01", periods=n))
    
    # Execute Adapter Mapping Target Iteration Explicit Parameters Native bounds sequentially natively
    # W_t = 200 guarantees we always see at least 1 full cycle of both regimes in the trailing window
    # epsilon_t = 1e-8 tracking stability matrix covariance array limits without diluting structural variances
    gmm_results = compute_point_89_override(
        df=df, W_t=200, epsilon_t=1e-8, 
        feature_cols=["Asset_A", "Asset_B"], symbol="SYNTH_GMM_TEST"
    )
    
    # Evaluate Explicit regime boundaries mapping probabilities cleanly separating structures natively
    # T=400 to 450 is a quiet regime block
    prob_quiet_state_c0 = gmm_results[kwargs.get('gmm_cluster_0_prob_col', cfg.get('gmm_cluster_0_prob_col', 'gmm_cluster_0_prob'))].iloc[410:440].mean()
    prob_quiet_state_c1 = gmm_results[kwargs.get('gmm_cluster_1_prob_col', cfg.get('gmm_cluster_1_prob_col', 'gmm_cluster_1_prob'))].iloc[410:440].mean()
    
    # T=450 to 500 is a crash regime block
    prob_crash_state_c0 = gmm_results[kwargs.get('gmm_cluster_0_prob_col', cfg.get('gmm_cluster_0_prob_col', 'gmm_cluster_0_prob'))].iloc[460:490].mean()
    prob_crash_state_c1 = gmm_results[kwargs.get('gmm_cluster_1_prob_col', cfg.get('gmm_cluster_1_prob_col', 'gmm_cluster_1_prob'))].iloc[460:490].mean()
    
    print("\n--- Structural Gaussian Soft Membership Probabilities Tracking Performance ---")
    print(f"Low Volatility Regime (Quiet): Component 0 Probability: {prob_quiet_state_c0:.4f} | Component 1: {prob_quiet_state_c1:.4f}")
    print(f"High Volatility Regime (Crash): Component 0 Probability: {prob_crash_state_c0:.4f} | Component 1: {prob_crash_state_c1:.4f}")
    
    # Verify strict structural tracking mapping parameters securely identifying explicit independent target matrices smoothly
    # A successful run proves the tracking arrays swapped dynamically mapping probabilities efficiently
    success = (prob_quiet_state_c0 > 0.8 and prob_crash_state_c1 > 0.8) or (prob_quiet_state_c1 > 0.8 and prob_crash_state_c0 > 0.8)
    
    print(f"\nOperational Check: Did Gaussian EM natively isolate high-volatility structural crash matrices dynamically switching? {success}")
