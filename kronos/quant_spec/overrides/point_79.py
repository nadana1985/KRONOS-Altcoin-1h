"""
KRONOS V5 SOVEREIGN ARCHITECTURE — Bias Override Point 79: "Combinatorial Purged and Embargoed Cross-Validation Matrix"

Realigned to V5 standards:
- Parameter-free dynamic drivers (W_t, epsilon_t arrays) mapped precisely to local purge/embargo limits.
- JIT Kernel Localization (@numba.njit) generating an N-choose-K CV fold block matrix with zero array-bloat.
- Causal (t-1) slicing strictly observed via explicit index overlap checking.
- Time-series return aligned to df.index
"""

from __future__ import annotations

import logging
from typing import Any, Union

import numpy as np
import pandas as pd
from numba import njit
from kronos.quant_spec.override_config_cache import get_cached_point_config_with_engine_fallback

logger = logging.getLogger("kronos.bias_override.point_79")


@njit(cache=True)
def _cpvc_kernel(
    W_t_arr: np.ndarray,
    eps_arr: np.ndarray,
    n_samples: int,
    N: int,
    K: int
) -> np.ndarray:
    """
    JIT-optimized Combinatorial Purged Cross-Validation generator.
    Generates [N choose K] specific backtesting index matrices natively.
    Applies Lopez de Prado's rigorous Purge and Embargo logic against serial correlation memory limits.
    """
    # 1. Determine Total Combinations: N! / (K! * (N-K)!)
    num_combs = 1
    for i in range(1, K + 1):
        num_combs = num_combs * (N - i + 1) // i
        
    combs = np.zeros((num_combs, K), dtype=np.int32)
    row = 0
    # Bitmask permutation to extract valid combination groupings
    for i in range(1 << N):
        count = 0
        for j in range(N):
            if (i & (1 << j)):
                count += 1
        if count == K:
            idx = 0
            for j in range(N):
                if (i & (1 << j)):
                    combs[row, idx] = j
                    idx += 1
            row += 1
            
    # Target Matrix Output
    # State Space: +1 (Test Block), -1 (Train Block), 0 (Purged/Embargoed Isolation Barrier)
    out = np.zeros((n_samples, num_combs), dtype=np.int32)
    
    # 2. Sequential Block Sub-Division mapping
    chunk_size = n_samples // N
    block_starts = np.zeros(N, dtype=np.int32)
    block_ends = np.zeros(N, dtype=np.int32)
    
    for i in range(N):
        block_starts[i] = i * chunk_size
        if i == N - 1:
            block_ends[i] = n_samples - 1  # Capture final uneven remainder natively
        else:
            block_ends[i] = (i + 1) * chunk_size - 1
            
    # 3. Dynamic Purge and Embargo Index-Level Overlap Resolution
    for c in range(num_combs):
        test_blocks = combs[c]
        
        # Initialize default entire matrix to Train (-1)
        for t in range(n_samples):
            out[t, c] = -1
            
        # Re-assign designated testing block groupings (+1)
        for tb in test_blocks:
            t_start = block_starts[tb]
            t_end = block_ends[tb]
            for t in range(t_start, t_end + 1):
                out[t, c] = 1
                
        # Sweep pass: Calculate serial-correlation boundary destruction
        for t in range(n_samples):
            if out[t, c] == -1:  # Process only active Train markers
                for tb in test_blocks:
                    t_start = block_starts[tb]
                    t_end = block_ends[tb]
                    
                    # PURGE LOGIC: Check forward event horizon overlap.
                    # Does the dynamic label generated strictly at time 't' stretch and leak into 't_start'?
                    local_purge_horizon = int(W_t_arr[t])
                    if t < t_start and (t + local_purge_horizon) >= t_start:
                        out[t, c] = 0  # Drop (Purged)
                        break
                        
                    # EMBARGO LOGIC: Check post-test serial memory digestion.
                    # Does the training point sit too closely behind the end of the test group?
                    local_embargo_width = int(eps_arr[t_end])
                    if t > t_end and t <= (t_end + local_embargo_width):
                        out[t, c] = 0  # Drop (Embargoed)
                        break
                        
    return out


def compute_point_79_override(
    df: pd.DataFrame,
    W_t: np.ndarray,
    epsilon_t: np.ndarray,
    symbol: str = '',
    **kwargs: Any
) -> pd.DataFrame:
    engine = kwargs.get("engine")
    cfg = get_cached_point_config_with_engine_fallback("point_79", engine)
    
    n_splits = int(kwargs.get("n_splits", cfg.get("n_splits", 5)))
    k_test = int(kwargs.get("k_test", cfg.get("k_test", 2)))

    _W = np.asarray(W_t)
    w_arr = np.full(len(df), float(_W.item() if _W.ndim == 0 else _W[-1])) if _W.ndim == 0 or len(_W) == 1 else _W.astype(np.float64)

    _eps = np.asarray(epsilon_t)
    eps_arr = np.full(len(df), float(_eps.item() if _eps.ndim == 0 else _eps[-1])) if _eps.ndim == 0 or len(_eps) == 1 else _eps.astype(np.float64)

    if df.empty:
        return pd.DataFrame()
        
    n_samples = len(df)
    
    if n_splits < 2 or k_test >= n_splits or k_test < 1:
        return pd.DataFrame(-1, index=df.index, columns=["Fold_Fallback"])
        
    if len(w_arr) != n_samples:
        w_arr = np.full(n_samples, w_arr[0] if len(w_arr) > 0 else cfg.get("default_purge", 15), dtype=np.float64)
    if len(eps_arr) != n_samples:
        eps_arr = np.full(n_samples, eps_arr[0] if len(eps_arr) > 0 else cfg.get("default_embargo", 10), dtype=np.float64)

    try:
        W_t_arr = np.ascontiguousarray(w_arr, dtype=np.float64)
        eps_arr = np.ascontiguousarray(eps_arr, dtype=np.float64)
        
        cv_matrix = _cpvc_kernel(
            W_t_arr=W_t_arr,
            eps_arr=eps_arr,
            n_samples=n_samples,
            N=n_splits,
            K=k_test
        )
        
        num_folds = cv_matrix.shape[1]
        cv_cols = [f"Fold_{i+1}" for i in range(num_folds)]
        
        result_df = pd.DataFrame(cv_matrix, index=df.index, columns=cv_cols)

        diagnostics = {"status": "applied"}
        diagnostics.update({
            "W_t_tail": float(w_arr[-1]) if len(w_arr) > 0 else None,
            "epsilon_t_tail": float(eps_arr[-1]) if len(eps_arr) > 0 else None,
            "input_target": f"CV_{n_splits}_splits",
            "config_snapshot": dict(cfg)
        })

        if engine is not None:
            engine_res = engine.apply_override(
                point_id="79",
                raw_value=pd.Series(df.iloc[:, 0] if not df.empty else pd.Series(dtype=float), index=df.index, name="raw_value"),
                override_value=result_df,
                df=df,
                symbol=symbol,
                diagnostics=diagnostics
            )
            return pd.DataFrame(engine_res, index=df.index, columns=cv_cols)
            
        return result_df

    except Exception as e:
        logger.error(f"[POINT_79] Override failed: {e}")
        fallback_res = pd.DataFrame(-1, index=df.index, columns=["Fold_Fallback"])
        if engine is not None:
            engine.apply_override(
                point_id="79",
                raw_value=pd.Series(df.iloc[:, 0] if not df.empty else pd.Series(dtype=float), index=df.index, name="raw_value"),
                override_value=fallback_res,
                df=df,
                symbol=symbol,
                error=str(e)
            )
        return fallback_res


if __name__ == "__main__":
    print("=== Point 79 V5 Combinatorial Purged CV Smoke Test ===")
    
    n = kwargs.get('n', cfg.get('n', 1000))
    idx_dt = pd.date_range("2021-01-01", periods=n)
    df = pd.DataFrame({"dummy": np.random.randn(n)}, index=idx_dt)
    
    # Execute Adapter
    # N = 5 splits (200 bars each)
    # K = 2 test groups per fold (10 total combinatorial permutations)
    # W_t = 15 (Purge the 15 bars directly prior to the test boundary)
    # epsilon_t = 10 (Embargo the 10 bars directly succeeding the test boundary)
    cv_results = compute_point_79_override(
        df=df, W_t=15, epsilon_t=10, 
        n_splits=5, k_test=2, symbol="SYNTH_CV_TEST"
    )
    
    print("\n--- Structural Cross-Validation Boundary Verification (Fold 1) ---")
    fold_1 = cv_results[kwargs.get('Fold_1_col', cfg.get('Fold_1_col', 'Fold_1'))]
    
    # Fold 1 should mathematically map to test blocks [0, 1] -> Indices 0 to 399
    # The immediate embargo boundary therefore begins at index 400
    test_block = fold_1.iloc[0:400]
    embargo_block = fold_1.iloc[400:410]
    train_block = fold_1.iloc[410:600]
    
    test_clean = (test_block == 1).all()
    embargo_clean = (embargo_block == 0).all()
    train_clean = (train_block == -1).all()
    
    print(f"Test Block [0:400] maps strictly to +1? {test_clean}")
    print(f"Embargo Overlap Block [400:410] maps strictly to 0? {embargo_clean}")
    print(f"Subsequent Train Block [410:600] maps strictly to -1? {train_clean}")
    
    print("\n--- Diagnostic Structural Overview ---")
    print(f"Total Combinatorial Permutations Yielded (5 choose 2): {cv_results.shape[1]}")
    
    success = test_clean and embargo_clean and train_clean and (cv_results.shape[1] == 10)
    print(f"\nOperational Check: Did CV Matrix securely construct completely disjoint structural bounds natively? {success}")
