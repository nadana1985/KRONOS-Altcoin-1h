"""
KRONOS V5 SOVEREIGN ARCHITECTURE — Bias Override Point 81: "Minimum Spanning Tree (MST) Correlation Network Pruning"

Realigned to V5 standards:
- Parameter-free array evaluations targeting the definitive structural index point 't' (W_t, epsilon_t).
- JIT Kernel Localization (@numba.njit) mapping Pearson distances and manually running Prim's Algorithm natively.
- Causal (t-1) slicing strictly observed for the covariance mapping matrices.
- Returns absolute Asset x Asset structural matrix directly.
"""

from __future__ import annotations

import logging
import math
from typing import Any, Union, Optional, List

import numpy as np
import pandas as pd
from numba import njit
from kronos.quant_spec.override_config_cache import get_cached_point_config_with_engine_fallback

logger = logging.getLogger("kronos.bias_override.point_81")


@njit(cache=True)
def _prim_mst(distance_matrix: np.ndarray, p: int) -> np.ndarray:
    """
    Natively executes Prim's Algorithm to extract a Minimum Spanning Tree (MST).
    Operates explicitly without NetworkX bindings, constructing the strict
    undirected adjacency matrix cleanly over Numba floats.
    """
    adj_matrix = np.zeros((p, p), dtype=np.float64)
    selected = np.zeros(p, dtype=np.bool_)
    
    selected[0] = True
    num_edges = 0
    
    while num_edges < p - 1:
        minimum = kwargs.get('minimum', cfg.get('minimum', 1000000000000.0))
        u = -1
        v = -1
        for i in range(p):
            if selected[i]:
                for j in range(p):
                    if not selected[j] and distance_matrix[i, j] > 0.0:
                        if distance_matrix[i, j] < minimum:
                            minimum = distance_matrix[i, j]
                            u = i
                            v = j
                            
        if u != -1 and v != -1:
            selected[v] = True
            adj_matrix[u, v] = minimum
            adj_matrix[v, u] = minimum
            num_edges += 1
        else:
            # Graph isolation failsafe break
            break
            
    return adj_matrix


@njit(cache=True)
def _causal_mst_kernel(
    X_arr: np.ndarray,
    lookback: int,
    epsilon_t: float
) -> np.ndarray:
    """
    JIT-optimized Correlation Distance transformation and graph extraction.
    Ensures strict t-1 temporal causality over multi-variate sequences.
    """
    n, p = X_arr.shape
    
    # Boundary Guard checking mathematical constraints
    if lookback < 2 or (n - 1 - lookback) < 0:
        return np.zeros((p, p), dtype=np.float64)
        
    # CAUSALITY BARRIER: Isolate exactly historical matrix elements strictly prior to the final timeline iteration.
    slice_X = X_arr[n - 1 - lookback : n - 1]
    
    # Iteration 1: Means
    means = np.zeros(p, dtype=np.float64)
    for i in range(lookback):
        for j in range(p):
            means[j] += slice_X[i, j]
    for j in range(p):
        means[j] /= lookback
        
    # Iteration 2: Covariance Centering & Variances
    stds = np.zeros(p, dtype=np.float64)
    centered = np.zeros((lookback, p), dtype=np.float64)
    for i in range(lookback):
        for j in range(p):
            diff = slice_X[i, j] - means[j]
            centered[i, j] = diff
            stds[j] += diff * diff
            
    valid = np.ones(p, dtype=np.bool_)
    for j in range(p):
        if stds[j] < 1e-12:
            valid[j] = False
        else:
            stds[j] = math.sqrt(stds[j] / (lookback - 1.0))
            
    # Iteration 3: Pearson Matrix Formulation
    corr_matrix = np.zeros((p, p), dtype=np.float64)
    for i in range(lookback):
        for j in range(p):
            if not valid[j]: continue
            for k in range(p):
                if not valid[k]: continue
                val_j = centered[i, j] / stds[j]
                val_k = centered[i, k] / stds[k]
                corr_matrix[j, k] += (val_j * val_k)
                
    for j in range(p):
        for k in range(p):
            if valid[j] and valid[k]:
                corr_matrix[j, k] /= (lookback - 1.0)
            else:
                corr_matrix[j, k] = 0.0
                
    # Iteration 4: Mantegna Distance Transformation [d_ij = sqrt(2 * (1 - rho))]
    dist_matrix = np.zeros((p, p), dtype=np.float64)
    for j in range(p):
        for k in range(p):
            if j == k:
                dist_matrix[j, k] = 0.0
            elif valid[j] and valid[k]:
                rho = corr_matrix[j, k]
                # Boundary clamping
                if rho > 1.0: rho = 1.0
                elif rho < -1.0: rho = -1.0
                
                val = 2.0 * (1.0 - rho)
                if val < 0.0: val = 0.0
                dist_matrix[j, k] = math.sqrt(val) + epsilon_t
            else:
                # Artificial infinity for invalid mappings ensuring isolation
                dist_matrix[j, k] = 1e6
                
    # Execution 5: Natively Extract The Minimum Spanning Tree
    dist_matrix = np.ascontiguousarray(dist_matrix, dtype=np.float64)
    mst_adj_matrix = _prim_mst(dist_matrix, p)
    
    return mst_adj_matrix


def compute_point_81_override(
    df: pd.DataFrame,
    W_t: np.ndarray,
    epsilon_t: np.ndarray,
    symbol: str = '',
    **kwargs: Any
) -> pd.DataFrame:
    engine = kwargs.get("engine")
    cfg = get_cached_point_config_with_engine_fallback("point_81", engine)
    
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
        w_arr = np.full(n, w_arr[0] if len(w_arr) > 0 else cfg.get("default_lookback", 100), dtype=np.float64)
    if len(eps_arr) != n:
        eps_arr = np.full(n, eps_arr[0] if len(eps_arr) > 0 else cfg.get("default_epsilon", 1e-6), dtype=np.float64)

    try:
        X_df = df[feature_cols].pct_change().fillna(0.0)
        X_arr = X_df.values
        
        lookback = int(w_arr[-1])
        eps_val = float(eps_arr[-1])
        
        X_arr = np.ascontiguousarray(X_arr, dtype=np.float64)
        mst_adjacency_matrix = _causal_mst_kernel(
            X_arr=X_arr,
            lookback=lookback,
            epsilon_t=eps_val
        )
        
        result_df = pd.DataFrame(mst_adjacency_matrix, index=feature_cols, columns=feature_cols)

        diagnostics = {"status": "applied"}
        diagnostics.update({
            "W_t_tail": float(w_arr[-1]) if len(w_arr) > 0 else None,
            "epsilon_t_tail": float(eps_arr[-1]) if len(eps_arr) > 0 else None,
            "input_target": f"MST_{len(feature_cols)}_assets",
            "config_snapshot": dict(cfg)
        })

        if engine is not None:
            engine_res = engine.apply_override(
                point_id="81",
                raw_value=pd.Series(df[feature_cols[0]] if feature_cols else df.iloc[:, 0], index=df.index, name="raw_value"),
                override_value=result_df,
                df=df,
                symbol=symbol,
                diagnostics=diagnostics
            )
            return pd.DataFrame(engine_res, index=feature_cols, columns=feature_cols)
            
        return result_df

    except Exception as e:
        logger.error(f"[POINT_81] Override failed: {e}")
        fallback_res = pd.DataFrame(0.0, index=feature_cols, columns=feature_cols)
        if engine is not None:
            engine.apply_override(
                point_id="81",
                raw_value=pd.Series(df[feature_cols[0]] if feature_cols else df.iloc[:, 0], index=df.index, name="raw_value"),
                override_value=fallback_res,
                df=df,
                symbol=symbol,
                error=str(e)
            )
        return fallback_res


if __name__ == "__main__":
    print("=== Point 81 V5 MST Graph Sub-Space Network Smoke Test ===")
    
    np.random.seed(81)
    n = kwargs.get('n', cfg.get('n', 500))
    
    # Generate multi-asset network vectors
    asset_A = np.random.normal(0, 0.01, n)
    
    # B strongly tracking A (Heavy structural node connection)
    asset_B = asset_A * 0.8 + np.random.normal(0, 0.005, n)
    
    # C strongly tracking B (Heavy structural node connection)
    asset_C = asset_B * 0.7 + np.random.normal(0, 0.005, n)
    
    # D is purely independent noise (Topological outlier)
    asset_D = np.random.normal(0, 0.01, n)
    
    # Mapped into price trajectories
    idx_dt = pd.date_range("2021-01-01", periods=n)
    df = pd.DataFrame({
        "Asset_A": 100 * np.exp(np.cumsum(asset_A)),
        "Asset_B": 100 * np.exp(np.cumsum(asset_B)),
        "Asset_C": 100 * np.exp(np.cumsum(asset_C)),
        "Asset_D": 100 * np.exp(np.cumsum(asset_D))
    }, index=idx_dt)
    
    # Execute Adapter
    # W_t = 100 periods targeting final network sequence
    # epsilon_t = 1e-6 distance bounding floor
    mst_matrix = compute_point_81_override(
        df=df, W_t=100, epsilon_t=1e-6, 
        feature_cols=["Asset_A", "Asset_B", "Asset_C", "Asset_D"], 
        symbol="SYNTH_GRAPH_TEST"
    )
    
    print("\n--- Minimum Spanning Tree Undirected Adjacency Array (Distance Nodes) ---")
    print(mst_matrix)
    
    # Diagnostic Verification
    # Prim's guarantees perfectly N-1 interconnected nodes. (4 assets = 3 undirected edges)
    # Total non-zero elements in a symmetric undirected matrix will equal exactly (N-1) * 2
    total_edges = (mst_matrix.values > 0).sum() // 2
    
    # Check strict structural paths. A should link directly to B. B should link directly to C.
    edge_a_b = mst_matrix.loc["Asset_A", "Asset_B"] > 0
    edge_b_c = mst_matrix.loc["Asset_B", "Asset_C"] > 0
    
    print(f"\nExtracted Exact N-1 Pruned Edges (Total {total_edges} Nodes): {total_edges == 3}")
    print(f"Topological Sub-Graph A -> B Intact? {edge_a_b}")
    print(f"Topological Sub-Graph B -> C Intact? {edge_b_c}")
    
    success = (total_edges == 3) and edge_a_b and edge_b_c
    print(f"\nOperational Check: Did MST native matrix builder precisely prune multi-variate graph bounds accurately? {success}")
