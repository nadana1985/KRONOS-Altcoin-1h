"""
KRONOS V5 SOVEREIGN ARCHITECTURE — Bias Override Point 80: "Deflated Sharpe Ratio (DSR) Selection Engine"

Realigned to V5 standards:
- Parameter-free dynamic drivers (W_t, epsilon_t arrays) mapped precisely to N trials and Variance parameters.
- JIT Kernel Localization (@numba.njit) natively building inverse normal and normal CDF distributions.
- Causal (t-1) slicing strictly observed for the statistical return matrix boundaries.
- Time-series return aligned to df.index
"""

from __future__ import annotations

import logging
import math
from typing import Any, Union

import numpy as np
import pandas as pd
from numba import njit
from kronos.quant_spec.override_config_cache import get_cached_point_config_with_engine_fallback

logger = logging.getLogger("kronos.bias_override.point_80")


@njit(cache=True)
def _norm_cdf(x: float) -> float:
    """Standard Normal CDF mapping using native Math error functions."""
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


@njit(cache=True)
def _norm_ppf(p: float) -> float:
    """
    Inverse Standard Normal CDF (Probit) utilizing the Beasley-Springer-Moro approximation.
    Avoids external SciPy imports.
    """
    if p <= 0.0:
        return -8.0
    if p >= 1.0:
        return 8.0
        
    a0 = kwargs.get('a0', cfg.get('a0', 2.50662823884))
    a1 = -18.61500062529
    a2 = kwargs.get('a2', cfg.get('a2', 41.39119773534))
    a3 = -25.44106049637
    b1 = -8.47351093090
    b2 = kwargs.get('b2', cfg.get('b2', 23.08336743743))
    b3 = -21.06224101826
    b4 = kwargs.get('b4', cfg.get('b4', 3.13082909833))
    
    c0 = -2.78718931138
    c1 = -2.29796479134
    c2 = kwargs.get('c2', cfg.get('c2', 4.85014127135))
    c3 = kwargs.get('c3', cfg.get('c3', 2.32121276858))
    c4 = kwargs.get('c4', cfg.get('c4', 0.27415441315))
    
    q = p - 0.5
    if abs(q) <= 0.42:
        r = q * q
        num = q * (a0 + r * (a1 + r * (a2 + r * a3)))
        den = 1.0 + r * (b1 + r * (b2 + r * (b3 + r * b4)))
        return num / den
    else:
        r = 1.0 - p if q > 0 else p
        if r <= 0.0:
            return 8.0 if q > 0 else -8.0
        r = math.sqrt(-math.log(r))
        val = c0 + r * (c1 + r * (c2 + r * (c3 + r * c4)))
        return val if q >= 0 else -val


@njit(cache=True)
def _expected_max_sr(N: float, variance: float) -> float:
    """
    Calculates the Expected Maximum Sharpe Ratio natively.
    Bailey & Lopez de Prado Approximation tracking multiple independent strategy configurations.
    """
    if N <= 1.0:
        return 0.0
        
    gamma = kwargs.get('gamma', cfg.get('gamma', 0.5772156649))  # Euler-Mascheroni constant
    std = math.sqrt(variance) if variance > 0.0 else 0.0
    
    p1 = 1.0 - (1.0 / N)
    z1 = _norm_ppf(p1)
    
    p2 = 1.0 - (1.0 / (N * math.e))
    z2 = _norm_ppf(p2)
    
    return std * ((1.0 - gamma) * z1 + gamma * z2)


@njit(cache=True)
def _dsr_kernel(
    returns: np.ndarray,
    W_t_arr: np.ndarray,
    eps_arr: np.ndarray,
    lookback: int = 252
) -> np.ndarray:
    """
    JIT-optimized Deflated Sharpe Ratio calculation loop natively computing p-values
    dynamically stripped of multiple testing bias bounds.
    """
    n = len(returns)
    out = np.zeros(n, dtype=np.float64)
    
    for t in range(n):
        # Driver limits
        N_trials = W_t_arr[t]
        variance_trials = eps_arr[t]
        
        # Structural guard arrays
        if t < lookback or N_trials < 1.0:
            out[t] = 0.0
            continue
            
        # CAUSALITY BARRIER: strictly bounds return observation array up to exactly t-1.
        slice_ret = returns[t - lookback : t]
        
        T = float(lookback)
        
        # Iteration 1: Sample Mean Extract
        mean_ret = 0.0
        for i in range(lookback):
            mean_ret += slice_ret[i]
        mean_ret /= T
        
        # Iteration 2: Absolute Moments Extract
        m2 = 0.0
        m3 = 0.0
        m4 = 0.0
        for i in range(lookback):
            diff = slice_ret[i] - mean_ret
            m2 += diff * diff
            m3 += diff * diff * diff
            m4 += diff * diff * diff * diff
            
        m2 /= T
        m3 /= T
        m4 /= T
        
        std_ret = math.sqrt(m2) if m2 > 1e-12 else 1e-6
        skew = m3 / (std_ret ** 3) if std_ret > 1e-6 else 0.0
        kurt = m4 / (m2 ** 2) if m2 > 1e-6 else 3.0
        
        # Baseline Sharpe execution natively evaluated
        SR = mean_ret / std_ret
        
        # Expected Maximum Extrapolation via Combinatorial Drift Checks
        SR_ExpectedMax = _expected_max_sr(N_trials, variance_trials)
        
        # DSR Denominator (Bailey/Lopez de Prado specific risk tracking structure)
        # Using exact raw kurtosis structural input metrics mapping standard boundaries
        denom_sq = 1.0 - (skew * SR) + (((kurt - 1.0) / 4.0) * (SR * SR))
        
        if denom_sq < 1e-12:
            denom = kwargs.get('denom', cfg.get('denom', 1e-06))
        else:
            denom = math.sqrt(denom_sq)
            
        # DSR Normalized Z-Score Matrix Formulation
        z_score = (SR - SR_ExpectedMax) * math.sqrt(T - 1.0) / denom
        
        # Deflated Sharpe Ratio tracking extraction map
        out[t] = _norm_cdf(z_score)
        
    return out


def compute_point_80_override(
    df: pd.DataFrame,
    W_t: np.ndarray,
    epsilon_t: np.ndarray,
    symbol: str = '',
    **kwargs: Any
) -> pd.Series:
    engine = kwargs.get("engine")
    cfg = get_cached_point_config_with_engine_fallback("point_80", engine)
    
    current_strategy_returns = kwargs.get("current_strategy_returns", "close")

    _W = np.asarray(W_t)
    w_arr = np.full(len(df), float(_W.item() if _W.ndim == 0 else _W[-1])) if _W.ndim == 0 or len(_W) == 1 else _W.astype(np.float64)

    _eps = np.asarray(epsilon_t)
    eps_arr = np.full(len(df), float(_eps.item() if _eps.ndim == 0 else _eps[-1])) if _eps.ndim == 0 or len(_eps) == 1 else _eps.astype(np.float64)

    if df.empty or current_strategy_returns not in df.columns:
        return pd.Series(name="deflated_sharpe_p_value", dtype=np.float64)
        
    n = len(df)
    
    if len(w_arr) != n:
        w_arr = np.full(n, w_arr[0] if len(w_arr) > 0 else cfg.get("default_N", 1.0), dtype=np.float64)
    if len(eps_arr) != n:
        eps_arr = np.full(n, eps_arr[0] if len(eps_arr) > 0 else cfg.get("default_var", 0.0), dtype=np.float64)

    try:
        returns = pd.to_numeric(df[current_strategy_returns], errors="coerce").fillna(0.0).values
        
        returns = np.ascontiguousarray(returns, dtype=np.float64)
        W_t_arr = np.ascontiguousarray(w_arr, dtype=np.float64)
        eps_arr = np.ascontiguousarray(eps_arr, dtype=np.float64)
        
        dsr_p_value_arr = _dsr_kernel(
            returns=returns,
            W_t_arr=W_t_arr,
            eps_arr=eps_arr,
            lookback=int(cfg.get("trading_days", 252))
        )
        
        result_series = pd.Series(dsr_p_value_arr, index=df.index, name="deflated_sharpe_p_value", dtype=np.float64)

        diagnostics = {"status": "applied"}
        diagnostics.update({
            "W_t_tail": float(w_arr[-1]) if len(w_arr) > 0 else None,
            "epsilon_t_tail": float(eps_arr[-1]) if len(eps_arr) > 0 else None,
            "input_target": current_strategy_returns,
            "config_snapshot": dict(cfg)
        })

        if engine is not None:
            engine_res = engine.apply_override(
                point_id="80",
                raw_value=pd.Series(df[current_strategy_returns], index=df.index, name="raw_value"),
                override_value=result_series,
                df=df,
                symbol=symbol,
                diagnostics=diagnostics
            )
            return pd.Series(engine_res, index=df.index, name="deflated_sharpe_p_value", dtype=np.float64)
            
        return result_series

    except Exception as e:
        logger.error(f"[POINT_80] Override failed: {e}")
        fallback_res = pd.Series(1.0, index=df.index, name="deflated_sharpe_p_value", dtype=np.float64)
        if engine is not None:
            engine.apply_override(
                point_id="80",
                raw_value=pd.Series(df[current_strategy_returns], index=df.index, name="raw_value"),
                override_value=fallback_res,
                df=df,
                symbol=symbol,
                error=str(e)
            )
        return fallback_res


if __name__ == "__main__":
    print("=== Point 80 V5 Deflated Sharpe Ratio Smoke Test ===")
    
    n = kwargs.get('n', cfg.get('n', 1000))
    
    # Establish baseline strategy yields (Daily SR ~ 0.15 loosely)
    np.random.seed(80)
    rets = np.random.normal(0.0015, 0.01, n)
    
    idx_dt = pd.date_range("2021-01-01", periods=n)
    df = pd.DataFrame({"strategy_returns": rets}, index=idx_dt)
    
    # Test Scenario 1: Researcher evaluated only 5 iterations (Minimal Selection Bias)
    # Variance of the trial Sharpe distribution is extremely tight (0.0001)
    dsr_minimal_bias = compute_point_80_override(
        df=df, W_t=5, epsilon_t=0.0001, 
        current_strategy_returns="strategy_returns", symbol="MINIMAL_BIAS"
    )
    
    # Test Scenario 2: Researcher ran 10,000 backtest permutations to cherry-pick the yield
    # Variance of the dispersed trial Sharpe distribution evaluates heavily (0.005)
    dsr_massive_bias = compute_point_80_override(
        df=df, W_t=100000, epsilon_t=0.005, 
        current_strategy_returns="strategy_returns", symbol="MASSIVE_BIAS"
    )
    
    # Evaluate at stabilized trailing bounds (t=800)
    min_bias_eval = dsr_minimal_bias.iloc[800]
    massive_bias_eval = dsr_massive_bias.iloc[800]
    
    print("\n--- Deflated Sharpe P-Value Evaluation ---")
    print(f"Minimal Testing Drift (5 Trials) DSR P-Value: {min_bias_eval:.4f}")
    print(f"Excessive Data-Mining Drift (10,000 Trials) DSR P-Value: {massive_bias_eval:.4f}")
    
    # Ensure massive data-mined iterations successfully obliterate the significance (P-Value collapse)
    success = (min_bias_eval > 0.8) and (massive_bias_eval < 0.1)
    
    print(f"\nOperational Check: Did DSR correctly identify and financially obliterate the heavily backtest-mined strategy bounds? {success}")
