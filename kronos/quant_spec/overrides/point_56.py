"""
KRONOS V1-ALT — Bias Override Point 56: Beta-Neutralized Residual Volatility

MANDATORY REALIGNMENT STANDARDS:
1. SOVEREIGN COMPROMISE: No _load_point_56_config. W_t maps dynamically to the rolling window sizes.
2. JIT KERNEL LOCALIZATION: Beta and residual variance computation localized entirely in @numba.njit kernel.
3. TRANSPORT BOUNDARY: Outputs pd.Series named "beta_neutralized_residual_vol" aligned to df.index.
4. CAUSALITY BARRIER: Variance at time t uses ONLY info up to time t-1.
5. STRUCTURAL BOUNDARY: Sequence length fallback to long-run neutral variance natively mapped.
"""

import numpy as np
import pandas as pd
import numba
from typing import Any, Optional
from kronos.quant_spec.override_config_cache import get_cached_point_config_with_engine_fallback

@numba.njit
def _causal_beta_neutral_vol_kernel(r1: np.ndarray, r2: np.ndarray, window_sizes: np.ndarray) -> np.ndarray:
    n = len(r1)
    out = np.full(n, np.nan, dtype=np.float64)
    
    for t in range(1, n):
        w = int(window_sizes[t])
        start = max(1, t - w)
        end = t # CAUSALITY BARRIER: strictly < t
        
        if end - start < 2:
            continue
            
        # Compute means
        sum_r1 = 0.0
        sum_r2 = 0.0
        for i in range(start, end):
            sum_r1 += r1[i]
            sum_r2 += r2[i]
            
        mean_r1 = sum_r1 / (end - start)
        mean_r2 = sum_r2 / (end - start)
        
        # Compute variances and covariance
        sum_sq1 = 0.0
        sum_sq2 = 0.0
        sum_cov = 0.0
        for i in range(start, end):
            diff1 = r1[i] - mean_r1
            diff2 = r2[i] - mean_r2
            sum_sq1 += diff1 * diff1
            sum_sq2 += diff2 * diff2
            sum_cov += diff1 * diff2
            
        var1 = sum_sq1 / (end - start - 1)
        var2 = sum_sq2 / (end - start - 1)
        cov = sum_cov / (end - start - 1)
        
        # Guard against zero variance paths
        if var1 <= 1e-12:
            out[t] = 0.0
        elif var2 <= 1e-12:
            out[t] = np.sqrt(var1)
        else:
            rho = cov / np.sqrt(var1 * var2)
            if rho > 1.0: rho = 1.0
            if rho < -1.0: rho = -1.0
            
            # Identity: Var(epsilon) = Var(Y) * (1 - rho^2)
            resid_var = var1 * (1.0 - rho*rho)
            if resid_var < 0.0: resid_var = 0.0
            
            out[t] = np.sqrt(resid_var)
            
    return out

def compute_point_56_override(
    df: pd.DataFrame,
    W_t: np.ndarray,
    epsilon_t: np.ndarray,
    symbol: str = '',
    **kwargs: Any
) -> pd.Series:
    """
    V5 Beta-Neutralized Residual Volatility
    """
    engine = kwargs.get("engine")
    cfg = get_cached_point_config_with_engine_fallback("point_56", engine)
    
    if df is None or df.empty or 'close' not in df.columns:
        return pd.Series(dtype=np.float64, name="beta_neutralized_residual_vol")
        
    _W_t_arr = np.asarray(W_t)
        
    _eps_arr = np.asarray(epsilon_t)
        
    diagnostics = {"status": "applied"}
        
    diagnostics.update({
        
        "W_t_tail": float(_W_t_arr[-1]) if len(_W_t_arr.shape) > 0 and len(_W_t_arr) > 0 else float(np.mean(_W_t_arr)) if len(_W_t_arr.shape) > 0 else float(_W_t_arr),
        
        "epsilon_t_tail": float(_eps_arr[-1]) if len(_eps_arr.shape) > 0 and len(_eps_arr) > 0 else float(np.mean(_eps_arr)) if len(_eps_arr.shape) > 0 else float(_eps_arr),
        
        "input_target": kwargs.get("target_column", kwargs.get("history_proxy", kwargs.get("target_cols", "unknown"))),
        
        "config_snapshot": dict(cfg)
        
    })

    n = len(df)
    _W = np.asarray(W_t)
    w_arr = np.full(len(df), float(_W.item() if _W.ndim == 0 else _W[-1])) if _W.ndim == 0 or len(_W) == 1 else _W.astype(np.float64)

    _eps = np.asarray(epsilon_t)
    eps_arr = np.full(len(df), float(_eps.item() if _eps.ndim == 0 else _eps[-1])) if _eps.ndim == 0 or len(_eps) == 1 else _eps.astype(np.float64)

    if len(w_arr) != n or len(eps_arr) != n:
        raise ValueError(f"[POINT_56] Shape mismatch: df({n}), W_t({len(w_arr)}), epsilon_t({len(eps_arr)})")

    close = df[kwargs.get('close_col', cfg.get('close_col', 'close'))].values
    
    if n < int(cfg.get("min_data_density", 5)):
        if n > 1:
            rets = np.log(close[1:] / close[:-1])
            baseline = float(np.std(rets)) if np.std(rets) > 0 else cfg.get("fallback_vol", 0.01)
        else:
            baseline = cfg.get("fallback_vol", 0.01)
        fallback_res = pd.Series(baseline, index=df.index, name="beta_neutralized_residual_vol", dtype=np.float64)
        if engine is not None:
            engine.apply_override(point_id="56", raw_value=pd.Series(baseline, index=df.index, name="override_value"), override_value=fallback_res, df=df, symbol=symbol, diagnostics=diagnostics)
        return fallback_res

    # TODO(V5-Core-Migration): Fully eliminate window_scaling_factor logic during Phase 2.
    w_arr = np.nan_to_num(w_arr, nan=cfg.get("fallback_window", 50.0))
    w_arr = np.where(np.abs(w_arr) < cfg.get("min_window", 5), np.abs(w_arr) * cfg.get("window_scaling_factor", 100.0) + cfg.get("window_min_offset", 10), np.abs(w_arr))
    window_sizes = np.clip(np.floor(w_arr), cfg.get("window_lower", 2), len(df))

    r1 = np.zeros(n, dtype=np.float64)
    r1[1:] = np.log(close[1:] / close[:-1])
    
    market_returns = kwargs.get("market_returns", None)
    if market_returns is not None and len(market_returns) > 0:
        mr_aligned = market_returns.reindex(df.index).fillna(0.0).values
        r2 = np.zeros(n, dtype=np.float64)
        r2[1:] = mr_aligned[1:]
    else:
        r2 = np.zeros(n, dtype=np.float64)

    try:
        r1 = np.ascontiguousarray(r1, dtype=np.float64)
        r2 = np.ascontiguousarray(r2, dtype=np.float64)
        window_sizes = np.ascontiguousarray(window_sizes, dtype=np.float64)
        residual_vol = _causal_beta_neutral_vol_kernel(r1, r2, window_sizes)
        
        valid_mask = ~np.isnan(residual_vol)
        baseline = float(np.nanmean(residual_vol)) if np.any(valid_mask) else cfg.get("fallback_vol", 0.01)
            
        out_series = pd.Series(residual_vol, index=df.index, name="beta_neutralized_residual_vol", dtype=np.float64)
        out_series = out_series.ffill().fillna(baseline)
        
        if engine is not None:
            engine_res = engine.apply_override(
                point_id="56",
                raw_value=pd.Series(baseline, index=df.index, name="override_value"),
                override_value=out_series,
                df=df,
                symbol=symbol,
                diagnostics=diagnostics
            )
            return pd.Series(engine_res, index=df.index, name="beta_neutralized_residual_vol")
        return out_series
    except Exception as e:
        logger.error(f"[POINT_56] Override failed: {e}")
        import logging
        logging.getLogger("kronos.bias_override.point_56").error(f"[POINT_56] Override failed: {e}")
        fallback_res = pd.Series(cfg.get("fallback_vol", 0.01), index=df.index, name="beta_neutralized_residual_vol")
        if engine is not None:
            engine.apply_override(point_id="56", raw_value=pd.Series(cfg.get("fallback_vol", 0.01), index=df.index), override_value=fallback_res, df=df, symbol=symbol, error=str(e))
        return fallback_res