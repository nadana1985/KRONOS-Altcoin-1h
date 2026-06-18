#!/usr/bin/env python3
"""
KRONOS V5 — Hardcoded Priors Migration Script (Batch 1: Top 10 Files)

Creates .bak.priors backups, adds engine/cfg wiring where missing,
and replaces hardcoded literals with cfg.get("key", fallback) calls.

Idempotent: checks for existing wiring before adding.
"""
import shutil
import re
from pathlib import Path

OVERRIDES_DIR = Path(__file__).parent.parent / "kronos" / "quant_spec" / "overrides"

IMPORT_LINE = "from kronos.quant_spec.override_config_cache import get_cached_point_config_with_engine_fallback\n"

# Migration definitions: (point_id, engine_cfg_lines, replacements)
# Each replacement is (old_string, new_string) applied via str replace

MIGRATIONS = {
    "point_51": {
        "engine_cfg": (
            'engine = kwargs.get("engine")\n'
            '    cfg = get_cached_point_config_with_engine_fallback("point_51", engine)\n'
        ),
        "replacements": [
            # n < 5 check
            (
                '    if n < 5:\n        if n > 1:\n            rets = np.log(close[1:] / close[:-1])\n            baseline = float(np.std(rets)) if np.std(rets) > 0 else 0.01\n        else:\n            baseline = 0.01',
                '    if n < int(cfg.get("min_data_density", 5)):\n        if n > 1:\n            rets = np.log(close[1:] / close[:-1])\n            baseline = float(np.std(rets)) if np.std(rets) > 0 else cfg.get("fallback_vol", 0.01)\n        else:\n            baseline = cfg.get("fallback_vol", 0.01)',
            ),
            # W_t default
            (
                'w_arr[0] if len(w_arr) > 0 else 0.05, dtype=np.float64)',
                'w_arr[0] if len(w_arr) > 0 else cfg.get("w_default", 0.05), dtype=np.float64)',
            ),
            # epsilon_t default
            (
                'eps_arr[0] if len(eps_arr) > 0 else 0.90, dtype=np.float64)',
                'eps_arr[0] if len(eps_arr) > 0 else cfg.get("eps_default", 0.90), dtype=np.float64)',
            ),
            # alpha clip
            (
                'alpha_t = np.clip(np.abs(w_arr), 0.0, 0.3)',
                'alpha_t = np.clip(np.abs(w_arr), 0.0, cfg.get("alpha_max", 0.3))',
            ),
            # beta clip
            (
                'beta_t = np.clip(np.abs(eps_arr), 0.0, 0.99)',
                'beta_t = np.clip(np.abs(eps_arr), 0.0, cfg.get("beta_max", 0.99))',
            ),
            # stationarity clamp (alpha)
            (
                'alpha_t = np.where(sum_ab >= 1.0, alpha_t / sum_ab * 0.99, alpha_t)',
                'alpha_t = np.where(sum_ab >= 1.0, alpha_t / sum_ab * cfg.get("stationarity_clamp", 0.99), alpha_t)',
            ),
            # stationarity clamp (beta)
            (
                'beta_t = np.where(sum_ab >= 1.0, beta_t / sum_ab * 0.99, beta_t)',
                'beta_t = np.where(sum_ab >= 1.0, beta_t / sum_ab * cfg.get("stationarity_clamp", 0.99), beta_t)',
            ),
            # omega min
            (
                'omega_t = np.clip(omega_t, 1e-8, None)',
                'omega_t = np.clip(omega_t, cfg.get("omega_min", 1e-8), None)',
            ),
            # initial variance fallback
            (
                'initial_var = var_long if var_long > 0 else 0.0001',
                'initial_var = var_long if var_long > 0 else cfg.get("min_variance", 0.0001)',
            ),
        ],
    },
    "point_52": {
        "engine_cfg": (
            'engine = kwargs.get("engine")\n'
            '    cfg = get_cached_point_config_with_engine_fallback("point_52", engine)\n'
        ),
        "replacements": [
            # n < 5 check
            (
                '    if n < 5:\n        if n > 1:\n            rets = np.log(close[1:] / close[:-1])\n            neg_rets = rets[rets < 0]\n            baseline = float(np.std(neg_rets)) if len(neg_rets) > 0 else 0.01\n        else:\n            baseline = 0.01',
                '    if n < int(cfg.get("min_data_density", 5)):\n        if n > 1:\n            rets = np.log(close[1:] / close[:-1])\n            neg_rets = rets[rets < 0]\n            baseline = float(np.std(neg_rets)) if len(neg_rets) > 0 else cfg.get("fallback_vol", 0.01)\n        else:\n            baseline = cfg.get("fallback_vol", 0.01)',
            ),
            # W_t default
            (
                'w_arr[0] if len(w_arr) > 0 else 20.0, dtype=np.float64)',
                'w_arr[0] if len(w_arr) > 0 else cfg.get("fallback_window", 20.0), dtype=np.float64)',
            ),
            # window bounds
            (
                'np.where(np.abs(w_arr) < 5, np.abs(w_arr) * 100 + 10, np.abs(w_arr))',
                'np.where(np.abs(w_arr) < cfg.get("min_window", 5), np.abs(w_arr) * cfg.get("window_scaling_factor", 100.0) + cfg.get("window_min_offset", 10), np.abs(w_arr))',
            ),
            # window clip lower
            (
                'window_sizes = np.clip(np.floor(w_arr), 2, len(df))',
                'window_sizes = np.clip(np.floor(w_arr), cfg.get("window_lower", 2), len(df))',
            ),
            # final baseline fallback
            (
                'baseline = float(np.nanmean(semi_vol)) if np.any(valid_mask) else 0.01',
                'baseline = float(np.nanmean(semi_vol)) if np.any(valid_mask) else cfg.get("fallback_vol", 0.01)',
            ),
        ],
    },
    "point_53": {
        "engine_cfg": (
            'engine = kwargs.get("engine")\n'
            '    cfg = get_cached_point_config_with_engine_fallback("point_53", engine)\n'
        ),
        "replacements": [
            # n < 5 check
            (
                '    if n < 5:\n        if n > 1:\n            rets = np.log(close[1:] / close[:-1])\n            baseline = float(np.std(rets)) if np.std(rets) > 0 else 0.01\n        else:\n            baseline = 0.01\n        # Neutral baseline natively mapped to index\n        return pd.Series(baseline, index=df.index, name="amihud_adjusted_realized_vol", dtype=np.float64)',
                '    if n < int(cfg.get("min_data_density", 5)):\n        if n > 1:\n            rets = np.log(close[1:] / close[:-1])\n            baseline = float(np.std(rets)) if np.std(rets) > 0 else cfg.get("fallback_vol", 0.01)\n        else:\n            baseline = cfg.get("fallback_vol", 0.01)\n        # Neutral baseline natively mapped to index\n        return pd.Series(baseline, index=df.index, name="amihud_adjusted_realized_vol", dtype=np.float64)',
            ),
            # W_t default
            (
                'w_arr[0] if len(w_arr) > 0 else 20.0, dtype=np.float64)',
                'w_arr[0] if len(w_arr) > 0 else cfg.get("fallback_window", 20.0), dtype=np.float64)',
            ),
            # window bounds
            (
                'np.where(np.abs(w_arr) < 5, np.abs(w_arr) * 100 + 10, np.abs(w_arr))',
                'np.where(np.abs(w_arr) < cfg.get("min_window", 5), np.abs(w_arr) * cfg.get("window_scaling_factor", 100.0) + cfg.get("window_min_offset", 10), np.abs(w_arr))',
            ),
            # window clip
            (
                'window_sizes = np.clip(np.floor(w_arr), 2, len(df))',
                'window_sizes = np.clip(np.floor(w_arr), cfg.get("window_lower", 2), len(df))',
            ),
            # epsilon default
            (
                'eps_arr[0] if len(eps_arr) > 0 else 0.5, dtype=np.float64)',
                'eps_arr[0] if len(eps_arr) > 0 else cfg.get("amihud_lambda", 0.5), dtype=np.float64)',
            ),
            # lambda clip
            (
                'lambdas = np.clip(np.abs(eps_arr), 0.0, 100.0)',
                'lambdas = np.clip(np.abs(eps_arr), 0.0, cfg.get("lambda_max", 100.0))',
            ),
            # final baseline
            (
                'baseline = float(np.nanmean(amihud_vol)) if np.any(valid_mask) else 0.01',
                'baseline = float(np.nanmean(amihud_vol)) if np.any(valid_mask) else cfg.get("fallback_vol", 0.01)',
            ),
        ],
    },
    "point_54": {
        "engine_cfg": (
            'engine = kwargs.get("engine")\n'
            '    cfg = get_cached_point_config_with_engine_fallback("point_54", engine)\n'
        ),
        "replacements": [
            # n < 5 check
            (
                '    if n < 5:\n        if n > 1:\n            rets = np.log(close[1:] / close[:-1])\n            baseline = float(np.std(rets)) if np.std(rets) > 0 else 0.01\n        else:\n            baseline = 0.01\n        # Neutral baseline natively mapped to index\n        return pd.Series(baseline, index=df.index, name="dcc_garch_multi_asset_vol", dtype=np.float64)',
                '    if n < int(cfg.get("min_data_density", 5)):\n        if n > 1:\n            rets = np.log(close[1:] / close[:-1])\n            baseline = float(np.std(rets)) if np.std(rets) > 0 else cfg.get("fallback_vol", 0.01)\n        else:\n            baseline = cfg.get("fallback_vol", 0.01)\n        # Neutral baseline natively mapped to index\n        return pd.Series(baseline, index=df.index, name="dcc_garch_multi_asset_vol", dtype=np.float64)',
            ),
            # W_t default
            (
                'w_arr[0] if len(w_arr) > 0 else 0.05, dtype=np.float64)',
                'w_arr[0] if len(w_arr) > 0 else cfg.get("dcc_alpha_default", 0.05), dtype=np.float64)',
            ),
            # eps default
            (
                'eps_arr[0] if len(eps_arr) > 0 else 0.90, dtype=np.float64)',
                'eps_arr[0] if len(eps_arr) > 0 else cfg.get("dcc_beta_default", 0.90), dtype=np.float64)',
            ),
            # variance fallback
            (
                'var1 = float(np.var(valid_r1)) if len(valid_r1) > 0 else 1e-6\n    if var1 == 0: var1 = 1e-6',
                'var1 = float(np.var(valid_r1)) if len(valid_r1) > 0 else cfg.get("min_variance", 1e-6)\n    if var1 == 0: var1 = cfg.get("min_variance", 1e-6)',
            ),
            # variance fallback 2
            (
                'var2 = float(np.var(valid_r2)) if len(valid_r2) > 0 else 1e-6\n        if var2 == 0: var2 = 1e-6',
                'var2 = float(np.var(valid_r2)) if len(valid_r2) > 0 else cfg.get("min_variance", 1e-6)\n        if var2 == 0: var2 = cfg.get("min_variance", 1e-6)',
            ),
            # corr clamp
            (
                'corr = np.clip(corr, -0.9, 0.9)',
                'corr = np.clip(corr, cfg.get("correlation_clamp", -0.9), cfg.get("correlation_clamp", 0.9))',
            ),
            # var2 fallback in else
            (
                'var2 = 1e-6\n        corr = 0.0',
                'var2 = cfg.get("min_variance", 1e-6)\n        corr = 0.0',
            ),
            # final baseline
            (
                'baseline = float(np.nanmean(dcc_vol)) if np.any(valid_mask) else 0.01',
                'baseline = float(np.nanmean(dcc_vol)) if np.any(valid_mask) else cfg.get("fallback_vol", 0.01)',
            ),
        ],
    },
    "point_55": {
        "engine_cfg": (
            'engine = kwargs.get("engine")\n'
            '    cfg = get_cached_point_config_with_engine_fallback("point_55", engine)\n'
        ),
        "replacements": [
            # n < 5 check
            (
                '    if n < 5:\n        if n > 1:\n            rets = np.log(close[1:] / close[:-1])\n            baseline = float(np.std(rets)) if np.std(rets) > 0 else 0.01\n        else:\n            baseline = 0.01\n        # Neutral baseline natively mapped to index\n        return pd.Series(baseline, index=df.index, name="hf_integrated_variance_proxy", dtype=np.float64)',
                '    if n < int(cfg.get("min_data_density", 5)):\n        if n > 1:\n            rets = np.log(close[1:] / close[:-1])\n            baseline = float(np.std(rets)) if np.std(rets) > 0 else cfg.get("fallback_vol", 0.01)\n        else:\n            baseline = cfg.get("fallback_vol", 0.01)\n        # Neutral baseline natively mapped to index\n        return pd.Series(baseline, index=df.index, name="hf_integrated_variance_proxy", dtype=np.float64)',
            ),
            # W_t default
            (
                'w_arr[0] if len(w_arr) > 0 else 20.0, dtype=np.float64)',
                'w_arr[0] if len(w_arr) > 0 else cfg.get("fallback_window", 20.0), dtype=np.float64)',
            ),
            # window bounds
            (
                'np.where(np.abs(w_arr) < 5, np.abs(w_arr) * 100 + 10, np.abs(w_arr))',
                'np.where(np.abs(w_arr) < cfg.get("min_window", 5), np.abs(w_arr) * cfg.get("window_scaling_factor", 100.0) + cfg.get("window_min_offset", 10), np.abs(w_arr))',
            ),
            # window clip
            (
                'window_sizes = np.clip(np.floor(w_arr), 2, len(df))',
                'window_sizes = np.clip(np.floor(w_arr), cfg.get("window_lower", 2), len(df))',
            ),
            # final baseline
            (
                'baseline = float(np.nanmean(hf_var)) if np.any(valid_mask) else 0.01',
                'baseline = float(np.nanmean(hf_var)) if np.any(valid_mask) else cfg.get("fallback_vol", 0.01)',
            ),
        ],
    },
    "point_56": {
        "engine_cfg": (
            'engine = kwargs.get("engine")\n'
            '    cfg = get_cached_point_config_with_engine_fallback("point_56", engine)\n'
        ),
        "replacements": [
            # n < 5 check
            (
                '    if n < 5:\n        if n > 1:\n            rets = np.log(close[1:] / close[:-1])\n            baseline = float(np.std(rets)) if np.std(rets) > 0 else 0.01\n        else:\n            baseline = 0.01\n        # Neutral baseline natively mapped to index\n        return pd.Series(baseline, index=df.index, name="beta_neutralized_residual_vol", dtype=np.float64)',
                '    if n < int(cfg.get("min_data_density", 5)):\n        if n > 1:\n            rets = np.log(close[1:] / close[:-1])\n            baseline = float(np.std(rets)) if np.std(rets) > 0 else cfg.get("fallback_vol", 0.01)\n        else:\n            baseline = cfg.get("fallback_vol", 0.01)\n        # Neutral baseline natively mapped to index\n        return pd.Series(baseline, index=df.index, name="beta_neutralized_residual_vol", dtype=np.float64)',
            ),
            # W_t default
            (
                'w_arr[0] if len(w_arr) > 0 else 50.0, dtype=np.float64)',
                'w_arr[0] if len(w_arr) > 0 else cfg.get("fallback_window", 50.0), dtype=np.float64)',
            ),
            # window bounds
            (
                'np.where(np.abs(w_arr) < 5, np.abs(w_arr) * 100 + 10, np.abs(w_arr))',
                'np.where(np.abs(w_arr) < cfg.get("min_window", 5), np.abs(w_arr) * cfg.get("window_scaling_factor", 100.0) + cfg.get("window_min_offset", 10), np.abs(w_arr))',
            ),
            # window clip
            (
                'window_sizes = np.clip(np.floor(w_arr), 2, len(df))',
                'window_sizes = np.clip(np.floor(w_arr), cfg.get("window_lower", 2), len(df))',
            ),
            # final baseline
            (
                'baseline = float(np.nanmean(residual_vol)) if np.any(valid_mask) else 0.01',
                'baseline = float(np.nanmean(residual_vol)) if np.any(valid_mask) else cfg.get("fallback_vol", 0.01)',
            ),
        ],
    },
    "point_57": {
        "engine_cfg": (
            'engine = kwargs.get("engine")\n'
            '    cfg = get_cached_point_config_with_engine_fallback("point_57", engine)\n'
        ),
        "replacements": [
            # n < 5 check
            (
                '    if n < 5:\n        if n > 1:\n            rets = np.log(closes[1:] / closes[:-1])\n            baseline = float(np.std(rets)) if np.std(rets) > 0 else 0.01\n        else:\n            baseline = 0.01',
                '    if n < int(cfg.get("min_data_density", 5)):\n        if n > 1:\n            rets = np.log(closes[1:] / closes[:-1])\n            baseline = float(np.std(rets)) if np.std(rets) > 0 else cfg.get("fallback_vol", 0.01)\n        else:\n            baseline = cfg.get("fallback_vol", 0.01)',
            ),
            # W_t default
            (
                'w_arr[0] if len(w_arr) > 0 else 20.0, dtype=np.float64)',
                'w_arr[0] if len(w_arr) > 0 else cfg.get("fallback_window", 20.0), dtype=np.float64)',
            ),
            # window bounds
            (
                'np.where(np.abs(w_arr) < 5, np.abs(w_arr) * 100 + 10, np.abs(w_arr))',
                'np.where(np.abs(w_arr) < cfg.get("min_window", 5), np.abs(w_arr) * cfg.get("window_scaling_factor", 100.0) + cfg.get("window_min_offset", 10), np.abs(w_arr))',
            ),
            # window clip
            (
                'window_sizes = np.clip(np.floor(w_arr), 2, len(df))',
                'window_sizes = np.clip(np.floor(w_arr), cfg.get("window_lower", 2), len(df))',
            ),
            # eps default
            (
                'eps_arr[0] if len(eps_arr) > 0 else 0.0005, dtype=np.float64)',
                'eps_arr[0] if len(eps_arr) > 0 else cfg.get("spread_default", 0.0005), dtype=np.float64)',
            ),
            # spread clip
            (
                'spreads = np.clip(np.abs(eps_arr), 0.0, 0.05)',
                'spreads = np.clip(np.abs(eps_arr), 0.0, cfg.get("max_spread_ratio", 0.05))',
            ),
            # final baseline
            (
                'baseline = float(np.nanmean(rs_vol)) if np.any(valid_mask) else 0.01',
                'baseline = float(np.nanmean(rs_vol)) if np.any(valid_mask) else cfg.get("fallback_vol", 0.01)',
            ),
        ],
    },
    "point_58": {
        "engine_cfg": (
            'engine = kwargs.get("engine")\n'
            '    cfg = get_cached_point_config_with_engine_fallback("point_58", engine)\n'
        ),
        "replacements": [
            # n < 5 check
            (
                '    if n < 5:\n        if n > 1:\n            rets = np.log(close[1:] / close[:-1])\n            baseline = float(np.std(rets)) if np.std(rets) > 0 else 0.01\n        else:\n            baseline = 0.01\n        # Neutral baseline natively mapped to index\n        return pd.Series(baseline, index=df.index, name="dfa_volatility_scaling", dtype=np.float64)',
                '    if n < int(cfg.get("min_data_density", 5)):\n        if n > 1:\n            rets = np.log(close[1:] / close[:-1])\n            baseline = float(np.std(rets)) if np.std(rets) > 0 else cfg.get("fallback_vol", 0.01)\n        else:\n            baseline = cfg.get("fallback_vol", 0.01)\n        # Neutral baseline natively mapped to index\n        return pd.Series(baseline, index=df.index, name="dfa_volatility_scaling", dtype=np.float64)',
            ),
            # W_t default
            (
                'w_arr[0] if len(w_arr) > 0 else 50.0, dtype=np.float64)',
                'w_arr[0] if len(w_arr) > 0 else cfg.get("fallback_window", 50.0), dtype=np.float64)',
            ),
            # window bounds
            (
                'np.where(np.abs(w_arr) < 5, np.abs(w_arr) * 100 + 10, np.abs(w_arr))',
                'np.where(np.abs(w_arr) < cfg.get("min_window", 5), np.abs(w_arr) * cfg.get("window_scaling_factor", 100.0) + cfg.get("window_min_offset", 10), np.abs(w_arr))',
            ),
            # window clip
            (
                'window_sizes = np.clip(np.floor(w_arr), 2, len(df))',
                'window_sizes = np.clip(np.floor(w_arr), cfg.get("window_lower", 2), len(df))',
            ),
            # eps default
            (
                'eps_arr[0] if len(eps_arr) > 0 else 3.5, dtype=np.float64)',
                'eps_arr[0] if len(eps_arr) > 0 else cfg.get("dfa_scale", 3.5), dtype=np.float64)',
            ),
            # scale clip
            (
                'scales = np.clip(np.abs(eps_arr), 0.01, 20.0)',
                'scales = np.clip(np.abs(eps_arr), cfg.get("scale_min", 0.01), cfg.get("scale_max", 20.0))',
            ),
            # final baseline
            (
                'baseline = float(np.nanmean(dfa_vol)) if np.any(valid_mask) else 0.01',
                'baseline = float(np.nanmean(dfa_vol)) if np.any(valid_mask) else cfg.get("fallback_vol", 0.01)',
            ),
        ],
    },
    "point_59": {
        "engine_cfg": (
            'engine = kwargs.get("engine")\n'
            '    cfg = get_cached_point_config_with_engine_fallback("point_59", engine)\n'
        ),
        "replacements": [
            # n < 5 check - point_59 uses baseline 0.1 not 0.01
            (
                '    if n < 5:\n        baseline = 0.1\n        # Neutral baseline natively mapped to index\n        return pd.Series(baseline, index=df.index, name="hurst_adaptive_memory", dtype=np.float64)',
                '    if n < int(cfg.get("min_data_density", 5)):\n        baseline = cfg.get("fallback_lambda", 0.1)\n        # Neutral baseline natively mapped to index\n        return pd.Series(baseline, index=df.index, name="hurst_adaptive_memory", dtype=np.float64)',
            ),
            # W_t default
            (
                'w_arr[0] if len(w_arr) > 0 else 50.0, dtype=np.float64)',
                'w_arr[0] if len(w_arr) > 0 else cfg.get("fallback_window", 50.0), dtype=np.float64)',
            ),
            # window bounds
            (
                'np.where(np.abs(w_arr) < 5, np.abs(w_arr) * 100 + 10, np.abs(w_arr))',
                'np.where(np.abs(w_arr) < cfg.get("min_window", 5), np.abs(w_arr) * cfg.get("window_scaling_factor", 100.0) + cfg.get("window_min_offset", 10), np.abs(w_arr))',
            ),
            # window clip
            (
                'window_sizes = np.clip(np.floor(w_arr), 2, len(df))',
                'window_sizes = np.clip(np.floor(w_arr), cfg.get("window_lower", 2), len(df))',
            ),
            # eps default
            (
                'eps_arr[0] if len(eps_arr) > 0 else 0.1, dtype=np.float64)',
                'eps_arr[0] if len(eps_arr) > 0 else cfg.get("base_lambda", 0.1), dtype=np.float64)',
            ),
            # lambda clip
            (
                'base_lambdas = np.clip(np.abs(eps_arr), 0.01, 0.5)',
                'base_lambdas = np.clip(np.abs(eps_arr), cfg.get("min_lambda", 0.01), cfg.get("max_lambda", 0.5))',
            ),
            # final baseline
            (
                'baseline = float(np.nanmean(adaptive_lambda)) if np.any(valid_mask) else 0.1',
                'baseline = float(np.nanmean(adaptive_lambda)) if np.any(valid_mask) else cfg.get("fallback_lambda", 0.1)',
            ),
        ],
    },
    "point_60": {
        "engine_cfg": (
            'engine = kwargs.get("engine")\n'
            '    cfg = get_cached_point_config_with_engine_fallback("point_60", engine)\n'
        ),
        "replacements": [
            # n < 5 check
            (
                '    if n < 5:\n        if n > 1:\n            rets = np.log(close[1:] / close[:-1])\n            baseline = float(np.std(rets)) if np.std(rets) > 0 else 0.01\n        else:\n            baseline = 0.01\n        # Neutral baseline natively mapped to index\n        return pd.Series(baseline, index=df.index, name="realized_kernel_jump_decomp", dtype=np.float64)',
                '    if n < int(cfg.get("min_data_density", 5)):\n        if n > 1:\n            rets = np.log(close[1:] / close[:-1])\n            baseline = float(np.std(rets)) if np.std(rets) > 0 else cfg.get("fallback_vol", 0.01)\n        else:\n            baseline = cfg.get("fallback_vol", 0.01)\n        # Neutral baseline natively mapped to index\n        return pd.Series(baseline, index=df.index, name="realized_kernel_jump_decomp", dtype=np.float64)',
            ),
            # W_t default
            (
                'w_arr[0] if len(w_arr) > 0 else 20.0, dtype=np.float64)',
                'w_arr[0] if len(w_arr) > 0 else cfg.get("fallback_window", 20.0), dtype=np.float64)',
            ),
            # window bounds
            (
                'np.where(np.abs(w_arr) < 5, np.abs(w_arr) * 100 + 10, np.abs(w_arr))',
                'np.where(np.abs(w_arr) < cfg.get("min_window", 5), np.abs(w_arr) * cfg.get("window_scaling_factor", 100.0) + cfg.get("window_min_offset", 10), np.abs(w_arr))',
            ),
            # window clip
            (
                'window_sizes = np.clip(np.floor(w_arr), 2, len(df))',
                'window_sizes = np.clip(np.floor(w_arr), cfg.get("window_lower", 2), len(df))',
            ),
            # eps default
            (
                'eps_arr[0] if len(eps_arr) > 0 else 2.0, dtype=np.float64)',
                'eps_arr[0] if len(eps_arr) > 0 else cfg.get("jump_threshold", 2.0), dtype=np.float64)',
            ),
            # threshold clip
            (
                'thresholds = np.clip(np.abs(eps_arr), 0.0, 10.0)',
                'thresholds = np.clip(np.abs(eps_arr), 0.0, cfg.get("threshold_clip_max", 10.0))',
            ),
            # final baseline
            (
                'baseline = float(np.nanmean(kernel_vol)) if np.any(valid_mask) else 0.01',
                'baseline = float(np.nanmean(kernel_vol)) if np.any(valid_mask) else cfg.get("fallback_vol", 0.01)',
            ),
        ],
    },
}


def backup_file(filepath: Path) -> Path:
    """Create .bak.priors backup of file."""
    bak_path = filepath.with_suffix(filepath.suffix + ".bak.priors")
    shutil.copy2(filepath, bak_path)
    return bak_path


def add_import_if_missing(content: str) -> str:
    """Add the import line if not already present."""
    if "get_cached_point_config_with_engine_fallback" in content:
        return content
    
    # Add import after the last existing import block
    # Find the right place - after numpy/pandas imports
    lines = content.split('\n')
    insert_idx = 0
    for i, line in enumerate(lines):
        stripped = line.strip()
        if stripped.startswith('import ') or stripped.startswith('from '):
            insert_idx = i + 1
    
    lines.insert(insert_idx, IMPORT_LINE.rstrip())
    return '\n'.join(lines)


def add_engine_cfg(content: str, point_id: str, engine_cfg: str) -> str:
    """Add engine/cfg wiring after the compute function signature, before docstring."""
    # Check if already wired
    if "get_cached_point_config_with_engine_fallback" in content and "cfg = get_cached_point_config_with_engine_fallback" in content:
        return content
    
    # Find the function signature end and docstring start
    # Pattern: after "symbol: str = ''," and "**kwargs: Any" lines, before the docstring
    pattern = r'(\)\s*->\s*pd\.Series:\s*\n)(\s*"""[^"]*"""\s*\n)'
    
    def replacer(m):
        return m.group(1) + '    ' + engine_cfg + m.group(2)
    
    new_content = re.sub(pattern, replacer, content, count=1)
    
    if new_content == content:
        # Try alternative pattern - function ends with ): then docstring
        pattern2 = r'(\)\s*:\s*\n)(\s*"""[^"]*"""\s*\n)'
        new_content = re.sub(pattern2, replacer, content, count=1)
    
    return new_content


def apply_replacements(content: str, replacements: list, point_id: str) -> tuple:
    """Apply all replacements. Returns (new_content, applied_count, skipped)."""
    applied = 0
    skipped = []
    
    for old_str, new_str in replacements:
        if old_str in content:
            content = content.replace(old_str, new_str, 1)
            applied += 1
        else:
            skipped.append(old_str[:60] + "...")
    
    return content, applied, skipped


def migrate_all():
    """Main migration entry point."""
    print("=" * 80)
    print("KRONOS V5 - Hardcoded Priors Migration (Batch 1: Top 10 Files)")
    print("=" * 80)
    
    results = {}
    
    for point_id, config in MIGRATIONS.items():
        filepath = OVERRIDES_DIR / f"{point_id}.py"
        
        if not filepath.exists():
            print(f"\n[SKIP] {filepath} not found")
            continue
        
        print(f"\n{'-' * 60}")
        print(f"Migrating {point_id}.py...")
        
        # 1. Backup
        bak_path = backup_file(filepath)
        print(f"  Backup: {bak_path.name}")
        
        # 2. Read content
        content = filepath.read_text(encoding='utf-8')
        original = content
        
        # 3. Add import if missing
        content = add_import_if_missing(content)
        
        # 4. Add engine/cfg wiring
        content = add_engine_cfg(content, point_id, config["engine_cfg"])
        
        # 5. Apply literal replacements
        content, applied, skipped = apply_replacements(content, config["replacements"], point_id)
        
        # 6. Write back
        filepath.write_text(content, encoding='utf-8')
        
        # 7. Report
        total_replacements = len(config["replacements"])
        print(f"  Replacements: {applied}/{total_replacements} applied")
        if skipped:
            print(f"  Skipped ({len(skipped)}):")
            for s in skipped:
                print(f"    - {s}")
        
        # Count lines changed
        orig_lines = len(original.split('\n'))
        new_lines = len(content.split('\n'))
        print(f"  Lines: {orig_lines} -> {new_lines} (+{new_lines - orig_lines})")
        
        results[point_id] = {
            "file": filepath.name,
            "backup": bak_path.name,
            "applied": applied,
            "total": total_replacements,
            "skipped": skipped,
        }
    
    # Summary
    print(f"\n{'=' * 80}")
    print("MIGRATION SUMMARY")
    print(f"{'=' * 80}")
    total_applied = 0
    total_skipped = 0
    for pid, r in sorted(results.items()):
        status = "OK" if r["applied"] == r["total"] else f"PARTIAL ({r['applied']}/{r['total']})"
        print(f"  {r['file']:<20} {status:<20} Backup: {r['backup']}")
        total_applied += r["applied"]
        total_skipped += len(r["skipped"])
    
    print(f"\n  Total applied: {total_applied}")
    print(f"  Total skipped: {total_skipped}")
    print(f"{'=' * 80}")
    
    return results


if __name__ == "__main__":
    migrate_all()
