# KRONOS V5 — Hardcoded Priors → YAML Migration Dry-Run

**Date:** 2026-06-15  
**Scope:** Function bodies of all 100 `compute_point_XX_override` functions  
**Method:** Static analysis excluding smoke tests, point_id strings, dtype specs, and structural values (0, 1, 2)

---

## Summary

| Metric | Count |
|--------|:-----:|
| Total files scanned | 100 |
| Files with meaningful hardcoded priors | **25** |
| Total meaningful literals | **99** |
| Estimated migration effort | 4–8 hours |

---

## Files by Hardcoded Count (Sorted)

| File | Literals | Top Values | Complexity |
|:----:|:--------:|------------|:----------:|
| **point_51.py** | 10 | `0.01`, `0.05`, `0.9`, `0.3`, `0.99`, `1e-8`, `0.0001` | Medium |
| **point_57.py** | 8 | `0.01`, `20.0`, `0.0005`, `0.05`, `200`, `5` | Medium |
| **point_59.py** | 8 | `0.01`, `50.0`, `0.1`, `0.5`, `100` | Medium |
| **point_53.py** | 7 | `0.01`, `20.0`, `0.5`, `1e-8`, `100` | Medium |
| **point_54.py** | 7 | `0.01`, `0.9`, `1e-6`, `0.05` | Medium |
| **point_58.py** | 7 | `0.01`, `50.0`, `3.5`, `20.0`, `100` | Medium |
| **point_52.py** | 6 | `0.01`, `20.0`, `10`, `100` | Low |
| **point_55.py** | 6 | `0.01`, `20.0`, `1e-8`, `100` | Low |
| **point_56.py** | 6 | `0.01`, `50.0`, `100`, `10` | Low |
| **point_60.py** | 6 | `0.01`, `20.0`, `100`, `10` | Low |
| **point_61.py** | 4 | `0.02`, `0.95`, `0.006` | Low |
| **point_23.py** | 3 | `0.5`, `1e-6` | Low |
| **point_33.py** | 3 | `0.5` | Low |
| **point_90.py** | 3 | `0.05`, `252` | Low |
| **point_20.py** | 2 | `0.5` | Low |
| **point_62.py** | 2 | `0.1` | Low |
| **point_64.py** | 2 | `0.95`, `0.99` | Low |
| **point_92.py** | 2 | `0.05`, `5` | Low |
| **point_19.py** | 1 | `0.5` | Low |
| **point_46.py** | 1 | `0.85` | Low |
| **point_47.py** | 1 | `0.15` | Low |
| **point_48.py** | 1 | `1000.0` | Low |
| **point_63.py** | 1 | `0.01` | Low |
| **point_78.py** | 1 | `1e-6` | Low |
| **point_79.py** | 1 | `5` | Low |

---

## Sample Before/After (Top 3 Files)

### point_51.py — GARCH(1,1) Volatility (10 literals)

| Before | After | Config Key |
|--------|-------|------------|
| `if n < 5:` | `if n < int(cfg.get("min_data_density", 5)):` | `min_data_density` |
| `baseline = ... else 0.01` | `baseline = ... else cfg.get("fallback_vol", 0.01)` | `fallback_vol` |
| `w_arr[0] if len(w_arr) > 0 else 0.05` | `w_arr[0] if len(w_arr) > 0 else cfg.get("garch_alpha_default", 0.05)` | `garch_alpha_default` |
| `eps_arr[0] if len(eps_arr) > 0 else 0.90` | `eps_arr[0] if len(eps_arr) > 0 else cfg.get("garch_beta_default", 0.90)` | `garch_beta_default` |
| `var_long if var_long > 0 else 0.0001` | `var_long if var_long > 0 else cfg.get("min_variance", 0.0001)` | `min_variance` |
| `np.clip(np.abs(w_arr), 0.0, 0.3)` | `np.clip(np.abs(w_arr), 0.0, cfg.get("alpha_max", 0.3))` | `alpha_max` |
| `np.clip(np.abs(eps_arr), 0.0, 0.99)` | `np.clip(np.abs(eps_arr), 0.0, cfg.get("beta_max", 0.99))` | `beta_max` |
| `alpha_t / sum_ab * 0.99` | `alpha_t / sum_ab * cfg.get("stationarity_clamp", 0.99)` | `stationarity_clamp` |
| `np.clip(omega_t, 1e-8, None)` | `np.clip(omega_t, cfg.get("omega_min", 1e-8), None)` | `omega_min` |

**Note:** point_51 does NOT currently have engine/cfg wired at the top. It would need:
```python
engine = kwargs.get("engine")
cfg = get_cached_point_config_with_engine_fallback("point_51", engine)
```

### point_57.py — Bid-Ask Filtered RS Volatility (8 literals)

| Before | After | Config Key |
|--------|-------|------------|
| `if n < 5:` | `if n < int(cfg.get("min_data_density", 5)):` | `min_data_density` |
| `baseline = ... else 0.01` | `baseline = ... else cfg.get("fallback_vol", 0.01)` | `fallback_vol` |
| `w_arr[0] if len(w_arr) > 0 else 20.0` | `w_arr[0] if len(w_arr) > 0 else cfg.get("fallback_window", 20.0)` | `fallback_window` |
| `np.where(np.abs(w_arr) < 5, ...)` | `np.where(np.abs(w_arr) < cfg.get("min_window", 5), ...)` | `min_window` |
| `* 100 + 10` | `* cfg.get("window_scaling_factor", 100.0) + cfg.get("window_min_offset", 10)` | `window_scaling_factor`, `window_min_offset` |
| `np.clip(np.floor(w_arr), 2, len(df))` | `np.clip(np.floor(w_arr), cfg.get("window_lower", 2), len(df))` | `window_lower` |
| `eps_arr[0] if len(eps_arr) > 0 else 0.0005` | `eps_arr[0] if len(eps_arr) > 0 else cfg.get("spread_default", 0.0005)` | `spread_default` |
| `np.clip(np.abs(eps_arr), 0.0, 0.05)` | `np.clip(np.abs(eps_arr), 0.0, cfg.get("max_spread_ratio", 0.05))` | `max_spread_ratio` |

**Note:** point_57 also does NOT currently have engine/cfg wired.

### point_23.py — Eigenvalue Covariance Weighting (3 literals)

| Before | After | Config Key |
|--------|-------|------------|
| `raw_val = 0.5` | `raw_val = cfg.get("default_weight", 0.5)` | `default_weight` |
| `raw_value if raw_value is not None else 0.5` | `raw_value if raw_value is not None else cfg.get("default_weight", 0.5)` | `default_weight` |
| `fallback_res = pd.Series(0.5, ...)` | `fallback_res = pd.Series(cfg.get("default_weight", 0.5), ...)` | `default_weight` |

**Note:** point_23 ALREADY has engine/cfg wired — only needs cfg.get() replacements.

---

## Files Not Needing Migration

The following files have **zero** meaningful hardcoded priors in their function bodies (the only literals are in smoke tests):

`point_01.py` through `point_18.py`, `point_21.py` through `point_22.py`, `point_24.py` through `point_32.py`, `point_34.py` through `point_45.py`, `point_49.py`, `point_50.py`, `point_65.py` through `point_77.py`, `point_80.py` through `point_89.py`, `point_91.py`, `point_93.py` through `point_100.py`

---

## Recommended Config Key Schema

Based on patterns found in the 25 affected files:

### Common Keys
| Proposed Key | Typical Fallback | Used In |
|-------------|:----------------:|---------|
| `min_data_density` | `5` | n < 5 checks (51, 52, 53, 54, 55, 56, 57, 58, 59, 60) |
| `fallback_vol` | `0.01` | baseline vol fallback (51, 52, 53, 54, 55, 56, 57, 58, 60) |
| `fallback_window` | `20.0` | W_t default when missing (52, 53, 55, 57, 60) |
| `window_scaling_factor` | `100.0` | Small-window rescaling (52, 53, 55, 56, 57, 58, 59) |
| `window_min_offset` | `10` | Small-window rescaling offset (52, 53, 55, 56, 57, 58, 59) |
| `min_window` | `5` | Minimum window boundary (52, 53, 55, 56, 57, 58, 59) |
| `stationarity_clamp` | `0.99` | Alpha+beta stationarity (51, 54) |
| `small_epsilon` | `1e-8` | NaN guard / epsilon floor (51, 53, 55, 62, 63, 78) |
| `clip_upper` / `clip_lower` | varies | Various clipping bounds (51, 54, 55, 57, 58, 59) |

### Point-Specific Keys
| Proposed Key | Used In | Purpose |
|-------------|:-------:|---------|
| `garch_alpha_default` | 51 | Default alpha |
| `garch_beta_default` | 51 | Default beta |
| `alpha_max` | 51 | Alpha clipping |
| `beta_max` | 51 | Beta clipping |
| `omega_min` | 51 | Omega floor |
| `min_variance` | 51 | Initial variance |
| `spread_default` | 57 | Bid-ask spread proxy |
| `max_spread_ratio` | 57 | Spread clipping |
| `hurst_pivot` | 59 | Hurst scaling |
| `correlation_clamp` | 54 | DCC correlation bounds |
| `default_weight` | 23, 20, 33 | Fallback weight |

---

## Next Steps

1. Review this dry-run report
2. If approved, create a bash script to:
   - Add `engine = kwargs.get("engine")` + `cfg = get_cached_point_config_with_engine_fallback(...)` to the 23 files that lack it
   - Replace each literal with `cfg.get("key", fallback)`
   - Create `.bak.priors` backups
3. Files already with cfg/engine wired (point_23, 20, 33, 90, 92) can be done immediately
4. Files needing wiring first (point_51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 64, 46, 47, 48, 63, 78, 79, 19): need cfg/engine injection first
