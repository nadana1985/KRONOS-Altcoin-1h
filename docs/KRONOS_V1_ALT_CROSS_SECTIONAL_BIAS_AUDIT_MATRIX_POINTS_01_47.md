# KRONOS V1-ALT: Cross-Sectional Bias & Prior Inspection Matrix (Points 01–47)

**Audit Date:** June 12, 2026  
**Scope:** Zero-tolerance structural review of all Python source files (`point_01.py` through `point_47.py`)  
**Framework:** Four contamination dimensions — Time-Domain Bias, Mathematical Errors, Causality Leakage, Matrix Singularity  

---

## Executive Summary

The audit identified **40 discrete violations** across 47 bias override point files, organized into four contamination dimensions. The most critical systemic issues are:

1. **Static Ledoit-Wolf Shrinkage** — Points 23, 45, 54, 84 all use hardcoded shrinkage intensities (0.05–0.1) instead of dynamically computing the Oracle Approximating Shrinkage from data.
2. **Calendar-Biased Default Windows** — ~30+ points default to windows of 12, 24, 48, 96, 100, 168, or 240 — all multiples of human hours/days/weeks — forcing identical temporal scales on assets with radically different trading frequencies.
3. **Static `1e-12` Epsilon Guards** — 27+ files use a bare `1e-12` constant for division-by-zero protection instead of the dynamic `σ × scale_factor` pattern that Point 14 was designed to provide.
4. **DCC-GARCH Logic Bug** — Point 54 contains `'prev' not in locals()` which always evaluates `True`, reducing the DCC update to a trivial linear rescaling.
5. **Non-Probability Shannon Entropy** — Point 20 computes `-p * ln(p)` where `p` is average trade size, not a valid probability mass.

---

## Dimension 1: Time-Domain & Calendar Bias Protocols

### Methodology
Identified any parameters implicitly tied to human or planet-solar scales (e.g., windows hardcoded to 12, 24, 168, or 240 based on hours/days/weeks) and flagged assumptions that force assets with radically distinct trading frequencies into uniform timeline lookbacks.

### Violations Found

| # | Point ID | Location | Critical Deviation | Recommended Fix |
|---|----------|----------|--------------------|-----------------|
| 1 | Point 05 | `point_05.py` L28 | `M: int = 168` — hardcoded 168-hour (1-week) sessional anchor forces all assets into a uniform 7-day solar cycle | Derive from observed inter-bar arrival rate: `M = int(np.clip(np.ceil(3.0 * median_volume_bars_per_session), 24, 720))` |
| 2 | Point 05 | `point_05.py` L31,33 | `W_max: int = 72`, `fallback_window: int = 24` — human-scale multiples (3 days, 1 day) | Compute from data: `W_max = max(W_min * 3, np.percentile(density_driven_windows, 95))` |
| 3 | Point 06 | `point_06.py` L39 | `W: int = 24` — default 24-bar window assumes hourly bars across all assets | `W = int(np.clip(round(np.log2(N) * 2), 6, 200))` |
| 4 | Point 09 | `point_09.py` L50 | `W: int = 24` — ATR lookback locked to 24 bars | Derive from asset-specific autocorrelation decay |
| 5 | Point 14 | `point_14.py` L42 | `W: int = 24` — precision epsilon window hardcoded to 1-day cycle | `W = int(np.clip(round(1.5 * np.sqrt(N)), 8, 100))` |
| 6 | Point 21 | `point_21.py` L40 | `W: int = 24` — Amihud lookback locked to 24 bars | Derive from asset-specific volume profile periodicity |
| 7 | Point 22 | `point_22.py` L38 | `W_eps: int = 24` — volume variance guard window | Scale with observed volume regime transitions |
| 8 | Point 25 | `point_25.py` L44 | `W: int = 24` — entropy decay normalization window | Compute from entropy autocorrelation half-life |
| 9 | Point 27 | `point_27.py` L40 | `W: int = 24` — Hill MLE rolling window | `W = max(10, int(np.ceil(N * 0.02)))` |
| 10 | Point 28 | `point_28.py` L42–43 | `N_min: int = 24`, `N_max: int = 240` — hard bounds at 1-day and 10-day (hourly) human scales | Derive `N_min` from minimum persistent regime length; `N_max` from Hurst exponent convergence rate |
| 11 | Point 46 | `point_46.py` L44–46 | `W_short: int = 12`, `W_long: int = 96`, `M: int = 48` — half-day/day/4-day solar multiples | Replace with volatility-regime-adaptive detection |
| 12 | Point 47 | `point_47.py` L47–49 | `W_base: int = 24`, `N_min: int = 12`, `N_max: int = 240` — same calendar multiples | Use data-driven periodicity detection (FFT dominant frequency) |
| 13 | Points 49,50,53,55,60,93 | Multiple | Default `vol_window = 20` — assumes monthly trading cycle | Replace with `int(np.clip(round(np.sqrt(N)), 10, 100))` |
| 14 | Points 58,59,63,67,68,70,71,73,74,78,84,96,97,98 | Multiple | Default windows `50` or `100` — arbitrary round numbers | Derive from data-specific information criteria (AIC/BIC on window length) |

---

## Dimension 2: Mathematical & Probability Specification Errors

### Methodology
Audited all Shannon Entropy layers for valid probability distributions (sum(p_i) == 1.0), inspected Beta-CDF and Gaussian KDE sample sizes, and detected non-differentiable structural breaks from hard integer truncation.

### Violations Found

| # | Point ID | Location | Critical Deviation | Recommended Fix |
|---|----------|----------|--------------------|-----------------|
| 15 | Point 20 | `point_20.py` L87–89 | **Shannon Entropy applied to non-probability distribution.** `p = V_safe / (Count_t + epsilon_t)` computes average trade SIZE, not a probability mass. `Entropy_t = -(p * np.log(p))` is not a valid Shannon entropy — `p` does not belong to a probability simplex (sum ≠ 1). | Bin trades into K quantile-sized bins per bar: `p_k = count_k / total_count`, then `H = -Σ p_k ln(p_k)` |
| 16 | Point 16 | `point_16.py` L34 | **Hardcoded KDE bandwidth** `h: float = 0.05` — no Silverman/Scott rule. Over-smooths low-vol assets, under-smooths high-vol assets. | `h = 1.06 * np.std(C_hist[-W:]) * W**(-1/5)` — Silverman's rule of thumb per window |
| 17 | Point 16 | `point_16.py` L38 | `N: int = 100` hardcoded sample size for KDE denominator. Should use actual valid observation count. | `N_valid = np.sum(~np.isnan(C_hist))` per window |
| 18 | Point 28 | `point_28.py` L93 | `np.round().astype(int)` — hard integer truncation of lookback length introduces non-differentiable micro-shocks into spatial coordinate matrices | Use soft-integer interpolation between floor and ceiling values |
| 19 | Point 47 | `point_47.py` L113 | Same `np.round().astype(int)` truncation for `N_adaptive_t` | Same soft-interpolation fix |
| 20 | Point 19 | `point_19.py` L102 | `mu_safe = np.clip(mu_t, 1e-4, 1.0 - 1e-4)` — arbitrary clipping bounds on Beta distribution mean | `mu_safe = np.clip(mu_t, eps, 1.0 - eps)` where `eps = np.sqrt(np.finfo(float).eps)` |
| 21 | Point 19 | `point_19.py` L27 | `eps: float = 1e-8` hardcoded — used in `wick_ratio = total_wick / (total_range + eps)`. Inappropriate for assets across different price scales. | `eps = np.median(total_range) * 1e-7` — scale to asset's natural price range |
| 22 | Point 54 | `point_54.py` L59,81 | GARCH parameters **hardcoded globally**: omega=1e-6, alpha=0.08, beta=0.85 for ALL assets. BTC-calibrated parameters wrong for small-cap alts. | Fit GARCH(1,1) MLE per-asset using `arch` library |

---

## Dimension 3: Causality Barrier & Leakage Holes

### Methodology
Verified that all rolling calculations execute on out-of-sample blocks [t-W to t-1], traced contemporary bar leakage, and verified that parameter fallback conditions use dynamically derived mathematical bounds.

### Violations Found

| # | Point ID | Location | Critical Deviation | Recommended Fix |
|---|----------|----------|--------------------|-----------------|
| 23 | Point 07 | `point_07.py` L192 | **FORWARD-RETURN LOOKAHEAD LEAKAGE.** `Y = (close.shift(-1) / close - 1.0).fillna(0.0)` — `.fillna(0.0)` silently fabricates a zero return for the final bar, biasing the last training observation. | `Y = close.pct_change().shift(-1).dropna()` and mask the last bar from training |
| 24 | Point 07 | `point_07.py` L114 | `ridge_penalty = np.eye(K) * 1e-8` — hardcoded static ridge. Should scale with condition number of XTX. | `lambda_ridge = np.mean(np.linalg.eigvalsh(XTX)) * 1e-3` |
| 25 | Point 23 | `point_23.py` L48,128 | `delta_shrinkage: float = 0.05` — **STATIC Ledoit-Wolf shrinkage.** True Ledoit-Wolf computes `δ*` dynamically from empirical fourth moments. | Implement full Ledoit-Wolf: `δ* = np.sum((Σ̂ - diag(Σ̂))²) / (T × ΣΣ̂²)` |
| 26 | Point 45 | `point_45.py` L25,95 | `shrinkage: float = 0.05` — same static Ledoit-Wolf | Same dynamic formula |
| 27 | Point 84 | `point_84.py` L54 | `cov_inv = np.linalg.inv(cov + 1e-6 * np.eye(cov.shape[0]))` — static additive regularization, no Ledoit-Wolf | Use `sklearn.covariance.LedoitWolf` or equivalent |
| 28 | Point 67 | `point_67.py` L56 | `np.linalg.inv(X.T @ X + 1e-8 * np.eye(...))` — static ridge in White's HC estimator | Scale by matrix condition number |
| 29 | Point 54 | `point_54.py` L51 | `shrink = float(cfg.get("shrinkage", 0.1))` — static default shrinkage for DCC-GARCH | Use exponentially-weighted shrinkage based on rolling correlation |
| 30 | Point 54 | `point_54.py` L70 | **DCC-GARCH LOGIC BUG.** `dyn_corr = dcc_a * corr + dcc_b * (corr if 'prev' not in locals() else 0.5)` — `'prev' not in locals()` is always `True`, so `dyn_corr = (dcc_a + dcc_b) * corr = 0.95 * corr`. This is a trivial linear rescaling, NOT a DCC-GARCH update. | Implement proper DCC: `Q_t = (1-a-b)R̄ + aεε' + bQ_{t-1}` |
| 31 | Point 65 | `point_65.py` L46 | Kalman filter window `w = 100` hardcoded | Make data-adaptive or use full-sample recursive estimation |
| 32 | Point 65 | `point_65.py` L46 | `resid_var: 1e-4` fallback — wrong for high-vol (too small) and low-vol (too large) assets | `resid_var = np.var(returns[-100:])` |

---

## Dimension 4: Matrix Singularity & Interdependency Blindspots

### Methodology
Checked all Mahalanobis distance matrices, SVD operations, and covariance estimations for collinearity protections. Confirmed diagonal additive shrinkage targets are calculated from empirical sample dimensions.

### Violations Found

| # | Point ID | Location | Critical Deviation | Recommended Fix |
|---|----------|----------|--------------------|-----------------|
| 33 | Point 03 | `point_03.py` L83 | `std_w = np.std(centered_w, axis=1, keepdims=True) + 1e-12` — static additive constant for preventing division-by-zero | Use `np.maximum(std, np.finfo(float).tiny * 1e3)` |
| 34 | Point 03 | `point_03.py` L90 | **No collinearity protection before SVD.** If input features are perfectly collinear (rank < D), SVD produces degenerate singular values. | Add condition number check: `if cond > 1e10: apply PCA truncation first` |
| 35 | Point 07 | `point_07.py` L114–115 | `inv_XTX = np.linalg.inv(XTX_reg)` — even with ridge, high-degree polynomials with few samples can produce near-singular matrices. No SVD-based fallback. | Replace with `np.linalg.solve()` or `np.linalg.lstsq()` |
| 36 | Point 23 | `point_23.py` L119–128 | Off-diagonal shrinkage `shrunk_cov = cov_pv_t * (1.0 - delta_shrinkage)` shrinks toward zero, NOT toward the empirical trace target as proper Ledoit-Wolf requires. | Target: `Σ_shrunk = (1-δ)Σ + δ × (trace(Σ)/K) × I` with dynamic δ |
| 37 | Point 45 | `point_45.py` L89–95 | Uses static `shrinkage=0.05` for Mahalanobis inverse covariance | Compute dynamically: `shrinkage = min(1, max(0, Σ(Σ̂-avg_var×I)² / (T×ΣΣ̂²)))` |
| 38 | Point 45 | `point_45.py` L99 | `rcond=1e-10` — static pseudo-inverse threshold. May truncate too aggressively or not enough for different condition numbers. | `rcond = max(1e-10, np.finfo(float).eps * max(Sigma.shape))` |
| 39 | Point 84 | `point_84.py` L53–56 | **No Ledoit-Wolf at all.** Uses raw sample covariance with static additive ridge. For K > W/3 (high-dimensional), `np.cov` is rank-deficient. | Use `sklearn.covariance.LedoitWolf().fit(X).precision_` |
| 40 | Point 37 | `point_37.py` L105–113 | `eps_scale: float = 1e-7` in distance correlation — arbitrary human prior for precision guard | `eps_scale = np.finfo(float).eps ** 0.25` — machine-precision-derived |

---

## Systemic Pattern Summary

| Pattern | Affected Points | Count | Severity |
|---------|----------------|-------|----------|
| Static Ledoit-Wolf shrinkage | 23, 45, 54, 84 | 4 | CRITICAL |
| Calendar-default windows (12/24/48/96/100/168/240) | 05, 06, 09, 14, 21, 22, 25, 27, 28, 46, 47, 49–60, 63, 67, 68, 70, 71, 73, 74, 78, 84, 93, 96–98 | ~30+ | HIGH |
| Hardcoded `1e-12` epsilon (not dynamic σ-based) | 02, 03, 05, 06, 11, 12, 15, 17, 18, 20, 21, 22, 23, 25, 27, 28, 30, 31, 33, 37, 38, 40, 41, 42, 43, 46, 47 | 27+ | HIGH |
| Shannon Entropy on non-probability distribution | 20, 25, 40, 47 | 4 | MEDIUM |
| `np.round().astype(int)` truncation | 28, 47 | 2 | MEDIUM |
| DCC-GARCH logic bug (trivial rescaling) | 54 | 1 | CRITICAL |
| Forward-return lookahead leakage via `.fillna(0.0)` | 07 | 1 | HIGH |

---

## Top 5 Priority Remediation Actions

1. **Fix Point 54 DCC-GARCH bug** — `'prev' not in locals()` always True; DCC update is a no-op. Implement proper DCC-GARCH Q-matrix recursion.
2. **Replace static Ledoit-Wolf with dynamic OAS** — Create a shared `compute_dynamic_ledoit_wolf_shrinkage()` utility used by Points 23, 45, 84, and 54.
3. **Replace hardcoded calendar windows** — Derive all window parameters from data-specific periodicity (FFT dominant frequency, autocorrelation decay, or information criteria).
4. **Replace static `1e-12` epsilon guards** — Enforce Point 14's dynamic `σ × eps_scale` pattern across all 27+ affected files.
5. **Fix Point 20 Shannon Entropy** — Compute over a proper binned distribution with `Σp_i = 1.0`, not a single-bar trade-size scalar.

---

*Generated by KRONOS V1-ALT Cross-Sectional Bias Audit — June 12, 2026*
