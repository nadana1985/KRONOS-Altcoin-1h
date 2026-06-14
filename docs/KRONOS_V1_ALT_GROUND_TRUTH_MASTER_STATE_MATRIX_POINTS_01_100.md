# KRONOS V1-ALT: Ground-Truth Master State Matrix (Points 01–100)
### Authoritative Source of Truth — Direct Codebase Extraction
**Generated:** June 13, 2026 | **Methodology:** Static scan of all `point_XX.py` modules + `utils.py`  
**Status:** Authoritative — overrides all prior documentation

---

## Matrix 1: Points 01–50 — Parameter, Microstructure & Transformation Bias

| Point | Canonical Algorithm Name | Market Force Isolated | Input Dependencies | Transport Type | Causality (t-1) |
|-------|--------------------------|----------------------|--------------------|----------------|-----------------|
| **01** | Dynamic Quantile Veto | Static threshold rejection of weak signals | `df['close']`, `W_t` (lookback), `quantile` | `Dict` / `float` | ✅ `sliding_window_view` + `[:-1]` truncation |
| **02** | Dynamic Volatility-Scaled Lookback ($W_t$) | Fixed calendar-time lookback windows | `df['close']`, `W_base`, `gamma`, `epsilon` | `int` / `pd.Series` | ✅ `shift(1)` log-returns for relative vol |
| **03** | SVD-Based Orthogonal Bottleneck Compression | Feature dimension inflation / multicollinearity | `neural_vector` / `X_matrix`, `n_components`, `noise_std` | `np.ndarray` / `Dict` | ✅ Operates on historical matrix slice |
| **04** | Strict Rolling Percentile Rank Transform | Manual linear multiplier bias | `signal` (Series), `W` (window), `warmup_rank` | `pd.Series` | ✅ `sliding_window_view` + `[:-1]` strict causality |
| **05** | Synthetic Quote Volume-Imbalance Aggregation | Calendar-time rigidity in data blocks | `df['volume']`, `target_multiplier`, `min/max_window` | `int` | ✅ Backward cumulative scan |
| **06** | Continuous Amihud Decay Adjuster | Discrete liquidity filtering | `df['close','open','volume']`, `window`, `lambda_decay` | `float` | ✅ `.tail(window)` backward scan |
| **07** | GP Evolved Parsimonious Polynomial Mapping | Unverified arbitrary mathematical indicators | `X`, `y`, `max_degree`, `alpha_parsimony` | `Dict` | ✅ BIC-penalized backward OLS |
| **08** | EMD Wavelet Alignment Engine ($\Lambda_t$) | Hardcoded lookback scaling ratios | `df['close']`, `W`, `n_cycles`, `epsilon` | `Dict` / `float` | ✅ Hanning-tapered FFT on historical |
| **09** | ATR-Weighted Volatility Bandwidths | Discrete key level bandwidths (fixed % bands) | `df['high','low']`, `W`, `kappa`, `min/max_band` | `float` | ✅ Rolling ATR on historical bars |
| **10** | Systemic Timestamp Latency Truncation | Sessional latency / stale bar contamination | `df['timestamp']`, `base_latency_ms`, `W` | `Dict` | ✅ Inter-bar gap diff analysis |
| **11** | Volume-Synchronized Exponential Smoothing (VSES) | Arbitrary EWM smoothing span bias | `df['close','volume']`, `base_alpha`, `W`, `min/max_alpha` | `float` | ✅ Numba recursive EWM on historical |
| **12** | Continuous Variance Mixture Z-Scores | Binary volatility regime boundaries | `df['close']`, `short_window`, `long_window` | `float` | ✅ `shift(1)` log-return variance ratio |
| **13** | Trade-Intensity Weighted Imbalance (OFI) | Fixed order flow proxy splits | `df['taker_buy_volume','volume','trade_count']`, `W` | `float` | ✅ Backward rolling window |
| **14** | Numerical Standard Deviation Precision Scale ($\epsilon_t$) | Hardcoded epsilon guards (static 1e-12) | `df['close']`, `W`, `scale`, `min/max_eps` | `float` | ✅ Rolling σ on historical returns |
| **15** | Skewness-Weighted Asymmetric Barriers | Symmetric path-risk target boundaries | `df['close']`, `phi_base`, `skew_window` | `Dict` | ✅ `shift(1)` skewness + σ computation |
| **16** | Gaussian Kernel Density Estimation (KDE) | Volume-at-price fixed discretization | `df['close','volume']`, `n_levels`, `bandwidth_factor` | `Dict` | ✅ Historical window KDE construction |
| **17** | Corwin-Schultz High-Low Range Spread Estimator | Constant spread assumptions | `df['high','low']`, `W`, `min_periods` | `float` | ✅ Two-bar backward range analysis |
| **18** | Logarithmic Volume Z-Score Normalization | Linear volume impact scaling | `df['volume']`, `W`, `min_periods` | `float` | ✅ Rolling log-volume backward window |
| **19** | Rolling Non-Parametric Beta-CDF Mapping | Static wick prominence scaling | `df['high','low','open','close']`, `alpha`, `beta`, `W` | `float` | ✅ Beta CDF on historical wick ratio |
| **20** | Normalized Shannon Count Entropy | Trade-count uniform weighting | `df['volume','trade_count']`, `W`, `n_bins` | `float` | ✅ Backward histogram entropy |
| **21** | Amihud Illiquidity Volume Impact Proxy | Order book depth ignorance | `df['close','volume']`, `W`, `min_periods` | `float` | ✅ `shift(1)` return / volume ratio |
| **22** | Spread-Weighted Directional Delta Absorption | Linear bid-ask absorption scaling | `df['taker_buy_volume','volume','high','low','close','spread']`, `W` | `float` | ✅ Directional weight on historical |
| **23** | Eigenvalue-Driven Covariance Weighting | Equal-weighted divergence indices | `df['close','volume']`, `W`, `min_periods` | `float` | ✅ PCA on historical return-volume matrix |
| **24** | Fractionally Differenced OFI (FDOFI) | Linear OFI persistence / stationarity loss | `ofi_series`, `d`, `max_lags` | `pd.Series` | ✅ Binomial-weighted backward convolution |
| **25** | Information-Entropy Adaptive Memory Half-Life | Static S/R memory decay parameters | `df['volume']`, `base_lambda`, `W`, `min_periods` | `float` | ✅ Backward Shannon entropy of counts |
| **26** | Continuous Cauchy Proximity Kernel | Linear proximity modeling to key levels | `distance`, `gamma`, `ATR_scale` | `float` | ✅ Cauchy kernel on historical distance |
| **27** | Power-Law Slicing Exponent Estimator (Hill MLE) | Static order slicing metrics | `df['close']`, `k`, `W`, `min_periods` | `float` | ✅ Hill estimator on historical returns |
| **28** | Hurst-Adaptive Profile Lifespans | Homogeneous volume profile lifespans | `df['close']`, `base_lookback`, `W`, `min/max_lb` | `int` | ✅ R/S Hurst on historical returns |
| **29** | Non-Parametric Kendall's Tau Momentum Exhaustion | Linear trend-exhaustion proxies | `df['close']`, `W`, `min_periods` | `float` | ✅ Concordant/discordant pairs on historical |
| **30** | HDBSCAN-Density Liquidity Clustering | Sessional liquidity cluster rigidities | `df['close','volume']`, `min_cluster_size`, `W` | `float` | ✅ Density clustering on historical data |
| **31** | Causal Welford-Driven One-Pass Adaptive Standardizer | Static z-score stationarity bias | `signal` (Series), `W`, `min_periods` | `pd.Series` | ✅ Expanding-window one-pass variance |
| **32** | Causal Hanning-Tapered Rolling DFT Filter | Fourier spectral leakage / ringing | `signal` (Series), `W`, `n_harmonics` | `pd.Series` | ✅ Hanning-tapered FFT on historical |
| **33** | Continuous Logistic Sigmoid Scale Transform | Integer level quantization atrophy | `signal` (Series), `W`, `center`, `steepness` | `pd.Series` | ✅ Rolling MAD centering on historical |
| **34** | Causal MODWT Daubechies (db4) Filter Matrix | High-pass wavelet phase distortion | `signal` (Series), `levels`, `wavelet` | `Dict` | ✅ MODWT on historical window |
| **35** | Causal Purged and Embargoed Cross-Validation | Overlapping label autocorrelation smearing | `n_samples`, `horizon`, `embargo`, `n_splits` | `pd.DataFrame` | ✅ Purge boundary = t + horizon + embargo |
| **36** | Ornstein-Uhlenbeck Stochastic Bridging | Symmetric missing data imputation | `df['close']`, `gap_indices`, `theta`, `sigma_scale` | `pd.Series` | ✅ OU process fills gaps from historical μ |
| **37** | Causal Rolling Distance Correlation Matrix | Pearson correlation collinearity failures | `df['close']`, `W`, `min_periods` | `Dict` | ✅ Distance covariance on historical |
| **38** | Microstructural Variance Trajectory Isolator | Variance suppression via lag-eliminated averages | `df['close']`, `W`, `min_periods` | `float` | ✅ Raw unsmoothed geometric returns |
| **39** | DFT Dominant Cycle Extraction | Rigid sessional periodicity mapping | `df['volume']`, `W`, `min/max_freq` | `int` | ✅ FFT power spectrum on historical volume |
| **40** | Causal Intra-Bar Volume Density Weighting | Linear rescaling of incomplete bars | `df['volume']`, `time_elapsed_pct`, `W` | `float` | ✅ Empirical CDF on historical density |
| **41** | Dynamic Time Warping (DTW) Metric Alignment | Fixed lookback phase shift assumptions | `series_a`, `series_b`, `max_shift` | `int` | ✅ Phase-shift search on historical series |
| **42** | Variance-Stabilized Normalized Range Estimator | Uniform high-low range truncation | `df['high','low']`, `W`, `min_periods` | `float` | ✅ Rolling range/σ on historical |
| **43** | Multiresolution Wavelet Decomposition | Multi-timeframe integration redundancy | `signal` (Series), `levels`, `min_periods` | `Dict` | ✅ Haar decomposition on historical |
| **44** | Information-Weighted Rolling Operators | Unweighted rolling operator averaging | `series`, `entropy_series`, `W`, `min_periods` | `float` | ✅ Entropy-weighted historical average |
| **45** | Asymmetric Copula-Based Dependent Transforms | Symmetric volume-price drift adjustments | `df['close','volume']`, `W`, `min_periods` | `float` | ✅ Rank-transformed Gumbel copula on historical |
| **46** | Cross-Sectional Information-Gain Feature Selection | Static feature selection / equal weighting | `X_features`, `y_target`, `W`, `top_k` | `pd.DataFrame` | ✅ Mutual information on historical [t-W:t-1] |
| **47** | Rolling Non-Parametric DTW Alignment Matrix | Fixed lookback phase shift across assets | `X_matrix`, `W`, `max_shift` | `pd.DataFrame` | ✅ Pairwise DTW on historical windows |
| **48** | Localized Adaptive Hull Wavelet Trend Extractor | Static trend smoothing / HMA lag | `df['close']`, `W_t`, `Lambda_t`, `epsilon_t` | `pd.Series` | ✅ HMA × wavelength on historical |
| **49** | Asymmetric Sign-Information Log Scale Normalizer | Symmetric semi-variance treatment | `df['close']`, `W_t`, `epsilon_t`, `lambda_asym` | `pd.Series` | ✅ Directional semi-variance on [t-W:t-1] |
| **50** | Cross-Asset Conditional Copula Dependency Matrix | Linear correlation-only dependency | `X_matrix`, `W_t`, `Lambda_t`, `lower_tail_alpha` | `pd.DataFrame` | ✅ Clayton copula on historical [t-W:t-1] |

---

## Matrix 2: Points 51–100 — Volatility, Statistical Robustness, ML Hygiene & Execution

| Point | Canonical Algorithm Name | Market Force Isolated | Input Dependencies | Transport Type | Causality (t-1) |
|-------|--------------------------|----------------------|--------------------|----------------|-----------------|
| **51** | GARCH(1,1) Conditional Volatility | Volatility clustering feedback ignorance | `df['close']`, `omega`, `alpha`, `beta`, `W` | `float` | ✅ Recursive σ² on historical returns |
| **52** | Downside Semi-Volatility | Symmetric volatility treatment | `df['close']`, `W`, `min_periods` | `float` | ✅ Negative-return-only variance on historical |
| **53** | Amihud-Adjusted Realized Volatility | Relative spread-volume volatility distortions | `df['close','volume']`, `W`, `lambda_ill` | `float` | ✅ Base vol × Amihud exponential adjustment |
| **54** | GARCH + DCC Multi-Asset Volatility Matrix | Homoskedastic multi-asset volatility matrices | `df['close']`, `omega`, `alpha`, `beta`, `W` | `float` | ✅ GARCH(1,1) + DCC correlation on historical |
| **55** | High-Frequency Integrated Variance Proxy | Temporal volatility resolution loss | `df['close']`, `count`, `W` | `float` | ✅ RV × intensity scaling on historical |
| **56** | Beta-Neutralized Residual Volatility | Beta-contaminated systematic risk | `local_returns`, `market_returns`, `W` | `float` | ✅ Rolling β residual on historical |
| **57** | Bid-Ask Filtered Rogers-Satchell Volatility | Microstructure noise in volatility | `df['open','high','low','close']`, `W`, `spread_proxy` | `float` | ✅ RS vol filtered by spread on historical |
| **58** | DFA Volatility Scaling | Linear trend volatility normalization | `df['close']`, `W`, `scale` | `float` | ✅ Box-detrend DFA fluctuation on historical |
| **59** | Hurst Exponent Adaptive Memory | Symmetric volatility memory spans | `df['close']`, `W`, `min_periods` | `float` | ✅ R/S Hurst on historical returns |
| **60** | Realized Kernel + Jump Component Decomposition | Volatility jump discontinuity ignorance | `df['close']`, `W`, `jump_threshold` | `Dict` | ✅ Bipower variation on historical returns |
| **61** | EVT/GPD Tail Risk Adjustment | Normal distribution assumptions | `df['close']`, `threshold_q`, `W` | `float` | ✅ GPD scale on historical exceedances |
| **62** | Ledoit-Wolf Shrinkage Covariance Estimation | Stationary covariance matrices | `df`, `W`, `shrinkage_alpha` | `pd.DataFrame` | ✅ Shrinkage estimator on historical |
| **63** | Quantile Transform Mapping | Absolute value normalization (min-max) | `values`, `W`, `clip_min/max` | `float` | ✅ Empirical CDF rank → normal on historical |
| **64** | Rolling VaR & Expected Shortfall | Symmetric risk quantification | `df['close']`, `confidence`, `W` | `Dict` | ✅ Historical simulation on backward window |
| **65** | Kalman-Filter Dynamic AR Parameters | Stationary autoregressive parameters | `df['close']`, `ar_order`, `process_noise`, `W` | `Dict` | ✅ Kalman state update on historical |
| **66** | Huber Robust Mean | Mean outlier sensitivity | `returns`, `c` (tuning) | `float` | ✅ Iterative reweighted mean on historical |
| **67** | White's Heteroskedastic SE Estimator | Homoskedastic error term assumptions | `X_matrix`, `residuals` | `np.ndarray` | ✅ HC sandwich estimator on historical |
| **68** | Rolling Spearman's Rho | Linear stationarity of asset correlation | `series_a`, `series_b`, `W` | `float` | ✅ Rank correlation on historical window |
| **69** | Rolling Fisher Skewness | Symmetric return distribution assumption | `df['close']`, `W`, `min_periods` | `float` | ✅ Third moment on historical returns |
| **70** | Rolling Fisher Excess Kurtosis | Heavy-tail excess kurtosis ignorance | `df['close']`, `W`, `min_periods` | `float` | ✅ Fourth moment on historical returns |
| **71** | Kalman-Filter Dynamic Beta | Static beta systematic risk scaling | `local_returns`, `market_returns`, `process_noise`, `W` | `Dict` | ✅ Kalman β state on historical |
| **72** | Hill's Tail Index Estimator | Parametric tail distribution assumptions | `returns`, `k`, `W`, `tail` | `float` | ✅ Hill MLE on historical exceedances |
| **73** | Rolling Johansen Trace Test Proxy | Stationary cointegration arrays | `series_a`, `series_b`, `W`, `lag` | `Dict` | ✅ Residual unit-root test on historical |
| **74** | CUSUM Structural Break Detector | Structural break ignorance | `returns`, `W`, `critical_value` | `Dict` | ✅ Cumulative sum on historical residuals |
| **75** | Variance Inflation Factor (VIF) Filtering | Multicollinear feature dependency | `X_matrix`, `feature_names` | `Dict` | ✅ Regression R² on historical features |
| **76** | Mutual Information Feature Weighting | Unsupervised feature clustering arbitrary weighting | `features`, `target`, `n_bins` | `pd.Series` | ✅ MI on historical joint distribution |
| **77** | PCA Distance Projections | Equal component weights in clustering | `X_matrix`, `n_components` | `Dict` | ✅ SVD projection on historical data |
| **78** | Volatility-Symmetric Barrier Labels | Symmetric target labeling loss boundaries | `returns`, `phi`, `W`, `horizon` | `Dict` | ✅ Forward return against backward σ barriers |
| **79** | Combinatorial Purged Cross-Validation | Point-in-time prediction evaluation leakage | `n_samples`, `n_blocks`, `k_test`, `horizon`, `embargo` | `list` | ✅ Combinatorial purge boundary enforcement |
| **80** | Deflated Sharpe Ratio | Model selection via inflated Sharpe metrics | `sharpe`, `n_trials`, `t`, `skew`, `kurt` | `float` | ✅ Bailey et al. DSR on historical |
| **81** | MST Correlation Network Pruning | Overfitting to noisy multi-asset networks | `correlation_matrix`, `threshold` | `Dict` | ✅ Prim's MST on historical correlation |
| **82** | Causal Lagged Cross-Sectional Priors | Non-causal cross-sectional information leakage | `local_feature`, `cross_features`, `lag` | `pd.DataFrame` | ✅ Explicit `.shift(lag)` enforcement |
| **83** | Information-Weighted Loss Training | Homogeneous error term weights in loss | `predictions`, `actuals`, `information_weights` | `float` | ✅ Entropy-weighted loss on historical |
| **84** | Mahalanobis Distance Metric | Unbalanced spatial density clustering | `x`, `y`, `cov_inv` | `float` | ✅ Scale-invariant covariance distance |
| **85** | Bayesian Model Averaging Ensemble | Equal-weighted neural model voting | `model_likelihoods`, `prior_weights` | `list` | ✅ Posterior weight update from historical |
| **86** | mRMR Feature Selection | Information-theoretic feature redundancy | `features`, `target`, `n_features` | `list` | ✅ Greedy MI relevance - redundancy on historical |
| **87** | LOESS Local Polynomial Regression | Stationary linear model projections | `x`, `y`, `x_pred`, `span`, `degree` | `float` | ✅ Tricube-weighted regression on historical |
| **88** | Asymmetric Linex Loss Function | Symmetrical model evaluation loss functions | `errors`, `asymmetry` | `float` | ✅ Exponential asymmetry penalty on historical |
| **89** | GMM Soft Membership States | Rigid sessional state categorizations | `X_matrix`, `n_components`, `max_iter` | `Dict` | ✅ K-means + soft distance on historical |
| **90** | Monte Carlo Deflated Sharpe Paths | Point-in-time predictive validation | `returns`, `n_paths`, `n_trials`, `confidence` | `Dict` | ✅ Block bootstrap + DSR on historical |
| **91** | OS-Agnostic Path Resolution | OS-dependent directory path configurations | `env_var`, `fallback_path`, `relative_segments` | `str` | N/A (infrastructure) |
| **92** | Adaptive Shard Size Allocation | Static compute shard sizes | `base_shard`, `min/max_shard`, `safety_factor` | `int` | N/A (infrastructure) |
| **93** | Latency Slippage Modifier | Zero execution latency assumptions | `signal_price`, `volatility`, `latency_bars`, `base_slippage_bps` | `Dict` | ✅ σ√Δt model on current state |
| **94** | Dynamic Execution Cost Model | Constant execution fee scaling | `base_fee_bps`, `spread`, `order_size_usd`, `volume_usd` | `Dict` | ✅ Spread + impact cost on current state |
| **95** | TWAP Execution Price Model | Point-in-time executions | `bar_opens`, `bar_closes`, `n_slices`, `spread` | `Dict` | ✅ Linear intra-bar interpolation |
| **96** | Minimum Variance Portfolio Sizing | Uniform liquidation correlation assumptions | `cov_matrix`, `min/max_weight` | `np.ndarray` | ✅ Σ⁻¹ weighting on historical covariance |
| **97** | Jensen's Alpha Performance Attribution | Uniform performance attributions | `returns`, `market_returns`, `risk_free_rate`, `W` | `float` | ✅ α = R_p - [R_f + β(R_m - R_f)] on historical |
| **98** | Rolling Engle-Granger Cointegration | Equal cointegration lifespans | `series_a`, `series_b`, `W`, `lag` | `Dict` | ✅ Residual ADF test on historical |
| **99** | Dynamic Risk Parity Weighting | Static risk budgeting bias | `cov_matrix`, `risk_budget` | `np.ndarray` | ✅ Inverse-vol targeting on historical |
| **100** | Impact-Aware Position Sizing | Non-adaptive execution sizing bias | `target_risk_usd`, `volatility`, `spread`, `volume_usd`, `lambda_impact` | `Dict` | ✅ Vol × impact-adjusted sizing on current state |

---

## Point ID Integrity Audit

### MISSING: **NONE**
All 100 point IDs (01–100) have corresponding `point_XX.py` files with implemented code.

### ORPHANED: **NONE**
All 100 point IDs are assigned to a file and contain a `compute_point_XX_override` adapter.

### DUPLICATED: **NONE** (with 6 structurally-close pairs that are mathematically orthogonal)
No two points perform identical mathematical transformations.

---

## Structurally-Close Pair Analysis (Orthogonality Verification)

| Pair | Point A | Point B | Why They Differ |
|------|---------|---------|-----------------|
| **A** | P21 — Amihud Illiquidity Proxy | P53 — Amihud-Adjusted Volatility | P21 computes the raw illiquidity metric; P53 uses it as an exponential multiplier on realized vol |
| **B** | P29 — Kendall's Tau | P50 — Clayton Copula | P29 outputs raw τ as a momentum exhaustion score; P50 uses τ as a pseudo-observation input to Clayton copula for tail dependency |
| **C** | P39 — DFT Dominant Cycle | P08 — EMD Wavelet Alignment | P39 extracts dominant cycle from **volume** FFT; P08 extracts dominant cycle from **price** Hanning-DFT → different signals, different downstream usage (Λ_t) |
| **D** | P41 — DTW Metric Alignment | P47 — DTW Alignment Matrix | P41 is pairwise series phase-shift; P47 is a full cross-asset alignment matrix — different scope, different output type |
| **E** | P45 — Gumbel Copula | P50 — Clayton Copula | Gumbel captures **upper tail** dependence; Clayton captures **lower tail** dependence — complementary copula families |
| **F** | P49 — Asymmetric Semi-Variance | P52 — Downside Semi-Volatility | P49 normalizes as log-ratio (σ_down/σ_up); P52 computes raw downside semi-volatility as a standalone risk metric |
| **G** | P38 — Microstructural Variance | P49 — Asymmetric Semi-Variance | P38 isolates **raw unsmoothed** variance; P49 decomposes into **directional** semi-variances — different decomposition axes |

---

## Orphaned Utils Report

The following functions are defined in `kronos/quant_spec/overrides/utils.py` but are **NOT imported by any `point_XX.py` override module**:

### Truly Orphaned (No caller in any point file)

| Function | Intended Point | Status | Notes |
|----------|---------------|--------|-------|
| `rolling_percentile_rank()` | — | ⚠️ **Orphaned** | P04 implements its own `compute_strict_rolling_percentile_rank` inline; this generic version is unused |
| `compute_atr_bandwidth()` | P09 | ⚠️ **Orphaned** | P09 implements ATR bandwidth inline without importing this |
| `compute_volume_synced_alpha()` | P11 | ⚠️ **Orphaned** | P11 implements VSES alpha inline |
| `compute_parkinson_vol()` | — | ⚠️ **Orphaned** | Parkinson vol estimator never imported by any point file |
| `compute_yang_zhang_vol()` | P42 (described) | ⚠️ **Orphaned** | P42 implements variance-stabilized range, not Yang-Zhang vol; this function is unused |
| `compute_garman_klass_vol()` | — | ⚠️ **Orphaned** | GK vol estimator never imported by any point file |
| `compute_mad_vol()` | P63 (partial) | ⚠️ **Orphaned** | P63 uses `compute_quantile_transform`; MAD vol is unused |
| `compute_dynamic_epsilon()` | P14 (described) | ⚠️ **Orphaned** | P14 implements epsilon scaling inline |
| `compute_adaptive_cycle_window()` | P08 | ⚠️ **Orphaned** | P08 implements EMD cycle extraction inline |
| `compute_shannon_entropy_from_series()` | P20 | ⚠️ **Orphaned** | P20 implements entropy inline; this generic helper is unused |
| `compute_hull_moving_average()` | P48 | ⚠️ **Orphaned** | P48 implements HMA + wavelet inline without importing this |
| `get_purged_embargo_indices()` | P35/P79 | ⚠️ **Orphaned** | P35 and P79 implement purging logic inline |
| `compute_hill_tail_index()` | P72 | ⚠️ **Orphaned** | P72 implements Hill estimator inline |

### Internal-Only (Used by other utils functions, not by point files)

| Function | Used By | Status |
|----------|---------|--------|
| `compute_rogers_satchell_vol()` | `compute_yang_zhang_vol()`, `compute_bidask_filtered_rs_vol()` | 🔧 Internal utility |
| `compute_amihud_illiq()` | `compute_amihud_adjusted_vol()` | 🔧 Internal utility |
| `compute_close_to_close_vol()` | Multiple volatility points (51, 53–55, 58, 60, 61) | ✅ **Widely used** |

### Summary

- **13 functions** in `utils.py` are truly orphaned (never imported by any `point_XX.py`)
- **2 functions** are internal utilities used only by other `utils.py` functions
- **37 functions** are actively imported and used by one or more point modules
- **Total utils functions:** ~52

---

## Orphaned Utils Recommendations

1. **Delete** `rolling_percentile_rank`, `compute_atr_bandwidth`, `compute_volume_synced_alpha`, `compute_parkinson_vol`, `compute_yang_zhang_vol`, `compute_garman_klass_vol`, `compute_mad_vol`, `compute_dynamic_epsilon`, `compute_adaptive_cycle_window`, `compute_shannon_entropy_from_series`, `compute_hull_moving_average`, `get_purged_embargo_indices`, `compute_hill_tail_index` — all 13 are dead code.
2. **Keep** `compute_rogers_satchell_vol` and `compute_amihud_illiq` as internal utilities if their parent functions are retained.
3. **Audit** whether P42, P08, P14, P48, P72 should import from `utils.py` instead of duplicating logic inline (consistency improvement, not a bug).

---

## Group Taxonomy (Canonical)

| Group | Points | Theme |
|-------|--------|-------|
| **Group 1** | 01–15 | Parameter & Threshold Heuristics |
| **Group 2** | 16–30 | Microstructure & Order Flow Proxies |
| **Group 3** | 31–45 | Mathematical Transformation Bias |
| **Group 4A** | 46–50 | Deep Microstructure / Adaptive Physics (Sovereign Layer) |
| **Group 5** | 51–60 | Volatility Estimation & Decomposition |
| **Group 6** | 61–70 | Statistical Robustness & Tail Risk |
| **Group 7** | 71–80 | ML Hygiene, Feature Selection & Validation |
| **Group 8** | 81–90 | Portfolio Construction & Risk Management |
| **Group 9** | 91–100 | Operational & Execution Modeling |

---

*This document is the authoritative source of truth for the KRONOS V1-ALT framework architecture. All prior matrices should be reconciled against this ground-truth extraction.*
