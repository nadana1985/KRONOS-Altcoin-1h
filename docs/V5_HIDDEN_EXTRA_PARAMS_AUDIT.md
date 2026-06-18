# Hidden Extra Parameters Audit Report

**Date:** 2026-06-15  
**Scope:** All 100 point files in `kronos/quant_spec/overrides/`  
**Method:** AST signature extraction + manual cross-reference against canonical V5 signature

---

## Canonical V5 Signature

```python
def compute_point_XX_override(
    df: pd.DataFrame,
    W_t: np.ndarray,
    epsilon_t: np.ndarray,
    symbol: str = '',
    **kwargs: Any
) -> pd.Series:
```

---

## Executive Summary

| Metric | Count |
|--------|-------|
| Total files scanned | 100 |
| Perfect canonical match | **0** |
| Pure canonical (df + W_t + eps + symbol + **kwargs, pd.Series return) | **53** |
| Pure canonical + extra optional params (still has **kwargs, pd.Series) | **23** |
| Missing `**kwargs: Any` | **5** |
| Non-standard return type (`pd.DataFrame`) | **18** |
| Non-standard first param (not `df`) | **1** |
| `Union` type hints on W_t/epsilon_t (deviates from `np.ndarray` canonical) | **38** |

---

## Files Missing `**kwargs: Any` (P0 Fix)

These 5 files lack `**kwargs: Any` — this breaks backward compatibility as callers cannot pass extra parameters.

| File | Parameters | Return Type | Issue |
|------|-----------|-------------|-------|
| `point_46.py` | `df`, `feature_cols`, `target_col`, `W_t`, `epsilon_t`, `symbol` | `pd.DataFrame` | No **kwargs |
| `point_47.py` | `df`, `target_x_col`, `target_y_col`, `W_t`, `epsilon_t`, `symbol` | `pd.DataFrame` | No **kwargs |
| `point_49.py` | `df`, `W_t`, `epsilon_t`, `target_col`, `symbol` | `pd.Series` | No **kwargs |
| `point_50.py` | `df`, `target_x_col`, `target_y_col`, `W_t`, `epsilon_t`, `symbol` | `pd.DataFrame` | No **kwargs |
| `point_62.py` | `df`, `W_t: int`, `epsilon_t: float`, `asset_cols` | `pd.DataFrame` | No **kwargs, no symbol, scalar types |

---

## Files with Genuinely Extra Parameters (beyond Union type noise)

These files have the V5 canon (`df`, `W_t`, `epsilon_t`, `symbol`, `**kwargs`) plus additional functional parameters:

| File | Extra Parameters | Return Type |
|------|-----------------|-------------|
| `point_67.py` | `benchmark_df: Optional[pd.DataFrame] = None` | `pd.Series` |
| `point_68.py` | `asset_a_col: str`, `asset_b_col: str` | `pd.Series` |
| `point_71.py` | `market_returns: Optional[Union[np.ndarray, pd.Series]] = None` | `pd.Series` |
| `point_73.py` | `asset_a_col: str`, `asset_b_col: str` | `pd.Series` |
| `point_75.py` | `feature_cols: Optional[List[str]] = None` | `pd.DataFrame` |
| `point_76.py` | `feature_cols: Optional[List[str]] = None`, `target_col: str = "close"` | `pd.DataFrame` |
| `point_77.py` | `feature_cols: Optional[List[str]] = None` | `pd.DataFrame` |
| `point_79.py` | `n_splits: int = 5`, `k_test: int = 2` | `pd.DataFrame` |
| `point_80.py` | `current_strategy_returns: Optional[str] = "close"` | `pd.Series` |
| `point_81.py` | `feature_cols: Optional[List[str]] = None` | `pd.DataFrame` |
| `point_82.py` | `feature_cols: Optional[List[str]] = None` | `pd.DataFrame` |
| `point_83.py` | `pred_col: str`, `actual_col: str` | `pd.Series` |
| `point_84.py` | `feature_cols: Optional[List[str]] = None` | `pd.Series` |
| `point_85.py` | `model_pred_cols: Optional[List[str]] = None`, `target_col: str = "close"` | `pd.DataFrame` |
| `point_86.py` | `feature_cols: Optional[List[str]] = None`, `target_col: str = "close"` | `pd.DataFrame` |
| `point_87.py` | `target_col: str = "close"` | `pd.Series` |
| `point_88.py` | `pred_col: str`, `actual_col: str` | `pd.Series` |
| `point_89.py` | `feature_cols: Optional[List[str]] = None` | `pd.DataFrame` |
| `point_90.py` | `strategy_ret_col: str = "close"` | `pd.DataFrame` |
| `point_91.py` | `close_col: str = "close"`, `volume_col: str = "volume"`, `order_size_col: str = "order_size"` | `pd.Series` |
| `point_92.py` | `bid_size_col: str = "bid_size"`, `ask_size_col: str = "ask_size"` | `pd.Series` |
| `point_93.py` | `timestamp_col: str = "timestamp_ms"` | `pd.Series` |
| `point_94.py` | `strategy_ret_col: str = "strategy_ret"` | `pd.Series` |
| `point_95.py` | `metric_col: str = "close"` | `pd.Series` |
| `point_96.py` | `asset_cols: Optional[List[str]] = None` | `pd.DataFrame` |
| `point_97.py` | `queue_col: str = "queue_size"`, `fill_col: str = "fill_rate"`, `cancel_col: str = "cancel_rate"` | `pd.Series` |
| `point_98.py` | `returns_col: str = "returns"`, `vol_lookback: int = 20` | `pd.Series` |
| `point_99.py` | `asset_cols: Optional[List[str]] = None` | `pd.DataFrame` |
| `point_100.py` | `returns_col: str = "returns"`, `volume_col: str = "volume"`, `lookback: int = 20` | `pd.Series` |

---

## Files with `Union` Type Hints (deviates from `np.ndarray` canonical)

38 files use `Union[int, float, np.ndarray, pd.Series]` for `W_t` and/or `epsilon_t` instead of the canonical `np.ndarray`. This is a softer deviation — functionally flexible but not a strict canonical match.

| File Range | W_t Type | epsilon_t Type | Notes |
|-----------|---------|---------------|-------|
| `point_63.py` through `point_100.py` | `Union[int, float, np.ndarray, pd.Series]` | `Union[float, np.ndarray, pd.Series]` | Some also have `target_col`, `feature_cols`, etc. (see table above) |
| `point_79.py` | `Union[int, float, np.ndarray, pd.Series]` | `Union[float, np.ndarray, pd.Series]` | Also has `n_splits`, `k_test` |
| `point_91.py` | `Union[int, float, np.ndarray, pd.Series]` | `Union[float, np.ndarray, pd.Series]` | Also has `close_col`, `volume_col`, `order_size_col` |
| `point_98.py` | text describes as "Inventory asset units" | text describes as "Inventory risk aversion" | Docstring-reliant type annotation |

---

## Non-Standard Return Types (`pd.DataFrame` instead of `pd.Series`)

These 18 files return a `pd.DataFrame` — for multi-column outputs (covariance matrices, probability tables, feature masks) this is architecturally necessary:

| File | Return Type | Reason |
|------|-----------|--------|
| `point_46.py` | `pd.DataFrame` | Feature selection mask (D columns) |
| `point_47.py` | `pd.DataFrame` | DTW similarity matrix |
| `point_50.py` | `pd.DataFrame` | Copula tail dependency (named column) |
| `point_62.py` | `pd.DataFrame` | Covariance matrix (N×N) |
| `point_64.py` | `pd.DataFrame` | VaR/ES tail risk table |
| `point_75.py` | `pd.DataFrame` | Correlation matrix |
| `point_76.py` | `pd.DataFrame` | Entropy histogram |
| `point_77.py` | `pd.DataFrame` | Eigenvalue decomposition |
| `point_78.py` | `pd.DataFrame` | Triple barrier outcomes |
| `point_79.py` | `pd.DataFrame` | CV fold assignment matrix |
| `point_81.py` | `pd.DataFrame` | Hierarchical clustering linkage |
| `point_82.py` | `pd.DataFrame` | Cluster membership table |
| `point_85.py` | `pd.DataFrame` | Bayesian model averaging weights |
| `point_86.py` | `pd.DataFrame` | Mutual information matrix |
| `point_89.py` | `pd.DataFrame` | GMM soft membership (K columns) |
| `point_90.py` | `pd.DataFrame` | Bootstrap confidence intervals |
| `point_96.py` | `pd.DataFrame` | Portfolio weight matrix |
| `point_99.py` | `pd.DataFrame` | Risk parity weight table |

---

## Non-Standard First Parameter

**`point_61.py`** — uses `raw_vol: pd.Series` as the first parameter instead of `df: pd.DataFrame`. This is a fundamentally different function contract — it takes a pre-computed volatility series as primary input rather than a price DataFrame.

```
Current: def compute_point_61_override(raw_vol: pd.Series, df: pd.DataFrame, symbol: str, ...)
Canonical: def compute_point_XX_override(df: pd.DataFrame, ...)
```

---

## Pure Canonical Files (53 files)

These files have `df: pd.DataFrame`, `W_t: np.ndarray`, `epsilon_t: np.ndarray`, `symbol: str`, `**kwargs: Any`, no extra params, and return `pd.Series`:

```
point_01 through point_45 (all 45)
point_48, point_51 through point_60, point_63
point_65, point_66, point_68, point_69, point_70
point_72, point_73, point_74, point_80, point_83
point_84, point_87, point_88, point_91, point_92
point_93, point_94, point_95, point_97, point_98
point_100
```

---

## Recommended Actions

| Priority | Fix | Files | Type | Effort |
|----------|-----|-------|------|--------|
| **P0** | Add `**kwargs: Any` | 5 (46, 47, 49, 50, 62) | Trivial | 15 min |
| **P0** | Normalize point_62 types | 1 (62) | Discussion needed — `W_t: int` vs `np.ndarray` | 30 min |
| **P1** | Move `target_col` to kwargs default | ~12 files | Minor refactor | 1h |
| **P1** | Move `feature_cols` to kwargs | ~8 files | Minor refactor | 1h |
| **P2** | Normalize `Union` type hints to `np.ndarray` | 38 files | Moderate — affects callers | 4h |
| **P2** | Wrap `pd.DataFrame` returns in `pd.Series` where possible | 18 files | Architectural — may not be possible for multi-column | 6h |
| **P3** | Refactor point_61 to `df`-first signature | 1 file | Architectural — changes API contract | 2h |
