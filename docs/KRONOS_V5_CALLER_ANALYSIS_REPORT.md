# KRONOS V5 — Complete Caller Analysis & Risk Matrix

**Date:** 2026-06-15
**Scope:** All 100 `compute_point_XX_override` functions in `kronos/quant_spec/overrides/`

---

## Executive Summary

| Metric | Count |
|--------|:-----:|
| Total point files | 100 |
| Points with **external callers** (live code) | ~30 |
| Points called **only in smoke tests / `__main__`** | ~70 |
| Points with **V5 canonical signature** | ~56 |
| Callers using **old raw_value-based signature** | ~20 (inconsistent) |
| Callers using **V5 canonical signature** | 0 |
| **Signature mismatch risk** | **HIGH** |

---

## Dispatch Architecture

The `BiasOverrideEngine` (`kronos/quant_spec/bias_override_engine.py`) is a **gating layer only** — it decides whether to use a raw value or an override value. It does **NOT** call `compute_point_XX_override` functions in its main path.

Instead, **individual call sites** import and call specific override functions directly using their specific signatures:

```
                   ┌─────────────────────────────────────┐
                   │      reversal_signature_miner.py     │  ← imports 18 points directly
                   │      (production mining pipeline)    │
                   └─────────────────────────────────────┘
                                     │
                   ┌─────────────────────────────────────┐
                   │      structural_engine.py            │  ← imports 5 points directly
                   │      (slot computation, production)  │
                   └─────────────────────────────────────┘
                                     │
                   ┌─────────────────────────────────────┐
                   │      execution_simulator.py          │  ← imports 4 points
                   │      (execution pipeline)            │
                   └─────────────────────────────────────┘
                                     │
                   ┌─────────────────────────────────────┐
                   │      evaluation.py                   │  ← uses helper functions,
                   │      (model evaluation)              │    not compute_point_XX directly
                   └─────────────────────────────────────┘
```

---

## Production Callers (Live Path)

### A. `config/mining/reversal_signature_miner_sovereign.py`
**Role:** Production mining pipeline. Imports and calls 18 specific point overrides.

| Point | Calling Signature | Args Passed | Matches V5 Canonical? | Risk |
|:-----:|-------------------|-------------|:---------------------:|:----:|
| 01 | kwarg-based | `current_slot15=, df=, symbol=, neural=, engine=` | ❌ Different params | **HIGH** |
| 02 | kwarg-based | `current_window=, base_window=, rel_volatility=, gamma=, engine=, df=, symbol=` | ❌ Different params | **HIGH** |
| 03 | kwarg-based | `neural_vector=, target_rank=, engine=, df=, symbol=` | ❌ Different params | **HIGH** |
| 06 | old-style | `raw_weight=, df=, symbol=, engine=` | ❌ Different params | **HIGH** |
| 11 | old-style | `raw_alpha=, df=, symbol=, engine=` | ❌ Different params | **HIGH** |
| 15 | old-style | `raw_barrier=, df=, symbol=, engine=` | ❌ Different params | **HIGH** |
| 28 | old-style | `horizon_raw=, close=, df=, symbol=, engine=` | ❌ Different params | **HIGH** |
| 35 | old-style | `raw_train_size=, event_index=, horizon=, df=, symbol=, engine=` | ❌ Different params | **HIGH** |
| 36 | old-style | `fill_raw=, close=, gap_indices=, df=, symbol=, engine=` | ❌ Different params | **HIGH** |
| 48 | old-style | `raw_vol=, df=, symbol=, engine=` | ❌ Different params | **HIGH** |
| 52 | old-style | `raw_vol=, df=, symbol=, engine=` | ❌ Different params | **HIGH** |
| 56 | old-style | `raw_vol=, df=, symbol=, engine=` | ❌ Different params | **HIGH** |
| 57 | old-style | `raw_vol=, df=, symbol=, engine=` | ❌ Different params | **HIGH** |
| 64 | old-style | `raw_var=, df=, symbol=, engine=` | ❌ Different params | **HIGH** |
| 66 | old-style | `raw_return=, df=, symbol=, engine=` | ❌ Different params | **HIGH** |
| 69 | old-style | `raw_skew=, df=, symbol=, engine=` | ❌ Different params | **HIGH** |
| 72 | old-style | `raw_tail_index=, df=, symbol=, engine=` | ❌ Different params | **HIGH** |

### B. `kronos_module/model/structural_engine.py`
**Role:** Slot computation (production, called per-symbol per-batch).

| Point | Calling Signature | Args Passed | Matches V5 Canonical? | Risk |
|:-----:|-------------------|-------------|:---------------------:|:----:|
| 19 | old-style | `raw_wick_score=, df=, symbol='', engine=` | ❌ Different params | **HIGH** |
| 23 | old-style | `raw_weight=, df=, symbol='', engine=` | ❌ Different params | **HIGH** |
| 24 | old-style | `raw_ofi=, df=, symbol='', engine=` | ❌ Different params | **HIGH** |
| 25 | old-style | `raw_lambda=, df=, symbol='', engine=` | ❌ Different params | **HIGH** |
| 29 | old-style | `trend_raw=, close=, df=, symbol='', engine=` | ❌ Different params | **HIGH** |

### C. `kronos/quant_spec/execution_simulator.py`
**Role:** Execution simulation (production).

| Point | Calling Signature | Args Passed | Matches V5 Canonical? | Risk |
|:-----:|-------------------|-------------|:---------------------:|:----:|
| 93 | positional + kwargs | `signal_price, df, symbol, engine=self.engine, volatility=volatility` | ❌ Different params | **MEDIUM** |
| 94 | positional + kwargs | `10.0, df, symbol, engine=self.engine, order_size_usd=, volume_usd=` | ❌ Different params | **MEDIUM** |
| 95 | positional + kwargs | `executed_price, df, symbol, engine=self.engine` | ❌ Different params | **MEDIUM** |
| 100 | positional + kwargs | `order_size_usd, df, symbol, engine=self.engine, volatility=, volume_usd=` | ❌ Different params | **MEDIUM** |

### D. `kronos/quant_spec/evaluation.py`
**Role:** Model evaluation harness. Does NOT call `compute_point_XX_override` directly — uses helper functions instead (e.g., `generate_cpcv_paths_for_data`, `apply_combinatorial_purging_embargo`, `compute_deflated_sharpe`). These are internal utility functions, not the override entry points. **Low risk.**

### E. `kronos/quant_spec/bias_override_engine.py` (`__main__` only)
**Role:** Smoke test / demo. Calls ~30+ points with old-style signatures. **Not production code** — runs only when the engine file is executed directly.

---

## ⚠️ CRITICAL FINDING: Signature Mismatch

The production callers use the **OLD raw_value-based calling convention**:
```python
compute_point_XX_override(
    raw_value,    # positional: e.g. 4.2, 0.5, etc.
    df,           # positional
    symbol,       # positional
    engine=engine # keyword
)
```

But the **V5 canonical signature** we've been enforcing is:
```python
def compute_point_XX_override(
    df: pd.DataFrame,         # Was: raw_value
    W_t: np.ndarray,          # Was: df
    epsilon_t: np.ndarray,    # Was: symbol
    symbol: str = '',         # Was: engine
    **kwargs: Any
) -> pd.Series:
```

**If a caller passes positional args in old order to a V5-canonical function, every parameter is misaligned:**
- `raw_value` is interpreted as `df` (wrong type)
- `df` is interpreted as `W_t` (wrong type)
- `symbol` is interpreted as `epsilon_t` (wrong type)
- `engine=engine` is absorbed by `**kwargs` (harmless but unused)

**This means either:**
1. The V5-canonical point files (01-45, ~56 files) **cannot work** with the current callers, OR
2. The callers use **keyword arguments** that map to different param names (bypassing positional misalignment) — but looking at the miner, it uses `raw_ofi=value, df=df, ...` which would still fail if the function doesn't have a `raw_ofi` param.

### Example: Point 24 called from structural_engine.py

**Caller passes:**
```python
compute_point_24_override(
    raw_ofi=float(slot_00),
    df=df,
    symbol='',
    engine=engine,
)
```

**V5 canonical signature:**
```python
def compute_point_24_override(
    df: pd.DataFrame,
    W_t: np.ndarray,
    epsilon_t: np.ndarray,
    symbol: str = '',
    **kwargs: Any
) -> pd.Series:
```

**Result:** `raw_ofi=float(slot_00)` would be absorbed by `**kwargs` as an unrecognized keyword, meaning `df` gets its default... but `df` has no default. **This would raise a TypeError.**

---

## Points with Zero External Callers (Smoke Test Only)

The following points are called **only** from within their own `__main__` smoke tests or from the `bias_override_engine.py` `__main__` smoke test (not production code):

| Point | Internal Callers | External Callers | Risk Level |
|:-----:|:----------------:|:----------------:|:----------:|
| 01 | own smoke test | Miner (production) | **HIGH** |
| 02 | own smoke test | Miner | **HIGH** |
| 03 | own smoke test | Miner | **HIGH** |
| 04 | own smoke test | Engine smoke only | **LOW** |
| 05 | own smoke test | Engine smoke only | **LOW** |
| 06 | own smoke test | Miner | **HIGH** |
| 07 | own smoke test | Engine smoke only | **LOW** |
| 08 | own smoke test | None (no smoke either) | **LOW** |
| 09 | own smoke test | Engine smoke only | **LOW** |
| 10 | own smoke test | Engine smoke only | **LOW** |
| 11 | own smoke test | Miner | **HIGH** |
| 12 | own smoke test | Engine smoke only | **LOW** |
| 13 | own smoke test | Engine smoke only | **LOW** |
| 14 | own smoke test | Engine smoke only | **LOW** |
| 15 | own smoke test | Miner | **HIGH** |
| 16 | own smoke test | Engine smoke only | **LOW** |
| 17 | own smoke test | Engine smoke only | **LOW** |
| 18 | own smoke test | Engine smoke only | **LOW** |
| 19 | own smoke test | Structural engine (prod) | **HIGH** |
| 20 | own smoke test | Engine smoke only | **LOW** |
| 21 | own smoke test | Engine smoke only | **LOW** |
| 22 | own smoke test | None | **LOW** |
| 23 | own smoke test | Structural engine (prod) | **HIGH** |
| 24 | own smoke test | Structural engine (prod) | **HIGH** |
| 25 | own smoke test | Structural engine (prod) | **HIGH** |
| 26 | own smoke test | Engine smoke only | **LOW** |
| 27 | own smoke test | None | **LOW** |
| 28 | own smoke test | Miner | **HIGH** |
| 29 | own smoke test | Structural engine (prod) | **HIGH** |
| 30-34 | own smoke test | None | **LOW** |
| 35 | own smoke test | Miner | **HIGH** |
| 36 | own smoke test | Miner | **HIGH** |
| 37-47 | own smoke test | None (except 46/47 smoke only) | **LOW** |
| 48 | own smoke test | Miner | **HIGH** |
| 49-51 | own smoke test | None | **LOW** |
| 52 | own smoke test | Miner | **HIGH** |
| 53-55 | own smoke test | Engine smoke only | **LOW** |
| 56 | own smoke test | Miner | **HIGH** |
| 57 | own smoke test | Miner | **HIGH** |
| 58-63 | own smoke test | Engine smoke only (62) | **LOW** |
| 64 | own smoke test | Miner | **HIGH** |
| 65 | own smoke test | None | **LOW** |
| 66 | own smoke test | Miner | **HIGH** |
| 67-68 | own smoke test | None | **LOW** |
| 69 | own smoke test | Miner | **HIGH** |
| 70-71 | own smoke test | None | **LOW** |
| 72 | own smoke test | Miner | **HIGH** |
| 73-78 | own smoke test | None | **LOW** |
| 79 | own smoke test | Engine smoke only | **LOW** |
| 80 | own smoke test | Engine smoke only | **LOW** |
| 81-82 | own smoke test | Evaluation (helper) | **MEDIUM** |
| 83-92 | own smoke test | Evaluation (helper) | **LOW** |
| 93 | own smoke test | Execution simulator (prod) | **HIGH** |
| 94 | own smoke test | Execution simulator (prod) | **HIGH** |
| 95 | own smoke test | Execution simulator (prod) | **HIGH** |
| 96-99 | own smoke test | None | **LOW** |
| 100 | own smoke test | Execution simulator (prod) | **HIGH** |

---

## W_t / epsilon_t Usage Across Callers

| Parameter | Production Callers | Value Passed |
|-----------|-------------------|--------------|
| `W_t` | **Never passed** by any production caller | N/A — all callers use old raw_value-based signatures |
| `epsilon_t` | **Never passed** by any production caller | N/A |
| `symbol` | Passed as positional or keyword | String like `"BTC"` |
| `engine` | Passed as keyword | `BiasOverrideEngine` instance |

**No production caller currently passes `W_t` or `epsilon_t` as arrays or scalars.**

---

## Extra Parameter Usage Across Callers

| Extra Param | Used By | In Calls? |
|-------------|---------|:---------:|
| `current_slot15` | Miner → point_01 | ✅ Yes |
| `neural` | Miner → point_01 | ✅ Yes |
| `current_window` | Miner → point_02 | ✅ Yes |
| `base_window` | Miner → point_02 | ✅ Yes |
| `rel_volatility` | Miner → point_02 | ✅ Yes |
| `gamma` | Miner → point_02 | ✅ Yes |
| `neural_vector` | Miner → point_03 | ✅ Yes |
| `raw_weight` | Miner → 06, structural → 23 | ✅ Yes |
| `raw_alpha` | Miner → 11 | ✅ Yes |
| `raw_barrier` | Miner → 15 | ✅ Yes |
| `horizon_raw, close` | Miner → 28 | ✅ Yes |
| `raw_train_size, event_index, horizon` | Miner → 35 | ✅ Yes |
| `fill_raw, close, gap_indices` | Miner → 36 | ✅ Yes |
| `raw_vol` | Miner → 48, 52, 56, 57 | ✅ Yes |
| `raw_var` | Miner → 64 | ✅ Yes |
| `raw_return` | Miner → 66 | ✅ Yes |
| `raw_skew` | Miner → 69 | ✅ Yes |
| `raw_tail_index` | Miner → 72 | ✅ Yes |
| `raw_wick_score` | Structural → 19 | ✅ Yes |
| `raw_ofi` | Structural → 24 | ✅ Yes |
| `raw_lambda` | Structural → 25 | ✅ Yes |
| `close` (as Series) | Structural → 29 | ✅ Yes |

---

## Recommendation Summary

### Phase 1: Reconcile the Signature Mismatch (P0)

The single biggest finding is that **the production callers use old raw_value-based signatures** while we've been enforcing V5 canonical signatures on the point files. This must be reconciled in one of two ways:

**Option A: Update callers to use V5 canonical** (Preferred, but higher effort)
- Rewrite production callers to pass `df, W_t, epsilon_t, symbol, **kwargs` 
- Break the old raw_value-based convention
- Estimated effort: 2-3 days

**Option B: Keep dual signatures** (Pragmatic)
- Keep V5 canonical as the "research / manual" interface
- Keep backward compatibility wrapper for old callers
- Estimated effort: 1 day

### Phase 2: Safe-to-Standardize Points (P1)

These points have **zero production callers** — only smoke tests. Can be changed freely:
- Points 04, 05, 07, 08, 09, 10, 12, 13, 14, 16, 17, 18, 20, 21, 22, 26, 27, 30-34, 37-47, 49-51, 53-55, 58-63, 65, 67-68, 70-71, 73-78, 96-99 (~55 points)

### Phase 3: Points Requiring Careful Handling (P2)

These have production callers using old signatures — must update callers in lockstep:
- Points 01, 02, 03, 06, 11, 15, 19, 23, 24, 25, 28, 29, 35, 36, 48, 52, 56, 57, 64, 66, 69, 72, 93, 94, 95, 100 (~26 points)

### Phase 4: Dead Code Audit (P3)

Points never called at all (no production callers, no smoke tests):
- **None found** — every point has at least its own `__main__` smoke test
- Points only called from `bias_override_engine.py` smoke test: ~20 points (04, 05, 07, 09, 10, 12, 13, 14, 16, 17, 18, 20, 21, 26, 53, 55, 58, 60, 79, 80, 90)

---

## Full Risk Matrix

| Risk Level | Count | Criteria |
|:----------:|:-----:|----------|
| **HIGH** | ~26 | Production callers using incompatible (old) signature |
| **MEDIUM** | ~4 | Evaluation helpers + execution simulator |
| **LOW** | ~70 | Smoke test only — no production impact |
| **ZERO** | 0 | Dead code — all points have at least smoke test |
