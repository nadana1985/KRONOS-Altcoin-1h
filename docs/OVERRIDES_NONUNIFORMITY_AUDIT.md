# `kronos/quant_spec/overrides/` — Non-Uniformity & Fragility Audit

**Scope:** the 100 `point_NN.py` bias-override modules + `utils.py`, `override_config_cache.py`,
the registry, and `bias_override_engine.py` as their consumers.
**Focus (as requested):** (1) where the modules are *inconsistent* with each other, and
(2) what is *most likely to break* in the future.
**Method:** static analysis of all 100 modules + their call sites; cross-checked against the
miner and engine. Counts are reproducible (see Appendix).

---

## TL;DR

The override library looks uniform on the surface — every module exposes
`compute_point_NN_override(df, W_t, epsilon_t, symbol='', **kwargs)` and every one loads config
through the same `get_cached_point_config()`. **That surface uniformity is hiding three
divergences that have already caused one production break and will cause more:**

1. **Return shape is not uniform** — 80 modules return a `pd.Series`, 20 return a `pd.DataFrame`.
   Callers must "just know" which, per point.
2. **The calling convention is not uniform** — at least 4 modules require *extra positional/column
   arguments* the standard convention doesn't provide, and the engine itself calls 6+ points with a
   **completely different argument order** than they're defined with.
3. **Per-module private contracts drift from their callers** — the miner imports two helpers from
   `point_02` that *don't exist*, so **the miner crashes on import today**. The uniform public name
   masks the fact that each point's *private* surface is bespoke.

Because **every** module wraps its body in `except Exception: return raw_value`, these breakages
do **not** surface as crashes — they surface as a silently degraded signal. That combination
(bespoke contracts + silent fallback) is the single biggest long-term risk in this directory.

---

## Part A — What IS uniform (credit where due)

These are genuinely consistent across all 100 modules and should be preserved:

| Aspect | Status |
|---|---|
| Public entry name `compute_point_NN_override` | ✅ 100/100 |
| Primary signature prefix `(df, W_t, epsilon_t, symbol='', **kwargs)` | ✅ 96/100 (4 exceptions, see B2) |
| Config access via `from kronos.quant_spec.override_config_cache import get_cached_point_config` | ✅ 100/100 |
| Body wrapped in `try/except Exception` returning a fallback | ✅ 100/100 (good for safety, bad for detectability — see C3) |
| One module per point, numbered file | ✅ 100/100 |

This is a real strength: a dispatcher *can* assume the public name and the leading 4 params for
most points. The problems below are the exceptions that break that assumption.

---

## Part B — Non-Uniformity Findings (ranked)

### B1 — Return shape: 80× `Series` vs 20× `DataFrame` 🔴 HIGH
**Evidence:** return annotations across the 100 modules: `pd.Series` ×80, `pd.DataFrame` ×20.
The DataFrame-returning points are: **3, 15, 46, 47, 50, 62, 64, 75, 76, 77, 78, 79, 81, 82, 85,
86, 89, 90, 96, 99**.

**Why it's a problem:** a consumer that does `result.iloc[-1]` (scalar) on a Series behaves
totally differently than on a DataFrame (returns a row). There is no marker on the function that
tells a generic caller which to expect — you have to open each file. The miner already special-cases
some (e.g. `point_15` returns barriers as a DataFrame, `point_03` a DataFrame) with bespoke unpacking.

**Most-likely-to-break consequence:** wire any of the 20 DataFrame points through a code path that
assumes a Series (or vice-versa) and you get a wrong-shape result that is then *swallowed* by the
point's own `except` or silently mis-indexed downstream.

### B2 — Calling convention not uniform: extra required args 🔴 HIGH
**Evidence:** 4 modules do **not** follow `(df, W_t, epsilon_t, symbol)`:
- `point_46(df, feature_cols: List[str], target_col: str, …)`
- `point_47(df, target_x_col: str, target_y_col: str, …)`
- `point_50(df, target_x_col: str, target_y_col: str, …)`
- `point_96(…, asset_cols=["asset_1","asset_2"], …)` (cross-asset columns via kwarg)

**Why it's a problem:** these require *named columns* (cross-asset / feature / target) that the
single-symbol pipeline never produces. They cannot be invoked by a generic dispatcher that only has
`(df, W_t, epsilon_t, symbol)`. They are de-facto **un-callable in the normal pipeline** and will
raise `TypeError`/`KeyError` the moment something tries — caught and hidden by their own `except`.

### B3 — `point_02` exposes a bespoke private API its caller depends on (currently broken) 🔴 CRITICAL
**Evidence:** the miner does
`from kronos.quant_spec.overrides.point_02 import _load_point_02_config, _compute_relative_volatility, compute_point_02_override`
(`reversal_signature_miner_sovereign.py:11,60`), but `point_02.py` defines only
`_vol_scaled_window_scalar`, `_compute_point_02_kernel`, `compute_point_02_override`. *Verified:*
`ImportError: cannot import name '_load_point_02_config'`. **The miner module fails at import**, so
every point wired into it is dead until this is fixed.

**Why it matters for *non-uniformity* specifically:** no other point is expected to expose
`_load_*_config` / `_compute_*` private helpers to an outside caller — `point_02` alone has a
private contract with the miner. That asymmetry is exactly what rotted: `point_02` was refactored to
the "cfg-engine" style and its private helpers were renamed/removed, but the miner's import was not
updated. This is the template for every future break in this directory (see C1).

### B4 — The engine calls points with a *different argument order* than they're defined 🟠 HIGH (systemic signal)
**Evidence:** in `bias_override_engine.py`'s demo/smoke block:
```python
compute_point_07_override(0.0, df, symbol, engine=engine, X=X_demo, y=y_demo)   # :573
compute_point_10_override(1,   df, symbol, engine=engine)                       # :581
compute_point_12_override(0.0, df, symbol, engine=engine)                       # :589
compute_point_15_override(0.02,df, symbol, engine=engine)                       # :605
compute_point_16_override(100.0,df,symbol, engine=engine)                       # :613
```
But these are all defined as `(df, W_t, epsilon_t, symbol='', **kwargs)`. So `df` receives `0.0`,
`W_t` receives the DataFrame, `epsilon_t` receives the symbol string. These calls **cannot succeed**
— each is wrapped in `try/except` that prints `"(P07 demo skipped: …)"`, so the smoke test "passes"
while exercising nothing.

**Why it's a problem:** it's direct evidence the author holds **two incompatible mental models** of
the point API (`(value, df, symbol)` vs `(df, W_t, epsilon_t, symbol)`). Wherever the old model is
still assumed, the call silently no-ops. This is the same failure class as B3, in the consumer.

### B5 — `numba` decorator & caching style is inconsistent 🟡 MEDIUM
**Evidence:** of the 83 modules using numba, **68** do `from numba import njit` (`@njit`) and **15**
do `import numba` (`@numba.njit`). Across all JIT decorators, **93 specify `cache=True` and 56 omit
it** (no caching).

**Why it's a problem:** modules without `cache=True` recompile on every cold start (seconds of
latency each, ×530 symbols × many points). Mixed import styles make bulk refactors (e.g. a numba
version bump) error-prone — you can't grep one pattern. Combined with `numba` being **absent from
`requirements.txt`** (see C2), a version mismatch can change kernel behaviour or fail to compile.

### B6 — Logger namespace inconsistency 🟢 LOW
**Evidence:** `point_01` logs under `kronos.overrides.point_01`; the other 99 use
`kronos.bias_override.point_NN`. A log filter/handler on `kronos.bias_override` silently drops
`point_01`'s logs.

### B7 — Redundant double imports of points in the miner 🟢 LOW
**Evidence:** the miner imports each wired point at module top (`:10-26`) **and** re-imports the same
symbol inline inside functions (`:60,79,92,105,…`). Harmless functionally, but it's inconsistent and
means a partial edit can leave two different import lines for the same point.

### B8 — `utils.py` (2,920 lines) is used by only 9 of 100 points 🟡 MEDIUM
**Evidence:** only 9 modules import the shared `utils.py`; the other 91 inline their own helpers.
**Why it's a problem:** the "shared" helper module isn't actually shared — so the same statistical
helpers (winsorizing, robust std, EWM, ranking) are re-derived independently across modules, each
free to drift. This is duplication masquerading as a utility layer.

---

## Part C — Most Likely To Break (ranked by probability × blast radius)

### C1 — API drift between a point and its caller 🔴 CRITICAL — *already happening*
The directory's core risk. Points are refactored individually (you can see "batch" rewrites and
`.bak.numba` migration artifacts), but their callers (miner, engine) are updated by hand. The
uniform *public* name hides bespoke *private* contracts (B3) and inconsistent call conventions (B4).
**This has already broken `point_02` → the miner won't import.** Every future per-point refactor
carries the same risk, and nothing catches it (no import test, no CI).
**Mitigation:** a single dispatch interface (see Part D) + a contract test that imports and
type-checks every point's I/O. A one-line `test_imports.py` would have caught `point_02` instantly.

### C2 — Missing / unpinned dependencies 🔴 HIGH
`numba` is imported by **83** of the 100 points, `scipy` by `point_19`, `sklearn` by `point_35` —
**none are in `requirements.txt`**, and nothing is version-pinned. A clean `pip install` produces an
environment where ~83% of the override library fails to import. A future numba/scipy release can
silently change kernel results or refuse to compile a `@njit` function.
**Mitigation:** add `numba`, `scipy`, `scikit-learn` (and `pydantic` for the classifier) with exact
pins + a lockfile.

### C3 — Silent failure hides every other break 🔴 CRITICAL (for detectability)
All 100 modules end in `except Exception: return raw_value` (93 have one such block, 7 have two).
So when a point breaks — bad input, missing column, numba failure, shape mismatch — it returns the
*un-overridden* value and the run continues. **You cannot tell a working override from a dead one by
running the system.** Today, a large fraction of points likely return their fallback unnoticed.
**Mitigation:** count and log fallbacks per point per run; expose a "override applied vs fell back"
metric; in tests, assert the override actually changed the value on known input.

### C4 — Return-shape mismatches (Series vs DataFrame) 🟠 HIGH
The 20 DataFrame-returning points (B1) are landmines for any generic consumer. The first time one is
routed through a Series-assuming path, it mis-indexes — and C3 hides it.
**Mitigation:** make all points return one canonical shape (a `Series` aligned to `df.index`, or a
small typed result object), or tag the shape in metadata the dispatcher reads.

### C5 — Un-callable extra-arg points (46, 47, 50, 96) 🟠 HIGH
These need cross-asset/feature columns the single-symbol pipeline doesn't have (B2). The moment the
registry marks one "active" for a tier and the engine tries to apply it generically, it throws —
caught and hidden. They are effectively unreachable code that *looks* live in the registry.
**Mitigation:** move cross-asset points to a separate "portfolio/cross-sectional" interface; don't
list them in the per-symbol registry.

### C6 — numba performance cliff at scale 🟡 MEDIUM
`point_50` (Kendall's tau, ECDF rank) and similar contain **O(n²)** kernels, called per-symbol; 56
decorators lack `cache=True` so they recompile on cold start (B5). At 530 symbols × long histories
this compounds.
**Mitigation:** `cache=True` everywhere; replace O(n²) kernels with `argsort`-based O(n log n);
restrict kernels to the needed window length.

### C7 — Backup-file version drift / editing the wrong copy 🟡 MEDIUM
The directory contains **145** backup/artifact files (`.bak`, `.bak.numba`, `.final`) alongside the
100 real modules (the dir is 4.5 MB). `point_02.py` sits next to `point_02.py.bak.numba`. It is easy
to edit or import a stale copy, and the noise hides the real surface.
**Mitigation:** delete all backups from git; rely on version control for history; `.gitignore` them.

---

## Part D — Recommended target (kills most of the above at once)

Define **one** override contract and route everything through it:

```python
# overrides/base.py
class OverrideResult(NamedTuple):
    values: pd.Series          # ALWAYS a Series aligned to df.index
    applied: bool              # False => fell back (no silent guessing)
    meta: dict                 # optional diagnostics

def compute_point_NN_override(df, ctx: OverrideContext) -> OverrideResult: ...
```

- **Uniform signature** `(df, ctx)` — `ctx` carries `W_t`, `epsilon_t`, `symbol`, `engine`, and any
  extra columns; kills B2/B4/B5-arg drift.
- **Uniform return** (`OverrideResult` with a `Series`) — kills B1/C4.
- **`applied` flag** instead of silently returning `raw_value` — kills the detectability half of C3.
- **A registry that maps `NN → callable`** and a **contract test** that imports all 100 and feeds a
  fixture frame — kills C1 and prevents the next `point_02`.
- **Pin deps + delete backups** — kills C2 and C7.
- Cross-asset points (46/47/50/96) get a separate `CrossSectionalOverride` interface — kills C5.

You don't have to migrate all 100 at once: add the interface + an adapter for the legacy signature,
then port points opportunistically. The **contract/import test is the highest-leverage first step** —
it would have caught the current `point_02` breakage before it shipped.

---

## Appendix — How the numbers were produced
- File/return/signature counts: parsed all `point_*.py` with regex on the `def compute_point_*_override(...) -> T:` headers.
- numba style: `grep -lE "from numba import"` (68) vs `import numba` (15); `cache=True` occurrences across `@njit/@numba.njit` decorators (93 with, 56 without).
- Dependency presence: `grep` of imports across the 100 modules vs `requirements.txt`.
- `point_02` breakage: `python -c "from config.mining.reversal_signature_miner_sovereign import mine_all_shards"` → `ImportError`.
- Backup count: `ls *.bak* *.numba *.final` in the directory (145); dir size `du -sh` (4.5 MB).
- Call-convention drift: `bias_override_engine.py:573,581,589,605,613`.
