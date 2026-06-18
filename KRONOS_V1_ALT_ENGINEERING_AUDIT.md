# KRONOS V1-ALT — Principal Engineering Audit & Technical Due Diligence

**Repository:** `nadana1985/KRONOS-Altcoin-1h`
**Branch audited:** `v5-cfg-engine-fix` (HEAD `5487382`)
**Audit type:** Read-only technical due diligence. No functionality changed.
**Methodology:** Every conclusion is backed by code evidence (`path:line`). Where evidence is absent, the report states *"Unable to verify from current codebase."* Selected findings were verified empirically by installing dependencies and importing/executing modules.

---

## 1. Executive Summary

KRONOS V1-ALT is an **offline, single-machine batch quant-research pipeline** for mining "reversal signatures" on 1-hour altcoin USDT perpetual futures. It ingests OHLCV klines from Binance (via `ccxt`), computes a 32-slot "causal DNA" per symbol (8 hand-built microstructure proxies + an optional neural conviction signal from a vendored Kronos transformer + derived slots), gates each symbol through a structural veto, optionally layers ~100 "bias override" math modules, clusters survivors with HDBSCAN, and writes per-symbol Parquet "signatures." There is **no live trading, no web service, no database, and no API surface** — it is a file-in/file-out research engine.

**Overall engineering grade: D+ (high-risk / not production-ready as claimed).**

The codebase shows real quant sophistication in places (numba JIT kernels, copula/Hurst/VPIN/OFI math, a vendored transformer). But it is wrapped in an engineering substrate that is **brittle, undertested, and currently broken on this branch.** The README's claim that the system is *"E2E-passing and production-operable at 530+ altcoin scale"* is **not true on `v5-cfg-engine-fix`.**

**The five things a new owner must know first:**

1. **The core miner does not import.** `config/mining/reversal_signature_miner_sovereign.py` imports `_load_point_02_config` and `_compute_relative_volatility` from `point_02`, but the "cfg-engine-fix" refactor deleted those symbols. *Verified empirically:* `ImportError: cannot import name '_load_point_02_config'`. The primary entrypoint and the E2E harness cannot run. **This is a CRITICAL release blocker.** (See <a href="#sec5">§5</a>, TD-01.)
2. **The repo is not portable.** The single source-of-truth config hardcodes a Windows path: `base_path: &base_path "f:/kronos_v1_alt"` (`params_yaml.txt:30`). 67 source/script lines hardcode `F:\kronos_v1_alt\...`. Nothing runs off that machine without edits.
3. **The dependency manifest is wrong.** `requirements.txt` omits `numba` (imported by **86** files), `scipy`, `pydantic`, `sklearn`, and `streamlit`, and pins **no versions**. A clean `pip install -r requirements.txt` produces an environment that cannot import the engine.
4. **~34% of the repo is committed backup files.** 266 of 781 tracked files are `.bak.*` / `_backups/` snapshots. Source control is being used as a backup drive.
5. **Errors are silently swallowed at scale.** 289 `except Exception` + 13 bare `except:` blocks, many returning a neutral value (`0.0`, `raw_value`) with no log. Combined with the neural model being un-loadable (artifacts are git-ignored), large parts of the "signal" silently degrade to constants in practice.

The "sovereignty / zero-literals" doctrine that dominates the design is **largely theater**: the validator that enforces it (`validate_sovereignty.py`) excludes `scripts/`, `quant_spec/`, `kronos/features/`, `docs/`, and more — i.e. most of the code — and the codebase is nonetheless saturated with magic numbers and obfuscation antipatterns (`eps - eps` for `0`, `x/x` for `1`).

---

## 2. System Architecture

### 2.1 What it does (business purpose & capabilities)

- **Problem solved:** Discover statistically-flavoured "reversal signatures" across the whole altcoin perp universe (target 530 symbols) on the 1h timeframe, to feed downstream research / a future trading strategy.
- **Major capabilities:** (a) bulk historical kline ingestion with quality scoring & checkpointed resume; (b) per-symbol structural feature engineering (32-slot DNA); (c) a hard structural veto; (d) a pluggable "bias override" math library (~100 points) toggled by config and by a dynamic liquidity tier; (e) optional neural conviction from a Kronos transformer; (f) HDBSCAN "phylum" clustering; (g) a backtest / ablation harness; (h) many ad-hoc reporting/dashboard generators.
- **User workflow (intended):** set `KRONOS_PARAMS_PATH` → run ingestion → run miner → inspect shards/signatures → backtest/ablate. The "user" is a quant researcher on one machine; there are no end-user UIs beyond generated HTML/Markdown reports.

### 2.2 Layer map (text architecture)

```
                 params_yaml.txt  +  kronos/config/liquidity_tiers.yaml  +  bias_override_registry.yaml
                                          (THREE config sources)
                                                   │
                                    load_sovereign_config()  /  override_config_cache
                                                   │
  External: Binance (ccxt) ──► INGESTION LAYER
                               config/ingestion/unified_ingestion_engine.py
                               - discover_symbols (markets, filters)
                               - fetch_full_history (rate-limited, ThreadPool, checkpoints)
                               - validate_and_fix_data (gaps/NaN/outliers, health score)
                               - writes  data/raw_shards/<SYM>_1h.parquet     (one file per symbol)
                                                   │
                               MINING / FEATURE LAYER  ◄── CURRENTLY BROKEN IMPORT
                               config/mining/reversal_signature_miner_sovereign.py
                                 ├─ orchestrator_engine.orchestrate_sovereign  (structural veto + dual mode)
                                 ├─ structural_engine.compute_slots_sovereign  (slots 0,4,7-11,15)
                                 ├─ kronos/quant_spec/* bias overrides (point_01 … point_100)
                                 │      └─ liquidity_classifier (5-tier), bias_override_engine, registry
                                 ├─ kronos_module/model/kronos.KronosPredictor (neural slots 16-23)
                                 └─ HDBSCAN phylum clustering
                               - writes  data/signatures/individual/<SYM>_signature.parquet
                                                   │
                               ANALYSIS / OUTPUT LAYER
                               backtest/* , scripts/inspect_shards.py , dashboards, *.html/*.md
```

There is **no Controller/Service/Repository/DB stack** — the requested "UI → Controllers → Services → Repositories → Database" model does not apply. The de-facto layering is **Config → Ingestion → Mining → Analysis**, with persistence being the **filesystem (Parquet shards + txt checkpoints)**.

| Concern | Implementation | Notes |
|---|---|---|
| External API | Binance via `ccxt` (`fapiPublicGetKlines`) | public data; API keys empty by design |
| Background jobs / queues | **None** | sequential CLI scripts |
| Event system | **None** | |
| Caching | `override_config_cache.py` (module-level YAML cache); per-`BiasOverrideEngine` `_tier_cache` | in-process only |
| Auth flow | **None** | offline pipeline, no users |
| Concurrency | `ThreadPoolExecutor` in ingestion only (`unified_ingestion_engine.py:534`) | mining is single-threaded |
| Persistence | Parquet files + plain-text checkpoints | no DB, no transactions |

### 2.3 Module inventory & risk ranking

| Module | Role | LOC (largest) | Risk |
|---|---|---|---|
| `config/mining/reversal_signature_miner_sovereign.py` | Core miner / orchestration | 552 | **HIGH** — broken import, magic numbers, silent excepts, single-threaded, debug prints |
| `config/ingestion/unified_ingestion_engine.py` | Ingestion + quality + dashboards | 888 | **HIGH** — fat module mixing fetch/QA/HTML; `completeness_pct` never computed |
| `kronos/quant_spec/overrides/` (100 points + `utils.py` 2920 LOC) | Math override library | 2920 | **HIGH** — god `utils.py`, O(n²) kernels, API drift (point_02), 266 backups |
| `kronos/quant_spec/bias_override_engine.py` + registry + classifier | Override gating | 654 | MEDIUM — global mutable switches, broad excepts |
| `kronos_module/model/kronos.py` | Vendored Kronos transformer + `KronosPredictor` | 1045 | MEDIUM — vendored 3rd-party; conviction silently returns 0.0 |
| `kronos_module/model/structural_engine.py` | Structural slots + dual-mode ctx | 346 | MEDIUM — magic-number `.get()` defaults; per-call full-df rolling |
| `kronos_module/orchestrator_engine.py` | Veto + mode wiring | 107 | MEDIUM — circular import w/ `model.kronos`; dead `detect_regime` branch |
| `backtest/` | Backtest/ablation/walk-forward | 374 | MEDIUM — inline literals; not wired to CI |
| `config/validation/` | Config loader + "sovereignty" linter | 165 | LOW–MEDIUM — linter excludes most code |
| Root scripts (`audit_*`, `generate_md*`, `fix_*`, `dashboard*`) | One-off tooling | — | **HIGH (debt)** — duplicated, hardcoded `F:\`, should not be in repo root |

---

## 3. Data Flow Analysis

### 3.1 Ingestion workflow

```
discover_symbols(ccxt markets) ──► for each symbol (ThreadPool, max_workers=4):
   fetch_full_history()
     load_checkpoint(last_ts)  ─►  paginated fapiPublicGetKlines (rate-limited, backoff)
     concat with existing shard ─► drop_duplicates(timestamp) ─► sort ─► coerce dtypes
     validate_and_fix_data()  (ffill NaN, clip outliers, gaps, health 0-100)
     to_parquet(<SYM>_1h.parquet) ─► save_checkpoint(max ts)
   on failure ─► classify + append to failed_symbols_recovery.txt (retried next run)
```

- **Validation:** present (`validate_and_fix_data`, `unified_ingestion_engine.py:62`). Good intent — but **`completeness_pct` is hardcoded to `100.0` and never actually computed** (`:130`), and the outlier function is **IQR-based while its parameter is named `n_std`** (`_detect_outliers`, `:40`) — misleading/dead parameter.
- **Side effects:** writes Parquet, txt checkpoints, log files, an HTML dashboard, and **mutates the DataFrame in place** during "fix" (ffill/clip) — the cleaned data is what gets persisted, so QA and storage are entangled.
- **Data ownership:** the filesystem dir tree under `base_path` is the sole owner; no metadata catalog, no schema registry.
- **Hidden dependency:** delisted-symbol archival (`_detect_delisted`) silently moves files based on the live API result; an API hiccup returning a short symbol list could archive live shards.

### 3.2 Mining workflow (the core)

```
mine_all_shards()
  ctx = orchestrate_sovereign("individual")    # structural veto, neural_slots from thresholds
  ctx["bias_engine"] = BiasOverrideEngine()
  ctx["predictor"]   = KronosPredictor(...)     # silently None if torch/model missing
  for sym in symbols_to_mine:                    # SEQUENTIAL, single-threaded
     df = read_parquet(full shard)               # whole history into RAM per symbol
     mine_reversal_signature(df, ...):
        point_02 (vol-scaled windows) ─► point_36 (gap fill) ─► point_11 (EWM alpha)
        point_48/56/52/57 (volatility chain, each overwriting _raw_std_vol)
        point_15 (barriers) ─► compute_slots_sovereign(df) [structural 8]
        point_01 (dynamic veto) ─► if < 1e-6: REJECT
        base_strength = f(recent_return, vol_spike, slots) + md5(symbol)-derived variation
        neural_conv = predictor.compute_neural_conviction(df)  # 0.0 if model not loaded
        confidence = clamp(amplified) × point_06 × point_72 × point_64 × point_69 …
        build 32-slot dna_vector (slots 16-23 from neural, 24-31 derived)
     if confidence >= min_conf: write <SYM>_signature.parquet
  HDBSCAN over structural slots of all signatures ─► annotate "phylum"
```

- **Data transformations:** `_raw_std_vol` is sequentially overwritten by points 48→56→52→57 (`miner:107-159`); the final volatility depends on **which try/except blocks happen to succeed**, making the pipeline's output non-deterministic w.r.t. partial failures.
- **Side effects:** one Parquet **write per symbol**, plus HDBSCAN **re-reads every signature Parquet twice** (`miner:501` then `:514`).
- **Hidden dependencies:** `sys.argv[0]` inspection toggles override behaviour for E2E (`miner:405`) — the engine behaves differently depending on the **name of the launching script**. `sys.path` is mutated mid-function (`miner:204-209`, `:396-401`).
- **Determinism leak:** `variation` is derived from `md5(symbol)` (`miner:195`) — deterministic but couples signal strength to the symbol string, not the market.

### 3.3 Validation → Business Logic → Persistence → Response

There is **no request/response cycle**. The closest analogue is `CLI args → cfg load → batch compute → file write → stdout/log`. "Validation" of business inputs is the structural veto + `point_01`; output "response" is Parquet + printed summary lines.

---

## 4. Code Quality Findings

### 4.1 Architecture problems

| # | Location | Problem | Production impact | Recommended fix |
|---|---|---|---|---|
| A1 | `reversal_signature_miner_sovereign.py` (whole file) | **Fat orchestrator / mixed responsibilities** — one function `mine_reversal_signature` (≈315 lines) does volatility estimation, gap fill, structural compute, neural call, ~15 override applications, DNA assembly, and clamping. | Untestable, unmaintainable; one failing override silently changes results | Extract a `SignaturePipeline` with ordered, individually-testable stages; pass a typed context object |
| A2 | `config/ingestion/unified_ingestion_engine.py` | **God module** mixing API fetch, data QA, checkpointing, metrics, **and HTML/Markdown dashboard generation** (`generate_html_summary`, `:622`) | Changing a report breaks ingestion risk | Split `ingest/`, `quality/`, `reporting/` |
| A3 | `kronos/quant_spec/overrides/utils.py` (2920 LOC) | **God utility module** imported by every point | Merge conflicts, hidden coupling, slow imports | Break into cohesive helpers (`vol.py`, `ranking.py`, `causal.py`) |
| A4 | `orchestrator_engine.py:21-24` ↔ `kronos.py:729` | **Circular dependency** `orchestrator_engine ↔ model.kronos`, "solved" by inline imports inside methods (acknowledged in comments) | Fragile import order; `ImportError` traps | Introduce an interface/port; invert dependency |
| A5 | `structural_engine.py:21`, `orchestrator_engine.py:21` | **Layer violation**: `kronos_module/` reaches into top-level `config/` via `sys.path` hacks (`from utils.sovereign_entrypoint import …`) | Package can't be installed/imported normally | Make a real installable package; pass config in, don't import up |
| A6 | `bias_override_engine.py:80,101` | **Global mutable state** (`OVERRIDES_ENABLED`, `_DISABLED_POINTS`) spanning all instances | Thread-unsafe; test pollution; "spooky action at a distance" | Per-engine config; no module globals |
| A7 | params + `liquidity_tiers.yaml` + `bias_override_registry.yaml` | **Config split-brain** — three independent config sources with overlapping/duplicated keys and a written "migration guide" of DEPRECATED params still in use | Drift between sources; the "single source of truth" is three sources | Consolidate to one validated config schema |

### 4.2 Duplicate logic

| Current locations | Evidence | Consolidation |
|---|---|---|
| `audit_script_v2/v3/v6/v7.py` | `diff v6 v7` = **one line** (output filename) | Single parametrized `audit.py --version`; delete copies |
| `generate_md.py`, `_v2`, `_v6`, `_v7` | near-identical | one report generator |
| `dashboard_v4/v5/v6/v7.md` | committed report snapshots | move out of git |
| `discover_symbols` exists **twice** with different semantics: `unified_ingestion_engine.py:151` (filters by `min_24h_volume`) vs `symbol_discovery_sovereign.py:13` (sets `volume_24h: 0`, no volume filter) | two implementations of the same concept that **disagree** | one canonical discovery function |
| Health-score computation duplicated: `validate_and_fix_data` (`:131-140`) vs `generate_html_summary` (`:645-656`) | same formula re-implemented inline | extract `compute_health_score(df)` |
| Per-point config fetch boilerplate (`get_cached_point_config_with_engine_fallback(...) or {}` wrapped in try/except) repeated across dozens of points and inline in the miner | `miner:131-136, 267-272, 286-291` | one helper already exists — use it everywhere; stop re-importing inline |

### 4.3 Maintainability issues (with severity)

| Severity | Issue | Evidence |
|---|---|---|
| **CRITICAL** | Broken public-API contract: miner imports symbols deleted from `point_02` | `miner:11,60-62`; verified `ImportError` |
| **HIGH** | Obfuscation antipatterns to dodge the literal-linter: `eps - eps` (=0), `factor = strength_add/strength_add` (=1), `neural["strength_add"]-neural["strength_add"]` everywhere | `miner:178,239`; ≥12 occurrences. **Also a latent ZeroDivisionError** if `strength_add` is ever 0 |
| **HIGH** | Magic numbers despite "zero literals": `288`, `2.5`, `5.0`, `0.1`, `0.05`, `0.08`, `0.03`, `0.02`, `1e-6` | `miner:219,257,273,277,278,292,297,298,356` |
| **HIGH** | Magic-number defaults baked into `.get(key, DEFAULT)` (the "config" silently falls back to literals) | `structural_engine.py:61-79` (`100`, `[5,10,20,50]`, `0.1`, …) |
| **HIGH** | 289 `except Exception` + 13 bare `except:`; many return neutral values with no log | repo-wide grep |
| **HIGH** | 266 backup files committed (`.bak.numba`, `.bak.final`, `_backups/`) = 34% of tracked files | `git ls-files` |
| MEDIUM | Debug `print("neural_conv", neural_conv)` left in the hot loop | `miner:234` |
| MEDIUM | 603 `print()` calls in core modules; logging used inconsistently alongside | `config/ kronos/ kronos_module/` |
| MEDIUM | 66 `sys.path.insert/append`, several inside functions/loops | repo-wide |
| MEDIUM | Dead logic: `detect_regime` → `"trending" if window_max(50) > min_hist(100)` → **always `mean_reverting`** | `orchestrator_engine.py:70` |
| MEDIUM | Hardcoded comment leaking dev path `# F:\kronos_v1_alt` | `structural_engine.py:15`, `orchestrator_engine.py:15` |
| LOW | Repeated inline `import` of the same point modules on every call | `miner:60,79,92,105,…` |
| LOW | `*.py.bak.*`, `nul`, `ingestion report.html`, `temp_98.py` committed | repo root |

---

## 5. Security Findings
<a id="sec5"></a>

**Context:** offline batch tool, no network service, no users, no DB, empty API keys for public data. The attack surface is small; findings are weighted accordingly.

| Risk | Finding | Exploit scenario | Fix |
|---|---|---|---|
| **HIGH (supply chain)** | `requirements.txt` is **unpinned** and **incomplete** (missing `numba`, `scipy`, `pydantic`, `sklearn`, `streamlit`). `numba`/`pydantic` execute heavy native/codegen at import. | A poisoned or yanked transitive release is auto-pulled at install; builds are non-reproducible | Pin exact versions (`==`) with a lockfile (`pip-tools`/`uv`/Poetry); prefer releases ≥7 days old; add all real imports |
| **MEDIUM** | Untrusted-data deserialization: `pd.read_parquet` of files under `data/` and `pd.DataFrame(...).to_parquet` round-trips; raw exchange JSON parsed without bound checks | A tampered shard or hostile exchange response can drive NaN/inf into math and (via slot logic) influence outputs; Parquet from an untrusted source can trigger engine-level CVEs | Treat `data/` as trusted-only; validate schema & numeric ranges on load; pin `pyarrow` |
| **MEDIUM** | Filenames derived from exchange symbol strings (`safe_name = symbol.replace('/','_')…`, `unified_ingestion_engine.py:240`) | A crafted symbol id could still contain `..`/path separators not covered by the replace set, enabling path traversal in write paths | Whitelist `[A-Z0-9_]`, reject others; write via `os.path.basename` + base-dir containment check |
| **MEDIUM** | Non-atomic writes: `to_parquet`/checkpoint `txt` write directly to the final path | Crash/kill mid-write corrupts the shard or checkpoint; next run resumes from corrupt state | Write to temp + `os.replace` (atomic) |
| LOW | `hashlib.md5(symbol)` used for `variation` (`miner:195`) | Not security-sensitive (deterministic seed), but MD5 triggers scanners/FIPS | Use `hashlib.sha256` or a non-crypto hash |
| LOW | `subprocess` import in `scripts/apply_remediation.py` | Local dev tool; ensure no shell=True with untrusted input | audit before any automation use |
| **Positive** | YAML loaded with `yaml.SafeLoader` + custom `!join` (`load_sovereign_config.py:22`); no `eval`/`exec`/`os.system`; no SQL; no real secrets in code | — | keep |

**No SQL injection, XSS, CSRF, authn/authz, or privilege-escalation surface exists** (no web/DB/user layer). *Unable to verify* any deployment hardening (containerization, least-privilege FS) — none is present in-repo.

---

## 6. Performance Findings

| Impact | Finding | Evidence | Fix |
|---|---|---|---|
| **HIGH** | **Mining is fully single-threaded and sequential** while ingestion is parallel — the heaviest stage doesn't use cores/GPU | `miner:442` for-loop; no executor | `ProcessPoolExecutor` over symbols (CPU-bound, embarrassingly parallel) |
| **HIGH** | **Whole-history DataFrame loaded into RAM per symbol** then only the tail is used for most slots; `compute_slots_sovereign` does **8+ separate full-df rolling passes to read one last value** (`.iloc[-1]`) | `miner:451`; `structural_engine.py:128-178` (the code's own comments admit "O(8n) recompute all history for last bar only") | Load only needed columns; compute rolls once; operate on the necessary tail window |
| **HIGH** | **O(n²) numba kernels per point per symbol** (ECDF rank `_ecdf_rank`, Kendall's tau `_kendall_tau`) | `point_50.py:46,70` | Use `np.argsort`-based ranking (O(n log n)) and a merge-sort tau; restrict to window length |
| MEDIUM | **Small-file explosion**: one Parquet per symbol per stage (530+ raw + 530+ signatures); HDBSCAN **re-reads each signature file twice** | `miner:451,480,501,514` | Partitioned/columnar single dataset (Parquet dataset or DuckDB); read once, keep frames in memory |
| MEDIUM | Repeated module imports & `sys.path` mutation inside the per-symbol hot path | `miner:60-352` | Hoist imports to module top |
| MEDIUM | `validate_and_fix_data` recomputes outliers/gaps with full-series quantiles per symbol per run even when shard is unchanged | `unified_ingestion_engine.py:62` | Skip QA when checkpoint shows no new bars |
| LOW | `print()` in hot loops (incl. `print("neural_conv",…)`) causes stdout flush overhead at 530× scale | `miner:234,476` | structured logging at INFO/DEBUG |

**Frontend issues:** N/A — no frontend. The only "UI" is generated static HTML/Markdown; *Unable to verify* any SPA/bundle concerns because none exist.

**Infrastructure risks:** single machine = **single point of failure**; no caching beyond in-process config cache; no load balancing (no service); RAM is the bottleneck (full-history loads). Impact: **HIGH** at the stated 530+/1M-bar scale.

---

## 7. Database Findings

**There is no database.** Persistence is a Parquet "data lake" under `base_path` plus plain-text checkpoints. Audited as a storage schema:

| Area | Finding | Recommendation |
|---|---|---|
| Schema design | Kline schema enforced ad-hoc per write (`unified_ingestion_engine.py:304-309`); 12 `kline_fields` from config | Define one canonical typed schema (e.g. `pyarrow.schema`) and validate on read+write |
| Relationships / integrity | No referential integrity between raw shards, signatures, checkpoints, and archive; delisted archival is API-driven and lossy | Maintain a manifest/catalog table (DuckDB/SQLite) mapping symbol→shard→signature→status |
| Indexing | Parquet is unindexed for symbol/time lookups; everything is full-file scan | Partition by symbol & month; use a columnar engine (DuckDB) for predicate pushdown |
| Constraints | Duplicate timestamps only de-duped at write time; no enforced PK | Enforce `(symbol, timestamp)` uniqueness in a catalog |
| Data duplication | Same OHLCV re-read repeatedly across miner/backtest/inspect; health metrics duplicated | Single read path / cached frames |
| Scalability | One file/symbol → tens of thousands of small files as universe & history grow; non-atomic writes risk corruption | Atomic writes; consolidated dataset; lifecycle/retention policy |

---

## 8. Scalability Findings (1k → 1M+ "users"/symbols-bars)

The "users" framing doesn't map (no user-facing service). Interpreting scale as **symbols × bars × override-points**:

**What breaks first, in order:**

1. **Mining wall-clock & RAM.** Single-threaded loop × full-history loads × O(n²) override kernels. At 530 symbols × ~6y of 1h bars (~52k bars/symbol) with ~20 active points, this is the first hard wall. **HIGH.**
2. **Ingestion throughput vs. exchange rate limits.** `max_workers=4` + global `time.sleep(delay)` (`unified_ingestion_engine.py:213`) serializes pacing; the global `_request_counter` is unused dead state. **MEDIUM.**
3. **Filesystem object count** (small-file problem) and **non-atomic writes**. **MEDIUM.**
4. **Config reload cost** is mitigated by the cache, but every `get_dual_mode_context()` re-reads the full config via `load_sovereign_config()` (no memoization). **LOW–MEDIUM.**

**Recommendations:**
- **Horizontal/parallel:** `ProcessPoolExecutor`/Ray/Dask over symbols for mining; shard the universe across workers.
- **Vertical:** vectorize structural slots (one pass), replace O(n²) kernels, compute only on required windows.
- **Queue/event:** a simple work queue (Redis/RQ or even a file-based job manifest) to make ingestion→mining→backtest resumable and distributable.
- **Caching:** memoize parsed config; cache liquidity tiers per (symbol, day); reuse loaded frames across stages.
- **Storage:** move to a partitioned Parquet dataset or DuckDB; atomic writes; a catalog for incremental processing.
- **Neural:** batch transformer inference on GPU instead of per-symbol calls (currently per-symbol, and usually short-circuited to `0.0`).

---

## 9. Testing Findings

**Current state:** ad-hoc, not a suite. There is no `pytest.ini`/`pyproject`/CI config, no coverage tooling, and several `test_*` / `validate_*` files are **scripts that print**, not assertion-based tests.

- Found: `test_end_to_end.py`, `test_sovereign_suite.py`, `test_runner.py`, per-point `kronos/quant_spec/overrides/test_point_*.py`, and `scripts/validate_*_batch.py`. 167 `assert` statements exist but are concentrated in point tests and validators.
- **The E2E harness cannot pass on this branch** (miner import is broken — verified). The README's "E2E-passing" claim is therefore unsubstantiated here.
- No tests for: ingestion fetch/resume/checkpoint logic, the structural slots, the override gating engine, config loading/anchor resolution, the volatility-override chain ordering, or failure-mode behaviour of the 289 except blocks.
- Untestable code: the giant `mine_reversal_signature` function, global override switches, and `sys.argv`-dependent behaviour.

**Recommended testing pyramid:**

```
        ▲  E2E (few): full ingest→mine→backtest on a tiny fixed fixture shard set
       ┌─┴─┐ Integration: miner pipeline w/ overrides on/off; ingestion resume; config load
     ┌─┴───┴─┐ Unit (many): each point_XX kernel (numeric goldens), structural slots,
              health score, discovery filters, classifier tiers, anchor resolution
```

- **Coverage estimate today:** *Unable to verify precisely* (no coverage run is possible while the miner import is broken). By inspection, **effective coverage of the production path is near zero** — the one entrypoint that exercises it doesn't import.
- **Critical missing tests (top):** (1) miner module **imports** (would have caught TD-01 instantly); (2) volatility-chain determinism with overrides partially failing; (3) structural slot numeric goldens; (4) ingestion checkpoint/resume; (5) config-source consistency (params vs liquidity_tiers vs registry).

---

## 10. Technical Debt Register (Top 20)

Severity: 🔴 Critical / 🟠 High / 🟡 Medium. Effort: S (<1d) / M (days) / L (weeks). Priority P0–P3.

| # | Issue | Sev | Business impact | Engineering impact | Effort | Pri |
|---|---|---|---|---|---|---|
| TD-01 | Miner imports symbols missing from `point_02` → **engine won't run** | 🔴 | No signals produced; release blocked | Entrypoint dead | S | **P0** |
| TD-02 | Hardcoded `f:/kronos_v1_alt` base path + 67 `F:\` refs | 🔴 | Non-portable; only runs on one PC | Onboarding/CI impossible | S–M | **P0** |
| TD-03 | `requirements.txt` missing `numba/scipy/pydantic/sklearn`, unpinned | 🔴 | Clean install fails | Non-reproducible builds | S | **P0** |
| TD-04 | 289 `except Exception` + 13 bare `except:` swallow errors | 🟠 | Silent wrong results | Undebuggable | M | P1 |
| TD-05 | Neural conviction silently returns `0.0` (model artifacts git-ignored, exceptions eaten) | 🟠 | "Neural" slots effectively constant | Misleading capability | M | P1 |
| TD-06 | 266 backup files committed (34% of repo) | 🟠 | — | Noise, slow clones, confusion | S | P1 |
| TD-07 | "Zero-literals" obfuscation (`eps-eps`, `x/x`) + ZeroDiv risk | 🟠 | Latent crash | Unreadable | M | P1 |
| TD-08 | Magic numbers + `.get(k, DEFAULT)` literals contradict sovereignty doctrine | 🟠 | Hidden tunables | Drift risk | M | P1 |
| TD-09 | Mining single-threaded + full-history loads | 🟠 | Slow; won't scale to 530×6y | Throughput wall | M–L | P1 |
| TD-10 | God modules: `overrides/utils.py` (2920), miner fn (~315), ingestion (888) | 🟠 | — | Unmaintainable/untestable | L | P1 |
| TD-11 | Config split-brain (params + liquidity_tiers + registry; DEPRECATED keys live) | 🟠 | Inconsistent behaviour | Drift, confusion | L | P1 |
| TD-12 | No CI / no test runner / E2E can't pass | 🟠 | Regressions ship | No safety net | M | P1 |
| TD-13 | Duplicate `discover_symbols` with divergent volume filtering | 🟡 | Different universes per path | Correctness ambiguity | S | P2 |
| TD-14 | `completeness_pct` never computed (hardcoded 100) | 🟡 | QA score inflated | Misleading metric | S | P2 |
| TD-15 | Non-atomic Parquet/checkpoint writes | 🟡 | Corruption on crash | Data loss | S | P2 |
| TD-16 | O(n²) numba kernels (ECDF/Kendall) | 🟡 | Slow at scale | Perf | M | P2 |
| TD-17 | Circular import orchestrator↔kronos via inline imports | 🟡 | Fragile | Import errors | M | P2 |
| TD-18 | Global mutable override switches (thread-unsafe) | 🟡 | Wrong results under concurrency | Test pollution | M | P2 |
| TD-19 | `sys.argv`-dependent behaviour (E2E toggling) | 🟡 | Behaviour varies by launcher | Surprise | S | P2 |
| TD-20 | Dead `detect_regime` branch (always mean_reverting) | 🟡 | Regime label meaningless | Misleading | S | P3 |

---

## 11. Refactoring Roadmap

### Quick Wins (1–2 days) — high impact, low effort
1. **Fix TD-01**: restore `_load_point_02_config` / `_compute_relative_volatility` (or update miner to the new point_02 API) so the engine imports and runs. Add a one-line `tests/test_imports.py` that imports every entrypoint.
2. **Fix TD-02/TD-03**: derive `base_path` from `KRONOS_PARAMS_PATH`/env (no `f:/`); pin & complete `requirements.txt` (add `numba`, `scipy`, `pydantic`, `sklearn`, `streamlit`; `==` pins + lockfile).
3. **Purge backups (TD-06)**: `git rm -r` the 266 `.bak.*` and `_backups/`; `.gitignore` them; move root one-off scripts/reports into `tools/` or out of the repo.
4. Remove `print("neural_conv",…)` and downgrade hot-loop prints to logging.

### Short-Term (1–2 weeks) — architecture cleanup
5. Make the project a real installable package (`pyproject.toml`, proper imports) and **delete all `sys.path` hacks** (TD-17 groundwork).
6. Replace bare/broad excepts with targeted handling + logging; fail loud in the pipeline, never silently return neutral (TD-04/05).
7. Introduce a config schema (pydantic) and **consolidate the three config sources**; remove DEPRECATED-but-live keys (TD-08/11).
8. Stand up CI (lint `ruff`, type `mypy`, `pytest`) with the import test + a tiny fixture E2E (TD-12).
9. De-duplicate `discover_symbols` and the health-score logic (TD-13/14).

### Mid-Term (1–2 months) — structural
10. Decompose `mine_reversal_signature` into an ordered, testable `SignaturePipeline`; split `overrides/utils.py` and the ingestion god-module (TD-10).
11. Parallelize mining (`ProcessPoolExecutor`) and vectorize structural slots to one pass; fix O(n²) kernels (TD-09/16).
12. Atomic writes + a lightweight catalog (DuckDB/SQLite) for incremental processing (TD-15).
13. Add numeric golden tests for every override point and structural slot.

### Long-Term (3–6 months) — scalability modernization
14. Move to a partitioned Parquet dataset / DuckDB lakehouse with a manifest; distributable job orchestration (Dask/Ray or a job queue).
15. Batch GPU transformer inference; make the neural path a real, monitored capability (not a silent `0.0`).
16. Observability: structured logs, run metadata, data-quality SLAs, reproducible seeded runs.

---

## 12. Ideal Future Architecture (same functionality, better engineering)

```
kronos_alt/                         # installable package (pyproject.toml, pinned lockfile)
├── core/
│   ├── config.py                   # ONE pydantic-validated config (env-driven base_path)
│   └── types.py                    # typed Shard, Signature, DNAVector, Tier
├── ingestion/
│   ├── exchange.py                 # ccxt adapter (rate-limit, backoff, retries)
│   ├── fetch.py                    # paginated, checkpointed, parallel
│   └── quality.py                  # gaps/NaN/outliers/health (pure functions)
├── features/
│   ├── structural.py               # 8 structural slots — single vectorized pass
│   ├── overrides/                  # 100 points, each a pure fn w/ golden tests
│   └── pipeline.py                 # ordered SignaturePipeline (stage list, no god-fn)
├── neural/
│   └── predictor.py                # batched GPU inference; explicit load/fail
├── clustering/phylum.py
├── storage/
│   ├── dataset.py                  # partitioned Parquet / DuckDB, atomic writes
│   └── catalog.py                  # symbol→shard→signature→status manifest
├── backtest/                       # walk-forward, costs, ablation
├── reporting/                      # dashboards (separate from compute)
├── cli/                            # ingest / mine / backtest entrypoints
└── tests/                          # unit ▸ integration ▸ e2e (CI-gated)
```

- **Layering:** `cli → services (ingestion/features/neural/clustering) → storage`; config injected, never imported "upward."
- **Service boundaries:** ingestion, feature/mining, neural, clustering, backtest, reporting — each independently testable & runnable.
- **Domain boundaries:** `Shard` (raw market data) vs `Signature` (derived DNA) vs `Tier` (liquidity) vs `Override` (math policy) as explicit types.
- **Data flow:** identical business logic, but one read path, vectorized compute, atomic writes, a catalog for incrementality.
- **Caching:** memoized config; per-(symbol,day) tier cache; reused frames across stages.
- **Security model:** pinned/locked deps; schema+range validation on all external/file inputs; filename whitelisting; trusted-only data dir.
- **Testing strategy:** golden numeric tests per point/slot; import smoke test in CI; fixture-based E2E; coverage gate.

---

## 13. Top 10 Immediate Actions

1. **Fix the broken miner import (TD-01)** — restore/adapt `point_02` symbols; add an import smoke test. *Nothing works until this is done.*
2. **Remove the hardcoded `f:/kronos_v1_alt` path (TD-02)** — derive `base_path` from env; sweep the 67 `F:\` references.
3. **Repair `requirements.txt` (TD-03)** — add `numba/scipy/pydantic/sklearn/streamlit`, pin versions, add a lockfile.
4. **Stand up CI** (ruff + mypy + pytest) gating every push; start with the import + a tiny fixture E2E.
5. **Purge the 266 committed backups and root one-off scripts (TD-06)**; `.gitignore` them.
6. **Stop swallowing errors (TD-04)** — replace bare/broad excepts with targeted handling + logging; fail loud in the pipeline.
7. **Make the neural path honest (TD-05)** — explicit model load/failure; don't return `0.0` silently; mark neural slots unavailable when the model isn't present.
8. **Consolidate config (TD-11)** to one validated schema; delete DEPRECATED-but-live keys; reconcile the duplicate `discover_symbols` (TD-13).
9. **Parallelize + vectorize mining (TD-09/16)** and switch to atomic writes (TD-15).
10. **Replace the obfuscation antipatterns (TD-07)** (`eps-eps`, `x/x`) with named constants from a single config — eliminating the ZeroDivision risk and the literal-linter theater.

---

### Appendix — Evidence index (selected, verified)
- Broken import (empirical): `ImportError: cannot import name '_load_point_02_config' from 'kronos.quant_spec.overrides.point_02'`; required at `config/mining/reversal_signature_miner_sovereign.py:11,60`. `point_02.py` defines only `_vol_scaled_window_scalar`, `_compute_point_02_kernel`, `compute_point_02_override`.
- Hardcoded path: `params_yaml.txt:30`; 67 `F:\`/`f:/` lines across `audit_*`, `generate_md*`, `append_utils.py`, `test_end_to_end.py:27`.
- Missing deps (empirical): `numba` imported in 86 files, `scipy` 3, `pydantic` 2, `sklearn` 1, `streamlit` 1 — none in `requirements.txt`; all deps unpinned.
- Backups: 266 of 781 tracked files match `.bak|_backups/|.numba|.final`.
- Error handling: 289 `except Exception`, 13 `except:` (excluding `_backups/`).
- Sovereignty linter scope (empirical run): excludes `scripts/quant_spec/features/docs/...`; still reports literals in `backtest/backtest_runner.py:93,100`.
- Dead branch: `kronos_module/orchestrator_engine.py:70` with `reversal_window_max=50`, `reversal_min_history=100` (`params_yaml.txt:139,150`).
- Duplicates: `diff audit_script_v6.py audit_script_v7.py` = 1 substantive line.
