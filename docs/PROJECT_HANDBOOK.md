# KRONOS V1-ALT — Project Handbook

> **Read this first.** This is the plain-language guide to the whole project. If you've
> been away from the code for a while (or built it with AI help and feel lost), start
> here. It explains *what exists and why* — not what's wrong (that's the
> [Engineering Audit](../KRONOS_V1_ALT_ENGINEERING_AUDIT.md)).
>
> Companion docs: **[GLOSSARY.md](GLOSSARY.md)** (every weird word explained) and
> **[architecture.png](architecture.png)** (the picture version of this doc).

---

## 1. What is this project, in one paragraph?

KRONOS V1-ALT is a **research tool that scans hundreds of altcoin futures markets and
looks for "this coin might be about to reverse direction" moments.** It downloads price
history for ~530 USDT perpetual coins from Binance, runs each coin through a battery of
math checks (volatility, order-flow, trend-exhaustion, etc.), produces a 32-number
"fingerprint" (the *DNA vector*) describing the coin's current state, throws away the
weak signals, groups the survivors into families, and saves the results to disk. **It
does not place trades.** It is the "find the candidates" stage that would sit *in front
of* a future trading strategy.

**Plain analogy:** it's a metal detector for the crypto beach. It sweeps every patch of
sand (coin), beeps with a confidence score, throws away the bottle caps (low-confidence
noise), and keeps a log of where the real signals were.

---

## 2. The big picture (3 stages)

Everything in this repo is one of three stages, plus the config that drives them:

```
   CONFIG (the rulebook)            params_yaml.txt  +  liquidity_tiers.yaml
        │
        ▼
   ① INGESTION   →  download & clean price data    →  data/raw_shards/*.parquet
        │
        ▼
   ② MINING      →  score each coin, build the DNA  →  data/signatures/individual/*.parquet
        │
        ▼
   ③ ANALYSIS    →  backtest / report / inspect     →  *.md, *.html reports
```

That's the entire system. Every file you see belongs to one of those boxes. When you
feel lost, ask: *"which of the three stages is this file part of?"*

---

## 3. The journey of one coin (the most important section)

This is the fastest way to understand the system. Follow a single coin, **BTC/USDT**,
from start to finish.

### Step 1 — Discovery
The system asks Binance "what perpetual USDT coins exist?" and gets a list of ~530.
BTC/USDT is one of them.
*Code: `config/utils/symbol_discovery_sovereign.py` and `discover_symbols()` in
`config/ingestion/unified_ingestion_engine.py`.*

### Step 2 — Download (ingestion)
For BTC/USDT it downloads up to 6 years of **1-hour candles** (open/high/low/close/
volume, etc.), page by page, respecting Binance's rate limits. If it was downloaded
before, it only fetches the new candles since last time (that's what *checkpoints* are).
*Code: `fetch_full_history()` in `unified_ingestion_engine.py`.*

### Step 3 — Clean & quality-check
It checks for gaps, duplicate timestamps, missing values (NaN), and outliers, fixes what
it can (forward-fill, clip), and gives the data a **health score 0–100**. Then it saves
the cleaned candles to `data/raw_shards/BTC_USDT_USDT_1h.parquet`. That saved file is
called a **shard**.
*Code: `validate_and_fix_data()` in `unified_ingestion_engine.py`.*

### Step 4 — Score it (mining — the heart of the system)
The miner loads BTC's shard and runs it through a pipeline:
1. **Structural slots** — 8 microstructure measurements are computed (order-flow
   imbalance, Hurst trend-exhaustion, volatility-regime, support/resistance, etc.).
   These become slots 0, 4, 7, 8, 9, 10, 11, and 15.
   *Code: `compute_slots_sovereign()` in `kronos_module/model/structural_engine.py`.*
2. **The veto (slot 15)** — one slot acts as a bouncer. If slot 15 is too weak, BTC is
   rejected immediately and we move on. This is the *structural veto*.
3. **Bias overrides (the "points")** — optional, smarter math modules (numbered
   `point_01` … `point_100`) can replace the simple calculations with fancier ones
   (copulas, Hurst-adaptive windows, robust volatility). Each can be turned on/off in
   config. They nudge BTC's numbers up or down.
   *Code: `kronos/quant_spec/overrides/point_XX.py`, gated by `bias_override_engine.py`.*
4. **Neural conviction (slots 16–23)** — *optionally*, a transformer model (Kronos)
   looks at the price shape and outputs a "conviction" signal. **Note:** in practice
   this is usually off / unavailable (the model weights aren't in the repo), so these
   slots are often 0.
   *Code: `compute_neural_conviction()` in `kronos_module/model/kronos.py`.*
5. **Build the DNA vector** — all the above are assembled into a 32-number vector
   (slots 0–31) plus a final **confidence** score.
6. **Keep or reject** — if confidence ≥ the minimum threshold, BTC's signature is saved
   to `data/signatures/individual/BTC_USDT_USDT_signature.parquet`. Otherwise it's
   dropped.
*Code: `mine_reversal_signature()` and `mine_all_shards()` in
`config/mining/reversal_signature_miner_sovereign.py`.*

### Step 5 — Group into families (phylum)
After all coins are scored, HDBSCAN clustering groups the surviving signatures by their
structural slots. Each gets a **phylum** label (a family ID), or "noise" if it doesn't
fit any cluster.
*Code: bottom of `mine_all_shards()`.*

### Step 6 — Analyze
The backtest harness can replay history with overrides on vs. off to see if they help,
and various scripts/dashboards summarize the results.
*Code: `backtest/`, `scripts/inspect_shards.py`.*

**That's it.** Every coin goes through those six steps. Understand BTC's journey and you
understand the system.

---

## 4. The two big ideas you must understand

### Idea A — "Sovereignty" = no hardcoded numbers
The whole codebase follows a rule the original author called **sovereignty**: *no magic
numbers in the code — every number must come from the config file* (`params_yaml.txt`).
The goal was that you could tune the entire system by editing one file. There's even a
linter (`validate_sovereignty.py`) that scans for forbidden literals.

> ⚠️ Reality check: this rule is only *partly* followed. Lots of numbers still live in
> the code, and the linter skips most folders. See the audit. But knowing the *intent*
> explains a lot of the otherwise-bizarre code (like writing `eps - eps` instead of `0`
> to avoid typing the literal `0`).

### Idea B — The 100 "points" / bias overrides
The author wrote a library of ~100 numbered math modules (`point_01` … `point_100`),
each replacing a simple/naive calculation ("bias") with a more rigorous statistical one.
They can be toggled individually, and which ones apply depends on a coin's **liquidity
tier** (how heavily it trades). This is the "make the signal smarter" layer. Think of
them as **optional upgrade chips** you can plug into the scoring pipeline.

---

## 5. Folder-by-folder map

| Path | Stage | What it's for |
|---|---|---|
| `params_yaml.txt` | Config | **The rulebook.** Single source of truth for paths, thresholds, symbol filters, feature windows. Start here when changing behaviour. |
| `kronos/config/liquidity_tiers.yaml` | Config | Second config: liquidity-tier thresholds + per-"point" parameters. |
| `config/ingestion/` | ① Ingestion | Download + clean price data. `unified_ingestion_engine.py` is the main file. |
| `config/mining/` | ② Mining | The core miner that scores coins and builds DNA vectors. |
| `config/validation/` | Config | Loads the config (`load_sovereign_config.py`) and the "sovereignty" linter. |
| `config/utils/` | Support | Symbol discovery, entrypoint, dual-mode/global-prior helpers, misc tools. |
| `kronos/quant_spec/overrides/` | ② Mining | The 100 "points" (math upgrade modules) + a big shared `utils.py`. |
| `kronos/quant_spec/bias_override_engine.py` | ② Mining | Decides *whether* each point is active for a given coin/tier. |
| `kronos/features/liquidity_classifier.py` | ② Mining | Classifies each coin into a liquidity tier (very_high … micro). |
| `kronos_module/model/structural_engine.py` | ② Mining | Computes the 8 structural slots + the dual-mode context. |
| `kronos_module/model/kronos.py` | ② Mining | The vendored Kronos transformer + `KronosPredictor` (neural slots). |
| `kronos_module/orchestrator_engine.py` | ② Mining | Wires the veto + mode together; entry helpers. |
| `backtest/` | ③ Analysis | Backtest, walk-forward, ablation, metrics, reports. |
| `scripts/` | Tooling | One-off migration/validation/audit scripts. Not part of the runtime. |
| `docs/` | Docs | This handbook, the glossary, the slot manual, and ~160 AI session summaries. |
| `data/`, `logs/`, `kronos_module/models/` | Data (git-ignored) | Downloaded shards, signatures, logs, model weights. Not in git. |
| Root `*.py` (`audit_*`, `generate_md*`, `fix_*`, `dashboard*`, `temp_98.py`) | Tooling/junk | Ad-hoc scripts from development. Mostly safe to ignore; many are duplicates. |

**Tip:** 90% of the "real" system is in just five files: `params_yaml.txt`,
`unified_ingestion_engine.py`, `reversal_signature_miner_sovereign.py`,
`structural_engine.py`, and `bias_override_engine.py`. Master those first.

---

## 6. The 32 slots, in human terms

The "DNA vector" is 32 numbers. You don't need all of them memorized — here's the map.
(Full math is in [`slot_reference_manual.md`](slot_reference_manual.md).)

| Slots | Group | Meaning (plain) |
|---|---|---|
| 0, 4, 7, 8, 9, 10, 11 | **Structural** | The 8 core market-microstructure measurements: order-flow imbalance (0), trend-exhaustion / Hurst (4), and others like volatility-regime, wick-exhaustion, support/resistance proximity. |
| 15 | **The veto** | The bouncer. If weak, the coin is rejected before anything else. |
| 16–23 | **Neural** | The transformer's "conviction" features. Often 0 in practice (model usually not loaded). |
| 24–31 | **Derived/auxiliary** | Things computed from the above: volume delta, MFE proxy, neural intensity, residuals. |

> Note: docs mention slots up to 47 ("aspirational"). In the *delivered* code, only the
> 8 structural slots + neural + derived are actually populated. The rest are design
> intent, not running code.

---

## 7. How to run it

> ⚠️ **Before any of this works, three blockers from the audit must be fixed** (the
> miner currently won't even import on the `v5-cfg-engine-fix` branch, the base path is
> hardcoded to `f:/kronos_v1_alt`, and `requirements.txt` is missing packages). See the
> [audit](../KRONOS_V1_ALT_ENGINEERING_AUDIT.md), TD-01/02/03. The steps below are how
> it's *meant* to run.

1. **Install dependencies** (currently incomplete — you also need `numba scipy pydantic`):
   ```bash
   pip install -r requirements.txt
   pip install numba scipy pydantic scikit-learn   # missing from requirements.txt
   ```
2. **Tell it where the rulebook is** (this env var is required everywhere):
   ```bash
   export KRONOS_PARAMS_PATH=/absolute/path/to/params_yaml.txt   # Windows: set / $env:
   ```
   Also set `base_path:` inside `params_yaml.txt` to a real folder on your machine.
3. **Download data (ingestion):**
   ```bash
   python -m config.ingestion.unified_ingestion_engine
   ```
4. **Score coins (mining):**
   ```bash
   python -m config.mining.reversal_signature_miner_sovereign
   ```
5. **Quick end-to-end smoke test** (uses whatever shards are already on disk):
   ```bash
   python test_end_to_end.py
   ```
6. **Inspect / backtest:**
   ```bash
   python scripts/inspect_shards.py
   python backtest/run_backtest.py
   ```

**What you should see:** ingestion prints per-symbol health scores and writes
`data/raw_shards/*.parquet`; mining prints per-symbol confidence lines and writes
`data/signatures/individual/*.parquet`; the E2E harness prints a sequence of step
banners ending in a summary.

---

## 8. Key design decisions & history (why it looks like this)

- **Config-driven everything ("sovereignty").** The author wanted one file to control
  the whole system and a linter to enforce it. This is why numbers are pushed into YAML
  and why you'll see odd constructs to avoid literals.
- **The 100 "points".** Built in batches over months (you can see "Batch 2/3/4/5" in the
  docs and commit history). Each point is a self-contained statistical upgrade so they
  could be added incrementally and ablated (tested on/off).
- **Two modes — "individual" vs "global prior".** The system can score each coin on its
  own (*individual*, the primary mode) or blend in a market-wide *global prior* (an
  ablatable add-on). Toggled in config.
- **"Option B" = real shards only.** A deliberate decision to mine only from actual
  downloaded data on disk, never synthetic/placeholder data.
- **Vendored Kronos transformer.** `kronos_module/model/kronos.py` is a third-party
  open-source model copied into the repo to provide the optional "neural conviction."
- **Parquet files instead of a database.** Simple, fast for columnar analytics, no DB to
  run. The trade-off (many small files, no transactions) is covered in the audit.
- **The ~160 docs in `docs/`.** These are *session summaries* — a log of what each
  development session changed. They're history, not a manual. **This handbook + the
  glossary are meant to replace them as your starting point.** Don't try to read all 160.

---

## 9. When you feel lost — a checklist

1. Which of the **3 stages** (ingestion / mining / analysis) am I in?
2. Re-read **§3, the journey of one coin.** Map your file to a step.
3. Unknown word? → **[GLOSSARY.md](GLOSSARY.md).**
4. "Where does this number come from?" → it's almost always `params_yaml.txt` or
   `liquidity_tiers.yaml`.
5. "What's broken / why won't it run?" → the
   [Engineering Audit](../KRONOS_V1_ALT_ENGINEERING_AUDIT.md), Top-10 actions.
6. Still stuck? The five core files in §5 are the whole system — read those, ignore the
   rest.

---

## 10. Suggested first week (if you're re-onboarding)

- **Day 1:** Read this handbook + the glossary. Open the five core files and just skim.
- **Day 2:** Fix the 3 P0 blockers (audit TD-01/02/03) so the code actually runs locally.
- **Day 3:** Run ingestion on ~5 symbols and mining on them; watch one coin's numbers.
- **Day 4:** Pick one "point" (e.g. `point_02`) and trace exactly how it changes a result.
- **Day 5:** Run the backtest with overrides on vs. off; read the report it produces.

By the end you'll have rebuilt your mental model from the ground up.
