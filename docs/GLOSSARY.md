# KRONOS V1-ALT — Glossary

Plain-language definitions of every term you'll meet in this codebase. When a word in the
[Project Handbook](PROJECT_HANDBOOK.md) or the code confuses you, look it up here.

> Two kinds of terms are mixed below: **standard quant/finance terms** and
> **project-invented terms** (marked 🏷️). The invented ones are the ones causing most of
> the "I feel lost" feeling — they're just nicknames the author/AI gave to ordinary ideas.

---

## Core project terms

**KRONOS V1-ALT** — The name of this project. "V1-ALT" = version 1, the *altcoin* 1-hour
variant. ("KRONOS" is also the name of the third-party neural model it vendors.)

🏷️ **Sovereignty / sovereign** — The project's house rule: *no hardcoded numbers in code;
every value must come from the config file* (`params_yaml.txt`). "Sovereign config" just
means "the official config." `validate_sovereignty.py` is the linter that enforces it.
*Why it matters:* it explains weird code written to avoid typing literal numbers.

🏷️ **Shard** — A single coin's saved price-history file, e.g.
`data/raw_shards/BTC_USDT_USDT_1h.parquet`. Just "one Parquet file = one coin's candles."

🏷️ **Signature** — A single coin's *result* file after mining, containing its DNA vector +
confidence + metadata. Saved under `data/signatures/individual/`.

🏷️ **DNA vector / 32-slot causal DNA** — The 32-number fingerprint describing a coin's
current state. "Causal" = only uses past data, never peeks into the future. "DNA" is just
a nickname for "feature vector."

🏷️ **Slot** — One of the 32 numbers in the DNA vector. `slot_00` … `slot_31`. Each slot
measures one thing (order flow, trend exhaustion, etc.). See
[`slot_reference_manual.md`](slot_reference_manual.md).

🏷️ **Structural slots** — The 8 "real" hand-built measurements (slots 0, 4, 7, 8, 9, 10,
11, 15). These are the core of the signal.

🏷️ **Veto / structural veto / slot_15** — A gate. `slot_15` is computed first; if it's too
weak, the coin is rejected immediately ("vetoed") before wasting effort on the rest. Think
"bouncer at the door."

🏷️ **Point / bias override / "the 100 points"** — A numbered math module
(`point_01` … `point_100`) that replaces a simple calculation with a more rigorous
statistical one. "Bias" here means "a crude shortcut we want to upgrade." Each point can be
switched on/off in config. Think "optional upgrade chips."

🏷️ **Bias Override Engine** — The component (`bias_override_engine.py`) that decides
*whether* a given point should fire for a given coin, based on the coin's liquidity tier
and the point's status. It doesn't do the math itself — it just says yes/no.

🏷️ **Registry (BiasOverrideRegistry)** — The list of all 100 points and their status
(implemented / planned / etc.), loaded from a YAML file.

🏷️ **Phylum** — The family label assigned to a coin by HDBSCAN clustering after mining.
Coins with similar structural slots get the same phylum; oddballs get "noise." (Biology
borrowed the word "phylum" = a broad group of organisms.)

🏷️ **Individual mode vs Global prior mode** — Two ways to score. *Individual* = score each
coin purely on its own data (the default/primary). *Global prior* = also blend in a
market-wide signal. "Ablatable" means the global part can be switched off for experiments.

🏷️ **Dual-mode** — Just the name for "the system supports both individual and global-prior
modes."

🏷️ **Option B / real shards only** — A design decision: mine only from real downloaded
data on disk, never from synthetic/placeholder data. "Option B" is leftover naming from a
design choice between alternatives.

🏷️ **Proxy / proxy hardening** — A "proxy" is a simplified stand-in measurement (e.g.
using candle wicks as a *proxy* for buying/selling pressure). "Proxy hardening" was a phase
of work making those stand-ins more robust (multi-window, outlier-resistant). You'll see
"Phase 1/2/3 proxy hardening" in docs and commits.

🏷️ **Sovereign entrypoint** — `config/utils/sovereign_entrypoint.py`, the one official
function (`get_sovereign_config()`) everything calls to read config.

---

## Config & infrastructure terms

**`params_yaml.txt`** — The main config file ("the rulebook"). Despite the `.txt`
extension it's YAML. Single source of truth for paths, thresholds, filters, windows.

**`liquidity_tiers.yaml`** — The *second* config file, holding liquidity-tier thresholds
and each point's parameters. (Yes, having two configs is confusing — see the audit.)

**`KRONOS_PARAMS_PATH`** — The environment variable that tells the code where
`params_yaml.txt` lives. Required; nothing runs without it.

**Anchor / `!join` (YAML)** — YAML features used in the config. `&name` defines an anchor,
`*name` reuses it, and `!join [a, b]` glues strings together (used to build file paths from
`base_path`).

**Checkpoint** — A small saved marker (e.g. `last_ts_BTC_USDT.txt`) recording the last
downloaded timestamp, so the next run only fetches *new* candles instead of re-downloading
everything.

**Parquet** — A compact, columnar file format for tabular data. Fast for analytics. This
project uses Parquet files instead of a database.

**ccxt** — The open-source Python library used to talk to Binance's API.

**HDBSCAN** — A clustering algorithm (groups similar items without you specifying how many
groups). Used to assign phylum families.

**Health score** — A 0–100 quality rating ingestion gives each coin's data based on gaps,
NaNs, duplicates, and outliers.

---

## Quant / finance terms (standard, not invented here)

**OHLCV** — Open, High, Low, Close, Volume — the five numbers describing one price candle.

**Kline / candle** — One time-bucket of OHLCV data. Here each candle = 1 hour.

**Perpetual / perp / USDT perpetual** — A type of crypto futures contract with no expiry,
priced in USDT. This project targets USDT perpetuals.

**Timeframe** — The candle size. Here it's `1h` (one hour).

**Reversal** — When price stops going one direction and turns the other way. The whole
project hunts for likely reversals.

**Order Flow Imbalance (OFI)** — Whether buyers or sellers are dominating, from volume
data. (slot_00.)

**Hurst exponent** — A number saying whether price is trending (persistent) or
mean-reverting (choppy). (slot_04.)

**VPIN** — "Volume-synchronized Probability of Informed Trading" — a measure of
toxic/informed order flow.

**Amihud illiquidity** — How much price moves per unit of volume; a liquidity measure.

**ADX** — Average Directional Index; a trend-strength indicator (used for regime
detection).

**Wick exhaustion** — Long candle "wicks" (shadows) suggesting a move is running out of
steam.

**Support / Resistance (S/R)** — Price levels where the market has historically bounced
(support) or stalled (resistance).

**Volatility** — How much price swings. Many points compute different robust volatility
estimators (Yang-Zhang, Garman-Klass, Parkinson, MAD-based, GARCH, etc.).

**Tail risk / VaR / Expected Shortfall (ES) / EVT** — Measures of rare, extreme-loss
scenarios. VaR = "loss you won't exceed X% of the time"; ES = "average loss when it's that
bad."

**Copula / Clayton copula / Kendall's tau** — Statistics for how two assets move together,
especially in extreme tails. Used in `point_50`.

**Skewness / kurtosis** — Shape of the return distribution: skew = lopsidedness, kurtosis =
fat tails.

**Beta / beta-neutral** — Sensitivity to the overall market; "beta-neutral" strips out
market-wide movement to isolate a coin's own behaviour.

**MFE** — Maximum Favorable Excursion; how far a trade moved in your favor at best.

**Purging & embargo (combinatorial)** — A backtesting hygiene technique to stop training
data from leaking into test data across overlapping time windows. (`point_35`.)

**Walk-forward / ablation / backtest** — Ways to evaluate the system on history.
*Backtest* = replay the past. *Walk-forward* = repeatedly train-then-test moving forward in
time. *Ablation* = turn a feature off to measure its contribution.

**Liquidity tier** — A coin's trading-activity bucket: `very_high | high | medium | low |
micro`. Determines which points apply.

---

## Neural-model terms

**Kronos (the model)** — A third-party transformer model for financial time series,
vendored into `kronos_module/model/kronos.py`. Provides the optional "neural conviction."

**KronosPredictor** — The wrapper class that runs the Kronos model to produce neural slots
(16–23). *Note:* usually inactive because the model weights aren't shipped in the repo.

**Neural conviction** — The model's confidence-like output for a coin. Feeds slots 16–23.
In practice often `0.0` (model not loaded / errors swallowed).

**Tokenizer / BSQuantizer / hidden state / embedding** — Internals of the transformer.
"Embedding" = a numeric representation of the price shape; the conviction is derived from
it.

**Mixed precision / AMP / float16 / CUDA** — GPU-performance settings for running the
model.

---

## Words that mean "zero" or "one" in this code (sovereignty side-effects)

Because of the no-literals rule, the code sometimes avoids typing `0` or `1` directly:

- `eps - eps` → means **0** (epsilon minus itself).
- `x / x` or `strength_add / strength_add` → means **1**.
- `neural["strength_add"] - neural["strength_add"]` → means **0**.

These are not clever — they're workarounds for the linter, and they're a known risk (see
the audit). If you see them, mentally substitute `0` or `1`.
