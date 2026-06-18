# KRONOS V5 — Special Files Uniformity Dry-Run Plan

**Date:** 2026-06-15
**Canonical Target:**
```python
def compute_point_XX_override(
    df: pd.DataFrame,
    W_t: np.ndarray,
    epsilon_t: np.ndarray,
    symbol: str = '',
    # Keep genuine extra parameters here (do NOT remove)
    **kwargs: Any
) -> pd.Series:
```

**Safety Rules:**
- `.bak.uniformity` backup created before every edit
- No core logic changed — only signature + config wiring
- Idempotent — no duplicate injection
- Point 62: scalar → array conversion with internal unwrap

---

## File 1: point_46.py — Cross-Sectional Information-Gain Feature Selection

### Current Signature
```python
def compute_point_46_override(
    df: pd.DataFrame,
    feature_cols: List[str],
    target_col: str,
    W_t: np.ndarray,
    epsilon_t: np.ndarray,
    symbol: str = ''
) -> pd.DataFrame:
```

### Proposed Signature
```python
def compute_point_46_override(
    df: pd.DataFrame,
    feature_cols: List[str],
    target_col: str,
    W_t: np.ndarray,
    epsilon_t: np.ndarray,
    symbol: str = '',
    **kwargs: Any
) -> pd.DataFrame:
```

### Changes
| Change | Description |
|--------|-------------|
| ✅ Add `**kwargs: Any` | After `symbol: str = ''`, before closing paren |
| ✅ Keep `feature_cols`, `target_col` | Genuine extra params (not removed) |
| ✅ Keep `pd.DataFrame` return | Multi-column output (mask for each feature) — legitimate, no change |
| ⏭️ Skip cfg/engine injection | Function body does not reference `cfg` or `engine` |

### Diff
```diff
 def compute_point_46_override(
     df: pd.DataFrame,
     feature_cols: List[str],
     target_col: str,
     W_t: np.ndarray,
     epsilon_t: np.ndarray,
     symbol: str = ''
+    **kwargs: Any
 ) -> pd.DataFrame:
```

---

## File 2: point_47.py — Rolling DTW Alignment Matrix

### Current Signature
```python
def compute_point_47_override(
    df: pd.DataFrame,
    target_x_col: str,
    target_y_col: str,
    W_t: np.ndarray,
    epsilon_t: np.ndarray,
    symbol: str = ''
) -> pd.DataFrame:
```

### Proposed Signature
```python
def compute_point_47_override(
    df: pd.DataFrame,
    target_x_col: str,
    target_y_col: str,
    W_t: np.ndarray,
    epsilon_t: np.ndarray,
    symbol: str = '',
    **kwargs: Any
) -> pd.DataFrame:
```

### Changes
| Change | Description |
|--------|-------------|
| ✅ Add `**kwargs: Any` | After `symbol: str = ''` |
| ✅ Keep `target_x_col`, `target_y_col` | Genuine extra params |
| ✅ Keep `pd.DataFrame` return | Single-column DataFrame (`dtw_similarity`) — legitimate |
| ⏭️ Skip cfg/engine injection | No `cfg` or `engine` usage in body |

### Diff
```diff
 def compute_point_47_override(
     df: pd.DataFrame,
     target_x_col: str,
     target_y_col: str,
     W_t: np.ndarray,
     epsilon_t: np.ndarray,
     symbol: str = ''
+    **kwargs: Any
 ) -> pd.DataFrame:
```

---

## File 3: point_49.py — Asymmetric Sign-Information Normalizer

### Current Signature
```python
def compute_point_49_override(
    df: pd.DataFrame,
    W_t: np.ndarray,
    epsilon_t: np.ndarray,
    target_col: str = "close",
    symbol: str = ''
) -> pd.Series:
```

### Proposed Signature
```python
def compute_point_49_override(
    df: pd.DataFrame,
    W_t: np.ndarray,
    epsilon_t: np.ndarray,
    target_col: str = "close",
    symbol: str = '',
    **kwargs: Any
) -> pd.Series:
```

### Changes
| Change | Description |
|--------|-------------|
| ✅ Add `**kwargs: Any` | After `symbol: str = ''` |
| ✅ Keep `target_col` | Genuine extra param (default `"close"`) |
| ✅ Already returns `pd.Series` with `name="z_asym"` | Canonical-correct |
| ⏭️ Skip cfg/engine injection | No `cfg` or `engine` usage |

### Diff
```diff
 def compute_point_49_override(
     df: pd.DataFrame,
     W_t: np.ndarray,
     epsilon_t: np.ndarray,
     target_col: str = "close",
     symbol: str = ''
+    **kwargs: Any
 ) -> pd.Series:
```

---

## File 4: point_50.py — Cross-Asset Clayton Copula

### Current Signature
```python
def compute_point_50_override(
    df: pd.DataFrame,
    target_x_col: str,
    target_y_col: str,
    W_t: np.ndarray,
    epsilon_t: np.ndarray,
    symbol: str = "",
) -> pd.DataFrame:
```

### Proposed Signature
```python
def compute_point_50_override(
    df: pd.DataFrame,
    target_x_col: str,
    target_y_col: str,
    W_t: np.ndarray,
    epsilon_t: np.ndarray,
    symbol: str = "",
    **kwargs: Any
) -> pd.DataFrame:
```

### Changes
| Change | Description |
|--------|-------------|
| ✅ Add `**kwargs: Any` | After `symbol: str = ""` |
| ✅ Keep `target_x_col`, `target_y_col` | Genuine extra params |
| ✅ Keep `pd.DataFrame` return | Single-column DataFrame — legitimate |
| ⏭️ Skip cfg/engine injection | No `cfg` or `engine` usage |

### Diff
```diff
 def compute_point_50_override(
     df: pd.DataFrame,
     target_x_col: str,
     target_y_col: str,
     W_t: np.ndarray,
     epsilon_t: np.ndarray,
     symbol: str = "",
+    **kwargs: Any
 ) -> pd.DataFrame:
```

---

## File 5: point_62.py — Ledoit-Wolf Shrinkage (SPECIAL)

### Current Signature
```python
def compute_point_62_override(
    df: pd.DataFrame,
    W_t: int,
    epsilon_t: float,
    asset_cols: List[str]
) -> pd.DataFrame:
```

### Proposed Signature
```python
def compute_point_62_override(
    df: pd.DataFrame,
    W_t: np.ndarray,
    epsilon_t: np.ndarray,
    asset_cols: List[str],
    symbol: str = '',
    **kwargs: Any
) -> pd.DataFrame:
```

### Special Handling — Scalar → Array Conversion
The kernel `_causal_ledoit_wolf_kernel` expects `W_t: int` and `epsilon_t: float`. We add an unwrap inside:
```python
    # Unwrap scalar values from canonical array params
    w = int(W_t[0]) if isinstance(W_t, np.ndarray) else int(W_t)
    eps = float(epsilon_t[0]) if isinstance(epsilon_t, np.ndarray) else float(epsilon_t)
```
Then pass `w` and `eps` to the kernel instead of `W_t` and `epsilon_t`.

### Changes
| Change | Description |
|--------|-------------|
| ✅ Add `**kwargs: Any` | After `symbol: str = ''` |
| ✅ Add `symbol: str = ''` | Missing canonical param |
| ✅ Convert `W_t: int` → `W_t: np.ndarray` | Canonical type + internal unwrap |
| ✅ Convert `epsilon_t: float` → `epsilon_t: np.ndarray` | Canonical type + internal unwrap |
| ✅ Keep `asset_cols: List[str]` | Genuine extra param |
| ✅ Keep `pd.DataFrame` return | Covariance matrix — legitimate |
| ⏭️ Skip cfg/engine injection | No `cfg` or `engine` usage |
| 💥 **BREAKING CHANGE** | Any external caller passing `W_t=int` or `epsilon_t=float` will break |

### Diff
```diff
 def compute_point_62_override(
     df: pd.DataFrame,
-    W_t: int,
-    epsilon_t: float,
-    asset_cols: List[str]
+    W_t: np.ndarray,
+    epsilon_t: np.ndarray,
+    asset_cols: List[str],
+    symbol: str = '',
+    **kwargs: Any
 ) -> pd.DataFrame:

# Inside function body, before kernel call:
+    w = int(W_t[0]) if isinstance(W_t, np.ndarray) else int(W_t)
+    eps = float(epsilon_t[0]) if isinstance(epsilon_t, np.ndarray) else float(epsilon_t)
```

---

## Summary of Changes

| File | `**kwargs` | `symbol` | Type Changes | Return | cfg/engine |
|------|:----------:|:--------:|--------------|--------|:----------:|
| point_46.py | ✅ ADD | Already has | None | pd.DataFrame (keep) | Skip |
| point_47.py | ✅ ADD | Already has | None | pd.DataFrame (keep) | Skip |
| point_49.py | ✅ ADD | Already has | None | pd.Series (already correct) | Skip |
| point_50.py | ✅ ADD | Already has | None | pd.DataFrame (keep) | Skip |
| point_62.py | ✅ ADD | ✅ ADD | W_t: int→np.ndarray, eps: float→np.ndarray | pd.DataFrame (keep) | Skip |

**Total:** 5 files, 0 cfg/engine injections (none needed), 5 `**kwargs` additions, 1 point_62 scalar→array conversion + `symbol` addition.

---

## Execution Plan (if confirmed)
1. Set `DRY_RUN = False` and run a targeted fix script
2. Each file gets a `.bak.uniformity` backup before edit
3. After apply: verify by re-reading each file's signature
4. Run `test_sovereign_suite.py` or smoke test to confirm no regressions

---

## ⚠️ Breaking Change Warning — point_62.py
If any external code calls `compute_point_62_override(W_t=100, epsilon_t=0.1, ...)` with scalar values, the change to `np.ndarray` types will break those callers. **Search the codebase for callers before applying.**
