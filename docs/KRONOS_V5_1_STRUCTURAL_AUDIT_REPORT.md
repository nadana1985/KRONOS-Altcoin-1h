# KRONOS V5 — SUPREME QUALITY ASSURANCE STRUCTURAL AUDIT REPORT

**Scope:** 100 point files (point_01.py → point_100.py)
**Engine:** Python 3.13 static AST analysis

---

## DIMENSION 1: HARDCODED PRIORS AUDIT (Parameter Decoupling)

Files with hardcoded magic numbers / inline fallback values in the CPython adapter layer:

| File | Line | Variable | Value | Pattern |
|------|------|----------|-------|---------|
| point_19.py | 127 | `raw_wick` | `0.5` | direct assignment |
| point_20.py | 144 | `raw_val` | `0.5` | direct assignment |
| point_23.py | 133 | `raw_val` | `0.5` | direct assignment |
| point_33.py | 99 | `raw_val` | `0.5` | direct assignment |
| point_35.py | 72 | `int` | `24` | direct assignment |
| point_43.py | 43 | `ortho` | `0.5` | direct assignment |
| point_50.py | 271 | `n_points` | `300` | direct assignment |
| point_51.py | 61 | `baseline` | `0.01` | direct assignment |
| point_51.py | 107 | `n_points` | `1000` | direct assignment |
| point_52.py | 72 | `baseline` | `0.01` | direct assignment |
| point_52.py | 105 | `n_points` | `200` | direct assignment |
| point_53.py | 27 | `v` | `1e-8` | direct assignment |
| point_53.py | 63 | `scale_exp` | `50.0` | direct assignment |
| point_53.py | 95 | `baseline` | `0.01` | direct assignment |
| point_53.py | 145 | `n_points` | `200` | direct assignment |
| point_53.py | 158 | `Lambda` | `0.5` | direct assignment |
| point_54.py | 31 | `alpha_g` | `0.08` | direct assignment |
| point_54.py | 32 | `beta_g` | `0.85` | direct assignment |
| point_54.py | 36 | `omega_1` | `1e-8` | direct assignment |
| point_54.py | 37 | `omega_2` | `1e-8` | direct assignment |
| point_54.py | 67 | `dcc_a` | `0.2` | direct assignment |
| point_54.py | 68 | `dcc_b` | `0.99` | direct assignment |
| point_54.py | 81 | `p` | `2.0` | direct assignment |
| point_54.py | 106 | `dyn_corr` | `0.99` | direct assignment |
| point_54.py | 139 | `baseline` | `0.01` | direct assignment |
| point_54.py | 157 | `var1` | `1e-6` | direct assignment |
| point_54.py | 167 | `var2` | `1e-6` | direct assignment |
| point_54.py | 182 | `var2` | `1e-6` | direct assignment |
| point_54.py | 201 | `n_points` | `200` | direct assignment |
| point_55.py | 37 | `mean_c` | `1e-8` | direct assignment |
| point_55.py | 81 | `baseline` | `0.01` | direct assignment |
| point_55.py | 124 | `n_points` | `200` | direct assignment |
| point_56.py | 101 | `baseline` | `0.01` | direct assignment |
| point_56.py | 143 | `n_points` | `200` | direct assignment |
| point_56.py | 150 | `beta` | `1.2` | direct assignment |
| point_56.py | 151 | `alpha` | `0.0001` | direct assignment |
| point_57.py | 96 | `baseline` | `0.01` | direct assignment |
| point_57.py | 131 | `n_points` | `200` | direct assignment |
| point_58.py | 26 | `w` | `50` | direct assignment |
| point_58.py | 108 | `baseline` | `0.01` | direct assignment |
| point_58.py | 147 | `n_points` | `200` | direct assignment |
| point_59.py | 26 | `w` | `50` | direct assignment |
| point_59.py | 74 | `lam` | `0.01` | direct assignment |
| point_59.py | 75 | `lam` | `0.99` | direct assignment |
| point_59.py | 103 | `baseline` | `0.1` | direct assignment |
| point_59.py | 141 | `n_points` | `200` | direct assignment |
| point_60.py | 28 | `w` | `20` | direct assignment |
| point_60.py | 96 | `baseline` | `0.01` | direct assignment |
| point_60.py | 135 | `n_points` | `200` | direct assignment |
| point_61.py | 146 | `baseline_fallback` | `0.02` | direct assignment |
| point_61.py | 165 | `n` | `200` | direct assignment |
| point_62.py | 163 | `n_days` | `252` | direct assignment |
| point_63.py | 29 | `a0` | `2.50662823884` | direct assignment |
| point_63.py | 31 | `a2` | `41.39119773534` | direct assignment |
| point_63.py | 34 | `b2` | `23.08336743743` | direct assignment |
| point_63.py | 36 | `b4` | `3.13082909833` | direct assignment |
| point_63.py | 39 | `c2` | `4.85014127135` | direct assignment |
| point_63.py | 40 | `c3` | `2.32121276858` | direct assignment |
| point_63.py | 41 | `d1` | `3.5438892008` | direct assignment |
| point_63.py | 42 | `d2` | `1.63706780097` | direct assignment |
| point_63.py | 177 | `n` | `1000` | direct assignment |
| point_64.py | 154 | `n` | `500` | direct assignment |
| point_65.py | 155 | `n` | `1000` | direct assignment |
| point_66.py | 66 | `max_iter` | `50` | direct assignment |
| point_66.py | 172 | `n` | `300` | direct assignment |
| point_66.py | 175 | `true_mean` | `0.0005` | direct assignment |
| point_66.py | 197 | `eval_idx` | `160` | direct assignment |
| point_67.py | 202 | `n` | `300` | direct assignment |
| point_68.py | 185 | `n` | `500` | direct assignment |
| point_68.py | 218 | `eval_idx` | `450` | direct assignment |
| point_69.py | 155 | `n` | `300` | direct assignment |
| point_70.py | 158 | `n` | `600` | direct assignment |
| point_71.py | 165 | `n` | `1000` | direct assignment |
| point_72.py | 157 | `n` | `1000` | direct assignment |
| point_73.py | 259 | `n` | `1000` | direct assignment |
| point_74.py | 42 | `target_drift` | `0.5` | direct assignment |
| point_74.py | 170 | `n` | `1000` | direct assignment |
| point_75.py | 186 | `n` | `1000` | direct assignment |
| point_76.py | 226 | `n` | `1000` | direct assignment |
| point_77.py | 40 | `max_iter` | `100` | direct assignment |
| point_77.py | 41 | `tol` | `1e-12` | direct assignment |
| point_77.py | 273 | `n` | `1000` | direct assignment |
| point_78.py | 29 | `int` | `50` | direct assignment |
| point_78.py | 168 | `vol_window` | `50` | direct assignment |
| point_78.py | 183 | `n` | `1000` | direct assignment |
| point_79.py | 192 | `n` | `1000` | direct assignment |
| point_80.py | 41 | `a0` | `2.50662823884` | direct assignment |
| point_80.py | 43 | `a2` | `41.39119773534` | direct assignment |
| point_80.py | 46 | `b2` | `23.08336743743` | direct assignment |
| point_80.py | 48 | `b4` | `3.13082909833` | direct assignment |
| point_80.py | 52 | `c2` | `4.85014127135` | direct assignment |
| point_80.py | 53 | `c3` | `2.32121276858` | direct assignment |
| point_80.py | 54 | `c4` | `0.27415441315` | direct assignment |
| point_80.py | 97 | `int` | `252` | direct assignment |
| point_80.py | 156 | `denom` | `1e-6` | direct assignment |
| point_80.py | 236 | `n` | `1000` | direct assignment |
| point_81.py | 38 | `minimum` | `1e12` | direct assignment |
| point_81.py | 227 | `n` | `500` | direct assignment |
| point_82.py | 153 | `n` | `100` | direct assignment |
| point_83.py | 177 | `n` | `1000` | direct assignment |
| point_84.py | 231 | `n` | `1000` | direct assignment |
| point_85.py | 85 | `err_var` | `1e-12` | direct assignment |
| point_85.py | 201 | `n` | `1000` | direct assignment |
| point_86.py | 256 | `n` | `500` | direct assignment |
| point_87.py | 171 | `n` | `1000` | direct assignment |
| point_88.py | 69 | `exp_val` | `50.0` | direct assignment |
| point_88.py | 157 | `n` | `1000` | direct assignment |
| point_89.py | 104 | `int` | `2` | direct assignment |
| point_89.py | 157 | `max_iter` | `10` | direct assignment |
| point_89.py | 167 | `d` | `1e-12` | direct assignment |
| point_89.py | 224 | `d` | `1e-12` | direct assignment |
| point_89.py | 310 | `K` | `2` | direct assignment |
| point_89.py | 325 | `n` | `1000` | direct assignment |
| point_90.py | 30 | `int` | `20` | direct assignment |
| point_90.py | 181 | `n` | `1000` | direct assignment |
| point_91.py | 77 | `v_mean` | `1e-12` | direct assignment |
| point_91.py | 181 | `n` | `1000` | direct assignment |
| point_92.py | 150 | `n` | `1000` | direct assignment |
| point_93.py | 73 | `cutoff` | `1e-6` | direct assignment |
| point_93.py | 163 | `n` | `1000` | direct assignment |
| point_94.py | 105 | `n` | `1000` | direct assignment |
| point_95.py | 100 | `n` | `100` | direct assignment |
| point_96.py | 175 | `n` | `100` | direct assignment |
| point_97.py | 149 | `n` | `100` | direct assignment |
| point_98.py | 22 | `int` | `20` | direct assignment |
| point_98.py | 107 | `n` | `100` | direct assignment |
| point_99.py | 71 | `max_iter` | `100` | direct assignment |
| point_99.py | 72 | `tol` | `1e-6` | direct assignment |
| point_99.py | 86 | `var_i` | `1e-8` | direct assignment |
| point_99.py | 164 | `n` | `100` | direct assignment |
| point_100.py | 23 | `int` | `20` | direct assignment |
| point_100.py | 74 | `avg_vol` | `1e-4` | direct assignment |
| point_100.py | 156 | `n` | `100` | direct assignment |

**Total hardcoded priors flagged: 133**

**Remediation pattern:**  Replace `kwargs.get('param', 100)` → `kwargs.get('param', _DEFAULT_CONFIG['param'])`

---

## DIMENSION 2: CRITICAL POINTS DEEP DIVE (Sovereign Core)

High-complexity blocks: Points 01, 11, 47, 48, 50, 54, 61, 62

| File | Lines | Sig OK | Named Return | Contiguity Calls | njit Blocks | Hardcoded Prior Flags | Status |
|------|-------|--------|-------------|-----------------|-------------|----------------------|--------|
| point_01.py | 168 | NO | YES | 0 | 0 | 0 | WARN: SIG |
| point_11.py | 203 | YES | YES | 0 | 0 | 0 | PASS |
| point_47.py | 87 | NO | NO | 0 | 0 | 0 | WARN: SIG, RETURN |
| point_48.py | 112 | YES | YES | 0 | 0 | 0 | PASS |
| point_50.py | 319 | NO | NO | 0 | 1 | 1 | WARN: SIG, RETURN, PANDAS-IN-NJIT |
| point_54.py | 226 | NO | YES | 0 | 0 | 13 | WARN: SIG, PRIORS(13) |
| point_61.py | 178 | NO | NO | 0 | 1 | 2 | WARN: SIG, RETURN |
| point_62.py | 208 | YES | NO | 0 | 1 | 1 | WARN: RETURN |

**Deep Inspection Notes:**

### point_01.py

- Signature: `def compute_point_01_override(`
- Return structure: `return pd.Series(veto_mask, index=slot_15.index, name="veto_mask")`

### point_11.py

- Signature: `def compute_point_11_override(df: pd.DataFrame, W_t: np.ndarray, epsilon_t: np.ndarray, symbol: str = "", **kwargs: Any)`
- Return structure: `return pd.Series(S_t, index=index, name="vses_smoothed_feature")`

### point_47.py

- Signature: `def compute_point_47_override(`
- Return structure: ``

### point_48.py

- Signature: `def compute_point_48_override(df: pd.DataFrame, W_t: np.ndarray, epsilon_t: np.ndarray, symbol: str = "", **kwargs: Any)`
- Return structure: `return pd.Series(hma_vals, index=df.index, name="hma_wavelet")`

### point_50.py

- Signature: `def compute_point_50_override(`
- Return structure: ``
- ⚠️  Pandas op in nopython at line 24: `- Transport Boundary: output is pd.Series aligned to df.index.`

### point_54.py

- Signature: `def compute_point_54_override(`
- Return structure: `market_returns_series = pd.Series(market_r, index=test_df.index)`

### point_61.py

- Signature: `def compute_point_61_override(`
- Return structure: `return raw_vol if isinstance(raw_vol, pd.Series) else pd.Series(0.02, index=df.index)`

### point_62.py

- Signature: `def compute_point_62_override(df: pd.DataFrame, W_t: np.ndarray, epsilon_t: np.ndarray, symbol: str = "", **kwargs: Any)`
- Return structure: ``

---

## DIMENSION 3: SIGNATURE UNIFORMITY & COMPLIANCE GATEWAY

Canonical V5 footprint:
```
def compute_point_XX_override(
    df: pd.DataFrame,
    W_t: np.ndarray,
    epsilon_t: np.ndarray,
    symbol: str = '',
    **kwargs: Any
) -> pd.Series:
```

| File | Compliant | Notes |
|------|-----------|-------|
| point_01.py | ❌ FAIL | `def compute_point_01_override(` |
| point_02.py | ❌ FAIL | `def compute_point_02_override(` |
| point_03.py | ❌ FAIL | `def compute_point_03_override(` |
| point_04.py | ❌ FAIL | `def compute_point_04_override(` |
| point_05.py | ❌ FAIL | `def compute_point_05_override(` |
| point_06.py | ❌ FAIL | `def compute_point_06_override(` |
| point_07.py | ❌ FAIL | `def compute_point_07_override(` |
| point_08.py | ❌ FAIL | `def compute_point_08_override(` |
| point_09.py | ❌ FAIL | `def compute_point_09_override(` |
| point_10.py | ❌ FAIL | `def compute_point_10_override(` |
| point_11.py | ✅ PASS | `def compute_point_11_override(df: pd.DataFrame, W_t: np.ndarray, epsilon_t: np.ndarray, symbol: str = "", **kwargs: Any)` |
| point_12.py | ❌ FAIL | `def compute_point_12_override(` |
| point_13.py | ❌ FAIL | `def compute_point_13_override(` |
| point_14.py | ❌ FAIL | `def compute_point_14_override(` |
| point_15.py | ❌ FAIL | `def compute_point_15_override(` |
| point_16.py | ❌ FAIL | `def compute_point_16_override(` |
| point_17.py | ❌ FAIL | `def compute_point_17_override(` |
| point_18.py | ❌ FAIL | `def compute_point_18_override(` |
| point_19.py | ❌ FAIL | `def compute_point_19_override(` |
| point_20.py | ❌ FAIL | `def compute_point_20_override(` |
| point_21.py | ❌ FAIL | `def compute_point_21_override(` |
| point_22.py | ❌ FAIL | `def compute_point_22_override(` |
| point_23.py | ❌ FAIL | `def compute_point_23_override(` |
| point_24.py | ❌ FAIL | `def compute_point_24_override(` |
| point_25.py | ❌ FAIL | `def compute_point_25_override(` |
| point_26.py | ❌ FAIL | `def compute_point_26_override(` |
| point_27.py | ❌ FAIL | `def compute_point_27_override(` |
| point_28.py | ❌ FAIL | `def compute_point_28_override(` |
| point_29.py | ❌ FAIL | `def compute_point_29_override(` |
| point_30.py | ❌ FAIL | `def compute_point_30_override(` |
| point_31.py | ❌ FAIL | `def compute_point_31_override(` |
| point_32.py | ❌ FAIL | `def compute_point_32_override(` |
| point_33.py | ❌ FAIL | `def compute_point_33_override(` |
| point_34.py | ❌ FAIL | `def compute_point_34_override(` |
| point_35.py | ❌ FAIL | `def compute_point_35_override(` |
| point_36.py | ❌ FAIL | `def compute_point_36_override(` |
| point_37.py | ❌ FAIL | `def compute_point_37_override(` |
| point_38.py | ❌ FAIL | `def compute_point_38_override(` |
| point_39.py | ❌ FAIL | `def compute_point_39_override(` |
| point_40.py | ❌ FAIL | `def compute_point_40_override(` |
| point_41.py | ❌ FAIL | `def compute_point_41_override(` |
| point_42.py | ❌ FAIL | `def compute_point_42_override(` |
| point_43.py | ❌ FAIL | `def compute_point_43_override(` |
| point_44.py | ❌ FAIL | `def compute_point_44_override(` |
| point_45.py | ❌ FAIL | `def compute_point_45_override(` |
| point_46.py | ❌ FAIL | `def compute_point_46_override(` |
| point_47.py | ❌ FAIL | `def compute_point_47_override(` |
| point_48.py | ✅ PASS | `def compute_point_48_override(df: pd.DataFrame, W_t: np.ndarray, epsilon_t: np.ndarray, symbol: str = "", **kwargs: Any)` |
| point_49.py | ❌ FAIL | `def compute_point_49_override(` |
| point_50.py | ❌ FAIL | `def compute_point_50_override(` |
| point_51.py | ❌ FAIL | `def compute_point_51_override(` |
| point_52.py | ❌ FAIL | `def compute_point_52_override(` |
| point_53.py | ❌ FAIL | `def compute_point_53_override(` |
| point_54.py | ❌ FAIL | `def compute_point_54_override(` |
| point_55.py | ❌ FAIL | `def compute_point_55_override(` |
| point_56.py | ❌ FAIL | `def compute_point_56_override(` |
| point_57.py | ❌ FAIL | `def compute_point_57_override(` |
| point_58.py | ❌ FAIL | `def compute_point_58_override(` |
| point_59.py | ❌ FAIL | `def compute_point_59_override(` |
| point_60.py | ❌ FAIL | `def compute_point_60_override(` |
| point_61.py | ❌ FAIL | `def compute_point_61_override(` |
| point_62.py | ✅ PASS | `def compute_point_62_override(df: pd.DataFrame, W_t: np.ndarray, epsilon_t: np.ndarray, symbol: str = "", **kwargs: Any)` |
| point_63.py | ❌ FAIL | `def compute_point_63_override(` |
| point_64.py | ❌ FAIL | `def compute_point_64_override(` |
| point_65.py | ❌ FAIL | `def compute_point_65_override(` |
| point_66.py | ❌ FAIL | `def compute_point_66_override(` |
| point_67.py | ❌ FAIL | `def compute_point_67_override(` |
| point_68.py | ❌ FAIL | `def compute_point_68_override(` |
| point_69.py | ❌ FAIL | `def compute_point_69_override(` |
| point_70.py | ❌ FAIL | `def compute_point_70_override(` |
| point_71.py | ❌ FAIL | `def compute_point_71_override(` |
| point_72.py | ❌ FAIL | `def compute_point_72_override(` |
| point_73.py | ❌ FAIL | `def compute_point_73_override(` |
| point_74.py | ❌ FAIL | `def compute_point_74_override(` |
| point_75.py | ❌ FAIL | `def compute_point_75_override(` |
| point_76.py | ❌ FAIL | `def compute_point_76_override(` |
| point_77.py | ❌ FAIL | `def compute_point_77_override(` |
| point_78.py | ❌ FAIL | `def compute_point_78_override(` |
| point_79.py | ❌ FAIL | `def compute_point_79_override(` |
| point_80.py | ❌ FAIL | `def compute_point_80_override(` |
| point_81.py | ❌ FAIL | `def compute_point_81_override(` |
| point_82.py | ❌ FAIL | `def compute_point_82_override(` |
| point_83.py | ❌ FAIL | `def compute_point_83_override(` |
| point_84.py | ❌ FAIL | `def compute_point_84_override(` |
| point_85.py | ❌ FAIL | `def compute_point_85_override(` |
| point_86.py | ❌ FAIL | `def compute_point_86_override(` |
| point_87.py | ❌ FAIL | `def compute_point_87_override(` |
| point_88.py | ❌ FAIL | `def compute_point_88_override(` |
| point_89.py | ❌ FAIL | `def compute_point_89_override(` |
| point_90.py | ❌ FAIL | `def compute_point_90_override(` |
| point_91.py | ❌ FAIL | `def compute_point_91_override(` |
| point_92.py | ❌ FAIL | `def compute_point_92_override(` |
| point_93.py | ❌ FAIL | `def compute_point_93_override(` |
| point_94.py | ❌ FAIL | `def compute_point_94_override(` |
| point_95.py | ❌ FAIL | `def compute_point_95_override(` |
| point_96.py | ❌ FAIL | `def compute_point_96_override(` |
| point_97.py | ❌ FAIL | `def compute_point_97_override(` |
| point_98.py | ❌ FAIL | `def compute_point_98_override(` |
| point_99.py | ❌ FAIL | `def compute_point_99_override(` |
| point_100.py | ❌ FAIL | `def compute_point_100_override(` |

**Non-compliant files (97):** point_01.py, point_02.py, point_03.py, point_04.py, point_05.py, point_06.py, point_07.py, point_08.py, point_09.py, point_10.py, point_12.py, point_13.py, point_14.py, point_15.py, point_16.py, point_17.py, point_18.py, point_19.py, point_20.py, point_21.py, point_22.py, point_23.py, point_24.py, point_25.py, point_26.py, point_27.py, point_28.py, point_29.py, point_30.py, point_31.py, point_32.py, point_33.py, point_34.py, point_35.py, point_36.py, point_37.py, point_38.py, point_39.py, point_40.py, point_41.py, point_42.py, point_43.py, point_44.py, point_45.py, point_46.py, point_47.py, point_49.py, point_50.py, point_51.py, point_52.py, point_53.py, point_54.py, point_55.py, point_56.py, point_57.py, point_58.py, point_59.py, point_60.py, point_61.py, point_63.py, point_64.py, point_65.py, point_66.py, point_67.py, point_68.py, point_69.py, point_70.py, point_71.py, point_72.py, point_73.py, point_74.py, point_75.py, point_76.py, point_77.py, point_78.py, point_79.py, point_80.py, point_81.py, point_82.py, point_83.py, point_84.py, point_85.py, point_86.py, point_87.py, point_88.py, point_89.py, point_90.py, point_91.py, point_92.py, point_93.py, point_94.py, point_95.py, point_96.py, point_97.py, point_98.py, point_99.py, point_100.py

---

## DIMENSION 4: TAXONOMY & RETURN CONSISTENCY LEDGER

| File | Named Return | Return Structure | Status |
|------|-------------|-----------------|--------|
| point_01.py | YES | `return pd.Series(veto_mask, index=slot_15.index, name="veto_mask")` | PASS |
| point_02.py | YES | `return pd.Series(np.full(len(df_in), final, dtype=int), index=df_in.index, name=` | PASS |
| point_03.py | NO | `` | ⚠️  UNNAMED |
| point_04.py | YES | `return pd.Series(R, index=X.index, name="rank_transform")` | PASS |
| point_05.py | YES | `return pd.Series(np.full(len(df_in), final, dtype=int), index=df_in.index, name=` | PASS |
| point_06.py | YES | `return pd.Series(np.full(len(df_in), final, dtype=float), index=df_in.index, nam` | PASS |
| point_07.py | YES | `return pd.Series(np.full(len(df_in), final, dtype=float), index=df_in.index, nam` | PASS |
| point_08.py | YES | `return pd.Series(np.full(len(df_in), final, dtype=int), index=df_in.index, name=` | PASS |
| point_09.py | YES | `return pd.Series(np.full(len(df_in), final, dtype=float), index=df_in.index, nam` | PASS |
| point_10.py | YES | `return pd.Series(np.full(len(df_in), final, dtype=float), index=df_in.index, nam` | PASS |
| point_11.py | YES | `return pd.Series(S_t, index=index, name="vses_smoothed_feature")` | PASS |
| point_12.py | YES | `return pd.Series(np.full(len(df_in), final, dtype=float), index=df_in.index, nam` | PASS |
| point_13.py | YES | `return pd.Series(np.full(len(df_in), final, dtype=float), index=df_in.index, nam` | PASS |
| point_14.py | YES | `return pd.Series(np.full(len(df_in), final, dtype=float), index=df_in.index, nam` | PASS |
| point_15.py | YES | `` | PASS |
| point_16.py | YES | `return pd.Series(np.full(len(df_in, name="order_flow_cointegration_spread"), fin` | PASS |
| point_17.py | YES | `return pd.Series(np.full(len(df_in, name="macro_structural_regime_index"), final` | PASS |
| point_18.py | YES | `return pd.Series(np.full(len(df_in, name="adaptive_microstructure_noise_filter")` | PASS |
| point_19.py | YES | `return pd.Series(np.full(len(df_in, name="hf_liquidity_exhaustion"), final, dtyp` | PASS |
| point_20.py | YES | `return pd.Series(np.full(len(df_in, name="causal_elastic_net_feature_scaler"), f` | PASS |
| point_21.py | YES | `return pd.Series(np.full(len(df_in, name="amihud_illiquidity_proxy"), final, dty` | PASS |
| point_22.py | YES | `return pd.Series(np.full(len(df_in, name="directional_delta_absorption"), final,` | PASS |
| point_23.py | YES | `return pd.Series(np.full(len(df_in), final, dtype=float), index=df_in.index, nam` | PASS |
| point_24.py | YES | `return pd.Series(np.full(len(df_in, name="fractional_ofi_index"), final, dtype=f` | PASS |
| point_25.py | YES | `return pd.Series(np.full(len(df_in), final, dtype=float), index=df_in.index, nam` | PASS |
| point_26.py | YES | `return pd.Series(np.full(len(df_in), final, dtype=float), index=df_in.index, nam` | PASS |
| point_27.py | YES | `return pd.Series(np.full(len(df_in), final, dtype=float), index=df_in.index, nam` | PASS |
| point_28.py | YES | `return pd.Series(np.full(len(df_in), final, dtype=float), index=df_in.index, nam` | PASS |
| point_29.py | YES | `return pd.Series(np.full(len(df_in), final, dtype=float), index=df_in.index, nam` | PASS |
| point_30.py | YES | `return pd.Series(np.full(len(df_in), final, dtype=float), index=df_in.index, nam` | PASS |
| point_31.py | YES | `return pd.Series(np.full(len(df_in), final, dtype=float), index=df_in.index, nam` | PASS |
| point_32.py | YES | `return pd.Series(np.full(len(df_in), final, dtype=float), index=df_in.index, nam` | PASS |
| point_33.py | YES | `return pd.Series(np.full(len(df_in), final, dtype=float), index=df_in.index, nam` | PASS |
| point_34.py | YES | `return pd.Series(np.full(len(df_in, name="modwt_wavelet_trend"), final, dtype=fl` | PASS |
| point_35.py | NO | `` | ⚠️  UNNAMED |
| point_36.py | NO | `` | ⚠️  UNNAMED |
| point_37.py | YES | `return pd.Series(np.full(len(df_in), final, dtype=float), index=df_in.index, nam` | PASS |
| point_38.py | YES | `return pd.Series(np.full(len(df_in), final, dtype=float), index=df_in.index, nam` | PASS |
| point_39.py | NO | `` | ⚠️  UNNAMED |
| point_40.py | NO | `` | ⚠️  UNNAMED |
| point_41.py | NO | `` | ⚠️  UNNAMED |
| point_42.py | NO | `` | ⚠️  UNNAMED |
| point_43.py | NO | `` | ⚠️  UNNAMED |
| point_44.py | NO | `def compute_info_weighted_rolling(returns: pd.Series, entropy: pd.Series, cfg: d` | ⚠️  UNNAMED |
| point_45.py | NO | `def compute_copula_transform(returns: pd.Series, volume: pd.Series, cfg: dict) -` | ⚠️  UNNAMED |
| point_46.py | NO | `` | ⚠️  UNNAMED |
| point_47.py | NO | `` | ⚠️  UNNAMED |
| point_48.py | YES | `return pd.Series(hma_vals, index=df.index, name="hma_wavelet")` | PASS |
| point_49.py | YES | `return pd.Series(z_asym, index=df.index, name="z_asym")` | PASS |
| point_50.py | NO | `` | ⚠️  UNNAMED |
| point_51.py | YES | `return pd.Series(sigma_t, index=df.index, name="garch_vol", dtype=np.float64)` | PASS |
| point_52.py | YES | `return pd.Series(baseline, index=df.index, name="downside_semi_vol", dtype=np.fl` | PASS |
| point_53.py | YES | `return pd.Series(baseline, index=df.index, name="amihud_adjusted_realized_vol", ` | PASS |
| point_54.py | YES | `market_returns_series = pd.Series(market_r, index=test_df.index)` | PASS |
| point_55.py | YES | `return pd.Series(baseline, index=df.index, name="hf_integrated_variance_proxy", ` | PASS |
| point_56.py | YES | `market_returns_series = pd.Series(market_r, index=test_df.index)` | PASS |
| point_57.py | YES | `return pd.Series(baseline, index=df.index, name="bid_ask_filtered_rs_vol", dtype` | PASS |
| point_58.py | YES | `return pd.Series(baseline, index=df.index, name="dfa_volatility_scaling", dtype=` | PASS |
| point_59.py | YES | `return pd.Series(baseline, index=df.index, name="hurst_adaptive_memory", dtype=n` | PASS |
| point_60.py | YES | `return pd.Series(baseline, index=df.index, name="realized_kernel_jump_decomp", d` | PASS |
| point_61.py | NO | `return raw_vol if isinstance(raw_vol, pd.Series) else pd.Series(0.02, index=df.i` | ⚠️  UNNAMED |
| point_62.py | NO | `` | ⚠️  UNNAMED |
| point_63.py | YES | `return pd.Series(name="normalized_quantile", dtype=float)` | PASS |
| point_64.py | NO | `` | ⚠️  UNNAMED |
| point_65.py | YES | `return pd.Series(name="dynamic_ar_phi", dtype=float)` | PASS |
| point_66.py | YES | `return pd.Series(name="robust_mean", dtype=float)` | PASS |
| point_67.py | YES | `return pd.Series(name="heteroskedastic_se", dtype=float)` | PASS |
| point_68.py | YES | `return pd.Series(name="spearman_rho", dtype=float)` | PASS |
| point_69.py | YES | `return pd.Series(name="fisher_skewness", dtype=float)` | PASS |
| point_70.py | YES | `return pd.Series(name="excess_kurtosis", dtype=float)` | PASS |
| point_71.py | YES | `if isinstance(market_returns, pd.Series):` | PASS |
| point_72.py | YES | `return pd.Series(name="hill_tail_index", dtype=float)` | PASS |
| point_73.py | YES | `return pd.Series(name="johansen_trace_stat", dtype=float)` | PASS |
| point_74.py | YES | `return pd.Series(name="cusum_break_signal", dtype=float)` | PASS |
| point_75.py | NO | `` | ⚠️  UNNAMED |
| point_76.py | NO | `` | ⚠️  UNNAMED |
| point_77.py | NO | `` | ⚠️  UNNAMED |
| point_78.py | NO | `` | ⚠️  UNNAMED |
| point_79.py | NO | `` | ⚠️  UNNAMED |
| point_80.py | YES | `return pd.Series(name="deflated_sharpe_p_value", dtype=float)` | PASS |
| point_81.py | NO | `` | ⚠️  UNNAMED |
| point_82.py | NO | `` | ⚠️  UNNAMED |
| point_83.py | YES | `return pd.Series(name="info_weighted_loss", dtype=float)` | PASS |
| point_84.py | YES | `return pd.Series(name="mahalanobis_distance", dtype=float)` | PASS |
| point_85.py | NO | `` | ⚠️  UNNAMED |
| point_86.py | NO | `` | ⚠️  UNNAMED |
| point_87.py | YES | `return pd.Series(name="loess_projection", dtype=float)` | PASS |
| point_88.py | YES | `return pd.Series(name="linex_loss_weights", dtype=float)` | PASS |
| point_89.py | NO | `` | ⚠️  UNNAMED |
| point_90.py | NO | `` | ⚠️  UNNAMED |
| point_91.py | YES | `return pd.Series(name="dynamic_pre_trade_impact", dtype=float)` | PASS |
| point_92.py | YES | `return pd.Series(name="liquidation_mask_rate", dtype=float)` | PASS |
| point_93.py | YES | `return pd.Series(name="latency_arbitrage_guard", dtype=float)` | PASS |
| point_94.py | YES | `return pd.Series(kelly_arr, index=df.index, name="fractional_kelly_size")` | PASS |
| point_95.py | YES | `return pd.Series(decay_arr, index=df.index, name="slippage_decay_factor")` | PASS |
| point_96.py | NO | `` | ⚠️  UNNAMED |
| point_97.py | YES | `return pd.Series(scores_arr, index=df.index, name="queue_priority_score")` | PASS |
| point_98.py | YES | `return pd.Series(skew_arr, index=df.index, name="inventory_skew_penalty")` | PASS |
| point_99.py | NO | `` | ⚠️  UNNAMED |
| point_100.py | YES | `return pd.Series(urgency_arr, index=df.index, name="optimal_execution_urgency_ra` | PASS |

**Legend:** Unnamed returns lack `name=` attribute in the returned pd.Series, causing silent index mismatch downstream.

---

## DIMENSION 5: NUMBA HEALTH REPORT (Type Inference & Contiguity)

| File | njit Blocks | Contiguity Calls | Pandas-in-nopython Issues | Status |
|------|------------|-----------------|--------------------------|--------|
| point_31.py | 1 | 0 | 0 | ⚠️  NO-CONTIGUITY |
| point_34.py | 1 | 0 | 0 | ⚠️  NO-CONTIGUITY |
| point_50.py | 1 | 0 | 1 | ❌ PANDAS-IN-NOPYTHON |
| point_61.py | 1 | 0 | 0 | ⚠️  NO-CONTIGUITY |
| point_62.py | 1 | 0 | 0 | ⚠️  NO-CONTIGUITY |
| point_63.py | 2 | 0 | 0 | ⚠️  NO-CONTIGUITY |
| point_64.py | 1 | 0 | 0 | ⚠️  NO-CONTIGUITY |
| point_65.py | 1 | 0 | 0 | ⚠️  NO-CONTIGUITY |
| point_66.py | 1 | 0 | 0 | ⚠️  NO-CONTIGUITY |
| point_67.py | 1 | 0 | 0 | ⚠️  NO-CONTIGUITY |
| point_68.py | 1 | 0 | 0 | ⚠️  NO-CONTIGUITY |
| point_69.py | 1 | 0 | 0 | ⚠️  NO-CONTIGUITY |
| point_70.py | 1 | 0 | 0 | ⚠️  NO-CONTIGUITY |
| point_71.py | 1 | 0 | 0 | ⚠️  NO-CONTIGUITY |
| point_72.py | 1 | 0 | 0 | ⚠️  NO-CONTIGUITY |
| point_73.py | 1 | 0 | 0 | ⚠️  NO-CONTIGUITY |
| point_74.py | 1 | 0 | 0 | ⚠️  NO-CONTIGUITY |
| point_75.py | 1 | 0 | 0 | ⚠️  NO-CONTIGUITY |
| point_76.py | 1 | 0 | 0 | ⚠️  NO-CONTIGUITY |
| point_77.py | 2 | 0 | 0 | ⚠️  NO-CONTIGUITY |
| point_78.py | 1 | 0 | 0 | ⚠️  NO-CONTIGUITY |
| point_79.py | 1 | 0 | 0 | ⚠️  NO-CONTIGUITY |
| point_80.py | 4 | 0 | 0 | ⚠️  NO-CONTIGUITY |
| point_81.py | 2 | 0 | 0 | ⚠️  NO-CONTIGUITY |
| point_82.py | 1 | 0 | 0 | ⚠️  NO-CONTIGUITY |
| point_83.py | 1 | 0 | 0 | ⚠️  NO-CONTIGUITY |
| point_84.py | 2 | 0 | 0 | ⚠️  NO-CONTIGUITY |
| point_85.py | 1 | 0 | 0 | ⚠️  NO-CONTIGUITY |
| point_86.py | 2 | 0 | 0 | ⚠️  NO-CONTIGUITY |
| point_87.py | 1 | 0 | 0 | ⚠️  NO-CONTIGUITY |
| point_88.py | 1 | 0 | 0 | ⚠️  NO-CONTIGUITY |
| point_89.py | 3 | 0 | 0 | ⚠️  NO-CONTIGUITY |
| point_90.py | 1 | 0 | 0 | ⚠️  NO-CONTIGUITY |
| point_91.py | 1 | 0 | 0 | ⚠️  NO-CONTIGUITY |
| point_92.py | 1 | 0 | 0 | ⚠️  NO-CONTIGUITY |
| point_93.py | 1 | 0 | 0 | ⚠️  NO-CONTIGUITY |
| point_94.py | 1 | 0 | 0 | ⚠️  NO-CONTIGUITY |
| point_95.py | 1 | 0 | 0 | ⚠️  NO-CONTIGUITY |
| point_96.py | 1 | 0 | 0 | ⚠️  NO-CONTIGUITY |
| point_97.py | 1 | 0 | 0 | ⚠️  NO-CONTIGUITY |
| point_98.py | 1 | 0 | 0 | ⚠️  NO-CONTIGUITY |
| point_99.py | 1 | 0 | 0 | ⚠️  NO-CONTIGUITY |
| point_100.py | 1 | 0 | 0 | ⚠️  NO-CONTIGUITY |

**Total njit blocks: 53**
**Total contiguity calls: 0**
**Total pandas-in-nopython violations: 1**

**Violations detail:**
- point_50.py:24 `- Transport Boundary: output is pd.Series aligned to df.index.`

---

## DIMENSION 6: IMPORT HYGIENE & SYMBOL POLLUTION

| File | Total Imports | Duplicate Symbols | Status |
|------|--------------|------------------|--------|
| point_01.py | 8 | 0 | PASS |
| point_02.py | 8 | 0 | PASS |
| point_03.py | 8 | 0 | PASS |
| point_04.py | 7 | 0 | PASS |
| point_05.py | 7 | 0 | PASS |
| point_06.py | 7 | 0 | PASS |
| point_07.py | 7 | 0 | PASS |
| point_08.py | 7 | 0 | PASS |
| point_09.py | 7 | 0 | PASS |
| point_10.py | 8 | 0 | PASS |
| point_11.py | 8 | 0 | PASS |
| point_12.py | 7 | 0 | PASS |
| point_13.py | 7 | 0 | PASS |
| point_14.py | 7 | 0 | PASS |
| point_15.py | 7 | 0 | PASS |
| point_16.py | 7 | 0 | PASS |
| point_17.py | 7 | 0 | PASS |
| point_18.py | 7 | 0 | PASS |
| point_19.py | 8 | 0 | PASS |
| point_20.py | 8 | 0 | PASS |
| point_21.py | 7 | 0 | PASS |
| point_22.py | 7 | 0 | PASS |
| point_23.py | 7 | 0 | PASS |
| point_24.py | 8 | 0 | PASS |
| point_25.py | 8 | 0 | PASS |
| point_26.py | 7 | 0 | PASS |
| point_27.py | 7 | 0 | PASS |
| point_28.py | 7 | 0 | PASS |
| point_29.py | 7 | 0 | PASS |
| point_30.py | 7 | 0 | PASS |
| point_31.py | 8 | 0 | PASS |
| point_32.py | 7 | 0 | PASS |
| point_33.py | 7 | 0 | PASS |
| point_34.py | 8 | 0 | PASS |
| point_35.py | 8 | 0 | PASS |
| point_36.py | 8 | 0 | PASS |
| point_37.py | 7 | 0 | PASS |
| point_38.py | 7 | 0 | PASS |
| point_39.py | 8 | 0 | PASS |
| point_40.py | 8 | 0 | PASS |
| point_41.py | 8 | 0 | PASS |
| point_42.py | 8 | 0 | PASS |
| point_43.py | 8 | 0 | PASS |
| point_44.py | 8 | 0 | PASS |
| point_45.py | 8 | 0 | PASS |
| point_46.py | 6 | 0 | PASS |
| point_47.py | 5 | 0 | PASS |
| point_48.py | 5 | 0 | PASS |
| point_49.py | 5 | 0 | PASS |
| point_50.py | 5 | 0 | PASS |
| point_51.py | 5 | 2 | ⚠️  {'numpy': 2, 'pandas': 2} |
| point_52.py | 3 | 0 | PASS |
| point_53.py | 3 | 0 | PASS |
| point_54.py | 4 | 0 | PASS |
| point_55.py | 3 | 0 | PASS |
| point_56.py | 4 | 0 | PASS |
| point_57.py | 3 | 0 | PASS |
| point_58.py | 3 | 0 | PASS |
| point_59.py | 3 | 0 | PASS |
| point_60.py | 3 | 0 | PASS |
| point_61.py | 7 | 0 | PASS |
| point_62.py | 6 | 0 | PASS |
| point_63.py | 7 | 0 | PASS |
| point_64.py | 7 | 0 | PASS |
| point_65.py | 6 | 0 | PASS |
| point_66.py | 6 | 0 | PASS |
| point_67.py | 7 | 0 | PASS |
| point_68.py | 7 | 0 | PASS |
| point_69.py | 7 | 0 | PASS |
| point_70.py | 7 | 0 | PASS |
| point_71.py | 6 | 0 | PASS |
| point_72.py | 7 | 0 | PASS |
| point_73.py | 7 | 0 | PASS |
| point_74.py | 7 | 0 | PASS |
| point_75.py | 7 | 0 | PASS |
| point_76.py | 7 | 0 | PASS |
| point_77.py | 7 | 0 | PASS |
| point_78.py | 7 | 0 | PASS |
| point_79.py | 6 | 0 | PASS |
| point_80.py | 7 | 0 | PASS |
| point_81.py | 7 | 0 | PASS |
| point_82.py | 7 | 0 | PASS |
| point_83.py | 7 | 0 | PASS |
| point_84.py | 7 | 0 | PASS |
| point_85.py | 7 | 0 | PASS |
| point_86.py | 7 | 0 | PASS |
| point_87.py | 7 | 0 | PASS |
| point_88.py | 7 | 0 | PASS |
| point_89.py | 7 | 0 | PASS |
| point_90.py | 7 | 0 | PASS |
| point_91.py | 7 | 0 | PASS |
| point_92.py | 6 | 0 | PASS |
| point_93.py | 7 | 0 | PASS |
| point_94.py | 6 | 0 | PASS |
| point_95.py | 6 | 0 | PASS |
| point_96.py | 6 | 0 | PASS |
| point_97.py | 6 | 0 | PASS |
| point_98.py | 6 | 0 | PASS |
| point_99.py | 6 | 0 | PASS |
| point_100.py | 6 | 0 | PASS |

**Files with duplicate imports (1):** point_51.py

**Common pollution patterns detected across codebase:**
- Duplicate `from typing import Any` bindings
- Redundant `import numpy as np` + `from numpy import ...`
- Unused `from typing import Optional` in files without type annotations

---

## DIMENSION 7: EXCEPTION TRACKING & FAIL-FAST COVERAGE

### Multi-Asset Points (68, 73, 83, 88)

| File | Try/Except Blocks | KeyError Handling | Fail-Fast Confidence |
|------|------------------|-------------------|---------------------|
| point_68.py | 0 | NO | LOW |
| point_73.py | 0 | NO | LOW |
| point_83.py | 0 | NO | LOW |
| point_88.py | 0 | NO | LOW |

### Global Exception Coverage

| File | Exception Blocks | Fail-Fast(raise) | Has KeyError | Risk |
|------|-----------------|-----------------|--------------|------|
| point_01.py | 2 | NO | NO | MEDIUM |
| point_02.py | 2 | NO | NO | MEDIUM |
| point_03.py | 3 | NO | NO | MEDIUM |
| point_04.py | 1 | NO | NO | MEDIUM |
| point_05.py | 2 | NO | NO | MEDIUM |
| point_06.py | 1 | NO | NO | MEDIUM |
| point_07.py | 3 | NO | NO | MEDIUM |
| point_08.py | 2 | NO | NO | MEDIUM |
| point_09.py | 2 | NO | NO | MEDIUM |
| point_10.py | 2 | NO | NO | MEDIUM |
| point_11.py | 2 | NO | NO | MEDIUM |
| point_12.py | 1 | NO | NO | MEDIUM |
| point_13.py | 1 | NO | NO | MEDIUM |
| point_14.py | 2 | NO | NO | MEDIUM |
| point_15.py | 1 | NO | NO | MEDIUM |
| point_16.py | 1 | NO | NO | MEDIUM |
| point_17.py | 2 | NO | NO | MEDIUM |
| point_18.py | 1 | NO | NO | MEDIUM |
| point_19.py | 2 | NO | NO | MEDIUM |
| point_20.py | 1 | NO | NO | MEDIUM |
| point_21.py | 1 | NO | NO | MEDIUM |
| point_22.py | 1 | NO | NO | MEDIUM |
| point_23.py | 1 | NO | NO | MEDIUM |
| point_24.py | 1 | NO | NO | MEDIUM |
| point_25.py | 1 | NO | NO | MEDIUM |
| point_26.py | 1 | NO | NO | MEDIUM |
| point_27.py | 1 | NO | NO | MEDIUM |
| point_28.py | 1 | NO | NO | MEDIUM |
| point_29.py | 1 | NO | NO | MEDIUM |
| point_30.py | 1 | NO | NO | MEDIUM |
| point_31.py | 2 | NO | NO | MEDIUM |
| point_32.py | 1 | NO | NO | MEDIUM |
| point_33.py | 1 | NO | NO | MEDIUM |
| point_34.py | 2 | NO | NO | MEDIUM |
| point_35.py | 1 | NO | NO | MEDIUM |
| point_36.py | 1 | NO | NO | MEDIUM |
| point_37.py | 1 | NO | NO | MEDIUM |
| point_38.py | 1 | NO | NO | MEDIUM |
| point_39.py | 2 | NO | NO | MEDIUM |
| point_40.py | 2 | NO | NO | MEDIUM |
| point_41.py | 2 | NO | NO | MEDIUM |
| point_42.py | 2 | NO | NO | MEDIUM |
| point_43.py | 2 | NO | NO | MEDIUM |
| point_44.py | 2 | NO | NO | MEDIUM |
| point_45.py | 2 | NO | NO | MEDIUM |

---

## EXECUTIVE SUMMARY

- **Files analyzed:** 100
- **Signature compliant:** 3/100
- **Named returns:** 71/100
- **With njit blocks:** 43/100
- **With contiguity wrapping:** 0/100
- **Pandas-in-nopython violations:** 1
- **Hardcoded priors flagged:** 133
- **Non-compliant signatures:** 97
- **Multi-asset points with fail-fast:** 0/4

## PRIORITY REMEDIATION ORDER

1. **P0 — Pandas-in-nopython violations**: Refactor to array-based ops before njit boundary
2. **P0 — Non-compliant signatures**: Fix parameter footprint for engine compatibility
3. **P1 — Unnamed returns**: Add `name=` attribute to every returned pd.Series
4. **P1 — Hardcoded priors**: Migrate kwargs.get() defaults to _DEFAULT_CONFIG dict
5. **P2 — Missing contiguity**: Add np.ascontiguousarray() before njit entry points
6. **P2 — Multi-asset exception hardening**: Add KeyError traps in points 68, 73, 83, 88

---
*Report generated by KRONOS V5 Structural Audit Engine*