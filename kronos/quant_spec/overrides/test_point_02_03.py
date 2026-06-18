import sys
sys.path.insert(0, r'F:\kronos_v1_alt')

import numpy as np
import pandas as pd
from kronos.quant_spec.overrides.point_02 import compute_point_02_override
from kronos.quant_spec.overrides.point_03 import compute_point_03_override

def test_point_02():
    print("=== Testing point_02 @njit Welford vol-scaling ===")
    np.random.seed(2)
    n = 200
    # Simulate close prices with a volatility regime change at bar 100
    prices_low_vol  = np.cumprod(1 + np.random.randn(100) * 0.005) * 100
    prices_high_vol = np.cumprod(1 + np.random.randn(100) * 0.02) * prices_low_vol[-1]
    prices = np.concatenate([prices_low_vol, prices_high_vol])
    df = pd.DataFrame({"close": prices}, index=pd.date_range("2021-01-01", periods=n))

    W_t = np.full(n, 100.0)
    eps_t = np.full(n, 1e-8)

    res = compute_point_02_override(df, W_t, eps_t)
    assert res.index.equals(df.index), "INDEX NOT PRESERVED"
    assert res.name == "dynamic_window", "NAME WRONG"
    # After warmup, windows should be in [10, 500]
    valid = res.iloc[101:]
    assert (valid >= 10).all() and (valid <= 500).all(), f"WINDOWS OUT OF BOUNDS: {valid.describe()}"
    # At bar ~120 (just entered high-vol regime), sigma_short >> sigma_long -> shortest windows
    # At bar 170, sigma_long starts catching up -> windows expand back slightly
    # Mathematical invariant: windows at regime transition should be below W_base=100
    regime_transition_windows = res.iloc[115:130]
    print(f"  Regime transition mean window (bars 115-130): {regime_transition_windows.mean():.1f}")
    assert regime_transition_windows.mean() < 100, "REGIME TRANSITION SHOULD PRODUCE WINDOW < W_BASE=100!"
    print("  [PASS] point_02 index preserved, vol-regime window contraction verified\n")
    print("  [PASS] point_02 index preserved, vol-regime shortening verified\n")

def test_point_03():
    print("=== Testing point_03 [LAPACK-BOUNDARY] SVD compression ===")
    np.random.seed(3)
    n = 150
    # 5 correlated features
    base = np.random.randn(n, 2)
    X_data = np.hstack([base @ np.random.randn(2, 5) + np.random.randn(n, 5) * 0.1])
    df = pd.DataFrame(X_data, columns=[f"f{i}" for i in range(5)],
                      index=pd.date_range("2021-01-01", periods=n))

    W_t = np.full(n, 50.0)
    eps_t = np.full(n, 1e-6)

    res = compute_point_03_override(df, W_t, eps_t, X_matrix=df, target_rank=2, W=50)
    assert res.index.equals(df.index), "INDEX NOT PRESERVED"
    assert res.shape[1] == 2, f"Expected 2 components, got {res.shape[1]}"
    # Rows before warmup (< W) should be NaN
    assert res.iloc[:50].isna().all().all(), "PRE-WARMUP ROWS SHOULD BE NaN"
    print(f"  Result shape: {res.shape}")
    print(f"  Post-warmup non-NaN rows: {res.iloc[50:].notna().all(axis=1).sum()}")
    print("  [PASS] point_03 [LAPACK-BOUNDARY] SVD ran correctly, index preserved\n")

if __name__ == "__main__":
    test_point_02()
    test_point_03()
    print("=== ALL TESTS PASSED ===")
