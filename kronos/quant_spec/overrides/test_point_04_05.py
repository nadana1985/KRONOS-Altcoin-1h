import sys
sys.path.insert(0, r'F:\kronos_v1_alt')

import numpy as np
import pandas as pd
from kronos.quant_spec.overrides.point_04 import compute_point_04_override
from kronos.quant_spec.overrides.point_05 import compute_point_05_override

def test_point_04():
    print("=== Testing point_04 @njit rolling percentile rank ===")
    np.random.seed(4)
    n = 100
    df = pd.DataFrame({"close": np.random.randn(n)}, index=pd.date_range("2021-01-01", periods=n))
    W_t = np.full(n, 20.0)
    eps_t = np.full(n, 1e-4)

    res = compute_point_04_override(df, W_t, eps_t, signal=df["close"])
    assert res.index.equals(df.index), "INDEX NOT PRESERVED"
    assert res.name == "rank_transform", "NAME WRONG"
    valid = res.iloc[20:]
    assert valid.between(0.0, 1.0).all(), "VALUES OUT OF [0,1]!"
    # Warmup bars should be at default warmup_rank
    assert (res.iloc[:20] == 0.5).all(), "WARMUP NOT 0.5"
    print(f"  Result tail: {res.tail(3).values}")
    print("  [PASS] point_04 index preserved, values in [0,1], warmup correct\n")

def test_point_05():
    print("=== Testing point_05 @njit dynamic volume density ===")
    np.random.seed(5)
    n = 100
    vols = np.abs(np.random.randn(n)) * 100 + 50
    df = pd.DataFrame({"volume": vols}, index=pd.date_range("2021-01-01", periods=n))
    W_t = np.full(n, 20.0)
    eps_t = np.full(n, 1.0)

    res = compute_point_05_override(df, W_t, eps_t)
    assert res.index.equals(df.index), "INDEX NOT PRESERVED"
    assert res.name == "dynamic_window", "NAME WRONG"
    # All windows should be within [1, 500]
    assert (res >= 1).all() and (res <= 500).all(), "WINDOWS OUT OF BOUNDS"
    print(f"  Result tail: {res.tail(3).values}")
    print("  [PASS] point_05 index preserved, all windows in valid bounds\n")

if __name__ == "__main__":
    test_point_04()
    test_point_05()
    print("=== ALL TESTS PASSED ===")
