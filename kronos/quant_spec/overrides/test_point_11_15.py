import sys
sys.path.insert(0, r'F:\kronos_v1_alt')

import numpy as np
import pandas as pd
from kronos.quant_spec.overrides.point_11 import compute_point_11_override
from kronos.quant_spec.overrides.point_12 import compute_point_12_override
from kronos.quant_spec.overrides.point_13 import compute_point_13_override
from kronos.quant_spec.overrides.point_14 import compute_point_14_override
from kronos.quant_spec.overrides.point_15 import compute_point_15_override


def test_point_11():
    print("=== Point 11: VSES ===")
    np.random.seed(11)
    n = 100
    idx    = pd.date_range("2021-01-01", periods=n)
    close  = np.cumprod(1 + np.random.randn(n) * 0.01) * 100
    volume = np.abs(np.random.randn(n)) * 1e6 + 5e5
    df     = pd.DataFrame({"close": close, "volume": volume}, index=idx)
    W_t    = np.full(n, 14.0)
    eps_t  = np.full(n, 1e-8)

    res = compute_point_11_override(df, W_t, eps_t, target_column="close", volume_col="volume")
    assert res.index.equals(df.index), "INDEX NOT PRESERVED"
    assert res.name == "vses_smoothed_feature"
    # VSES is a smoothed version of close — should stay in same order of magnitude
    assert (res > 0).all(), "VSES must be positive for positive close prices"
    print(f"  Tail: {res.tail(3).values}")
    print("  [PASS] point_11 VSES: index preserved, all positive\n")


def test_point_12():
    print("=== Point 12: Variance Mixture Z-Score ===")
    np.random.seed(12)
    n     = 200
    idx   = pd.date_range("2021-01-01", periods=n)
    close = np.cumprod(1 + np.random.randn(n) * 0.01) * 100
    df    = pd.DataFrame({"close": close}, index=idx)
    W_t   = np.full(n, 10.0)
    eps_t = np.full(n, 1e-8)

    res = compute_point_12_override(df, W_t, eps_t, W_short=5, W_long=20, W_anchor=10)
    assert res.index.equals(df.index), "INDEX NOT PRESERVED"
    assert res.name == "vol_z_score"
    # Z-scores should be finite
    assert np.isfinite(res.values).all(), "Z-scores must be finite"
    print(f"  Tail: {res.tail(3).values}")
    print("  [PASS] point_12 Vol Z-score: index preserved, all finite\n")


def test_point_13():
    print("=== Point 13: Trade-Intensity OFI ===")
    np.random.seed(13)
    n        = 100
    idx      = pd.date_range("2021-01-01", periods=n)
    volume   = np.abs(np.random.randn(n)) * 1e6 + 5e5
    tbv      = volume * np.random.uniform(0.3, 0.7, n)  # taker buy fraction
    tc       = np.abs(np.random.randn(n)) * 500 + 200   # trade count
    df       = pd.DataFrame({
        "volume": volume,
        "taker_buy_base_asset_volume": tbv,
        "trade_count": tc
    }, index=idx)
    W_t  = np.full(n, 20.0)
    eps_t = np.full(n, 1e-8)

    res = compute_point_13_override(df, W_t, eps_t, eps_scale=0.1, eps_min=1e-6)
    assert res.index.equals(df.index), "INDEX NOT PRESERVED"
    assert res.name == "trade_weighted_ofi"
    assert np.isfinite(res.values).all(), "OFI must be finite"
    print(f"  Tail: {res.tail(3).values}")
    print("  [PASS] point_13 OFI: index preserved, all finite\n")


def test_point_14():
    print("=== Point 14: Dynamic Precision Epsilon ===")
    np.random.seed(14)
    n      = 100
    idx    = pd.date_range("2021-01-01", periods=n)
    volume = np.abs(np.random.randn(n)) * 1e6 + 5e5
    df     = pd.DataFrame({"volume": volume}, index=idx)
    W_t    = np.full(n, 20.0)
    eps_t  = np.full(n, 1e-8)

    res = compute_point_14_override(df, W_t, eps_t, target_column="volume",
                                    scale_factor=1e-4, absolute_min_floor=1e-8)
    assert res.index.equals(df.index), "INDEX NOT PRESERVED"
    assert res.name == "dynamic_epsilon"
    # Epsilon must be >= floor
    assert (res >= 1e-8).all(), "Epsilon must be >= absolute_min_floor"
    assert (res > 0).all(), "Epsilon must be positive"
    print(f"  Tail: {res.tail(3).values}")
    print("  [PASS] point_14 Dynamic epsilon: index preserved, all >= floor\n")


def test_point_15():
    print("=== Point 15: Skewness-Weighted Asymmetric Barriers ===")
    np.random.seed(15)
    n     = 150
    idx   = pd.date_range("2021-01-01", periods=n)
    close = np.cumprod(1 + np.random.randn(n) * 0.015) * 100
    df    = pd.DataFrame({"close": close}, index=idx)
    W_t   = np.full(n, 20.0)
    eps_t = np.full(n, 1e-8)

    res = compute_point_15_override(df, W_t, eps_t)
    assert isinstance(res, pd.DataFrame), "Must return DataFrame"
    assert "barrier_upper" in res.columns and "barrier_lower" in res.columns
    assert res.index.equals(df.index), "INDEX NOT PRESERVED"

    # After warmup, upper > 0, lower < 0
    warm = res.iloc[25:]
    assert (warm["barrier_upper"] >= 0).all(), "Upper barrier must be >= 0"
    assert (warm["barrier_lower"] <= 0).all(), "Lower barrier must be <= 0"
    assert (warm["barrier_upper"] >= warm["barrier_lower"]).all(), "upper >= lower always"
    print(f"  Tail upper: {res['barrier_upper'].tail(3).values}")
    print(f"  Tail lower: {res['barrier_lower'].tail(3).values}")
    print("  [PASS] point_15 Asymmetric barriers: index preserved, upper>0, lower<0\n")


if __name__ == "__main__":
    test_point_14()
    test_point_13()
    test_point_11()
    test_point_12()
    test_point_15()
    print("=== ALL BATCH 4 TESTS PASSED ===")
