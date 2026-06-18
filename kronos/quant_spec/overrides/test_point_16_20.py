import sys
sys.path.insert(0, r'F:\kronos_v1_alt')

import numpy as np
import pandas as pd
from kronos.quant_spec.overrides.point_16 import compute_point_16_override
from kronos.quant_spec.overrides.point_17 import compute_point_17_override
from kronos.quant_spec.overrides.point_18 import compute_point_18_override
from kronos.quant_spec.overrides.point_19 import compute_point_19_override
from kronos.quant_spec.overrides.point_20 import compute_point_20_override


def test_point_16():
    print("=== Point 16: Gaussian KDE Volume Density ===")
    np.random.seed(16)
    n     = 100
    idx   = pd.date_range("2021-01-01", periods=n)
    close = np.cumprod(1 + np.random.randn(n) * 0.01) * 100
    vol   = np.abs(np.random.randn(n)) * 1e6 + 5e5
    df    = pd.DataFrame({"close": close, "volume": vol}, index=idx)
    W_t   = np.full(n, 20.0)
    eps_t = np.full(n, 1e-8)

    res = compute_point_16_override(df, W_t, eps_t, bandwidth_h=1.0)
    assert res.index.equals(df.index), "INDEX NOT PRESERVED"
    assert res.name == "kde_volume_density"
    assert (res >= 0).all(), "KDE densities must be non-negative"
    assert np.isfinite(res.values).all(), "KDE densities must be finite"
    print(f"  Tail: {res.tail(3).values}")
    print("  [PASS] point_16 Gaussian KDE: index preserved, non-negative, finite\n")


def test_point_17():
    print("=== Point 17: Corwin-Schultz Spread ===")
    np.random.seed(17)
    n     = 100
    idx   = pd.date_range("2021-01-01", periods=n)
    close = np.cumprod(1 + np.random.randn(n) * 0.01) * 100
    high  = close * (1 + np.abs(np.random.randn(n)) * 0.005)
    low   = close * (1 - np.abs(np.random.randn(n)) * 0.005)
    df    = pd.DataFrame({"close": close, "high": high, "low": low}, index=idx)
    W_t   = np.full(n, 14.0)
    eps_t = np.full(n, 1e-8)

    res = compute_point_17_override(df, W_t, eps_t)
    assert res.index.equals(df.index), "INDEX NOT PRESERVED"
    assert res.name == "corwin_schultz_spread"
    assert (res >= 0).all(), "Spread must be non-negative"
    assert np.isfinite(res.values).all(), "Spread must be finite"
    # Spread should be < 1 for normal OHLC data
    assert (res <= 1.0).all(), "Spread > 1 is unrealistic for these inputs"
    print(f"  Tail: {res.tail(3).values}")
    print("  [PASS] point_17 Corwin-Schultz: index preserved, 0 <= spread <= 1\n")


def test_point_18():
    print("=== Point 18: Log Volume Z-Score ===")
    np.random.seed(18)
    n   = 100
    idx = pd.date_range("2021-01-01", periods=n)
    vol = np.abs(np.random.randn(n)) * 1e6 + 5e5
    df  = pd.DataFrame({"volume": vol}, index=idx)
    W_t  = np.full(n, 20.0)
    eps_t = np.full(n, 1e-8)

    res = compute_point_18_override(df, W_t, eps_t, volume_col="volume")
    assert res.index.equals(df.index), "INDEX NOT PRESERVED"
    assert res.name == "log_volume_z_score"
    assert np.isfinite(res.values).all(), "Z-scores must be finite"
    print(f"  Tail: {res.tail(3).values}")
    print("  [PASS] point_18 Log Vol Z-Score: index preserved, all finite\n")


def test_point_19():
    print("=== Point 19: Beta-CDF Wick Exhaustion [SCIPY-BOUNDARY] ===")
    np.random.seed(19)
    n     = 100
    idx   = pd.date_range("2021-01-01", periods=n)
    close = np.cumprod(1 + np.random.randn(n) * 0.01) * 100
    high  = close * (1 + np.abs(np.random.randn(n)) * 0.005)
    low   = close * (1 - np.abs(np.random.randn(n)) * 0.005)
    df    = pd.DataFrame({"open": close, "high": high, "low": low, "close": close}, index=idx)
    W_t   = np.full(n, 20.0)
    eps_t = np.full(n, 1e-10)

    res = compute_point_19_override(df, W_t, eps_t)
    assert res.index.equals(df.index), "INDEX NOT PRESERVED"
    assert res.name == "beta_wick_exhaustion"
    # CDF output must be in [0, 1]
    assert (res >= 0.0).all() and (res <= 1.0).all(), "CDF output must be in [0, 1]"
    assert np.isfinite(res.values).all(), "CDF output must be finite"
    print(f"  Tail: {res.tail(3).values}")
    print("  [PASS] point_19 Beta-CDF: index preserved, all in [0,1]\n")


def test_point_20():
    print("=== Point 20: Shannon Count Entropy ===")
    np.random.seed(20)
    n   = 100
    idx = pd.date_range("2021-01-01", periods=n)
    vol = np.abs(np.random.randn(n)) * 1e6 + 5e5
    cnt = np.abs(np.random.randint(50, 500, n)).astype(float)
    df  = pd.DataFrame({"volume": vol, "number_of_trades": cnt}, index=idx)
    W_t  = np.full(n, 30.0)
    eps_t = np.full(n, 1e-10)

    res = compute_point_20_override(df, W_t, eps_t,
                                    volume_col="volume",
                                    trade_count_col="number_of_trades",
                                    W_eps=30, n_bins=10)
    assert res.index.equals(df.index), "INDEX NOT PRESERVED"
    assert res.name == "shannon_entropy"
    # Normalised entropy in [0, 1]
    assert (res >= 0.0).all() and (res <= 1.0).all(), "Normalised entropy must be in [0, 1]"
    assert np.isfinite(res.values).all(), "Entropy must be finite"
    # Post-warmup bars should have non-zero entropy for random data
    warm = res.iloc[35:]
    assert (warm > 0).any(), "Entropy should be positive post-warmup"
    print(f"  Tail: {res.tail(3).values}")
    print("  [PASS] point_20 Shannon Entropy: index preserved, all in [0,1], non-zero post-warmup\n")


if __name__ == "__main__":
    test_point_17()
    test_point_20()
    test_point_18()
    test_point_16()
    test_point_19()
    print("=== ALL BATCH 5 TESTS PASSED ===")
