import sys
sys.path.insert(0, r'F:\kronos_v1_alt')

import numpy as np
import pandas as pd


def make_ohlcv(n=120, seed=None):
    rng = np.random.default_rng(seed)
    close = np.cumprod(1 + rng.standard_normal(n) * 0.01) * 100.0
    high  = close * (1 + np.abs(rng.standard_normal(n)) * 0.005)
    low   = close * (1 - np.abs(rng.standard_normal(n)) * 0.005)
    op    = close * (1 + rng.standard_normal(n) * 0.003)
    vol   = np.abs(rng.standard_normal(n)) * 1e6 + 5e5
    cnt   = rng.integers(50, 500, n).astype(float)
    idx   = pd.date_range("2022-01-01", periods=n, freq="1h")
    return pd.DataFrame({
        "open": op, "high": high, "low": low, "close": close,
        "volume": vol, "number_of_trades": cnt
    }, index=idx)


def test_point_26():
    print("=== Point 26: Cauchy Proximity Kernel ===")
    from kronos.quant_spec.overrides.point_26 import compute_point_26_override
    df   = make_ohlcv(n=120, seed=26)
    df["support_line"] = df["close"] * 0.98  # synthetic key level
    W_t  = np.full(len(df), 14.0)
    eps_t = np.full(len(df), 1e-8)
    res  = compute_point_26_override(df, W_t, eps_t, kappa=0.5, gamma_min=1e-4)
    assert res.index.equals(df.index),        "INDEX NOT PRESERVED"
    assert res.name == "cauchy_proximity",   f"Wrong name: {res.name}"
    assert (res >= 0.0).all() and (res <= 1.0).all(), "Must be in [0, 1]"
    assert np.isfinite(res.values).all(),    "Must be finite"
    print(f"  Tail: {res.tail(3).values}")
    print("  [PASS]\n")


def test_point_27():
    print("=== Point 27: Power-Law Slicing Exponent ===")
    from kronos.quant_spec.overrides.point_27 import compute_point_27_override
    df   = make_ohlcv(n=120, seed=27)
    W_t  = np.full(len(df), 20.0)
    eps_t = np.full(len(df), 1e-8)
    res  = compute_point_27_override(df, W_t, eps_t)
    assert res.index.equals(df.index),         "INDEX NOT PRESERVED"
    assert res.name == "power_law_exponent",  f"Wrong name: {res.name}"
    assert (res > 0.0).all(),                 "Alpha (Hill estimator) must be positive"
    assert np.isfinite(res.values).all(),     "Must be finite"
    print(f"  Tail: {res.tail(3).values}")
    print("  [PASS]\n")


def test_point_28():
    print("=== Point 28: Hurst-Adaptive Profile Lifespan ===")
    from kronos.quant_spec.overrides.point_28 import compute_point_28_override
    df    = make_ohlcv(n=120, seed=28)
    W_t   = np.full(len(df), 30.0)
    eps_t = np.full(len(df), 1e-8)
    res   = compute_point_28_override(df, W_t, eps_t, N_min=10, N_max=100)
    assert res.index.equals(df.index),                  "INDEX NOT PRESERVED"
    assert res.name == "adaptive_profile_lifespan",    f"Wrong name: {res.name}"
    assert (res >= 10).all() and (res <= 100).all(),   "Must be in [10, 100]"
    # dtype check: should be integer
    assert res.dtype in (np.int32, np.int64, int),     f"Should be integer, got {res.dtype}"
    print(f"  Tail: {res.tail(3).values}")
    print("  [PASS]\n")


def test_point_29():
    print("=== Point 29: Kendall's Tau Exhaustion ===")
    from kronos.quant_spec.overrides.point_29 import compute_point_29_override
    df    = make_ohlcv(n=60, seed=29)   # smaller n — O(W^2) check
    W_t   = np.full(len(df), 10.0)
    eps_t = np.full(len(df), 1e-8)
    res   = compute_point_29_override(df, W_t, eps_t)
    assert res.index.equals(df.index),            "INDEX NOT PRESERVED"
    assert res.name == "kendall_tau_exhaustion",  f"Wrong name: {res.name}"
    assert (res >= -1.0).all() and (res <= 1.0).all(), "Must be in [-1, 1]"
    assert np.isfinite(res.values).all(),         "Must be finite"
    print(f"  Tail: {res.tail(3).values}")
    print("  [PASS]\n")


def test_point_30():
    print("=== Point 30: HDBSCAN Liquidity Cluster Medoid ===")
    from kronos.quant_spec.overrides.point_30 import compute_point_30_override
    df    = make_ohlcv(n=120, seed=30)
    W_t   = np.full(len(df), 20.0)
    eps_t = np.full(len(df), 1e-8)
    res   = compute_point_30_override(df, W_t, eps_t, min_samples=3, eps_scale=0.5)
    assert res.index.equals(df.index),                "INDEX NOT PRESERVED"
    assert res.name == "liquidity_cluster_medoid",   f"Wrong name: {res.name}"
    # Medoid must be a price-like value in a sane range
    close_vals = df["close"].values
    assert (res >= close_vals.min() * 0.5).all() and (res <= close_vals.max() * 1.5).all(), \
        "Medoid values should be in a reasonable price range"
    assert np.isfinite(res.values).all(),            "Must be finite"
    print(f"  Tail: {res.tail(3).values}")
    print("  [PASS]\n")


if __name__ == "__main__":
    test_point_26()
    test_point_27()
    test_point_29()
    test_point_28()
    test_point_30()
    print("=== ALL BATCH 7 TESTS PASSED ===")
