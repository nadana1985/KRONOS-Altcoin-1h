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
    tbv   = vol * rng.uniform(0.3, 0.7, n)
    cnt   = rng.integers(50, 500, n).astype(float)
    idx   = pd.date_range("2022-01-01", periods=n, freq="1h")
    return pd.DataFrame({
        "open": op, "high": high, "low": low, "close": close,
        "volume": vol, "taker_buy_base_asset_volume": tbv,
        "number_of_trades": cnt
    }, index=idx)


def test_point_21():
    print("=== Point 21: Amihud Illiquidity Proxy ===")
    from kronos.quant_spec.overrides.point_21 import compute_point_21_override
    df    = make_ohlcv(n=120, seed=21)
    W_t   = np.full(len(df), 20.0)
    eps_t = np.full(len(df), 1e-8)
    res   = compute_point_21_override(df, W_t, eps_t, eps_scale=1.0, eps_min=1e-8)
    assert res.index.equals(df.index),          "INDEX NOT PRESERVED"
    assert res.name == "amihud_illiquidity",    f"Wrong name: {res.name}"
    assert (res >= 0).all(),                    "Amihud must be non-negative"
    assert np.isfinite(res.values).all(),       "Must be finite"
    print(f"  Tail: {res.tail(3).values}")
    print("  [PASS]\n")


def test_point_22():
    print("=== Point 22: Directional Delta Absorption ===")
    from kronos.quant_spec.overrides.point_22 import compute_point_22_override
    df    = make_ohlcv(n=120, seed=22)
    W_t   = np.full(len(df), 20.0)
    eps_t = np.full(len(df), 1e-8)
    res   = compute_point_22_override(df, W_t, eps_t, eps_scale=1.0, eps_min=1e-8)
    assert res.index.equals(df.index),       "INDEX NOT PRESERVED"
    assert res.name == "delta_absorption",   f"Wrong name: {res.name}"
    assert (res >= -1.0).all() and (res <= 1.0).all(), "Must be in [-1, 1]"
    assert np.isfinite(res.values).all(),    "Must be finite"
    print(f"  Tail: {res.tail(3).values}")
    print("  [PASS]\n")


def test_point_23():
    print("=== Point 23: Eigenvalue Covariance Weighting (Analytic 2x2) ===")
    from kronos.quant_spec.overrides.point_23 import compute_point_23_override
    df    = make_ohlcv(n=120, seed=23)
    W_t   = np.full(len(df), 20.0)
    eps_t = np.full(len(df), 1e-8)
    res   = compute_point_23_override(df, W_t, eps_t)
    assert res.index.equals(df.index),             "INDEX NOT PRESERVED"
    assert res.name == "eigen_divergence_weight",  f"Wrong name: {res.name}"
    assert (res >= 0.0).all() and (res <= 1.0).all(), "Must be in [0, 1]"
    assert np.isfinite(res.values).all(),          "Must be finite"
    # When cov=0 and var_p==var_v (disc=0), w_div should be exactly 0.5
    # Sanity: w_div should generally be >= 0.5 (lambda_max >= lambda_min)
    assert (res >= 0.5 - 1e-10).all(), "w_div = lambda_max/(lambda_max+lambda_min) >= 0.5"
    print(f"  Tail: {res.tail(3).values}")
    print("  [PASS]\n")


def test_point_24():
    print("=== Point 24: Fractionally Differenced OFI ===")
    from kronos.quant_spec.overrides.point_24 import compute_point_24_override
    df    = make_ohlcv(n=120, seed=24)
    # Pre-compute trade_weighted_ofi (to test primary path)
    from kronos.quant_spec.overrides.point_13 import compute_point_13_override
    ofi   = compute_point_13_override(df, np.full(len(df), 20.0), np.full(len(df), 1e-8))
    df["trade_weighted_ofi"] = ofi.values
    W_t   = np.full(len(df), 30.0)
    eps_t = np.full(len(df), 1e-8)
    res   = compute_point_24_override(df, W_t, eps_t)
    assert res.index.equals(df.index),      "INDEX NOT PRESERVED"
    assert res.name == "fractional_ofi",    f"Wrong name: {res.name}"
    assert np.isfinite(res.values).all(),   "Must be finite"
    print(f"  Tail: {res.tail(3).values}")
    # Test fallback path (no precomputed col)
    df2 = df.drop(columns=["trade_weighted_ofi"])
    res2 = compute_point_24_override(df2, W_t, eps_t)
    assert res2.index.equals(df.index),    "FALLBACK: INDEX NOT PRESERVED"
    assert np.isfinite(res2.values).all(), "FALLBACK: Must be finite"
    print(f"  Fallback tail: {res2.tail(3).values}")
    print("  [PASS]\n")


def test_point_25():
    print("=== Point 25: Entropy Adaptive Memory Decay ===")
    from kronos.quant_spec.overrides.point_25 import compute_point_25_override
    df    = make_ohlcv(n=120, seed=25)
    # Pre-compute shannon_entropy (to test primary path)
    from kronos.quant_spec.overrides.point_20 import compute_point_20_override
    ent   = compute_point_20_override(df, np.full(len(df), 30.0), np.full(len(df), 1e-10),
                                      W_eps=30, n_bins=10)
    df["shannon_entropy"] = ent.values
    W_t   = np.full(len(df), 30.0)
    eps_t = np.full(len(df), 1e-8)
    res   = compute_point_25_override(df, W_t, eps_t)
    assert res.index.equals(df.index),          "INDEX NOT PRESERVED"
    assert res.name == "adaptive_memory_decay", f"Wrong name: {res.name}"
    assert (res >= 0.0).all() and (res <= 1.0).all(), "Must be in [0, 1]"
    assert np.isfinite(res.values).all(),       "Must be finite"
    print(f"  Tail: {res.tail(3).values}")
    # Test fallback path (no precomputed col)
    df2 = df.drop(columns=["shannon_entropy"])
    res2 = compute_point_25_override(df2, W_t, eps_t)
    assert res2.index.equals(df.index),    "FALLBACK: INDEX NOT PRESERVED"
    assert np.isfinite(res2.values).all(), "FALLBACK: Must be finite"
    print(f"  Fallback tail: {res2.tail(3).values}")
    print("  [PASS]\n")


if __name__ == "__main__":
    test_point_22()
    test_point_25()
    test_point_21()
    test_point_24()
    test_point_23()
    print("=== ALL BATCH 6 TESTS PASSED ===")
