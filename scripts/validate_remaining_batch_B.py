"""
KRONOS V1-ALT — Remaining Batch B Validation Script
Points 27, 28, 29, 30, 31, 32, 33, 34, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45
"""
from __future__ import annotations

import sys
import numpy as np
import pandas as pd

sys.path.insert(0, ".")

from kronos.quant_spec.bias_override_engine import BiasOverrideEngine

passed = 0
failed = 0
errors = []

def run_test(name, fn):
    global passed, failed
    try:
        fn()
        passed += 1
        print(f"  [PASS] {name}")
    except Exception as e:
        failed += 1
        errors.append((name, str(e)))
        print(f"  [FAIL] {name}: {e}")

def make_data(n=300, regime="normal"):
    rng = np.random.RandomState(42)
    if regime == "low_liquidity":
        close = pd.Series(10 + np.cumsum(rng.randn(n) * 0.02))
        vol = pd.Series(rng.uniform(1000, 10000, n))
        count = pd.Series(rng.randint(50, 500, n).astype(float))
    elif regime == "high_liquidity":
        close = pd.Series(50 + np.cumsum(rng.randn(n) * 0.005))
        vol = pd.Series(rng.uniform(5e6, 5e7, n))
        count = pd.Series(rng.randint(2000, 20000, n).astype(float))
    else:
        close = pd.Series(100 + np.cumsum(rng.randn(n) * 0.01))
        vol = pd.Series(rng.uniform(1e5, 1e6, n))
        count = pd.Series(rng.randint(200, 2000, n).astype(float))
    h = close + rng.uniform(0, 2, n)
    l = close - rng.uniform(0, 2, n)
    o = close + rng.randn(n) * 0.5
    return h, l, o, close, vol, count

print("=" * 60)
print("KRONOS V1-ALT - Remaining Batch B Validation")
print("=" * 60)

for regime in ["low_liquidity", "normal", "high_liquidity"]:
    print(f"\n--- Regime: {regime} ---")
    h, l, o, close, vol, count = make_data(regime=regime)
    rng = np.random.RandomState(42)
    returns = pd.Series(rng.randn(300) * 0.01)
    volume_accel = pd.Series(rng.randn(300) * 1e4)
    timestamps = pd.Series(range(0, 300 * 3600000, 3600000))

    # Construct standard DataFrame
    df = pd.DataFrame({
        "open": o, "high": h, "low": l, "close": close,
        "volume": vol, "number_of_trades": count, "count": count,
        "timestamp": timestamps, "returns": returns,
        "shannon_entropy": pd.Series(rng.uniform(0.1, 1.0, len(close)))
    })

    def test_p27():
        from kronos.quant_spec.overrides.point_27 import compute_point_27_override
        result = compute_point_27_override(df=df)
        assert result is not None
    run_test("Point 27: Semivariance Directional Scaling", test_p27)

    def test_p28():
        from kronos.quant_spec.overrides.point_28 import compute_point_28_override
        result = compute_point_28_override(df=df)
        assert result is not None
    run_test("Point 28: Hurst-Adaptive Profile", test_p28)

    def test_p29():
        from kronos.quant_spec.overrides.point_29 import compute_point_29_override
        result = compute_point_29_override(df=df)
        assert result is not None
    run_test("Point 29: Kendall's Tau Trend-Strength", test_p29)

    def test_p30():
        from kronos.quant_spec.overrides.point_30 import compute_point_30_override
        result = compute_point_30_override(df=df)
        assert result is not None
    run_test("Point 30: Microstructure Noise", test_p30)

    def test_p31():
        from kronos.quant_spec.overrides.point_31 import compute_point_31_override
        result = compute_point_31_override(df=df)
        assert result is not None
    run_test("Point 31: Entropy Info Bars", test_p31)

    def test_p32():
        from kronos.quant_spec.overrides.point_32 import compute_point_32_override
        result = compute_point_32_override(df=df)
        assert result is not None
    run_test("Point 32: Dynamic Annualization", test_p32)

    def test_p33():
        from kronos.quant_spec.overrides.point_33 import compute_point_33_override
        result = compute_point_33_override(df=df)
        assert result is not None
    run_test("Point 33: Volume Genesis Threshold", test_p33)

    def test_p34():
        from kronos.quant_spec.overrides.point_34 import compute_point_34_override
        result = compute_point_34_override(df=df)
        assert result is not None
    run_test("Point 34: VPIN Synced Horizon", test_p34)

    def test_p36():
        from kronos.quant_spec.overrides.point_36 import compute_point_36_override
        result = compute_point_36_override(df=df, missing_indices=[100, 150])
        assert result is not None
    run_test("Point 36: OU Bridge Imputation", test_p36)

    def test_p37():
        from kronos.quant_spec.overrides.point_37 import compute_point_37_override
        result = compute_point_37_override(df=df)
        assert result is not None
    run_test("Point 37: Latency Outlier Filter", test_p37)

    def test_p38():
        from kronos.quant_spec.overrides.point_38 import compute_point_38_override
        result = compute_point_38_override(df=df)
        assert result is not None
    run_test("Point 38: Hull Moving Average", test_p38)

    def test_p39():
        from kronos.quant_spec.overrides.point_39 import compute_point_39_override
        result = compute_point_39_override(df=df)
        assert result is not None
    run_test("Point 39: DFT Dominant Cycle", test_p39)

    def test_p40():
        from kronos.quant_spec.overrides.point_40 import compute_point_40_override
        result = compute_point_40_override(df=df, time_fraction=pd.Series(np.linspace(0, 1, 300)))
        assert result is not None
    run_test("Point 40: Intra-Bar Density", test_p40)

    def test_p41():
        from kronos.quant_spec.overrides.point_41 import compute_point_41_override
        result = compute_point_41_override(df=df)
        assert result is not None
    run_test("Point 41: DTW Alignment", test_p41)

    def test_p42():
        from kronos.quant_spec.overrides.point_42 import compute_point_42_override
        result = compute_point_42_override(df=df)
        assert result is not None
    run_test("Point 42: Range Normalization", test_p42)

    def test_p43():
        from kronos.quant_spec.overrides.point_43 import compute_point_43_override
        result = compute_point_43_override(df=df)
        assert result is not None
    run_test("Point 43: Wavelet Decomposition", test_p43)

    def test_p44():
        from kronos.quant_spec.overrides.point_44 import compute_point_44_override
        result = compute_point_44_override(df=df, entropy_col="returns", target_col="returns")
        assert result is not None
    run_test("Point 44: Info-Weighted Rolling", test_p44)

    def test_p45():
        from kronos.quant_spec.overrides.point_45 import compute_point_45_override
        result = compute_point_45_override(df=df, returns_col="returns", volume_col="volume")
        assert result is not None
    run_test("Point 45: Copula Transform", test_p45)

print("\n--- Engine Integration ---")
def test_engine_integration():
    from kronos.quant_spec.bias_override_engine import BiasOverrideEngine
    engine = BiasOverrideEngine()
    for pid in ["27", "28", "29", "30", "31", "32", "33", "34", "36", "37", "38", "39", "40", "41", "42", "43", "44", "45"]:
        assert pid in engine.registry._points, f"Point {pid} not in registry"
    print(f"  All 18 Batch B points registered (total: {len(engine.registry._points)})")

run_test("Engine Integration", test_engine_integration)

print("\n" + "=" * 60)
print(f"Results: {passed} passed, {failed} failed")
if errors:
    print("\nFailures:")
    for name, err in errors:
        print(f"  - {name}: {err}")
print("=" * 60)

sys.exit(0 if failed == 0 else 1)
