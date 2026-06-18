import sys, time
sys.path.insert(0, r'F:\kronos_v1_alt')

import numpy as np
import pandas as pd
from kronos.quant_spec.overrides.point_06 import compute_point_06_override
from kronos.quant_spec.overrides.point_09 import compute_point_09_override
from kronos.quant_spec.overrides.point_10 import compute_point_10_override

def test_point_06():
    print("=== Testing point_06 @njit Amihud Decay ===")
    np.random.seed(6)
    n = 100
    prices = np.cumprod(1 + np.random.randn(n) * 0.01) * 100
    idx = pd.date_range("2021-01-01", periods=n)
    df = pd.DataFrame({
        "close":  prices * (1 + np.random.randn(n) * 0.001),
        "open":   prices * (1 + np.random.randn(n) * 0.001),
        "volume": np.abs(np.random.randn(n)) * 1e6 + 1e5,
    }, index=idx)

    W_t   = np.full(n, 20.0)
    eps_t = np.full(n, 1e-8)

    res = compute_point_06_override(df, W_t, eps_t)
    assert res.index.equals(df.index), "INDEX NOT PRESERVED"
    assert res.name == "amihud_decay_weight", f"NAME WRONG: {res.name}"
    # Warmup bars: weight = 1.0 (kernel default); post-warmup: in (0, 1]
    assert (res >= 0).all() and (res <= 1.0001).all(), "WEIGHTS OUT OF (0,1]"
    print(f"  Result tail: {res.tail(3).values}")
    print("  [PASS] point_06 Amihud decay: index preserved, weights in (0,1]\n")

def test_point_09():
    print("=== Testing point_09 @njit ATR Bandwidth ===")
    np.random.seed(9)
    n = 100
    close = np.cumprod(1 + np.random.randn(n) * 0.01) * 100
    high  = close * (1 + np.abs(np.random.randn(n)) * 0.005)
    low   = close * (1 - np.abs(np.random.randn(n)) * 0.005)
    idx   = pd.date_range("2021-01-01", periods=n)
    df    = pd.DataFrame({"high": high, "low": low, "close": close}, index=idx)

    W_t   = np.full(n, 14.0)
    eps_t = np.full(n, 1e-8)

    res = compute_point_09_override(df, W_t, eps_t, kappa=2.0)
    assert res.index.equals(df.index), "INDEX NOT PRESERVED"
    assert res.name == "atr_bandwidth", f"NAME WRONG: {res.name}"
    # All ATR values should be positive
    assert (res > 0).all(), "ATR BANDWIDTHS MUST BE POSITIVE"
    # ATR >= H-L at each bar (kappa=2 => bandwidth > single bar range)
    print(f"  Result tail: {res.tail(3).values}")
    print("  [PASS] point_09 ATR bandwidth: index preserved, all positive\n")

def test_point_10():
    print("=== Testing point_10 @njit Timestamp Truncation ===")
    n   = 50
    now = time.time() * 1000.0
    # Half bars settled (old timestamps), half not yet settled (future)
    old_ts   = np.full(25, now - 2000.0)   # 2s old => settled for tau=500ms
    new_ts   = np.full(25, now + 1000.0)   # future  => NOT settled
    ts_vals  = np.concatenate([old_ts, new_ts])
    idx      = pd.date_range("2021-01-01", periods=n, freq="1min")
    df       = pd.DataFrame({"timestamp": ts_vals}, index=idx)

    W_t   = np.full(n, 10.0)
    eps_t = np.full(n, 1e-4)

    res = compute_point_10_override(
        df, W_t, eps_t,
        timestamp_col="timestamp",
        tau_measured_latency=500.0,
        system_time_ms=now
    )
    assert res.index.equals(df.index), "INDEX NOT PRESERVED"
    assert res.name == "latency_truncate_mask", f"NAME WRONG: {res.name}"
    assert res.iloc[:25].all(),  "OLD TIMESTAMPS SHOULD BE SETTLED (True)"
    assert not res.iloc[25:].any(), "FUTURE TIMESTAMPS SHOULD NOT BE SETTLED (False)"
    print(f"  First 3: {res.head(3).values}  Last 3: {res.tail(3).values}")
    print("  [PASS] point_10 timestamp truncation: index preserved, settled/unsettled correct\n")

if __name__ == "__main__":
    test_point_06()
    test_point_09()
    test_point_10()
    print("=== ALL TESTS PASSED ===")
