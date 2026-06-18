"""
Point 15 Skewness Pre-Validation
Mandatory smoke test: Numba two-pass Fisher-Pearson skewness vs pandas.Series.skew()
Must pass BEFORE any changes to point_15.py.
"""
import sys
sys.path.insert(0, r'F:\kronos_v1_alt')

import numpy as np
import pandas as pd
from numba import njit


@njit(cache=False)
def _fisher_pearson_skew(arr: np.ndarray, start: int, end: int) -> float:
    """
    Two-pass Fisher-Pearson adjusted skewness (matches pandas Series.skew).
    Formula: n / ((n-1)(n-2)) * sum((x - mean)^3) / std^3
    Returns 0.0 for n < 3 or std == 0.
    """
    n = end - start
    if n < 3:
        return 0.0

    # Pass 1: mean (Welford)
    mean = 0.0
    c = 0
    for i in range(start, end):
        c += 1
        mean += (arr[i] - mean) / c

    # Pass 2: M2 and M3 (central moments)
    m2 = 0.0
    m3 = 0.0
    for i in range(start, end):
        d = arr[i] - mean
        m2 += d * d
        m3 += d * d * d

    var = m2 / (n - 1)   # ddof=1
    if var <= 0.0:
        return 0.0
    std = var ** 0.5

    # Adjusted Fisher-Pearson correction
    # pandas skew = n / ((n-1)(n-2)) * sum((x-mean)^3) / std^3
    # m3 = sum((x-mean)^3)  <- already the full sum, do NOT divide by n
    adj = float(n) / ((n - 1) * (n - 2))
    return adj * m3 / (std ** 3)


def validate_skew():
    np.random.seed(15)
    W = 30
    n_tests = 200

    print(f"Validating skewness kernel against pandas.Series.skew() ({n_tests} windows)...")
    max_err = 0.0
    failures = 0

    for trial in range(n_tests):
        # Random signals with varying skew characteristics
        if trial % 4 == 0:
            data = np.random.randn(W)                         # normal ~ 0 skew
        elif trial % 4 == 1:
            data = np.random.exponential(1.0, W)              # positive skew
        elif trial % 4 == 2:
            data = -np.random.exponential(1.0, W)             # negative skew
        else:
            data = np.random.uniform(-1, 1, W)                # near-zero skew

        pandas_skew = pd.Series(data).skew()
        numba_skew  = _fisher_pearson_skew(data, 0, W)

        if np.isnan(pandas_skew):
            pandas_skew = 0.0

        err = abs(numba_skew - pandas_skew)
        if err > max_err:
            max_err = err

        # Tolerance: 1e-10 (should be numerically near-identical)
        if err > 1e-8:
            print(f"  FAIL trial={trial}: pandas={pandas_skew:.8f} numba={numba_skew:.8f} err={err:.2e}")
            failures += 1

    print(f"  Max absolute error: {max_err:.2e}")
    print(f"  Failures: {failures}/{n_tests}")

    # Edge cases
    print("\nEdge case testing:")
    # n < 3
    s1 = _fisher_pearson_skew(np.array([1.0, 2.0]), 0, 2)
    assert s1 == 0.0, f"n<3 should return 0.0, got {s1}"
    print("  [PASS] n<3 -> 0.0")

    # std == 0 (all same values)
    s2 = _fisher_pearson_skew(np.array([5.0, 5.0, 5.0, 5.0, 5.0]), 0, 5)
    assert s2 == 0.0, f"std=0 should return 0.0, got {s2}"
    print("  [PASS] std=0 -> 0.0")

    # Known skew: exponential distribution, compare to pandas
    exp_data = np.random.exponential(1.0, 100)
    pd_sk = pd.Series(exp_data).skew()
    nb_sk = _fisher_pearson_skew(exp_data, 0, 100)
    err = abs(pd_sk - nb_sk)
    assert err < 1e-8, f"Exponential skew mismatch: {err:.2e}"
    print(f"  [PASS] Exponential skew: pandas={pd_sk:.6f} numba={nb_sk:.6f} err={err:.2e}")

    if failures == 0:
        print("\n=== SKEWNESS KERNEL VALIDATED — SAFE TO MERGE INTO POINT 15 ===")
        return True
    else:
        print(f"\n=== VALIDATION FAILED: {failures} windows exceed tolerance ===")
        return False


if __name__ == "__main__":
    result = validate_skew()
    sys.exit(0 if result else 1)
