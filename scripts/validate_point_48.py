"""
Validation script for Point 48: Localized Adaptive Hull Wavelet Trend Extractor
"""

import sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent.parent))

from kronos.quant_spec.overrides.point_48 import (
    compute_point_48_override
)


def main():
    print("=" * 80)
    print("KRONOS Point 48 Validation (Localized Adaptive Hull Wavelet)")
    print("=" * 80)

    n_samples = 200
    np.random.seed(48)

    # 1. Create price series with a clear upward trend and a cyclic pattern
    t_vals = np.linspace(0, 10, n_samples)
    prices = 100.0 + 5.0 * t_vals + np.sin(2 * np.pi * t_vals / 2.0) * 10.0
    
    # Add some random noise
    prices += np.random.normal(0, 1.5, n_samples)

    df = pd.DataFrame({
        "close": prices,
        "high": prices + 1.0,
        "low": prices - 1.0,
        "volume": 1000000.0
    })

    # Mock wavelength series Lambda_t (Point 08 outputs)
    # Starts with a short cycle, grows to a longer cycle, and ends with some NaNs
    lambda_t = np.zeros(n_samples)
    lambda_t[:100] = 30.0  # short cycle lookback
    lambda_t[100:180] = 80.0 # long cycle lookback
    lambda_t[180:] = np.nan # NaN testing boundary

    lambda_t_series = pd.Series(lambda_t, index=df.index)

    print("Running Hull Wavelet Trend Extractor override...")
    hma_series = compute_point_48_override(
        df=df,
        lambda_t_series=lambda_t_series,
        W_t=np.full(n_samples, 20),
        epsilon_t=np.full(n_samples, 1e-12),
        target_col="close",
        symbol="TEST_HMA"
    )

    print(f"HMA series shape: {hma_series.shape}")
    assert isinstance(hma_series, pd.Series), "Output must be a pd.Series!"
    assert hma_series.index.equals(df.index), "Index alignment mismatch!"
    assert not hma_series.isna().any(), "HMA series contains NaNs!"

    # 2. Verify dynamic wavelength dependency:
    # A smaller wavelength (30.0) should track prices closer than a longer wavelength (80.0).
    # We can measure deviation from the raw price.
    dev_short = np.mean(np.abs(prices[50:100] - hma_series.iloc[50:100]))
    dev_long = np.mean(np.abs(prices[120:170] - hma_series.iloc[120:170]))
    
    print(f"Mean deviation for short wavelength lookback: {dev_short:.4f}")
    print(f"Mean deviation for long wavelength lookback: {dev_long:.4f}")
    assert dev_short < dev_long, "Responsive wave tracking failed; shorter wavelength should track closer!"
    print("[OK] Spectral wavelength adaptation verified successfully.")

    # 3. Verify NaN/Null safety
    # The last part of HMA must be computed successfully despite NaN inputs in lambda_t
    print("Verifying NaN robustness...")
    for t in range(180, n_samples):
        assert np.isfinite(hma_series.iloc[t]), f"NaN found at index {t}!"
    print("[OK] NaN/Null robustness verified successfully.")

    print("=" * 80)
    print("All validation checks passed.")
    print("=" * 80)


if __name__ == "__main__":
    main()
