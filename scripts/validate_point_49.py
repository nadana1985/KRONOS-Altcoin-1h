"""
Validation script for Point 49: Asymmetric Sign-Information Logarithmic Scale Normalizer
"""

import sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent.parent))

from kronos.quant_spec.overrides.point_49 import (
    compute_point_49_override
)


def main():
    print("=" * 80)
    print("KRONOS Point 49 Validation (Asymmetric Scale Normalizer)")
    print("=" * 80)

    n_samples = 150
    W = 100
    np.random.seed(49)

    # 1. Create price series with asymmetric returns (e.g. large positive shocks, small negative steps)
    rets = np.zeros(n_samples)
    for t in range(1, n_samples):
        if t % 5 == 0:
            rets[t] = 0.05  # large positive return
        else:
            rets[t] = -0.01 # small negative return
            
    close = 100.0 * np.exp(np.cumsum(rets))
    df = pd.DataFrame({"close": close})

    print("Running Asymmetric Normalizer override...")
    z_asym = compute_point_49_override(
        df=df,
        W_t=np.full(n_samples, W),
        epsilon_t=np.full(n_samples, 1e-12),
        target_col="close",
        symbol="TEST_ASYM"
    )

    print(f"Normalized series shape: {z_asym.shape}")
    assert isinstance(z_asym, pd.Series), "Output must be a pd.Series!"
    assert z_asym.index.equals(df.index), "Index alignment mismatch!"

    # 2. Check structural boundary exit
    print("Verifying structural boundary exit...")
    df_short = df.iloc[:50]
    z_short = compute_point_49_override(df_short, W_t=np.full(50, W), epsilon_t=np.full(50, 1e-12), target_col="close")
    np.testing.assert_array_equal(
        z_short.values,
        np.zeros(50),
        err_msg="Short series did not return zero neutral mapping!"
    )
    print("[OK] Structural boundary exit verified successfully.")

    # 3. Check strict causality barrier
    # We alter df's return at step t_test. The normalized return at t_test must change,
    # but the causal denominators used at t_test must be IDENTICAL.
    print("Verifying strict causality barrier...")
    t_test = 120
    
    # Run with original
    z_original = compute_point_49_override(df, W_t=np.full(n_samples, W), epsilon_t=np.full(n_samples, 1e-12), target_col="close")
    
    # Run with modified Close price ONLY at step t_test
    df_modified = df.copy()
    df_modified.loc[df_modified.index[t_test], "close"] = df_modified.loc[df_modified.index[t_test], "close"] * 1.10
    z_modified = compute_point_49_override(df_modified, W_t=np.full(n_samples, W), epsilon_t=np.full(n_samples, 1e-12), target_col="close")
    
    # The normalized series up to t_test - 1 must be identical
    np.testing.assert_array_almost_equal(
        z_original.iloc[:t_test].values,
        z_modified.iloc[:t_test].values,
        decimal=10,
        err_msg="Modified future changed past values!"
    )
    print("[OK] Causality barrier verified successfully.")

    # 4. Check Asymmetric Scaling properties
    # Since positive shocks are 0.05 and negative are -0.01:
    # Variance_Up should be much larger than Variance_Down.
    # Therefore, a positive return should be scaled by a larger denominator than a negative return.
    # Let's verify the relative scaling.
    print("Verifying asymmetric scale scaling ratios...")
    pos_idx = 125 # multiple of 5, so positive return
    neg_idx = 126 # not multiple of 5, so negative return
    
    print(f"Original return at positive index {pos_idx}: {rets[pos_idx]:.4f} -> normalized: {z_original.iloc[pos_idx]:.4f}")
    print(f"Original return at negative index {neg_idx}: {rets[neg_idx]:.4f} -> normalized: {z_original.iloc[neg_idx]:.4f}")
    
    assert abs(z_original.iloc[pos_idx]) < abs(z_original.iloc[neg_idx] * 5.0), "Asymmetric scaling failed to damp positive shocks via larger semi-variance!"
    print("[OK] Asymmetric scaling property verified successfully.")

    print("=" * 80)
    print("All validation checks passed.")
    print("=" * 80)


if __name__ == "__main__":
    main()
