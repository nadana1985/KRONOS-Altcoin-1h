"""
Validation script for Point 46: Cross-Sectional Information-Gain Feature Selection
"""

import sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent.parent))

from kronos.quant_spec.bias_override_engine import BiasOverrideEngine
from kronos.quant_spec.overrides.point_46 import (
    compute_point_46_override,
    compute_mutual_information,
    get_freedman_diaconis_bins
)


def main():
    print("=" * 80)
    print("KRONOS Point 46 Validation (Out-of-Sample MI Feature Selection)")
    print("=" * 80)

    # 1. Generate synthetic features and targets
    np.random.seed(46)
    n_samples = 250
    n_features = 8

    # Feature 0 is highly linear with target
    # Feature 1 has a strong non-linear relationship (sine wave)
    # Feature 2 has a quadratic relationship
    # Features 3-7 are pure noise
    target = np.random.normal(0, 1, n_samples)
    
    f0 = target + np.random.normal(0, 0.5, n_samples)
    f1 = np.sin(target) + np.random.normal(0, 0.2, n_samples)
    f2 = (target ** 2) + np.random.normal(0, 0.5, n_samples)
    
    features = np.zeros((n_samples, n_features))
    features[:, 0] = f0
    features[:, 1] = f1
    features[:, 2] = f2
    for col in range(3, n_features):
        features[:, col] = np.random.normal(0, 1, n_samples)

    df = pd.DataFrame(features, columns=[f"feat_{i}" for i in range(n_features)])
    df["target"] = target
    df["close"] = 100.0
    df["high"] = 100.0
    df["low"] = 100.0
    df["volume"] = 1000000.0

    print("Running feature selector override...")
    engine = BiasOverrideEngine()
    
    # Generate dynamic array inputs W_t and epsilon_t
    W_t = np.full(n_samples, 50)
    epsilon_t = np.full(n_samples, 1e-12)
    
    # Run the override
    feat_cols = [f"feat_{i}" for i in range(n_features)]
    mask_df = compute_point_46_override(
        df=df,
        feature_cols=feat_cols,
        target_col="target",
        W_t=W_t,
        epsilon_t=epsilon_t,
        symbol="TEST_MI"
    )

    print(f"Mask shape: {mask_df.shape}")
    assert mask_df.shape == (n_samples, n_features), "Invalid mask shape returned!"

    # 2. Check causality barrier
    # We want to verify that mask[t] is identical if we truncate the input df to step t
    print("Verifying strict causality barrier...")
    for t_test in [60, 120, 200]:
        df_truncated = df.iloc[:t_test + 1].copy()
        mask_truncated = compute_point_46_override(
            df=df_truncated,
            feature_cols=feat_cols,
            target_col="target",
            W_t=W_t[:t_test + 1],
            epsilon_t=epsilon_t[:t_test + 1],
            symbol="TEST_MI_CAUSAL"
        )
        # The mask at the last row of truncated input must be exactly equal to mask[t_test] from the full run
        np.testing.assert_array_equal(
            mask_truncated.iloc[-1].values,
            mask_df.iloc[t_test].values,
            err_msg=f"Causality violation detected at index {t_test}!"
        )
    print("[OK] Causality barrier verified successfully (no lookahead leakage).")

    # 3. Check feature relevance ranking
    # The selector should pick the informative features (0, 1, 2) more often than the noise features
    print("Verifying feature selection quality...")
    # Count selection frequencies in the post-warmup period (t >= 50)
    selection_counts = mask_df.values[50:].sum(axis=0)
    print("Selection counts per feature:")
    for i, count in enumerate(selection_counts):
        print(f"  Feature {i}: {count} times selected")

    # Assert that informative features are selected more often on average than noise features
    informative_avg = selection_counts[:3].mean()
    noise_avg = selection_counts[3:].mean()
    print(f"Average informative selections: {informative_avg:.2f}")
    print(f"Average noise selections: {noise_avg:.2f}")
    
    assert informative_avg > noise_avg, "Selector failed to distinguish signal from noise features!"
    print("[OK] Feature selection quality validated successfully.")
    
    print("=" * 80)
    print("All validation checks passed.")
    print("=" * 80)


if __name__ == "__main__":
    main()
