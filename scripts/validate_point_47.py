"""
Validation script for Point 47: Rolling Non-Parametric Dynamic Time Warping (DTW) Alignment Matrix
"""

import sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent.parent))

from kronos.quant_spec.overrides.point_47 import (
    compute_point_47_override,
    dtw_sakoe_chiba
)


def main():
    print("=" * 80)
    print("KRONOS Point 47 Validation (Rolling Sakoe-Chiba DTW)")
    print("=" * 80)

    n_samples = 100
    np.random.seed(47)

    # 1. Create two target feature vectors
    # x is a sine wave
    # y is a shifted sine wave (phase shifted by 2 indices)
    t_vals = np.linspace(0, 10, n_samples)
    x = np.sin(t_vals)
    y = np.sin(t_vals - 0.2)  # shifted

    df = pd.DataFrame({
        "target_x": x,
        "target_y": y,
        "close": 100.0,
        "high": 100.0,
        "low": 100.0,
        "volume": 1000000.0
    })

    # Parameters
    W_t = np.full(n_samples, 20)
    epsilon_t = np.full(n_samples, 1e-12)

    print("Running Sakoe-Chiba DTW override...")
    similarity = compute_point_47_override(
        df=df,
        target_x_col="target_x",
        target_y_col="target_y",
        W_t=W_t,
        epsilon_t=epsilon_t,
        symbol="TEST_DTW"
    )

    print(f"Similarity series shape: {similarity.shape}")
    assert isinstance(similarity, pd.DataFrame), "Output must be a pd.DataFrame!"
    assert similarity.index.equals(df.index), "Index alignment mismatch!"

    # 2. Check structural boundary exit: indices t < w must have similarity 0.0
    print("Verifying structural boundary exit...")
    for t in range(20):
        assert similarity["dtw_similarity"].iloc[t] == 0.0, f"Index {t} did not exit with 0.0!"
    print("[OK] Structural boundary exit verified successfully.")

    # 3. Check causality barrier
    print("Verifying strict causality barrier...")
    for t_test in [30, 60, 90]:
        df_truncated = df.iloc[:t_test + 1].copy()
        similarity_truncated = compute_point_47_override(
            df=df_truncated,
            target_x_col="target_x",
            target_y_col="target_y",
            W_t=W_t[:t_test + 1],
            epsilon_t=epsilon_t[:t_test + 1],
            symbol="TEST_DTW_CAUSAL"
        )
        np.testing.assert_almost_equal(
            similarity_truncated["dtw_similarity"].iloc[-1],
            similarity["dtw_similarity"].iloc[t_test],
            decimal=7,
            err_msg=f"Causality violation detected at index {t_test}!"
        )
    print("[OK] Causality barrier verified successfully.")

    # 4. Check DTW alignment effectiveness
    # Perfect match should result in high similarity
    df_perfect = pd.DataFrame({
        "target_x": x,
        "target_y": x,
    })
    sim_perfect = compute_point_47_override(
        df=df_perfect,
        target_x_col="target_x",
        target_y_col="target_y",
        W_t=W_t,
        epsilon_t=epsilon_t,
        symbol="TEST_PERFECT"
    )
    print(f"Perfect match similarity (t=50): {sim_perfect['dtw_similarity'].iloc[50]:.4f}")
    assert sim_perfect["dtw_similarity"].iloc[50] > 0.99, "Perfect match similarity is too low!"

    # Shifted match should still have reasonably high similarity due to Sakoe-Chiba warping
    # whereas Euclidean distance would be larger
    dtw_dist_shifted = dtw_sakoe_chiba(x[30:50], y[30:50], r=3)
    euclidean_dist_shifted = np.sum(np.abs(x[30:50] - y[30:50]))
    print(f"Shifted series (t=50 lookback=20): DTW distance = {dtw_dist_shifted:.4f}, Euclidean = {euclidean_dist_shifted:.4f}")
    assert dtw_dist_shifted < euclidean_dist_shifted, "Sakoe-Chiba DTW failed to find a warp path cheaper than Euclidean diagonal!"
    print("[OK] Sakoe-Chiba alignment logic works correctly.")

    print("=" * 80)
    print("All validation checks passed.")
    print("=" * 80)


if __name__ == "__main__":
    main()
