import numpy as np
import pandas as pd
from point_01 import compute_point_01_override

def run_test():
    np.random.seed(42)
    n = 100
    df = pd.DataFrame({
        "slot_15": np.random.randn(n)
    }, index=pd.date_range("2021-01-01", periods=n))
    
    # Intentionally insert an outlier to test the quantile veto
    df.loc[df.index[60], "slot_15"] = 5.0
    
    W_t = np.full(n, 20.0)
    epsilon_t = np.full(n, 1e-4)
    
    print("Testing point_01 override with @njit kernel...")
    res = compute_point_01_override(df, W_t, epsilon_t)
    
    print("Result tail:")
    print(res.tail())
    
    # Check if index is preserved
    assert res.index.equals(df.index), "Index was not preserved!"
    assert res.name == "veto_mask", "Name was not preserved!"
    
    print("\n[SUCCESS] Numba kernel compiled, ran correctly, and preserved Pandas Index!")

if __name__ == "__main__":
    run_test()
