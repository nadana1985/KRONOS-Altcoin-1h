import unittest
import importlib
import numpy as np
import pandas as pd
import warnings
import sys
import inspect
import os

# Ensure the root directory is on the path so we can import 'kronos'
sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))
warnings.filterwarnings('ignore')

class TestSovereignSuite(unittest.TestCase):
    """
    Supreme Institutional Risk Auditor and Chaos Engineering Architect
    KRONOS V5 Production Engine - Sovereign Stress-Testing Harness
    """

    @classmethod
    def setUpClass(cls):
        cls.test_kwargs = {
            "asset_a_col": "asset_a",
            "asset_b_col": "asset_b",
            "pred_col": "prediction_bounds",
            "actual_col": "actual_returns",
            "feature_cols": ["asset_a", "asset_b", "prediction_bounds"],
            "asset_cols": ["asset_a", "asset_b"],
            "raw_vol": "close"
        }
        cls.functions = {}
        cls.results = {
            "flatline": {},
            "collinear": {},
            "flash_shock": {},
            "causal": {}
        }
        # Import all 100 point modules dynamically
        for i in range(1, 101):
            point_name = f"point_{i:02d}"
            module_path = f"kronos.quant_spec.overrides.{point_name}"
            try:
                mod = importlib.import_module(module_path)
                func_name = f"compute_{point_name}_override"
                if hasattr(mod, func_name):
                    cls.functions[i] = getattr(mod, func_name)
            except ImportError:
                # Some modules might not be fully implemented, we skip them silently
                pass
            except Exception as e:
                print(f"Failed to load {module_path}: {e}")

        print(f"Successfully loaded {len(cls.functions)} / 100 point modules for testing.\n")
        
    @classmethod
    def tearDownClass(cls):
        total_tests = len(cls.functions) * 4
        passed = sum(1 for category in cls.results.values() for res in category.values() if res is True)
        
        print("\n" + "="*60)
        print("SOVEREIGN SUITE RESILIENCE REPORT")
        print("="*60)
        for cat, results in cls.results.items():
            cat_pass = sum(1 for res in results.values() if res is True)
            cat_fail = len(results) - cat_pass
            print(f"Vector: {cat.upper():<15} | PASS: {cat_pass:02d} | FAIL: {cat_fail:02d}")
        
        print("-" * 60)
        if total_tests > 0:
            score = (passed / total_tests) * 100
            print(f"OVERALL SYSTEM RESILIENCE SCORE: {score:.2f}%")
        else:
            print("OVERALL SYSTEM RESILIENCE SCORE: N/A (No modules tested)")
        print("="*60)

    def _get_base_df(self, n=1000, value=100.0):
        df = pd.DataFrame(index=pd.date_range("2026-01-01", periods=n))
        for col in ['open', 'high', 'low', 'close', 'price', 'volume', 'slot_15', 'asset_a', 'asset_b', 'prediction_bounds', 'actual_returns']:
            df[col] = value
        return df

    def test_1_illiquid_flatline(self):
        """1. THE ILLIQUID FLATLINE ADVERSARIAL MATRIX (Zero-Variance Check)"""
        n = 1000
        df = self._get_base_df(n, 100.0)
        W_t = np.full(n, 20.0)
        epsilon_t = np.full(n, 0.5)
        
        for i, func in self.__class__.functions.items():
            try:
                sig = inspect.signature(func)
                accepts_kwargs = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
                if accepts_kwargs:
                    res = func(df.copy(), W_t.copy(), epsilon_t.copy(), symbol="FLAT", **self.__class__.test_kwargs)
                else:
                    res = func(df.copy(), W_t.copy(), epsilon_t.copy(), symbol="FLAT")
                
                vals = res.values if isinstance(res, (pd.Series, pd.DataFrame)) else res
                vals = np.asarray(vals, dtype=float)
                
                if np.isnan(vals).any() or np.isinf(vals).any():
                    self.__class__.results["flatline"][i] = False
                    print(f"[FAIL] Point {i:02d} Flatline: Output contains NaN or Inf (Division by zero risk)")
                else:
                    self.__class__.results["flatline"][i] = True
            except Exception as e:
                self.__class__.results["flatline"][i] = False
                print(f"[EXCEPTION] Point {i:02d} Flatline: {e}")

    def test_2_linear_synchronization(self):
        """2. PERFECT LINEAR SYNCHRONIZATION SHOCK (Singularity Check)"""
        n = 1000
        # Perfectly collinear features
        base_series = np.linspace(10, 110, n)
        df = pd.DataFrame(index=pd.date_range("2026-01-01", periods=n))
        # Correlation = exactly 1.0 or -1.0
        for col in ['open', 'high', 'low', 'close', 'price', 'volume', 'slot_15', 'feature_A', 'feature_B', 'asset_a', 'asset_b', 'prediction_bounds', 'actual_returns']:
            df[col] = base_series * (np.random.choice([1.0, 2.0, -1.0]))
        
        W_t = np.full(n, 50.0)
        epsilon_t = np.full(n, 0.1)

        for i, func in self.__class__.functions.items():
            try:
                sig = inspect.signature(func)
                accepts_kwargs = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
                if accepts_kwargs:
                    res = func(df.copy(), W_t.copy(), epsilon_t.copy(), symbol="SYNC", **self.__class__.test_kwargs)
                else:
                    res = func(df.copy(), W_t.copy(), epsilon_t.copy(), symbol="SYNC")
                
                vals = res.values if isinstance(res, (pd.Series, pd.DataFrame)) else res
                vals = np.asarray(vals, dtype=float)
                    
                if np.isnan(vals).any() or np.isinf(vals).any():
                    self.__class__.results["collinear"][i] = False
                    print(f"[FAIL] Point {i:02d} Synchronization: Matrix inversion singularity / NaN generated")
                else:
                    self.__class__.results["collinear"][i] = True
            except Exception as e:
                self.__class__.results["collinear"][i] = False
                print(f"[EXCEPTION] Point {i:02d} Synchronization: {e}")

    def test_3_microburst_flash_shock(self):
        """3. UNBOUNDED MICROBURST FLASH SHOCKS (Volatility Overflows)"""
        n = 1000
        df = pd.DataFrame(index=pd.date_range("2026-01-01", periods=n))
        noise = np.random.normal(100, 2, n)
        for col in ['open', 'high', 'low', 'close', 'price', 'volume', 'slot_15', 'asset_a', 'asset_b', 'prediction_bounds', 'actual_returns']:
            df[col] = noise
            
        # Inject instantaneous 100-sigma flash boom spike
        spike_idx = 500
        df.iloc[spike_idx] = df.iloc[spike_idx] * 100
        # Immediately followed by a flatline
        df.iloc[spike_idx+1:] = 100.0

        W_t = np.full(n, 20.0)
        epsilon_t = np.full(n, 0.5)

        for i, func in self.__class__.functions.items():
            try:
                sig = inspect.signature(func)
                accepts_kwargs = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
                if accepts_kwargs:
                    res = func(df.copy(), W_t.copy(), epsilon_t.copy(), symbol="SHOCK", **self.__class__.test_kwargs)
                else:
                    res = func(df.copy(), W_t.copy(), epsilon_t.copy(), symbol="SHOCK")
                
                vals = res.values if isinstance(res, (pd.Series, pd.DataFrame)) else res
                vals = np.asarray(vals, dtype=float)
                    
                if np.isnan(vals).any() or np.isinf(vals).any():
                    self.__class__.results["flash_shock"][i] = False
                    print(f"[FAIL] Point {i:02d} Microburst: Overflow or NaN after shock")
                else:
                    self.__class__.results["flash_shock"][i] = True
            except Exception as e:
                self.__class__.results["flash_shock"][i] = False
                print(f"[EXCEPTION] Point {i:02d} Microburst: {e}")

    def test_4_temporal_boundary_causal(self):
        """4. TEMPORAL BOUNDARY & CAUSAL INDEX VALIDATION"""
        n = 1000
        df = pd.DataFrame(index=pd.date_range("2026-01-01", periods=n))
        for col in ['open', 'high', 'low', 'close', 'price', 'volume', 'slot_15', 'asset_a', 'asset_b', 'prediction_bounds', 'actual_returns']:
            df[col] = np.random.normal(100, 5, n)
            
        W_t = np.random.randint(2, 500, n).astype(float)
        epsilon_t = np.random.uniform(-100.0, 100.0, n)
        
        t_target = 800

        for i, func in self.__class__.functions.items():
            try:
                print(f"Test 4: Running point {i}", flush=True)
                # First pristine run
                sig = inspect.signature(func)
                accepts_kwargs = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
                if accepts_kwargs:
                    res1 = func(df.copy(), W_t.copy(), epsilon_t.copy(), symbol="CAUSAL", **self.__class__.test_kwargs)
                else:
                    res1 = func(df.copy(), W_t.copy(), epsilon_t.copy(), symbol="CAUSAL")
                
                # Perturb data at contemporary t_target
                df_perturbed = df.copy()
                W_t_perturbed = W_t.copy()
                epsilon_t_perturbed = epsilon_t.copy()
                
                df_perturbed.iloc[t_target] = df_perturbed.iloc[t_target] * 50
                W_t_perturbed[t_target] = 999.0
                epsilon_t_perturbed[t_target] = 999.0
                
                # Second perturbed run
                if accepts_kwargs:
                    res2 = func(df_perturbed, W_t_perturbed, epsilon_t_perturbed, symbol="CAUSAL", **self.__class__.test_kwargs)
                else:
                    res2 = func(df_perturbed, W_t_perturbed, epsilon_t_perturbed, symbol="CAUSAL")
                
                vals1 = res1.values if isinstance(res1, (pd.Series, pd.DataFrame)) else res1
                vals2 = res2.values if isinstance(res2, (pd.Series, pd.DataFrame)) else res2
                vals1 = np.asarray(vals1, dtype=float)
                vals2 = np.asarray(vals2, dtype=float)

                # Verify history [0 : t-1] remains completely unchanged
                diff = np.abs(vals1[:t_target] - vals2[:t_target])
                
                # Nan equality check
                valid_mask = ~np.isnan(vals1[:t_target]) & ~np.isnan(vals2[:t_target])
                
                if np.any(diff[valid_mask] > 1e-8):
                    self.__class__.results["causal"][i] = False
                    print(f"[FAIL] Point {i:02d} Causality: Temporal lookahead detected! Output [0:t-1] was altered by data at t.")
                else:
                    self.__class__.results["causal"][i] = True
            except Exception as e:
                self.__class__.results["causal"][i] = False
                print(f"[EXCEPTION] Point {i:02d} Causality: {e}")

if __name__ == '__main__':
    unittest.main(verbosity=2)
