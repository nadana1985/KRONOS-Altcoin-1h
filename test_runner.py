
import sys
import pandas as pd
import numpy as np
import traceback

sys.path.append(r"F:\kronos_v1_alt")
df = pd.DataFrame({'close': [100.0]*50, 'volume': [1000.0]*50, 'open': [100.0]*50, 'high': [100.0]*50, 'low': [100.0]*50}, index=pd.date_range('2026-01-01', periods=50))
W_t = np.full(50, 10.0)
epsilon_t = np.full(50, 0.01)

for i in range(1, 101):
    pt = f"{i:02d}"
    try:
        from kronos.quant_spec.overrides import __dict__ as kv
        import importlib
        mod = importlib.import_module(f"kronos.quant_spec.overrides.point_{pt}")
        func = getattr(mod, f"compute_point_{pt}_override")
        func(df, W_t, epsilon_t, symbol='TEST', asset_a_col='close', asset_b_col='close', pred_col='close', actual_col='close', target_col='close', feature_cols=['close'], asset_cols=['close'])
    except NameError as e:
        print(f"NAMEERROR|{pt}|{e}")
    except KeyError as e:
        print(f"KEYERROR|{pt}|{e}")
    except Exception as e:
        pass
