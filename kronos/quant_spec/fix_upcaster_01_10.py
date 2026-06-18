import os
import re

override_dir = r"F:\kronos_v1_alt\kronos\quant_spec\overrides"

target_files = [f"point_{str(i).zfill(2)}.py" for i in range(1, 11)]

redundant_pattern = re.compile(
    r"\s*if np\.isscalar\(W_t\) or len\(np\.asarray\(W_t\)\.shape\) == 0:.*?eps_arr = np\.asarray\(epsilon_t, dtype=np\.float64\)", 
    re.DOTALL
)

v5_upcaster = """
    _W = np.asarray(W_t)
    w_arr = np.full(len(df), float(_W.item() if _W.ndim == 0 else _W[-1])) if _W.ndim == 0 or len(_W) == 1 else _W.astype(np.float64)
    
    _eps = np.asarray(epsilon_t)
    eps_arr = np.full(len(df), float(_eps.item() if _eps.ndim == 0 else _eps[-1])) if _eps.ndim == 0 or len(_eps) == 1 else _eps.astype(np.float64)"""

for filename in target_files:
    filepath = os.path.join(override_dir, filename)
    if not os.path.exists(filepath):
        continue
        
    with open(filepath, "r", encoding="utf-8") as f:
        content = f.read()
        
    new_content, count = redundant_pattern.subn(v5_upcaster, content)
    
    if count > 0:
        with open(filepath, "w", encoding="utf-8") as f:
            f.write(new_content)
        print(f"Fixed {filename}")
    else:
        print(f"Pattern not found in {filename}")

