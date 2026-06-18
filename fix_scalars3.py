import os
import glob
import re

target_dir = r"F:\kronos_v1_alt\kronos\quant_spec\overrides"

w_pattern = re.compile(r"^(\s*)w_arr = np\.asarray\(W_t, dtype=np\.float64\)", re.MULTILINE)
eps_pattern = re.compile(r"^(\s*)eps_arr = np\.asarray\(epsilon_t, dtype=np\.float64\)", re.MULTILINE)

files_modified = 0

for filepath in glob.glob(os.path.join(target_dir, "point_*.py")):
    with open(filepath, "r", encoding="utf-8") as f:
        content = f.read()
        
    original = content
    
    if w_pattern.search(content):
        def w_repl(m):
            ind = m.group(1)
            return (f"{ind}if np.isscalar(W_t) or len(np.asarray(W_t).shape) == 0:\n"
                    f"{ind}    w_arr = np.full(len(df), float(W_t))\n"
                    f"{ind}else:\n"
                    f"{ind}    w_arr = np.asarray(W_t, dtype=np.float64)")
        content = w_pattern.sub(w_repl, content)
        
    if eps_pattern.search(content):
        def eps_repl(m):
            ind = m.group(1)
            return (f"{ind}if np.isscalar(epsilon_t) or len(np.asarray(epsilon_t).shape) == 0:\n"
                    f"{ind}    eps_arr = np.full(len(df), float(epsilon_t))\n"
                    f"{ind}else:\n"
                    f"{ind}    eps_arr = np.asarray(epsilon_t, dtype=np.float64)")
        content = eps_pattern.sub(eps_repl, content)
        
    if content != original:
        with open(filepath, "w", encoding="utf-8") as f:
            f.write(content)
        files_modified += 1
        print(f"Updated {os.path.basename(filepath)}")

print(f"Total files updated: {files_modified}")
