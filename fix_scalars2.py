import os
import glob
import re

target_dir = r"F:\kronos_v1_alt\kronos\quant_spec\overrides"

pattern = re.compile(r"^(\s*)w_arr = np\.asarray\(W_t, dtype=np\.float64\)\n\s*eps_arr = np\.asarray\(epsilon_t, dtype=np\.float64\)", re.MULTILINE)

files_modified = 0

for filepath in glob.glob(os.path.join(target_dir, "point_*.py")):
    with open(filepath, "r", encoding="utf-8") as f:
        content = f.read()
        
    if pattern.search(content):
        def replacer(match):
            indent = match.group(1)
            return (f"{indent}if np.isscalar(W_t) or len(np.asarray(W_t).shape) == 0:\n"
                    f"{indent}    w_arr = np.full(len(df), float(W_t))\n"
                    f"{indent}else:\n"
                    f"{indent}    w_arr = np.asarray(W_t, dtype=np.float64)\n\n"
                    f"{indent}if np.isscalar(epsilon_t) or len(np.asarray(epsilon_t).shape) == 0:\n"
                    f"{indent}    eps_arr = np.full(len(df), float(epsilon_t))\n"
                    f"{indent}else:\n"
                    f"{indent}    eps_arr = np.asarray(epsilon_t, dtype=np.float64)")
                    
        new_content = pattern.sub(replacer, content)
        
        with open(filepath, "w", encoding="utf-8") as f:
            f.write(new_content)
        files_modified += 1
        print(f"Updated {os.path.basename(filepath)}")

print(f"Total files updated: {files_modified}")
