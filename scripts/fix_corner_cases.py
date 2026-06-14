import os
import glob

files = [
    r"F:\kronos_v1_alt\kronos\quant_spec\overrides\point_100.py",
    r"F:\kronos_v1_alt\kronos\quant_spec\overrides\point_92.py",
    r"F:\kronos_v1_alt\kronos\quant_spec\overrides\point_93.py",
    r"F:\kronos_v1_alt\kronos\quant_spec\overrides\point_94.py",
    r"F:\kronos_v1_alt\kronos\quant_spec\overrides\point_95.py",
]

for fp in files:
    if not os.path.exists(fp): continue
    with open(fp, "r") as f:
        content = f.read()
    
    # Fix missing comma
    content = content.replace("soft_integer_window_interpolation\n", "soft_integer_window_interpolation,\n")
    
    with open(fp, "w") as f:
        f.write(content)
    print(f"Fixed {os.path.basename(fp)}")
