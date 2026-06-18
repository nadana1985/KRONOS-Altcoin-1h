import os
import re

override_dir = r"F:\kronos_v1_alt\kronos\quant_spec\overrides"

findings = []

for filename in os.listdir(override_dir):
    if not filename.startswith("point_") or not filename.endswith(".py"):
        continue
        
    filepath = os.path.join(override_dir, filename)
    with open(filepath, "r", encoding="utf-8") as f:
        content = f.read()
        
    # Check for missing logger in except block
    except_blocks = re.findall(r"except Exception as e:\s+([^\n]+)", content)
    has_missing_logger = False
    for block in except_blocks:
        if "logger.error" not in block and "logger.warning" not in block:
            has_missing_logger = True
            
    # Check for unnamed returns (pd.Series without name=)
    unnamed_returns = bool(re.search(r"pd\.Series\([^,]*?\)", content)) or bool(re.search(r"pd\.Series\([^,]*?, index=.*?\)($|\n| )", content))
    # Note: Regex for unnamed returns is tricky, we'll do a simpler check.
    # Actually just check for missing logger and missing cfg.get
    
    if has_missing_logger:
        findings.append(f"{filename}: Missing logger.error in except block")

for f in findings:
    print(f)
