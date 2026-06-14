import json
from pathlib import Path

with open("audit_summary.json", "r") as f:
    audit_data = json.load(f)

# We want to format the output as a Markdown file containing the inspection report.
# We will save this report as an artifact `inspection_report.md` in the user's artifact directory.
# Let's write a Python script that will compile everything and format it beautifully.

artifact_dir = Path(r"C:\Users\USER\.gemini\antigravity\brain\fc7e8ad0-5be7-4c00-8ebd-e04f24be7daa")
report_path = artifact_dir / "inspection_report.md"

total_files = len(audit_data)
hardcode_violators = 0
missing_engine = 0
compliant_count = 0

detailed_rows = []

for pt_num in range(1, 101):
    pt_name = f"point_{pt_num:02d}"
    if pt_name not in audit_data:
        # Check if there is another naming (like point_100 instead of point_100.py)
        # Oh, point_100:
        if pt_num == 100:
            pt_name = "point_100"
        else:
            continue
            
    data = audit_data[pt_name]
    
    # Analyze compliance
    is_compliant = True
    issues = []
    
    # 1. Config loading
    expected_load_func = f"_load_{pt_name}_config"
    if pt_name == "point_01":
        # point_01 uses _load_config
        expected_load_func = "_load_config"
        
    actual_load_funcs = [f for f in data["signatures"] if f.startswith("_load_")]
    if not data["defines_load_config"]:
        is_compliant = False
        issues.append("Missing config loader function")
    elif expected_load_func not in data["signatures"] and actual_load_funcs:
        is_compliant = False
        issues.append(f"Non-standard config loader name: {actual_load_funcs[0]}")
        
    # 2. Hardcodes
    hardcodes_list = data.get("hardcode_violations", [])
    if len(hardcodes_list) > 0:
        is_compliant = False
        hardcode_violators += 1
        # Format hardcodes
        hc_strs = []
        for func, line, val in hardcodes_list:
            hc_strs.append(f"`{val}` in `{func}` (L{line})")
        issues.append(f"Hardcoded literals: {', '.join(hc_strs)}")
        
    # 3. Engine integration
    if not data["has_engine_call"]:
        is_compliant = False
        missing_engine += 1
        issues.append("Missing engine.apply_override() fallback integration")
        
    # 4. Signature
    main_func = f"compute_{pt_name}_override"
    if main_func not in data["signatures"]:
        is_compliant = False
        issues.append(f"Missing main function {main_func}")
    else:
        args = data["signatures"][main_func]
        if "engine" not in args:
            is_compliant = False
            issues.append(f"Signature mismatch: engine parameter missing in {main_func}")
            
    status = "FAIL"
    if is_compliant:
        status = "PASS"
        compliant_count += 1
    elif not hardcodes_list and data["has_engine_call"]:
        status = "WARNING"
        
    detailed_rows.append({
        "point": pt_name,
        "status": status,
        "issues": issues,
        "code_len": data["code_len"]
    })

# Format Markdown Report
report_content = f"""# KRONOS V5 Sovereign Quant Audit Report: High-Level Design Inspection

This report presents a comprehensive design audit of the 100 bias override modules located in `kronos/quant_spec/overrides/`.
The audit evaluates compliance with KRONOS V5 Sovereign Architecture Principles, focusing on the **Zero Inline Literal Doctrine** and **Bias Override Engine Integration**.

## Executive Summary

- **Total Files Audited**: {total_files}
- **Fully Compliant (PASS)**: {compliant_count} / {total_files}
- **Sovereignty & Hardcode Violations (FAIL/WARNING)**: {hardcode_violators} / {total_files}
- **Engine Integration Gaps (Missing `apply_override`)**: {missing_engine} / {total_files}

---

## Major Themes & Patterns Observed

### 1. The Zero Inline Literal Doctrine Violation
A significant number of modules contain hardcoded mathematical constants, sliding window sizes, threshold values, and convergence parameters directly inside their computation routines. While some variables are defined in the defaults config dictionary, they are bypassed inside the calculation or have hardcoded variants in internal functions.

### 2. Missing Engine Call Integration
Several points (primarily early-batch modules 1-34, 37-40, 82) do not pass their calculated overrides back through the `BiasOverrideEngine.apply_override` mechanism, preventing centralized logging, backtest status checks, or live parameter overriding from the control plane.

### 3. Diverse Config Loader Signatures
Although a standard config loader pattern is required, some files name their helper `_load_config` while others use `_load_point_XX_config`. Harmonization is needed.

---

## Per-Point Audit Breakdown

| Module | Status | Identified Issues / Notes | Line Count |
| :--- | :---: | :--- | :---: |
"""

for row in detailed_rows:
    issue_text = "; ".join(row["issues"]) if row["issues"] else "None (Fully Compliant)"
    report_content += f"| [{row['point']}](file:///f:/kronos_v1_alt/kronos/quant_spec/overrides/{row['point']}.py) | **{row['status']}** | {issue_text} | {row['code_len']} |\n"

report_content += """
---

## Key Recommendations

1. **Strict Parameters Centralization**: Refactor all hardcoded constants into `_DEFAULT_CONFIG` / YAML and load them dynamically.
2. **Standardize Loader Signatures**: Enforce `_load_point_XX_config` and uniform configuration structures.
3. **Harmonize Engine Registration**: Update all points to utilize `engine.apply_override` for runtime telemetry.
4. **Automated Smoke Tests**: Establish lint/AST validation scripts (similar to the one used for this audit) in the CI/CD pipeline to prevent future sovereignty violations.
"""

with open(report_path, "w", encoding="utf-8") as out:
    out.write(report_content)

print(f"Report written successfully to {report_path}")
