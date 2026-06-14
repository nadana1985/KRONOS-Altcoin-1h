import json

with open("audit_summary.json", "r") as f:
    summary = json.load(f)

print(f"Total points audited: {len(summary)}")

# 1. Check basic structure
missing_defaults = []
missing_load_config = []
missing_compute_override = []
hardcodes = {}
signature_mismatches = []
vectorization_issues = []
engine_call_missing = []

for pt, data in summary.items():
    if "error" in data:
        print(f"Error in {pt}: {data['error']}")
        continue
    
    if not data["uses_defaults"]:
        missing_defaults.append(pt)
    if not data["defines_load_config"]:
        missing_load_config.append(pt)
    if not data["defines_compute_override"]:
        missing_compute_override.append(pt)
    
    # Check signature
    main_func = f"compute_{pt}_override"
    if main_func not in data["signatures"]:
        # check if there's any compute_*_override
        matches = [f for f in data["signatures"] if f.startswith("compute_point_") and f.endswith("_override")]
        if matches:
            main_func = matches[0]
        else:
            main_func = None
            
    if main_func:
        args = data["signatures"][main_func]
        # Check standard arguments: engine, symbol, df/data, kwargs
        # Ensure engine is there
        if "engine" not in args:
            signature_mismatches.append(f"{pt}: missing engine arg in {main_func}")
    else:
        signature_mismatches.append(f"{pt}: no compute_point_XX_override function found")
        
    if len(data["hardcode_violations"]) > 0:
        hardcodes[pt] = data["hardcode_violations"]
        
    if not data["has_engine_call"]:
        engine_call_missing.append(pt)
        
    if not data["has_vectorized"]:
        vectorization_issues.append(pt)

print(f"Missing defaults: {len(missing_defaults)}")
print(f"Missing load_config: {len(missing_load_config)}")
print(f"Missing compute_override: {len(missing_compute_override)}")
print(f"Missing engine call: {len(engine_call_missing)}")
print(f"Signature mismatches/issues: {len(signature_mismatches)}")
print(f"Points with hardcoded numeric values: {len(hardcodes)}")

# Let's print out points and their violations:
print("\n--- Hardcodes Details ---")
for pt, viols in sorted(hardcodes.items()):
    # format: function, line, value
    viol_strs = [f"{func} (line {line}): {val}" for func, line, val in viols]
    print(f"{pt}: {len(viols)} hardcodes -> {', '.join(viol_strs[:5])}...")

print("\n--- Missing Engine Call Details ---")
print(", ".join(sorted(engine_call_missing)))

print("\n--- Signature Details ---")
for sig in signature_mismatches:
    print(sig)
