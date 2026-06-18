import os
import ast
import glob
import json
import re

directory = r"F:\kronos_v1_alt\kronos\quant_spec\overrides"
point_files = glob.glob(os.path.join(directory, "point_*.py"))
point_files.sort()

results = {}

for filepath in point_files:
    filename = os.path.basename(filepath)
    point_num = filename.split('_')[1].split('.')[0]
    
    with open(filepath, 'r', encoding='utf-8') as f:
        source = f.read()
        
    try:
        tree = ast.parse(source)
    except Exception as e:
        print(f"Error parsing {filename}: {e}")
        continue
        
    has_kwargs = False
    has_canonical_params = False
    return_type_ok = False
    
    has_engine_kwargs = False
    has_cfg_cache = False
    has_import_cfg_cache = False
    
    hardcoded_literals = []
    
    has_njit = False
    has_ascontiguousarray = False
    pandas_in_njit = False
    
    logger_usage = []
    has_unnamed_return = False
    
    if "engine = kwargs.get(\"engine\")" in source or "engine = kwargs.get('engine')" in source:
        has_engine_kwargs = True
    if "get_cached_point_config_with_engine_fallback" in source:
        has_cfg_cache = True
    if "from kronos.quant_spec.override_config_cache import get_cached_point_config_with_engine_fallback" in source or "import get_cached_point_config_with_engine_fallback" in source:
        has_import_cfg_cache = True
        
    if "np.ascontiguousarray" in source:
        has_ascontiguousarray = True
        
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef):
            is_njit = False
            for dec in node.decorator_list:
                if isinstance(dec, ast.Name) and dec.id == 'njit':
                    has_njit = True
                    is_njit = True
                elif isinstance(dec, ast.Call) and isinstance(dec.func, ast.Name) and dec.func.id == 'njit':
                    has_njit = True
                    is_njit = True
                    
            if is_njit:
                for n in ast.walk(node):
                    if isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name) and n.value.id == 'pd':
                        pandas_in_njit = True
                        
            if not is_njit and (node.name.startswith("compute_") or node.name.startswith("point_")):
                args = [a.arg for a in node.args.args]
                if len(args) >= 4:
                    has_canonical_params = True
                if node.args.kwarg and node.args.kwarg.arg == "kwargs":
                    has_kwargs = True
                
                # crude return type check
                if "pd.Series" in source or "pd.DataFrame" in source:
                    return_type_ok = True
                if "-> pd.Series" in source or "-> pd.DataFrame" in source:
                    return_type_ok = True
                    
                # literal checking
                for n in ast.walk(node):
                    if isinstance(n, ast.Assign):
                        if isinstance(n.value, ast.Constant) and isinstance(n.value.value, (int, float)):
                            val = n.value.value
                            if val not in [0, 1, 0.0, 1.0, 1e-4, 1e-8, 100, 252, -1]:
                                hardcoded_literals.append(val)
                    if isinstance(n, ast.Return):
                        if isinstance(n.value, ast.Call):
                            if isinstance(n.value.func, ast.Attribute) and n.value.func.attr == 'Series':
                                has_name = any(k.arg == 'name' for k in n.value.keywords)
                                if not has_name:
                                    has_unnamed_return = True

        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Attribute) and isinstance(node.func.value, ast.Name) and node.func.value.id == 'logger':
                logger_usage.append(node.func.attr)

    # Calculate undefined vars using regex for some specific ones
    undefined_vars = []
    if "engine" in source and not ("engine =" in source or "engine=" in source or "for engine" in source or "engine," in source or "def " in source and "engine" in source):
         undefined_vars.append("engine")

    # Risk calculation
    risk = "Low"
    issues = []
    
    if not (has_canonical_params and has_kwargs):
        issues.append("Signature Mismatch")
        risk = "Medium"
    if not return_type_ok:
        issues.append("Bad Return Type")
    if not has_cfg_cache:
        issues.append("Missing config cache")
        risk = "High"
    if not has_engine_kwargs:
        issues.append("Missing engine kwarg")
        if risk != "High": risk = "Medium"
    if not has_ascontiguousarray and has_njit:
        issues.append("Missing contiguity wrappers")
        if risk != "High": risk = "Medium"
    if pandas_in_njit:
        issues.append("Pandas in njit")
        risk = "High"
    if has_unnamed_return:
        issues.append("Unnamed return")
        if risk == "Low": risk = "Medium"
    if len(hardcoded_literals) > 0:
        issues.append(f"{len(hardcoded_literals)} bare literals")
    
    if len(issues) == 0:
        issues.append("None")
        
    results[point_num] = {
        "Signature": "OK" if has_canonical_params and has_kwargs and return_type_ok else "Mismatch",
        "Wiring": "OK" if has_engine_kwargs and has_cfg_cache and has_import_cfg_cache else "Missing",
        "Priors": len(hardcoded_literals),
        "PriorsList": list(set(hardcoded_literals)),
        "Numba": "OK" if has_njit else "None",
        "Contiguity": "OK" if has_ascontiguousarray or not has_njit else "Missing",
        "NamedReturn": "No" if has_unnamed_return else "OK",
        "Logging": ", ".join(list(set(logger_usage))) if logger_usage else "None",
        "Risk": risk,
        "Issues": issues
    }

with open(r"F:\kronos_v1_alt\analysis_results.json", "w") as f:
    json.dump(results, f, indent=2)

print(f"Analyzed {len(results)} files.")
