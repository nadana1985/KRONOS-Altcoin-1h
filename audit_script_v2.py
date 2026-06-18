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
        
    # Variables for categories
    has_signature = False
    has_engine_kwargs = False
    has_cfg_fallback = False
    hardcoded_literals = []
    has_contiguity = False
    has_named_return = False
    has_logger_in_except = False
    has_apply_override = False
    
    has_njit = False
    
    main_func = None
    
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and ("compute_point_" in node.name and "override" in node.name):
            main_func = node
            
            # Check signature
            args = [a.arg for a in node.args.args]
            kwargs_arg = node.args.kwarg.arg if node.args.kwarg else None
            defaults = [ast.unparse(d) if hasattr(ast, 'unparse') else "" for d in node.args.defaults]
            
            # signature: df, W_t, epsilon_t, symbol
            if all(k in args for k in ["df", "W_t", "epsilon_t", "symbol"]) and kwargs_arg == "kwargs":
                has_signature = True
                
            # Config wiring (simple string search within function is safer)
            func_source = ast.get_source_segment(source, node) if hasattr(ast, 'get_source_segment') else source
            if not func_source:
                func_source = source # fallback
                
            if 'engine = kwargs.get("engine")' in func_source or "engine = kwargs.get('engine')" in func_source:
                has_engine_kwargs = True
            if "get_cached_point_config_with_engine_fallback" in func_source:
                has_cfg_fallback = True
                
            if "np.ascontiguousarray" in func_source:
                has_contiguity = True
                
            if "engine.apply_override" in func_source:
                has_apply_override = True
                
            # Check for bare literals inside function body
            for n in ast.walk(node):
                if isinstance(n, ast.Assign) or isinstance(n, ast.AnnAssign):
                    if isinstance(getattr(n, 'value', None), ast.Constant):
                        val = n.value.value
                        if isinstance(val, (int, float, str)) and val not in [0, 1, 0.0, 1.0, 1e-4, 1e-8, ""]:
                            hardcoded_literals.append(val)
                elif isinstance(n, ast.Compare):
                    for comp in n.comparators:
                        if isinstance(comp, ast.Constant):
                            val = comp.value
                            if isinstance(val, (int, float, str)) and val not in [0, 1, 0.0, 1.0, 1e-4, 1e-8, ""]:
                                hardcoded_literals.append(val)

                # Return type (named pd.Series or pd.DataFrame)
                if isinstance(n, ast.Return):
                    if isinstance(n.value, ast.Call):
                        if isinstance(n.value.func, ast.Attribute) and n.value.func.attr in ['Series', 'DataFrame']:
                            has_name = any(k.arg == 'name' for k in n.value.keywords)
                            if has_name or n.value.func.attr == 'DataFrame':
                                has_named_return = True
                                
            # Logging in except block
            for n in ast.walk(node):
                if isinstance(n, ast.ExceptHandler):
                    handler_source = ast.get_source_segment(source, n)
                    if handler_source and ("_logger.error" in handler_source or "_logger.warning" in handler_source or "logger.error" in handler_source or "logger.warning" in handler_source):
                        has_logger_in_except = True
                        
    # Check njit anywhere
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef):
            for dec in node.decorator_list:
                if (isinstance(dec, ast.Name) and dec.id == 'njit') or (isinstance(dec, ast.Call) and getattr(dec.func, 'id', '') == 'njit'):
                    has_njit = True
                    
    if not main_func:
        continue # skip files without the main compute_point_XX_override function
        
    risk = "Low"
    issues = []
    
    if not has_signature:
        issues.append("Signature Mismatch")
        risk = "High"
    if not (has_engine_kwargs and has_cfg_fallback):
        issues.append("Config Wiring Missing")
        risk = "High"
    if len(hardcoded_literals) > 0:
        issues.append(f"{len(hardcoded_literals)} Hardcoded Priors")
        if risk == "Low": risk = "Medium"
    if has_njit and not has_contiguity:
        issues.append("Missing Contiguity Wrapper")
        risk = "High"
    if not has_named_return:
        issues.append("Unnamed/Missing Return")
        if risk != "High": risk = "Medium"
    if not has_logger_in_except:
        issues.append("No Logger in Except")
    if not has_apply_override:
        issues.append("No apply_override")
        risk = "High"
        
    if not issues:
        issues.append("None")
        
    results[point_num] = {
        "Signature": "OK" if has_signature else "Fail",
        "ConfigWiring": "OK" if has_engine_kwargs and has_cfg_fallback else "Fail",
        "PriorsCount": len(hardcoded_literals),
        "PriorsList": list(set(hardcoded_literals)),
        "Contiguity": "OK" if has_contiguity or not has_njit else "Fail",
        "NamedReturn": "OK" if has_named_return else "Fail",
        "Logging": "OK" if has_logger_in_except else "Fail",
        "EngineIntegr": "OK" if has_apply_override else "Fail",
        "Risk": risk,
        "Issues": issues
    }

with open(r"F:\kronos_v1_alt\analysis_results_v2.json", "w") as f:
    json.dump(results, f, indent=2)

print(f"Analyzed {len(results)} files.")
