import os
import ast
import glob
import json

directory = r"F:\kronos_v1_alt\kronos\quant_spec\overrides"
point_files = glob.glob(os.path.join(directory, "point_*.py"))
point_files.sort()

results = {}

class LiteralVisitor(ast.NodeVisitor):
    def __init__(self):
        self.literals = []
        # contexts to ignore literals inside
        self.ignore_contexts = ['logger', '_logger', 'get', 'apply_override']
        self.in_ignored_call = False

    def visit_Call(self, node):
        # Check if this call is one we want to ignore strings/literals in
        func_name = ""
        if isinstance(node.func, ast.Attribute):
            func_name = node.func.attr
            if isinstance(node.func.value, ast.Name):
                func_name = f"{node.func.value.id}.{func_name}"
        elif isinstance(node.func, ast.Name):
            func_name = node.func.id
            
        should_ignore = any(ig in func_name for ig in self.ignore_contexts)
        old_ignored = self.in_ignored_call
        if should_ignore:
            self.in_ignored_call = True
            
        self.generic_visit(node)
        
        self.in_ignored_call = old_ignored

    def visit_Constant(self, node):
        if not self.in_ignored_call:
            val = node.value
            if isinstance(val, (int, float, str)):
                if val not in [0, 1, 0.0, 1.0, 1e-4, 1e-8, "", -1]:
                    self.literals.append(val)
        self.generic_visit(node)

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
        
    main_func = None
    njit_funcs = set()
    
    # 1. Identify functions
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef):
            if node.name == f"compute_point_{point_num}_override":
                main_func = node
            # Check if njit
            is_njit = False
            for dec in node.decorator_list:
                if (isinstance(dec, ast.Name) and dec.id == 'njit') or (isinstance(dec, ast.Call) and getattr(dec.func, 'id', '') == 'njit'):
                    is_njit = True
            if is_njit:
                njit_funcs.add(node.name)
                
    if not main_func:
        continue

    # Categories
    has_signature = False
    has_engine_kwargs = False
    has_cfg_fallback = False
    has_contiguity = True # default true, fail if njit called without it
    has_named_return = False
    has_logger_in_except = False
    has_apply_override_proper = False
    
    # 1. Signature Compliance
    args = [a.arg for a in main_func.args.args]
    kwargs_arg = main_func.args.kwarg.arg if main_func.args.kwarg else None
    if all(k in args for k in ["df", "W_t", "epsilon_t", "symbol"]) and kwargs_arg == "kwargs":
        has_signature = True
        
    # 2. Config Wiring
    for node in ast.walk(main_func):
        if isinstance(node, ast.Assign):
            # Check engine = kwargs.get("engine")
            for t in node.targets:
                if isinstance(t, ast.Name) and t.id == 'engine':
                    if isinstance(node.value, ast.Call) and isinstance(node.value.func, ast.Attribute):
                        if node.value.func.attr == 'get' and isinstance(node.value.func.value, ast.Name) and node.value.func.value.id == 'kwargs':
                            has_engine_kwargs = True
            # Check cfg = get_cached_point_config...
            for t in node.targets:
                if isinstance(t, ast.Name) and t.id == 'cfg':
                    if isinstance(node.value, ast.Call) and getattr(node.value.func, 'id', '') == 'get_cached_point_config_with_engine_fallback':
                        has_cfg_fallback = True

    # 3. Hardcoded Priors
    visitor = LiteralVisitor()
    visitor.visit(main_func)
    hardcoded_literals = visitor.literals
    
    # 4. Numba Contiguity
    njit_called = False
    contiguity_failed = False
    for node in ast.walk(main_func):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            if node.func.id in njit_funcs:
                njit_called = True
                # verify all array-like args are wrapped in np.ascontiguousarray
                # (Static analysis heuristic: if any arg is a numpy array passed directly, it's a fail)
                # Actually, we check if the arguments to the njit function involve ascontiguousarray
                # For a strict check, we expect at least ONE arg to be wrapped if njit is used
                # Or better, check if the source of the arguments contains ascontiguousarray
                arg_sources = [ast.unparse(arg) if hasattr(ast, 'unparse') else "" for arg in node.args]
                has_wrapper = any("ascontiguousarray" in s for s in arg_sources)
                if len(node.args) > 0 and not has_wrapper:
                    contiguity_failed = True
                    
    if njit_called and contiguity_failed:
        has_contiguity = False
    elif not njit_called and len(njit_funcs) > 0:
        # If njit functions exist but aren't called in the main func, maybe called in helpers?
        pass

    # 5. Return Type
    ret_ann = ast.unparse(main_func.returns) if hasattr(ast, 'unparse') and main_func.returns else ""
    is_series = "Series" in ret_ann
    is_df = "DataFrame" in ret_ann
    
    if is_series or is_df:
        has_named_return = True # Base assumption from type hint
        
        # Look at all Returns to be strict
        for node in ast.walk(main_func):
            if isinstance(node, ast.Return) and node.value:
                if isinstance(node.value, ast.Call):
                    if getattr(node.value.func, 'attr', '') == 'Series':
                        has_name = any(k.arg == 'name' for k in node.value.keywords)
                        if not has_name:
                            has_named_return = False
                    elif getattr(node.value.func, 'attr', '') == 'DataFrame':
                        pass # DFs usually don't need 'name' arg in this context
                elif isinstance(node.value, ast.Name):
                    # returning a variable. We check if pd.Series was instantiated without name= anywhere
                    for n2 in ast.walk(main_func):
                        if isinstance(n2, ast.Call) and getattr(n2.func, 'attr', '') == 'Series':
                            has_name = any(k.arg == 'name' for k in n2.keywords)
                            if not has_name:
                                has_named_return = False

    # 6. Logging in except
    for node in ast.walk(main_func):
        if isinstance(node, ast.ExceptHandler):
            has_logger = False
            for n in ast.walk(node):
                if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute):
                    if n.func.attr in ['error', 'warning'] and getattr(n.func.value, 'id', '') in ['logger', '_logger']:
                        has_logger = True
            if has_logger:
                has_logger_in_except = True

    # 7. Engine Integration
    for node in ast.walk(main_func):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            if node.func.attr == 'apply_override' and getattr(node.func.value, 'id', '') == 'engine':
                # Check for raw_value and diagnostics
                kws = [k.arg for k in node.keywords]
                if 'raw_value' in kws and 'diagnostics' in kws:
                    has_apply_override_proper = True
                elif len(node.args) >= 2:
                    # passed as positional
                    has_apply_override_proper = True
                    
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
    if njit_called and not has_contiguity:
        issues.append("Missing Contiguity Wrapper")
        risk = "High"
    if not has_named_return:
        issues.append("Unnamed/Missing Return")
        if risk != "High": risk = "Medium"
    if not has_logger_in_except:
        # Only require it if there's a try/except
        has_try = any(isinstance(n, ast.Try) for n in ast.walk(main_func))
        if has_try:
            issues.append("No Logger in Except")
    if not has_apply_override_proper:
        issues.append("No/Bad apply_override")
        risk = "High"
        
    if not issues:
        issues.append("None")
        
    results[point_num] = {
        "Signature": "OK" if has_signature else "Fail",
        "ConfigWiring": "OK" if has_engine_kwargs and has_cfg_fallback else "Fail",
        "PriorsCount": len(hardcoded_literals),
        "PriorsList": list(set(hardcoded_literals)),
        "Contiguity": "OK" if has_contiguity else "Fail",
        "NamedReturn": "OK" if has_named_return else "Fail",
        "Logging": "OK" if has_logger_in_except or not any(isinstance(n, ast.Try) for n in ast.walk(main_func)) else "Fail",
        "EngineIntegr": "OK" if has_apply_override_proper else "Fail",
        "Risk": risk,
        "Issues": issues
    }

with open(r"F:\kronos_v1_alt\analysis_results_v3.json", "w") as f:
    json.dump(results, f, indent=2)

print(f"Analyzed {len(results)} files.")
