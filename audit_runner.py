import os
import re
import ast
import json
from pathlib import Path

overrides_dir = Path(r"f:\kronos_v1_alt\kronos\quant_spec\overrides")

# Regex to find float/integer literals in math expressions, e.g. lookbacks, quantiles, etc.
# Exclude typical safe constants like 0, 1, -1, 2, 0.0, 1.0, 2.0, 0.5, 1e-12, 1e-7, np.pi
# Let's write an AST inspector to be much more precise.

class OverrideAuditor(ast.NodeVisitor):
    def __init__(self, filename):
        self.filename = filename
        self.hardcode_violations = []
        self.uses_default_config = False
        self.defines_load_config = False
        self.defines_compute_override = False
        self.defaults_dict_name = None
        self.imports = []
        self.imported_utils = []
        self.func_signatures = {}

    def visit_Import(self, node):
        for alias in node.names:
            self.imports.append(alias.name)
        self.generic_visit(node)

    def visit_ImportFrom(self, node):
        if node.module:
            self.imports.append(node.module)
            if "utils" in node.module:
                for alias in node.names:
                    self.imported_utils.append(alias.name)
        self.generic_visit(node)

    def visit_Assign(self, node):
        # Check if assigns _DEFAULTS or _DEFAULT_CONFIG or _DEFAULT_POINT_XX_CONFIG
        for target in node.targets:
            if isinstance(target, ast.Name):
                name = target.id
                if "DEFAULT" in name or name == "_DEFAULTS":
                    self.uses_default_config = True
                    self.defaults_dict_name = name
        self.generic_visit(node)

    def visit_FunctionDef(self, node):
        # Record signature
        args = [arg.arg for arg in node.args.args]
        self.func_signatures[node.name] = args
        
        if node.name.startswith("_load_point_") or node.name == "_load_config":
            self.defines_load_config = True
        elif node.name.startswith("compute_point_") and node.name.endswith("_override"):
            self.defines_compute_override = True
            
        # Check for hardcoded numeric literals inside functions (excluding safe ones)
        # We only check inside functions because outside of functions (like in defaults dict) literals are expected/valid.
        for child in ast.walk(node):
            if isinstance(child, ast.Constant):
                val = child.value
                if isinstance(val, (int, float)) and not isinstance(val, bool):
                    # Filter out safe constants: 0, 1, -1, 2, 0.0, 1.0, -1.0, 2.0, 0.5, 1e-12, 1e-7, 1e-6, 1e-5
                    if val not in {0, 1, -1, 2, 0.0, 1.0, -1.0, 2.0, 0.5, 1e-12, 1e-7, 1e-6, 1e-5, 3, 4, 5, 10}:
                        # Ignore if it is a index lookups like -2, -3, etc. or if inside a subscript where it's indexing
                        # But to be safe, let's log line and value
                        self.hardcode_violations.append((node.name, child.lineno, val))
                        
        self.generic_visit(node)

def audit_all():
    results = {}
    for filepath in sorted(overrides_dir.glob("point_*.py")):
        point_name = filepath.stem
        with open(filepath, "r", encoding="utf-8") as f:
            code = f.read()
        
        try:
            tree = ast.parse(code)
            auditor = OverrideAuditor(filepath.name)
            auditor.visit(tree)
            
            # Simple check for engine call
            has_engine_override_call = "engine.apply_override" in code or "apply_override" in code
            
            # Check for numpy / pandas vectorized operations
            has_vectorized = ("pd.Series" in code or "np.ndarray" in code or "vectorized" in code.lower())
            
            results[point_name] = {
                "uses_defaults": auditor.uses_default_config,
                "defaults_name": auditor.defaults_dict_name,
                "defines_load_config": auditor.defines_load_config,
                "defines_compute_override": auditor.defines_compute_override,
                "hardcode_violations": auditor.hardcode_violations,
                "imported_utils": auditor.imported_utils,
                "signatures": auditor.func_signatures,
                "has_engine_call": has_engine_override_call,
                "has_vectorized": has_vectorized,
                "code_len": len(code.splitlines())
            }
        except Exception as e:
            results[point_name] = {"error": str(e)}
            
    # Write audit report to json for review
    with open("audit_summary.json", "w") as out:
        json.dump(results, out, indent=2)

if __name__ == "__main__":
    audit_all()
    print("Audit finished successfully.")
