import os
import ast
import re
from typing import List, Dict, Tuple, Set

class AuditVisitor(ast.NodeVisitor):
    def __init__(self, filename: str, point_idx: int):
        self.filename = filename
        self.point_idx = point_idx
        
        self.p1_violations: List[Tuple[int, str]] = []
        self.p2_violations: List[Tuple[int, str]] = []
        self.p3_violations: List[Tuple[int, str]] = []
        self.p4_violations: List[Tuple[int, str]] = []
        
        self.in_compute_func = False
        self.current_function = None

    def _is_call_to(self, node: ast.Call, target_names: List[str]) -> bool:
        func = node.func
        name = ""
        if isinstance(func, ast.Name):
            name = func.id
        elif isinstance(func, ast.Attribute):
            name = func.attr
            if isinstance(func.value, ast.Name):
                name = f"{func.value.id}.{func.attr}"
                
        for t in target_names:
            if t in name:
                return True
        return False

    def visit_Import(self, node: ast.Import):
        if 46 <= self.point_idx <= 100:
            for alias in node.names:
                base = alias.name.split('.')[0]
                if base in ['sklearn', 'scipy', 'statsmodels', 'scikit-learn']:
                    self.p2_violations.append((node.lineno, f"Dynamic dependency imported: {alias.name}"))
        self.generic_visit(node)

    def visit_ImportFrom(self, node: ast.ImportFrom):
        if 46 <= self.point_idx <= 100 and node.module:
            base = node.module.split('.')[0]
            if base in ['sklearn', 'scipy', 'statsmodels', 'scikit-learn']:
                self.p2_violations.append((node.lineno, f"Dynamic dependency imported: {node.module}"))
        self.generic_visit(node)

    def visit_FunctionDef(self, node: ast.FunctionDef):
        old_func = self.current_function
        old_in_compute = self.in_compute_func
        
        self.current_function = node.name
        if "compute_point_" in node.name and "_override" in node.name:
            self.in_compute_func = True

        # Check for Pillar 2 (Numba decorators)
        if 46 <= self.point_idx <= 100:
            for dec in node.decorator_list:
                is_njit = False
                cache_found = False
                
                if isinstance(dec, ast.Name) and dec.id == 'njit':
                    is_njit = True
                elif isinstance(dec, ast.Attribute) and dec.attr == 'njit':
                    is_njit = True
                elif isinstance(dec, ast.Call):
                    func = dec.func
                    if isinstance(func, ast.Name) and func.id == 'njit':
                        is_njit = True
                    elif isinstance(func, ast.Attribute) and func.attr == 'njit':
                        is_njit = True
                        
                    for kw in dec.keywords:
                        if kw.arg == 'cache':
                            if isinstance(kw.value, ast.Constant) and kw.value.value is True:
                                cache_found = True

                if is_njit and not cache_found:
                    self.p2_violations.append((node.lineno, f"Missing cache=True in Numba decorator for {node.name}"))

        self.generic_visit(node)
        
        self.current_function = old_func
        self.in_compute_func = old_in_compute

    def visit_Call(self, node: ast.Call):
        # Pillar 1: Config loaders
        if 1 <= self.point_idx <= 45:
            if self._is_call_to(node, ['_load_point_', 'json.load', 'yaml.safe_load', 'json.loads']):
                self.p1_violations.append((node.lineno, "Legacy config loader called in hot path"))

        # Pillar 3: Matrix inversion without stabilization
        if self._is_call_to(node, ['inv', 'linalg.inv', 'np.linalg.inv']):
            # We heuristically check if the argument contains 'eps' or 'epsilon' or if it's just a raw name.
            # A truly deep check would track dataflow, but we look for Add node in args or check the name.
            is_stabilized = False
            if node.args:
                arg0 = node.args[0]
                if isinstance(arg0, ast.BinOp) and isinstance(arg0.op, ast.Add):
                    is_stabilized = True
                elif isinstance(arg0, ast.Name):
                    # To be robust, if it's just a raw variable, we flag it as a potential risk unless we see 'ridge' or 'eps' in its name
                    if 'eps' in arg0.id.lower() or 'ridge' in arg0.id.lower() or 'stabil' in arg0.id.lower():
                        is_stabilized = True
            if not is_stabilized:
                self.p3_violations.append((node.lineno, "np.linalg.inv called without explicit Ridge/epsilon addition in argument"))

        self.generic_visit(node)

    def visit_Return(self, node: ast.Return):
        # Pillar 1: Scalar return in compute
        if 1 <= self.point_idx <= 45 and self.in_compute_func:
            if node.value and isinstance(node.value, ast.Constant):
                val = node.value.value
                if isinstance(val, (int, float)):
                    self.p1_violations.append((node.lineno, f"Primitive scalar {type(val).__name__} returned instead of pd.Series/DataFrame"))
        self.generic_visit(node)

    def visit_BinOp(self, node: ast.BinOp):
        # Pillar 3: Unstabilized Division
        if isinstance(node.op, ast.Div):
            right = node.right
            is_safe = False
            # check if right is a call to max or maximum
            if isinstance(right, ast.Call):
                func_name = ""
                if isinstance(right.func, ast.Name):
                    func_name = right.func.id
                elif isinstance(right.func, ast.Attribute):
                    func_name = right.func.attr
                if 'max' in func_name.lower():
                    is_safe = True
            elif isinstance(right, ast.Constant) and isinstance(right.value, (int, float)):
                 # dividing by a constant is generally safe if it's not 0
                 if right.value != 0:
                     is_safe = True
            
            if not is_safe:
                self.p3_violations.append((node.lineno, "Division denominator is not securely bounded by max/maximum wrapper"))
        self.generic_visit(node)

    def visit_Subscript(self, node: ast.Subscript):
        # Pillar 4: Causal Leakage (df subscript)
        # Look for df[...] accesses
        is_df_access = False
        if isinstance(node.value, ast.Name) and node.value.id == 'df':
            is_df_access = True
            
        if is_df_access:
            # We need to see if it's part of a .shift() or sliced carefully
            # Since AST visitor goes top-down, we actually want to look up, which is hard.
            # Instead, we just check if it's inside a .shift() by tracking context, or we can use ast.walk on parents if we added parent pointers.
            pass
            
        self.generic_visit(node)

# To properly do Pillar 4, it's easier to add parent pointers
def add_parent_pointers(node, parent=None):
    node.parent = parent
    for child in ast.iter_child_nodes(node):
        add_parent_pointers(child, node)

def check_lookahead(node):
    violations = []
    for child in ast.walk(node):
        if isinstance(child, ast.Subscript):
            if isinstance(child.value, ast.Name) and child.value.id == 'df':
                # Found df[...]
                # Check if parent is an Attribute access for 'shift'
                # or if it's converted to values and sliced
                
                # Walk up to find if there's a .shift()
                curr = child
                is_shifted = False
                is_sliced_history = False
                
                while hasattr(curr, 'parent') and curr.parent:
                    p = curr.parent
                    if isinstance(p, ast.Attribute) and p.attr == 'shift':
                        is_shifted = True
                        break
                    if isinstance(p, ast.Subscript):
                        # check if it's a historical slice like [:-1] or [t-lookback:t]
                        slc = p.slice
                        if isinstance(slc, ast.Slice):
                            if slc.upper is not None:
                                # if there's an upper bound, it might be t or -1
                                # heuristics:
                                if isinstance(slc.upper, ast.UnaryOp) and isinstance(slc.upper.op, ast.USub):
                                    is_sliced_history = True
                                elif isinstance(slc.upper, ast.Name) and slc.upper.id == 't':
                                    is_sliced_history = True
                        elif isinstance(slc, ast.Tuple) or isinstance(slc, ast.ExtSlice) if hasattr(ast, 'ExtSlice') else False:
                             # multidim slice, harder to check, skip for now or assume false
                             pass
                    curr = p
                    
                if not is_shifted and not is_sliced_history:
                    violations.append((child.lineno, "Contemporary unshifted dataframe access (Lookahead Bias Risk)"))
    return violations

def main():
    target_dir = r"f:\kronos_v1_alt\kronos\quant_spec\overrides"
    
    all_p1 = []
    all_p2 = []
    all_p3 = []
    all_p4 = []
    
    for i in range(1, 101):
        filename = f"point_{i:02d}.py"
        if i == 100:
            filename = "point_100.py"
            
        filepath = os.path.join(target_dir, filename)
        if not os.path.exists(filepath):
            continue
            
        try:
            with open(filepath, 'r', encoding='utf-8') as f:
                content = f.read()
            
            tree = ast.parse(content)
            add_parent_pointers(tree)
            
            visitor = AuditVisitor(filename, i)
            visitor.visit(tree)
            
            p4_viols = check_lookahead(tree)
            
            for line, msg in visitor.p1_violations:
                all_p1.append(f"{filename}:{line} - {msg}")
            for line, msg in visitor.p2_violations:
                all_p2.append(f"{filename}:{line} - {msg}")
            for line, msg in visitor.p3_violations:
                all_p3.append(f"{filename}:{line} - {msg}")
            for line, msg in p4_viols:
                all_p4.append(f"{filename}:{line} - {msg}")
                
        except SyntaxError as e:
            print(f"SyntaxError parsing {filename}: {e}")
        except Exception as e:
            print(f"Error processing {filename}: {e}")
            
    print("="*80)
    print("KRONOS V5 AST-BASED ARCHITECTURAL AUDIT REPORT")
    print("="*80)
    
    print("\n--- PILLAR 1: HEURISTIC CONFIGURATION & FORMAT RELAPSE (P01-P45) ---")
    if not all_p1:
        print("No Pillar 1 violations found.")
    for v in all_p1:
        print(v)
        
    print("\n--- PILLAR 2: FIRST-BAR LATENCY JITTER DEFECTS (P46-P100) ---")
    if not all_p2:
        print("No Pillar 2 violations found.")
    for v in all_p2:
        print(v)
        
    print("\n--- PILLAR 3: UNSTABILIZED DIVISION & SINGULAR MATRIX CRASH RISKS ---")
    if not all_p3:
        print("No Pillar 3 violations found.")
    for v in all_p3:
        print(v)
        
    print("\n--- PILLAR 4: CAUSAL LEAKAGE AND CONTEMPORANEOUS DF BOUNDARY ACCESS ---")
    if not all_p4:
        print("No Pillar 4 violations found.")
    for v in all_p4:
        print(v)

if __name__ == "__main__":
    main()
