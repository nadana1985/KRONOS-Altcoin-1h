import os
import ast
import glob
import sys

def scan_for_static_baggage(base_dir):
    print("=" * 110)
    print(" KRONOS V5 ZERO-TRUST STATIC ANALYSIS & SOVEREIGN COMPLIANCE AUDIT ".center(110, "="))
    print("=" * 110)
    
    total_files = 0
    clean_files = 0
    
    for i in range(1, 101):
        point_id = f"{i:02d}"
        filepath = os.path.join(base_dir, f"point_{point_id}.py")
        
        if not os.path.exists(filepath):
            continue
            
        total_files += 1
        faults = []
        
        with open(filepath, 'r', encoding='utf-8') as f:
            source = f.read()
            
        try:
            tree = ast.parse(source)
        except SyntaxError as e:
            faults.append(f"[CRITICAL FAULT] Syntax Error during AST parsing: {e}")
            print(f"Point {point_id:2} | [FAULT] Parsing Error")
            continue
            
        # 1. HUNT FOR LEGACY DICTIONARY ASSIGNMENTS
        for node in tree.body:
            if isinstance(node, ast.Assign):
                for target in node.targets:
                    if isinstance(target, ast.Name):
                        name = target.id.upper()
                        if any(bad in name for bad in ['DEFAULT_CONFIG', 'CONFIG', 'DEFAULT_PARAMS', '_CFG']):
                            faults.append(f"[CRITICAL FAULT: STATIC CACHE RELAPSE DETECTED] Line {node.lineno}: Assignment to {target.id}")
                            
        # 2. IDENTIFY HARDCODED DEFAULT SCALARS IN WRAPPER BOUNDARIES
        wrapper_name = f"compute_point_{point_id}_override"
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef) and node.name == wrapper_name:
                # Check for cast presence (optional heuristic)
                has_w_cast = False
                has_eps_cast = False
                for stmt in ast.walk(node):
                    # Flag static scalar assignments like lookback = 24
                    if isinstance(stmt, ast.Assign):
                        for target in stmt.targets:
                            if isinstance(target, ast.Name):
                                tid = target.id.lower()
                                if any(sub in tid for sub in ['lookback', 'window', 'threshold', 'period']):
                                    if isinstance(stmt.value, ast.Constant) and isinstance(stmt.value.value, (int, float)):
                                        faults.append(f"[FAULT: HARDCODED SCALAR] Line {stmt.lineno}: {target.id} = {stmt.value.value}")
                                        
                    # Check for safe array casting
                    if isinstance(stmt, ast.Assign) and isinstance(stmt.value, ast.Call):
                        if isinstance(stmt.value.func, ast.Attribute) and stmt.value.func.attr == 'asarray':
                            for arg in stmt.value.args:
                                if isinstance(arg, ast.Name):
                                    if arg.id == 'W_t': has_w_cast = True
                                    if arg.id == 'epsilon_t': has_eps_cast = True
                                    
        # 3. SCAN FOR HARDCODED LITERALS INSIDE HOT-PATH KERNELS
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef):
                is_jit = False
                for dec in node.decorator_list:
                    if isinstance(dec, ast.Name) and dec.id in ['njit']: is_jit = True
                    elif isinstance(dec, ast.Attribute) and dec.attr in ['njit']: is_jit = True
                    elif isinstance(dec, ast.Call):
                        if isinstance(dec.func, ast.Name) and dec.func.id in ['njit']: is_jit = True
                        elif isinstance(dec.func, ast.Attribute) and dec.func.attr in ['njit']: is_jit = True
                        
                if is_jit:
                    # Search inside For loops
                    for stmt in ast.walk(node):
                        if isinstance(stmt, ast.For):
                            # Search for Subscript slices that use Constants
                            for subnode in ast.walk(stmt):
                                if isinstance(subnode, ast.Subscript) and isinstance(subnode.slice, ast.Slice):
                                    sl = subnode.slice
                                    # Check if lower or upper bound involves a hardcoded constant integer instead of dynamic
                                    # e.g. [t - 24 : t] -> lower is BinOp(left=Name(t), op=Sub, right=Constant(24))
                                    if isinstance(sl.lower, ast.BinOp) and isinstance(sl.lower.right, ast.Constant):
                                        if isinstance(sl.lower.right.value, int):
                                            faults.append(f"[FAULT: STATIC KERNEL SLICE] Line {subnode.lineno}: Static window size {sl.lower.right.value} used in trailing slice.")
        
        if not faults:
            clean_files += 1
            print(f"Point {point_id:2} | [100% PARAMETER-FREE SOVEREIGN SECURED]")
        else:
            print(f"Point {point_id:2} | [VULNERABILITY DETECTED] {len(faults)} Static Relics Found")
            for fault in faults:
                print(f"         -> {fault}")

    print("=" * 110)
    if clean_files == total_files and total_files > 0:
        print("KRONOS V5 SOVEREIGN SUITE SECURED: 100% PARAMETER-FREE ACROSS ALL MODULES.".center(110, " "))
    else:
        print(f"KRONOS V5 PIPELINE CONTAMINATED: {clean_files}/{total_files} MODULES FULLY SOVEREIGN.".center(110, " "))
    print("=" * 110)

if __name__ == '__main__':
    base_directory = r"F:\kronos_v1_alt\kronos\quant_spec\overrides"
    scan_for_static_baggage(base_directory)
