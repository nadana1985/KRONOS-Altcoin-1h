import argparse
import ast
import os
import shutil
import glob

class RefactoringVisitor(ast.NodeVisitor):
    def __init__(self, source, point_id):
        self.source = source
        self.point_id = point_id
        self.first_replacement = None # (node, new_text, description)

    def add_replacement(self, node, new_text, desc):
        if self.first_replacement is None:
            self.first_replacement = (node, new_text, desc)

    def visit_ExceptHandler(self, node):
        if node.type and getattr(node.type, 'id', '') == 'Exception':
            has_logger = False
            for stmt in node.body:
                if isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Call):
                    func = stmt.value.func
                    if isinstance(func, ast.Attribute) and func.attr in ('error', 'warning'):
                        if getattr(func.value, 'id', '') in ('logger', '_logger'):
                            has_logger = True
            if not has_logger and len(node.body) > 0:
                first_stmt = node.body[0]
                indent = " " * first_stmt.col_offset
                new_stmt = f"_logger.error(f\"[POINT_{self.point_id}] Override failed: {{e}}\")\n{indent}"
                orig_src = ast.get_source_segment(self.source, first_stmt)
                if orig_src:
                    self.add_replacement(first_stmt, new_stmt + orig_src, "Added missing logger in except block")
        self.generic_visit(node)

    def visit_Assign(self, node):
        if len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            var_name = node.targets[0].id
            if isinstance(node.value, ast.Constant) and isinstance(node.value.value, (int, float)):
                val = node.value.value
                if val not in (0, 1, 0.0, 1.0) and not var_name.startswith('_'):
                    new_src = f"kwargs.get('{var_name}', cfg.get('{var_name}', {val}))"
                    orig_src = ast.get_source_segment(self.source, node.value)
                    if orig_src and orig_src != new_src:
                        self.add_replacement(node.value, new_src, f"Wrapped hardcoded prior '{var_name}={val}' with cfg.get()")
        self.generic_visit(node)
        
    def visit_Call(self, node):
        # 1. Numba Contiguity Memory Alignment Barrier Injection
        if isinstance(node.func, ast.Name) and node.func.id.startswith('_compute_') and node.func.id.endswith('_kernel'):
            for arg in node.args:
                orig_src = ast.get_source_segment(self.source, arg)
                if orig_src and "ascontiguousarray" not in orig_src:
                    new_src = f"np.ascontiguousarray({orig_src}, dtype=np.float64)"
                    self.add_replacement(arg, new_src, f"Injected Numba Contiguity Barrier on {orig_src}")
                    
        # 2. engine.apply_override boundaries
        if isinstance(node.func, ast.Attribute) and node.func.attr == 'apply_override':
            for kw in node.keywords:
                if kw.arg == 'raw_value':
                    is_series = False
                    if isinstance(kw.value, ast.Call) and isinstance(kw.value.func, ast.Attribute) and kw.value.func.attr == 'Series':
                        is_series = True
                    if not is_series:
                        orig_src = ast.get_source_segment(self.source, kw.value)
                        if orig_src:
                            new_src = f"pd.Series({orig_src}, index=df.index, name=\"raw_value\")"
                            self.add_replacement(kw.value, new_src, "Converted raw_value to pd.Series")
                            
        # 3. Parameterize kwargs inside Call nodes
        for kw in node.keywords:
            if kw.arg in ('window', 'W', 'kappa', 'lambda_decay', 'alpha', 'max_degree', 'W_base', 'W_anchor'):
                if isinstance(kw.value, ast.Constant) and isinstance(kw.value.value, (int, float)):
                    val = kw.value.value
                    new_src = f"kwargs.get('{kw.arg}', cfg.get('{kw.arg}', {val}))"
                    orig_src = ast.get_source_segment(self.source, kw.value)
                    if orig_src and orig_src != new_src:
                        self.add_replacement(kw.value, new_src, f"Wrapped hardcoded kwarg '{kw.arg}={val}' with cfg.get()")
        self.generic_visit(node)
        
    def visit_If(self, node):
        try:
            test_src = ast.get_source_segment(self.source, node.test)
            if test_src and "np.isscalar(W_t)" in test_src and "len(np.asarray(W_t).shape)" in test_src:
                v5_code = (
                    "_W = np.asarray(W_t)\n"
                    "    w_arr = np.full(len(df), float(_W.item() if _W.ndim == 0 else _W[-1])) if _W.ndim == 0 or len(_W) == 1 else _W.astype(np.float64)"
                )
                self.add_replacement(node, v5_code, "Upgraded W_t upcaster to V5 canonical")
                return # Prevent visiting nested overlapping 'If' nodes
            elif test_src and "np.isscalar(epsilon_t)" in test_src and "len(np.asarray(epsilon_t).shape)" in test_src:
                v5_code = (
                    "_eps = np.asarray(epsilon_t)\n"
                    "    eps_arr = np.full(len(df), float(_eps.item() if _eps.ndim == 0 else _eps[-1])) if _eps.ndim == 0 or len(_eps) == 1 else _eps.astype(np.float64)"
                )
                self.add_replacement(node, v5_code, "Upgraded epsilon_t upcaster to V5 canonical")
                return
        except:
            pass
        self.generic_visit(node)
        
    def visit_Subscript(self, node):
        slice_val = None
        slice_node = node.slice
        if isinstance(slice_node, ast.Constant) and isinstance(slice_node.value, str):
            slice_val = slice_node.value
        elif isinstance(slice_node, ast.Index) and isinstance(slice_node.value, ast.Constant) and isinstance(slice_node.value.value, str):
            slice_val = slice_node.value.value
            slice_node = slice_node.value
            
        if slice_val:
            orig_src = ast.get_source_segment(self.source, slice_node)
            if orig_src:
                new_src = f"kwargs.get('{slice_val}_col', cfg.get('{slice_val}_col', '{slice_val}'))"
                self.add_replacement(slice_node, new_src, f"Parametrized hardcoded column string '{slice_val}'")
        self.generic_visit(node)
def get_char_offset(source, lineno, col_offset):
    lines = source.splitlines(keepends=True)
    offset = sum(len(line) for line in lines[:lineno - 1]) + col_offset
    return offset

def apply_single_replacement(source, node, new_text):
    if not hasattr(node, 'end_lineno') or not hasattr(node, 'end_col_offset'):
        return source
    start = get_char_offset(source, node.lineno, node.col_offset)
    end = get_char_offset(source, node.end_lineno, node.end_col_offset)
    return source[:start] + new_text + source[end:]

def refactor_file(filepath, dry_run=True):
    filename = os.path.basename(filepath)
    point_id = filename.split("_")[1].split(".")[0]
    
    with open(filepath, "r", encoding="utf-8") as f:
        original_source = f.read()
        
    current_source = original_source
    applied_descriptions = []
    
    # Multi-pass compilation loop
    while True:
        try:
            tree = ast.parse(current_source)
        except SyntaxError as e:
            if current_source == original_source:
                return {"filename": filename, "error": f"Syntax error before refactor: {e}", "applied": []}
            else:
                return {"filename": filename, "error": f"Syntax error introduced during loop: {e}", "applied": []}
            
        visitor = RefactoringVisitor(current_source, point_id)
        visitor.visit(tree)
        
        if visitor.first_replacement is None:
            break # No more changes found
            
        node, new_text, desc = visitor.first_replacement
        new_source = apply_single_replacement(current_source, node, new_text)
        
        if new_source == current_source:
            break # Replacement failed or resulted in identical string
            
        current_source = new_source
        applied_descriptions.append(desc)
        
    if current_source == original_source:
        return {"filename": filename, "error": None, "applied": []}
        
    try:
        compile(current_source, filename, 'exec')
    except SyntaxError as e:
        return {"filename": filename, "error": f"Syntax error introduced: {e}", "applied": []}
        
    if not dry_run:
        bak_path = filepath + ".bak"
        shutil.copy2(filepath, bak_path)
        with open(filepath, "w", encoding="utf-8") as f:
            f.write(current_source)
            
    return {"filename": filename, "error": None, "applied": applied_descriptions}

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="V5 Compliance Refactoring Utility")
    parser.add_argument("--execute", action="store_true", help="Apply changes and save backups (default is Dry-Run)")
    parser.add_argument("--dir", default=r"F:\kronos_v1_alt\kronos\quant_spec\overrides", help="Target directory")
    args = parser.parse_args()

    dry_run = not args.execute
    target_dir = args.dir
    files = sorted(glob.glob(os.path.join(target_dir, "point_*.py")))
    
    success_count = 0
    all_file_reports = []
    
    print(f"Starting V5 Compliance AST Refactor... Mode: {'DRY RUN' if dry_run else 'EXECUTE'}")
    for f in files:
        report = refactor_file(f, dry_run=dry_run)
        all_file_reports.append(report)
        if report["applied"] and not report["error"]:
            success_count += 1
            print(f"[{report['filename']}] {'(DRY RUN) Would verify and apply' if dry_run else 'Successfully verified and applied'} {len(report['applied'])} fixes.")
        elif report["error"]:
            print(f"[{report['filename']}] FAILED: {report['error']}")
            
    # Markdown Dump
    md_lines = ["# V5 Sovereign Compliance Refactoring Report (High/Medium Risk Focus)\n"]
    md_lines.append(f"**Total Files Processed**: {len(files)} | **Success**: {success_count}\n")
    
    high_risk_files = []
    medium_risk_files = []
    low_risk_files = []
    
    for f_rep in all_file_reports:
        if not f_rep['applied'] and not f_rep['error']:
            continue
            
        risk_level = "LOW"
        if any("raw_value" in desc for desc in f_rep['applied']):
            risk_level = "HIGH"
            high_risk_files.append(f_rep)
        elif any("logger" in desc for desc in f_rep['applied']):
            risk_level = "MEDIUM"
            medium_risk_files.append(f_rep)
        else:
            low_risk_files.append(f_rep)
            
    def print_category(title, category_files):
        if not category_files: return
        md_lines.append(f"## {title} ({len(category_files)} files)\n")
        for f_rep in category_files:
            md_lines.append(f"### {f_rep['filename']} {'(DRY RUN)' if dry_run else ''}")
            if f_rep['error']:
                md_lines.append(f"**FAILED**: {f_rep['error']}\n")
            else:
                md_lines.append("**Fixes Applied:**")
                for desc in set(f_rep['applied']):
                    md_lines.append(f"- {desc}")
                md_lines.append("\n---\n")

    print_category("🔴 HIGH RISK (engine.apply_override boundaries)", high_risk_files)
    print_category("🟡 MEDIUM RISK (Missing Exception Telemetry)", medium_risk_files)
    print_category("🟢 LOW RISK (Hardcoded Priors & Redundant Upcasters)", low_risk_files)
            
    report_path = r"C:\Users\USER\.gemini\antigravity\brain\a06a936e-5c3d-44c6-9f9a-37462830e2af\v5_refactor_report.md"
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("\n".join(md_lines))
        
    print(f"\nCompleted. Processed {success_count} files. Full categorized markdown report saved to {report_path}.")
