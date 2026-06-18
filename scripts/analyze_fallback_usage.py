#!/usr/bin/env python3
"""
Analyze which FALLBACK_VARIABLES are actually referenced across point_01.py .. point_100.py.
Produces:
  1) A per-file, per-variable matrix (which files reference which vars)
  2) Summary statistics: total files referencing each var, total vars per file
  3) List of FALLBACK_VARIABLES that are ZERO-referenced across all 100 files
"""

import re
import os
import json
import sys
from collections import defaultdict

# === CONFIG ===
OVERRIDES_DIR = os.path.join(os.path.dirname(__file__), "..", "kronos", "quant_spec", "overrides")
POINT_PATTERN = re.compile(r"point_\d{2,3}\.py$")

# All FALLBACK_VARIABLES keys (exact set from the task)
FALLBACK_VARIABLES_KEYS = {
    "W", "W_base", "W_anchor", "W_short", "base_window",
    "n_components", "levels", "lookback", "window",
    "N_lookback", "N_min",
    "volume_col", "ofi_col", "timestamp_col", "target_col",
    "target_x_col", "target_y_col", "asset_a_col", "asset_b_col",
    "pred_col", "actual_col", "forward_return_col", "key_level_col",
    "target_feature_col", "raw_close_col", "col_x", "col_y",
    "quantile", "theta", "alpha_base", "lambda_base", "weight", "periods",
    "engine", "args",
    "fallback_period", "fallback_weight", "fallback_shift",
    "fallback_norm_range", "fallback_orthogonality",
    "fallback_weighted", "fallback_copula",
    "slot_15", "taker_buy_vol_col", "trade_count_col",
    "delta_shrinkage", "d", "kappa", "min_samples", "keep_bins", "eps_scale",
    "W_long", "lambda_t_series",
}

# Patterns to detect variable references
# We look for:
#   self.<var>
#   self.config["<var>"]
#   self.config['<var>']
#   "<var>" as a standalone string that looks like a key reference
#   '<var>' as a standalone string
# We also look for standalone usage like:   W = self.config.get(...)
# But we need to be careful to not match false positives like substring matches.

def build_regexes(keys):
    """Build compiled regexes to detect variable references."""
    # Sort keys longest-first to avoid substring matching issues (e.g. W vs W_base)
    sorted_keys = sorted(keys, key=len, reverse=True)
    
    # Pattern 1: self.varname (word boundary)
    self_dot_patterns = [re.compile(rf'self\.{re.escape(k)}\b') for k in sorted_keys]
    
    # Pattern 2: self.config["varname"] or self.config['varname']
    config_str_patterns = [re.compile(rf'self\.config\s*\[\s*["\']{re.escape(k)}["\']\s*\]') for k in sorted_keys]
    
    # Pattern 3: Standalone string literal that looks like a reference in dict context
    # e.g. config["W"], config.get("W"), ["W"], ("W"), but not just any "W" in comments
    dict_key_patterns = [re.compile(rf'\[\s*["\']{re.escape(k)}["\']\s*\]') for k in sorted_keys]
    dict_get_patterns = [re.compile(rf'\.get\s*\(\s*["\']{re.escape(k)}["\']') for k in sorted_keys]
    
    # Pattern 4: Standalone variable reference (word boundary, not part of a larger identifier)
    # e.g. W = ..., but not self.W or W_base
    # We need to be careful: only match if preceded by non-word char or start of string
    standalone_patterns = [re.compile(rf'(?<!\w){re.escape(k)}(?!\w)') for k in sorted_keys]
    
    return sorted_keys, self_dot_patterns, config_str_patterns, dict_key_patterns, dict_get_patterns, standalone_patterns

def check_file_for_vars(filepath, sorted_keys, patterns):
    """Check a single file for references to all FALLBACK_VARIABLES keys."""
    self_dot_pats, config_str_pats, dict_key_pats, dict_get_pats, standalone_pats = patterns
    
    with open(filepath, 'r', encoding='utf-8', errors='replace') as f:
        content = f.read()
    
    lines = content.split('\n')
    
    # Track which keys are found
    found = set()
    found_detail = defaultdict(list)
    
    for i, line in enumerate(lines, 1):
        stripped = line.strip()
        # Skip comments
        if stripped.startswith('#') or stripped.startswith('"""') or stripped.startswith("'''"):
            continue
        
        for idx, key in enumerate(sorted_keys):
            # Check each pattern
            if self_dot_pats[idx].search(line):
                if key not in found:
                    found_detail[key].append((i, "self.{}".format(key)))
                    found.add(key)
            if config_str_pats[idx].search(line):
                if key not in found:
                    found_detail[key].append((i, 'self.config["{}"]'.format(key)))
                    found.add(key)
            if dict_key_pats[idx].search(line):
                if key not in found:
                    found_detail[key].append((i, 'dict key "{}"'.format(key)))
                    found.add(key)
            if dict_get_pats[idx].search(line):
                if key not in found:
                    found_detail[key].append((i, '.get("{}")'.format(key)))
                    found.add(key)
            if standalone_pats[idx].search(line):
                # Filter out false positives:
                # - If it's inside a string comment that isn't code
                # - If it's part of a longer string like FALLBACK_VARIABLES dict definition
                # We check if the line has code-like structure
                if '=' in stripped or 'self' in stripped or 'config' in stripped or 'return' in stripped or 'if' in stripped or 'for' in stripped or 'import' not in stripped:
                    if key not in found:
                        found_detail[key].append((i, "standalone `{}`".format(key)))
                        found.add(key)
    
    return found, found_detail

def main():
    print("=" * 120)
    print("FALLBACK_VARIABLES USAGE ANALYSIS ACROSS point_01.py .. point_100.py")
    print("=" * 120)
    
    # Get all point files
    point_files = []
    for fname in os.listdir(OVERRIDES_DIR):
        if POINT_PATTERN.match(fname):
            point_files.append(fname)
    
    point_files.sort(key=lambda x: int(re.search(r'(\d+)', x).group(1)))
    
    print(f"\nFound {len(point_files)} point files in {OVERRIDES_DIR}\n")
    
    # Build patterns
    sorted_keys, sdp, csp, dkp, dgp, sp = build_regexes(FALLBACK_VARIABLES_KEYS)
    patterns = (sdp, csp, dkp, dgp, sp)
    
    # Process all files
    file_results = {}
    var_file_counts = defaultdict(set)
    
    for pf in point_files:
        filepath = os.path.join(OVERRIDES_DIR, pf)
        found, detail = check_file_for_vars(filepath, sorted_keys, patterns)
        file_results[pf] = (found, detail)
        for v in found:
            var_file_counts[v].add(pf)
    
    # ========== REPORT ==========
    
    # 1. Per-variable summary
    print("-" * 120)
    print("SECTION 1: PER-VARIABLE SUMMARY (file count referencing each variable)")
    print("-" * 120)
    
    var_summary = []
    zero_ref_vars = []
    for key in sorted_keys:
        count = len(var_file_counts.get(key, set()))
        var_summary.append((key, count))
        if count == 0:
            zero_ref_vars.append(key)
    
    # Sort by count descending
    var_summary.sort(key=lambda x: (-x[1], x[0]))
    
    print(f"\n{'Variable':<30} {'Files Referencing':>20}")
    print("-" * 50)
    for key, count in var_summary:
        print(f"{key:<30} {count:>20}")
    
    print("\n" + "=" * 120)
    print(f"ZERO-REFERENCE VARIABLES (in {len(zero_ref_vars)} of {len(sorted_keys)} total):")
    print("=" * 120)
    if zero_ref_vars:
        for v in zero_ref_vars:
            print(f"  - {v}")
    else:
        print("  (none - every FALLBACK_VARIABLE is referenced somewhere)")
    
    # 2. Per-file summary
    print("\n" + "=" * 120)
    print("SECTION 2: PER-FILE VARIABLE USAGE")
    print("=" * 120)
    
    total_unique_vars_used = set()
    for pf in point_files:
        found, _ = file_results[pf]
        total_unique_vars_used.update(found)
        var_list = sorted(found, key=lambda x: (sorted_keys.index(x) if x in sorted_keys else 999))
        print(f"\n  {pf}: {len(found)} variables referenced")
        if found:
            for v in var_list:
                print(f"    - {v}")
        else:
            print(f"    (no FALLBACK_VARIABLES referenced)")
    
    # 3. Overall stats
    print("\n" + "=" * 120)
    print("SECTION 3: OVERALL STATISTICS")
    print("=" * 120)
    print(f"\n  Total FALLBACK_VARIABLES keys:          {len(FALLBACK_VARIABLES_KEYS)}")
    print(f"  Total unique vars referenced anywhere:  {len(total_unique_vars_used)}")
    print(f"  Total zero-reference vars:              {len(zero_ref_vars)}")
    print(f"  Coverage:                               {len(total_unique_vars_used)}/{len(FALLBACK_VARIABLES_KEYS)} ({len(total_unique_vars_used)/len(FALLBACK_VARIABLES_KEYS)*100:.1f}%)")
    
    # 4. Detailed per-file, per-variable matrix (CSV-style)
    print("\n" + "=" * 120)
    print("SECTION 4: DETAILED MATRIX (file x variable)")
    print("=" * 120)
    print(f"\n{'File':<12}", end="")
    for key in sorted_keys:
        print(f" {key:<20}", end="")
    print()
    
    for pf in point_files:
        found, _ = file_results[pf]
        print(f"{pf:<12}", end="")
        for key in sorted_keys:
            if key in found:
                print(f" {'X':<20}", end="")
            else:
                print(f" {'':<20}", end="")
        print()
    
    # 5. Detailed findings (top 10 files with most references + their line numbers)
    print("\n" + "=" * 120)
    print("SECTION 5: DETAILED LINE-LEVEL FINDINGS (sample)")
    print("=" * 120)
    
    # Sort files by number of vars found (descending)
    file_var_counts = [(pf, len(file_results[pf][0])) for pf in point_files]
    file_var_counts.sort(key=lambda x: -x[1])
    
    sample_count = 0
    for pf, count in file_var_counts:
        if count >= 5 and sample_count < 15:
            _, detail = file_results[pf]
            print(f"\n  {pf} ({count} variables):")
            for v in sorted(detail.keys()):
                for line_num, ctx in detail[v]:
                    print(f"    line {line_num:>4}: {v} ({ctx})")
            sample_count += 1
    
    print("\n" + "=" * 120)
    print("ANALYSIS COMPLETE")
    print("=" * 120)


if __name__ == "__main__":
    main()