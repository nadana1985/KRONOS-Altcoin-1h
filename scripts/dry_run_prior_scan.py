#!/usr/bin/env python3
"""
Dry-Run Scanner: Find all hardcoded numeric literals in compute_point_XX_override functions.
Produces a summary table and detailed before/after proposals.
"""
import re
import os
import json
from pathlib import Path
from collections import defaultdict

OVERRIDES_DIR = Path(__file__).parent.parent / "kronos" / "quant_spec" / "overrides"

# Patterns that are OK to leave as literals (structural, not priors)
# These are: array dtypes, empty returns, index positions, comparison operators, etc.
SKIP_PATTERNS = [
    r'dtype=',
    r'\.0\s*\]',           # array element like 0.0]
    r'range\(',
    r'max\(1,',
    r'max\(0,',
    r'len\(',
    r'int\(',
    r'float\(',
    r'\.empty',
    r'\.columns',
    r'\.values',
    r'np\.zeros\(',
    r'np\.ones\(',
    r'np\.full\(',
    r'np\.empty\(',
    r'np\.nan',
    r'np\.inf',
    r'np\.log\(',
    r'np\.abs\(',
    r'np\.clip\(',
    r'np\.where\(',
    r'np\.sqrt\(',
    r'np\.floor\(',
    r'np\.var\(',
    r'np\.std\(',
    r'np\.nanmean\(',
    r'np\.corrcoef\(',
    r'np\.sum\(',
    r'np\.exp\(',
    r'np\.array\(',
    r'np\.cumsum\(',
    r'np\.random',
    r'__main__',
    r'print\(',
    r'import ',
    r'from ',
    r'@numba',
    r'ffill',
    r'fillna',
    r'isna\(\)',
    r'reindex',
]

def is_meaningful_literal(line, number_str):
    """Determine if a number on a given line is a meaningful prior/constant that should be config'd."""
    # Skip if it's part of a dtype, array construction, etc.
    for pat in SKIP_PATTERNS:
        if re.search(pat, line):
            # Still might be meaningful if it's on a parameter assignment line
            if not re.search(r'(baseline|fallback|default|threshold|omega|alpha|beta|sigma|lambda|window|eps|scale|factor|quantile|weight|density|size|gap|phi|tau|gamma|kappa|horizon|noise|c|degree|levels|degree|trading_days|n_|max_|min_|_|k_|shrinkage|confidence|order|span|theta|sharpe|cost|fee|slippage|position|risk|portfolio|latency|rate|degree)', line):
                continue
    
    val = float(number_str)
    
    # Skip very common structural numbers
    if val in (0, 1, 2, -1, -2):
        # But keep if it's clearly a parameter
        if re.search(r'(=|clip|bound|scale|weight|factor|alpha|beta|omega|sigma|lambda|gamma|kappa|phi|threshold|tau|window|density|eps|size|gap|horizon|noise|c=|degree|levels|trading|n_|max_|min_|_k_|shrinkage|conf|order|span|theta|sharpe|cost|fee|slippage|position|risk|portfolio|latency|rate|percentile|quantile|fallback|baseline)', line):
            return True
        return False
    
    return True

def extract_literals_from_function(func_source, point_id):
    """Extract meaningful numeric literals from a function body."""
    literals = []
    lines = func_source.split('\n')
    
    for i, line in enumerate(lines):
        stripped = line.strip()
        # Skip comments, docstrings, empty lines
        if stripped.startswith('#') or stripped.startswith('"""') or stripped.startswith("'''") or not stripped:
            continue
        # Skip __main__ block entirely
        if '__main__' in line:
            break
            
        # Find all numeric literals (int and float)
        # Match: integers, floats, scientific notation
        nums = re.findall(r'(?<![a-zA-Z_])(-?\d+\.?\d*(?:[eE][+-]?\d+)?)', stripped)
        
        for num_str in nums:
            try:
                val = float(num_str)
            except ValueError:
                continue
            
            if is_meaningful_literal(stripped, num_str):
                literals.append({
                    'line_num': i + 1,
                    'line': stripped,
                    'value': num_str,
                    'float_val': val
                })
    
    return literals

def extract_function_body(content, point_id):
    """Extract the compute_point_XX_override function body."""
    pattern = rf'def compute_point_{point_id}_override\('
    match = re.search(pattern, content)
    if not match:
        return None
    
    start = match.start()
    # Find the function body (up to next def or end of file)
    rest = content[start:]
    
    # Find end of function (next top-level def or 'if __name__')
    end_patterns = [
        r'\nif __name__',
        r'\ndef [a-z]',
        r'\nclass ',
    ]
    
    end = len(rest)
    for pat in end_patterns:
        m = re.search(pat, rest[50:])  # skip the def line itself
        if m:
            candidate = 50 + m.start()
            if candidate < end:
                end = candidate
    
    return rest[:end]

def categorize_literal(line, value):
    """Suggest a config key name based on the context."""
    line_lower = line.lower()
    
    # Map common patterns to config key names
    key_mappings = [
        (r'0\.01|baseline.*0\.\d+|0\.01\b', 'fallback_vol'),
        (r'1e-6|1e-8|1e-12', 'small_epsilon'),
        (r'garch.*alpha|alpha_g.*0\.08|garch_alpha', 'garch_alpha'),
        (r'garch.*beta|beta_g.*0\.85|garch_beta', 'garch_beta'),
        (r'omega.*1e-6|garch_omega', 'garch_omega'),
        (r'0\.3.*clip|alpha.*clip', 'garch_alpha_clip'),
        (r'0\.99.*clip|beta.*clip', 'garch_beta_clip'),
        (r'252|trading_days', 'trading_days'),
        (r'288|base_lookback', 'base_lookback'),
        (r'0\.05.*dcc|dcc.*alpha|dcc_a', 'dcc_alpha'),
        (r'0\.90.*dcc|dcc.*beta|dcc_b', 'dcc_beta'),
        (r'0\.2.*clip.*dcc|dcc.*0\.2', 'dcc_alpha_clip'),
        (r'0\.5.*amihud|amihud.*lambda|lambda.*0\.5', 'amihud_lambda'),
        (r'0\.0005|spread.*proxy', 'spread_proxy'),
        (r'0\.01.*threshold|threshold.*0\.01', 'variance_threshold'),
        (r'5\.0.*min|min.*5\.0|bound.*5', 'window_min'),
        (r'200.*max|max.*200|bound.*200', 'window_max'),
        (r'0\.01.*bound|min_lambda', 'min_lambda'),
        (r'0\.99.*bound|max_lambda', 'max_lambda'),
        (r'50\.0.*scale_exp|scale.*50', 'scale_exp_max'),
        (r'1e-8.*volume|volume.*1e-8', 'min_volume'),
        (r'100\.0.*lambda|lambda.*100', 'lambda_max'),
        (r'0\.5.*baseline|fallback.*0\.5', 'fallback_value'),
        (r'n.*<.*5|n\s*<\s*\d+', 'min_data_threshold'),
        (r'0\.3.*exp.*bound|0\.3\b', 'exponential_bound'),
        (r'0\.99.*stationarity|stationarity', 'stationarity_bound'),
    ]
    
    for pattern, key_name in key_mappings:
        if re.search(pattern, line_lower):
            return key_name
    
    # Fallback: generate a generic name based on context
    if 'clip' in line_lower:
        return f'clip_bound_{abs(value):.4f}'
    if 'fallback' in line_lower or 'baseline' in line_lower:
        return f'fallback_{abs(value):.4f}'
    if 'window' in line_lower:
        return f'window_param_{abs(value):.0f}'
    
    return f'param_{abs(value):.4f}'

def scan_all_points():
    """Scan all point files and return structured results."""
    results = {}
    
    point_files = sorted(OVERRIDES_DIR.glob("point_*.py"))
    
    for fpath in point_files:
        point_name = fpath.stem  # e.g., "point_51"
        point_id = point_name.split("_")[1]  # e.g., "51"
        
        content = fpath.read_text(encoding='utf-8')
        
        # Skip if no compute function
        func_body = extract_function_body(content, point_id)
        if not func_body:
            continue
        
        literals = extract_literals_from_function(func_body, point_id)
        
        if literals:
            results[point_name] = {
                'file': fpath.name,
                'point_id': point_id,
                'count': len(literals),
                'literals': literals
            }
    
    return results

def print_summary(results):
    """Print dry-run summary table."""
    # Sort by count descending
    sorted_results = sorted(results.items(), key=lambda x: x[1]['count'], reverse=True)
    
    print("=" * 100)
    print("DRY-RUN: Hardcoded Prior Migration Summary")
    print("=" * 100)
    print(f"{'File':<20} {'Literals':<10} {'Sample Before -> After'}")
    print("-" * 100)
    
    total_literals = 0
    all_proposals = []
    
    for point_name, data in sorted_results:
        total_literals += data['count']
        samples = data['literals'][:3]  # top 3 samples
        sample_str = " | ".join([
            f"L{s['line_num']}: {s['value']} -> cfg['{categorize_literal(s['line'], s['float_val'])}']"
            for s in samples
        ])
        if len(data['literals']) > 3:
            sample_str += f" ... (+{data['count']-3} more)"
        print(f"{data['file']:<20} {data['count']:<10} {sample_str}")
        
        # Collect all proposals
        for lit in data['literals']:
            key_name = categorize_literal(lit['line'], lit['float_val'])
            all_proposals.append({
                'file': data['file'],
                'point_id': data['point_id'],
                'line_num': lit['line_num'],
                'original_value': lit['value'],
                'proposed_key': key_name,
                'original_line': lit['line']
            })
    
    print("-" * 100)
    print(f"{'TOTAL':<20} {total_literals:<10}")
    print("=" * 100)
    
    # Proposed config keys
    print("\n\nPROPOSED CONFIG KEYS FOR liquidity_tiers.yaml")
    print("=" * 100)
    
    keys_by_point = defaultdict(list)
    for p in all_proposals:
        keys_by_point[p['point_id']].append(p['proposed_key'])
    
    for point_id in sorted(keys_by_point.keys(), key=lambda x: int(x) if x.isdigit() else 999):
        unique_keys = sorted(set(keys_by_point[point_id]))
        print(f"\n  point_{point_id}:")
        for k in unique_keys:
            # Find an example value
            example = next(p for p in all_proposals if p['point_id'] == point_id and p['proposed_key'] == k)
            print(f"    {k}: {example['original_value']}  # from line {example['line_num']}")
    
    return all_proposals

if __name__ == "__main__":
    results = scan_all_points()
    proposals = print_summary(results)
    
    # Save detailed proposals to JSON
    output_path = OVERRIDES_DIR.parent.parent / "scripts" / "dry_run_proposals.json"
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(proposals, f, indent=2)
    print(f"\nDetailed proposals saved to: {output_path}")
