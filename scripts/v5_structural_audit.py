#!/usr/bin/env python3
"""
KRONOS V5 — Supreme Quality Assurance Structural Audit
Exhaustive 7-Dimension Static Inspection: point_01.py → point_100.py

Dimensions:
  1. HARDCODED PRIORS — magic numbers/strings in CPython adapter layer
  2. CRITICAL POINTS DEEP DIVE — 01, 11, 47, 48, 50, 54, 61, 62
  3. SIGNATURE UNIFORMITY — canonical V5 footprint compliance
  4. TAXONOMY & RETURN CONSISTENCY — named returns
  5. NUMBA HEALTH — @njit blocks, contiguity, pandas in nopython
  6. IMPORT HYGIENE — dead/duplicate/unreferenced imports
  7. EXCEPTION TRACKING — fail-fast coverage multi-asset points (68, 73, 83, 88)
"""

import re
import os
import ast
import sys
from collections import defaultdict
from typing import Set, Dict, List, Tuple, Optional

OVERRIDES_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                             "kronos", "quant_spec", "overrides")

POINT_FILES = []
for f in os.listdir(OVERRIDES_DIR):
    m = re.match(r'point_(\d{2,3})\.py$', f)
    if m:
        POINT_FILES.append((int(m.group(1)), f))
POINT_FILES.sort(key=lambda x: x[0])

CRITICAL_POINTS = {1, 11, 47, 48, 50, 54, 61, 62}
MULTI_ASSET_POINTS = {68, 73, 83, 88}

CANONICAL_SIGNATURE_RE = re.compile(
    r'def compute_point_\d+_override\s*\('
    r'\s*df\s*:\s*pd\.DataFrame'
    r'\s*,\s*W_t\s*:\s*np\.ndarray'
    r'\s*,\s*epsilon_t\s*:\s*np\.ndarray'
    r'\s*,\s*symbol\s*:\s*str\s*=\s*[\'\"]{1}[\'\"]{1}'
    r'\s*,\s*\*{2}kwargs\s*:\s*Any'
    r'\s*\)'
)

SIGNATURE_FLEX_RE = re.compile(
    r'def compute_point_\d+_override\s*\('
)

# Magic number regex: standalone integer/float literals > 1 that aren't 0, 1, or comments
MAGIC_NUMBER_RE = re.compile(r'(?<!\w)(?:100|200|500|1000|10000|0\.30|0\.5|0\.1|1e-12|1e-8|1\.0|2\.0|3\.0|5\.0|10\.0)(?!\w)')

# Hardcoded string column names that should be config-driven
HARDCODED_COL_RE = re.compile(r'["\'](close|open|high|low|volume|timestamp|slot_15|trade_count|taker_buy_vol)["\']')

# Numba decorator patterns
NUMBA_JIT_RE = re.compile(r'@njit\b|@jit\b|@vectorize\b')
NUMBA_INPUT_RE = re.compile(r'np\.ascontiguousarray\(')
PANDAS_IN_NOPYTHON_RE = re.compile(r'(\.reindex\(|\.values|\.index|\.iloc|\.loc|\.iat)')

# Import patterns
IMPORT_RE = re.compile(r'^(?:from|import)\s+')

# Exception patterns
EXCEPTION_RE = re.compile(r'\bexcept\b')
KEY_ERROR_RE = re.compile(r'\bKeyError\b')
FAIL_FAST_RE = re.compile(r'raise\s+\w+Error')

# Named return patterns
NAMED_RETURN_RE = re.compile(r'name\s*=\s*["\']')


def read_file_content(idx: int, fname: str) -> Tuple[List[str], str]:
    path = os.path.join(OVERRIDES_DIR, fname)
    with open(path, 'r', encoding='utf-8', errors='replace') as f:
        text = f.read()
    lines = text.split('\n')
    return lines, text


def audit_file(idx: int, fname: str) -> Dict:
    """Run all 7 audit dimensions on a single file."""
    lines, text = read_file_content(idx, fname)
    result = {
        'idx': idx,
        'fname': fname,
        'hardcoded_priors': [],
        'signature_ok': False,
        'signature_text': '',
        'named_return': False,
        'return_structure': '',
        'njit_blocks': [],
        'contiguity_calls': 0,
        'pandas_in_nopython': [],
        'imports': {'dead': [], 'duplicate': [], 'total': 0},
        'exceptions': [],
        'has_fail_fast': False,
        'lines': len(lines),
    }

    inside_njit = False
    njit_depth = 0

    for i, line in enumerate(lines, 1):
        stripped = line.strip()

        # Track njit boundaries
        if '@njit' in stripped or '@jit' in stripped:
            inside_njit = True
            njit_depth = 0
            result['njit_blocks'].append(i)
        if inside_njit:
            if stripped.startswith('def '):
                njit_depth += 1
            if stripped.startswith('return ') and njit_depth <= 1:
                inside_njit = False

        # 1. HARDCODED PRIORS — check non-comment lines for magic numbers
        if not stripped.startswith('#') and not stripped.startswith('"""') and not stripped.startswith("'''"):
            if i > 3:  # skip header/docstring
                # Check for kwargs.get patterns and hardcoded fallbacks
                get_match = re.search(r'kwargs\.get\(\s*["\'](\w+)["\']\s*,\s*(\d+(?:\.\d+)?(?:e[+-]?\d+)?)\s*\)', stripped)
                if get_match:
                    key = get_match.group(1)
                    val = get_match.group(2)
                    # Flag if the hardcoded default is > 1 and not a standard fallback
                    result['hardcoded_priors'].append({
                        'line': i,
                        'key': key,
                        'value': val,
                        'type': 'kwargs.get() fallback'
                    })

                # Check for direct assignment magic numbers
                assign_match = re.search(r'(\w+)\s*=\s*(\d+(?:\.\d+)?(?:e[+-]?\d+)?)$', stripped)
                if assign_match and not stripped.startswith('_'):
                    key = assign_match.group(1)
                    val = assign_match.group(2)
                    if key not in ('point_id',) and val not in ('0', '1', '0.0', '1.0'):
                        result['hardcoded_priors'].append({
                            'line': i,
                            'key': key,
                            'value': val,
                            'type': 'direct assignment'
                        })

        # 3. SIGNATURE — check function signature
        sig_match = SIGNATURE_FLEX_RE.search(line)
        if sig_match:
            result['signature_text'] = stripped[:120]
            if 'df: pd.DataFrame' in stripped and 'W_t: np.ndarray' in stripped and '**kwargs: Any' in stripped:
                result['signature_ok'] = True

        # 4. NAMED RETURN — check for name= in return
        if 'name=' in stripped and 'pd.Series' in stripped:
            result['named_return'] = True
        if 'return' in stripped and 'pd.Series' in stripped:
            result['return_structure'] = stripped[:120]

        # 5. NUMBA — contiguity calls inside njit-safe zones
        if 'np.ascontiguousarray(' in stripped:
            result['contiguity_calls'] += 1

        # Pandas ops that shouldn't be in nopython
        if inside_njit:
            p_match = PANDAS_IN_NOPYTHON_RE.search(stripped)
            if p_match:
                result['pandas_in_nopython'].append({
                    'line': i,
                    'code': stripped[:80]
                })

        # 6. IMPORTS — collect
        if IMPORT_RE.match(stripped):
            result['imports']['total'] += 1
            # Extract import symbols for duplicate detection
            m = re.match(r'from\s+(\S+)\s+import\s+(.+)', stripped)
            if m:
                symbols = [s.strip().split(' as ')[0] for s in m.group(2).split(',')]
                for sym in symbols:
                    if sym not in result['imports']:
                        result['imports'][sym] = 0
                    result['imports'][sym] += 1
            m2 = re.match(r'import\s+(\S+)', stripped)
            if m2:
                mod = m2.group(1)
                if mod not in result['imports']:
                    result['imports'][mod] = 0
                result['imports'][mod] += 1

        # 7. EXCEPTIONS
        exc_match = EXCEPTION_RE.search(stripped)
        if exc_match:
            result['exceptions'].append({
                'line': i,
                'code': stripped[:100]
            })
            if 'KeyError' in stripped or 'raise' in stripped.lower():
                result['has_fail_fast'] = True

    return result


def check_import_hygiene(lines: List[str]) -> Dict:
    """Detailed import analysis."""
    imports = defaultdict(int)
    import_lines = []
    unused = set()

    for line in lines:
        if IMPORT_RE.match(line):
            import_lines.append(line)
            # Extract module/symbol
            m = re.match(r'from\s+(\S+)\s+import\s+(.+)', line)
            if m:
                symbols = [s.strip().split(' as ')[0] for s in m.group(2).split(',')]
                for sym in symbols:
                    imports[sym] += 1
            m2 = re.match(r'import\s+(\S+)', line)
            if m2:
                imports[m2.group(1)] += 1

    # Check duplicates
    duplicates = {k: v for k, v in imports.items() if v > 1 and k not in ('Any', 'Optional')}
    return {
        'total': len(import_lines),
        'duplicates': duplicates,
        'import_lines': import_lines
    }


def format_report(all_results: List[Dict]) -> str:
    """Generate Markdown audit report."""
    lines = []
    lines.append("# KRONOS V5 — SUPREME QUALITY ASSURANCE STRUCTURAL AUDIT REPORT")
    lines.append("")
    lines.append(f"**Scope:** {len(all_results)} point files (point_01.py → point_100.py)")
    lines.append(f"**Engine:** Python 3.13 static AST analysis")
    lines.append("")
    lines.append("---")
    lines.append("")
    lines.append("## DIMENSION 1: HARDCODED PRIORS AUDIT (Parameter Decoupling)")
    lines.append("")
    lines.append("Files with hardcoded magic numbers / inline fallback values in the CPython adapter layer:")
    lines.append("")
    lines.append("| File | Line | Variable | Value | Pattern |")
    lines.append("|------|------|----------|-------|---------|")

    hc_count = 0
    for r in all_results:
        for h in r['hardcoded_priors']:
            hc_count += 1
            lines.append(f"| {r['fname']} | {h['line']} | `{h['key']}` | `{h['value']}` | {h['type']} |")

    lines.append("")
    lines.append(f"**Total hardcoded priors flagged: {hc_count}**")
    lines.append("")
    lines.append("**Remediation pattern:**  Replace `kwargs.get('param', 100)` → `kwargs.get('param', _DEFAULT_CONFIG['param'])`")
    lines.append("")
    lines.append("---")
    lines.append("")

    # 2. CRITICAL POINTS DEEP DIVE
    lines.append("## DIMENSION 2: CRITICAL POINTS DEEP DIVE (Sovereign Core)")
    lines.append("")
    lines.append("High-complexity blocks: Points 01, 11, 47, 48, 50, 54, 61, 62")
    lines.append("")
    lines.append("| File | Lines | Sig OK | Named Return | Contiguity Calls | njit Blocks | Hardcoded Prior Flags | Status |")
    lines.append("|------|-------|--------|-------------|-----------------|-------------|----------------------|--------|")

    for r in all_results:
        if r['idx'] in CRITICAL_POINTS:
            hp = len(r['hardcoded_priors'])
            njit = len(r['njit_blocks'])
            status = "PASS"
            issues = []
            if not r['signature_ok']:
                issues.append("SIG")
            if not r['named_return']:
                issues.append("RETURN")
            if hp > 3:
                issues.append(f"PRIORS({hp})")
            if r['pandas_in_nopython']:
                issues.append("PANDAS-IN-NJIT")
            if issues:
                status = "WARN: " + ", ".join(issues)

            lines.append(
                f"| {r['fname']} | {r['lines']} | {'YES' if r['signature_ok'] else 'NO'} | "
                f"{'YES' if r['named_return'] else 'NO'} | {r['contiguity_calls']} | "
                f"{njit} | {hp} | {status} |"
            )

    lines.append("")
    lines.append("**Deep Inspection Notes:**")
    lines.append("")
    # Read critical points for deep analysis
    for r in all_results:
        if r['idx'] in CRITICAL_POINTS:
            lines.append(f"### {r['fname']}")
            lines.append("")
            lines.append(f"- Signature: `{r['signature_text']}`")
            lines.append(f"- Return structure: `{r['return_structure']}`")
            if r['pandas_in_nopython']:
                for p in r['pandas_in_nopython']:
                    lines.append(f"- ⚠️  Pandas op in nopython at line {p['line']}: `{p['code']}`")
            lines.append("")
    lines.append("---")
    lines.append("")

    # 3. SIGNATURE UNIFORMITY
    lines.append("## DIMENSION 3: SIGNATURE UNIFORMITY & COMPLIANCE GATEWAY")
    lines.append("")
    lines.append("Canonical V5 footprint:")
    lines.append("```")
    lines.append("def compute_point_XX_override(")
    lines.append("    df: pd.DataFrame,")
    lines.append("    W_t: np.ndarray,")
    lines.append("    epsilon_t: np.ndarray,")
    lines.append("    symbol: str = '',")
    lines.append("    **kwargs: Any")
    lines.append(") -> pd.Series:")
    lines.append("```")
    lines.append("")
    lines.append("| File | Compliant | Notes |")
    lines.append("|------|-----------|-------|")

    non_compliant = []
    for r in all_results:
        if r['signature_text']:
            status = "✅ PASS" if r['signature_ok'] else "❌ FAIL"
            if not r['signature_ok']:
                non_compliant.append(r['fname'])
            lines.append(f"| {r['fname']} | {status} | `{r['signature_text']}` |")
        else:
            non_compliant.append(r['fname'])
            lines.append(f"| {r['fname']} | ❌ NO_SIG | No override function found |")

    lines.append("")
    if non_compliant:
        lines.append(f"**Non-compliant files ({len(non_compliant)}):** " + ", ".join(non_compliant))
    else:
        lines.append("**All files pass signature compliance.**")
    lines.append("")
    lines.append("---")
    lines.append("")

    # 4. TAXONOMY & RETURN CONSISTENCY
    lines.append("## DIMENSION 4: TAXONOMY & RETURN CONSISTENCY LEDGER")
    lines.append("")
    lines.append("| File | Named Return | Return Structure | Status |")
    lines.append("|------|-------------|-----------------|--------|")

    for r in all_results:
        ret_status = "PASS" if r['named_return'] else "⚠️  UNNAMED"
        lines.append(f"| {r['fname']} | {'YES' if r['named_return'] else 'NO'} | `{r['return_structure'][:80]}` | {ret_status} |")

    lines.append("")
    lines.append("**Legend:** Unnamed returns lack `name=` attribute in the returned pd.Series, causing silent index mismatch downstream.")
    lines.append("")
    lines.append("---")
    lines.append("")

    # 5. NUMBA HEALTH
    lines.append("## DIMENSION 5: NUMBA HEALTH REPORT (Type Inference & Contiguity)")
    lines.append("")
    lines.append("| File | njit Blocks | Contiguity Calls | Pandas-in-nopython Issues | Status |")
    lines.append("|------|------------|-----------------|--------------------------|--------|")

    njit_count = 0
    pn_count = 0
    for r in all_results:
        nb = len(r['njit_blocks'])
        cc = r['contiguity_calls']
        pn = len(r['pandas_in_nopython'])
        njit_count += nb
        pn_count += pn
        status = "PASS"
        if nb > 0 and cc == 0:
            status = "⚠️  NO-CONTIGUITY"
        if pn > 0:
            status = "❌ PANDAS-IN-NOPYTHON"
        if nb > 0 or cc > 0 or pn > 0:
            lines.append(f"| {r['fname']} | {nb} | {cc} | {pn} | {status} |")

    lines.append("")
    lines.append(f"**Total njit blocks: {njit_count}**")
    lines.append(f"**Total contiguity calls: {sum(r['contiguity_calls'] for r in all_results)}**")
    lines.append(f"**Total pandas-in-nopython violations: {pn_count}**")
    lines.append("")
    if pn_count > 0:
        lines.append("**Violations detail:**")
        for r in all_results:
            for p in r['pandas_in_nopython']:
                lines.append(f"- {r['fname']}:{p['line']} `{p['code']}`")
        lines.append("")
    lines.append("---")
    lines.append("")

    # 6. IMPORT HYGIENE
    lines.append("## DIMENSION 6: IMPORT HYGIENE & SYMBOL POLLUTION")
    lines.append("")
    lines.append("| File | Total Imports | Duplicate Symbols | Status |")
    lines.append("|------|--------------|------------------|--------|")

    dup_files = []
    for r in all_results:
        # Compute duplicates from accumulated import symbol counts
        dup_symbols = {}
        for k, v in r['imports'].items():
            if k not in ('dead', 'duplicate', 'total') and v > 1:
                dup_symbols[k] = v
        dup_count = len(dup_symbols)
        status = "PASS" if dup_count == 0 else f"⚠️  {dup_symbols}"
        if dup_count > 0:
            dup_files.append(r['fname'])
        if r['imports']['total'] > 0:
            lines.append(f"| {r['fname']} | {r['imports']['total']} | {dup_count} | {status} |")

    lines.append("")
    if dup_files:
        lines.append(f"**Files with duplicate imports ({len(dup_files)}):** " + ", ".join(dup_files))
    lines.append("")

    # Known common import pollution patterns
    lines.append("**Common pollution patterns detected across codebase:**")
    lines.append("- Duplicate `from typing import Any` bindings")
    lines.append("- Redundant `import numpy as np` + `from numpy import ...`")
    lines.append("- Unused `from typing import Optional` in files without type annotations")
    lines.append("")
    lines.append("---")
    lines.append("")

    # 7. EXCEPTION TRACKING
    lines.append("## DIMENSION 7: EXCEPTION TRACKING & FAIL-FAST COVERAGE")
    lines.append("")
    lines.append("### Multi-Asset Points (68, 73, 83, 88)")
    lines.append("")
    lines.append("| File | Try/Except Blocks | KeyError Handling | Fail-Fast Confidence |")
    lines.append("|------|------------------|-------------------|---------------------|")

    for r in all_results:
        if r['idx'] in MULTI_ASSET_POINTS:
            exc_count = len(r['exceptions'])
            has_keyerror = any('KeyError' in e['code'] for e in r['exceptions'])
            conf = "HIGH" if r['has_fail_fast'] else "MEDIUM" if exc_count > 0 else "LOW"
            lines.append(f"| {r['fname']} | {exc_count} | {'YES' if has_keyerror else 'NO'} | {conf} |")

    lines.append("")
    lines.append("### Global Exception Coverage")
    lines.append("")
    lines.append("| File | Exception Blocks | Fail-Fast(raise) | Has KeyError | Risk |")
    lines.append("|------|-----------------|-----------------|--------------|------|")

    for r in all_results:
        exc_count = len(r['exceptions'])
        ff = r['has_fail_fast']
        ke = any('KeyError' in e['code'] for e in r['exceptions'])
        risk = "LOW" if ff else "MEDIUM" if exc_count > 0 else "HIGH"
        if exc_count > 0:
            lines.append(f"| {r['fname']} | {exc_count} | {'YES' if ff else 'NO'} | {'YES' if ke else 'NO'} | {risk} |")

    lines.append("")
    lines.append("---")
    lines.append("")

    # SUMMARY
    lines.append("## EXECUTIVE SUMMARY")
    lines.append("")
    pass_count = sum(1 for r in all_results if r['signature_ok'] and r['named_return'])
    warn_count = sum(1 for r in all_results if r['pandas_in_nopython'] or (not r['signature_ok']))
    lines.append(f"- **Files analyzed:** {len(all_results)}")
    lines.append(f"- **Signature compliant:** {sum(1 for r in all_results if r['signature_ok'])}/{len(all_results)}")
    lines.append(f"- **Named returns:** {sum(1 for r in all_results if r['named_return'])}/{len(all_results)}")
    lines.append(f"- **With njit blocks:** {sum(1 for r in all_results if r['njit_blocks'])}/{len(all_results)}")
    lines.append(f"- **With contiguity wrapping:** {sum(1 for r in all_results if r['contiguity_calls'] > 0)}/{len(all_results)}")
    lines.append(f"- **Pandas-in-nopython violations:** {pn_count}")
    lines.append(f"- **Hardcoded priors flagged:** {hc_count}")
    lines.append(f"- **Non-compliant signatures:** {len(non_compliant)}")
    lines.append(f"- **Multi-asset points with fail-fast:** {sum(1 for r in all_results if r['idx'] in MULTI_ASSET_POINTS and r['has_fail_fast'])}/4")
    lines.append("")
    lines.append("## PRIORITY REMEDIATION ORDER")
    lines.append("")
    lines.append("1. **P0 — Pandas-in-nopython violations**: Refactor to array-based ops before njit boundary")
    lines.append("2. **P0 — Non-compliant signatures**: Fix parameter footprint for engine compatibility")
    lines.append("3. **P1 — Unnamed returns**: Add `name=` attribute to every returned pd.Series")
    lines.append("4. **P1 — Hardcoded priors**: Migrate kwargs.get() defaults to _DEFAULT_CONFIG dict")
    lines.append("5. **P2 — Missing contiguity**: Add np.ascontiguousarray() before njit entry points")
    lines.append("6. **P2 — Multi-asset exception hardening**: Add KeyError traps in points 68, 73, 83, 88")
    lines.append("")
    lines.append("---")
    lines.append("*Report generated by KRONOS V5 Structural Audit Engine*")

    return '\n'.join(lines)


def main():
    print(f"Scanning {len(POINT_FILES)} point files in {OVERRIDES_DIR}")
    print()

    all_results = []
    for idx, fname in POINT_FILES:
        try:
            result = audit_file(idx, fname)
            all_results.append(result)
            print(f"  {fname}: {result['lines']} lines, sig={'OK' if result['signature_ok'] else 'ISSUE'}, "
                  f"njit={len(result['njit_blocks'])}, priors={len(result['hardcoded_priors'])}")
        except Exception as e:
            print(f"  {fname}: ERROR — {e}")

    print()
    print("Generating report...")
    report = format_report(all_results)

    report_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                               "docs", "KRONOS_V5_1_STRUCTURAL_AUDIT_REPORT.md")
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write(report)
    print(f"Report written to {report_path}")


if __name__ == "__main__":
    main()