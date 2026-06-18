#!/usr/bin/env python3
"""
KRONOS V5 Sovereign Signature Fixer - SAFE MODE
================================================

SAFETY FEATURES (all enforced):
  1. Dry-run mode by default - NO files changed until DRY_RUN = False.
  2. Precise regex targeting ONLY the function definition line(s) - no global replace.
  3. .bak backup created before every edit.
  4. Skips files already compliant with the canonical V5 signature.
  5. Line-by-line signature validation (pattern-matched, not blind replace).
  6. Detailed logging with full summary report.
  7. Idempotent - safe to run multiple times, no double-modification.

Usage:
    python scripts/v5_fix_signatures_safe.py [<overrides_dir>]

    Optional argument: path to overrides directory (overrides auto-detection).
    Env var KRONOS_OVERRIDES_DIR also works.
    Default: auto-detected from script location.

Canonical V5 Signature:
    def compute_point_XX_override(
        df: pd.DataFrame,
        W_t: np.ndarray,
        epsilon_t: np.ndarray,
        symbol: str = '',
        **kwargs: Any
    ) -> pd.Series:
"""

import re
import os
import sys
import shutil
import glob
from datetime import datetime
from typing import List, Dict, Tuple, Optional

# ===== CONFIGURATION =====

# SAFE DEFAULT - set to False only after reviewing dry-run output
DRY_RUN: bool = True

# Path to the overrides directory
# Priority: 1) CLI arg, 2) env var KRONOS_OVERRIDES_DIR, 3) auto-detect from script location
_DEFAULT_OVERRIDES_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "kronos", "quant_spec", "overrides"
)

if len(sys.argv) > 1:
    OVERRIDES_DIR = sys.argv[1]
elif os.environ.get("KRONOS_OVERRIDES_DIR"):
    OVERRIDES_DIR = os.environ["KRONOS_OVERRIDES_DIR"]
else:
    OVERRIDES_DIR = _DEFAULT_OVERRIDES_DIR

# ===== CANONICAL SIGNATURE =====

CANONICAL_SIG_TEMPLATE = (
    'def compute_point_{num}_override(\n'
    '    df: pd.DataFrame,\n'
    '    W_t: np.ndarray,\n'
    '    epsilon_t: np.ndarray,\n'
    '    symbol: str = \'\',\n'
    '    **kwargs: Any\n'
    ') -> pd.Series:'
)

# ===== REGEX PATTERNS =====

# Detect if a signature is ALREADY compliant (has all 4 canonical params)
# Uses lookaheads so order doesn't matter.
COMPLIANT_RE = re.compile(
    r'def\s+compute_point_\d+_override\s*\('
    r'(?=.*\bdf\s*:\s*pd\.DataFrame\b)'
    r'(?=.*\bW_t\s*:\s*np\.ndarray\b)'
    r'(?=.*\bepsilon_t\s*:\s*np\.ndarray\b)'
    r'(?=.*\bsymbol\s*:\s*str\b)'
    r'(?=.*\*\*kwargs\s*:\s*Any\b)',
    re.DOTALL
)

# Detect a bare signature: just `def compute_point_XX_override():` with empty parens
BARE_SIG_RE = re.compile(
    r'def\s+compute_point_(\d+)_override\s*\(\s*\)\s*:',
    re.DOTALL
)

# Detect whether a function exists at all
HAS_FUNC_RE = re.compile(
    r'def\s+compute_point_(\d+)_override\s*\('
)

# Detect V5-like signatures (has df, W_t, epsilon_t keywords)
V5_ALMOST_RE = re.compile(
    r'def\s+compute_point_\d+_override\s*\('
    r'(?=.*\bdf\b)'
    r'(?=.*\bW_t\b)'
    r'(?=.*\bepsilon_t\b)',
    re.DOTALL
)

# Extract the ENTIRE function definition header - from `def` through
# the closing `):` or `) -> ReturnType:`.
# Note: [\w.]+ allows dotted return types like pd.Series, pd.DataFrame.
FUNC_DEF_FULL_RE = re.compile(
    r'def\s+compute_point_\d+_override\s*\(.*?\)\s*(?:->\s*[\w.]+(?:\[.*?\])?\s*)?:',
    re.DOTALL
)

# ===== CLASSIFICATION =====

class SigCategory:
    COMPLIANT = "COMPLIANT"          # Already canonical - skip
    BARE = "BARE"                    # No typed params - auto-fix safe
    V5_ALMOST = "V5_ALMOST"          # Has V5 params but minor issues - auto-fix safe
    V5_EXTRA = "V5_EXTRA"            # Has V5 params plus extras - manual review
    CUSTOM = "CUSTOM"                # Completely different params - manual review
    NOT_FOUND = "NOT_FOUND"          # No compute_point_XX_override found


def classify_signature(filepath: str) -> Tuple[str, str, str]:
    """
    Read a point file, extract the function definition, and classify its
    signature category.

    Returns:
        Tuple of (file_basename, category, current_sig_text)
    """
    basename = os.path.basename(filepath)

    with open(filepath, 'r', encoding='utf-8', errors='replace') as f:
        content = f.read()

    # Check if the function exists
    has_func = HAS_FUNC_RE.search(content)
    if not has_func:
        return (basename, SigCategory.NOT_FOUND, "")

    # Extract the full function definition header
    sig_match = FUNC_DEF_FULL_RE.search(content)
    if not sig_match:
        return (basename, SigCategory.NOT_FOUND, "")

    sig_text = sig_match.group(0)

    # 1. Already compliant?
    if COMPLIANT_RE.search(sig_text):
        return (basename, SigCategory.COMPLIANT, sig_text)

    # 2. Bare signature? (empty parens)
    if BARE_SIG_RE.search(sig_text):
        return (basename, SigCategory.BARE, sig_text)

    # 3. Has V5 params (df, W_t, epsilon_t) somewhere?
    if V5_ALMOST_RE.search(sig_text):
        # Check if params have actual type annotations (vs bare untyped names)
        start = sig_text.index('(')
        end = sig_text.rindex(')')
        params_region = sig_text[start:end]
        has_type_hints = bool(re.search(r'\w+\s*\:\s*\w+', params_region))

        # If it has **kwargs too, it's compliant
        if '**kwargs' in sig_text and 'symbol' in sig_text:
            return (basename, SigCategory.COMPLIANT, sig_text)
        elif not has_type_hints:
            # Has df/W_t/epsilon_t keywords but no type hints -> treat as BARE
            return (basename, SigCategory.BARE, sig_text)
        elif '**kwargs' not in sig_text:
            # Has proper types but missing **kwargs -> V5_EXTRA (review needed)
            return (basename, SigCategory.V5_EXTRA, sig_text)
        else:
            return (basename, SigCategory.V5_ALMOST, sig_text)

    # 4. Custom or bare fallback: check if there are typed params in parens
    if '(' in sig_text and ')' in sig_text:
        start = sig_text.index('(')
        end = sig_text.rindex(')')
        params_region = sig_text[start:end]
        has_types = ':' in params_region
        has_any_params = bool(params_region.strip())
        if has_types and has_any_params:
            return (basename, SigCategory.CUSTOM, sig_text)
        else:
            return (basename, SigCategory.BARE, sig_text)

    return (basename, SigCategory.CUSTOM, sig_text)


def extract_point_num(sig_text: str) -> Optional[str]:
    """Extract the point number from a function definition string."""
    m = re.search(r'compute_point_(\d+)_override', sig_text)
    return m.group(1) if m else None


# ===== FIXING LOGIC =====

def apply_fix(filepath: str, sig_text: str) -> Tuple[bool, str]:
    """
    Apply the canonical signature fix to a file.
    Creates a .bak backup before modifying.

    Returns:
        Tuple of (success, message)
    """
    basename = os.path.basename(filepath)
    num = extract_point_num(sig_text)
    if not num:
        return (False, "Cannot extract point number from signature")

    canonical_sig = CANONICAL_SIG_TEMPLATE.format(num=num)

    with open(filepath, 'r', encoding='utf-8', errors='replace') as f:
        content = f.read()

    # Verify the old sig text is present
    if sig_text not in content:
        return (False, "Signature text not found in file - may have changed since classification")

    # Idempotency check: if already compliant, skip
    if COMPLIANT_RE.search(content):
        return (False, "File is already compliant - skipping (idempotent guard)")

    # Create backup
    backup_path = filepath + '.bak'
    try:
        shutil.copy2(filepath, backup_path)
    except IOError as e:
        return (False, f"Failed to create backup: {e}")

    # Perform the replacement - only the FIRST occurrence of the func def
    new_content = content.replace(sig_text, canonical_sig, 1)

    # Verify the replacement was meaningful
    if new_content == content:
        return (False, "Replacement produced no change - aborting")
    if canonical_sig not in new_content:
        return (False, "Canonical signature not found in new content - replacement may have failed")

    # Write the new content
    try:
        with open(filepath, 'w', encoding='utf-8') as f:
            f.write(new_content)
    except IOError as e:
        return (False, f"Failed to write file: {e}")

    return (True, f"Replaced with canonical signature (backup: {backup_path})")


# ===== MAIN =====

def main():
    print('=' * 72)
    print('  KRONOS V5 - Sovereign Signature Fixer (SAFE MODE)')
    print('=' * 72)
    print()
    print(f'  Directory: {OVERRIDES_DIR}')
    print(f'  Dry-run:   {"YES (no files will be changed)" if DRY_RUN else "NO (files WILL be modified)"}')
    print(f'  Timestamp: {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}')
    print()

    # Validate directory
    if not os.path.isdir(OVERRIDES_DIR):
        print(f'  ERROR: Directory not found: {OVERRIDES_DIR}')
        print('  Update OVERRIDES_DIR in the script or verify the path.')
        sys.exit(1)

    # Gather all point files
    pattern = os.path.join(OVERRIDES_DIR, "point_*.py")
    filepaths = sorted(glob.glob(pattern))
    print(f'  Found {len(filepaths)} point files to scan.')
    print()

    # ---- Phase 1: Classification ----
    print('-' * 72)
    print('  PHASE 1: CLASSIFICATION')
    print('-' * 72)

    results: List[Dict] = []
    for fp in filepaths:
        basename, category, sig_text = classify_signature(fp)
        results.append({
            "filepath": fp,
            "basename": basename,
            "category": category,
            "sig_text": sig_text,
        })

        cat_display = {
            SigCategory.COMPLIANT: "  [ OK] COMPLIANT",
            SigCategory.BARE: "  [..] BARE      ",
            SigCategory.V5_ALMOST: "  [..] V5-ALMOST",
            SigCategory.V5_EXTRA: "  [!]  V5-EXTRA",
            SigCategory.CUSTOM: "  [!!] CUSTOM   ",
            SigCategory.NOT_FOUND: "  [--] NOT-FOUND",
        }.get(category, f'  [?]  {category}')

        print(f'  {cat_display}  {basename}')

    # ---- Phase 2: Summary ----
    print()
    print('-' * 72)
    print('  PHASE 2: SUMMARY')
    print('-' * 72)

    counts: Dict[str, int] = {}
    for r in results:
        counts[r["category"]] = counts.get(r["category"], 0) + 1

    compliant = counts.get(SigCategory.COMPLIANT, 0)
    bare = counts.get(SigCategory.BARE, 0)
    v5_almost = counts.get(SigCategory.V5_ALMOST, 0)
    v5_extra = counts.get(SigCategory.V5_EXTRA, 0)
    custom = counts.get(SigCategory.CUSTOM, 0)
    not_found = counts.get(SigCategory.NOT_FOUND, 0)

    print()
    print(f'  Total files scanned:     {len(filepaths)}')
    print(f'  Already compliant:       {compliant}')
    print(f'  Bare (safe auto-fix):    {bare}')
    print(f'  V5-almost (auto-fix):    {v5_almost}')
    print(f'  V5-extra (review):       {v5_extra}')
    print(f'  Custom (review):         {custom}')
    print(f'  No function found:       {not_found}')

    # Files needing manual review
    review_files = [r for r in results if r["category"] in (SigCategory.V5_EXTRA, SigCategory.CUSTOM)]
    if review_files:
        print()
        print(f'  NOTE: {len(review_files)} file(s) need MANUAL REVIEW:')
        for r in review_files:
            sig_short = r["sig_text"][:120].replace('\n', '\\n')
            print(f'       - {r["basename"]}: {sig_short}...')

    # ---- Phase 3: Fix ----
    fixable = [r for r in results if r["category"] in (SigCategory.BARE, SigCategory.V5_ALMOST)]

    if not fixable:
        print()
        print('  No files need automatic signature fixing.')
    else:
        print()
        print('-' * 72)
        if DRY_RUN:
            print('  PHASE 3: FIXING (DRY-RUN - no files changed)')
        else:
            print('  PHASE 3: APPLYING FIXES')
        print('-' * 72)

        fixed = 0
        skipped = 0
        errors = 0

        for r in fixable:
            basename = r["basename"]
            sig_text = r["sig_text"]

            if DRY_RUN:
                num = extract_point_num(sig_text) or "??"
                print()
                print(f'  [DRY-RUN] Would fix: {basename}')
                sig_first_line = sig_text.split('\n')[0].strip()
                print(f'    OLD: {sig_first_line}')
                print(f'    NEW: def compute_point_{num}_override(...) [canonical]')
                fixed += 1
                continue

            # REAL MODE
            success, message = apply_fix(r["filepath"], sig_text)
            if success:
                print(f'  [ OK] FIXED: {basename} - {message}')
                fixed += 1
            else:
                print(f'  [ERR] ERROR: {basename} - {message}')
                errors += 1

        # Summary for fix phase
        if DRY_RUN:
            print()
            print(f'  DRY-RUN COMPLETE: {fixed} file(s) would be fixed.')
            print(f'  Set DRY_RUN = False at line 35 to apply.')
        else:
            print()
            print(f'  FIXES APPLIED: {fixed} file(s) updated.')
            if errors:
                print(f'  ERRORS:        {errors} file(s) had issues.')
            if skipped:
                print(f'  SKIPPED:       {skipped} file(s) were already compliant.')

    # ---- Final Report ----
    print()
    print('=' * 72)
    print('  FINAL REPORT')
    print('=' * 72)
    print()
    print(f'  Directory:    {OVERRIDES_DIR}')
    print(f'  Dry-run:      {"Yes" if DRY_RUN else "No"}')
    print(f'  Scanned:      {len(filepaths)} files')
    print(f'  Compliant:    {compliant}')
    print(f'  Auto-fixed:   {len(fixable)} file(s)')
    print(f'  Manual:       {len(review_files)} file(s) need human review')
    print(f'  Not found:    {not_found}')
    if DRY_RUN and fixable:
        print(f'  Action:       Set DRY_RUN = False and re-run to apply')
    print(f'  Timestamp:    {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}')
    print()

    if review_files:
        print('  FILES REQUIRING MANUAL REVIEW:')
        print('  ' + '-' * 60)
        for r in review_files:
            print(f'  - {r["basename"]}')
        print()

    if DRY_RUN and fixable:
        print('  >>> To apply changes, set DRY_RUN = False and re-run.')
    print('=' * 72)


if __name__ == "__main__":
    main()
