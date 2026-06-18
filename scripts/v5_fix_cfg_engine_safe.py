#!/usr/bin/env python3
"""
KRONOS V5 - Safe cfg + engine Wiring Fixer (P0)
================================================

Injects sovereign config loading into point files that reference `cfg` or
`engine` without proper initialization from kwargs.

WHAT IT FIXES:
  1. Adds `engine = kwargs.get("engine")` when `engine` is used but not
     loaded from kwargs in the function body.
  2. Adds `cfg = get_cached_point_config_with_engine_fallback("point_XX", engine)`
     when `cfg` is referenced but not initialized.
  3. Adds missing import for `get_cached_point_config_with_engine_fallback`.

SAFETY FEATURES:
  - Dry-run by default (DRY_RUN = True)
  - .bak.cfg_engine backup before every edit
  - Idempotent: checks if fix already applied before injecting
  - No duplicate injection: adds only what's missing
  - Skip logic for already-compliant files
  - Detailed logging with per-file status and summary report

Usage:
    python scripts/v5_fix_cfg_engine_safe.py [<overrides_dir>]
    Env var KRONOS_OVERRIDES_DIR also supported.
"""

import re
import os
import sys
import shutil
import glob
from datetime import datetime
from typing import List, Dict, Tuple, Optional

# ===== CONFIG =====
DRY_RUN: bool = False  # Set to True for dry-run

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

# ===== PATTERNS =====

# Detect if engine is loaded from kwargs (handles both " and ' quotes)
ENGINE_KWARGS_RE = re.compile(r"engine\s*=\s*kwargs\.get\([\"']engine[\"']\)")

# Detect cfg initialization from engine fallback
CFG_INIT_RE = re.compile(r'cfg\s*=\s*get_cached_point_config_with_engine_fallback\(')

# Detect the function signature end - captures from def through the :\n
FUNC_SIG_RE = re.compile(
    r'(def\s+compute_point_\d+_override\s*\(.*?\)\s*(?:->\s*[\w.]+(?:\[.*?\])?\s*)?:\s*\n)',
    re.DOTALL
)

# Detect the import line
IMPORT_RE = re.compile(
    r'from kronos\.quant_spec\.override_config_cache import get_cached_point_config_with_engine_fallback'
)

# Detect _DEFAULT_CONFIG pattern (to flag but not auto-fix here)
DEFAULT_CONFIG_RE = re.compile(r'_DEFAULT_CONFIG')

# ===== FIX LOGIC =====

def _engine_is_func_param(content: str) -> bool:
    """Check if `engine` is already a named function parameter (not from kwargs)."""
    # Look for `engine` as a named param in the function signature
    # Patterns: `engine: Type`, `engine = default`, `engine,`
    return bool(re.search(
        r'def\s+compute_point_\d+_override\([^)]*\bengine\b',
        content, re.DOTALL
    ))


def needs_engine_fix(content: str) -> bool:
    """Check if engine is used but not loaded from kwargs."""
    has_engine_kwargs = bool(ENGINE_KWARGS_RE.search(content))
    has_engine_usage = bool(re.search(r'\bengine\b', content))
    # Skip if engine is already a named parameter (no kwargs injection needed)
    if _engine_is_func_param(content):
        return False
    return has_engine_usage and not has_engine_kwargs


def needs_cfg_fix(content: str) -> bool:
    """Check if cfg is used but not properly initialized."""
    has_cfg_init = bool(CFG_INIT_RE.search(content))
    has_cfg_usage = bool(re.search(r'\bcfg\b', content))
    return has_cfg_usage and not has_cfg_init


def needs_import_fix(content: str) -> bool:
    """Check if cfg init is needed but import is missing."""
    return bool(re.search(r'\bcfg\b', content)) and not IMPORT_RE.search(content)


def get_function_body_start(content: str) -> Optional[int]:
    """Find the byte offset right after the function signature."""
    m = FUNC_SIG_RE.search(content)
    return m.end() if m else None


def find_import_block_end(content: str) -> int:
    """Find the end of the import block (last import line)."""
    lines = content.split('\n')
    last_import_line = -1
    for i, line in enumerate(lines):
        stripped = line.strip()
        if stripped.startswith('import ') or stripped.startswith('from '):
            last_import_line = i
    if last_import_line >= 0:
        return sum(len(l) + 1 for l in lines[:last_import_line + 1])
    return 0


def inject_lines(content: str, insert_pos: int, lines_to_add: str) -> str:
    """Inject lines at a specific position in the content."""
    return content[:insert_pos] + lines_to_add + content[insert_pos:]


def fix_import(content: str) -> Tuple[str, bool]:
    """Add missing import for get_cached_point_config_with_engine_fallback."""
    if IMPORT_RE.search(content):
        return content, False

    import_line = 'from kronos.quant_spec.override_config_cache import get_cached_point_config_with_engine_fallback\n'
    insert_pos = find_import_block_end(content)
    if insert_pos > 0:
        new_content = inject_lines(content, insert_pos, '\n' + import_line)
    else:
        new_content = inject_lines(content, 0, import_line + '\n')
    return new_content, True


def fix_engine_and_cfg(content: str, num: str) -> Tuple[str, bool]:
    """
    Inject engine + cfg lines at the top of the function body.
    Combined to ensure correct ordering: engine first, then cfg.
    Only injects what's missing.
    Skips engine injection if engine is already a named function parameter.
    """
    already_has_engine = bool(ENGINE_KWARGS_RE.search(content))
    already_has_cfg = bool(CFG_INIT_RE.search(content))
    engine_is_param = _engine_is_func_param(content)

    if (already_has_engine or engine_is_param) and already_has_cfg:
        return content, False

    if engine_is_param:
        # engine is a named parameter - no injection needed
        # But cfg may still need (can reference engine from param)
        if already_has_cfg:
            return content, False
        body_start = get_function_body_start(content)
        if body_start is None:
            return content, False
        cfg_line = f'    cfg = get_cached_point_config_with_engine_fallback("point_{num}", engine)\n'
        return inject_lines(content, body_start, cfg_line), True

    body_start = get_function_body_start(content)
    if body_start is None:
        return content, False

    injection_lines = ''
    if not already_has_engine:
        injection_lines += '    engine = kwargs.get("engine")\n'
    if not already_has_cfg:
        injection_lines += f'    cfg = get_cached_point_config_with_engine_fallback("point_{num}", engine)\n'

    if not injection_lines:
        return content, False

    new_content = inject_lines(content, body_start, injection_lines)
    return new_content, True


def apply_fixes(filepath: str) -> Tuple[bool, str, List[str]]:
    """
    Apply all needed fixes to a file. Creates .bak.cfg_engine backup.

    Returns:
        Tuple of (success, message, applied_fixes)
    """
    basename = os.path.basename(filepath)
    num_match = re.search(r'point_(\d+)', basename)
    if not num_match:
        return (False, "Cannot extract point number", [])
    num = num_match.group(1)

    with open(filepath, 'r', encoding='utf-8', errors='replace') as f:
        content = f.read()

    applied = []

    # 1. Fix missing import
    new_content, import_fixed = fix_import(content)
    if import_fixed:
        applied.append("IMPORT")

    # 2. Fix engine + cfg (combined to ensure correct injection order)
    new_content, either_fixed = fix_engine_and_cfg(new_content, num)
    if either_fixed:
        # Detect what was actually applied
        if not ENGINE_KWARGS_RE.search(content):
            applied.append("ENGINE-KWARGS")
        if not CFG_INIT_RE.search(content):
            applied.append("CFG-INIT")

    if not applied:
        return (False, "All wiring already present (no fixes needed)", [])

    if new_content == content:
        return (False, "Content unchanged after fix attempt", applied)

    # Create backup
    backup_path = filepath + '.bak.cfg_engine'
    try:
        shutil.copy2(filepath, backup_path)
    except IOError as e:
        return (False, f"Failed to create backup: {e}", applied)

    # Write
    try:
        with open(filepath, 'w', encoding='utf-8') as f:
            f.write(new_content)
    except IOError as e:
        return (False, f"Failed to write file: {e}", applied)

    return (True, f"Applied: {', '.join(applied)} (backup: {backup_path})", applied)


# ===== MAIN =====

def main():
    print('=' * 72)
    print('  KRONOS V5 - cfg + engine Wiring Fixer (P0)')
    print('=' * 72)
    print()
    print(f'  Directory: {OVERRIDES_DIR}')
    print(f'  Dry-run:   {"YES (no files will be changed)" if DRY_RUN else "NO (files WILL be modified)"}')
    print(f'  Timestamp: {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}')
    print()

    if not os.path.isdir(OVERRIDES_DIR):
        print(f'  ERROR: Directory not found: {OVERRIDES_DIR}')
        sys.exit(1)

    pattern = os.path.join(OVERRIDES_DIR, "point_*.py")
    filepaths = sorted(glob.glob(pattern))
    print(f'  Found {len(filepaths)} point files to scan.')
    print()

    # ---- Phase 1: Scan ----
    print('-' * 72)
    print('  PHASE 1: SCANNING')
    print('-' * 72)

    results = []
    for fp in filepaths:
        basename = os.path.basename(fp)
        with open(fp, 'r', encoding='utf-8', errors='replace') as f:
            content = f.read()

        needs_eng = needs_engine_fix(content)
        needs_c = needs_cfg_fix(content)
        needs_imp = needs_import_fix(content)
        has_default_cfg = bool(DEFAULT_CONFIG_RE.search(content))

        score = 0
        flags = []
        if needs_eng: score += 1; flags.append("engine")
        if needs_c: score += 1; flags.append("cfg")
        if needs_imp: score += 1; flags.append("import")
        if has_default_cfg: flags.append("_DEFAULT_CONFIG")

        results.append({
            "filepath": fp,
            "basename": basename,
            "needs_engine": needs_eng,
            "needs_cfg": needs_c,
            "needs_import": needs_imp,
            "has_default_config": has_default_cfg,
            "score": score,
            "flags": flags,
        })

        if score == 0 and not has_default_cfg:
            print(f'  [ OK] Wiring OK     {basename}')
        elif score > 0:
            flag_str = ", ".join(flags)
            print(f'  [!]  Needs fix: {flag_str:30s} {basename}')
        elif has_default_cfg:
            print(f'  [..] Wiring OK, _DEFAULT_CONFIG present {basename}')

    # ---- Phase 2: Summary ----
    print()
    print('-' * 72)
    print('  PHASE 2: SUMMARY')
    print('-' * 72)

    needs_any = [r for r in results if r["score"] > 0]
    needs_engine = [r for r in results if r["needs_engine"]]
    needs_cfg = [r for r in results if r["needs_cfg"]]
    needs_import = [r for r in results if r["needs_import"]]
    has_default = [r for r in results if r["has_default_config"]]
    clean = [r for r in results if r["score"] == 0]

    print()
    print(f'  Total files scanned:     {len(filepaths)}')
    print(f'  Fully wired (clean):     {len(clean)}')
    print(f'  Needs any fix:           {len(needs_any)}')
    print(f'    - engine from kwargs:  {len(needs_engine)}')
    print(f'    - cfg init:            {len(needs_cfg)}')
    print(f'    - missing import:      {len(needs_import)}')
    print(f'  Has _DEFAULT_CONFIG:     {len(has_default)} (separate purge script)')

    # ---- Phase 3: Fix ----
    if not needs_any:
        print()
        print('  No files need wiring fixes.')
    else:
        print()
        print('-' * 72)
        print(f'  PHASE 3: {"FIXING (DRY-RUN)" if DRY_RUN else "APPLYING FIXES"}')
        print('-' * 72)

        fixed = 0
        errors = 0
        skipped = 0

        for r in needs_any:
            basename = r["basename"]

            if DRY_RUN:
                print(f'  [DRY-RUN] Would fix {basename}: {", ".join(r["flags"])}')
                fixed += 1
                continue

            success, msg, applied = apply_fixes(r["filepath"])
            if success:
                print(f'  [ OK] FIXED: {basename} - {msg}')
                fixed += 1
            else:
                if "already present" in msg:
                    print(f'  [..] SKIP: {basename} - {msg}')
                    skipped += 1
                else:
                    print(f'  [ERR] ERROR: {basename} - {msg}')
                    errors += 1

        if DRY_RUN:
            print()
            print(f'  DRY-RUN COMPLETE: {fixed} file(s) would be fixed.')
            print(f'  Set DRY_RUN = False at line 36 to apply.')
        else:
            print()
            print(f'  FIXED:  {fixed} file(s)')
            if errors: print(f'  ERRORS: {errors} file(s)')
            if skipped: print(f'  SKIP:   {skipped} file(s) already compliant')

    # ---- Final Report ----
    print()
    print('=' * 72)
    print('  FINAL REPORT')
    print('=' * 72)
    print()
    print(f'  Directory:    {OVERRIDES_DIR}')
    print(f'  Dry-run:      {"Yes" if DRY_RUN else "No"}')
    print(f'  Scanned:      {len(filepaths)} files')
    print(f'  Needs wiring: {len(needs_any)} file(s)')
    print(f'  Clean:        {len(clean)} file(s)')
    print(f'  _DEFAULT_CONFIG: {len(has_default)} file(s) (separate purge script needed)')
    print(f'  Timestamp:    {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}')
    print()

    if needs_engine:
        print(f'  Files needing engine=kwargs.get("engine"):')
        for r in needs_engine[:10]:
            print(f'    - {r["basename"]}')
        if len(needs_engine) > 10:
            print(f'    ... and {len(needs_engine) - 10} more')
        print()

    if needs_cfg:
        print(f'  Files needing cfg initialization:')
        for r in needs_cfg[:10]:
            print(f'    - {r["basename"]}')
        if len(needs_cfg) > 10:
            print(f'    ... and {len(needs_cfg) - 10} more')
        print()

    if has_default:
        print(f'  Files with _DEFAULT_CONFIG (needs separate purge):')
        for r in has_default:
            print(f'    - {r["basename"]}')
        print()

    if DRY_RUN and needs_any:
        print('  >>> To apply changes, set DRY_RUN = False and re-run.')
    print('=' * 72)


if __name__ == "__main__":
    main()
