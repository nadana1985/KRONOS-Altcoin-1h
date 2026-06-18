#!/usr/bin/env python3
"""
KRONOS V5 -- Hardcoded Priors Migration Script (Batch 2: Remaining Files)

Creates .bak.priors backups, adds engine/cfg wiring where missing,
removes dead code from Numba kernels, and replaces hardcoded literals
with cfg.get("key", fallback) calls.

Idempotent: checks for existing wiring before adding.
"""
import shutil
import re
from pathlib import Path

OVERRIDES_DIR = Path(__file__).parent.parent / "kronos" / "quant_spec" / "overrides"

IMPORT_LINE = "from kronos.quant_spec.override_config_cache import get_cached_point_config_with_engine_fallback\n"

MIGRATIONS = {
    # --- Files needing engine/cfg wiring + literal replacement ---

    "point_46": {
        "needs_wiring": True,
        "engine_cfg": (
            'engine = kwargs.get("engine")\n'
            '    cfg = get_cached_point_config_with_engine_fallback("point_46", engine)\n'
        ),
        "replacements": [
            (
                '        threshold = 0.85 * total_mi',
                '        threshold = cfg.get("mi_threshold", 0.85) * total_mi',
            ),
        ],
    },

    "point_47": {
        "needs_wiring": True,
        "engine_cfg": (
            'engine = kwargs.get("engine")\n'
            '    cfg = get_cached_point_config_with_engine_fallback("point_47", engine)\n'
        ),
        "replacements": [
            (
                '        r = max(1, int(w * 0.15))',
                '        r = max(1, int(w * cfg.get("dtw_elasticity", 0.15)))',
            ),
        ],
    },

    "point_61": {
        "needs_wiring": True,
        "engine_cfg": (
            '    engine = kwargs.get("engine")\n'
            '    cfg = get_cached_point_config_with_engine_fallback("point_61", engine)\n'
        ),
        "replacements": [
            (
                '    baseline_fallback = 0.02',
                '    baseline_fallback = cfg.get("fallback_tail_vol", 0.02)',
            ),
            (
                'return raw_vol if isinstance(raw_vol, pd.Series) else pd.Series(0.02, index=df.index)',
                'return raw_vol if isinstance(raw_vol, pd.Series) else pd.Series(cfg.get("fallback_tail_vol", 0.02), index=df.index)',
            ),
        ],
    },

    "point_62": {
        "needs_wiring": True,
        "engine_cfg": (
            '    engine = kwargs.get("engine")\n'
            '    cfg = get_cached_point_config_with_engine_fallback("point_62", engine)\n'
        ),
        "replacements": [
            (
                'w = int(W_t[0]) if len(W_t) > 0 else 100',
                'w = int(W_t[0]) if len(W_t) > 0 else cfg.get("default_window", 100)',
            ),
            (
                'eps = float(epsilon_t[0]) if len(epsilon_t) > 0 else 0.1',
                'eps = float(epsilon_t[0]) if len(epsilon_t) > 0 else cfg.get("default_shrinkage", 0.1)',
            ),
        ],
    },

    "point_78": {
        "needs_wiring": True,
        "engine_cfg": (
            '    engine = kwargs.get("engine")\n'
            '    cfg = get_cached_point_config_with_engine_fallback("point_78", engine)\n'
        ),
        "replacements": [
            (
                '        vol_window=50',
                '        vol_window=cfg.get("vol_window", 50)',
            ),
            (
                '    price_arr = np.where(price_arr <= 0, 1e-6, price_arr)',
            '    price_arr = np.where(price_arr <= 0, cfg.get("min_price", 1e-6), price_arr)',
            ),
        ],
    },

    "point_90": {
        "needs_wiring": True,
        "engine_cfg": (
            '    engine = kwargs.get("engine")\n'
            '    cfg = get_cached_point_config_with_engine_fallback("point_90", engine)\n'
        ),
        "replacements": [
            (
                '        lookback=252,',
                '        lookback=cfg.get("lookback", 252),',
            ),
            (
                '        block_size=20 # 1 trading month sequence size securely evaluating natively cleanly',
                '        block_size=cfg.get("block_size", 20) # 1 trading month sequence size',
            ),
        ],
    },

    # --- Dead code removal only (already have wiring) ---

    "point_20": {
        "needs_wiring": False,
        "replacements": [
            # Remove dead lookback/threshold references in kernel
            (
                '    if n < lookback:\n        return out\n        \n    for t in range(lookback - 1, n):\n        lookback = int(w_arr[t])\n        threshold = eps_arr[t]',
                '    if n < 1:\n        return out\n        \n    for t in range(n):',
            ),
            (
                '    for t in range(lookback - 1):\n        lookback = int(w_arr[t])\n        threshold = eps_arr[t]\n        out[t] = out[lookback - 1]',
                '    pass  # warm-up handled by initial zeros',
            ),
        ],
    },

    "point_48": {
        "needs_wiring": False,
        "replacements": [
            # Remove dead lookback/threshold references in kernel
            (
                '        lookback = int(w_arr[t])\n        threshold = eps_arr[t]\n        w = w_hull[t]\n        w_half = max(1, int(w // 2))',
                '        w = w_hull[t]\n        w_half = max(1, int(w // 2))',
            ),
            (
                '        lookback = int(w_arr[t])\n        threshold = eps_arr[t]\n        w = w_hull[t]\n        w_sqrt = max(1, int(np.round(np.sqrt(w))))',
                '        w = w_hull[t]\n        w_sqrt = max(1, int(np.round(np.sqrt(w))))',
            ),
        ],
    },
}


def backup_file(filepath: Path) -> Path:
    """Create .bak.priors backup of file."""
    bak_path = filepath.with_suffix(filepath.suffix + ".bak.priors")
    shutil.copy2(filepath, bak_path)
    return bak_path


def add_import_if_missing(content: str) -> str:
    """Add the import line if not already present."""
    if "get_cached_point_config_with_engine_fallback" in content:
        return content

    lines = content.split('\n')
    insert_idx = 0
    for i, line in enumerate(lines):
        stripped = line.strip()
        if stripped.startswith('import ') or stripped.startswith('from '):
            insert_idx = i + 1

    lines.insert(insert_idx, IMPORT_LINE.rstrip())
    return '\n'.join(lines)


def add_engine_cfg(content: str, point_id: str, engine_cfg: str) -> str:
    """Add engine/cfg wiring after the compute function signature, before docstring."""
    if "cfg = get_cached_point_config_with_engine_fallback" in content:
        return content

    # Find the function signature end and docstring start
    pattern = r'(\)\s*->\s*(?:pd\.Series|pd\.DataFrame):\s*\n)(\s*"""[^"]*"""\s*\n)'

    def replacer(m):
        return m.group(1) + '    ' + engine_cfg + m.group(2)

    new_content = re.sub(pattern, replacer, content, count=1)

    if new_content == content:
        # Try alternative pattern
        pattern2 = r'(\)\s*:\s*\n)(\s*"""[^"]*"""\s*\n)'
        new_content = re.sub(pattern2, replacer, content, count=1)

    return new_content


def apply_replacements(content: str, replacements: list) -> tuple:
    """Apply all replacements. Returns (new_content, applied_count, skipped)."""
    applied = 0
    skipped = []

    for item in replacements:
        if len(item) == 2:
            old_str, new_str = item
        else:
            continue  # skip malformed entries

        if old_str in content:
            content = content.replace(old_str, new_str, 1)
            applied += 1
        else:
            skipped.append(old_str[:60] + "...")

    return content, applied, skipped


def migrate_all():
    """Main migration entry point."""
    print("=" * 80)
    print("KRONOS V5 - Hardcoded Priors Migration (Batch 2: Remaining Files)")
    print("=" * 80)

    results = {}

    for point_id, config in MIGRATIONS.items():
        filepath = OVERRIDES_DIR / f"{point_id}.py"

        if not filepath.exists():
            print(f"\n[SKIP] {filepath} not found")
            continue

        print(f"\n{'-' * 60}")
        print(f"Migrating {point_id}.py...")

        # 1. Backup
        bak_path = backup_file(filepath)
        print(f"  Backup: {bak_path.name}")

        # 2. Read content
        content = filepath.read_text(encoding='utf-8')
        original = content

        # 3. Add import if missing
        content = add_import_if_missing(content)

        # 4. Add engine/cfg wiring if needed
        if config.get("needs_wiring"):
            content = add_engine_cfg(content, point_id, config["engine_cfg"])

        # 5. Apply literal replacements
        content, applied, skipped = apply_replacements(content, config["replacements"])

        # 6. Write back
        filepath.write_text(content, encoding='utf-8')

        # 7. Report
        total_replacements = len(config["replacements"])
        print(f"  Replacements: {applied}/{total_replacements} applied")
        if skipped:
            print(f"  Skipped ({len(skipped)}):")
            for s in skipped:
                print(f"    - {s}")

        orig_lines = len(original.split('\n'))
        new_lines = len(content.split('\n'))
        print(f"  Lines: {orig_lines} -> {new_lines} (+{new_lines - orig_lines})")

        results[point_id] = {
            "file": filepath.name,
            "backup": bak_path.name,
            "applied": applied,
            "total": total_replacements,
            "skipped": skipped,
        }

    # Summary
    print(f"\n{'=' * 80}")
    print("MIGRATION SUMMARY (Batch 2)")
    print(f"{'=' * 80}")
    total_applied = 0
    total_skipped = 0
    for pid, r in sorted(results.items()):
        status = "OK" if r["applied"] == r["total"] else f"PARTIAL ({r['applied']}/{r['total']})"
        print(f"  {r['file']:<20} {status:<20} Backup: {r['backup']}")
        total_applied += r["applied"]
        total_skipped += len(r["skipped"])

    print(f"\n  Total applied: {total_applied}")
    print(f"  Total skipped: {total_skipped}")
    print(f"{'=' * 80}")

    return results


if __name__ == "__main__":
    migrate_all()
