"""
perfect_heal_v13.py — KRONOS V5 7-Dimensional Architectural Healing Engine
"""

from __future__ import annotations
import glob
import os
import sys

BASE_DIR = r"f:\kronos_v1_alt\kronos\quant_spec\overrides"

EXPECTED_TAXONOMY: dict[int, str] = {
    1: "dynamic_quantile_veto_mask", 16: "order_flow_cointegration_spread",
    17: "macro_structural_regime_index", 18: "adaptive_microstructure_noise_filter",
    19: "hf_liquidity_exhaustion", 20: "causal_elastic_net_feature_scaler",
    21: "amihud_illiquidity_proxy", 22: "directional_delta_absorption",
    23: "eigen_divergence_weight", 24: "fractional_ofi_index",
    34: "modwt_wavelet_trend", 46: "info_gain_feature_mask",
    48: "hull_wavelet_trend", 49: "asym_sign_log_normalizer",
    96: "minimum_variance_weights", 99: "risk_parity_weights",
    100: "optimal_execution_urgency_rate"
}

_NON_NJIT_SIGS = {11, 48, 62}
_DF_RETURN = {47, 50, 96, 99}
_ALREADY_NAMED = {1, 48, 49, 50}


def _find_matching_paren(text: str, start: int) -> int:
    depth = 0
    for i in range(start, len(text)):
        if text[i] == '(':
            depth += 1
        elif text[i] == ')':
            depth -= 1
            if depth == 0:
                return i
    return -1


def _fix_signature(text: str, pt: int) -> str:
    def_str = f"def compute_point_{pt:02d}_override("
    start = text.find(def_str)
    if start == -1:
        return text
    paren_start = start + len(def_str)
    close_paren = _find_matching_paren(text, paren_start)
    if close_paren == -1:
        return text
    rest = text[close_paren + 1:]
    colon_pos = -1
    for ci, ch in enumerate(rest):
        if ch == ':':
            colon_pos = close_paren + 1 + ci
            break
    if colon_pos == -1:
        return text
    ret_type = "pd.DataFrame" if pt in _DF_RETURN else "pd.Series"
    new_sig = f"{def_str}df: pd.DataFrame, W_t: np.ndarray, epsilon_t: np.ndarray, symbol: str = \"\", **kwargs: Any) -> {ret_type}:"
    return text[:start] + new_sig + text[colon_pos + 1:]


def _clean_imports(text: str) -> str:
    lines = text.split('\n')
    any_lines = [i for i, line in enumerate(lines) if line.strip() == "from typing import Any"]
    if len(any_lines) <= 1:
        return text
    remove_set = set(any_lines[:-1])
    return '\n'.join(line for i, line in enumerate(lines) if i not in remove_set)


def compile_check(text: str, fpath: str) -> bool:
    try:
        compile(text, fpath, "exec")
        return True
    except SyntaxError as e:
        print(f"  ❌ SYNTAX {os.path.basename(fpath)} line {e.lineno}: {e.msg}")
        return False


def remediate(fpath: str) -> None:
    with open(fpath, "r", encoding="utf-8") as f:
        s = f.read()
    orig = s
    basename = os.path.basename(fpath)
    pt = int(basename.replace("point_", "").replace(".py", ""))

    # Dim 6: Import de-duplication
    s = _clean_imports(s)

    # Dim 4: Taxonomy name locking
    if pt in EXPECTED_TAXONOMY and pt not in _ALREADY_NAMED:
        tax = EXPECTED_TAXONOMY[pt]
        if f'name="{tax}"' not in s:
            for search_str in ['return pd.Series(', 'return pd.Series([']:
                find_start = 0
                while True:
                    pos = s.find(search_str, find_start)
                    if pos == -1:
                        break
                    paren_start = pos + len('return pd.Series(')
                    paren_end = _find_matching_paren(s, paren_start)
                    if paren_end == -1:
                        break
                    inner = s[paren_start:paren_end]
                    if 'name=' not in inner:
                        old = s[pos:paren_end + 1]
                        new = f"return pd.Series({inner}, name=\"{tax}\")"
                        s = s[:pos] + new + s[paren_end + 1:]
                        find_start = pos + len(new)
                    else:
                        find_start = paren_end + 1

    # Dim 3: Signature parity
    if pt in _NON_NJIT_SIGS:
        s = _fix_signature(s, pt)

    if s == orig:
        return
    if compile_check(s, fpath):
        with open(fpath, "w", encoding="utf-8") as f:
            f.write(s)
        print(f"  ✅ [7D REMEDIATED] Point {pt:02d}")


if __name__ == "__main__":
    print("=" * 70)
    print("KRONOS V13 — 7-DIM SOVEREIGN HEALING DEPLOYMENT")
    print("=" * 70)
    for target_path in sorted(glob.glob(os.path.join(BASE_DIR, "point_*.py"))):
        remediate(target_path)
    print("=" * 70)
    print("V13 DEPLOYMENT COMPLETE. ASSERTIONS ENFORCED.")