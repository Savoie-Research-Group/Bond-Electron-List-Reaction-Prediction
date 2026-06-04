#!/usr/bin/env python3
from __future__ import annotations
import argparse
from typing import Dict, List, Tuple, Set, Optional
from pathlib import Path

from rxnclass_helper import (
    elt, is_H, is_C, sigma_val, split_change,
    replace_task_with_deterministic,
    process_path, prefix_for_class,  # (prefix_for_class available for future use)
    is_metal,
)

# -------------------- CH-activation (CMD) logic, single-record --------------------

def _collect_by_H(rec: dict):
    """
    For each H atom, bucket reactive_pairs into:
      HC_broken, HX_broken, HC_formed, HX_formed  (σ semantics)
    Each entry: (a, b, before, after)
    """
    rps = (rec.get("target", {}) or {}).get("reactive_pairs", [])
    HC_broken_by_H: Dict[str, List[Tuple[str, str, str, str]]] = {}
    HX_broken_by_H: Dict[str, List[Tuple[str, str, str, str]]] = {}
    HC_formed_by_H: Dict[str, List[Tuple[str, str, str, str]]] = {}
    HX_formed_by_H: Dict[str, List[Tuple[str, str, str, str]]] = {}

    for trip in rps:
        if not isinstance(trip, (list, tuple)) or len(trip) < 3:
            continue
        a, b, change = trip[0], trip[1], str(trip[2])
        before, after = split_change(change)
        bsv, asv = sigma_val(before), sigma_val(after)

        # only σ-broken / σ-formed; skip σ→σ order changes
        if not (is_H(a) or is_H(b)):
            continue
        H = a if is_H(a) else b
        X = b if H == a else a
        
        # broken
        if bsv >= 1 and asv < 1:
            if is_C(X):
                HC_broken_by_H.setdefault(H, []).append((a, b, before, after))
            elif not is_metal(X):  # only count non-metal acceptors
                HX_broken_by_H.setdefault(H, []).append((a, b, before, after))
            # else: X is a metal → belongs to β-H elimination patterns; do not count for CMD

        # formed
        elif bsv < 1 and asv >= 1:
            if is_C(X):
                HC_formed_by_H.setdefault(H, []).append((a, b, before, after))
            elif not is_metal(X):  # only count non-metal acceptors
                HX_formed_by_H.setdefault(H, []).append((a, b, before, after))
            # else: X is a metal → H–M formation; exclude from CMD

    return HC_broken_by_H, HX_broken_by_H, HC_formed_by_H, HX_formed_by_H

def _decide_orientation(rec: dict) -> tuple[Optional[str], Optional[str]]:
    """
    Decide CMD orientation on this single record:
      - 'C_H_activation' if (H–C broken) & (H–X formed) exist for same H
      - 'C_H_activation_reversed' if (H–X broken) & (H–C formed) exist for same H
    Picks the H with the strongest minimal count; tie → forward.
    """
    HC_broken_by_H, HX_broken_by_H, HC_formed_by_H, HX_formed_by_H = _collect_by_H(rec)

    f_scores = {H: min(len(HC_broken_by_H[H]), len(HX_formed_by_H[H]))
                for H in set(HC_broken_by_H) & set(HX_formed_by_H)}
    r_scores = {H: min(len(HC_formed_by_H[H]), len(HX_broken_by_H[H]))
                for H in set(HC_formed_by_H) & set(HX_broken_by_H)}

    fmax = max(f_scores.values()) if f_scores else 0
    rmax = max(r_scores.values()) if r_scores else 0
    if fmax == 0 and rmax == 0:
        return None, None
    if fmax >= rmax:
        H = max(f_scores, key=f_scores.get)
        return "C_H_activation", H
    else:
        H = max(r_scores, key=r_scores.get)
        return "C_H_activation_reversed", H

def _pick_required_pairs(rec: dict, label: str, chosen_H: str) -> Set[frozenset[str]]:
    """
    Minimal required set (two unordered pairs) for the chosen H:
      Forward:  one (H–C) broken + one (H–X) formed (X!=C)
      Reverse:  one (H–X) broken + one (H–C) formed
    Deterministic: pick the first available in each list.
    """
    HC_broken_by_H, HX_broken_by_H, HC_formed_by_H, HX_formed_by_H = _collect_by_H(rec)
    req: List[Tuple[str, str]] = []
    if label == "C_H_activation":
        req.append((HC_broken_by_H[chosen_H][0][0], HC_broken_by_H[chosen_H][0][1]))
        req.append((HX_formed_by_H[chosen_H][0][0], HX_formed_by_H[chosen_H][0][1]))
    else:
        req.append((HX_broken_by_H[chosen_H][0][0], HX_broken_by_H[chosen_H][0][1]))
        req.append((HC_formed_by_H[chosen_H][0][0], HC_formed_by_H[chosen_H][0][1]))
    return {frozenset(p) for p in req}

def _rebuild_bond_changes_with_tags(rec: dict, required_pairs: Set[frozenset[str]]) -> None:
    """
    Build/replace top-level rec['bond_changes'] with σ-formed/σ-broken entries only:
      [A, B, "before -> after", "required|optional"]
    """
    formed_out, broken_out = [], []
    for trip in (rec.get("target", {}) or {}).get("reactive_pairs", []):
        if not isinstance(trip, (list, tuple)) or len(trip) < 3:
            continue
        a, b, change = trip[0], trip[1], str(trip[2])
        before, after = split_change(change)
        bsv, asv = sigma_val(before), sigma_val(after)
        tag = "required" if frozenset((a, b)) in required_pairs else "optional"
        if bsv < 1 and asv >= 1:
            formed_out.append([a, b, f"{before} -> {after}", tag])
        elif bsv >= 1 and asv < 1:
            broken_out.append([a, b, f"{before} -> {after}", tag])
    rec["bond_changes"] = {"formed": formed_out, "broken": broken_out}

def determine_ch_activation_inplace(rec: dict) -> Optional[dict]:
    """
    Single-record CH activation (CMD) checker.
      - If not CMD → return None (caller writes no output).
      - If CMD:
          * set rec['deterministic'] with reaction_class + explanation
          * remove/replace any top-level 'task'
          * rebuild 'bond_changes' with required/optional tags
          * keep only required pairs in target.reactive_pairs and move others → target.optional_pairs
    """
    label, chosen_H = _decide_orientation(rec)
    if label is None:
        return None

    required_pairs = _pick_required_pairs(rec, label, chosen_H)
    _rebuild_bond_changes_with_tags(rec, required_pairs)

    tgt = rec.setdefault("target", {})
    all_rps = list(tgt.get("reactive_pairs", []))
    req_list, opt_list = [], []
    for trip in all_rps:
        if not isinstance(trip, (list, tuple)) or len(trip) < 2:
            continue
        a, b = trip[0], trip[1]
        if frozenset((a, b)) in required_pairs:
            req_list.append(trip)
        else:
            opt_list.append(trip)
    tgt["reactive_pairs"] = req_list
    if opt_list:
        tgt["optional_pairs"] = opt_list
    else:
        tgt.pop("optional_pairs", None)

    if label == "C_H_activation":
        expl = f"Detected CMD (forward): H {chosen_H} has H–C σ-bond broken and H–X σ-bond formed."
    else:
        expl = f"Detected reverse CMD: H {chosen_H} has H–X σ-bond broken and H–C σ-bond formed."
    rec["deterministic"] = {"reaction_class": label, "explanation": expl}
    replace_task_with_deterministic(rec)
    return rec

# -------------------- CLI --------------------

def main():
    ap = argparse.ArgumentParser(
        description="C–H activation (CMD) checker. Processes a single .json file or a directory."
    )
    ap.add_argument("path", type=str, help="Path to deterministic_*.clean.json OR a directory containing them.")
    args = ap.parse_args()

    # For CH scripts, we use static prefix "CH". (Other classes can pass their own.)
    process_path(Path(args.path), determine_ch_activation_inplace, prefix="CH")

if __name__ == "__main__":
    main()

