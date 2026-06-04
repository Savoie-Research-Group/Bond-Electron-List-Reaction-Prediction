#!/usr/bin/env python3
from __future__ import annotations
import argparse
from typing import Optional, Tuple, List, Set
from pathlib import Path

from rxnclass_helper import (
    elt, pairs_from_reactive, metals_in_record,
    replace_task_with_deterministic, process_path
)

from rxnclass_helper import (
    metal_before_after_electrons, electron_direction
)

from metal_ligand.labels import is_metal
from rxnclass_helper import rebuild_bond_changes_with_tags, split_required_optional_pairs_inplace

def _nonmetal_nonmetal(p: Tuple[str,str]) -> bool:
    return (not is_metal(p[0])) and (not is_metal(p[1]))

def _detect_reductive_elimination(rec: dict) -> Optional[str]:
    formed, broken = pairs_from_reactive(rec)
    # Core feature: a NEW nonmetal–nonmetal σ bond (X–Y) forms.
    formed_nm: List[Tuple[str,str]] = [p for p in formed if _nonmetal_nonmetal(p)]
    if not formed_nm:
        return None

    broken_set = {tuple(p) for p in broken}
    candidate_M: Set[str] = set(metals_in_record(rec))
    if not candidate_M:
        # Very permissive fallback: any metal that appears in broken pairs
        for a,b in broken:
            if is_metal(a): candidate_M.add(a)
            if is_metal(b): candidate_M.add(b)

    # Relaxed criterion: it's enough that **one** of (M–X) or (M–Y) broke.
    for x, y in formed_nm:
        for m in candidate_M:
            mx = (m, x) if m <= x else (x, m)
            my = (m, y) if m <= y else (y, m)
            saw_mx = mx in broken_set
            saw_my = my in broken_set
            if saw_mx or saw_my:
                # existing relaxed logic has decided (x,y,m) is a candidate RE
                b, a = metal_before_after_electrons(rec, m)
                edir = electron_direction(b, a)
                # Enforce RE direction when data are present:
                if edir is not None and edir != "increase":
                    # wrong direction → skip this candidate
                    continue
                # Build explanation with electron detail if available
                e_msg = ""
                if edir is not None:
                    e_msg = f" Metal electrons: {b} → {a} (increase)."

                # REQUIRED = {X–Y formed} plus ONE of (M–X) or (M–Y) if observed
                required_pairs: Set[frozenset[str]] = {frozenset((x, y))}
                if saw_mx:
                    required_pairs.add(frozenset((m, x)))
                if saw_my:
                    required_pairs.add(frozenset((m, y)))
                rebuild_bond_changes_with_tags(rec, required_pairs)
                split_required_optional_pairs_inplace(rec, required_pairs)  # optional but recommended

                which = "M–X" if saw_mx else "M–Y"
                rec["deterministic"] = {
                    "reaction_class": "reductive_elimination",
                    "explanation": (
                        f"New {elt(x)}–{elt(y)} σ bond forms between ligands; at least one metal–ligand bond "
                        f"({which}) is observed broken → reductive elimination (relaxed).{e_msg}"
                    )
                }
                replace_task_with_deterministic(rec)
                return "reductive_elimination"
    return None

def determine_reductive_elimination_inplace(rec: dict) -> Optional[dict]:
    return rec if _detect_reductive_elimination(rec) else None

def main():
    ap = argparse.ArgumentParser(description="Reductive elimination checker (relaxed).")
    ap.add_argument("path", type=str)
    args = ap.parse_args()
    process_path(Path(args.path), determine_reductive_elimination_inplace, prefix="RE")

if __name__ == "__main__":
    main()

