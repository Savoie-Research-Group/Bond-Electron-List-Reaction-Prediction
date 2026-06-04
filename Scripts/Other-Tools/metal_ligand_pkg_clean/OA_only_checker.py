#!/usr/bin/env python3
from __future__ import annotations
import argparse
from typing import Optional, Tuple, List, Set
from pathlib import Path

from rxnclass_helper import (
    elt, pairs_from_reactive, metals_in_record,
    replace_task_with_deterministic, process_path
)
from metal_ligand.labels import is_metal

from rxnclass_helper import (
    metal_before_after_electrons, electron_direction
)

from rxnclass_helper import rebuild_bond_changes_with_tags, split_required_optional_pairs_inplace

def _nonmetal_nonmetal(p: Tuple[str,str]) -> bool:
    return (not is_metal(p[0])) and (not is_metal(p[1]))

def _detect_oxidative_addition(rec: dict) -> Optional[str]:
    formed, broken = pairs_from_reactive(rec)
    # Core feature: a nonmetal–nonmetal σ bond (X–Y) is BROKEN.
    broken_nm: List[Tuple[str,str]] = [p for p in broken if _nonmetal_nonmetal(p)]
    if not broken_nm:
        return None

    formed_set = {tuple(p) for p in formed}
    candidate_M: Set[str] = set(metals_in_record(rec))
    if not candidate_M:
        # Very permissive fallback: any metal that appears in formed pairs
        for a,b in formed:
            if is_metal(a): candidate_M.add(a)
            if is_metal(b): candidate_M.add(b)

    # Relaxed criterion: it's enough that **one** of (M–X) or (M–Y) formed.
    for x, y in broken_nm:
        for m in candidate_M:
            mx = (m, x) if m <= x else (x, m)
            my = (m, y) if m <= y else (y, m)
            saw_mx = mx in formed_set
            saw_my = my in formed_set
            if saw_mx or saw_my:
                b, a = metal_before_after_electrons(rec, m)
                edir = electron_direction(b, a)
                # Enforce OA direction when data are present:
                if edir is not None and edir != "decrease":
                    continue
                e_msg = ""
                if edir is not None:
                    e_msg = f" Metal electrons: {b} → {a} (decrease)."

                # REQUIRED = {X–Y broken} plus ONE of (M–X) or (M–Y) if observed
                required_pairs: Set[frozenset[str]] = {frozenset((x, y))}
                if saw_mx:
                    required_pairs.add(frozenset((m, x)))
                if saw_my:
                    required_pairs.add(frozenset((m, y)))
                rebuild_bond_changes_with_tags(rec, required_pairs)
                split_required_optional_pairs_inplace(rec, required_pairs)  # optional but recommended

                which = "M–X" if saw_mx else "M–Y"
                rec["deterministic"] = {
                    "reaction_class": "oxidative_addition",
                    "explanation": (
                        f"{elt(x)}–{elt(y)} σ bond cleaves; at least one metal–ligand bond "
                        f"({which}) is observed formed → oxidative addition (relaxed).{e_msg}"
                    )
                }
                replace_task_with_deterministic(rec)
                return "oxidative_addition"
    return None

def determine_oxidative_addition_inplace(rec: dict) -> Optional[dict]:
    return rec if _detect_oxidative_addition(rec) else None

def main():
    ap = argparse.ArgumentParser(description="Oxidative addition checker (relaxed).")
    ap.add_argument("path", type=str)
    args = ap.parse_args()
    process_path(Path(args.path), determine_oxidative_addition_inplace, prefix="OA")

if __name__ == "__main__":
    main()

