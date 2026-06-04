#!/usr/bin/env python3
from __future__ import annotations
import argparse
from typing import Optional, Dict, Set, Tuple, List
from pathlib import Path

from rxnclass_helper import (
    elt, pairs_from_reactive,
    replace_task_with_deterministic, process_path
)

from metal_ligand.labels import is_metal
from metal_ligand.labels import normalize_pair
from rxnclass_helper import rebuild_bond_changes_with_tags, split_required_optional_pairs_inplace

def _detect_transmetalation(rec: dict) -> Optional[str]:
    formed, broken = pairs_from_reactive(rec)
    formed_set = {tuple(p) for p in formed}

    # Map ligand L (non-metal label) → metals that newly bind it
    lig_to_new_metals: Dict[str, Set[str]] = {}
    for a,b in formed:
        if is_metal(a) and not is_metal(b):
            lig_to_new_metals.setdefault(b, set()).add(a)
        elif is_metal(b) and not is_metal(a):
            lig_to_new_metals.setdefault(a, set()).add(b)

    # For any broken M1–L where L later forms to a different metal M2 → TM
    for a,b in broken:
        if is_metal(a) and not is_metal(b):
            m1, L = a, b
        elif is_metal(b) and not is_metal(a):
            m1, L = b, a
        else:
            continue
        for m2 in lig_to_new_metals.get(L, ()):
            if m2 != m1:
                # REQUIRED = the two transfer-defining pairs
                required_pairs: Set[frozenset[str]] = {
                    frozenset((m1, L)),  # broken
                    frozenset((m2, L))   # formed
                }
                rebuild_bond_changes_with_tags(rec, required_pairs)
                split_required_optional_pairs_inplace(rec, required_pairs)

                rec["deterministic"] = {
                    "reaction_class": "transmetalation",
                    "explanation": f"Ligand {elt(L)} transfers: {elt(m1)}–{elt(L)} breaks and {elt(m2)}–{elt(L)} forms → transmetalation."
                }
                replace_task_with_deterministic(rec)
                return "transmetalation"
    return None

def determine_transmetalation_inplace(rec: dict) -> Optional[dict]:
    return rec if _detect_transmetalation(rec) else None

def main():
    ap = argparse.ArgumentParser(description="Transmetalation checker (single-file).")
    ap.add_argument("path", type=str)
    args = ap.parse_args()
    process_path(Path(args.path), determine_transmetalation_inplace, prefix="TM")

if __name__ == "__main__":
    main()

