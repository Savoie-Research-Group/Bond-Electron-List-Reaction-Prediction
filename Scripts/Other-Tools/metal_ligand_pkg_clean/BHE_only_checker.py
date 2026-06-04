#!/usr/bin/env python3
from __future__ import annotations
import argparse
from typing import Optional
from pathlib import Path

from rxnclass_helper import (
    elt, pairs_from_reactive,
    replace_task_with_deterministic, process_path
)

from metal_ligand.labels import is_metal
from rxnclass_helper import rebuild_bond_changes_with_tags, split_required_optional_pairs_inplace

def _detect_beta_hydride_elimination(rec: dict) -> Optional[str]:
    formed, broken = pairs_from_reactive(rec)
    # Need a C–H σ bond broken and an M–H σ bond formed
    has_CH_broken = any({elt(a), elt(b)} == {"C","H"} for a,b in broken)
    if not has_CH_broken:
        return None
    for a,b in formed:
        if "H" in (elt(a), elt(b)) and (is_metal(a) or is_metal(b)):
            m = a if is_metal(a) else b
            
            # Find the H from broken C–H
            H_broken = None
            C_partner = None
            for a,b in broken:
                if {"C","H"} == {elt(a), elt(b)}:
                    H_broken = a if elt(a) == "H" else b
                    C_partner = b if H_broken == a else a
                    break
            if H_broken is None:
                return None

            # Find formed M–H with the SAME H
            M_partner = None
            for a,b in formed:
                if H_broken in (a,b) and (elt(a) != "H" or elt(b) != "H") and (is_metal(a) or is_metal(b)):
                    M_partner = a if is_metal(a) else b
                    break
            if M_partner is None:
                return None
            # REQUIRED = the two observed pairs
            required_pairs: Set[frozenset[str]] = {
                frozenset((C_partner, H_broken)),
                frozenset((M_partner, H_broken))
            }
            rebuild_bond_changes_with_tags(rec, required_pairs)
            split_required_optional_pairs_inplace(rec, required_pairs)
            
            rec["deterministic"] = {
                "reaction_class": "beta_hydride_elimination",
                "explanation": f"C–H σ bond breaks; {elt(m)}–H σ bond forms → β-hydride elimination."
            }
            replace_task_with_deterministic(rec)
            return "beta_hydride_elimination"
    return None

def determine_beta_hydride_elimination_inplace(rec: dict) -> Optional[dict]:
    return rec if _detect_beta_hydride_elimination(rec) else None

def main():
    ap = argparse.ArgumentParser(description="β-Hydride elimination checker (single-file).")
    ap.add_argument("path", type=str)
    args = ap.parse_args()
    process_path(Path(args.path), determine_beta_hydride_elimination_inplace, prefix="BHE")

if __name__ == "__main__":
    main()

