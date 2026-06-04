#!/usr/bin/env python3
from __future__ import annotations
import argparse
from typing import Optional, Tuple, List, Set, FrozenSet, Dict
from pathlib import Path

from rxnclass_helper import (
    elt, pairs_from_reactive, metals_in_record,
    replace_task_with_deterministic, process_path,
    metal_before_after_electrons,
    rebuild_bond_changes_with_tags, split_required_optional_pairs_inplace,
)
from metal_ligand.labels import is_metal

# E partners commonly in E–H for σ-metathesis/σ-CAM
_E_SIGMA_PARTNERS = {"B","C","N","O","F","Si","P","S","Cl","Se","Br","I","Ge","H"}

def _norm_pair(a: str, b: str) -> Tuple[str, str]:
    return (a, b) if a <= b else (b, a)

def _fro(a: str, b: str) -> FrozenSet[str]:
    return frozenset((a, b))

# --------------------- σ / σ-CAM detection (endpoint signature) ---------------------

def _detect_sigma_metathesis(rec: dict) -> Optional[str]:
    """
    σ / σ-CAM-like metathesis (endpoint-identical):
      broken:  M–X   and   E–H
      formed:  M–E   and   X–H
    Plus: redox-neutral at the specific metal (if electron data exist).
    Returns subtype "sigma" on success, else None.
    """
    formed, broken = pairs_from_reactive(rec)
    formed_set = {_norm_pair(a, b) for (a, b) in formed}
    broken_set = {_norm_pair(a, b) for (a, b) in broken}
    if not formed_set or not broken_set:
        return None

    broken_MX: List[Tuple[str, str]] = []   # (M, X)
    broken_EH: List[Tuple[str, str]] = []   # (E, H) with H hydrogen

    for a, b in broken:
        ea, eb = elt(a), elt(b)
        # M–X broken
        if is_metal(a) and not is_metal(b):
            broken_MX.append((a, b))
        elif is_metal(b) and not is_metal(a):
            broken_MX.append((b, a))
        # E–H broken
        if (ea in _E_SIGMA_PARTNERS and eb == "H"):
            broken_EH.append((a, b))
        elif (eb in _E_SIGMA_PARTNERS and ea == "H"):
            broken_EH.append((b, a))  # normalize (E, H)

    if not broken_MX or not broken_EH:
        return None

    for (M, X) in broken_MX:
        for (E, H) in broken_EH:
            if _norm_pair(M, E) not in formed_set:
                continue
            if _norm_pair(X, H) not in formed_set:
                continue

            # redox-neutral at M if e-counts present
            before_e, after_e = metal_before_after_electrons(rec, M)
            if (isinstance(before_e, (int, float)) and isinstance(after_e, (int, float))
                    and before_e != after_e):
                continue

            required_pairs: Set[FrozenSet[str]] = {
                _fro(M, E), _fro(X, H), _fro(M, X), _fro(E, H)
            }
            rebuild_bond_changes_with_tags(rec, required_pairs)
            split_required_optional_pairs_inplace(rec, required_pairs)

            e_msg = (f" Metal electrons: {int(before_e)} → {int(after_e)} (no change)."
                     if isinstance(before_e, (int, float)) and isinstance(after_e, (int, float))
                     else "")
            rec["deterministic"] = {
                "reaction_class": "metathesis",
                "subtype": "sigma",
                "explanation": (
                    f"σ-bond metathesis: break {elt(M)}–{elt(X)} and {elt(E)}–H; "
                    f"form {elt(M)}–{elt(E)} and {elt(X)}–H; redox-neutral at metal.{e_msg}"
                ),
            }
            replace_task_with_deterministic(rec)
            return "sigma"
    return None

# --------------------- Olefin metathesis (partner swap among two C=C) --------------

def _idx_to_label_map(graph: dict) -> Dict[int, str]:
    atoms = (graph or {}).get("atoms") or []
    return {i: str(a.get("id")) for i, a in enumerate(atoms)}

def _endpoint_label(ep, idx2lab: Dict[int, str]) -> Optional[str]:
    # Bonds can store endpoints as integers (indices) or strings (labels like "Au0")
    if isinstance(ep, int):
        return idx2lab.get(ep)
    try:
        return str(ep)  # treat string as already a label
    except Exception:
        return None

def _bonds_of_order_by_label(graph: dict, order_val: int,
                             elements_only: Optional[Set[str]] = None) -> Set[FrozenSet[str]]:
    """
    Return label-pair set for bonds of a given order (e.g., order==2 for C=C).
    Works whether bond endpoints i/j are indices or labels.
    """
    out: Set[FrozenSet[str]] = set()
    if not graph:
        return out
    idx2lab = _idx_to_label_map(graph)
    bonds = graph.get("bonds") or []
    for b in bonds:
        # dict-form or list-form
        if isinstance(b, dict):
            i_ep, j_ep, bo = b.get("i"), b.get("j"), b.get("order")
        else:
            # assume [i, j, order]
            i_ep = b[0] if len(b) > 0 else None
            j_ep = b[1] if len(b) > 1 else None
            bo   = b[2] if len(b) > 2 else None
        # parse order robustly
        try:
            bo_int = int(round(float(bo)))
        except Exception:
            continue
        if bo_int != order_val:
            continue
        u = _endpoint_label(i_ep, idx2lab)
        v = _endpoint_label(j_ep, idx2lab)
        if not u or not v:
            continue
        if elements_only:
            if elt(u) not in elements_only or elt(v) not in elements_only:
                continue
        out.add(_fro(u, v))
    return out

def _is_partner_swap(removed: Set[FrozenSet[str]], added: Set[FrozenSet[str]]) -> bool:
    if len(removed) != 2 or len(added) != 2:
        return False
    rem_atoms = set().union(*removed) if removed else set()
    add_atoms = set().union(*added) if added else set()
    if rem_atoms != add_atoms or len(rem_atoms) != 4:
        return False
    def deg(pairs: Set[FrozenSet[str]]) -> Dict[str, int]:
        d: Dict[str,int] = {}
        for p in pairs:
            for a in p:
                d[a] = d.get(a, 0) + 1
        return d
    return all(deg(removed).get(a, 0) == 1 and deg(added).get(a, 0) == 1 for a in rem_atoms)

def _all_metals_redox_neutral(rec: dict) -> bool:
    for m in metals_in_record(rec):
        b, a = metal_before_after_electrons(rec, m)
        if (isinstance(b, (int, float)) and isinstance(a, (int, float)) and b != a):
            return False
    return True

def _detect_olefin_metathesis(rec: dict) -> Optional[str]:
    ig = rec.get("input_graphs") or {}
    react = ig.get("reactant") or {}
    prod = ig.get("product") or {}
    if not react or not prod:
        return None

    dbl_r = _bonds_of_order_by_label(react, 2, elements_only={"C"})
    dbl_p = _bonds_of_order_by_label(prod, 2, elements_only={"C"})
    removed = dbl_r - dbl_p
    added   = dbl_p - dbl_r
    if not _is_partner_swap(removed, added):
        return None

    if not _all_metals_redox_neutral(rec):
        return None

    required_pairs: Set[FrozenSet[str]] = set(removed) | set(added)
    rebuild_bond_changes_with_tags(rec, required_pairs)
    split_required_optional_pairs_inplace(rec, required_pairs)

    rec["deterministic"] = {
        "reaction_class": "metathesis",
        "subtype": "olefin",
        "explanation": "Olefin metathesis: partner swap among two C=C bonds (AB+CD→AD+CB) with redox-neutral metals.",
    }
    replace_task_with_deterministic(rec)
    return "olefin"

# --------------------- Public API used by process_path -----------------------------

def determine_metathesis_inplace(rec: dict) -> Optional[dict]:
    """
    Try σ / σ-CAM first (endpoint-robust), then olefin metathesis.
    Return the record on success (mutated), else None.
    """
    if _detect_sigma_metathesis(rec):
        return rec
    if _detect_olefin_metathesis(rec):
        return rec
    return None

def main():
    ap = argparse.ArgumentParser(description="Metathesis checker (σ/σ-CAM and olefin).")
    ap.add_argument("path", type=str)
    args = ap.parse_args()
    process_path(Path(args.path), determine_metathesis_inplace, prefix="MET")

if __name__ == "__main__":
    main()


