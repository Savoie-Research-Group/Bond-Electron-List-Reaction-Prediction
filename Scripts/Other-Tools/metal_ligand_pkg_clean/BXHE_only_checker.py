#!/usr/bin/env python3
from __future__ import annotations
import argparse
from typing import Optional, Set
from pathlib import Path

from rxnclass_helper import (
    elt, pairs_from_reactive,
    replace_task_with_deterministic, process_path,
    rebuild_bond_changes_with_tags, split_required_optional_pairs_inplace,
    _get_e,  # <-- from MI checker: fetch per-atom 'e' from input_graphs
)
from metal_ligand.labels import is_metal

from collections import defaultdict
from typing import Set, Tuple, Iterable

# Heteroatoms allowed for β-X (tune as needed)
# add "H" if you want beta hydride elim to be included
X_PRESETS = {
    "classic": {"F","Cl","Br","I","O","N","S"},
    "broad":   {"F","Cl","Br","I","O","N","S","Se","P","B","Si","C","H"},
    "superset": {"F","Cl","Br","I","O","N","S","Se","Te","P","As","Sb","B","Si","Ge","Sn","Pb","C","H"},
}
HETERO_ELEMENTS = X_PRESETS["superset"]
ALLOW_DATIVE_ALPHA = True  # allow M–Cα with order 0 for late metals

LATE_STRICT = {"Au","Pt","Pd","Rh","Ir"}
LATE_BROAD  = {"Au","Pt","Pd","Rh","Ir","Ag","Cu","Ru","Os","Ni"}
USE_BROAD_LATE = True  # set by CLI later if you like
LATE = LATE_BROAD if USE_BROAD_LATE else LATE_STRICT

def _reactant_M_Ca_Cb_X_motifs_allow_dat(rec, hetero):
    atoms = {a["id"]: a for a in rec["input_graphs"]["reactant"]["atoms"]}
    bonds = rec["input_graphs"]["reactant"]["bonds"]
    # Build two maps: σ-graph (order>=1) and a 'weak' graph (order>=0) only for M–C edges
    sig = defaultdict(set); weak = defaultdict(set)
    for b in bonds:
        i, j, o = b["i"], b["j"], int(b.get("order",0))
        if o >= 1:
            sig[i].add(j); sig[j].add(i)
        if o >= 0 and ((is_metal(i) and elt(j)=="C") or (is_metal(j) and elt(i)=="C")):
            weak[i].add(j); weak[j].add(i)

    for M in weak:  # use weak M–C adjacency for Cα
        if not is_metal(M): continue
        if elt(M) not in LATE and all(int(next((bb.get("order",0) for bb in bonds if {bb["i"],bb["j"]}=={M,ca}),0))==0 for ca in weak[M]):
            continue  # keep σ-only for non-late metals
        for Ca in weak[M]:
            if elt(Ca)!="C": continue
            for Cb in sig[Ca]:  # β must be σ-bound to Cα
                if elt(Cb)!="C" or Cb==M: continue
                for X in sig[Cb]:
                    if X==Ca or elt(X) not in hetero: continue
                    yield (M,Ca,Cb,X)

def _build_sigma_graph(rec: dict, which: str = "reactant"):
    atoms = {a["id"]: a for a in rec["input_graphs"][which]["atoms"]}
    G = defaultdict(set)
    for b in rec["input_graphs"][which]["bonds"]:
        i, j, order = b["i"], b["j"], int(b.get("order", 0))
        if order >= 1:  # σ only
            G[i].add(j); G[j].add(i)
    return atoms, G

def _coerce_int(x, default=0):
    try:
        return int(x)
    except Exception:
        try:
            return int(round(float(x)))
        except Exception:
            return default

def _bond_order_map(rec: dict, which: str) -> dict[frozenset[str], int]:
    """Map {frozenset({i,j}): order} for the given state ('reactant' or 'product')."""
    bonds = (((rec.get("input_graphs") or {}).get(which) or {}).get("bonds") or [])
    m: dict[frozenset[str], int] = {}
    for b in bonds:
        i, j = b["i"], b["j"]
        order = _coerce_int(b.get("order", 0), 0)
        m[frozenset((i, j))] = order
    return m

def _bond_order_increase_to_double(rec: dict, a: str, b: str) -> bool:
    """True if Cα–Cβ goes (≥1) → (≥2) and increases by at least 1."""
    rmap = _bond_order_map(rec, "reactant")
    pmap = _bond_order_map(rec, "product")
    key = frozenset((a, b))
    before = rmap.get(key, 0)
    after  = pmap.get(key, 0)
    # Require the bond exists as σ (≥1) in reactant and is ≥2 in product, with a net increase
    return (before >= 1) and (after >= 2) and ((after - before) >= 1)

def _both_more_unsat(rec: dict, a: str, b: str) -> bool:
    sat = rec.get("reactive_atom_saturation") or {}
    al = sat.get(a) or sat.get(a.lower())
    bl = sat.get(b) or sat.get(b.lower())
    def more_unsat(x):
        if not x: return False
        # accept any signal that 'after' is less saturated than 'before'
        return (x.get("before") == "saturated" and x.get("after") == "unsaturated") \
            or (x.get("after") == "more_unsaturated")
    return more_unsat(al) and more_unsat(bl)

def _reactant_M_Ca_Cb_X_motifs(rec: dict, hetero: Set[str]) -> Iterable[Tuple[str,str,str,str]]:
    atoms, G = _build_sigma_graph(rec, "reactant")
    for M in G:  # metal center
        if not is_metal(M):
            continue
        # α-carbons: σ-bound carbons to M
        for Ca in G[M]:
            if elt(Ca) != "C":
                continue
            # β-carbons: σ-bound carbons to Cα (excluding M)
            for Cb in G[Ca]:
                if Cb == M or elt(Cb) != "C":
                    continue
                # X on β-carbon: σ-bound heteroatom neighbors of Cβ
                for X in G[Cb]:
                    if X in (Ca, ) or elt(X) not in hetero:
                        continue
                    yield (M, Ca, Cb, X)

# Beta hydride elimination (BHE) detector
def _has_same_H_CtoM_transfer(formed_pairs, broken_pairs) -> bool:
    """Return True if the SAME H atom appears in a broken C–H pair and a formed M–H pair."""
    # collect H atoms that left carbon (from broken C–H)
    h_from_ch = set()
    for a, b in broken_pairs:
        if elt(a) == "C" and elt(b) == "H":
            h_from_ch.add(b)
        elif elt(b) == "C" and elt(a) == "H":
            h_from_ch.add(a)

    # see if any of those H atoms formed a bond to a metal
    for a, b in formed_pairs:
        if elt(a) == "H" and is_metal(b) and a in h_from_ch:
            return True
        if elt(b) == "H" and is_metal(a) and b in h_from_ch:
            return True
    return False

def _detect_beta_heteroatom_elimination(rec: dict) -> Optional[str]:
    formed, broken = pairs_from_reactive(rec)
    # Anti-BHE precedence: if the SAME H moved C→M, let the BHE checker claim it.
    # comment these two lines if you want to include BHE

    #if _has_same_H_CtoM_transfer(formed, broken):
    #    return None

    # Quick screen: need at least one C–X σ broken with X in hetero set (X != H)
    has_CX_broken = False
    for a, b in broken:
        ea, eb = elt(a), elt(b)
        if ("C" in (ea, eb)):
            x = b if ea == "C" else a
            if elt(x) in HETERO_ELEMENTS:
                has_CX_broken = True
                break
    if not has_CX_broken:
        return None

    # Convert to sets for O(1) membership
    formed_set = {frozenset(p) for p in formed}
    # Dative-formed: present in product with order==0 and absent in reactant
    def _dat_formed(rec):
        rmap = _bond_order_map(rec, "reactant"); pmap = _bond_order_map(rec, "product")
        return {k for k,v in pmap.items() if v==0 and k not in rmap}

    dat_formed = _dat_formed(rec)

    broken_set = {frozenset(p) for p in broken}

    motif_iter = _reactant_M_Ca_Cb_X_motifs_allow_dat if ALLOW_DATIVE_ALPHA \
             else _reactant_M_Ca_Cb_X_motifs

    # Walk reactant motifs M–Cα–Cβ–X (σ bonds)
    for (M, Ca, Cb, X) in motif_iter(rec, HETERO_ELEMENTS):
    #for (M, Ca, Cb, X) in _reactant_M_Ca_Cb_X_motifs(rec, HETERO_ELEMENTS):
        # Require SAME X moves: Cβ–X broken and M–X formed
        if frozenset((Cb, X)) not in broken_set:
            #print("break1")
            continue
        if frozenset((M,  X)) not in formed_set and frozenset((M,X)) not in dat_formed:
            #print("break2")
            continue

        # α–β bond gains unsaturation (prefer explicit order, else saturation flip)
        if not (_bond_order_increase_to_double(rec, Ca, Cb) or _both_more_unsat(rec, Ca, Cb)):
            #print("break sat")
            continue
        print(f"Chosen Motif: M: {M}, Ca: {Ca}, Cb: {Cb}, X: {X}")

        # --- Electron-neutrality guard (keep your existing block) ---
        ig = rec.get("input_graphs") or {}
        react_atoms = (ig.get("reactant") or {}).get("atoms") or []
        prod_atoms  = (ig.get("product")  or {}).get("atoms")  or []
        e_before = _get_e(react_atoms, M)
        e_after  = _get_e(prod_atoms,  M)
        if e_before is not None and e_after is not None and e_before != e_after:
            continue  # likely OA/RE-type redox, not β-X

        # (Optional) TM soft exclusion: avoid M2–X → M–X transfers
        if any(is_metal(a) and a != M and frozenset((a, X)) in broken_set for a in [p for pair in broken for p in pair]):
            # Another metal lost X while M gained X → transmetalation pattern
            continue

        # If we reach here, we have a bona fide β-X motif + event
        required_pairs = {
            frozenset((Cb, X)),  # broken Cβ–X
            frozenset((M,  X)),  # formed M–X
        }
        rebuild_bond_changes_with_tags(rec, required_pairs)
        split_required_optional_pairs_inplace(rec, required_pairs)

        # Update explanation to reflect α/β topology
        alkene_note = " (Cα–Cβ becomes more unsaturated)"
        e_msg = ""
        if e_before is not None and e_after is not None:
            e_msg = f" Metal electrons: {e_before} → {e_after} (no change)."

        rec["deterministic"] = {
            "reaction_class": "beta_heteroatom_elimination",
            "explanation": (
                f"In reactant: {M}–Cα({Ca})–Cβ({Cb})–{X} σ motif. "
                f"Cβ–{X} breaks and {M}–{X} forms (same {X}){alkene_note}.{e_msg}"
            ),
        }
        replace_task_with_deterministic(rec)
        return "beta_heteroatom_elimination"

    return None


def determine_beta_heteroatom_elimination_inplace(rec: dict) -> Optional[dict]:
    return rec if _detect_beta_heteroatom_elimination(rec) else None

def main():
    ap = argparse.ArgumentParser(description="β-Heteroatom elimination checker (minimal, electron-neutral).")
    ap.add_argument("path", type=str)
    args = ap.parse_args()
    process_path(Path(args.path), determine_beta_heteroatom_elimination_inplace, prefix="BXHE")

if __name__ == "__main__":
    main()

