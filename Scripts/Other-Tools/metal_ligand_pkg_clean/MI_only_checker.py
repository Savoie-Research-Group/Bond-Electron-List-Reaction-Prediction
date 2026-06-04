#!/usr/bin/env python3
from __future__ import annotations
import argparse
from typing import Optional, Tuple, List, Set, Dict
from pathlib import Path
import sys
import json

# ---------------------------------------------------------------------
# Existing helpers from your rxnclass helper library
# ---------------------------------------------------------------------
from rxnclass_helper import (
    elt, pairs_from_reactive,
    replace_task_with_deterministic, process_path,
    _idx_label_maps,                    # map "C33" -> index, etc.
    max_sigma_order_by_atom,            # returns per-atom max σ order (reactant/product)
    rebuild_bond_changes_with_tags,
    split_required_optional_pairs_inplace,
)

def _is_h(atom_id: str) -> bool:
    return atom_id.startswith("H")

from metal_ligand.labels import is_metal
from rxnclass_helper import _get_e
# ---------------------------------------------------------------------
# Optional: import ligand utilities from your legacy script
# (works even if that file lives next to this checker)
# ---------------------------------------------------------------------
_identify_all_ligands = None
_per_root_diff = None
_compare_ligand_sets = None

# add to globals near the other placeholders
_tag_atom = None

def _try_import_ligand_utils():
    global _identify_all_ligands, _per_root_diff, _compare_ligand_sets, _read_xyz_mol, _tag_atom
    if _identify_all_ligands is not None:
        return
    try:
        here = Path(__file__).resolve().parent
        if str(here) not in sys.path:
            sys.path.append(str(here))
        import compare_ligands_bond_changes as L

        _identify_all_ligands = getattr(L, "identify_all_ligands", None)
        _per_root_diff       = getattr(L, "_per_root_diff", None)
        _compare_ligand_sets = getattr(L, "compare_ligand_sets", None)
        _read_xyz_mol        = getattr(L, "read_xyz_mol", None)
        _tag_atom            = getattr(L, "_tag_atom", None)
    except Exception:
        _identify_all_ligands = None
        _per_root_diff       = None
        _compare_ligand_sets = None
        _read_xyz_mol        = None
        _tag_atom            = None

# How aggressively to merge roots into one ligand unit (by atom-set overlap)
_UNIT_JACCARD_THRESH = 0.85  # tweakable

def _jaccard(a: set, b: set) -> float:
    if not a and not b: 
        return 1.0
    return len(a & b) / float(len(a | b) or 1)

def _normalize_ligands_for_centre(ligs: list[dict]) -> list[dict]:
    """
    Merge multiple 'root' entries that actually belong to the same ligand.
    Input 'ligs' items look like:
       {"root_atom": "C", "root_idx": 33, "atom_idxs": [ ... ], "formula": "..."}
    Output = list of ligand *units*:
       {"atoms": set(tagged_ids), "roots": ["C33","O14",...], "denticity": int, "formula_votes": Counter}
    """
    # Group by raw atom-idx set first (fast path)
    by_exact: dict[frozenset, dict] = {}
    for lig in (ligs or []):
        aset = frozenset(lig["atom_idxs"])
        unit = by_exact.get(aset)
        if unit is None:
            unit = {
                "atoms_idx": set(aset),
                "roots": [],
                "formula_votes": {},
            }
            by_exact[aset] = unit
        rtag = f'{lig["root_atom"]}{lig["root_idx"]}'
        unit["roots"].append(rtag)
        f = lig.get("formula")
        if f:
            unit["formula_votes"][f] = unit["formula_votes"].get(f, 0) + 1

    units = list(by_exact.values())
    # Merge near-duplicates (slightly different atom sets for the same chelate)
    changed = True
    while changed:
        changed = False
        merged: list[dict] = []
        used = [False]*len(units)
        for i,u in enumerate(units):
            if used[i]: 
                continue
            acc = {
                "atoms_idx": set(u["atoms_idx"]),
                "roots": list(u["roots"]),
                "formula_votes": dict(u["formula_votes"]),
            }
            used[i] = True
            for j,v in enumerate(units):
                if used[j] or j == i: 
                    continue
                if _jaccard(acc["atoms_idx"], v["atoms_idx"]) >= _UNIT_JACCARD_THRESH:
                    acc["atoms_idx"] |= v["atoms_idx"]
                    acc["roots"].extend(v["roots"])
                    for k,cnt in v["formula_votes"].items():
                        acc["formula_votes"][k] = acc["formula_votes"].get(k,0) + cnt
                    used[j] = True
                    changed = True
            merged.append(acc)
        units = merged

    # Finalise: compute denticity, convert idx→tag if possible
    for u in units:
        u["denticity"] = len(sorted(set(u["roots"])))
        # If we can tag atoms now, do so (nice for A/B membership tests)
        u["atoms_tag"] = None
    return units

def _build_centre_unit_map(xyz_path: Path) -> dict[int, dict]:
    """
    Returns: centre_idx -> { "sym": str, "units": [ {atoms_idx,set; atoms_tag,set|None; roots,[...]; denticity:int} ] }
    """
    _try_import_ligand_utils()
    if _identify_all_ligands is None:
        return {}
    centres = _identify_all_ligands(xyz_path)  # list of {"centre_idx","centre_sym","ligands":[...]}
    out = {}
    for c in centres or []:
        cid = c["centre_idx"]
        units = _normalize_ligands_for_centre(c.get("ligands") or [])
        out[cid] = {"sym": c["centre_sym"], "units": units}
    # Try to add tagged atoms if RDKit loader is available
    try:
        if _read_xyz_mol and _tag_atom:
            mol = _read_xyz_mol(xyz_path)
            for c in out.values():
                for u in c["units"]:
                    u["atoms_tag"] = { _tag_atom(mol, i) for i in u["atoms_idx"] }
    except Exception:
        pass
    return out
# ---------------------------------------------------------------------
# Quick CH-transfer motif: same H is in exactly one formed C–H and one broken X–H
# ---------------------------------------------------------------------
def _has_ch_transfer_motif(formed: List[Tuple[str,str]], broken: List[Tuple[str,str]]) -> Tuple[bool, str, str, str]:
    """
    Return (True, H, X, C) if a proton shuttle is present (formed C–H and broken X–H
    with the SAME H), where X is not a metal. Otherwise (False, "", "", "").
    """
    # normalize as unordered frozensets for quick lookups
    def _norm(a,b): return (a,b) if a < b else (b,a)

    broken_H = {}
    for a,b in broken:
        if _is_h(a) and not is_metal(b):
            broken_H[a] = b
        elif _is_h(b) and not is_metal(a):
            broken_H[b] = a

    for a,b in formed:
        if _is_h(a) and not is_metal(b):
            H, C = a, b
        elif _is_h(b) and not is_metal(a):
            H, C = b, a
        else:
            continue

        X = broken_H.get(H)
        if X and X != C:
            # one formed C–H with same H, and broken X–H with X!=metal
            return True, H, X, C

    return False, "", "", ""

# ---------------------------------------------------------------------
# Hydrometallation allowance: if formed pair contains H, require M–H broken
# ---------------------------------------------------------------------
def _requires_mh_break_if_h_forms(formed_pair: Tuple[str,str], broken: List[Tuple[str,str]]) -> bool:
    """Return True if formed pair has H and there is NO broken M–H (→ block MI)."""
    a,b = formed_pair
    if _is_h(a) or _is_h(b):
        # Look for any broken metal–H
        for x,y in broken:
            if (_is_h(x) and is_metal(y)) or (_is_h(y) and is_metal(x)):
                return False  # M–H broken present → allow hydrometallation
        return True  # No M–H break → block MI
    return False

def _build_centre_ligand_map(xyz_path: Path):
    """
    Returns: dict[centre_idx] -> {
        "sym": <metal symbol>,
        "ligands": [
            {"root_tag": f"{lig['root_atom']}{lig['root_idx']}",
             "atoms": set(lig["atom_idxs"])}
        ]
    }
    """
    _try_import_ligand_utils()
    if _identify_all_ligands is None:
        return {}
    centres = _identify_all_ligands(xyz_path)  # list of {"centre_idx","centre_sym","ligands":[...]}
    out = {}
    for c in centres or []:
        cid = c["centre_idx"]
        out[cid] = {
            "sym": c["centre_sym"],
            "ligands": [
                {
                    "root_tag": f'{lig["root_atom"]}{lig["root_idx"]}',
                    "atoms": set(lig["atom_idxs"]),
                }
                for lig in (c.get("ligands") or [])
            ],
        }
    return out


def _find_lig_id(atom_tag: str, lig_list: list[dict]) -> str | None:
    """Return root_tag of the ligand that contains atom_tag, else None."""
    for lig in lig_list:
        if atom_tag in lig["atoms"]:
            return lig["root_tag"]
    return None

def _is_reverse_record(rec: dict) -> bool:
    """
    Heuristically detect if this deterministic record is the *reverse* orientation.
    Tries several common markers; safe no-ops if absent.
    """
    # filename/path hint
    try:
        src = str(rec.get("source", "")).lower()
    except Exception:
        src = ""
    if "reverse" in src:
        return True

    # explicit flags sometimes present
    if isinstance(rec.get("is_reverse"), bool) and rec["is_reverse"]:
        return True

    # nested direction fields (varies across pipelines)
    def _get(d, *ks):
        for k in ks:
            if not isinstance(d, dict) or k not in d:
                return None
            d = d[k]
        return d

    for ks in [("direction",),
               ("deterministic", "direction"),
               ("task", "direction")]:
        v = _get(rec, *ks)
        if isinstance(v, str) and v.lower().startswith("rev"):
            return True

    return False

def _find_unit_id_with_atom(tag: str, units: list[dict]) -> int | None:
    for k, u in enumerate(units):
        ats_tag = u.get("atoms_tag")
        if ats_tag is not None:
            if tag in ats_tag:
                return k
        else:
            ats_idx = u.get("atoms_idx", set())
            # NEW: handle string-tag sets like {"C37","H38",...}
            if tag in ats_idx:
                return k
            # Existing numeric fallback:
            try:
                idx = int(''.join(ch for ch in tag if ch.isdigit()))
            except Exception:
                idx = None
            if idx is not None and idx in ats_idx:
                return k
    return None

# ---------------------------------------------------------------------
# Ligand-transfer evidence using your legacy utilities (preferred)
# ---------------------------------------------------------------------
def _ligand_transfer_evidence(rec: dict, formed_pair: tuple[str, str]) -> tuple[bool, str]:
    """
    Confirm MI using *unit-level* ligand evidence (robust to multi-dentate ligands):
      ✓ Fusion: two distinct units carrying A and B (reactant) become one unit (product).
      ✓ Count drop: number of units around the relevant metal decreases.
    """
    _try_import_ligand_utils()
    if _identify_all_ligands is None:
        return False, "Ligand utilities not available."

    # Locate snapshots + respect reverse orientation
    src = Path(rec.get("source", "")).resolve()
    root = src.parent if src.suffix else Path(src)
    first = root / "finished_first.xyz"
    last  = root / "finished_last.xyz"
    if _is_reverse_record(rec):
        first, last = last, first

    if not first.exists() or not last.exists():
        return False, "Missing finished_first.xyz / finished_last.xyz."

    first_units = _build_centre_unit_map(first)  # centre_idx -> {sym, units:[...]}
    last_units  = _build_centre_unit_map(last)
    if not first_units or not last_units:
        return False, "No ligand unit maps available."

    A, B = formed_pair
    heavy = B if not B.startswith("H") else A
    if heavy.startswith("H"):
        # C–H is handled by hydrometallation guard elsewhere
        return False, "Formed pair is C–H without heavy-group migration."

    print(first_units)
    print(last_units)
    # Find candidate metals whose unit spheres contain A or B in the reactant.
    candidate = []
    for cid, cent in first_units.items():
        units_f = cent["units"]
        print(A, B)
        ua = _find_unit_id_with_atom(A, units_f)
        ub = _find_unit_id_with_atom(B, units_f)
        if ua is not None or ub is not None:
            candidate.append((cid, ua, ub))

    if not candidate:
        return False, "No metal centre contains formed-pair atoms among its ligand units."

    # Evaluate each candidate centre for unit fusion or count drop.
    for cid, ua, ub in candidate:
        units_f = first_units[cid]["units"]
        units_l = (last_units.get(cid) or {}).get("units", [])

        # Fusion: both present in reactant in *different* units, and in product a single unit contains both A and B.
        fusion_ok = (ua is not None and ub is not None and ua != ub) and any(
            (_find_unit_id_with_atom(A, units_l) == k and _find_unit_id_with_atom(B, units_l) == k)
            for k in range(len(units_l))
        )

        # Count drop: fewer ligand *units* after reaction.
        count_drop_ok = len(units_l) < len(units_f)

        if fusion_ok or count_drop_ok:
            reasons = []
            if fusion_ok:
                reasons.append("two ligand units (reactant) fuse into one unit (product)")
            if count_drop_ok:
                reasons.append(f"unit count decreases ({len(units_f)} → {len(units_l)})")
            msg = f"{' and '.join(reasons)} around metal centre idx {cid}"
            return True, msg

    return False, "No ligand-unit fusion or unit-count decrease detected."

# ---------------------------------------------------------------------
# Topology fallback if ligand utils are missing:
#   Require explicit M–R broken and formed C*–R (R non-H), with C* part of π-bond that drops.
#   (You already have the unsat→sat gate; this just checks the migration triangle.)
# ---------------------------------------------------------------------
def _migration_triangle_fallback(rec: dict, formed_pair: Tuple[str,str], broken: List[Tuple[str,str]]) -> Tuple[bool, str]:
    A,B = formed_pair
    # The MI witness must be X–Y (non-metals). If a metal is involved, this isn’t the witness bond.
    if is_metal(A) or is_metal(B):
        return False, "Formed pair involves a metal; MI witness must be an X–Y σ-bond."
    # Identify heavy R and carbon C*
    if _is_h(A) and _is_h(B):
        return False, "Formed pair is H–H (not MI)."
    if _is_h(A):
        R, Cstar = B, A  # R is heavy, C* might be H here; reject below
    elif _is_h(B):
        R, Cstar = A, B
    else:
        # no H involved
        R, Cstar = (A, B) if A.startswith(("C","N","O")) else (B, A)

    if _is_h(R):
        return False, "No heavy migrating group detected."

    # Need a broken M–R (same R)
    m_r_broken = any((is_metal(x) and y == R) or (is_metal(y) and x == R) for x,y in broken)
    if not m_r_broken:
        return False, "No broken M–R found in this step."

    return True, "Broken M–R and formed C*–R present (fallback migration triangle)."

import re

def _parse_order_change(s: str) -> tuple[int | None, int | None]:
    """Parse '1 -> 0' / 'NaN -> 1' into ints/None."""
    m = re.match(r"\s*(NaN|-?\d+)\s*->\s*(NaN|-?\d+)\s*$", str(s))
    if not m:
        return None, None
    def _co(tok: str) -> int | None:
        return None if tok == "NaN" else int(tok)
    return _co(m.group(1)), _co(m.group(2))

def _collect_sigma_weaken_pairs(rec: dict) -> tuple[set[frozenset[str]], set[frozenset[str]]]:
    """
    Returns:
      broken_sigma  = {(X,Y)} for sigma breaks (from rec bond_changes 'broken')
      sigma_to_dat  = {(X,Y)} for 1 -> 0 in bond_order_changes
    """
    broken_sigma: set[frozenset[str]] = set()
    sigma_to_dat: set[frozenset[str]] = set()

    # 1) sigma-broken pairs (your pipeline's 'broken' is σ: 1 -> NaN)

    tp = (rec.get("target") or {})
    for item in (tp.get("reactive_pairs") or []):
        if isinstance(item, (list, tuple)) and len(item) >= 3:
            i, j, chg = item[0], item[1], item[2]
        elif isinstance(item, dict):
            i, j, chg = item.get("i"), item.get("j"), item.get("change")
        else:
            continue
        frm, to = _parse_order_change(chg)  # e.g., "1 -> NaN"
        if frm is not None and frm >= 1 and to is None:
            broken_sigma.add(frozenset((str(i), str(j))))

    # 2) σ→dative (1 -> 0) from bond_order_changes (tolerate multiple locations/keys)
    boc_list = (rec.get("reactive_pairs")
                or rec.get("target", {}).get("reactive_pairs")
                or [])
    for item in boc_list:
        # supports either ["C21","Au33","1 -> 0"] or {"i":"C21","j":"Au33","change":"1 -> 0"}
        if isinstance(item, (list, tuple)) and len(item) >= 3:
            i, j, chg = item[0], item[1], item[2]
        elif isinstance(item, dict):
            i, j, chg = item.get("i"), item.get("j"), item.get("change")
        else:
            continue
        frm, to = _parse_order_change(chg)
        if frm == 1 and to == 0:
            sigma_to_dat.add(frozenset((str(i), str(j))))
    return broken_sigma, sigma_to_dat

def _choose_migrating_atom(a: str, b: str, ra: int, pa: int, rb: int, pb: int,
                           broken_sigma: set[frozenset[str]],
                           sigma_to_dat: set[frozenset[str]]) -> str | None:
    """
    Decide which atom is the migrating group R.
    Heuristics:
      1) If exactly one side shows unsat→sat, the *other* side is R.
      2) Otherwise, prefer the atom that has an M–R weaken pair (broken or 1→0).
    """
    a_unsat2sat = (ra > 1 and pa == 1)
    b_unsat2sat = (rb > 1 and pb == 1)
    if a_unsat2sat ^ b_unsat2sat:  # xor
        return b if a_unsat2sat else a

    # if ambiguous, see which has a metal weaken partner
    for R in (a, b):
        for p in broken_sigma | sigma_to_dat:
            if R in p:
                other = next(iter(p - {R}))
                if is_metal(other):
                    return R
    # give up (rare)
    return None

def _find_metal_partner_for_R(R: str,
                              broken_sigma: set[frozenset[str]],
                              sigma_to_dat: set[frozenset[str]]) -> tuple[str | None, str | None]:
    """
    Find a metal M such that M–R is weakened:
      - in broken (σ -> off), or
      - in order changes (1 -> 0).
    Returns (M, kind) where kind in {"broken", "sigma->dative"}.
    """
    for p in broken_sigma:
        if R in p:
            other = next(iter(p - {R}))
            if is_metal(other):
                return other, "broken"
    for p in sigma_to_dat:
        if R in p:
            other = next(iter(p - {R}))
            if is_metal(other):
                return other, "sigma->dative"
    return None, None

# ---------------------------------------------------------------------
# Main detector
# ---------------------------------------------------------------------
def _detect_migratory_insertion(rec: dict) -> Optional[str]:
    # Extract formed/broken pairs
    formed, broken = pairs_from_reactive(rec)  # list[tuple[str,str]] each
    if not formed:
        return None

    # --- 0) Fast reject: CH transfer motif (PDM/CMD-like) must NOT be MI
    ch_like, H, X, C = _has_ch_transfer_motif(formed, broken)
    if ch_like:
        print(ch_like)
        # allow hydrometallation only if M–H is broken and formed pair contains H; handled later per-pair
        # but as a global prefilter, we skip pure CH/PDM
        return None

    # --- 1) Compute unsat/sat by per-atom max σ (uses your helper)
    #idx2label, label2idx = _idx_label_maps(rec)
    react_max = max_sigma_order_by_atom(rec, "reactant")
    prod_max  = max_sigma_order_by_atom(rec, "product")

    # --- 2) Evaluate each formed pair as a *candidate* (don’t decide yet)
    for a, b in formed:
        # Only consider X–Y (non-metal–non-metal) as the MI witness bond.
        # Metal–X (M–X) formed bonds are not candidates for the unsat→sat test.
        if is_metal(a) or is_metal(b):
            continue

        ra = react_max.get(a, 1)
        rb = react_max.get(b, 1)
        pa = prod_max.get(a, 1)
        pb = prod_max.get(b, 1)

        print(f"a: {a}, ra: {ra}, pa: {pa}")
        print(f"b: {b}, rb: {rb}, pb: {pb}")

        # Apply unsat→sat ONLY to this X–Y formed bond:
        if (ra > 1 and pa == 1) or (rb > 1 and pb == 1):
            print("Passes saturation check")
            # 2a) If H participates in formed pair, require a broken M–H (hydrometallation).
            if _requires_mh_break_if_h_forms((a, b), broken):
                continue

            # 2b) Ligand evidence (fusion / unit-count drop) on the metal sphere
            ok, msg = _ligand_transfer_evidence(rec, (a, b))
            print(ok); print(msg)
            if not ok:
                ok2, msg2 = _migration_triangle_fallback(rec, (a, b), broken)
                if not ok2:
                    continue
                msg = msg2

            # --- Build required pairs: (X–Y) formed AND (M–R) weakened/broken ---
            broken_sigma, sigma_to_dat = _collect_sigma_weaken_pairs(rec)
            print(f"broken_sigma: {broken_sigma}")
            print(f"sigma_to_dat: {sigma_to_dat}")
            # choose migrating atom R from this X–Y pair (a,b)
            R = _choose_migrating_atom(a, b, ra, pa, rb, pb, broken_sigma, sigma_to_dat)
            if R is None:
                continue

            M, weaken_kind = _find_metal_partner_for_R(R, broken_sigma, sigma_to_dat)
            print(f"R: {R}, M: {M}")
            if M is None:
                # Require at least one M–R weaken event (σ break or 1→0) for MI
                continue

            # --- Electron-count guard (no redox allowed for MI) ---
            ig = rec.get("input_graphs") or {}
            react_atoms = (ig.get("reactant") or {}).get("atoms") or []
            prod_atoms  = (ig.get("product")  or {}).get("atoms")  or []

            e_before = _get_e(react_atoms, M)
            e_after  = _get_e(prod_atoms,  M)

            # If both present and different → oxidation/reduction, not MI
            if e_before is not None and e_after is not None and e_before != e_after:
                continue

            required_pairs: Set[frozenset[str]] = {
                frozenset((a, b)),      # required = formed X–Y σ-bond (the MI witness)
                frozenset((M, R)),      # required = weakened/broken M–R in the same step
            }
            rebuild_bond_changes_with_tags(rec, required_pairs)
            split_required_optional_pairs_inplace(rec, required_pairs)

            weaken_txt = "M–R broken" if weaken_kind == "broken" else "M–R σ→dative"
            rec["deterministic"] = {
                "reaction_class": "migratory_insertion",
                "explanation": (
                    f"{a} or {b} was unsaturated (max σ>1) → both saturated (σ=1) by forming {elt(a)}–{elt(b)}; "
                    f"+ {weaken_txt} on {M}–{R} → migratory insertion. {msg}"
                ),
            }
            replace_task_with_deterministic(rec)
            return "migratory_insertion"

        return None

def determine_migratory_insertion_inplace(rec: dict) -> Optional[dict]:
    return rec if _detect_migratory_insertion(rec) else None

def main():
    ap = argparse.ArgumentParser(description="Migratory insertion checker (single-file).")
    ap.add_argument("path", type=str)
    args = ap.parse_args()
    process_path(Path(args.path), determine_migratory_insertion_inplace, prefix="MI")

if __name__ == "__main__":
    main()

