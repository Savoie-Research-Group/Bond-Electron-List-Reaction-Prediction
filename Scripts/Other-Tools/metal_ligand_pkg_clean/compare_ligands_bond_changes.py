# -*- coding: utf-8 -*-
"""Compare two XYZ structures:
1. report bond‑forming and bond‑breaking events (first → last)
2. report changes in ligands around every coordination centre (metals + optional metalloids)

This script merges the ligand‑extraction utilities the user already had with
new helpers for bond/composition comparison, keeping the JSON printing style
(CompactJSONEncoder) that shows flat lists on a single line.

Usage (from a shell):

    python compare_ligands_bond_changes.py finished_first.xyz finished_last.xyz

If no arguments are given it defaults to the same test filenames.
"""

from __future__ import annotations

from pathlib import Path
from collections import Counter
import json
import sys
from typing import List, Dict, Tuple, Set

from rdkit import Chem
from rdkit.Chem import rdDetermineBonds as rdb
from rdkit.Geometry import Point3D

###############################################################################
# Configuration                                                               #
###############################################################################

# default set = d‑ and f‑block metals plus the two metalloids you asked for
DEFAULT_CENTRES = {
    # 3d
    "Sc","Ti","V","Cr","Mn","Fe","Co","Ni","Cu","Zn",
    # 4d
    "Y","Zr","Nb","Mo","Tc","Ru","Rh","Pd","Ag","Cd",
    # 5d
    "La","Hf","Ta","W","Re","Os","Ir","Pt","Au","Hg",
    # 4f / 5f (optional – keep or remove as you like)
    "Ce","Pr","Nd","Sm","Eu","Gd","Tb","Dy","Ho","Er","Tm","Yb","Lu",
    "Th","Pa","U","Np","Pu","Am","Cm",
    # metalloids
    "B","Si", "Ge", "As", "Sb", "Te", "Po"
    # ── new: main‑group metals ─────────────────────────────────────────
    # Alkali (Group 1)
    "Li","Na","K","Rb","Cs","Fr",
    # Alkaline‑earth (Group 2)
    "Be","Mg","Ca","Sr","Ba","Ra",
    # p‑block / post‑transition (Groups 13‑15 metals)
    "Al","Ga","In","Tl","Sn","Pb","Bi"
}

###############################################################################
# XYZ → RDKit helpers                                                         #
###############################################################################

def _mol_from_xyz_block_fallback(block: str) -> Chem.Mol:
    """Return an RDKit Mol with 3‑D coords from an XYZ string (no bonding)."""
    lines = [l.strip() for l in block.strip().splitlines()]
    if len(lines) < 3:
        raise ValueError("XYZ block too short")
    try:
        n_atoms = int(lines[0])
    except ValueError as e:
        raise ValueError("First line must be atom count") from e
    if len(lines) < n_atoms + 2:
        raise ValueError("Atom count does not match number of coordinate lines")

    mol  = Chem.RWMol()
    conf = Chem.Conformer(n_atoms)
    for i in range(n_atoms):
        sym, x, y, z, *_ = lines[i + 2].split()
        idx = mol.AddAtom(Chem.Atom(sym))
        conf.SetAtomPosition(idx, Point3D(float(x), float(y), float(z)))
    mol.AddConformer(conf, assignId=True)
    return mol.GetMol()


def read_xyz_mol(xyz_file: str | Path, cov_factor: float = 1.25) -> Chem.Mol:
    """Load XYZ, perceive bonds with RDKit, and return sanitised Mol."""
    block = Path(xyz_file).read_text()
    try:
        mol: Chem.Mol | None = Chem.MolFromXYZBlock(block, sanitize=False)  # RDKit ≥ 2023.09
    except (AttributeError, TypeError):
        mol = None
    if mol is None:
        mol = _mol_from_xyz_block_fallback(block)

    # perceive connectivity
    if hasattr(rdb, "DetermineConnectivity"):
        rdb.DetermineConnectivity(mol, covFactor=cov_factor, charge=0)
    else:
        rdb.DetermineBonds(mol, covFactor=cov_factor, charge=0)

    Chem.SanitizeMol(mol, sanitizeOps=Chem.SanitizeFlags.SANITIZE_ADJUSTHS)
    return mol

###############################################################################
# Ligand extraction (from user's previous script, slightly embellished)       #
###############################################################################

def bfs_ligand(mol: Chem.Mol, centre_idx: int, root_idx: int) -> Set[int]:
    """Return the atom‑index set of one ligand reached through *root_idx*."""
    visited, stack, ligand = {centre_idx}, [root_idx], set()
    while stack:
        a = stack.pop()
        if a in visited:
            continue
        visited.add(a)
        ligand.add(a)
        stack.extend(b.GetOtherAtomIdx(a) for b in mol.GetAtomWithIdx(a).GetBonds())
    return ligand


def _formula(mol: Chem.Mol, idxs: Set[int]) -> str:
    pt = Chem.GetPeriodicTable()
    cnt = Counter(mol.GetAtomWithIdx(i).GetSymbol() for i in idxs)
    order = sorted(cnt.items(), key=lambda x: pt.GetAtomicNumber(x[0]))
    return "".join(f"{el}{'' if n == 1 else n}" for el, n in order)


def identify_all_ligands(
    xyz_file: str | Path,
    centres: Set[str] = DEFAULT_CENTRES,
    cov_factor: float = 1.25,
) -> List[Dict]:
    """Return ligand description for every metal / metalloid centre."""
    mol = read_xyz_mol(xyz_file, cov_factor)
    results = []

    for a in mol.GetAtoms():
        if a.GetSymbol() not in centres:
            continue
        c_idx = a.GetIdx()
        neighbours = [b.GetOtherAtomIdx(c_idx) for b in a.GetBonds()]

        ligands = []
        for root in neighbours:
            lig_set = bfs_ligand(mol, c_idx, root)
            ligands.append(
                {
                    "root_atom": mol.GetAtomWithIdx(root).GetSymbol(),
                    "root_idx": root,
                    # tag every index with its element symbol, e.g. "C36"
                    "atom_idxs": [
                        f"{mol.GetAtomWithIdx(i).GetSymbol()}{i}" for i in sorted(lig_set)
                    ],
                    "formula": _formula(mol, lig_set),
                }
            )

        results.append({
            "centre_idx": c_idx,
            "centre_sym": a.GetSymbol(),
            "ligands": ligands,
        })
    return results

###############################################################################
# Bond comparison                                                             #
###############################################################################

def _bond_set(mol: Chem.Mol) -> Set[Tuple[int, int]]:
    return {
        tuple(sorted((b.GetBeginAtomIdx(), b.GetEndAtomIdx()))) for b in mol.GetBonds()
    }


def _tag_atom(mol: Chem.Mol, idx: int) -> str:
    a = mol.GetAtomWithIdx(idx)
    return f"{a.GetSymbol()}{idx}"


def detect_bond_changes(first_xyz: str | Path, last_xyz: str | Path) -> Dict[str, List[Tuple[str, str]]]:
    """Return dict with keys 'formed' and 'broken' (lists of tagged pairs)."""
    mol1 = read_xyz_mol(first_xyz)
    mol2 = read_xyz_mol(last_xyz)

    formed_pairs = _bond_set(mol2) - _bond_set(mol1)
    broken_pairs = _bond_set(mol1) - _bond_set(mol2)

    formed = [( _tag_atom(mol2,i), _tag_atom(mol2,j) ) for i,j in formed_pairs]
    broken = [( _tag_atom(mol1,i), _tag_atom(mol1,j) ) for i,j in broken_pairs]
    return {"formed": formed, "broken": broken}

###############################################################################
# Ligand‑set comparison                                                       #
###############################################################################

def _lig_map(ligands: List[Dict]) -> Dict[int, Set[str]]:
    """Map root_idx → set(atom tag strings)."""
    return {lig["root_idx"]: set(lig["atom_idxs"]) for lig in ligands}

def _atom_to_root(tagged_ligs: Dict[int, Set[str]], mol: Chem.Mol) -> Dict[str, str]:
    """Map each atom tag → its ligand root tag (element+index)."""
    mapping: Dict[str, str] = {}
    for root_idx, atoms in tagged_ligs.items():
        rtag = _tag_atom(mol, root_idx)
        for at in atoms:
            mapping[at] = rtag
    return mapping

# ──────────────────────────────────────────────────────────────────────────────
# 1) root‑centric comparison (unchanged except for return keys)
# ──────────────────────────────────────────────────────────────────────────────
from collections import defaultdict
# ─── helper maps: root_tag → formula for first/last snapshot ────────────────
def _root_to_formula(ligs: List[Dict]) -> Dict[str, str]:
    return {f"{lig['root_atom']}{lig['root_idx']}": lig["formula"] for lig in ligs}

def _per_root_diff(
    first_mol: Chem.Mol,
    first_ligs: List[Dict],
    last_mol:  Chem.Mol,
    last_ligs: List[Dict],
) -> Dict[str, Dict[str, object]]:

    f_map = {lig["root_idx"]: set(lig["atom_idxs"]) for lig in first_ligs}
    l_map = {lig["root_idx"]: set(lig["atom_idxs"]) for lig in last_ligs}

    first_formula = {lig["root_idx"]: lig["formula"] for lig in first_ligs}
    last_formula  = {lig["root_idx"]: lig["formula"] for lig in last_ligs}

    #   look‑ups for root‑tag → formula
    root2form_f = _root_to_formula(first_ligs)   # before reaction
    root2form_l = _root_to_formula(last_ligs)    # after  reaction

    def _atom_to_root(tagged_ligs, mol):
        mapping = {}
        for root_idx, atoms in tagged_ligs.items():
            rtag = _tag_atom(mol, root_idx)
            for at in atoms:
                mapping[at] = rtag
        return mapping

    atoms_to_f = _atom_to_root(f_map, first_mol)
    atoms_to_l = _atom_to_root(l_map,  last_mol)

    out = {}
    for r in set(f_map) | set(l_map):
        f_atoms, l_atoms = f_map.get(r, set()), l_map.get(r, set())
        rtag = _tag_atom(first_mol if r in f_map else last_mol, r)

        # ── build fate with formulas in parentheses ------------------------
        parts = []
        if not f_atoms and l_atoms:
            parts.append("new ligand")
        elif f_atoms and not l_atoms:
            parts.append("eliminated ligand")

        for at in sorted(f_atoms - l_atoms):           # LOST atoms
            dest_root = atoms_to_l.get(at)
            if dest_root is None:
                parts.append(f"lost {at} to a separate molecule")
            else:
                form = root2form_f.get(dest_root) or root2form_l.get(dest_root, "?")
                parts.append(f"lost {at} to ligand {dest_root} ({form})")

        for at in sorted(l_atoms - f_atoms):           # GAINED atoms
            src_root = atoms_to_f.get(at)
            if src_root is None:
                parts.append(f"gained {at} from a separate molecule")
            else:
                form = root2form_f.get(src_root) or root2form_l.get(src_root, "?")
                parts.append(f"gained {at} from ligand {src_root} ({form})")

        fate = "; ".join(parts) or "unchanged"

        # formula change string
        ff = first_formula.get(r)
        lf = last_formula.get(r)
        chem_change = ff if ff == lf and ff is not None else f"{ff or 'None'} -> {lf or 'None'}"

        out[rtag] = {
            "first_atoms": f_atoms,
            "last_atoms":  l_atoms,
            "fate":        fate,
            "chemical_name_change": chem_change,
        }
    return out

# ──────────────────────────────────────────────────────────────────────────────
# 2) ligand‑centric aggregation   (fate lifted to ligand level)
# ──────────────────────────────────────────────────────────────────────────────
def compare_ligand_sets(
    first_mol: Chem.Mol,
    first_ligs: List[Dict],
    last_mol:  Chem.Mol,
    last_ligs: List[Dict],
) -> Dict[str, Dict[str, object]]:
    """
    Returns { formula_key : {
              "chemical_name_change": "...",
              "first_size":  int,
              "last_size":   int,
              "lost":  [...],
              "gained":[...],
              "roots": [root_tag, ...],
              "ligand_fates": { fate_str: [root_tag, ...], ... }
    } }
    """
    # atom sets by whole ligand
    first_atoms_by_formula = defaultdict(set)
    for lig in first_ligs:
        first_atoms_by_formula[lig["formula"]].update(lig["atom_idxs"])

    last_atoms_by_formula = defaultdict(set)
    for lig in last_ligs:
        last_atoms_by_formula[lig["formula"]].update(lig["atom_idxs"])

    all_formulas = set(first_atoms_by_formula) | set(last_atoms_by_formula)

    # root‑level detail (fate already contains ligand formulas)
    per_root = _per_root_diff(first_mol, first_ligs, last_mol, last_ligs)

    grouped: Dict[str, Dict[str, object]] = {}
    for formula in all_formulas:
        f_atoms = first_atoms_by_formula.get(formula, set())
        l_atoms = last_atoms_by_formula .get(formula, set())

        grouped[formula] = {
            "chemical_name_change": (formula if f_atoms and l_atoms
                                     else f"{formula if f_atoms else 'None'} -> {formula if l_atoms else 'None'}"),
            "first_size": len(f_atoms),
            "last_size":  len(l_atoms),
            "lost":  sorted(f_atoms - l_atoms),
            "gained": sorted(l_atoms - f_atoms),
            "roots": [],
            "ligand_fates": defaultdict(list)   # fate → [root_tags]
        }

    # attach roots + populate ligand_fates
    for root_tag, data in per_root.items():
        # Which formula does this root belong to now?
        first_form, last_form = data["chemical_name_change"].split(" -> ") \
            if " -> " in data["chemical_name_change"] else (data["chemical_name_change"], data["chemical_name_change"])
        formula_key = first_form if first_form != "None" else last_form

        lg = grouped[formula_key]
        lg["roots"].append(root_tag)
        lg["ligand_fates"][data["fate"]].append(root_tag)

        # make sure the ligand‑wide chem_name_change is set once
        lg["chemical_name_change"] = data["chemical_name_change"]

    # tidy up: convert defaultdicts to plain dict and sort lists
    for lg in grouped.values():
        lg["roots"].sort()
        lg["ligand_fates"] = {k: sorted(v) for k, v in lg["ligand_fates"].items()}

    return grouped

###############################################################################
# Compact JSON encoder (keep flat lists on one line)                          #
###############################################################################

class CompactJSONEncoder(json.JSONEncoder):
    def __init__(self, *args, **kwargs):
        kwargs.setdefault("indent", 2)
        super().__init__(*args, **kwargs)

    def _iterencode_list(self, lst, _indent_level):
        if all(not isinstance(el, (list, dict)) for el in lst):
            yield "[" + ", ".join(self.encode(el) for el in lst) + "]"
        else:
            yield from super()._iterencode_list(lst, _indent_level)

###############################################################################
# Command‑line interface                                                      #
###############################################################################

def main():
    first_xyz = sys.argv[1] if len(sys.argv) > 1 else "finished_first.xyz"
    last_xyz  = sys.argv[2] if len(sys.argv) > 2 else "finished_last.xyz"

    # ------------------------------------------------------------------
    # 0) build Mol objects once (same helper your ligand routine uses)
    # ------------------------------------------------------------------
    first_mol = read_xyz_mol(first_xyz)
    last_mol  = read_xyz_mol(last_xyz)

    # 1) bond changes
    bond_changes = detect_bond_changes(first_xyz, last_xyz)

    # 2) ligand structures
    first_all = identify_all_ligands(first_xyz)
    last_all  = identify_all_ligands(last_xyz)

    # merge by centre_idx
    centre_map_first = {_tag_atom(first_mol, d["centre_idx"]): d for d in first_all}
    centre_map_last  = {_tag_atom(last_mol,  d["centre_idx"]): d for d in last_all}
    all_centres = set(centre_map_first) | set(centre_map_last)

    ligand_diffs = {}
    for c in all_centres:
        first_ligs = centre_map_first.get(c, {}).get("ligands", [])
        last_ligs  = centre_map_last.get(c, {}).get("ligands", [])

        # ------------ FIXED CALL: pass the two mols as well ------------
        ligand_diffs[c] = compare_ligand_sets(
            first_mol, first_ligs,
            last_mol,  last_ligs
        )

    # dump combined report (keep your CompactJSONEncoder if desired)
    report = {
        "bond_changes": bond_changes,
        "ligand_changes": ligand_diffs,
    }
    json_format = "compact"
    if json_format == "pretty":
        json_str = json.dumps(report, cls=CompactJSONEncoder)
    else:  # compact
        json_str = json.dumps(
            report,
            cls=CompactJSONEncoder,
            indent=None,            # no line breaks
            separators=(",", ":")   # no spaces after commas / colons
        )
        
    json_str = json.dumps(report)
    write_output = False
    if write_output:                              # e.g.  -o result.json
        output_file = "./bond_ligand_changes.txt"
        Path(output_file).write_text(json_str, encoding="utf-8")
        print(f"[saved] {output_file}")
    else:
        print(json_str)


if __name__ == "__main__":
    main()

