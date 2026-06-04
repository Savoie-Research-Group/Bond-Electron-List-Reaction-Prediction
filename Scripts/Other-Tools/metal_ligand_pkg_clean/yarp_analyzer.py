
#!/usr/bin/env python3
from __future__ import annotations
import argparse, sys
from pathlib import Path
import csv, json
import numpy as np

from metal_ligand.yarp_helpers import silent_yarpecule, bond_state, labelled_matrix
from metal_ligand.payload import build_output_record, make_schema_comments, build_clean_payload
from metal_ligand.matrices import load_labelled_sections, swap_reactant_product
from metal_ligand.reverse import reverse_record

BOND_CSV_NAME = "yarp_bond_electron_matrices.csv"
ADJ_CSV_NAME  = "yarp_adjacency_matrices.csv"

def _append_matrix(csv_path: Path, label: str, matrix):
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with open(csv_path, "a", newline="") as fh:
        writer = csv.writer(fh); writer.writerow([label]); writer.writerows(matrix); writer.writerow([])

def _reset_csvs(bond_csv: Path, adj_csv: Path):
    for p in (bond_csv, adj_csv):
        with open(p, "w", newline=""): pass

def main():
    ap = argparse.ArgumentParser(description="YARP-Analyzer: writes deterministic_*.json and deterministic_*.clean.json")
    ap.add_argument("dir", nargs="?", default=".", help="Case folder (defaults to current directory)")
    args = ap.parse_args()

    base = Path(args.dir).resolve()
    first_xyz = base / "finished_first.xyz"
    last_xyz  = base / "finished_last.xyz"
    if not first_xyz.is_file() or not last_xyz.is_file():
        sys.exit(f"ERROR: required files not found in {base}: finished_first.xyz / finished_last.xyz")

    reactant_y = silent_yarpecule(first_xyz, canon=False)
    product_y  = silent_yarpecule(last_xyz,  canon=False)
    elements   = [e.capitalize() for e in reactant_y.elements]

    bond_csv = base / BOND_CSV_NAME
    adj_csv  = base / ADJ_CSV_NAME
    _reset_csvs(bond_csv, adj_csv)
    _append_matrix(bond_csv, "reactant", labelled_matrix(reactant_y.bond_mats[0], reactant_y.elements))
    _append_matrix(adj_csv,  "reactant", labelled_matrix(reactant_y.adj_mat,     reactant_y.elements))
    _append_matrix(bond_csv, "product",  labelled_matrix(product_y.bond_mats[0],  product_y.elements))
    _append_matrix(adj_csv,  "product",  labelled_matrix(product_y.adj_mat,      product_y.elements))

    adj_diff   = product_y.adj_mat - reactant_y.adj_mat
    rows, cols = np.nonzero(adj_diff)
    bond_changes = {"formed": [], "broken": []}
    reactive_atoms = set()
    for r, c in zip(rows, cols):
        if r <= c: continue
        formed = adj_diff[r, c] == 1
        event_key = "formed" if formed else "broken"
        before_state = bond_state(reactant_y.adj_mat[r, c], reactant_y.bond_mats[0][r, c])
        after_state  = bond_state(product_y.adj_mat[r, c],  product_y.bond_mats[0][r, c])
        bond_changes[event_key].append([f"{elements[r]}{r}", f"{elements[c]}{c}", f"{before_state} -> {after_state}"])
        reactive_atoms.update([r, c])

    before_bem = reactant_y.bond_mats[0]; after_bem = product_y.bond_mats[0]
    for i in range(before_bem.shape[0]):
        for j in range(i+1, before_bem.shape[1]):
            if int(reactant_y.adj_mat[i,j]) != 1 or int(product_y.adj_mat[i,j]) != 1:
                continue
            b = int(before_bem[i,j]); a = int(after_bem[i,j])
            if b == a: continue
            if b > 0 and a == 0:
                bond_changes["broken"].append([f"{elements[i]}{i}", f"{elements[j]}{j}", "sigma bond -> dative bond"])
            elif b == 0 and a > 0:
                bond_changes["formed"].append([f"{elements[i]}{i}", f"{elements[j]}{j}", "dative bond -> sigma bond"])

    # Saturation (optional in clean; kept only in full deterministic)
    def _max_bo(bem, idx):
        import numpy as _np
        row = _np.delete(bem[idx], idx)
        return int(row.max()) if row.size else 0
    elems_lower = [e.lower() for e in reactant_y.elements]
    order_changed_atoms = set()
    for i in range(before_bem.shape[0]):
        for j in range(i+1, before_bem.shape[1]):
            if int(before_bem[i,j]) != int(after_bem[i,j]):
                order_changed_atoms.update([i,j])
    atoms_for_saturation = sorted(reactive_atoms | order_changed_atoms)
    saturation = {}
    for idx in atoms_for_saturation:
        tag = f"{elems_lower[idx]}{idx}"
        mb, ma = _max_bo(before_bem, idx), _max_bo(after_bem, idx)
        saturation[tag] = {
            "before": "unsaturated" if mb > 1 else "saturated",
            "after":  "unsaturated" if ma > 1 else "saturated",
            "max_bond_order_before": mb,
            "max_bond_order_after":  ma,
        }

    METALS = {
        "Li","Na","K","Rb","Cs","Fr","Be","Mg","Ca","Sr","Ba","Ra",
        "Sc","Ti","V","Cr","Mn","Fe","Co","Ni","Cu","Zn",
        "Y","Zr","Nb","Mo","Tc","Ru","Rh","Pd","Ag","Cd",
        "La","Hf","Ta","W","Re","Os","Ir","Pt","Au","Hg",
        "Ce","Pr","Nd","Pm","Sm","Eu","Gd","Tb","Dy","Ho","Er","Tm","Yb","Lu",
        "Th","Pa","U","Np","Pu","Am","Cm","Bk","Cf","Es","Fm","Md","No","Lr",
        "B","Si","Ge","As","Sb","Te","Po","Al","Ga","In","Sn","Tl","Pb","Bi"
    }
    metal_electron_change = {}
    for i, sym in enumerate(elements):
        if sym in METALS:
            metal_electron_change[f"{sym}{i}"] = {
                "before": int(before_bem[i,i]),
                "after":  int(after_bem[i,i]),
            }

    record = {
        "bond_changes": bond_changes,
        "reactive_atom_saturation": saturation,
        "metal_electron_change": metal_electron_change,
    }

    adj_sections = load_labelled_sections(adj_csv)
    be_sections  = load_labelled_sections(bond_csv)

    forward_payload = build_output_record(
        base_rec=record,
        rxn_class="Unprocessed",
        explanation="Unprocessed",
        adj_sections=adj_sections,
        be_sections=be_sections,
        add_schema_comments=True,
        direction_note="Forward"
    )
    reverse_payload = build_output_record(
        base_rec=reverse_record(record),
        rxn_class="Unprocessed",
        explanation="Unprocessed",
        adj_sections=swap_reactant_product(adj_sections),
        be_sections=swap_reactant_product(be_sections),
        add_schema_comments=True,
        direction_note="Reverse"
    )
    #(base / "deterministic_forward.json").write_text(json.dumps(forward_payload, indent=2))
    #(base / "deterministic_reverse.json").write_text(json.dumps(reverse_payload, indent=2))
    #print("✓ Wrote deterministic_forward.json and deterministic_reverse.json")

    # Build index-based bond change lists for *.clean.json
    def _label_to_index(lbl):
        i = len(lbl)
        while i > 0 and lbl[i-1].isdigit():
            i -= 1
        try:
            return int(lbl[i:])
        except Exception:
            return None
    bond_changes_idx = {"formed": [], "broken": []}
    for kind in ("formed","broken"):
        for a,b,*rest in bond_changes[kind]:
            ia = _label_to_index(a); ib = _label_to_index(b)
            if ia is None or ib is None:
                continue
            i, j = (ia, ib) if ia < ib else (ib, ia)
            bond_changes_idx[kind].append([i, j])

    # Write *.clean.json
    # Write *.clean.json with label-string ids and reactive info
    forward_clean = build_clean_payload(
        source=str((base / "deterministic_forward.json").as_posix()),
        reaction_class="Unprocessed",
        adj_sections=adj_sections,
        be_sections=be_sections,
        direction_note="Forward"
    )
    reverse_clean = build_clean_payload(
        source=str((base / "deterministic_reverse.json").as_posix()),
        reaction_class="Unprocessed",
        adj_sections=swap_reactant_product(adj_sections),
        be_sections=swap_reactant_product(be_sections),
        direction_note="Reverse"
    )
    '''
    forward_clean = build_clean_payload(
        bond_changes_idx=bond_changes_idx,
        adj_sections=adj_sections,
        be_sections=be_sections,
        direction_note="Forward"
    )
    reverse_clean = build_clean_payload(
        bond_changes_idx={"formed": bond_changes_idx["broken"], "broken": bond_changes_idx["formed"]},
        adj_sections=swap_reactant_product(adj_sections),
        be_sections=swap_reactant_product(be_sections),
        direction_note="Reverse"
    )
    '''
    (base / "deterministic_forward.clean.json").write_text(json.dumps(forward_clean, indent=2))
    (base / "deterministic_reverse.clean.json").write_text(json.dumps(reverse_clean, indent=2))
    print("✓ Wrote deterministic_forward.clean.json and deterministic_reverse.clean.json")

if __name__ == "__main__":
    main()

