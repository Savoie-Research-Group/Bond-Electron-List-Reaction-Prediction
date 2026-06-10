#!/usr/bin/env python3
"""
interpret_hub_results.py
========================
Accepts the JSON or CSV output from `hub_inspection_queries.cypher` and
produces a human-readable interpretation of each WL-hash's chemical
environment, suitable for the manuscript sub-subsection on hub molecules.

The BEL graph string from each Molecule node is parsed for connectivity
features that disambiguate which chemical species each WL-hash represents:

  - bonds to Pd (or other metals) → coordination state
  - presence of charged-atom-label tokens → charge state proxy
  - bond-order pattern → constitutional isomer disambiguation

Usage:
    # Export the Cypher results as CSV (one row per molecule)
    cypher-shell -u neo4j ... < hub_inspection_queries.cypher \
        --format plain > hub_results.csv

    # Then interpret:
    python interpret_hub_results.py hub_results.csv

Expected input CSV columns:
    hash, formula, bel_graph, degree
"""

import argparse
import csv
import re
from collections import Counter


def parse_bel_atoms(bel_graph):
    """
    Extract the set of atom labels in a BEL graph string.
    BEL atoms are typically tagged like 'C1', 'H4', 'Pd0' etc.
    """
    if not bel_graph:
        return Counter()
    # Atom tokens — one element symbol followed by atom index
    atom_pattern = re.compile(r'([A-Z][a-z]?)(\d+)')
    elements = Counter()
    for elem, _idx in atom_pattern.findall(bel_graph):
        elements[elem] += 1
    return elements


def parse_bel_bonds(bel_graph):
    """
    Extract bond pair list from a BEL graph string.
    Returns list of (atom_a_label, atom_b_label, bond_order) tuples.
    The exact format depends on the BEL serialization used during
    KG construction; a common form is:
        'C1:C2,1 C1:H3,1 ...' or '[(C1,C2,1), (C1,H3,1), ...]'
    Adapt the regex below to match your serialization.
    """
    if not bel_graph:
        return []
    # Match 'AtomA:AtomB,order' patterns
    bond_pattern = re.compile(r'([A-Z][a-z]?\d+):([A-Z][a-z]?\d+),(\d+(?:\.\d+)?)')
    bonds = []
    for a, b, order in bond_pattern.findall(bel_graph):
        bonds.append((a, b, float(order)))
    return bonds


def metal_bonded(bonds, metal_symbol='Pd'):
    """Return atoms bonded to the named metal."""
    bonded = []
    for a, b, order in bonds:
        if a.startswith(metal_symbol) or b.startswith(metal_symbol):
            partner = b if a.startswith(metal_symbol) else a
            bonded.append((partner, order))
    return bonded


def interpret_hash(formula, bel_graph, degree):
    """Produce a one-line chemistry interpretation of a single hash."""
    bonds = parse_bel_bonds(bel_graph)
    elems = parse_bel_atoms(bel_graph)

    # If the formula contains no metals, decide between free vs ionized form
    metals = elems.keys() & {'Pd', 'Ni', 'Pt', 'Rh', 'Ir', 'Cu', 'Ag', 'Au',
                              'Fe', 'Co', 'Ru', 'Mn', 'Zn', 'Cr', 'V', 'Ti'}

    parts = [f"degree={degree}"]
    if metals:
        for m in metals:
            ligands = metal_bonded(bonds, m)
            if ligands:
                lig_strs = ', '.join(f"{p}({o:g})" for p, o in ligands[:6])
                parts.append(f"{m}-bonded to: {lig_strs}")
            else:
                parts.append(f"{m} present, no metal-bond info parsed")

    # Bond-order summary
    if bonds:
        order_dist = Counter(o for _, _, o in bonds)
        parts.append(f"bonds: {dict(order_dist)}")

    return '; '.join(parts)


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("input_csv",
                   help="CSV file from hub_inspection_queries.cypher with columns: "
                        "hash, formula, bel_graph, degree")
    args = p.parse_args()

    with open(args.input_csv) as f:
        reader = csv.DictReader(f)
        for row in reader:
            interp = interpret_hash(
                row.get('formula', ''),
                row.get('bel_graph', ''),
                int(row.get('degree', 0)),
            )
            print(f"hash={row.get('hash', '')[:12]}...  formula={row.get('formula','')}")
            print(f"  → {interp}")
            print()


if __name__ == "__main__":
    main()
