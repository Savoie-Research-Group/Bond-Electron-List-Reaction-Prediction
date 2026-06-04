#!/usr/bin/env python3
"""
wl_hash.py

Weisfeiler-Leman graph hashing for molecular identity.

Computes a canonical hash for a molecular graph that is invariant to atom
index permutation. Two molecules produce the same hash if and only if they
have the same topology, elements, bond orders, and valence electrons.

Usage as module:
    from wl_hash import wl_hash_from_atoms_bonds, wl_hash_from_bel

    # From atoms/bonds dicts (same format as input JSONL)
    h = wl_hash_from_atoms_bonds(atoms, bonds)

    # From compressed adjacency list string (BEL)
    h = wl_hash_from_bel("C0-C1=,H2,H3 C1-O4/4")

Usage as CLI:
    # Hash each entry in a JSONL (dual-graph format)
    python wl_hash.py input.jsonl

    # Find duplicates
    python wl_hash.py input.jsonl --find-duplicates

    # Hash a raw BEL string
    python wl_hash.py --bel "C0-C1=,H2,H3 C1-O4/4"
"""

import hashlib
import json
import re
import argparse
from pathlib import Path
from collections import defaultdict, Counter
from typing import List, Dict, Tuple, Optional, Set


# =============================================================================
# Core WL Hash
# =============================================================================

def _det_hash(obj) -> int:
    """Deterministic hash (Python's hash() is randomized per session)."""
    return int(hashlib.md5(str(obj).encode()).hexdigest(), 16)


def wl_hash(atoms: List[str],
            elements: Dict[str, str],
            valences: Dict[str, int],
            adj: Dict[str, List[Tuple[str, int]]],
            rounds: int = 6) -> str:
    """
    Compute Weisfeiler-Leman hash for a molecular graph.

    Args:
        atoms: List of atom IDs (e.g., ['C0', 'C1', 'O2', ...])
        elements: {atom_id: element_symbol} (e.g., {'C0': 'C', 'O2': 'O'})
        valences: {atom_id: valence_electrons} (e.g., {'O2': 4})
        adj: {atom_id: [(neighbor_id, bond_order), ...]}
        rounds: Number of WL refinement rounds (default 6)

    Returns:
        Hex string hash (sha256, 16 chars)
    """
    # Round 0: initial label = (element, valence)
    labels = {}
    for atom in atoms:
        elem = elements.get(atom, 'X')
        val = valences.get(atom, 0)
        labels[atom] = _det_hash((elem, val))

    # Iterative refinement
    for _ in range(rounds):
        new_labels = {}
        for atom in atoms:
            neighbor_sig = tuple(sorted(
                (labels[nb], bo) for nb, bo in adj.get(atom, [])
            ))
            new_labels[atom] = _det_hash((labels[atom], neighbor_sig))
        labels = new_labels

    # Final: sorted multiset of all atom labels → canonical fingerprint
    fingerprint = tuple(sorted(labels.values()))
    return hashlib.sha256(str(fingerprint).encode()).hexdigest()[:16]


# =============================================================================
# From atoms/bonds dicts (raw JSONL format)
# =============================================================================

def wl_hash_from_atoms_bonds(atoms: List[Dict], bonds: List[Dict],
                              rounds: int = 6) -> str:
    """
    Compute WL hash from atoms/bonds format (same as input_graphs).

    Args:
        atoms: [{"id": "C0", "el": "C", "e": 0}, ...]
        bonds: [{"i": "C0", "j": "C1", "order": 1}, ...]
        rounds: WL refinement rounds

    Returns:
        Hex hash string
    """
    atom_ids = [a['id'] for a in atoms]
    elements = {a['id']: a['el'] for a in atoms}
    valences = {a['id']: int(a.get('e', 0)) for a in atoms}

    adj = defaultdict(list)
    for bond in bonds:
        i, j = bond['i'], bond['j']
        order = bond.get('order', 1)
        if order is None:
            order = 0
        adj[i].append((j, order))
        adj[j].append((i, order))

    return wl_hash(atom_ids, elements, valences, adj, rounds)


# =============================================================================
# From BEL string (compressed adjacency list)
# =============================================================================

def _extract_element(atom_id: str) -> str:
    """Extract element from atom ID: 'Fe28' -> 'Fe'"""
    match = re.match(r'([A-Za-z]+)', atom_id)
    return match.group(1) if match else 'X'


def parse_bel_to_graph(bel_str: str) -> Tuple[List[str], Dict[str, str],
                                                Dict[str, int],
                                                Dict[str, List[Tuple[str, int]]]]:
    """
    Parse a BEL string into graph components for WL hashing.

    Args:
        bel_str: Compressed adjacency list string, possibly with @geometry line

    Returns:
        (atom_ids, elements, valences, adj)
    """
    all_atoms = set()
    bonds = []
    valences = {}

    # Strip geometry line if present
    lines = bel_str.strip().split('\n')
    graph_line = None
    for line in lines:
        line = line.strip()
        if line.startswith('@'):
            continue
        if line:
            graph_line = line
            break

    if not graph_line:
        return [], {}, {}, {}

    # Bond order symbols
    def parse_neighbor(neighbor_str: str) -> Tuple[str, int, Optional[int]]:
        """Parse neighbor string → (atom_id, bond_order, valence_or_None)

        BEL format: AtomID [bond_symbol] [/valence]
        Examples: C13, O19=/4, Pd20^/9, P21^/2, C1#, H3/0
        """
        raw = neighbor_str
        valence = None

        # Step 1: strip /valence from the end (always last if present)
        val_match = re.search(r'/(\d+)$', raw)
        if val_match:
            valence = int(val_match.group(1))
            raw = raw[:val_match.start()]

        # Step 2: strip bond symbol from the end
        bond_order = 1  # default single
        if raw.endswith('^'):
            bond_order = 0
            raw = raw[:-1]
        elif raw.endswith('='):
            bond_order = 2
            raw = raw[:-1]
        elif raw.endswith('#'):
            bond_order = 3
            raw = raw[:-1]
        else:
            colon_match = re.search(r':(\d+)$', raw)
            if colon_match:
                bond_order = int(colon_match.group(1))
                raw = raw[:colon_match.start()]

        # Step 3: what remains is the atom ID
        atom_id = raw
        return atom_id, bond_order, valence

    # Parse entries
    entries = graph_line.split()

    for entry in entries:
        if '-' in entry:
            parts = entry.split('-', 1)
            source_raw = parts[0]

            # Parse source atom (may have valence)
            if '/' in source_raw:
                source_parts = source_raw.rsplit('/', 1)
                source_atom = source_parts[0]
                try:
                    valences[source_atom] = int(source_parts[1])
                except ValueError:
                    source_atom = source_raw
            else:
                source_atom = source_raw

            all_atoms.add(source_atom)

            # Parse neighbors
            for nb_str in parts[1].split(','):
                nb_str = nb_str.strip()
                if not nb_str:
                    continue
                nb_atom, bond_order, nb_valence = parse_neighbor(nb_str)
                all_atoms.add(nb_atom)
                bonds.append((source_atom, nb_atom, bond_order))
                if nb_valence is not None:
                    valences[nb_atom] = nb_valence
        else:
            # Isolated atom
            raw = entry
            if '/' in raw:
                parts = raw.rsplit('/', 1)
                atom_id = parts[0]
                try:
                    valences[atom_id] = int(parts[1])
                except ValueError:
                    atom_id = raw
            else:
                atom_id = raw
            all_atoms.add(atom_id)

    # Build structured output
    atom_ids = sorted(all_atoms, key=lambda a: (re.match(r'[A-Za-z]+', a).group(), int(re.search(r'\d+', a).group())))
    elements = {a: _extract_element(a) for a in atom_ids}

    adj = defaultdict(list)
    for a1, a2, order in bonds:
        adj[a1].append((a2, order))
        adj[a2].append((a1, order))

    return atom_ids, elements, valences, adj


def wl_hash_from_bel(bel_str: str, rounds: int = 6) -> str:
    """
    Compute WL hash directly from a BEL string.

    Args:
        bel_str: Compressed adjacency list (may include @geometry line)
        rounds: WL refinement rounds

    Returns:
        Hex hash string
    """
    atom_ids, elements, valences, adj = parse_bel_to_graph(bel_str)
    if not atom_ids:
        return hashlib.sha256(b'empty').hexdigest()[:16]
    return wl_hash(atom_ids, elements, valences, adj, rounds)


# =============================================================================
# CLI
# =============================================================================

def main():
    parser = argparse.ArgumentParser(
        description="Weisfeiler-Leman hashing for molecular graph identity",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Hash entries in a dual-graph JSONL
  python wl_hash.py input.jsonl

  # Find duplicate molecules
  python wl_hash.py input.jsonl --find-duplicates

  # Hash a BEL string directly
  python wl_hash.py --bel "C0-C1=,H2,H3 C1-O4/4"

  # Add hashes to JSONL (writes new file)
  python wl_hash.py input.jsonl -o hashed.jsonl
        """
    )

    parser.add_argument("input", nargs="?", type=Path, help="Input JSONL file")
    parser.add_argument("--bel", type=str, help="Hash a BEL string directly")
    parser.add_argument("-o", "--output", type=Path, help="Output JSONL with hashes added")
    parser.add_argument("--find-duplicates", action="store_true",
                        help="Find duplicate molecules by hash")
    parser.add_argument("--rounds", type=int, default=6,
                        help="WL refinement rounds (default: 6)")

    args = parser.parse_args()

    if args.bel:
        h = wl_hash_from_bel(args.bel, args.rounds)
        print(f"WL hash: {h}")
        return

    if not args.input:
        parser.print_help()
        return

    # Process JSONL
    records = []
    with open(args.input) as f:
        for line in f:
            if line.strip():
                records.append(json.loads(line))

    print(f"Loaded {len(records)} records")

    # Compute hashes
    reactant_hashes = []
    product_hashes = []

    for rec in records:
        if 'reactant_graph' in rec:
            rh = wl_hash_from_bel(rec['reactant_graph'], args.rounds)
        elif 'input_graphs' in rec:
            ig = rec['input_graphs']['reactant']
            rh = wl_hash_from_atoms_bonds(ig['atoms'], ig['bonds'], args.rounds)
        else:
            rh = None

        if 'product_graph' in rec:
            ph = wl_hash_from_bel(rec['product_graph'], args.rounds)
        elif 'input_graphs' in rec:
            ig = rec['input_graphs']['product']
            ph = wl_hash_from_atoms_bonds(ig['atoms'], ig['bonds'], args.rounds)
        else:
            ph = None

        reactant_hashes.append(rh)
        product_hashes.append(ph)

    # Find duplicates
    if args.find_duplicates:
        print(f"\n{'='*60}")
        print("DUPLICATE ANALYSIS")
        print(f"{'='*60}")

        for label, hashes in [("Reactant", reactant_hashes), ("Product", product_hashes)]:
            valid = [h for h in hashes if h]
            unique = len(set(valid))
            dupes = len(valid) - unique
            print(f"\n{label}:")
            print(f"  Total:   {len(valid)}")
            print(f"  Unique:  {unique}")
            print(f"  Dupes:   {dupes}")

            if dupes > 0:
                hash_counts = Counter(valid)
                top_dupes = hash_counts.most_common(10)
                print(f"  Top repeated hashes:")
                for h, count in top_dupes:
                    if count > 1:
                        print(f"    {h}: {count} occurrences")

        # Combined (reactant, product) pair duplicates
        pair_hashes = [(r, p) for r, p in zip(reactant_hashes, product_hashes)
                       if r and p]
        pair_unique = len(set(pair_hashes))
        print(f"\nReaction pairs (reactant+product):")
        print(f"  Total:   {len(pair_hashes)}")
        print(f"  Unique:  {pair_unique}")
        print(f"  Dupes:   {len(pair_hashes) - pair_unique}")

    # Write output with hashes
    if args.output:
        with open(args.output, 'w') as f:
            for rec, rh, ph in zip(records, reactant_hashes, product_hashes):
                if rh:
                    rec['reactant_wl_hash'] = rh
                if ph:
                    rec['product_wl_hash'] = ph
                f.write(json.dumps(rec, ensure_ascii=False) + '\n')
        print(f"\nWritten to: {args.output}")
    elif not args.find_duplicates:
        # Just print hashes
        for i, (rh, ph) in enumerate(zip(reactant_hashes, product_hashes)):
            print(f"  Line {i}: reactant={rh}  product={ph}")


if __name__ == "__main__":
    main()

