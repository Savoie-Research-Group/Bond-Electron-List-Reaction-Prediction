#!/usr/bin/env python3
"""
1b-jsonl_to_dual_adj_list.py

Convert raw JSONL (with input_graphs for reactant AND product) to compressed
adjacency list format, producing separate reactant_graph and product_graph keys.

Input format:
  {
    "input_graphs": {
      "reactant": {"atoms": [...], "bonds": [...], "geom_string": "...", ...},
      "product":  {"atoms": [...], "bonds": [...], "geom_string": "...", ...}
    },
    "target": {"reactive_pairs": [["C0","H18","1 -> NaN"], ...], ...},
    "direction": "...",
    "zip_path": "..."
  }

Output format:
  {
    "reactant_graph": "@Pd20{P21~H23}/sq\\nP21/2-C24,C25,C26,Pd20/9^ ...",
    "product_graph":  "@Pd20[P21,P22,H23]/T s\\nPd20/9-P21/2^,P22/2^,H23 ...",
    "response": "P|C0-H18:1>n;H18-O19:n>1",
    "zip_path": "...",
    "direction": "..."
  }

The BEL (Bond-Electron List) generation uses the exact same algorithm as
1-jsonl_to_adj_list.py: BFS ordering from highest-degree atom, forward-only
neighbor listing, valence annotation on first occurrence.

Usage:
    python 1b-jsonl_to_dual_adj_list.py input.jsonl output.jsonl
    python 1b-jsonl_to_dual_adj_list.py input.jsonl output.jsonl --multi-class
    python 1b-jsonl_to_dual_adj_list.py input.jsonl output.jsonl --include-optional
"""

import json
import re
import argparse
import numpy as np
from pathlib import Path
from typing import List, Dict, Tuple, Optional
from collections import defaultdict

from wl_hash import wl_hash_from_atoms_bonds


# =============================================================================
# BEL Generation — copied verbatim from 1-jsonl_to_adj_list.py
# =============================================================================

def parse_atom_label(label: str) -> Tuple[str, int]:
    """Parse atom label like 'Re0', 'Cl1', 'C67' into element and index."""
    element = ''
    idx_str = ''
    for char in label:
        if char.isalpha():
            element += char
        else:
            idx_str += char
    return element, int(idx_str) if idx_str else 0


def format_bond(neighbor_label: str, bond_order: float, is_dative: bool) -> str:
    """
    Format a single bond entry according to the compressed adjacency list schema.

    Schema: bond:1=default, ^=dative, ==dbl, #=trpl, :N for other
    """
    if is_dative:
        return f"{neighbor_label}^"

    # Standard bond orders
    if bond_order == 1:
        return neighbor_label  # Single bond is default, no suffix
    elif bond_order == 2:
        return f"{neighbor_label}="
    elif bond_order == 3:
        return f"{neighbor_label}#"
    elif bond_order == 0:
        return f"{neighbor_label}^"  # Dative/coordination bond
    else:
        # Non-standard bond order (e.g., 4, 5, 6 for metal-metal) - keep colon
        return f"{neighbor_label}:{int(bond_order)}"


def compute_bfs_ordering(adj_dict: Dict[str, List[str]],
                         bond_orders: Dict[Tuple[str, str], float],
                         valences: Dict[str, int]) -> List[str]:
    """
    Compute BFS ordering of atoms starting from highest-degree atom.

    Args:
        adj_dict: Adjacency dictionary {atom_id: [neighbor_ids]}
        bond_orders: Dictionary {(atom_i, atom_j): bond_order}
        valences: Dictionary {atom_id: valence_electrons}

    Returns:
        List of atom IDs in BFS order
    """
    if not adj_dict:
        return []

    # Compute degree of each atom
    degrees = {atom: len(neighbors) for atom, neighbors in adj_dict.items()}

    # Start from highest-degree atom (heuristic for better compression)
    start = max(degrees.keys(), key=lambda x: degrees[x])

    visited = set()
    order = []
    queue = [start]

    while queue:
        node = queue.pop(0)
        if node in visited:
            continue
        visited.add(node)
        order.append(node)

        # Add neighbors sorted by decreasing degree (heuristic)
        neighbors = [n for n in adj_dict.get(node, []) if n not in visited]
        neighbors.sort(key=lambda x: -degrees.get(x, 0))
        queue.extend(neighbors)

    # Handle disconnected components (isolated atoms or separate fragments)
    for atom in adj_dict.keys():
        if atom not in visited:
            visited.add(atom)
            order.append(atom)

    return order


def graph_to_compressed_adj_list(atoms: List[Dict],
                                  bonds: List[Dict],
                                  optimize_order: bool = True) -> str:
    """
    Convert atoms/bonds format to compressed adjacency list.

    Args:
        atoms: List of {"id": "Pd0", "el": "Pd", "e": 8}
        bonds: List of {"i": "Pd0", "j": "P2", "order": 0}
        optimize_order: Use BFS ordering for compression

    Returns:
        Compressed adjacency list string

    NOTE: This function is copied verbatim from 1-jsonl_to_adj_list.py
          to ensure identical BEL generation.
    """
    n = len(atoms)
    if n == 0:
        return ""

    # Build lookup structures
    atom_ids = [a['id'] for a in atoms]
    atom_idx = {a['id']: i for i, a in enumerate(atoms)}
    valences = {a['id']: int(a.get('e', 0)) for a in atoms}

    # Build adjacency dictionary and bond order lookup
    adj_dict = defaultdict(list)
    bond_orders = {}

    for bond in bonds:
        i, j = bond['i'], bond['j']
        order = bond.get('order', 1)

        # Handle NaN or None
        if order is None or (isinstance(order, float) and np.isnan(order)):
            order = 0

        adj_dict[i].append(j)
        adj_dict[j].append(i)

        # Store bond order (use sorted tuple as key for consistency)
        key = tuple(sorted([i, j]))
        bond_orders[key] = order

    # Add atoms with no bonds to adj_dict
    for atom_id in atom_ids:
        if atom_id not in adj_dict:
            adj_dict[atom_id] = []

    # Determine atom ordering
    if optimize_order:
        order = compute_bfs_ordering(adj_dict, bond_orders, valences)
    else:
        order = atom_ids

    # Create position mapping
    position_of = {atom_id: pos for pos, atom_id in enumerate(order)}

    # Build compressed adjacency list
    atom_entries = []
    seen_atoms = set()

    for pos, atom_id in enumerate(order):
        valence = valences.get(atom_id, 0)

        # Collect FORWARD neighbors (atoms that come later in order)
        neighbors = []
        for neighbor in adj_dict.get(atom_id, []):
            if position_of[neighbor] <= pos:
                continue  # Skip backward neighbors

            key = tuple(sorted([atom_id, neighbor]))
            bond_order = bond_orders.get(key, 1)

            # Determine if dative (order 0)
            is_dative = (bond_order == 0)

            neighbor_valence = valences.get(neighbor, 0)
            bond_str = format_bond(neighbor, bond_order, is_dative)

            # Add valence if neighbor hasn't been seen and has non-zero valence
            if neighbor not in seen_atoms and neighbor_valence != 0:
                bond_str += f"/{neighbor_valence}"

            seen_atoms.add(neighbor)
            neighbors.append((position_of[neighbor], bond_str))

        # Check for backward neighbors
        has_backward = any(position_of[n] < pos for n in adj_dict.get(atom_id, []))
        has_forward = len(neighbors) > 0
        is_isolated = not has_forward and not has_backward
        needs_valence = (atom_id not in seen_atoms) and (valence != 0)

        # Include if: has forward neighbors, is isolated, or needs valence entry
        if has_forward or is_isolated or needs_valence:
            # Sort neighbors by position
            neighbors.sort(key=lambda x: x[0])
            neighbor_strs = [n[1] for n in neighbors]

            # Build entry with valence after source atom (before dash)
            if atom_id not in seen_atoms and valence != 0:
                source_with_valence = f"{atom_id}/{valence}"
            else:
                source_with_valence = atom_id

            if has_forward:
                entry = f"{source_with_valence}-" + ",".join(neighbor_strs)
            else:
                entry = source_with_valence

            seen_atoms.add(atom_id)
            atom_entries.append(entry)

    return " ".join(atom_entries)


# =============================================================================
# Graph String Assembly
# =============================================================================

def build_graph_string(atoms: List[Dict], bonds: List[Dict],
                       geom_string: Optional[str],
                       optimize_order: bool = True) -> str:
    """
    Build full graph string: geometry line (if any) + compressed adjacency list.

    Returns:
        e.g. "@Pd20{P21~H23}/sq\\nP21/2-C24,C25,C26,Pd20/9^ ..."
    """
    adj_str = graph_to_compressed_adj_list(atoms, bonds, optimize_order)

    if geom_string and geom_string.strip() and geom_string.strip() != 'unk':
        return f"@{geom_string}\n{adj_str}"
    else:
        return adj_str


# =============================================================================
# Response Building
# =============================================================================

def build_response_from_pairs(reactive_pairs: List[List[str]],
                              optional_pairs: List[List[str]] = None,
                              include_optional: bool = False,
                              multi_class: bool = False) -> str:
    """
    Build compact response string from reactive pairs.

    Transition format: "1 -> NaN" → "1>n", "NaN -> 1" → "n>1"

    Single-class: P|C0-H18:1>n;H18-O19:n>1  or  N|NONE
    Multi-class:  C0-H18:1>n;H18-O19:n>1     or  NONE
    """
    all_pairs = list(reactive_pairs) if reactive_pairs else []

    if include_optional and optional_pairs:
        all_pairs.extend(optional_pairs)

    if not all_pairs:
        return "NONE" if multi_class else "N|NONE"

    pair_strs = []
    for pair in all_pairs:
        if len(pair) < 3:
            continue
        atom1, atom2, transition = pair[0], pair[1], pair[2]
        # Convert "NaN -> 1" to "n>1", "1 -> NaN" to "1>n"
        transition = transition.replace('NaN', 'n').replace(' -> ', '>').replace(' ', '')
        pair_strs.append(f"{atom1}-{atom2}:{transition}")

    if not pair_strs:
        return "NONE" if multi_class else "N|NONE"

    result = ";".join(pair_strs)

    if multi_class:
        return result
    else:
        return f"P|{result}"


# =============================================================================
# Entry Conversion
# =============================================================================

def convert_entry(record: Dict,
                  multi_class: bool = False,
                  optimize_order: bool = True,
                  include_optional: bool = False,
                  keep_fields: List[str] = None) -> Optional[Dict]:
    """
    Convert a single raw JSONL entry to dual-graph format.

    Args:
        record: Raw JSONL record with input_graphs, target, etc.
        multi_class: Use multi-class response format (no P|/N| prefix)
        optimize_order: Use BFS ordering for compression
        include_optional: Include optional_pairs in response
        keep_fields: Additional top-level fields to preserve

    Returns:
        Converted record, or None on failure
    """
    input_graphs = record.get('input_graphs')
    target = record.get('target')

    if not input_graphs or not target:
        return None

    # --- Reactant graph ---
    reactant = input_graphs.get('reactant', {})
    r_atoms = reactant.get('atoms', [])
    r_bonds = reactant.get('bonds', [])
    r_geom = reactant.get('geom_string', None)

    reactant_graph = build_graph_string(r_atoms, r_bonds, r_geom, optimize_order)

    # --- Product graph ---
    product = input_graphs.get('product', {})
    p_atoms = product.get('atoms', [])
    p_bonds = product.get('bonds', [])
    p_geom = product.get('geom_string', None)

    product_graph = build_graph_string(p_atoms, p_bonds, p_geom, optimize_order)

    # --- Response (σ-crossings only) ---
    reactive_pairs = target.get('reactive_pairs', [])
    optional_pairs = target.get('optional_pairs', [])
    response = build_response_from_pairs(
        reactive_pairs, optional_pairs, include_optional, multi_class
    )

    # --- Build output record ---
    out = {
        'reactant_graph': reactant_graph,
        'product_graph': product_graph,
        'response': response,
        'reactant_wl_hash': wl_hash_from_atoms_bonds(r_atoms, r_bonds),
        'product_wl_hash': wl_hash_from_atoms_bonds(p_atoms, p_bonds),
    }

    # Always keep zip_path and direction
    for field in ['zip_path', 'direction']:
        if field in record:
            out[field] = record[field]

    # Keep additional fields if requested
    if keep_fields:
        for field in keep_fields:
            # Support dotted paths like "input_graphs.reactant.num_metals"
            if '.' in field:
                parts = field.split('.')
                val = record
                try:
                    for p in parts:
                        val = val[p]
                    out[field.replace('.', '_')] = val
                except (KeyError, TypeError):
                    pass
            elif field in record:
                out[field] = record[field]

    return out


# =============================================================================
# Main Processing
# =============================================================================

def process_jsonl(input_path: Path,
                  output_path: Path,
                  multi_class: bool = False,
                  optimize_order: bool = True,
                  include_optional: bool = False,
                  keep_fields: List[str] = None):
    """
    Process JSONL file: convert all entries to dual-graph format.
    """
    stats = {
        'total': 0,
        'converted': 0,
        'failed': 0,
        'no_input_graphs': 0,
        'no_target': 0,
        'with_reactant_geom': 0,
        'with_product_geom': 0,
        'positive': 0,
        'negative': 0,
        'with_optional': 0,
    }

    with open(input_path) as fin, open(output_path, 'w') as fout:
        for line_num, line in enumerate(fin, 1):
            if not line.strip():
                continue

            stats['total'] += 1

            try:
                record = json.loads(line)

                if 'input_graphs' not in record:
                    stats['no_input_graphs'] += 1
                    stats['failed'] += 1
                    print(f"Warning: Line {line_num}: No input_graphs")
                    continue

                if 'target' not in record:
                    stats['no_target'] += 1
                    stats['failed'] += 1
                    print(f"Warning: Line {line_num}: No target")
                    continue

                out = convert_entry(
                    record, multi_class, optimize_order,
                    include_optional, keep_fields
                )

                if out is None:
                    stats['failed'] += 1
                    print(f"Warning: Line {line_num}: Conversion failed")
                    continue

                # Track stats
                r_geom = record['input_graphs'].get('reactant', {}).get('geom_string', '')
                p_geom = record['input_graphs'].get('product', {}).get('geom_string', '')
                if r_geom and r_geom != 'unk':
                    stats['with_reactant_geom'] += 1
                if p_geom and p_geom != 'unk':
                    stats['with_product_geom'] += 1

                reactive_pairs = record['target'].get('reactive_pairs', [])
                optional_pairs = record['target'].get('optional_pairs', [])
                if reactive_pairs:
                    stats['positive'] += 1
                else:
                    stats['negative'] += 1
                if optional_pairs:
                    stats['with_optional'] += 1

                fout.write(json.dumps(out, ensure_ascii=False) + '\n')
                stats['converted'] += 1

            except Exception as e:
                stats['failed'] += 1
                print(f"Error: Line {line_num}: {e}")

    # Print stats
    print(f"\n{'='*60}")
    print("DUAL-GRAPH CONVERSION COMPLETE")
    print('='*60)
    print(f"Total:                {stats['total']}")
    print(f"Converted:            {stats['converted']}")
    print(f"Failed:               {stats['failed']}")
    print(f"  No input_graphs:    {stats['no_input_graphs']}")
    print(f"  No target:          {stats['no_target']}")
    print(f"With reactant geom:   {stats['with_reactant_geom']}")
    print(f"With product geom:    {stats['with_product_geom']}")
    print(f"Positive (has pairs): {stats['positive']}")
    print(f"Negative (no pairs):  {stats['negative']}")
    print(f"With optional pairs:  {stats['with_optional']}")
    mode = "multi-class (no prefix)" if multi_class else "single-class (P|/N| prefix)"
    print(f"Response format:      {mode}")
    if include_optional:
        print(f"Optional pairs:       INCLUDED in response")
    print(f"\nOutput: {output_path}")


def main():
    parser = argparse.ArgumentParser(
        description="Convert raw JSONL to dual-graph compressed adjacency list format.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Basic conversion (single-class, P|/N| prefix)
  python 1b-jsonl_to_dual_adj_list.py input.jsonl output.jsonl

  # Multi-class mode (no P|/N| prefix)
  python 1b-jsonl_to_dual_adj_list.py input.jsonl output.jsonl --multi-class

  # Include optional pairs in response
  python 1b-jsonl_to_dual_adj_list.py input.jsonl output.jsonl --include-optional

  # Preserve extra fields
  python 1b-jsonl_to_dual_adj_list.py input.jsonl output.jsonl --keep schema_version deterministic

  # Disable BFS ordering
  python 1b-jsonl_to_dual_adj_list.py input.jsonl output.jsonl --no-optimize
        """
    )

    parser.add_argument("input", type=Path, help="Input JSONL file")
    parser.add_argument("output", type=Path, help="Output JSONL file")
    parser.add_argument("--multi-class", action="store_true",
                        help="Multi-class mode (no P|/N| prefix in response)")
    parser.add_argument("--no-optimize", action="store_true",
                        help="Disable BFS ordering optimization")
    parser.add_argument("--include-optional", action="store_true",
                        help="Include optional_pairs from target in response")
    parser.add_argument("--keep", nargs="+", default=None,
                        help="Additional fields to preserve (supports dotted paths)")

    args = parser.parse_args()

    process_jsonl(
        input_path=args.input,
        output_path=args.output,
        multi_class=args.multi_class,
        optimize_order=not args.no_optimize,
        include_optional=args.include_optional,
        keep_fields=args.keep,
    )


if __name__ == "__main__":
    main()

