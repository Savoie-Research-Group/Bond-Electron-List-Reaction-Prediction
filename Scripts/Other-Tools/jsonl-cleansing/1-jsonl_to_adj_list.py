#!/usr/bin/env python3
"""
JSONL to Compressed Adjacency List Converter

Converts raw JSONL with atoms/bonds format to compressed adjacency list format
for reaction prediction tasks. Preserves all other fields (geom_string, etc.).

Input format (in prompt):
  "atoms": [{"id": "Pd0", "el": "Pd", "e": 8}, ...]
  "bonds": [{"i": "Pd0", "j": "P2", "order": 0}, ...]
  "geom_string": "Pd0[P2,C26,C28]/tp"

Output format:
  Schema: ID-neighbors bond:1=default,^=dative,==dbl,#=trpl /e=valence(default 0)
  Geometry: Metal{trans-pairs}/geom or Metal[ligands]/geom. A~B=trans.
  reactant_graph:
  @Pd0[P2,C26,C28]/tp
  Pd0-P2/2^,C26/4^,C28/2^ P2-C4,C13,C15 ...

Schema: ID-neighbors bond:1=default,^=dative,==dbl,#=trpl /e=valence(default 0)
"""

import json
import re
import argparse
import numpy as np
from pathlib import Path
from typing import List, Dict, Tuple, Optional, Set
from collections import defaultdict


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


def extract_graph_from_prompt(prompt: str) -> Optional[Dict]:
    """
    Extract the JSON graph from the prompt string.
    
    Returns dict with 'atoms', 'bonds', and optionally 'geom_string', 'num_metals', 'metals'
    """
    # Find the JSON object in the prompt
    match = re.search(r'reactant_graph_json:\s*(\{.*\})', prompt, re.DOTALL)
    if not match:
        return None
    
    try:
        graph = json.loads(match.group(1))
        return graph
    except json.JSONDecodeError:
        return None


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


def build_prompt(graph_str: str, 
                 geom_string: Optional[str],
                 reaction_class: Optional[str],
                 multi_class: bool = False) -> str:
    """
    Build the full prompt with schema, geometry, and graph.
    """
    if multi_class:
        header = "You are a computational chemist. Predict which atom pairs change bond order (σ-crossing only)."
        schema = "Schema: ID-neighbors bond:1=default,^=dative,==dbl,#=trpl /e=valence(default 0)."
        geom_schema = "Geometry: Metal{trans-pairs}/geom or Metal[ligands]/geom. A~B=trans."
        output_fmt = "Output: ID1-ID2:b>a;... n=NaN. Only:{n,0}↔{1,2,3}. Exclude n↔0,≥1↔≥1."
    else:
        header = "You are a computational chemist. Given the reaction class and reactant graph, predict reactive site pairs."
        class_line = f"### CLASS: {reaction_class} ###" if reaction_class else ""
        schema = "Schema: ID-neighbors bond:1=default,^=dative,==dbl,#=trpl /e=valence(default 0)."
        geom_schema = "Geometry: Metal{trans-pairs}/geom or Metal[ligands]/geom. A~B=trans."
        output_fmt = "Output: P|ID1-ID2:b>a;... or N|NONE. n=NaN. Only σ-crossing:{n,0}↔{1,2,3}. Exclude n↔0,≥1↔≥1."
    
    # Build geometry line
    geom_line = f"@{geom_string}" if geom_string and geom_string != 'unk' else ""
    
    # Assemble prompt
    parts = [header]
    if not multi_class and reaction_class:
        parts.append(f"### CLASS: {reaction_class} ###")
    parts.append(schema)
    parts.append(geom_schema)
    parts.append(output_fmt)
    parts.append("reactant_graph:")
    if geom_line:
        parts.append(geom_line)
    parts.append(graph_str)
    
    return "\n".join(parts)


def convert_response(response: str, multi_class: bool = False) -> str:
    """
    Convert response from JSON format to compact P|N format.
    """
    # If already in compact format, return as-is
    if response.startswith('P|') or response.startswith('N|') or not response.startswith('{'):
        return response
    
    try:
        resp_json = json.loads(response)
    except json.JSONDecodeError:
        return response
    
    plausible = resp_json.get('Plausible', resp_json.get('plausible', True))
    pairs = resp_json.get('reactive_pairs', [])
    
    if not pairs:
        if multi_class:
            return "NONE"
        return "N|NONE" if not plausible else "P|NONE"
    
    # Convert pairs to compact format
    pair_strs = []
    for pair in pairs:
        if isinstance(pair, list) and len(pair) >= 3:
            atom1, atom2, transition = pair[0], pair[1], pair[2]
            # Convert "NaN -> 1" to "n>1"
            transition = transition.replace('NaN', 'n').replace(' -> ', '>').replace(' ', '')
            pair_strs.append(f"{atom1}-{atom2}:{transition}")
        elif isinstance(pair, dict):
            atom1 = pair.get('atom1', pair.get('i', ''))
            atom2 = pair.get('atom2', pair.get('j', ''))
            transition = pair.get('transition', 'n>n')
            transition = transition.replace('NaN', 'n').replace(' -> ', '>').replace(' ', '')
            pair_strs.append(f"{atom1}-{atom2}:{transition}")
    
    result = ";".join(pair_strs)
    
    if multi_class:
        return result if result else "NONE"
    
    prefix = "P|" if plausible else "N|"
    return prefix + (result if result else "NONE")


def process_jsonl(input_path: Path, 
                  output_path: Path,
                  multi_class: bool = False,
                  optimize_order: bool = True,
                  preserve_fields: List[str] = None):
    """
    Process JSONL file and convert all entries.
    
    Args:
        input_path: Input JSONL path
        output_path: Output JSONL path
        multi_class: Whether to use multi-class format (no P|N prefix)
        optimize_order: Use BFS ordering for compression
        preserve_fields: Additional fields to preserve from graph JSON
    """
    if preserve_fields is None:
        preserve_fields = ['geom_string', 'num_metals', 'metals', 'direction']
    
    stats = {
        'total': 0,
        'converted': 0,
        'failed': 0,
        'no_graph': 0,
        'with_geometry': 0,
    }
    
    with open(input_path) as fin, open(output_path, 'w') as fout:
        for line_num, line in enumerate(fin, 1):
            if not line.strip():
                continue
            
            stats['total'] += 1
            
            try:
                record = json.loads(line)
                prompt = record.get('prompt', '')
                response = record.get('response', '')
                
                # Extract graph from prompt
                graph = extract_graph_from_prompt(prompt)
                
                if graph is None:
                    stats['no_graph'] += 1
                    stats['failed'] += 1
                    print(f"Warning: Line {line_num}: Could not extract graph")
                    fout.write(line)  # Keep original
                    continue
                
                atoms = graph.get('atoms', [])
                bonds = graph.get('bonds', [])
                geom_string = graph.get('geom_string', None)
                
                if geom_string:
                    stats['with_geometry'] += 1
                
                # Extract reaction class from prompt
                class_match = re.search(r'REACTION_CLASS[:\s]+(\w+)', prompt, re.IGNORECASE)
                if not class_match:
                    class_match = re.search(r'CLASS:\s*(\w+)', prompt)
                reaction_class = class_match.group(1) if class_match else None
                
                # Convert graph to compressed adjacency list
                graph_str = graph_to_compressed_adj_list(atoms, bonds, optimize_order)
                
                # Build new prompt
                new_prompt = build_prompt(graph_str, geom_string, reaction_class, multi_class)
                
                # Convert response
                new_response = convert_response(response, multi_class)
                
                # Build output record
                out_record = {
                    'prompt': new_prompt,
                    'response': new_response,
                }
                
                # Preserve additional fields from original record
                for field in ['zip_path', 'direction']:
                    if field in record:
                        out_record[field] = record[field]
                
                # Preserve fields from graph JSON
                for field in preserve_fields:
                    if field in graph:
                        out_record[field] = graph[field]
                
                fout.write(json.dumps(out_record, ensure_ascii=False) + '\n')
                stats['converted'] += 1
                
            except Exception as e:
                stats['failed'] += 1
                print(f"Error: Line {line_num}: {e}")
                fout.write(line)  # Keep original on error
    
    # Print stats
    print(f"\n{'='*60}")
    print("CONVERSION COMPLETE")
    print('='*60)
    print(f"Total:          {stats['total']}")
    print(f"Converted:      {stats['converted']}")
    print(f"With geometry:  {stats['with_geometry']}")
    print(f"Failed:         {stats['failed']}")
    print(f"No graph found: {stats['no_graph']}")
    print(f"\nOutput: {output_path}")


def main():
    parser = argparse.ArgumentParser(
        description="Convert JSONL with atoms/bonds to compressed adjacency list format.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Basic conversion
  python jsonl_to_adj_list.py input.jsonl output.jsonl

  # Multi-class mode (no P|N prefix)
  python jsonl_to_adj_list.py input.jsonl output.jsonl --multi-class

  # Disable BFS ordering optimization
  python jsonl_to_adj_list.py input.jsonl output.jsonl --no-optimize
        """
    )
    
    parser.add_argument("input", type=Path, help="Input JSONL file")
    parser.add_argument("output", type=Path, help="Output JSONL file")
    parser.add_argument("--multi-class", action="store_true",
                        help="Multi-class mode (no plausibility prefix)")
    parser.add_argument("--no-optimize", action="store_true",
                        help="Disable BFS ordering optimization")
    parser.add_argument("--preserve", nargs="+", default=None,
                        help="Additional fields to preserve from graph JSON")
    
    args = parser.parse_args()
    
    process_jsonl(
        input_path=args.input,
        output_path=args.output,
        multi_class=args.multi_class,
        optimize_order=not args.no_optimize,
        preserve_fields=args.preserve,
    )


if __name__ == "__main__":
    main()

