"""
Graph parsing utilities for extracting graph structures and transition information.

This module provides functions to parse reaction data and extract:
- Graph structures (atoms, bonds)
- Breaking/forming bond transitions with transition strings
- Reactive atom and pair information
"""

import re
import numpy as np
from typing import Dict, List, Any, Tuple
from src.data.featurizer import MoleculeFeaturizer
from src.data.utilities.data_handler import (
    extract_reaction_class, 
    parse_graph_json, 
    parse_response, 
    extract_clean_prompt
)

# ------------------------------
# Performance: precompiled regex
# ------------------------------
PATTERN_GRAPH_JSON = re.compile(r'reactant_graph_json:\s*({.*?})(?=\n|$)', re.DOTALL)
PATTERN_SCHEMA = re.compile(r'Schema v(\d+):')
PATTERN_BOND_CODES = re.compile(r'with bond-order codes: ([^.]*)')

# ------------------------------
# Performance: reuse featurizer
# ------------------------------
_GLOBAL_FEATURIZER: MoleculeFeaturizer = MoleculeFeaturizer()

# ------------------------------
# Performance: fast token normalization
# ------------------------------
_TOKEN_MAP = {
    'nan': 'NaN',
    'none': 'NaN',
    'null': 'NaN',
    '0': '0', '1': '1', '2': '2', '3': '3'
}

def _norm_token(tok: Any) -> str:
    """Normalize token string for consistent comparison."""
    if tok is None:
        return ''
    t = str(tok).strip()
    lt = t.lower()
    return _TOKEN_MAP.get(lt, t)

def extract_plausible_class(entry: Dict[str, Any]) -> str:
    """Extract plausible class from the entry data."""
    # Check if plausible_class is directly in the entry
    if 'plausible_class' in entry:
        return entry['plausible_class']
    
    # Check if it's in the prompt
    prompt = entry.get('prompt', '')
    plausible_match = re.search(r'PLAUSIBLE_CLASS[:\s]+(\w+)', prompt, re.IGNORECASE)
    if plausible_match:
        return plausible_match.group(1)
    
    # Check if it's in the response - look for "Plausible" field
    response = entry.get('response', '')
    response_data = parse_response(response)
    if 'Plausible' in response_data:
        return str(response_data['Plausible'])  # Convert boolean to string
    if 'plausible_class' in response_data:
        return response_data['plausible_class']
    
    # Default to reaction class if no plausible class found
    reaction_class = extract_reaction_class(prompt)
    return reaction_class if reaction_class != "Unknown" else "Unknown"

def create_reactive_labels(atoms: List[Dict], reactive_atoms: List[str]) -> np.ndarray:
    """Create node labels for reactive atoms."""
    labels = np.zeros(len(atoms), dtype=np.int32)
    if not reactive_atoms:
        return labels
    reactive_set = set(str(a) for a in reactive_atoms)
    for i, atom in enumerate(atoms):
        if str(atom.get('id')) in reactive_set:
            labels[i] = 1
    return labels

def _parse_transition_strings(
    reactive_pairs: List[List],
    bonds: List[Dict],
    atoms: List[Dict],
    atom_id_map: Dict[str, int]
) -> Tuple[
    List[Tuple[str, str, str]],  # breaking_pairs_ids
    List[Tuple[int, int, str]],  # breaking_pairs_idx
    List[Tuple[str, str, str]],  # forming_pairs_ids
    List[Tuple[int, int, str]],  # forming_pairs_idx
    np.ndarray,  # break_labels_initial
    np.ndarray   # edge_labels_initial
]:
    """
    Parse reactive pairs and extract breaking/forming transitions with transition strings.
    
    Handles negative examples (non-reactive molecules) by returning empty lists and zero labels
    when reactive_pairs is empty or None.
    
    Args:
        reactive_pairs: List of reactive pairs from response [AtomI, AtomJ, "BEFORE -> AFTER"].
                       Can be empty list for negative examples.
        bonds: List of bond dictionaries from graph
        atoms: List of atom dictionaries from graph
        atom_id_map: Mapping from atom ID to index
        
    Returns:
        Tuple of (breaking_pairs_ids, breaking_pairs_idx, forming_pairs_ids, forming_pairs_idx,
                 break_labels_initial, edge_labels_initial)

        ``breaking_pairs_idx`` / ``forming_pairs_idx`` store ``(ii, jj, …)`` in **response order**
        (same order as ``ai``, ``aj`` in ``pairs_ids``), not sorted. Bond lookups still use
        canonical sorted pairs internally.

        For negative examples (no reactive pairs), all lists will be empty and labels will be zeros.
    """
    # Handle negative examples: if reactive_pairs is empty or None, return empty results
    if not reactive_pairs:
        break_labels_initial = np.zeros(len(bonds), dtype=np.int32)
        edge_labels_initial = np.zeros(len(bonds), dtype=np.int32)
        return ([], [], [], [], break_labels_initial, edge_labels_initial)
    def _norm_token_local(tok: str) -> str:
        """Local token normalization for transition parsing."""
        if tok is None:
            return ''
        t = str(tok).strip()
        if t.lower() in ['nan', 'none', 'null']:
            return 'NaN'
        return t

    # Store tuples as (atom_i, atom_j, transition_string)
    breaking_pairs_ids: List[Tuple[str, str, str]] = []
    breaking_pairs_idx: List[Tuple[int, int, str]] = []
    forming_pairs_ids: List[Tuple[str, str, str]] = []
    forming_pairs_idx: List[Tuple[int, int, str]] = []

    # Build quick lookup for bonds (undirected) → index and bond order
    bond_pair_to_idx: Dict[Tuple[int, int], int] = {}
    bond_pair_to_order: Dict[Tuple[int, int], int] = {}
    for bi, b in enumerate(bonds):
        si = atom_id_map.get(b.get('i'))
        sj = atom_id_map.get(b.get('j'))
        if si is None or sj is None:
            continue
        a, c = (si, sj) if si <= sj else (sj, si)
        bond_pair_to_idx[(a, c)] = bi
        bond_pair_to_order[(a, c)] = b.get('order', 0)

    # Initialize break labels and generic edge labels for original bonds
    break_labels_initial = np.zeros(len(bonds), dtype=np.int32)
    edge_labels_initial = np.zeros(len(bonds), dtype=np.int32)

    # Iterate response reactive pairs
    for rp in reactive_pairs:
        # Expect [AtomI, AtomJ, "BEFORE -> AFTER"]
        if not isinstance(rp, (list, tuple)) or len(rp) < 2:
            continue
        ai, aj = str(rp[0]), str(rp[1])
        trans = str(rp[2]) if len(rp) >= 3 else ''
        # Parse BEFORE -> AFTER
        before, after = '', ''
        if '->' in trans:
            parts = trans.split('->')
            if len(parts) == 2:
                before = _norm_token_local(parts[0])
                after = _norm_token_local(parts[1])
        before_is_edge = before in ['1', '2', '3']
        before_is_none = before in ['0', 'NaN']
        after_is_edge = after in ['1', '2', '3']
        after_is_none = after in ['0', 'NaN']

        # Map to indices; skip if atom ids not found
        if ai not in atom_id_map or aj not in atom_id_map:
            continue
        ii, jj = atom_id_map[ai], atom_id_map[aj]
        # Canonical pair for bond lookup; pairs_idx stores response order (ii, jj) aligned with pairs_ids.
        u, v = (ii, jj) if ii <= jj else (jj, ii)

        # Mark generic edge label if the pair corresponds to an existing bond
        bi = bond_pair_to_idx.get((u, v))
        if bi is not None:
            edge_labels_initial[bi] = 1

        # Classify for breaking vs forming with transition strings
        if before_is_edge and after_is_none:
            # Breaking: must exist in prompt graph; get initial bond order from graph
            if bi is not None:
                # Get initial bond order from the graph (ground truth)
                initial_order = bond_pair_to_order.get((u, v), None)
                if initial_order is None:
                    # Fallback: use 'before' from transition string if graph lookup fails
                    initial_order = int(before) if before.isdigit() else None
                
                # Create transition string: initial_order -> after
                # Breaking transitions: sigma bonds (1,2,3) -> 0 (dative) or NaN (nothing)
                if initial_order is not None and initial_order in [1, 2, 3]:
                    transition_str = f"{initial_order}->{after}"
                else:
                    # Fallback to transition string from response if graph order is invalid
                    transition_str = f"{before}->{after}"
                
                breaking_pairs_ids.append((ai, aj, transition_str))
                breaking_pairs_idx.append((ii, jj, transition_str))
                break_labels_initial[bi] = 1
            else:
                # Bond should exist for breaking, but if not found, skip
                continue
        elif before_is_none and after_is_edge:
            # Forming: check if pair exists as dative bond (order 0) or doesn't exist (NaN)
            bi_form = bond_pair_to_idx.get((u, v))
            if bi_form is not None:
                # Pair exists in graph - check if it's dative (order 0)
                initial_order = bond_pair_to_order.get((u, v), None)
                if initial_order == 0:
                    # Dative bond forming: 0 -> after (where after is 1, 2, or 3)
                    transition_str = f"0->{after}"
                else:
                    # Bond exists but not dative - this shouldn't happen for forming
                    # Use the transition from response as fallback
                    transition_str = f"{before}->{after}"
            else:
                # Pair doesn't exist in graph - forming from nothing
                # Forming transitions: NaN -> 1, 2, or 3
                transition_str = f"NaN->{after}"
            
            forming_pairs_ids.append((ai, aj, transition_str))
            forming_pairs_idx.append((ii, jj, transition_str))
        else:
            # Ignore transitions like 2->1, 1->2, etc.
            continue

    return (
        breaking_pairs_ids,
        breaking_pairs_idx,
        forming_pairs_ids,
        forming_pairs_idx,
        break_labels_initial,
        edge_labels_initial
    )

def parse_single_entry(entry: Dict[str, Any], include_transitions: bool = True) -> Dict[str, Any]:
    """
    Parse a single JSON entry and extract structured data for graph learning.
    
    Handles both positive examples (reactive molecules) and negative examples (non-reactive molecules).
    For negative examples, reactive_atoms and reactive_pairs will be empty, and all labels will be zeros.
    
    Args:
        entry: Dictionary containing 'prompt' and 'response' fields.
              For negative examples, 'response' may have empty reactive_atoms/reactive_pairs or
              indicate no reaction occurred.
        include_transitions: If True, include transition strings in breaking/forming pairs.
                           For negative examples, transition lists will be empty.
        
    Returns:
        Dictionary containing parsed graph data, features, labels, and metadata.
        For negative examples:
        - reactive_atoms: []
        - reactive_pairs: []
        - breaking_pairs_ids: []
        - forming_pairs_ids: []
        - node_labels: all zeros
        - edge_labels: all zeros
        - edge_break_labels: all zeros
    """
    full_prompt = entry.get('prompt', '')
    clean_prompt = extract_clean_prompt(full_prompt)
    
    # Parse the graph JSON from the prompt
    graph_match = PATTERN_GRAPH_JSON.search(full_prompt)
    graph_data = {}
    if graph_match:
        graph_data = parse_graph_json(graph_match.group(1))
    
    # Parse the response
    response_data = parse_response(entry.get('response', ''))
    
    # Extract schema information from prompt
    schema_match = PATTERN_SCHEMA.search(full_prompt)
    schema_version = int(schema_match.group(1)) if schema_match else None
    
    # Extract bond order codes information
    bond_codes_match = PATTERN_BOND_CODES.search(full_prompt)
    bond_codes_info = bond_codes_match.group(1) if bond_codes_match else ""
    
    # Basic data - extract ALL available information
    parsed_data = {
        # Original fields
        'reaction_class': extract_reaction_class(full_prompt),
        'plausible_class': extract_plausible_class(entry),
        'clean_prompt': clean_prompt,
        'raw_response': entry.get('response', ''),
        'num_atoms': len(graph_data.get('atoms', [])),
        'num_bonds': len(graph_data.get('bonds', [])),
        
        # Additional prompt information
        'full_prompt': full_prompt,
        'schema_version': schema_version,
        'bond_codes_info': bond_codes_info,
        
        # Raw graph data (before processing)
        'raw_atoms': graph_data.get('atoms', []),
        'raw_bonds': graph_data.get('bonds', []),
        
        # Raw response data
        'raw_reactive_atoms': response_data.get('reactive_atoms', []),
        'raw_reactive_pairs': response_data.get('reactive_pairs', []),
        
        # Atom-level information
        'atom_ids': [atom.get('id', '') for atom in graph_data.get('atoms', [])],
        'atom_elements': [atom.get('el', '') for atom in graph_data.get('atoms', [])],
        'atom_valence_electrons': [atom.get('e', 0) for atom in graph_data.get('atoms', [])],
        
        # Bond-level information
        'bond_sources': [bond.get('i', '') for bond in graph_data.get('bonds', [])],
        'bond_targets': [bond.get('j', '') for bond in graph_data.get('bonds', [])],
        'bond_orders': [bond.get('order', 0) for bond in graph_data.get('bonds', [])],
        
        # Element statistics
        'unique_elements': list(set(atom.get('el', '') for atom in graph_data.get('atoms', []))),
        'element_counts': {el: sum(1 for atom in graph_data.get('atoms', []) if atom.get('el') == el) 
                          for el in set(atom.get('el', '') for atom in graph_data.get('atoms', []))},
        
        # Bond order statistics
        'unique_bond_orders': list(set(bond.get('order', 0) for bond in graph_data.get('bonds', []))),
        'bond_order_counts': {order: sum(1 for bond in graph_data.get('bonds', []) if bond.get('order') == order) 
                             for order in set(bond.get('order', 0) for bond in graph_data.get('bonds', []))},
    }
    
    # Graph structure data
    atoms = graph_data.get('atoms', [])
    bonds = graph_data.get('bonds', [])
    
    # Handle negative examples: ensure reactive_atoms and reactive_pairs are lists (not None)
    reactive_atoms = response_data.get('reactive_atoms', []) or []
    reactive_pairs = response_data.get('reactive_pairs', []) or []
    
    # Ensure they are lists (handle case where they might be None)
    if reactive_atoms is None:
        reactive_atoms = []
    if reactive_pairs is None:
        reactive_pairs = []
    
    # Ensure reactive_atoms is a list of strings
    if reactive_atoms and not isinstance(reactive_atoms, list):
        reactive_atoms = [str(reactive_atoms)]
    reactive_atoms = [str(a) for a in reactive_atoms if a is not None]
    
    # Ensure reactive_pairs is a list
    if reactive_pairs and not isinstance(reactive_pairs, list):
        reactive_pairs = []
    
    # Self-consistency: if no reactive_atoms provided but reactive_pairs exist,
    # infer reactive atoms as those appearing in any reactive pair
    if (not reactive_atoms) and reactive_pairs:
        inferred_atoms = []
        for pair in reactive_pairs:
            if isinstance(pair, (list, tuple)) and len(pair) >= 2:
                inferred_atoms.append(str(pair[0]))
                inferred_atoms.append(str(pair[1]))
        if inferred_atoms:
            reactive_atoms = sorted(set(inferred_atoms))

    # Self-consistency: if there are no reactive_pairs, then there should be no reactive_atoms
    # This handles negative examples (non-reactive molecules)
    if not reactive_pairs:
        reactive_atoms = []

    # Add reactive atom/pair counts to parsed data
    parsed_data.update({
        'num_reactive_atoms': len(reactive_atoms),
        'num_reactive_pairs': len(reactive_pairs),
        'reactive_atoms': reactive_atoms,
        'reactive_pairs': reactive_pairs,
    })
    
    if atoms and bonds:
        # Create atom ID mapping
        atom_id_map = {atom['id']: i for i, atom in enumerate(atoms)}
        
        # Add atom ID mapping to parsed data
        parsed_data['atom_id_map'] = atom_id_map
        
        # Create basic graph features using MoleculeFeaturizer
        try:
            node_features = _GLOBAL_FEATURIZER.create_node_features(atoms, bonds)
            edge_features = _GLOBAL_FEATURIZER.create_edge_features(bonds, atoms)
        except Exception as e:
            print(f"Error creating features: {e}")
            print(f"Atoms: {len(atoms)}, Bonds: {len(bonds)}")
            # Create empty features as fallback
            node_features = np.array([])
            edge_features = np.array([])
        
        # Create labels
        node_labels = create_reactive_labels(atoms, reactive_atoms)
        # Ensure metadata counts are consistent with labels actually created
        parsed_data['num_reactive_atoms'] = int(node_labels.sum())
        parsed_data['num_reactive_pairs'] = int(len(reactive_pairs))

        # Parse transition strings if requested
        if include_transitions:
            (
                breaking_pairs_ids,
                breaking_pairs_idx,
                forming_pairs_ids,
                forming_pairs_idx,
                break_labels_initial,
                edge_labels_initial
            ) = _parse_transition_strings(reactive_pairs, bonds, atoms, atom_id_map)
        else:
            # Fallback to simple pairs without transition strings (for backward compatibility)
            breaking_pairs_ids = []
            breaking_pairs_idx = []
            forming_pairs_ids = []
            forming_pairs_idx = []
            break_labels_initial = np.zeros(len(bonds), dtype=np.int32)
            edge_labels_initial = np.zeros(len(bonds), dtype=np.int32)
            
            # Simple classification without transitions
            for rp in reactive_pairs:
                if not isinstance(rp, (list, tuple)) or len(rp) < 2:
                    continue
                ai, aj = str(rp[0]), str(rp[1])
                trans = str(rp[2]) if len(rp) >= 3 else ''
                before, after = '', ''
                if '->' in trans:
                    parts = trans.split('->')
                    if len(parts) == 2:
                        before = _norm_token(parts[0])
                        after = _norm_token(parts[1])
                
                if ai not in atom_id_map or aj not in atom_id_map:
                    continue
                ii, jj = atom_id_map[ai], atom_id_map[aj]
                u, v = (ii, jj) if ii <= jj else (jj, ii)
                # pairs_idx uses response order (ii, jj)
                
                before_is_edge = before in ['1', '2', '3']
                before_is_none = before in ['0', 'NaN']
                after_is_edge = after in ['1', '2', '3']
                after_is_none = after in ['0', 'NaN']
                
                # Find bond index
                bi = None
                for bond_idx, b in enumerate(bonds):
                    si = atom_id_map.get(b.get('i'))
                    sj = atom_id_map.get(b.get('j'))
                    if si is None or sj is None:
                        continue
                    a, c = (si, sj) if si <= sj else (sj, si)
                    if (a, c) == (u, v):
                        bi = bond_idx
                        break
                
                if before_is_edge and after_is_none:
                    breaking_pairs_ids.append((ai, aj))
                    breaking_pairs_idx.append((ii, jj))
                    if bi is not None:
                        break_labels_initial[bi] = 1
                        edge_labels_initial[bi] = 1
                elif before_is_none and after_is_edge:
                    forming_pairs_ids.append((ai, aj))
                    forming_pairs_idx.append((ii, jj))

        # Create edge lists
        src_nodes = np.array([atom_id_map.get(bond.get('i', ''), -1) for bond in bonds])
        dst_nodes = np.array([atom_id_map.get(bond.get('j', ''), -1) for bond in bonds])

        # Add reverse edges for undirected graph
        src_nodes_full = np.concatenate([src_nodes, dst_nodes])
        dst_nodes_full = np.concatenate([dst_nodes, src_nodes])
        src_nodes = src_nodes_full
        dst_nodes = dst_nodes_full

        # Duplicate labels for reverse edges
        edge_labels = np.concatenate([edge_labels_initial, edge_labels_initial])
        edge_break_labels = np.concatenate([break_labels_initial, break_labels_initial])
        edge_features = np.concatenate([edge_features, edge_features])
        
        # Add isolated atoms as nodes with no edges
        all_atom_indices = set(range(len(atoms)))
        connected_atom_indices = set(src_nodes) | set(dst_nodes)
        isolated_atom_indices = all_atom_indices - connected_atom_indices
        
        # Add isolated atoms as self-loops (they'll be filtered out by DGL)
        if isolated_atom_indices:
            isolated_indices = np.array(list(isolated_atom_indices))
            src_nodes = np.concatenate([src_nodes, isolated_indices])
            dst_nodes = np.concatenate([dst_nodes, isolated_indices])
            # Add dummy edge features and labels for isolated atoms
            isolated_edge_features = np.zeros((len(isolated_indices), edge_features.shape[1]))
            isolated_edge_labels = np.zeros(len(isolated_indices))
            edge_features = np.concatenate([edge_features, isolated_edge_features])
            edge_labels = np.concatenate([edge_labels, isolated_edge_labels])
            # For breaking labels, isolated edges are non-breaking
            edge_break_labels = np.concatenate([edge_break_labels, np.zeros(len(isolated_indices), dtype=np.int32)])
        
        # Add graph structure to parsed data
        parsed_data.update({
            'node_features': node_features,
            'edge_features': edge_features,
            'src_nodes': src_nodes,
            'dst_nodes': dst_nodes,
            'node_labels': node_labels,
            'edge_labels': edge_labels,
            'atom_id_map': atom_id_map,
            # Fields for explicit breaking/forming supervision
            'edge_break_labels': edge_break_labels,
            'breaking_pairs_ids': breaking_pairs_ids,
            'breaking_pairs_idx': breaking_pairs_idx,
            'forming_pairs_ids': forming_pairs_ids,
            'forming_pairs_idx': forming_pairs_idx,
            'breaking_count': int(len(breaking_pairs_ids)),
            'forming_count': int(len(forming_pairs_ids)),
        })
        
    else:
        raise ValueError("No graph data found")
    
    return parsed_data

