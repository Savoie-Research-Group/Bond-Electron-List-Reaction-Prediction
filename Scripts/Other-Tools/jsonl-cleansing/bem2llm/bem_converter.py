#!/usr/bin/env python3
"""
bem_converter.py

A clean API for converting Bond-Electron Matrices (BEM) to compressed adjacency 
list format for LLM reaction prediction.

This module provides simple functions that can be imported and used directly
without needing YARP, if you already have the BEM matrix.

Example usage:
    
    import numpy as np
    from bem_converter import bem_to_compressed, create_llm_prompt
    
    # Your BEM matrix (n_atoms x n_atoms)
    bem = np.array([
        [0, 1, 1, 0],  # C0 bonded to C1, C2
        [1, 0, 0, 2],  # C1 bonded to C0, double bond to O3
        [1, 0, 0, 0],  # C2 bonded to C0
        [0, 2, 0, 0],  # O3 double bonded to C1
    ])
    elements = ['C', 'C', 'C', 'O']
    
    # Convert to compressed format
    graph_str = bem_to_compressed(bem, elements)
    print(graph_str)  # "C0-C1,C2 C1-O3/4= C2"
    
    # Create full prompt for LLM
    prompt = create_llm_prompt(graph_str)
    print(prompt)
"""

import numpy as np
from typing import List, Dict, Tuple, Optional
from collections import defaultdict
import re
import json


# =============================================================================
# Constants
# =============================================================================

# Default valence electrons for common elements (lone pair electrons)
DEFAULT_VALENCE = {
    'H': 0, 'He': 0,
    'Li': 0, 'Be': 0, 'B': 0, 'C': 0, 'N': 2, 'O': 4, 'F': 6, 'Ne': 0,
    'Na': 0, 'Mg': 0, 'Al': 0, 'Si': 0, 'P': 2, 'S': 4, 'Cl': 6, 'Ar': 0,
    'K': 0, 'Ca': 0, 'Br': 6, 'I': 6,
    # Transition metals typically shown with d-electrons
    'Fe': 6, 'Co': 7, 'Ni': 8, 'Cu': 10, 'Zn': 10,
    'Pd': 10, 'Pt': 10, 'Au': 10, 'Ag': 10,
}

# Prompt template for multi-class (class-agnostic) prediction
PROMPT_MULTI = """You are a computational chemist. Predict which atom pairs change bond order (σ-crossing only).
Schema: ID-neighbors bond:1=default,^=dative,==dbl,#=trpl /e=valence(default 0). Output: ID1-ID2:b>a;... n=NaN. Only:{{n,0}}↔{{1,2,3}}. Exclude n↔0,≥1↔≥1.
reactant_graph:
{graph}"""

# Prompt template for single-class (reaction-class-specific) prediction
PROMPT_SINGLE = """You are a computational chemist. Given the reaction class and reactant graph, predict reactive site pairs.
### CLASS: {rxn_class} ###
Schema: ID-neighbors bond:1=default,^=dative,==dbl,#=trpl /e=valence(default 0). Output: P|ID1-ID2:b>a;... or N|NONE. n=NaN. Only σ-crossing:{{{{n,0}}}}↔{{{{1,2,3}}}}. Exclude n↔0, ≥1↔≥1.
reactant_graph:
{graph}"""


# =============================================================================
# Core Conversion Functions
# =============================================================================

def _atom_sort_key(atom_id: str) -> Tuple[str, int]:
    """Sort key for atom IDs: element first, then number."""
    match = re.match(r'([A-Za-z]+)(\d+)', atom_id)
    if match:
        elem, num = match.groups()
        return (elem, int(num))
    return (atom_id, 0)


def _bond_symbol(order: int) -> str:
    """Convert bond order to symbol."""
    if order == 0:
        return '^'  # dative
    elif order == 1:
        return ''   # single (implicit)
    elif order == 2:
        return '='  # double
    elif order == 3:
        return '#'  # triple
    else:
        return f':{order}'  # higher orders (4, 5, 6 for metals)


def bem_to_compressed(bem: np.ndarray, elements: List[str], 
                      valence_map: Optional[Dict[str, int]] = None,
                      include_default_valence: bool = True) -> str:
    """
    Convert a Bond-Electron Matrix to compressed adjacency list format.
    
    Args:
        bem: Bond-electron matrix (n x n numpy array)
              - bem[i,j] = bond order between atoms i and j
              - 0 = dative bond, 1 = single, 2 = double, 3 = triple
        elements: List of element symbols (e.g., ['C', 'C', 'O', 'H', 'H', 'H'])
        valence_map: Optional dict of {atom_id: valence_electrons}
                     If not provided, uses DEFAULT_VALENCE
        include_default_valence: If True, annotates atoms with known non-zero valence
        
    Returns:
        Compressed adjacency string, e.g.:
        "C0-C1,C2,H3,H4 C1-O5/4= H3 H4"
        
    Format specification:
        - Each entry: CENTER-NEIGHBOR1,NEIGHBOR2,...
        - Bond symbols: (none)=single, ^=dative, ==double, #=triple
        - Valence: /e suffix for non-zero valence electrons
        - Isolated atoms listed at the end
    """
    n = bem.shape[0]
    
    # Create atom IDs
    atom_ids = [f"{elements[i]}{i}" for i in range(n)]
    
    # Build valence map
    if valence_map is None and include_default_valence:
        valence_map = {}
        for i, elem in enumerate(elements):
            val = DEFAULT_VALENCE.get(elem, 0)
            if val > 0:
                valence_map[atom_ids[i]] = val
    elif valence_map is None:
        valence_map = {}
    
    # Build adjacency dict
    adj = defaultdict(list)
    atoms_with_bonds = set()
    
    for i in range(n):
        for j in range(i + 1, n):
            order = int(bem[i, j])
            if order >= 0 and (order > 0 or bem[i, j] != 0):
                # Only include actual bonds
                if order >= 1:  # Single or higher
                    adj[atom_ids[i]].append((atom_ids[j], order))
                    atoms_with_bonds.add(atom_ids[i])
                    atoms_with_bonds.add(atom_ids[j])
                elif order == 0 and bem[i, j] == 0:
                    # Check if this is meant to be a dative bond
                    # In some BEM representations, dative bonds might be stored differently
                    pass  # Skip true zeros
    
    # Track atoms whose valence has been noted
    valence_noted = set()
    
    # Build compressed entries
    entries = []
    
    for center in sorted(adj.keys(), key=_atom_sort_key):
        neighbors = adj[center]
        if not neighbors:
            continue
        
        neighbor_parts = []
        for neighbor, order in sorted(neighbors, key=lambda x: _atom_sort_key(x[0])):
            part = neighbor
            
            # Add valence on first occurrence (before bond symbol)
            if neighbor in valence_map and neighbor not in valence_noted:
                part += f"/{valence_map[neighbor]}"
                valence_noted.add(neighbor)
            
            # Add bond symbol AFTER valence (skip for single bonds)
            sym = _bond_symbol(order)
            if sym:
                part += sym
            
            neighbor_parts.append(part)
        
        # Center atom string (with valence if needed)
        center_str = center
        if center in valence_map and center not in valence_noted:
            center_str += f"/{valence_map[center]}"
            valence_noted.add(center)
        
        entries.append(f"{center_str}-{','.join(neighbor_parts)}")
    
    # Add isolated atoms
    for i, atom_id in enumerate(atom_ids):
        if atom_id not in atoms_with_bonds:
            if atom_id in valence_map and atom_id not in valence_noted:
                entries.append(f"{atom_id}/{valence_map[atom_id]}")
            else:
                entries.append(atom_id)
    
    return ' '.join(entries)


def create_llm_prompt(graph_str: str, 
                      prompt_type: str = 'multi',
                      rxn_class: str = None) -> str:
    """
    Create the full LLM prompt with the graph.
    
    Args:
        graph_str: Compressed adjacency string from bem_to_compressed()
        prompt_type: 'multi' (class-agnostic) or 'single' (with reaction class)
        rxn_class: Reaction class name (required if prompt_type='single')
        
    Returns:
        Full prompt string ready for LLM
    """
    if prompt_type == 'single':
        if rxn_class is None:
            raise ValueError("rxn_class required for single prompt type")
        return PROMPT_SINGLE.format(graph=graph_str, rxn_class=rxn_class)
    else:
        return PROMPT_MULTI.format(graph=graph_str)


def create_jsonl_entry(graph_str: str,
                       prompt_type: str = 'multi',
                       rxn_class: str = None,
                       source: str = None,
                       metadata: dict = None) -> dict:
    """
    Create a JSONL entry for LLM prediction.
    
    Args:
        graph_str: Compressed adjacency string
        prompt_type: 'multi' or 'single'
        rxn_class: Reaction class (if single)
        source: Source identifier (optional)
        metadata: Additional metadata (optional)
        
    Returns:
        Dict ready for JSON serialization
    """
    entry = {
        'prompt': create_llm_prompt(graph_str, prompt_type, rxn_class),
        'response': '',  # To be filled by LLM
    }
    
    if source:
        entry['_source'] = source
    if metadata:
        entry.update(metadata)
    
    return entry


# =============================================================================
# Utility Functions
# =============================================================================

def parse_response(response: str) -> List[Dict]:
    """
    Parse LLM response into structured bond changes.
    
    Args:
        response: LLM response string, e.g., "C0-O1:n>1;C2-C3:1>n"
        
    Returns:
        List of bond change dicts with keys:
        - atom1, atom2: Atom IDs
        - before, after: Bond orders ('n' for NaN, or int)
        - is_forming, is_breaking: Boolean flags
    """
    if not response or not response.strip():
        return []
    
    # Handle plausibility prefix if present
    if response.startswith('P|'):
        response = response[2:]
    elif response.startswith('N|'):
        return []  # Not plausible
    
    changes = []
    pattern = re.compile(r'([A-Za-z]+\d+)-([A-Za-z]+\d+):(\w+)>(\w+)')
    
    for match in pattern.finditer(response):
        atom1, atom2, before, after = match.groups()
        
        # Convert 'n' to None, digits to int
        before_val = None if before.lower() == 'n' else int(before)
        after_val = None if after.lower() == 'n' else int(after)
        
        is_forming = (before_val is None or before_val == 0) and (after_val is not None and after_val >= 1)
        is_breaking = (before_val is not None and before_val >= 1) and (after_val is None or after_val == 0)
        
        changes.append({
            'atom1': atom1,
            'atom2': atom2,
            'before': before_val,
            'after': after_val,
            'is_forming': is_forming,
            'is_breaking': is_breaking,
        })
    
    return changes


def compressed_to_bem(graph_str: str) -> Tuple[np.ndarray, List[str]]:
    """
    Convert compressed adjacency string back to BEM matrix.
    (Inverse of bem_to_compressed)
    
    Args:
        graph_str: Compressed adjacency string
        
    Returns:
        (bem, elements) tuple
    """
    # Parse all atoms and bonds
    all_atoms = set()
    bonds = []
    
    # Reverse bond symbol mapping
    symbol_to_order = {'^': 0, '=': 2, '#': 3}
    
    for entry in graph_str.split():
        entry = entry.strip()
        if not entry:
            continue
        
        if '-' in entry:
            center, neighbors_str = entry.split('-', 1)
            
            # Remove valence from center
            if '/' in center:
                center = center.rsplit('/', 1)[0]
            all_atoms.add(center)
            
            for neighbor in neighbors_str.split(','):
                neighbor = neighbor.strip()
                if not neighbor:
                    continue
                    
                # Determine bond order
                order = 1  # default single
                
                # Check for :N format (higher order bonds)
                if ':' in neighbor:
                    neighbor, order_str = neighbor.rsplit(':', 1)
                    order = int(order_str)
                else:
                    # Check for symbol at end (^, =, #)
                    for sym, ord_val in symbol_to_order.items():
                        if neighbor.endswith(sym):
                            order = ord_val
                            neighbor = neighbor[:-1]
                            break
                
                # Remove valence
                if '/' in neighbor:
                    neighbor = neighbor.rsplit('/', 1)[0]
                
                all_atoms.add(neighbor)
                bonds.append((center, neighbor, order))
        else:
            # Isolated atom
            if '/' in entry:
                entry = entry.rsplit('/', 1)[0]
            all_atoms.add(entry)
    
    # Sort atoms by element then number
    sorted_atoms = sorted(all_atoms, key=_atom_sort_key)
    atom_to_idx = {a: i for i, a in enumerate(sorted_atoms)}
    
    # Extract elements
    elements = []
    for atom in sorted_atoms:
        match = re.match(r'([A-Za-z]+)\d+', atom)
        elements.append(match.group(1) if match else 'X')
    
    # Build BEM
    n = len(sorted_atoms)
    bem = np.zeros((n, n), dtype=np.int32)
    
    for a1, a2, order in bonds:
        i, j = atom_to_idx[a1], atom_to_idx[a2]
        bem[i, j] = order
        bem[j, i] = order
    
    return bem, elements


# =============================================================================
# Demo / Testing
# =============================================================================

def demo():
    """Run a quick demo of the conversion."""
    print("=" * 60)
    print("BEM Converter Demo")
    print("=" * 60)
    
    # Example: molecule with various bond types
    # C0=C1-C2 with O3 (double bonded to C1) and hydrogens
    bem = np.array([
        [0, 2, 0, 0, 1, 1, 0, 0, 0],  # C0: double to C1, single to H4,H5
        [2, 0, 1, 2, 0, 0, 0, 0, 0],  # C1: double to C0, single to C2, double to O3
        [0, 1, 0, 0, 0, 0, 1, 1, 1],  # C2: single to C1, single to H6,H7,H8
        [0, 2, 0, 0, 0, 0, 0, 0, 0],  # O3: double to C1
        [1, 0, 0, 0, 0, 0, 0, 0, 0],  # H4: single to C0
        [1, 0, 0, 0, 0, 0, 0, 0, 0],  # H5: single to C0
        [0, 0, 1, 0, 0, 0, 0, 0, 0],  # H6: single to C2
        [0, 0, 1, 0, 0, 0, 0, 0, 0],  # H7: single to C2
        [0, 0, 1, 0, 0, 0, 0, 0, 0],  # H8: single to C2
    ])
    elements = ['C', 'C', 'C', 'O', 'H', 'H', 'H', 'H', 'H']
    
    print(f"\nInput BEM shape: {bem.shape}")
    print(f"Elements: {elements}")
    print(f"\nBEM matrix (upper triangle):")
    for i in range(len(elements)):
        for j in range(i+1, len(elements)):
            if bem[i,j] > 0:
                print(f"  {elements[i]}{i}-{elements[j]}{j}: {bem[i,j]}")
    
    # Convert to compressed format
    graph_str = bem_to_compressed(bem, elements)
    print(f"\nCompressed graph:")
    print(f"  {graph_str}")
    
    # Verify bond symbols appear correctly
    print(f"\nExpected features:")
    print(f"  - Double bonds shown as '=' (e.g., C0=C1)")
    print(f"  - Single bonds implicit (no symbol)")
    print(f"  - O3 should have /4 for valence electrons")
    
    # Create prompt
    prompt = create_llm_prompt(graph_str)
    print(f"\nFull prompt:")
    print("-" * 40)
    print(prompt)
    print("-" * 40)
    
    # Create JSONL entry
    entry = create_jsonl_entry(graph_str, source="demo_molecule")
    print(f"\nJSONL entry (truncated):")
    entry_str = json.dumps(entry, indent=2)
    if len(entry_str) > 400:
        print(entry_str[:400] + "...")
    else:
        print(entry_str)
    
    # Round-trip test
    print(f"\n--- Round-trip Test ---")
    bem_recovered, elements_recovered = compressed_to_bem(graph_str)
    print(f"  Original shape: {bem.shape}, Recovered shape: {bem_recovered.shape}")
    print(f"  Original elements: {elements}")
    print(f"  Recovered elements: {elements_recovered}")
    
    # Check if BEMs match (accounting for possible reordering)
    if bem.shape == bem_recovered.shape:
        match = np.array_equal(bem, bem_recovered)
        print(f"  BEM matrices equal: {match}")
        if not match:
            print("  Differences:")
            for i in range(len(elements)):
                for j in range(i+1, len(elements)):
                    if bem[i,j] != bem_recovered[i,j]:
                        print(f"    [{i},{j}]: {bem[i,j]} vs {bem_recovered[i,j]}")
    else:
        print(f"  Shape mismatch - cannot compare directly")


if __name__ == '__main__':
    demo()

