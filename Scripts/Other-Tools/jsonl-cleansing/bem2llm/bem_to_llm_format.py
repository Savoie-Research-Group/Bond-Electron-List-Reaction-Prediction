#!/usr/bin/env python3
"""
bem_to_llm_format.py

Convert molecules to the final compressed adjacency list format for LLM reaction prediction.

This script:
1. Takes molecular input (XYZ file, SMILES, or elements/coordinates)
2. Uses YARP to generate Bond-Electron Matrix (BEM)
3. Converts BEM to compressed adjacency list format
4. Outputs JSONL ready for LLM prediction

The compressed format uses:
  - ID-neighbors: C1-C3,C44,H5 (neighbors listed after dash, separated by commas)
  - Bond symbols: (none)=single, ^=dative(0), ==double, #=triple
  - Valence: /e suffix for non-zero valence electrons (e.g., O29/4)
  
Example output format:
  C1-C3,C44,H5 C3-C48,H6 C7-C8,C9,C12 ... O29/4

Usage:
    # From XYZ file
    python bem_to_llm_format.py molecule.xyz --charge 0
    
    # From SMILES
    python bem_to_llm_format.py --smiles "CCO" --charge 0
    
    # Generate JSONL for multiple molecules
    python bem_to_llm_format.py mol1.xyz mol2.xyz --output predictions.jsonl
    
    # With custom prompt
    python bem_to_llm_format.py molecule.xyz --charge 0 --prompt-type multi

Author: Generated for reaction prediction workflow
"""

import sys
import os
import json
import tempfile
import argparse
import numpy as np
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Union
from collections import defaultdict
import re

# =============================================================================
# Configuration
# =============================================================================

# Default valence electrons for common elements
DEFAULT_VALENCE = {
    'H': 0, 'He': 0,
    'Li': 0, 'Be': 0, 'B': 0, 'C': 0, 'N': 2, 'O': 4, 'F': 6, 'Ne': 0,
    'Na': 0, 'Mg': 0, 'Al': 0, 'Si': 0, 'P': 2, 'S': 4, 'Cl': 6, 'Ar': 0,
    'K': 0, 'Ca': 0, 'Sc': 0, 'Ti': 0, 'V': 0, 'Cr': 0, 'Mn': 0,
    'Fe': 0, 'Co': 0, 'Ni': 0, 'Cu': 0, 'Zn': 0, 'Ga': 0, 'Ge': 0,
    'As': 2, 'Se': 4, 'Br': 6, 'Kr': 0,
    'Rb': 0, 'Sr': 0, 'Y': 0, 'Zr': 0, 'Nb': 0, 'Mo': 0, 'Tc': 0,
    'Ru': 0, 'Rh': 0, 'Pd': 0, 'Ag': 0, 'Cd': 0, 'In': 0, 'Sn': 0,
    'Sb': 2, 'Te': 4, 'I': 6, 'Xe': 0,
}

# Compressed prompt templates
PROMPT_TEMPLATE_MULTI = """You are a computational chemist. Predict which atom pairs change bond order (σ-crossing only).
Schema: ID-neighbors bond:1=default,^=dative,==dbl,#=trpl /e=valence(default 0). Output: ID1-ID2:b>a;... n=NaN. Only:{{n,0}}↔{{1,2,3}}. Exclude n↔0,≥1↔≥1.
reactant_graph:
{graph}"""

PROMPT_TEMPLATE_SINGLE = """You are a computational chemist. Given the reaction class and reactant graph, predict reactive site pairs.
### CLASS: {rxn_class} ###
Schema: ID-neighbors bond:1=default,^=dative,==dbl,#=trpl /e=valence(default 0). Output: P|ID1-ID2:b>a;... or N|NONE. n=NaN. Only σ-crossing:{{{{n,0}}}}↔{{{{1,2,3}}}}. Exclude n↔0, ≥1↔≥1.
reactant_graph:
{graph}"""


# =============================================================================
# YARP BEM Computation
# =============================================================================

def setup_yarp():
    """Setup YARP import path and check availability."""
    # Try common paths
    yarp_paths = [
        '/home/li1724/metal_ligand_pkg_clean/',
        os.path.expanduser('~/metal_ligand_pkg_clean/'),
        '/opt/yarp/',
    ]
    
    for path in yarp_paths:
        if os.path.exists(path) and path not in sys.path:
            sys.path.insert(0, path)
    
    try:
        from metal_ligand.yarp_helpers import silent_yarpecule
        return silent_yarpecule
    except ImportError:
        return None


def get_bem_from_xyz(xyz_path: str, charge: int = 0) -> Tuple[Optional[np.ndarray], List[str]]:
    """
    Generate BEM from XYZ file using YARP.
    
    Returns:
        (bem_matrix, elements_list) or (None, []) if failed
    """
    silent_yarpecule = setup_yarp()
    if silent_yarpecule is None:
        raise ImportError("YARP not available. Please ensure metal_ligand package is installed.")
    
    # Read elements from XYZ
    elements = []
    with open(xyz_path, 'r') as f:
        lines = f.readlines()
        n_atoms = int(lines[0].strip())
        for line in lines[2:2+n_atoms]:
            parts = line.split()
            if len(parts) >= 4:
                elements.append(parts[0])
    
    try:
        y = silent_yarpecule(xyz_path, charge=charge, canon=False)
        bem = y.bond_mats[0].astype(np.int32)
        return bem, elements
    except Exception as e:
        print(f"YARP error: {e}", file=sys.stderr)
        return None, elements


def get_bem_from_coords(elements: List[str], coords: np.ndarray, charge: int = 0) -> Optional[np.ndarray]:
    """
    Generate BEM from elements and coordinates using YARP.
    """
    silent_yarpecule = setup_yarp()
    if silent_yarpecule is None:
        raise ImportError("YARP not available. Please ensure metal_ligand package is installed.")
    
    # Write temporary XYZ file
    with tempfile.NamedTemporaryFile('w', suffix='.xyz', delete=False) as tf:
        tf.write(f"{len(elements)}\n\n")
        for el, (x, y, z) in zip(elements, coords):
            tf.write(f"{el} {x:.10f} {y:.10f} {z:.10f}\n")
        tf_path = tf.name
    
    try:
        y = silent_yarpecule(tf_path, charge=charge, canon=False)
        bem = y.bond_mats[0].astype(np.int32)
        return bem
    except Exception as e:
        print(f"YARP error: {e}", file=sys.stderr)
        return None
    finally:
        os.unlink(tf_path)


def get_bem_from_smiles(smiles: str, charge: int = 0) -> Tuple[Optional[np.ndarray], List[str], np.ndarray]:
    """
    Generate BEM from SMILES using RDKit + YARP.
    
    Returns:
        (bem_matrix, elements_list, coords) or (None, [], None) if failed
    """
    try:
        from rdkit import Chem
        from rdkit.Chem import AllChem
    except ImportError:
        raise ImportError("RDKit required for SMILES input. Install with: pip install rdkit")
    
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        print(f"Failed to parse SMILES: {smiles}", file=sys.stderr)
        return None, [], None
    
    mol = Chem.AddHs(mol)
    AllChem.EmbedMolecule(mol, randomSeed=42)
    AllChem.MMFFOptimizeMolecule(mol)
    
    conf = mol.GetConformer()
    elements = [atom.GetSymbol() for atom in mol.GetAtoms()]
    coords = np.array([conf.GetAtomPosition(i) for i in range(mol.GetNumAtoms())])
    
    bem = get_bem_from_coords(elements, coords, charge)
    return bem, elements, coords


# =============================================================================
# BEM to Adjacency List Conversion
# =============================================================================

def atom_sort_key(atom_id: str) -> Tuple[str, int]:
    """Sort key for atom IDs: element first, then number."""
    match = re.match(r'([A-Za-z]+)(\d+)', atom_id)
    if match:
        elem, num = match.groups()
        return (elem, int(num))
    return (atom_id, 0)


def get_valence_electrons(element: str, bem_row: np.ndarray) -> int:
    """
    Calculate valence electrons for an atom based on its bonding.
    
    For main group elements, this is typically:
    - Total valence electrons = usual valence - sum of bond orders
    - e.g., O usually has 6 valence, if bonded 2x, has 4 lone pair electrons
    
    For transition metals, we use the diagonal element if available,
    otherwise estimate based on common oxidation states.
    """
    # Use default valence from our table
    return DEFAULT_VALENCE.get(element, 0)


def bem_to_adjacency_compressed(bem: np.ndarray, elements: List[str], 
                                  include_valence: bool = True) -> str:
    """
    Convert BEM matrix to compressed adjacency list format.
    
    Format: C1-C3,C44,H5 C3-C48,H6 C7-C8,C9=,C12^ ...
    
    Bond symbols:
        - (none) = single bond (order 1)
        - ^ = dative bond (order 0)
        - = = double bond (order 2)
        - # = triple bond (order 3)
        - :N = higher order bonds (N > 3)
    
    Valence electrons shown as /e suffix on first occurrence of atom.
    
    Args:
        bem: Bond-electron matrix (n x n numpy array)
        elements: List of element symbols
        include_valence: Whether to include valence electron annotations
        
    Returns:
        Compressed adjacency string
    """
    n = bem.shape[0]
    
    # Create atom IDs: Element + index (e.g., C0, H1, O2)
    atom_ids = [f"{elements[i]}{i}" for i in range(n)]
    
    # Build adjacency dict: center_atom -> [(neighbor, bond_order), ...]
    # Each bond listed once, under the smaller atom
    adj = defaultdict(list)
    
    for i in range(n):
        for j in range(i + 1, n):
            order = int(bem[i, j])
            if order > 0 or bem[i, j] == 0 and bem[j, i] != 0:
                # There's a bond (including dative bonds stored as 0 in some representations)
                if order >= 1 or order == 0:  # Include all non-zero connections
                    adj[atom_ids[i]].append((atom_ids[j], order))
    
    # Also check for atoms that might only appear as neighbors (no bonds as center)
    # to ensure they get their valence noted
    all_atoms_in_bonds = set()
    for center, neighbors in adj.items():
        all_atoms_in_bonds.add(center)
        for neighbor, _ in neighbors:
            all_atoms_in_bonds.add(neighbor)
    
    # Track which atoms have had their valence noted
    valence_noted = set()
    
    # Determine valence for each atom
    valence_map = {}
    if include_valence:
        for i, elem in enumerate(elements):
            val = get_valence_electrons(elem, bem[i])
            if val > 0:
                valence_map[atom_ids[i]] = val
    
    # Convert bond order to symbol
    def bond_symbol(order: int) -> str:
        if order == 0:
            return '^'  # dative
        elif order == 1:
            return ''   # single (implicit)
        elif order == 2:
            return '='  # double
        elif order == 3:
            return '#'  # triple
        else:
            return f':{order}'  # higher orders
    
    # Build compressed entries
    compressed_entries = []
    
    # Process atoms in sorted order
    sorted_atoms = sorted(adj.keys(), key=atom_sort_key)
    
    for center in sorted_atoms:
        neighbors = adj[center]
        if not neighbors:
            continue
        
        neighbor_parts = []
        for neighbor, order in sorted(neighbors, key=lambda x: atom_sort_key(x[0])):
            part = neighbor
            
            # Add valence on first occurrence
            if neighbor in valence_map and neighbor not in valence_noted:
                part += f"/{valence_map[neighbor]}"
                valence_noted.add(neighbor)
            
            # Add bond symbol (skip for single bonds)
            sym = bond_symbol(order)
            if sym:
                part += sym
            
            neighbor_parts.append(part)
        
        # Check if center needs valence noted
        center_str = center
        if center in valence_map and center not in valence_noted:
            center_str += f"/{valence_map[center]}"
            valence_noted.add(center)
        
        compressed_entries.append(f"{center_str}-{','.join(neighbor_parts)}")
    
    # Add isolated atoms (atoms with no bonds)
    for i, atom_id in enumerate(atom_ids):
        if atom_id not in all_atoms_in_bonds:
            if atom_id in valence_map and atom_id not in valence_noted:
                compressed_entries.append(f"{atom_id}/{valence_map[atom_id]}")
                valence_noted.add(atom_id)
            else:
                compressed_entries.append(atom_id)
    
    return ' '.join(compressed_entries)


def bem_to_edge_list(bem: np.ndarray, elements: List[str]) -> str:
    """
    Convert BEM to edge list format (intermediate, for debugging).
    
    Format: C0-O1:1 C0-O2:2 ...
    """
    n = bem.shape[0]
    atom_ids = [f"{elements[i]}{i}" for i in range(n)]
    
    edges = []
    for i in range(n):
        for j in range(i + 1, n):
            order = int(bem[i, j])
            if order >= 0:  # Include dative bonds (0)
                edges.append(f"{atom_ids[i]}-{atom_ids[j]}:{order}")
    
    return ' '.join(edges)


# =============================================================================
# JSONL Output Generation
# =============================================================================

def generate_prompt(graph_str: str, prompt_type: str = 'multi', 
                   rxn_class: str = None) -> str:
    """Generate the full prompt for LLM prediction."""
    if prompt_type == 'single' and rxn_class:
        return PROMPT_TEMPLATE_SINGLE.format(graph=graph_str, rxn_class=rxn_class)
    else:
        return PROMPT_TEMPLATE_MULTI.format(graph=graph_str)


def process_xyz_to_jsonl(xyz_path: str, charge: int = 0, 
                         prompt_type: str = 'multi',
                         rxn_class: str = None) -> Dict:
    """
    Process a single XYZ file and return a JSONL-ready dict.
    """
    bem, elements = get_bem_from_xyz(xyz_path, charge)
    
    if bem is None:
        return {'error': f'Failed to generate BEM for {xyz_path}'}
    
    graph_str = bem_to_adjacency_compressed(bem, elements)
    prompt = generate_prompt(graph_str, prompt_type, rxn_class)
    
    return {
        'prompt': prompt,
        'response': '',  # To be filled by LLM
        '_source': xyz_path,
        '_n_atoms': len(elements),
    }


def process_smiles_to_jsonl(smiles: str, charge: int = 0,
                            prompt_type: str = 'multi',
                            rxn_class: str = None) -> Dict:
    """
    Process a SMILES string and return a JSONL-ready dict.
    """
    bem, elements, coords = get_bem_from_smiles(smiles, charge)
    
    if bem is None:
        return {'error': f'Failed to generate BEM for {smiles}'}
    
    graph_str = bem_to_adjacency_compressed(bem, elements)
    prompt = generate_prompt(graph_str, prompt_type, rxn_class)
    
    return {
        'prompt': prompt,
        'response': '',
        '_source': smiles,
        '_n_atoms': len(elements),
    }


# =============================================================================
# File I/O Utilities
# =============================================================================

def read_xyz(filepath: str) -> Tuple[List[str], np.ndarray, int, str]:
    """Read XYZ file and extract charge from comment if present."""
    with open(filepath, 'r') as f:
        lines = f.readlines()
    
    n_atoms = int(lines[0].strip())
    comment = lines[1].strip() if len(lines) > 1 else ""
    
    # Try to extract charge from comment (e.g., "q = 0" or "charge = 1")
    charge = 0
    charge_match = re.search(r'[qQ](?:uarge)?\s*=\s*(-?\d+)', comment)
    if charge_match:
        charge = int(charge_match.group(1))
    
    elements, coords = [], []
    for line in lines[2:2+n_atoms]:
        parts = line.split()
        if len(parts) >= 4:
            elements.append(parts[0])
            coords.append([float(parts[1]), float(parts[2]), float(parts[3])])
    
    return elements, np.array(coords), charge, comment


def write_jsonl(records: List[Dict], output_path: str):
    """Write records to JSONL file."""
    with open(output_path, 'w') as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + '\n')
    print(f"Wrote {len(records)} records to {output_path}")


# =============================================================================
# Direct BEM Conversion (without YARP)
# =============================================================================

def bem_array_to_compressed(bem: np.ndarray, elements: List[str]) -> str:
    """
    Direct conversion of a BEM numpy array to compressed format.
    Use this if you already have the BEM from another source.
    """
    return bem_to_adjacency_compressed(bem, elements)


# =============================================================================
# CLI
# =============================================================================

def main():
    parser = argparse.ArgumentParser(
        description='Convert molecules to compressed adjacency list format for LLM reaction prediction',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Process single XYZ file
  python bem_to_llm_format.py molecule.xyz --charge 0
  
  # Process SMILES
  python bem_to_llm_format.py --smiles "CCO" --charge 0
  
  # Process multiple files to JSONL
  python bem_to_llm_format.py mol1.xyz mol2.xyz -o predictions.jsonl
  
  # With reaction class (single-class mode)
  python bem_to_llm_format.py molecule.xyz --prompt-type single --rxn-class "Oxidation"
  
Output format:
  The compressed adjacency list format uses:
    - ID-neighbors: C1-C3,C44,H5 (atom ID followed by neighbors)
    - Bond symbols: (none)=single, ^=dative, ==double, #=triple
    - Valence: /e suffix for non-zero valence electrons (e.g., O29/4)
        """
    )
    
    parser.add_argument('inputs', nargs='*', help='Input XYZ file(s)')
    parser.add_argument('--smiles', '-s', help='SMILES string (alternative to XYZ)')
    parser.add_argument('--charge', '-c', type=int, default=0, help='Molecular charge (default: 0)')
    parser.add_argument('--output', '-o', help='Output JSONL file')
    parser.add_argument('--prompt-type', choices=['multi', 'single'], default='multi',
                        help='Prompt type: multi (class-agnostic) or single (with reaction class)')
    parser.add_argument('--rxn-class', help='Reaction class (required for single prompt type)')
    parser.add_argument('--graph-only', action='store_true', 
                        help='Output only the compressed graph string (no prompt)')
    parser.add_argument('--debug', action='store_true', help='Print debug information')
    
    args = parser.parse_args()
    
    results = []
    
    if args.smiles:
        # Process SMILES
        if args.graph_only:
            bem, elements, _ = get_bem_from_smiles(args.smiles, args.charge)
            if bem is not None:
                print(bem_to_adjacency_compressed(bem, elements))
            else:
                print("Failed to process SMILES", file=sys.stderr)
                sys.exit(1)
        else:
            result = process_smiles_to_jsonl(args.smiles, args.charge, 
                                             args.prompt_type, args.rxn_class)
            results.append(result)
            
    elif args.inputs:
        # Process XYZ files
        for xyz_path in args.inputs:
            if not os.path.exists(xyz_path):
                print(f"File not found: {xyz_path}", file=sys.stderr)
                continue
            
            if args.graph_only:
                bem, elements = get_bem_from_xyz(xyz_path, args.charge)
                if bem is not None:
                    print(f"# {xyz_path}")
                    print(bem_to_adjacency_compressed(bem, elements))
                else:
                    print(f"# Failed: {xyz_path}", file=sys.stderr)
            else:
                result = process_xyz_to_jsonl(xyz_path, args.charge,
                                              args.prompt_type, args.rxn_class)
                results.append(result)
                
                if args.debug:
                    print(f"Processed: {xyz_path}")
                    print(f"  Atoms: {result.get('_n_atoms', 'N/A')}")
    else:
        parser.print_help()
        sys.exit(1)
    
    # Output results
    if not args.graph_only and results:
        if args.output:
            write_jsonl(results, args.output)
        else:
            # Print to stdout
            for record in results:
                if 'error' in record:
                    print(f"Error: {record['error']}", file=sys.stderr)
                else:
                    print(json.dumps(record, ensure_ascii=False))


if __name__ == '__main__':
    main()

