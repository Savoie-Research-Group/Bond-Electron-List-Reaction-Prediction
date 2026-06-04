#!/usr/bin/env python3
"""
xyz_to_jsonl.py

Convert XYZ file(s) to JSONL format for LLM reaction prediction.

Usage:
    # Single file
    python xyz_to_jsonl.py molecule.xyz -o output.jsonl
    
    # Folder of XYZ files
    python xyz_to_jsonl.py ./xyz_folder/ -o output.jsonl
    
    # With charge
    python xyz_to_jsonl.py molecule.xyz -o output.jsonl --charge -1
"""

import sys
import os
import json
import argparse
import tempfile
import numpy as np
from pathlib import Path
from typing import List, Tuple, Optional, Dict
from collections import defaultdict
import re

# =============================================================================
# YARP Setup
# =============================================================================

def setup_yarp():
    """Setup YARP and return the silent_yarpecule function."""
    yarp_paths = [
        '/home/li1724/metal_ligand_pkg_clean/',
        os.path.expanduser('~/metal_ligand_pkg_clean/'),
    ]
    for path in yarp_paths:
        if os.path.exists(path) and path not in sys.path:
            sys.path.insert(0, path)
    
    try:
        from metal_ligand.yarp_helpers import silent_yarpecule
        return silent_yarpecule
    except ImportError:
        return None

SILENT_YARPECULE = setup_yarp()

# =============================================================================
# Constants
# =============================================================================

DEFAULT_VALENCE = {
    'H': 0, 'C': 0, 'N': 2, 'O': 4, 'F': 6, 'P': 2, 'S': 4, 'Cl': 6, 'Br': 6, 'I': 6,
    'Fe': 6, 'Co': 7, 'Ni': 8, 'Cu': 10, 'Zn': 10, 'Pd': 10, 'Pt': 10, 'K': 0, 'Na': 0,
}

PROMPT_TEMPLATE = """You are a computational chemist. Predict which atom pairs change bond order (σ-crossing only).
Schema: ID-neighbors bond:1=default,^=dative,==dbl,#=trpl /e=valence(default 0). Output: ID1-ID2:b>a;... n=NaN. Only:{{n,0}}↔{{1,2,3}}. Exclude n↔0,≥1↔≥1.
reactant_graph:
{graph}"""

# =============================================================================
# Core Functions
# =============================================================================

def read_xyz(filepath: str) -> Tuple[List[str], np.ndarray, int]:
    """Read XYZ file. Returns (elements, coords, charge_from_comment)."""
    with open(filepath, 'r') as f:
        lines = f.readlines()
    
    n_atoms = int(lines[0].strip())
    comment = lines[1].strip() if len(lines) > 1 else ""
    
    # Try to extract charge from comment
    charge = 0
    match = re.search(r'[qQ](?:uarge)?\s*=\s*(-?\d+)', comment)
    if match:
        charge = int(match.group(1))
    
    elements, coords = [], []
    for line in lines[2:2+n_atoms]:
        parts = line.split()
        if len(parts) >= 4:
            elements.append(parts[0])
            coords.append([float(parts[1]), float(parts[2]), float(parts[3])])
    
    return elements, np.array(coords), charge


def get_bem(elements: List[str], coords: np.ndarray, charge: int) -> Optional[np.ndarray]:
    """Generate BEM using YARP."""
    if SILENT_YARPECULE is None:
        raise ImportError("YARP (metal_ligand package) not available")
    
    with tempfile.NamedTemporaryFile('w', suffix='.xyz', delete=False) as tf:
        tf.write(f"{len(elements)}\n\n")
        for el, (x, y, z) in zip(elements, coords):
            tf.write(f"{el} {x:.10f} {y:.10f} {z:.10f}\n")
        tf_path = tf.name
    
    try:
        y = SILENT_YARPECULE(tf_path, charge=charge, canon=False)
        return y.bond_mats[0].astype(np.int32)
    finally:
        os.unlink(tf_path)


def bem_to_compressed(bem: np.ndarray, elements: List[str]) -> str:
    """Convert BEM to compressed adjacency format."""
    n = bem.shape[0]
    atom_ids = [f"{elements[i]}{i}" for i in range(n)]
    
    # Build valence map
    valence_map = {atom_ids[i]: DEFAULT_VALENCE.get(el, 0) 
                   for i, el in enumerate(elements) if DEFAULT_VALENCE.get(el, 0) > 0}
    
    # Build adjacency
    adj = defaultdict(list)
    atoms_with_bonds = set()
    
    for i in range(n):
        for j in range(i + 1, n):
            order = int(bem[i, j])
            if order >= 1:
                adj[atom_ids[i]].append((atom_ids[j], order))
                atoms_with_bonds.add(atom_ids[i])
                atoms_with_bonds.add(atom_ids[j])
    
    # Bond symbol mapping
    def bond_sym(order):
        return {0: '^', 1: '', 2: '=', 3: '#'}.get(order, f':{order}')
    
    # Sort key
    def sort_key(aid):
        m = re.match(r'([A-Za-z]+)(\d+)', aid)
        return (m.group(1), int(m.group(2))) if m else (aid, 0)
    
    valence_noted = set()
    entries = []
    
    for center in sorted(adj.keys(), key=sort_key):
        neighbors = adj[center]
        if not neighbors:
            continue
        
        parts = []
        for neighbor, order in sorted(neighbors, key=lambda x: sort_key(x[0])):
            p = neighbor
            if neighbor in valence_map and neighbor not in valence_noted:
                p += f"/{valence_map[neighbor]}"
                valence_noted.add(neighbor)
            sym = bond_sym(order)
            if sym:
                p += sym
            parts.append(p)
        
        center_str = center
        if center in valence_map and center not in valence_noted:
            center_str += f"/{valence_map[center]}"
            valence_noted.add(center)
        
        entries.append(f"{center_str}-{','.join(parts)}")
    
    # Isolated atoms
    for i, aid in enumerate(atom_ids):
        if aid not in atoms_with_bonds:
            if aid in valence_map and aid not in valence_noted:
                entries.append(f"{aid}/{valence_map[aid]}")
            else:
                entries.append(aid)
    
    return ' '.join(entries)


def save_bem_csv(bem: np.ndarray, elements: List[str], output_path: str):
    """Save BEM matrix to CSV with atom labels."""
    n = bem.shape[0]
    atom_ids = [f"{elements[i]}{i}" for i in range(n)]
    
    with open(output_path, 'w') as f:
        # Header row
        f.write(',' + ','.join(atom_ids) + '\n')
        # Data rows
        for i in range(n):
            row = [atom_ids[i]] + [str(bem[i, j]) for j in range(n)]
            f.write(','.join(row) + '\n')


def process_xyz(xyz_path: str, charge: int = None, 
                save_bem: bool = False, bem_dir: str = None) -> Dict:
    """Process single XYZ file to JSONL entry."""
    elements, coords, file_charge = read_xyz(xyz_path)
    
    # Use provided charge or fall back to file charge
    actual_charge = charge if charge is not None else file_charge
    
    bem = get_bem(elements, coords, actual_charge)
    graph = bem_to_compressed(bem, elements)
    prompt = PROMPT_TEMPLATE.format(graph=graph)
    
    # Save BEM as CSV if requested
    if save_bem and bem_dir:
        base_name = os.path.splitext(os.path.basename(xyz_path))[0]
        csv_path = os.path.join(bem_dir, f"{base_name}_bem.csv")
        save_bem_csv(bem, elements, csv_path)
    
    return {
        'prompt': prompt,
        'response': '',
        '_source': os.path.basename(xyz_path),
        '_n_atoms': len(elements),
        '_charge': actual_charge,
    }


def find_xyz_files(path: str) -> List[str]:
    """Find all XYZ files in path (file or directory)."""
    path = Path(path)
    
    if path.is_file():
        return [str(path)]
    elif path.is_dir():
        xyz_files = list(path.glob('*.xyz'))
        return sorted([str(f) for f in xyz_files])
    else:
        raise FileNotFoundError(f"Path not found: {path}")


# =============================================================================
# Main
# =============================================================================

def main():
    parser = argparse.ArgumentParser(
        description='Convert XYZ file(s) to JSONL for LLM reaction prediction',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python xyz_to_jsonl.py molecule.xyz -o output.jsonl
  python xyz_to_jsonl.py ./xyz_folder/ -o output.jsonl
  python xyz_to_jsonl.py molecule.xyz -o output.jsonl --charge -1
  python xyz_to_jsonl.py ./xyz_folder/ -o output.jsonl --save-bem ./bem_csvs/
        """
    )
    parser.add_argument('input', help='XYZ file or folder containing XYZ files')
    parser.add_argument('-o', '--output', required=True, help='Output JSONL file')
    parser.add_argument('-c', '--charge', type=int, default=None,
                        help='Molecular charge (overrides charge in XYZ comment)')
    parser.add_argument('--save-bem', metavar='DIR', default=None,
                        help='Save BEM matrices as CSV files to this directory')
    parser.add_argument('-v', '--verbose', action='store_true', help='Verbose output')
    
    args = parser.parse_args()
    
    # Check YARP availability
    if SILENT_YARPECULE is None:
        print("ERROR: YARP (metal_ligand package) not available", file=sys.stderr)
        print("Please ensure the path to metal_ligand is correct in the script", file=sys.stderr)
        sys.exit(1)
    
    # Find XYZ files
    try:
        xyz_files = find_xyz_files(args.input)
    except FileNotFoundError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        sys.exit(1)
    
    if not xyz_files:
        print(f"ERROR: No XYZ files found in {args.input}", file=sys.stderr)
        sys.exit(1)
    
    print(f"Found {len(xyz_files)} XYZ file(s)")
    
    # Create BEM output directory if needed
    if args.save_bem:
        os.makedirs(args.save_bem, exist_ok=True)
        print(f"Saving BEM CSVs to: {args.save_bem}")
    
    # Process each file
    entries = []
    failed = []
    
    for xyz_path in xyz_files:
        try:
            entry = process_xyz(xyz_path, args.charge, 
                                save_bem=bool(args.save_bem), 
                                bem_dir=args.save_bem)
            entries.append(entry)
            if args.verbose:
                print(f"  ✓ {os.path.basename(xyz_path)} ({entry['_n_atoms']} atoms)")
        except Exception as e:
            failed.append((xyz_path, str(e)))
            print(f"  ✗ {os.path.basename(xyz_path)}: {e}", file=sys.stderr)
    
    # Write output
    with open(args.output, 'w') as f:
        for entry in entries:
            f.write(json.dumps(entry, ensure_ascii=False) + '\n')
    
    # Summary
    print(f"\nProcessed: {len(entries)}/{len(xyz_files)} files")
    print(f"Output: {args.output}")
    if args.save_bem:
        print(f"BEM CSVs: {args.save_bem}/")
    
    if failed:
        print(f"Failed: {len(failed)} files")
        for path, err in failed[:5]:
            print(f"  - {os.path.basename(path)}: {err}")


if __name__ == '__main__':
    main()

