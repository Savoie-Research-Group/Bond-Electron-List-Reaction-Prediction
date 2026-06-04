#!/usr/bin/env python3
"""
BEM to Compressed Adjacency List Converter

Converts Bond Electron Matrices (BEM) to compressed adjacency list format
for reaction prediction tasks.

Schema: ID-neighbors bond:1=default,^=dative,==dbl,#=trpl /e=valence(default 0)
"""

import os
import csv
import numpy as np
from typing import Optional, Tuple, List, Dict


# Element covalent radii for adjacency calculation from XYZ coordinates
EL_RADII = {
    'H': 0.39, 'He': 0.849,
    'Li': 1.336, 'Be': 1.074, 'B': 0.838, 'C': 0.757, 'N': 0.700, 'O': 0.658, 'F': 0.668, 'Ne': 0.920,
    'Na': 1.539, 'Mg': 1.421, 'Al': 1.15, 'Si': 1.050, 'P': 1.117, 'S': 1.064, 'Cl': 1.044, 'Ar': 1.032,
    'K': 1.953, 'Ca': 1.761, 'Sc': 1.513, 'Ti': 1.412, 'V': 1.402, 'Cr': 1.345, 'Mn': 1.382, 'Fe': 1.335,
    'Co': 1.241, 'Ni': 1.164, 'Cu': 1.302, 'Zn': 0.9, 'Ga': 1.260, 'Ge': 1.197, 'As': 1.211, 'Se': 1.190,
    'Br': 1.192, 'Kr': 1.147,
    'Rb': 2.260, 'Sr': 2.052, 'Y': 1.698, 'Zr': 1.564, 'Nb': 1.400, 'Mo': 1.484, 'Tc': 1.322, 'Ru': 1.478,
    'Rh': 1.332, 'Pd': 1.338, 'Ag': 1.386, 'Cd': 1.403, 'In': 1.459, 'Sn': 1.398, 'Sb': 1.407, 'Te': 1.386,
    'I': 1.382, 'Xe': 1.267,
    'Cs': 2.570, 'Ba': 2.277, 'La': 1.943, 'Hf': 1.611, 'Ta': 1.511, 'W': 1.526, 'Re': 1.372, 'Os': 1.372,
    'Ir': 1.371, 'Pt': 1.364, 'Au': 1.262, 'Hg': 1.340, 'Tl': 1.518, 'Pb': 1.459, 'Bi': 1.512, 'Po': 1.500,
    'At': 1.545, 'Rn': 1.42,
    'Ce': 1.8, 'Pr': 1.8, 'Nd': 1.8, 'Pm': 1.8, 'Sm': 1.8, 'Eu': 1.8, 'Gd': 1.8,
    'Tb': 1.8, 'Dy': 1.8, 'Ho': 1.8, 'Er': 1.8, 'Tm': 1.8, 'Yb': 1.8, 'Lu': 1.8,
    'default': 0.7
}


def read_xyz(xyz_path: str) -> Tuple[List[str], np.ndarray]:
    """Read XYZ file and return elements and coordinates."""
    with open(xyz_path, 'r') as f:
        lines = f.readlines()
    
    n_atoms = int(lines[0].strip())
    elements = []
    coords = []
    
    for line in lines[2:2+n_atoms]:
        parts = line.split()
        elements.append(parts[0])
        coords.append([float(parts[1]), float(parts[2]), float(parts[3])])
    
    return elements, np.array(coords)


def compute_adjacency_from_xyz(elements: List[str], coords: np.ndarray, 
                                scale_factor: float = 1.2) -> np.ndarray:
    """
    Compute adjacency matrix from XYZ coordinates using covalent radii.
    """
    n = len(elements)
    adj_matrix = np.zeros((n, n), dtype=int)
    
    for i in range(n):
        r_i = EL_RADII.get(elements[i], EL_RADII['default'])
        for j in range(i + 1, n):
            r_j = EL_RADII.get(elements[j], EL_RADII['default'])
            threshold = (r_i + r_j) * scale_factor
            dist = np.linalg.norm(coords[i] - coords[j])
            if dist < threshold:
                adj_matrix[i, j] = 1
                adj_matrix[j, i] = 1
    
    return adj_matrix


def compute_bfs_ordering(adj_matrix: np.ndarray, bem_matrix: np.ndarray) -> List[int]:
    """
    Compute BFS ordering of atoms starting from highest-degree atom.
    Matches the ordering used in 1-jsonl_to_adj_list.py.
    """
    n = len(adj_matrix)
    connected = np.zeros((n, n), dtype=bool)
    for i in range(n):
        for j in range(i + 1, n):
            if adj_matrix[i, j] == 1 or bem_matrix[i, j] > 0:
                connected[i, j] = True
                connected[j, i] = True
    
    degrees = connected.sum(axis=1)
    start = int(np.argmax(degrees))
    
    visited = set()
    order = []
    queue = [start]
    
    while queue:
        node = queue.pop(0)
        if node in visited:
            continue
        visited.add(node)
        order.append(node)
        neighbors = [j for j in range(n) if connected[node, j] and j not in visited]
        neighbors.sort(key=lambda x: -degrees[x])
        queue.extend(neighbors)
    
    for i in range(n):
        if i not in visited:
            visited.add(i)
            order.append(i)
    
    return order


def format_bond(neighbor_label: str, bond_order: float, is_dative: bool) -> str:
    """Format a single bond entry."""
    if is_dative:
        return f"{neighbor_label}^"
    if bond_order == 1:
        return neighbor_label
    elif bond_order == 2:
        return f"{neighbor_label}="
    elif bond_order == 3:
        return f"{neighbor_label}#"
    elif bond_order == int(bond_order):
        return f"{neighbor_label}:{int(bond_order)}"
    else:
        return f"{neighbor_label}:{bond_order}"


def bem_to_compressed_adj_list_from_arrays(bem_matrix: np.ndarray, 
                                            elements: List[str],
                                            xyz_path: str = None,
                                            coords: np.ndarray = None,
                                            scale_factor: float = 1.2) -> str:
    """
    Convert BEM matrix to compressed adjacency list format.
    
    Args:
        bem_matrix: Bond electron matrix (n x n)
        elements: List of element symbols
        xyz_path: Optional path to XYZ file for computing adjacency
        coords: Optional coordinates array (used if xyz_path not provided)
        scale_factor: Scale factor for distance-based adjacency
    
    Returns:
        Compressed adjacency list string
    """
    n = len(elements)
    
    # Create atom labels
    atom_labels = [f"{elem}{i}" for i, elem in enumerate(elements)]
    
    # Get coordinates for adjacency calculation
    if coords is None and xyz_path is not None:
        _, coords = read_xyz(xyz_path)
    
    if coords is not None:
        adj_matrix = compute_adjacency_from_xyz(elements, coords, scale_factor)
    else:
        # Fall back to using BEM for adjacency
        adj_matrix = (bem_matrix > 0).astype(int)
    
    # Compute BFS ordering (matches 1-jsonl_to_adj_list.py)
    order = compute_bfs_ordering(adj_matrix, bem_matrix)
    position_of = {orig_idx: pos for pos, orig_idx in enumerate(order)}
    
    # Build compressed adjacency list
    atom_entries = []
    seen_atoms = set()
    
    for pos in range(n):
        i = order[pos]
        label_i = atom_labels[i]
        valence_i = int(bem_matrix[i, i])
        
        neighbors = []
        for j in range(n):
            if i == j or position_of[j] <= pos:
                continue
            bond_order = bem_matrix[i, j]
            is_adjacent = adj_matrix[i, j] == 1
            if is_adjacent or bond_order > 0:
                is_dative = is_adjacent and bond_order == 0
                neighbor_label = atom_labels[j]
                valence_j = int(bem_matrix[j, j])
                bond_str = format_bond(neighbor_label, bond_order, is_dative)
                if j not in seen_atoms and valence_j != 0:
                    bond_str += f"/{valence_j}"
                seen_atoms.add(j)
                neighbors.append((position_of[j], bond_str))
        
        has_backward = any(
            (adj_matrix[i, j] == 1 or bem_matrix[i, j] > 0)
            for j in range(n) if j != i and position_of[j] < pos
        )
        
        neighbors.sort(key=lambda x: x[0])
        neighbor_strs = [nb[1] for nb in neighbors]
        
        has_forward = len(neighbors) > 0
        is_isolated = not has_forward and not has_backward
        needs_valence = (i not in seen_atoms) and (valence_i != 0)
        
        if has_forward or is_isolated or needs_valence:
            # Valence goes on center atom BEFORE the dash
            if i not in seen_atoms and valence_i != 0:
                source_str = f"{label_i}/{valence_i}"
            else:
                source_str = label_i

            if has_forward:
                entry = f"{source_str}-" + ",".join(neighbor_strs)
            else:
                entry = source_str
            seen_atoms.add(i)
            atom_entries.append(entry)
    
    return " ".join(atom_entries)


def bem_to_compressed_adj_list(bem_path: str, xyz_path: str, scale_factor: float = 1.2) -> str:
    """
    Convert BEM CSV file to compressed adjacency list format.
    """
    # Read BEM CSV
    with open(bem_path, 'r') as f:
        reader = csv.reader(f)
        rows = list(reader)
    
    header = rows[0][1:]
    atom_labels = header
    n = len(atom_labels)
    
    bem_matrix = np.zeros((n, n), dtype=float)
    for i, row in enumerate(rows[1:]):
        for j, val in enumerate(row[1:]):
            bem_matrix[i, j] = float(val)
    
    # Extract elements from labels
    elements = []
    for label in atom_labels:
        elem = ''.join(c for c in label if c.isalpha())
        elements.append(elem)
    
    return bem_to_compressed_adj_list_from_arrays(
        bem_matrix, elements, xyz_path, scale_factor=scale_factor
    )


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Convert BEM to adjacency list")
    parser.add_argument("bem", help="BEM CSV file")
    parser.add_argument("--xyz", required=True, help="XYZ file")
    parser.add_argument("--scale", type=float, default=1.2, help="Scale factor")
    
    args = parser.parse_args()
    
    result = bem_to_compressed_adj_list(args.bem, args.xyz, args.scale)
    print(result)

