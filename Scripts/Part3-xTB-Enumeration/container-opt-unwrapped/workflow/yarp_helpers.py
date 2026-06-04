#!/usr/bin/env python3
"""
YARP Helpers - Utilities for working with YARP yarpecule objects

Provides silent wrappers and matrix formatting utilities.
"""

from __future__ import annotations
import contextlib
import os
import tempfile
from pathlib import Path
from typing import List, Tuple, Optional, Union
import numpy as np

try:
    import yarp as yp
    YARP_OK = True
except ImportError:
    YARP_OK = False
    print("WARNING: YARP not available")


def silent_yarpecule(xyz_or_tuple, charge=None, **kwargs):
    """
    Create yarpecule with suppressed stdout/stderr.
    
    Accepts:
      - str path: "file.xyz"  (charge auto-parsed from comment line)
      - tuple: ("file.xyz", q)  (explicit total charge)
      - str path + charge kwarg: charge=-1
    
    Forwards any extra kwargs (e.g., canon=False) to yarpecule.
    """
    if not YARP_OK:
        raise ImportError("YARP is not available")
    
    with open(os.devnull, "w") as dn, \
         contextlib.redirect_stdout(dn), \
         contextlib.redirect_stderr(dn):

        # Explicit charge via kwarg
        if charge is not None:
            return yp.yarpecule((str(xyz_or_tuple), int(charge)), **kwargs)

        # Tuple branch: (xyz_path, q)
        if isinstance(xyz_or_tuple, (tuple, list)) and len(xyz_or_tuple) == 2:
            return yp.yarpecule((str(xyz_or_tuple[0]), int(xyz_or_tuple[1])), **kwargs)

        # Default: string path, auto-parse charge
        return yp.yarpecule(str(xyz_or_tuple), **kwargs)


def yarpecule_from_content(xyz_content: str, charge: int = 0, **kwargs):
    """
    Create yarpecule from XYZ content string.
    """
    with tempfile.NamedTemporaryFile(mode='w', suffix='.xyz', delete=False) as f:
        f.write(xyz_content)
        temp_path = f.name
    
    try:
        y = silent_yarpecule(temp_path, charge=charge, **kwargs)
        return y
    finally:
        os.unlink(temp_path)


def bond_state(adj_val, order_val) -> str:
    """Describe bond state from adjacency and order values."""
    if adj_val == 0:
        return "none"
    return "dative bond" if order_val == 0 else "sigma bond"


def labelled_matrix(mat: np.ndarray, elements: List[str]) -> List[List]:
    """
    Convert matrix to labelled format for CSV output.
    
    Args:
        mat: NxN matrix
        elements: List of element symbols
    
    Returns:
        List of rows including header row
    """
    labels = [f"{str(e).capitalize()}{i}" for i, e in enumerate(elements)]
    header = [""] + labels
    labelled = [header]
    
    for elem, row in zip(labels, mat):
        labelled.append([elem.capitalize()] + [int(v) for v in row])
    
    return labelled


def get_bem_from_xyz(xyz_path: str, charge: int = 0) -> Optional[np.ndarray]:
    """
    Get Bond Electron Matrix from XYZ file.
    
    Returns the first (lowest energy) BEM from YARP.
    """
    if not YARP_OK:
        return None
    
    try:
        y = silent_yarpecule(xyz_path, charge=charge, canon=False)
        return y.bond_mats[0].astype(np.int32)
    except Exception as e:
        print(f"Warning: BEM calculation failed: {e}")
        return None


def get_adjacency_matrix(xyz_path: str, charge: int = 0) -> Optional[np.ndarray]:
    """
    Get adjacency matrix from XYZ file via YARP.
    """
    if not YARP_OK:
        return None
    
    try:
        y = silent_yarpecule(xyz_path, charge=charge, canon=False)
        return y.adj_mat.astype(np.int32)
    except Exception as e:
        print(f"Warning: Adjacency matrix calculation failed: {e}")
        return None


def compare_bems(bem1: np.ndarray, bem2: np.ndarray) -> Tuple[int, List[Tuple[int, int, int, int]]]:
    """
    Compare two BEMs and return differences.
    
    Returns:
        Tuple of (n_changes, list of (i, j, old_order, new_order))
    """
    diff = bem2 - bem1
    changes = []
    n = len(bem1)
    
    for i in range(n):
        for j in range(i + 1, n):
            if diff[i, j] != 0:
                changes.append((i, j, int(bem1[i, j]), int(bem2[i, j])))
    
    return len(changes), changes


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="YARP helpers test")
    parser.add_argument("xyz", help="XYZ file")
    parser.add_argument("--charge", type=int, default=0, help="Molecular charge")
    
    args = parser.parse_args()
    
    bem = get_bem_from_xyz(args.xyz, args.charge)
    if bem is not None:
        print(f"BEM shape: {bem.shape}")
        print(f"Diagonal (valences): {bem.diagonal()}")
    else:
        print("Failed to compute BEM")

