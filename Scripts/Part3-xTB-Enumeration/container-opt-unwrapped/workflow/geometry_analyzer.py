#!/usr/bin/env python3
"""
Geometry Analyzer - molsimplify wrapper for metal complex geometry analysis

Extracts geometry string describing metal center, ligands, and coordination geometry.
Format: Metal{trans-pairs}/geom or Metal[ligands]/geom. A~B=trans.

Example outputs:
    Pd0{P1~Cl2,C3~C4}/sq
    Ni61[C2,O14,C26,C90]/sq
    Pd0[P2,C26,C28]/lin
"""

import os
import sys
import numpy as np
from typing import List, Dict, Tuple, Any, Optional


# Try to import molsimplify
MOLSIMP_OK = False
try:
    from molSimplify.Classes.mol3D import mol3D
    from molSimplify.Classes.globalvars import globalvars
    MOLSIMP_OK = True
except ImportError:
    print("WARNING: molSimplify not available", file=sys.stderr)


# M-M bond distance cutoffs (Å)
MM_BOND_CUTOFFS = {
    'default': 3.0,
    ('Pd', 'Pd'): 2.9, ('Pt', 'Pt'): 2.9,
    ('Cu', 'Cu'): 2.7, ('Ag', 'Ag'): 3.0, ('Au', 'Au'): 3.1,
    ('Rh', 'Rh'): 2.8, ('Ir', 'Ir'): 2.8,
    ('Ru', 'Ru'): 2.9, ('Os', 'Os'): 2.9,
    ('Mo', 'Mo'): 2.8, ('W', 'W'): 2.8,
    ('Fe', 'Fe'): 2.6, ('Co', 'Co'): 2.6, ('Ni', 'Ni'): 2.6,
    ('Zn', 'Zn'): 2.8, ('Hg', 'Hg'): 3.2,
}

GEOMETRY_ABBREV = {
    'octahedral': 'oct',
    'square planar': 'sq',
    'square pyramidal': 'spy',
    'trigonal bipyramidal': 'tbp',
    'tetrahedral': 'tet',
    'trigonal planar': 'tp',
    'linear': 'lin',
    'seesaw': 'ss',
    'T-shaped': 'Tsh',
    'pentagonal bipyramidal': 'pbp',
    'unknown': 'unk',
}

GEOMETRY_CONFIG = {
    'octahedral': {'trans_angle': 180, 'cis_angle': 90},
    'square planar': {'trans_angle': 180, 'cis_angle': 90},
    'square pyramidal': {'trans_angle': 180, 'cis_angle': 90},
    'trigonal bipyramidal': {'trans_angle': 180, 'cis_angle': 90},
    'tetrahedral': {'trans_angle': None, 'cis_angle': 109.47},
    'trigonal planar': {'trans_angle': None, 'cis_angle': 120},
    'linear': {'trans_angle': 180, 'cis_angle': None},
    'seesaw': {'trans_angle': 180, 'cis_angle': 90},
    'T-shaped': {'trans_angle': 180, 'cis_angle': 90},
    'pentagonal bipyramidal': {'trans_angle': 180, 'cis_angle': 72},
}


def get_mm_bond_cutoff(sym1: str, sym2: str) -> float:
    """Get M-M bond distance cutoff for a metal pair."""
    key = tuple(sorted([sym1, sym2]))
    return MM_BOND_CUTOFFS.get(key, MM_BOND_CUTOFFS['default'])


def get_bond_length(mol, idx1: int, idx2: int) -> float:
    """Calculate distance between two atoms."""
    coord1 = np.array(mol.getAtom(idx1).coords())
    coord2 = np.array(mol.getAtom(idx2).coords())
    return np.linalg.norm(coord1 - coord2)


def get_angle(mol, idx1: int, center_idx: int, idx2: int) -> float:
    """Calculate angle idx1-center-idx2 in degrees."""
    coord1 = np.array(mol.getAtom(idx1).coords())
    center = np.array(mol.getAtom(center_idx).coords())
    coord2 = np.array(mol.getAtom(idx2).coords())
    
    v1 = coord1 - center
    v2 = coord2 - center
    
    cos_angle = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-10)
    cos_angle = np.clip(cos_angle, -1, 1)
    return np.degrees(np.arccos(cos_angle))


def detect_metal_metal_bonds(mol, metal_indices: List[int]) -> List[Tuple[int, int, float]]:
    """Detect metal-metal bonds based on distance cutoffs."""
    mm_bonds = []
    for i, idx1 in enumerate(metal_indices):
        sym1 = mol.getAtom(idx1).symbol()
        for idx2 in metal_indices[i+1:]:
            sym2 = mol.getAtom(idx2).symbol()
            dist = get_bond_length(mol, idx1, idx2)
            cutoff = get_mm_bond_cutoff(sym1, sym2)
            if dist < cutoff:
                mm_bonds.append((idx1, idx2, round(dist, 3)))
    return mm_bonds


def analyze_single_metal(mol, metal_idx: int, strict: bool = True) -> Dict[str, Any]:
    """
    Analyze coordination geometry around a single metal center.
    """
    result = {
        'metal_idx': metal_idx,
        'metal_symbol': mol.getAtom(metal_idx).symbol(),
        'geometry': 'unknown',
        'geometry_short': 'unk',
        'ligand_atoms': [],
        'trans_pairs': [],
        'angle_devi': None,
    }
    
    try:
        # Get bonded atoms
        bonded = mol.getBondedAtomsSmart(metal_idx)
        result['ligand_atoms'] = list(bonded)
        
        if not bonded:
            return result
        
        # Get geometry from molsimplify
        try:
            geo_report = mol.get_geometry_type(debug=False)
            if geo_report and 'geometry' in geo_report:
                geometry = geo_report['geometry']
                result['geometry'] = geometry
                result['geometry_short'] = GEOMETRY_ABBREV.get(geometry, 'unk')
                if 'angle_devi' in geo_report:
                    result['angle_devi'] = geo_report['angle_devi']
        except Exception:
            pass
        
        # Detect trans pairs
        trans_threshold = 16 if strict else 27
        config = GEOMETRY_CONFIG.get(result['geometry'], {})
        ideal_trans = config.get('trans_angle')
        
        if ideal_trans is not None:
            for i, idx1 in enumerate(bonded):
                for idx2 in bonded[i+1:]:
                    angle = get_angle(mol, idx1, metal_idx, idx2)
                    if abs(angle - ideal_trans) < trans_threshold:
                        sym1 = mol.getAtom(idx1).symbol()
                        sym2 = mol.getAtom(idx2).symbol()
                        involves_metal = False  # Could check if either is a metal
                        result['trans_pairs'].append(
                            (idx1, idx2, round(angle, 1), sym1, sym2, involves_metal)
                        )
        
    except Exception as e:
        result['error'] = str(e)
    
    return result


def format_geometry_string(centers: List[Dict], mm_bonds: List[Tuple], mol=None) -> str:
    """
    Format geometry analysis results into compact string.
    
    Format: Metal{trans-pairs}/geom or Metal[ligands]/geom
    """
    if not centers:
        return 'no_metal'
    
    mm_bonded_pairs = set()
    for idx1, idx2, _ in mm_bonds:
        mm_bonded_pairs.add((min(idx1, idx2), max(idx1, idx2)))
    
    parts = []
    for center in centers:
        metal = center['metal_symbol']
        metal_idx = center['metal_idx']
        geo = center['geometry_short']
        
        if center['trans_pairs']:
            trans_strs = []
            for idx1, idx2, angle, sym1, sym2, involves_metal in center['trans_pairs']:
                trans_strs.append(f"{sym1}{idx1}~{sym2}{idx2}")
            trans_part = '{' + ','.join(trans_strs) + '}'
        else:
            # Format ligand atoms with element symbols
            if mol is not None:
                ligand_strs = [f"{mol.getAtom(i).symbol()}{i}" for i in center['ligand_atoms']]
            else:
                ligand_strs = [str(i) for i in center['ligand_atoms']]
            trans_part = f"[{','.join(ligand_strs)}]"
        
        parts.append(f"{metal}{metal_idx}{trans_part}/{geo}")
    
    if len(parts) == 1:
        return parts[0]
    
    # Join multiple metals with appropriate separator
    result_parts = []
    for i, part in enumerate(parts):
        result_parts.append(part)
        if i < len(parts) - 1:
            idx1 = centers[i]['metal_idx']
            idx2 = centers[i+1]['metal_idx']
            pair = (min(idx1, idx2), max(idx1, idx2))
            if pair in mm_bonded_pairs:
                result_parts.append('=')  # M-M bond
            else:
                result_parts.append('-')  # Same molecule, no M-M bond
    
    return ''.join(result_parts)


def get_geometry_string(xyz_file: str, strict: bool = True) -> str:
    """
    Get geometry string from XYZ file.
    
    Args:
        xyz_file: Path to XYZ file
        strict: Use strict trans angle threshold (16°) vs loose (27°)
    
    Returns:
        Geometry string like "Pd0[P2,C26,C28]/lin"
    """
    if not MOLSIMP_OK:
        return ""
    
    try:
        mol = mol3D()
        mol.readfromxyz(xyz_file)
        
        # Find metal atoms
        metal_indices = mol.findMetal(transition_metals_only=False)
        
        if not metal_indices:
            return "no_metal"
        
        # Detect M-M bonds
        mm_bonds = detect_metal_metal_bonds(mol, metal_indices)
        
        # Analyze each metal center
        centers = []
        for metal_idx in metal_indices:
            center = analyze_single_metal(mol, metal_idx, strict=strict)
            centers.append(center)
        
        # Format result
        return format_geometry_string(centers, mm_bonds, mol)
        
    except Exception as e:
        return f"error:{str(e)[:50]}"


def get_geometry_string_from_content(xyz_content: str, strict: bool = True) -> str:
    """
    Get geometry string from XYZ content string (for use with extracted content).
    """
    if not MOLSIMP_OK:
        return ""
    
    import tempfile
    
    try:
        with tempfile.NamedTemporaryFile(mode='w', suffix='.xyz', delete=False) as f:
            f.write(xyz_content)
            temp_path = f.name
        
        result = get_geometry_string(temp_path, strict)
        os.unlink(temp_path)
        return result
        
    except Exception as e:
        return f"error:{str(e)[:50]}"


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Analyze metal complex geometry")
    parser.add_argument("xyz", help="XYZ file")
    parser.add_argument("--strict", action="store_true", default=True,
                        help="Use strict trans angle threshold")
    parser.add_argument("--loose", action="store_true",
                        help="Use loose trans angle threshold")
    
    args = parser.parse_args()
    
    strict = not args.loose
    result = get_geometry_string(args.xyz, strict=strict)
    print(result)

