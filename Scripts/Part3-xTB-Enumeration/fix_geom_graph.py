#!/usr/bin/env python3
"""
fix_geom_graph.py

Fix geom_graph BEL (second line) and bond_changes in workflow_status.json
inside results tar.gz files.

What it fixes:
  1. BEL valence placement bug: "W18-...,S16/4/1" → "W18/1-...,S16/4"
  2. bond_changes: removes ≥1↔≥1 transitions, keeps only σ-crossings

What it preserves:
  - Geometry string (first line of geom_graph, from molSimplify)
  - All other keys in workflow_status.json
  - All other files in tar.gz

BEL generation uses the exact same BFS-ordering algorithm as
1-jsonl_to_adj_list.py / 1b-jsonl_to_dual_adj_list.py.

Usage:
    # Fix a single tar.gz
    python fix_geom_graph.py results.tar.gz

    # Fix a list of tar.gz files
    python fix_geom_graph.py --filelist list.txt

    # Dry run (show what would change, don't write)
    python fix_geom_graph.py results.tar.gz --dry-run

    # Verbose output
    python fix_geom_graph.py results.tar.gz -v
"""

import json
import csv
import os
import sys
import io
import re
import shutil
import tarfile
import tempfile
import argparse
import traceback
import numpy as np
from pathlib import Path
from typing import List, Dict, Tuple, Optional, Set
from collections import defaultdict


# =============================================================================
# Element covalent radii for dative bond detection
# =============================================================================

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


# =============================================================================
# BEL Generation — identical to 1-jsonl_to_adj_list.py
# =============================================================================

def format_bond(neighbor_label: str, bond_order: float, is_dative: bool) -> str:
    if is_dative:
        return f"{neighbor_label}^"
    if bond_order == 1:
        return neighbor_label
    elif bond_order == 2:
        return f"{neighbor_label}="
    elif bond_order == 3:
        return f"{neighbor_label}#"
    elif bond_order == 0:
        return f"{neighbor_label}^"
    else:
        return f"{neighbor_label}:{int(bond_order)}"


def compute_bfs_ordering(adj_dict, bond_orders, valences):
    if not adj_dict:
        return []
    degrees = {atom: len(neighbors) for atom, neighbors in adj_dict.items()}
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
        neighbors = [n for n in adj_dict.get(node, []) if n not in visited]
        neighbors.sort(key=lambda x: -degrees.get(x, 0))
        queue.extend(neighbors)
    for atom in adj_dict.keys():
        if atom not in visited:
            visited.add(atom)
            order.append(atom)
    return order


def graph_to_compressed_adj_list(atoms, bonds, optimize_order=True):
    """
    Convert atoms/bonds format to compressed adjacency list.
    Identical logic to 1-jsonl_to_adj_list.py.
    """
    n = len(atoms)
    if n == 0:
        return ""

    atom_ids = [a['id'] for a in atoms]
    valences = {a['id']: int(a.get('e', 0)) for a in atoms}

    adj_dict = defaultdict(list)
    bond_orders = {}

    for bond in bonds:
        i, j = bond['i'], bond['j']
        order = bond.get('order', 1)
        if order is None or (isinstance(order, float) and np.isnan(order)):
            order = 0
        adj_dict[i].append(j)
        adj_dict[j].append(i)
        key = tuple(sorted([i, j]))
        bond_orders[key] = order

    for atom_id in atom_ids:
        if atom_id not in adj_dict:
            adj_dict[atom_id] = []

    if optimize_order:
        order = compute_bfs_ordering(adj_dict, bond_orders, valences)
    else:
        order = atom_ids

    position_of = {atom_id: pos for pos, atom_id in enumerate(order)}

    atom_entries = []
    seen_atoms = set()

    for pos, atom_id in enumerate(order):
        valence = valences.get(atom_id, 0)

        neighbors = []
        for neighbor in adj_dict.get(atom_id, []):
            if position_of[neighbor] <= pos:
                continue
            key = tuple(sorted([atom_id, neighbor]))
            bond_order = bond_orders.get(key, 1)
            is_dative = (bond_order == 0)
            bond_str = format_bond(neighbor, bond_order, is_dative)
            if neighbor not in seen_atoms and valences.get(neighbor, 0) != 0:
                bond_str += f"/{valences[neighbor]}"
            seen_atoms.add(neighbor)
            neighbors.append((position_of[neighbor], bond_str))

        has_backward = any(position_of[n] < pos for n in adj_dict.get(atom_id, []))
        has_forward = len(neighbors) > 0
        is_isolated = not has_forward and not has_backward
        needs_valence = (atom_id not in seen_atoms) and (valence != 0)

        if has_forward or is_isolated or needs_valence:
            neighbors.sort(key=lambda x: x[0])
            neighbor_strs = [n[1] for n in neighbors]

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
# CSV+XYZ → atoms/bonds dicts
# =============================================================================

def read_xyz(xyz_content: str) -> Tuple[List[str], np.ndarray]:
    """Parse XYZ content string into elements and coordinates."""
    lines = xyz_content.strip().split('\n')
    n_atoms = int(lines[0].strip())
    elements = []
    coords = []
    for line in lines[2:2 + n_atoms]:
        parts = line.split()
        elements.append(parts[0])
        coords.append([float(parts[1]), float(parts[2]), float(parts[3])])
    return elements, np.array(coords)


def compute_adjacency(elements: List[str], coords: np.ndarray,
                      scale_factor: float = 1.2) -> np.ndarray:
    """Distance-based adjacency matrix using covalent radii."""
    n = len(elements)
    adj = np.zeros((n, n), dtype=int)
    for i in range(n):
        r_i = EL_RADII.get(elements[i], EL_RADII['default'])
        for j in range(i + 1, n):
            r_j = EL_RADII.get(elements[j], EL_RADII['default'])
            dist = np.linalg.norm(coords[i] - coords[j])
            if dist < (r_i + r_j) * scale_factor:
                adj[i, j] = 1
                adj[j, i] = 1
    return adj


def csv_xyz_to_atoms_bonds(csv_content: str, xyz_content: str,
                           scale_factor: float = 1.2) -> Tuple[List[Dict], List[Dict]]:
    """
    Convert BEM CSV + XYZ to atoms/bonds dicts (same format as input JSONL).

    Dative bonds: BEM[i,j]==0 AND xyz_adjacent(i,j)==True → order 0
    No bond: BEM[i,j]==0 AND xyz_adjacent(i,j)==False → skip
    Regular: BEM[i,j]>0 → order as-is
    """
    # Parse CSV
    reader = csv.reader(io.StringIO(csv_content))
    rows = list(reader)
    header = rows[0][1:]
    n = len(header)

    bem = np.zeros((n, n), dtype=float)
    for i, row in enumerate(rows[1:]):
        for j, val in enumerate(row[1:]):
            bem[i, j] = float(val.strip())

    # Extract elements from labels
    elements_from_csv = []
    for label in header:
        elem = re.match(r'([A-Za-z]+)', label).group(1)
        elements_from_csv.append(elem)

    # Parse XYZ for coordinates
    elements_from_xyz, coords = read_xyz(xyz_content)

    # Sanity check
    if len(elements_from_xyz) != n:
        raise ValueError(
            f"Atom count mismatch: CSV has {n}, XYZ has {len(elements_from_xyz)}")

    # Compute XYZ adjacency for dative bond detection
    adj = compute_adjacency(elements_from_xyz, coords, scale_factor)

    # Build atoms list
    atoms = []
    for i in range(n):
        atoms.append({
            'id': header[i],
            'el': elements_from_csv[i],
            'e': int(bem[i, i]),  # Diagonal = valence electrons
        })

    # Build bonds list
    bonds = []
    for i in range(n):
        for j in range(i + 1, n):
            order = int(bem[i, j])
            is_xyz_adjacent = adj[i, j] == 1

            if order >= 1:
                # Regular bond
                bonds.append({'i': header[i], 'j': header[j], 'order': order})
            elif order == 0 and is_xyz_adjacent:
                # Dative bond (BEM=0 but atoms are close enough)
                bonds.append({'i': header[i], 'j': header[j], 'order': 0})
            # else: no bond (BEM=0 and not adjacent)

    return atoms, bonds


# =============================================================================
# Sigma-only bond changes from two BEM CSVs
# =============================================================================

def compute_sigma_bond_changes(reactant_csv: str, product_csv: str) -> str:
    """
    Compute σ-crossing bond changes between reactant and product BEMs.

    σ-crossing: {n,0} ↔ {1,2,3}
    Excludes: n↔0, ≥1↔≥1
    """
    def parse_bem_csv(content):
        reader = csv.reader(io.StringIO(content))
        rows = list(reader)
        header = rows[0][1:]
        n = len(header)
        bem = np.zeros((n, n), dtype=float)
        for i, row in enumerate(rows[1:]):
            for j, val in enumerate(row[1:]):
                bem[i, j] = float(val.strip())
        return header, bem

    r_header, r_bem = parse_bem_csv(reactant_csv)
    p_header, p_bem = parse_bem_csv(product_csv)

    if r_header != p_header:
        raise ValueError("Reactant and product BEM headers don't match")

    n = len(r_header)
    changes = []

    for i in range(n):
        for j in range(i + 1, n):
            r_order = int(r_bem[i, j])
            p_order = int(p_bem[i, j])

            if r_order == p_order:
                continue

            # Classify: is this a σ-crossing?
            # σ-crossing: {n(=NaN),0} ↔ {1,2,3}
            # In BEM: NaN is not stored, 0 means no bond or dative
            # We treat 0 as "no σ bond" and ≥1 as "has σ bond"
            r_bonded = r_order >= 1
            p_bonded = p_order >= 1

            if r_bonded == p_bonded:
                # Both bonded (≥1↔≥1) or both not bonded (0↔0) → not σ-crossing
                continue

            # This is a σ-crossing
            r_str = 'n' if r_order == 0 else str(r_order)
            p_str = 'n' if p_order == 0 else str(p_order)
            changes.append(f"{r_header[i]}-{r_header[j]}:{r_str}>{p_str}")

    return ";".join(changes) if changes else ""


# =============================================================================
# Geom graph assembly
# =============================================================================

def extract_geometry_line(geom_graph: str) -> str:
    """Extract the geometry string (first line) from a geom_graph value."""
    if not geom_graph:
        return ""
    lines = geom_graph.strip().split('\n')
    return lines[0] if lines else ""


def build_geom_graph(geometry_line: str, bel: str) -> str:
    """Combine geometry line and BEL into geom_graph value."""
    if geometry_line:
        return f"{geometry_line}\n{bel}"
    return bel


# =============================================================================
# Core fix logic
# =============================================================================

# Mapping: (geom_graph_key) → (csv_file, xyz_file) inside the tar.gz
SSM_MAPPING = {
    'reactant_geom_graph': ('reactant_bem.csv', 'reactant.xyz'),
    'product_geom_graph': ('product_bem.csv', 'product.xyz'),
    'ts_geom_graph': ('ts_bem.csv', 'ts.xyz'),
}

IRC_MAPPING = {
    'reactant_geom_graph': ('irc_reactant_bem.csv', 'irc_reactant.xyz'),
    'product_geom_graph': ('irc_product_bem.csv', 'irc_product.xyz'),
    'ts_geom_graph': ('irc_ts_bem.csv', 'irc_ts.xyz'),
}

# Bond changes: reactant CSV, product CSV
SSM_BOND_CHANGE_PAIR = ('reactant_bem.csv', 'product_bem.csv')
IRC_BOND_CHANGE_PAIR = ('irc_reactant_bem.csv', 'irc_product_bem.csv')


def fix_tar_gz(tar_path: str, dry_run: bool = False, verbose: bool = False) -> Dict:
    """
    Fix a single results tar.gz file.

    Returns dict with stats about what was changed.
    """
    stats = {
        'path': tar_path,
        'status': 'ok',
        'geom_graphs_fixed': 0,
        'bond_changes_fixed': 0,
        'error': None,
    }

    try:
        # Read all files from tar.gz into memory
        file_contents = {}
        with tarfile.open(tar_path, 'r:gz') as tar:
            for member in tar.getmembers():
                if member.isfile():
                    f = tar.extractfile(member)
                    if f:
                        file_contents[member.name] = f.read()

        # Find workflow_status.json
        ws_key = None
        for key in file_contents:
            if key.endswith('workflow_status.json'):
                ws_key = key
                break

        if ws_key is None:
            stats['status'] = 'skip_no_workflow'
            return stats

        # Parse workflow_status.json
        ws = json.loads(file_contents[ws_key])

        # Determine prefix (e.g., "output/")
        prefix = ws_key.rsplit('workflow_status.json', 1)[0]

        def get_file(name):
            """Get file content by name, trying with and without prefix."""
            full = prefix + name
            if full in file_contents:
                return file_contents[full].decode('utf-8')
            if name in file_contents:
                return file_contents[name].decode('utf-8')
            return None

        changed = False

        # Process SSM and IRC sections
        for section_key, mapping, bond_pair in [
            ('ssm_results', SSM_MAPPING, SSM_BOND_CHANGE_PAIR),
            ('irc_results', IRC_MAPPING, IRC_BOND_CHANGE_PAIR),
        ]:
            section = ws.get(section_key)
            if not section:
                continue

            # Fix each geom_graph
            for gg_key, (csv_name, xyz_name) in mapping.items():
                old_gg = section.get(gg_key)
                if not old_gg:
                    continue

                csv_content = get_file(csv_name)
                xyz_content = get_file(xyz_name)

                if csv_content is None or xyz_content is None:
                    if verbose:
                        print(f"  WARN: Missing {csv_name} or {xyz_name} "
                              f"for {section_key}.{gg_key}")
                    continue

                # Extract geometry line (keep as-is)
                geom_line = extract_geometry_line(old_gg)

                # Convert CSV+XYZ → atoms/bonds → BEL
                atoms, bonds = csv_xyz_to_atoms_bonds(csv_content, xyz_content)
                new_bel = graph_to_compressed_adj_list(atoms, bonds)

                # Build new geom_graph
                new_gg = build_geom_graph(geom_line, new_bel)

                if new_gg != old_gg:
                    section[gg_key] = new_gg
                    stats['geom_graphs_fixed'] += 1
                    changed = True
                    if verbose:
                        print(f"  FIXED: {section_key}.{gg_key}")

            # Fix bond_changes
            if 'bond_changes' in section:
                r_csv = get_file(bond_pair[0])
                p_csv = get_file(bond_pair[1])

                if r_csv is not None and p_csv is not None:
                    old_bc = section['bond_changes']
                    new_bc = compute_sigma_bond_changes(r_csv, p_csv)
                    if new_bc != old_bc:
                        section['bond_changes'] = new_bc
                        stats['bond_changes_fixed'] += 1
                        changed = True
                        if verbose:
                            print(f"  FIXED: {section_key}.bond_changes")
                            print(f"    OLD: {old_bc}")
                            print(f"    NEW: {new_bc}")

        if not changed:
            stats['status'] = 'unchanged'
            return stats

        if dry_run:
            stats['status'] = 'dry_run'
            return stats

        # Backup: save workflow_status_wrong.json
        wrong_key = prefix + 'workflow_status_wrong.json'

        # Rewrite tar.gz
        new_ws_bytes = json.dumps(ws, ensure_ascii=False).encode('utf-8')
        old_ws_bytes = file_contents[ws_key]

        # Write to temp file, then atomically replace
        dir_name = os.path.dirname(tar_path) or '.'
        with tempfile.NamedTemporaryFile(
            dir=dir_name, suffix='.tar.gz', delete=False
        ) as tmp:
            tmp_path = tmp.name

        try:
            with tarfile.open(tar_path, 'r:gz') as old_tar, \
                 tarfile.open(tmp_path, 'w:gz') as new_tar:

                # Track if we added the backup
                backup_added = False

                for member in old_tar.getmembers():
                    if member.name == ws_key:
                        # Replace workflow_status.json with fixed version
                        new_member = tarfile.TarInfo(name=ws_key)
                        new_member.size = len(new_ws_bytes)
                        new_member.mtime = member.mtime
                        new_member.mode = member.mode
                        new_member.uid = member.uid
                        new_member.gid = member.gid
                        new_member.uname = member.uname
                        new_member.gname = member.gname
                        new_tar.addfile(new_member, io.BytesIO(new_ws_bytes))

                        # Add backup right after
                        if not backup_added:
                            bk_member = tarfile.TarInfo(name=wrong_key)
                            bk_member.size = len(old_ws_bytes)
                            bk_member.mtime = member.mtime
                            bk_member.mode = member.mode
                            bk_member.uid = member.uid
                            bk_member.gid = member.gid
                            bk_member.uname = member.uname
                            bk_member.gname = member.gname
                            new_tar.addfile(bk_member, io.BytesIO(old_ws_bytes))
                            backup_added = True
                    else:
                        # Copy all other files unchanged
                        f = old_tar.extractfile(member)
                        if f:
                            new_tar.addfile(member, f)
                        else:
                            # Directory entry
                            new_tar.addfile(member)

            # Atomic replace
            os.replace(tmp_path, tar_path)

        except Exception:
            # Clean up temp file on failure
            if os.path.exists(tmp_path):
                os.unlink(tmp_path)
            raise

        stats['status'] = 'fixed'

    except Exception as e:
        stats['status'] = 'error'
        stats['error'] = str(e)
        if verbose:
            traceback.print_exc()

    return stats


# =============================================================================
# Batch processing
# =============================================================================

def process_file_list(file_list: List[str], dry_run: bool = False,
                      verbose: bool = False) -> Dict:
    """Process a list of tar.gz files and return summary stats."""
    summary = {
        'total': len(file_list),
        'fixed': 0,
        'unchanged': 0,
        'errors': 0,
        'skipped': 0,
        'geom_graphs_fixed': 0,
        'bond_changes_fixed': 0,
    }

    for i, path in enumerate(file_list):
        if verbose or (i + 1) % 1000 == 0:
            print(f"[{i+1}/{len(file_list)}] {path}")

        stats = fix_tar_gz(path, dry_run=dry_run, verbose=verbose)

        if stats['status'] == 'fixed' or stats['status'] == 'dry_run':
            summary['fixed'] += 1
        elif stats['status'] == 'unchanged':
            summary['unchanged'] += 1
        elif stats['status'] == 'error':
            summary['errors'] += 1
            print(f"  ERROR: {path}: {stats['error']}", file=sys.stderr)
        else:
            summary['skipped'] += 1

        summary['geom_graphs_fixed'] += stats['geom_graphs_fixed']
        summary['bond_changes_fixed'] += stats['bond_changes_fixed']

    return summary


# =============================================================================
# CLI
# =============================================================================

def main():
    parser = argparse.ArgumentParser(
        description="Fix geom_graph BEL and bond_changes in results tar.gz files",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Fix a single file
  python fix_geom_graph.py results.tar.gz

  # Fix from a list file (one path per line)
  python fix_geom_graph.py --filelist list.txt

  # Dry run
  python fix_geom_graph.py results.tar.gz --dry-run -v

  # Process a glob
  python fix_geom_graph.py /path/to/batch*/results.tar.gz
        """
    )

    parser.add_argument("inputs", nargs="*", help="tar.gz file(s) to fix")
    parser.add_argument("--filelist", type=Path,
                        help="File containing list of tar.gz paths (one per line)")
    parser.add_argument("--dry-run", action="store_true",
                        help="Show what would change without writing")
    parser.add_argument("-v", "--verbose", action="store_true",
                        help="Verbose output")

    args = parser.parse_args()

    # Collect file list
    file_list = []

    if args.filelist:
        with open(args.filelist) as f:
            for line in f:
                line = line.strip()
                if line and not line.startswith('#'):
                    file_list.append(line)

    if args.inputs:
        file_list.extend(args.inputs)

    if not file_list:
        parser.print_help()
        sys.exit(1)

    # Validate
    missing = [f for f in file_list if not os.path.exists(f)]
    if missing:
        print(f"WARNING: {len(missing)} files not found", file=sys.stderr)
        for m in missing[:5]:
            print(f"  {m}", file=sys.stderr)
        file_list = [f for f in file_list if os.path.exists(f)]

    if not file_list:
        print("No valid files to process", file=sys.stderr)
        sys.exit(1)

    print(f"Processing {len(file_list)} files"
          f"{' (dry run)' if args.dry_run else ''}")

    summary = process_file_list(file_list, dry_run=args.dry_run,
                                verbose=args.verbose)

    print(f"\n{'='*60}")
    print("SUMMARY")
    print(f"{'='*60}")
    print(f"Total:               {summary['total']}")
    print(f"Fixed:               {summary['fixed']}")
    print(f"Unchanged:           {summary['unchanged']}")
    print(f"Errors:              {summary['errors']}")
    print(f"Skipped (no ws):     {summary['skipped']}")
    print(f"Geom graphs fixed:   {summary['geom_graphs_fixed']}")
    print(f"Bond changes fixed:  {summary['bond_changes_fixed']}")


if __name__ == "__main__":
    main()

