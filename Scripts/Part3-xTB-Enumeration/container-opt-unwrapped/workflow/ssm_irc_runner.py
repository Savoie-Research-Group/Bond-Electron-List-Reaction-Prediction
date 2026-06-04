#!/usr/bin/env python3
"""
SSM + TSOPT/IRC Workflow Runner

This script handles the complete workflow:
1. Parse input JSONL (charge, mult, prediction)
2. Run SSM (Single-ended String Method) 
3. Analyze results with YARP (BEM) and molsimplify (geometry)
4. If TS found, run TSOPT + IRC via pysisyphus
5. Generate output JSONLs with geom_graph strings

Usage:
    python ssm_irc_runner.py --input input.jsonl --xyz reactant.xyz --output-dir ./output
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import csv
import re
import glob
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Any
import numpy as np

# ============================================================================
# Configuration
# ============================================================================
TEMPLATE_DIR = os.environ.get('TEMPLATE_DIR', '/opt/workflow/templates')
GSM_DIR = os.environ.get('GSM_DIR', '/opt/gsm')
XTB_CMD = os.environ.get('XTB_CMD', 'xtb')

# Conversion factor: kJ/mol to kcal/mol
KJ_TO_KCAL = 1.0 / 4.184

# ============================================================================
# Import helpers with graceful fallbacks
# ============================================================================
try:
    from yarp_helpers import silent_yarpecule, labelled_matrix
    YARP_OK = True
except ImportError:
    YARP_OK = False
    print("WARNING: YARP helpers not available", file=sys.stderr)

try:
    from bem_to_adj_list import bem_to_compressed_adj_list_from_arrays
    BEM_ADJ_OK = True
except ImportError:
    BEM_ADJ_OK = False
    print("WARNING: BEM to adj_list converter not available", file=sys.stderr)

try:
    from geometry_analyzer import get_geometry_string
    MOLSIMP_OK = True
except ImportError:
    MOLSIMP_OK = False
    print("WARNING: Geometry analyzer (molsimplify) not available", file=sys.stderr)


# ============================================================================
# Prediction Parsing
# ============================================================================
def parse_prediction(prediction: str) -> Tuple[str, List[Tuple[int, int, str]]]:
    """
    Parse prediction string to list of bond changes.
    
    Args:
        prediction: e.g., "C12-H30:n>1;H30-Ir0:1>n" or "P|C5-H21:n>1;H21-Mo0:1>0"
    
    Returns:
        Tuple of (cleaned_prediction, list of (idx1, idx2, change_type))
        change_type is 'ADD' or 'BREAK'
    """
    # Strip P| or N| prefix if present
    cleaned = prediction
    if prediction.startswith('P|') or prediction.startswith('N|'):
        cleaned = prediction[2:]
    
    if not cleaned or cleaned.strip() == '' or cleaned.upper() == 'NONE':
        return cleaned, []
    
    changes = []
    for part in cleaned.split(';'):
        part = part.strip()
        if not part:
            continue
        try:
            bond_part, change_part = part.split(':')
            atoms = bond_part.split('-')
            # Extract numeric indices from atom labels (e.g., "C12" -> 12)
            idx1 = int(''.join(c for c in atoms[0] if c.isdigit()))
            idx2 = int(''.join(c for c in atoms[1] if c.isdigit()))
            old_order, new_order = change_part.split('>')
            
            # Determine change type
            if old_order == 'n' and new_order != 'n':
                change_type = 'ADD'
            elif old_order != 'n' and new_order == 'n':
                change_type = 'BREAK'
            elif old_order != 'n' and new_order != 'n':
                # Bond order change (e.g., 1>0 dative breaking, 0>1 dative forming)
                old_val = 0 if old_order == '0' else int(old_order)
                new_val = 0 if new_order == '0' else int(new_order)
                change_type = 'ADD' if new_val > old_val else 'BREAK'
            else:
                continue
            
            changes.append((idx1, idx2, change_type))
        except Exception as e:
            print(f"  Warning: Could not parse bond change '{part}': {e}", file=sys.stderr)
            continue
    
    return cleaned, changes


def create_isomers_content(changes: List[Tuple[int, int, str]]) -> str:
    """
    Create ISOMERS file content from parsed changes.
    Converts 0-indexed to 1-indexed for SSM.
    """
    if not changes:
        return ""
    
    lines = ["NEW"]
    for idx1, idx2, change_type in changes:
        # Convert 0-indexed to 1-indexed
        lines.append(f"{change_type} {idx1 + 1} {idx2 + 1}")
    
    return '\n'.join(lines) + '\n'


# ============================================================================
# XYZ File Utilities
# ============================================================================
def read_xyz(filepath: str) -> Tuple[List[str], np.ndarray, str]:
    """Read XYZ file, return elements, coordinates, and comment line."""
    with open(filepath, 'r') as f:
        lines = f.readlines()
    
    n_atoms = int(lines[0].strip())
    comment = lines[1].strip() if len(lines) > 1 else ""
    
    elements = []
    coords = []
    for line in lines[2:2+n_atoms]:
        parts = line.split()
        if len(parts) >= 4:
            elements.append(parts[0])
            coords.append([float(parts[1]), float(parts[2]), float(parts[3])])
    
    return elements, np.array(coords), comment


def write_xyz(filepath: str, elements: List[str], coords: np.ndarray, comment: str = ""):
    """Write XYZ file."""
    with open(filepath, 'w') as f:
        f.write(f"{len(elements)}\n")
        f.write(f"{comment}\n")
        for elem, (x, y, z) in zip(elements, coords):
            f.write(f"{elem} {x:.10f} {y:.10f} {z:.10f}\n")


def parse_xyz_frames(content: str) -> List[Tuple[List[str], np.ndarray, str]]:
    """Parse multi-frame XYZ/TRJ content."""
    frames = []
    lines = content.strip().split('\n')
    i = 0
    
    while i < len(lines):
        # Skip blank lines
        while i < len(lines) and not lines[i].strip():
            i += 1
        if i >= len(lines):
            break
        
        try:
            n_atoms = int(lines[i].strip())
            comment = lines[i + 1].strip() if i + 1 < len(lines) else ""
            
            elements = []
            coords = []
            for j in range(i + 2, min(i + 2 + n_atoms, len(lines))):
                parts = lines[j].split()
                if len(parts) >= 4:
                    elements.append(parts[0])
                    coords.append([float(parts[1]), float(parts[2]), float(parts[3])])
            
            if elements:
                frames.append((elements, np.array(coords), comment))
            
            i += n_atoms + 2
        except (ValueError, IndexError):
            i += 1
    
    return frames


def get_last_frame_from_trj(trj_path: str) -> Optional[Tuple[List[str], np.ndarray, str]]:
    """Extract the last frame from a trajectory file."""
    if not os.path.exists(trj_path):
        return None
    
    try:
        with open(trj_path, 'r') as f:
            content = f.read()
        
        frames = parse_xyz_frames(content)
        if frames:
            return frames[-1]
        return None
    except Exception as e:
        print(f"  Warning: Could not parse trajectory {trj_path}: {e}", file=sys.stderr)
        return None


# ============================================================================
# Cleanup Functions
# ============================================================================
def cleanup_ssm_scratch(scratch_dir: str):
    """
    Clean up SSM scratch directory.
    Keep only files with 'xyz' in the filename (including extension) and paragsm0001.
    """
    if not os.path.exists(scratch_dir):
        return
    
    keep_files = {'paragsm0001'}  # Always keep the output file
    
    for filename in os.listdir(scratch_dir):
        filepath = os.path.join(scratch_dir, filename)
        if os.path.isfile(filepath):
            # Keep if 'xyz' in filename OR if it's in the keep list
            if 'xyz' not in filename.lower() and filename not in keep_files:
                try:
                    os.remove(filepath)
                except Exception as e:
                    print(f"  Warning: Could not remove {filepath}: {e}", file=sys.stderr)


def cleanup_tsopt_irc(tsopt_dir: str):
    """
    Clean up TSOPT/IRC directory.
    Keep only *.xyz, *.log, *.trj, *.out, *.yaml files.
    Remove qm_calcs/ directory.
    """
    if not os.path.exists(tsopt_dir):
        return
    
    keep_extensions = {'.xyz', '.log', '.trj', '.out', '.yaml'}
    
    for filename in os.listdir(tsopt_dir):
        filepath = os.path.join(tsopt_dir, filename)
        if os.path.isfile(filepath):
            ext = os.path.splitext(filename)[1].lower()
            if ext not in keep_extensions:
                try:
                    os.remove(filepath)
                except Exception as e:
                    print(f"  Warning: Could not remove {filepath}: {e}", file=sys.stderr)
        elif os.path.isdir(filepath):
            # Remove qm_calcs directory (pysisyphus calculation files)
            if filename == 'qm_calcs':
                try:
                    shutil.rmtree(filepath)
                except Exception as e:
                    print(f"  Warning: Could not remove {filepath}: {e}", file=sys.stderr)


# ============================================================================
# IRC Barrier Parsing
# ============================================================================
def parse_irc_barrier(irc_out_path: str) -> Optional[float]:
    """
    Parse IRC barrier from irc.out file.
    
    Looks for lines like:
          Left:     0.00 kJ mol⁻¹ (1 geometry)
            TS:   262.89 kJ mol⁻¹ (1 geometry)
         Right:   142.98 kJ mol⁻¹ (1 geometry)
    
    Returns barrier = (TS - Left) in kcal/mol
    """
    if not os.path.exists(irc_out_path):
        return None
    
    try:
        with open(irc_out_path, 'r') as f:
            content = f.read()
        
        # Pattern to match energy lines
        left_match = re.search(r'Left:\s+([-\d.]+)\s+kJ', content)
        ts_match = re.search(r'TS:\s+([-\d.]+)\s+kJ', content)
        
        if left_match and ts_match:
            left_energy = float(left_match.group(1))
            ts_energy = float(ts_match.group(1))
            barrier_kj = ts_energy - left_energy
            barrier_kcal = barrier_kj * KJ_TO_KCAL
            return barrier_kcal
        
        return None
    except Exception as e:
        print(f"  Warning: Could not parse IRC barrier: {e}", file=sys.stderr)
        return None


# ============================================================================
# SSM Setup and Execution
# ============================================================================
def generate_ograd_script(output_path: str, charge: int, uhf: int):
    """Generate customized ograd script with charge and UHF."""
    script = f'''#!/bin/bash
if [ -z $2 ]
then
  echo " need two arguments! "
  exit
fi
ofile=orcain$1.in
ofileout=orcain$1.out
molfile=structure$1
ncpu=$2
basename="${{ofile%.*}}"

########## XTB settings: #################
cd scratch

# Build XYZ from GSM's raw structure file
wc -l < $molfile > $ofile.xyz
echo "xTB calculation" >> $ofile.xyz
cat $molfile >> $ofile.xyz

# Run xTB gradient calculation
xtb $ofile.xyz --grad --chrg {charge} --uhf {uhf} --gfn 2 > $ofile.xtbout 2>&1

# Convert xTB output to ORCA format
python tm2orca.py $basename

# Cleanup
rm -f xtbrestart
cd ..
'''
    with open(output_path, 'w') as f:
        f.write(script)
    os.chmod(output_path, 0o755)


def setup_ssm_job(job_dir: str, reactant_xyz: str, changes: List[Tuple[int, int, str]], 
                  charge: int, mult: int) -> Tuple[bool, str]:
    """
    Set up SSM job directory with all required files.
    
    Returns:
        Tuple of (success, message)
    """
    os.makedirs(job_dir, exist_ok=True)
    scratch_dir = os.path.join(job_dir, 'scratch')
    os.makedirs(scratch_dir, exist_ok=True)
    
    # Calculate UHF from multiplicity
    uhf = mult - 1
    
    # Copy GSM executable
    gsm_src = os.path.join(GSM_DIR, 'gsm.orca')
    if os.path.exists(gsm_src):
        shutil.copy2(gsm_src, os.path.join(job_dir, 'gsm.orca'))
        os.chmod(os.path.join(job_dir, 'gsm.orca'), 0o755)
    else:
        return False, f"GSM executable not found: {gsm_src}"
    
    # Copy inpfileq
    inpfileq_src = os.path.join(GSM_DIR, 'inpfileq')
    if os.path.exists(inpfileq_src):
        shutil.copy2(inpfileq_src, os.path.join(job_dir, 'inpfileq'))
    else:
        return False, f"inpfileq not found: {inpfileq_src}"
    
    # Generate customized ograd script
    generate_ograd_script(os.path.join(job_dir, 'ograd'), charge, uhf)
    
    # Copy tm2orca.py to scratch
    tm2orca_src = os.path.join(GSM_DIR, 'tm2orca.py')
    if os.path.exists(tm2orca_src):
        shutil.copy2(tm2orca_src, os.path.join(scratch_dir, 'tm2orca.py'))
    
    # Create ISOMERS0001 file
    isomers_content = create_isomers_content(changes)
    if not isomers_content:
        return False, "No valid bond changes to create ISOMERS file"
    
    with open(os.path.join(job_dir, 'ISOMERS0001'), 'w') as f:
        f.write(isomers_content)
    
    # Copy reactant XYZ to scratch/initial0001.xyz
    shutil.copy2(reactant_xyz, os.path.join(scratch_dir, 'initial0001.xyz'))
    
    # Also keep a copy as reactant.xyz in job_dir
    shutil.copy2(reactant_xyz, os.path.join(job_dir, 'reactant.xyz'))
    
    return True, "setup_ok"


def run_ssm(job_dir: str, timeout: int = 7200) -> Tuple[bool, str, Optional[float]]:
    """
    Run SSM calculation.
    
    Returns:
        Tuple of (success, status_message, barrier_kcal)
    """
    original_dir = os.getcwd()
    os.chdir(job_dir)
    
    try:
        env = os.environ.copy()
        env['OMP_NUM_THREADS'] = '1'
        
        result = subprocess.run(
            './gsm.orca 1 1',
            shell=True,
            env=env,
            capture_output=True,
            text=True,
            timeout=timeout
        )
        
        # Save output - use relative path since we're already in job_dir
        with open('scratch/paragsm0001', 'w') as f:
            f.write(result.stdout)
            f.write('\n--- STDERR ---\n')
            f.write(result.stderr)
        
        # Check for string file and TS - use relative paths
        stringfile = 'stringfile.xyz0001'
        ts_path = 'scratch/tsq0001.xyz'
        
        if not os.path.exists(stringfile):
            os.chdir(original_dir)
            return False, "ssm_no_stringfile", None
        
        # Parse barrier from output
        barrier = parse_ssm_barrier('scratch/paragsm0001')
        
        os.chdir(original_dir)
        
        if os.path.exists(os.path.join(job_dir, 'scratch', 'tsq0001.xyz')):
            return True, "ssm_success", barrier
        else:
            # Check if we have a string but no explicit TS
            # Try to find TS from string energies
            return True, "ssm_no_explicit_ts", barrier
        
    except subprocess.TimeoutExpired:
        os.chdir(original_dir)
        return False, "ssm_timeout", None
    except Exception as e:
        os.chdir(original_dir)
        return False, f"ssm_error: {str(e)[:100]}", None


def parse_ssm_barrier(output_path: str) -> Optional[float]:
    """
    Parse barrier from SSM output.
    Looks for: string E (kcal/mol):  0.0 6.5 32.3 69.8 32.6 16.4
    """
    if not os.path.exists(output_path):
        return None
    
    try:
        with open(output_path, 'r') as f:
            lines = f.readlines()
        
        for line in reversed(lines):
            if 'string E (kcal/mol)' in line:
                parts = line.split(':')
                if len(parts) >= 2:
                    energies = [float(x) for x in parts[1].split()]
                    if len(energies) > 1:
                        return max(energies) - energies[0]
        return None
    except Exception:
        return None


def extract_ssm_structures(job_dir: str) -> Dict[str, Optional[str]]:
    """
    Extract reactant, product, and TS structures from SSM results.
    
    Returns dict with paths to:
        - reactant: reactant.xyz
        - product: last frame of stringfile (or ssm_product.xyz if relaxed)
        - ts: tsq0001.xyz or highest energy frame
    """
    result = {
        'reactant': None,
        'product': None,
        'ts': None,
        'ts_energy': None,
        'r_energy': None,
        'p_energy': None,
    }
    
    scratch_dir = os.path.join(job_dir, 'scratch')
    
    # Reactant
    reactant_path = os.path.join(job_dir, 'reactant.xyz')
    if os.path.exists(reactant_path):
        result['reactant'] = reactant_path
    
    # TS from tsq file
    ts_path = os.path.join(scratch_dir, 'tsq0001.xyz')
    if os.path.exists(ts_path):
        result['ts'] = ts_path
    
    # Parse stringfile for product and possibly TS
    stringfile = os.path.join(job_dir, 'stringfile.xyz0001')
    if os.path.exists(stringfile):
        try:
            with open(stringfile, 'r') as f:
                content = f.read()
            
            frames = parse_xyz_frames(content)
            
            if frames:
                # Product is last frame
                product_path = os.path.join(job_dir, 'ssm_product.xyz')
                elements, coords, comment = frames[-1]
                write_xyz(product_path, elements, coords, comment)
                result['product'] = product_path
                
                # If no explicit TS, find highest energy frame
                if result['ts'] is None and len(frames) > 2:
                    # Try to parse energies from comment lines
                    energies = []
                    for i, (elem, coord, comm) in enumerate(frames):
                        # Try to extract energy from comment
                        energy = None
                        if 'energy' in comm.lower():
                            try:
                                # Look for patterns like "energy: -123.456" or "E = -123.456"
                                match = re.search(r'[-]?\d+\.\d+', comm)
                                if match:
                                    energy = float(match.group())
                            except:
                                pass
                        energies.append((i, energy))
                    
                    # Find max energy (excluding first and last)
                    valid_energies = [(i, e) for i, e in energies[1:-1] if e is not None]
                    if valid_energies:
                        ts_idx, ts_energy = max(valid_energies, key=lambda x: x[1])
                        ts_frame = frames[ts_idx]
                        ts_path = os.path.join(job_dir, 'ssm_ts.xyz')
                        write_xyz(ts_path, ts_frame[0], ts_frame[1], ts_frame[2])
                        result['ts'] = ts_path
                        result['ts_energy'] = ts_energy
                        
                        if energies[0][1] is not None:
                            result['r_energy'] = energies[0][1]
                        if energies[-1][1] is not None:
                            result['p_energy'] = energies[-1][1]
        except Exception as e:
            print(f"  Warning: Error parsing stringfile: {e}", file=sys.stderr)
    
    return result


# ============================================================================
# YARP Analysis
# ============================================================================
def get_bem(xyz_path: str, charge: int = 0) -> Optional[np.ndarray]:
    """Get Bond Electron Matrix using YARP."""
    if not YARP_OK:
        return None
    try:
        y = silent_yarpecule(xyz_path, charge=charge, canon=False)
        return y.bond_mats[0].astype(np.int32)
    except Exception as e:
        print(f"  Warning: YARP BEM failed for {xyz_path}: {e}", file=sys.stderr)
        return None


def save_bem_csv(bem: np.ndarray, elements: List[str], output_path: str):
    """Save BEM matrix as CSV with labeled rows/columns."""
    labels = [f"{elem}{i}" for i, elem in enumerate(elements)]
    
    with open(output_path, 'w', newline='') as f:
        writer = csv.writer(f)
        # Header row
        writer.writerow([''] + labels)
        # Data rows
        for i, (label, row) in enumerate(zip(labels, bem)):
            writer.writerow([label] + [int(v) for v in row])


def format_bond_changes(bem_r: np.ndarray, bem_p: np.ndarray, 
                        elements: List[str]) -> str:
    """
    Format bond changes between reactant and product BEMs.
    Returns string like "C1-N63:1>n;C3-N63:n>1"
    """
    diff = bem_p - bem_r
    n = len(elements)
    changes = []
    
    for i in range(n):
        for j in range(i + 1, n):
            if diff[i, j] != 0:
                elem_i = elements[i] if i < len(elements) else 'X'
                elem_j = elements[j] if j < len(elements) else 'X'
                old_order = int(bem_r[i, j])
                new_order = int(bem_p[i, j])
                old_str = 'n' if old_order == 0 else str(old_order)
                new_str = 'n' if new_order == 0 else str(new_order)
                changes.append(f"{elem_i}{i}-{elem_j}{j}:{old_str}>{new_str}")
    
    return ';'.join(changes)


# ============================================================================
# Geometry Analysis (molsimplify)
# ============================================================================
def get_geometry_string_safe(xyz_path: str) -> str:
    """Get geometry string from molsimplify, with fallback."""
    if not MOLSIMP_OK:
        return ""
    try:
        return get_geometry_string(xyz_path)
    except Exception as e:
        print(f"  Warning: Geometry analysis failed for {xyz_path}: {e}", file=sys.stderr)
        return ""


# ============================================================================
# Geom Graph Generation
# ============================================================================
def generate_geom_graph(xyz_path: str, charge: int, elements: List[str] = None,
                        save_bem_path: str = None) -> Tuple[str, Optional[np.ndarray]]:
    """
    Generate combined geom_graph string from XYZ file.
    
    Returns:
        Tuple of (geom_graph_string, bem_matrix)
    """
    if elements is None:
        elements, _, _ = read_xyz(xyz_path)
    
    # Get geometry string from molsimplify
    geom_str = get_geometry_string_safe(xyz_path)
    
    # Get BEM and adjacency list from YARP
    bem = get_bem(xyz_path, charge)
    adj_list = ""
    
    if bem is not None:
        # Save BEM if path provided
        if save_bem_path:
            save_bem_csv(bem, elements, save_bem_path)
        
        # Convert to adjacency list
        if BEM_ADJ_OK:
            try:
                adj_list = bem_to_compressed_adj_list_from_arrays(
                    bem, elements, xyz_path
                )
            except Exception as e:
                print(f"  Warning: BEM to adj_list failed: {e}", file=sys.stderr)
    
    # Combine geometry and adjacency list
    if geom_str and adj_list:
        geom_graph = f"{geom_str}\n{adj_list}"
    elif geom_str:
        geom_graph = geom_str
    elif adj_list:
        geom_graph = adj_list
    else:
        geom_graph = ""
    
    return geom_graph, bem


# ============================================================================
# TSOPT + IRC (pysisyphus)
# ============================================================================
def setup_tsopt(job_dir: str, ts_xyz: str, charge: int, mult: int) -> bool:
    """Set up TSOPT calculation."""
    os.makedirs(job_dir, exist_ok=True)
    
    # Copy TS geometry as input
    shutil.copy2(ts_xyz, os.path.join(job_dir, 'input.xyz'))
    
    # Generate TSOPT.yaml
    yaml_content = f'''geom:
 type: cart
 fn: input.xyz
calc:
 type: xtb
 pal: 1
 mem: 4000
 charge: {charge}
 mult: {mult}
tsopt:
 type: rsprfo
 do_hess: True
 hessian_recalc: 1
 thresh: gau
 max_cycles: 50
'''
    with open(os.path.join(job_dir, 'TSOPT.yaml'), 'w') as f:
        f.write(yaml_content)
    
    return True


def setup_irc(job_dir: str, charge: int, mult: int) -> bool:
    """Set up IRC calculation (assumes ts_final_geometry.xyz exists)."""
    yaml_content = f'''geom:
 type: cart
 fn: ts_final_geometry.xyz
calc:
 type: xtb
 pal: 1
 mem: 4000
 charge: {charge}
 mult: {mult}
irc:
 type: eulerpc
 forward: True
 backward: True
 downhill: False
endopt:
 fragments: False
 do_hess: False
 thresh: gau
 max_cycles: 200
'''
    with open(os.path.join(job_dir, 'TSOPT-IRC.yaml'), 'w') as f:
        f.write(yaml_content)
    
    return True


def run_tsopt(job_dir: str, timeout: int = 3600) -> Tuple[bool, str]:
    """Run TSOPT calculation."""
    original_dir = os.getcwd()
    os.chdir(job_dir)
    
    try:
        result = subprocess.run(
            ['pysis', 'TSOPT.yaml'],
            capture_output=True,
            text=True,
            timeout=timeout
        )
        
        with open('tsopt.out', 'w') as f:
            f.write(result.stdout)
            f.write('\n--- STDERR ---\n')
            f.write(result.stderr)
        
        os.chdir(original_dir)
        
        # Check for success
        ts_final = os.path.join(job_dir, 'ts_final_geometry.xyz')
        if os.path.exists(ts_final):
            return True, "tsopt_success"
        else:
            return False, "tsopt_no_ts"
        
    except subprocess.TimeoutExpired:
        os.chdir(original_dir)
        return False, "tsopt_timeout"
    except Exception as e:
        os.chdir(original_dir)
        return False, f"tsopt_error: {str(e)[:100]}"


def run_irc(job_dir: str, timeout: int = 7200) -> Tuple[bool, str]:
    """Run IRC calculation."""
    original_dir = os.getcwd()
    os.chdir(job_dir)
    
    try:
        # Cleanup any previous IRC artifacts
        for f in ['finished_first.xyz', 'finished_last.xyz', 'finished_irc.trj']:
            if os.path.exists(f):
                os.remove(f)
        
        result = subprocess.run(
            ['pysis', 'TSOPT-IRC.yaml'],
            capture_output=True,
            text=True,
            timeout=timeout
        )
        
        with open('irc.out', 'w') as f:
            f.write(result.stdout)
            f.write('\n--- STDERR ---\n')
            f.write(result.stderr)
        
        os.chdir(original_dir)
        
        # Check for success - look for optimized endpoints
        forward_opt = os.path.join(job_dir, 'forward_end_optimization.trj')
        backward_opt = os.path.join(job_dir, 'backward_end_optimization.trj')
        
        if os.path.exists(forward_opt) and os.path.exists(backward_opt):
            return True, "irc_success"
        else:
            # Fallback to checking finished_first/last
            first_xyz = os.path.join(job_dir, 'finished_first.xyz')
            last_xyz = os.path.join(job_dir, 'finished_last.xyz')
            if os.path.exists(first_xyz) and os.path.exists(last_xyz):
                return True, "irc_success"
            return False, "irc_incomplete"
        
    except subprocess.TimeoutExpired:
        os.chdir(original_dir)
        return False, "irc_timeout"
    except Exception as e:
        os.chdir(original_dir)
        return False, f"irc_error: {str(e)[:100]}"


def extract_irc_structures(tsopt_dir: str) -> Dict[str, Optional[str]]:
    """
    Extract optimized IRC R/P structures from end optimization trajectories.
    
    Uses last snapshots from:
    - forward_end_optimization.trj -> IRC reactant
    - backward_end_optimization.trj -> IRC product
    - ts_final_geometry.xyz -> IRC TS
    
    Returns dict with paths to extracted XYZ files.
    """
    result = {
        'reactant': None,
        'product': None,
        'ts': None,
    }
    
    # TS from ts_final_geometry.xyz
    ts_path = os.path.join(tsopt_dir, 'ts_final_geometry.xyz')
    if os.path.exists(ts_path):
        result['ts'] = ts_path
    
    # Reactant from forward_end_optimization.trj (last frame)
    forward_trj = os.path.join(tsopt_dir, 'forward_end_optimization.trj')
    if os.path.exists(forward_trj):
        frame = get_last_frame_from_trj(forward_trj)
        if frame:
            reactant_path = os.path.join(tsopt_dir, 'irc_optimized_reactant.xyz')
            write_xyz(reactant_path, frame[0], frame[1], frame[2])
            result['reactant'] = reactant_path
    
    # Fallback to finished_first.xyz if no forward optimization
    if result['reactant'] is None:
        first_xyz = os.path.join(tsopt_dir, 'finished_first.xyz')
        if os.path.exists(first_xyz):
            result['reactant'] = first_xyz
    
    # Product from backward_end_optimization.trj (last frame)
    backward_trj = os.path.join(tsopt_dir, 'backward_end_optimization.trj')
    if os.path.exists(backward_trj):
        frame = get_last_frame_from_trj(backward_trj)
        if frame:
            product_path = os.path.join(tsopt_dir, 'irc_optimized_product.xyz')
            write_xyz(product_path, frame[0], frame[1], frame[2])
            result['product'] = product_path
    
    # Fallback to finished_last.xyz if no backward optimization
    if result['product'] is None:
        last_xyz = os.path.join(tsopt_dir, 'finished_last.xyz')
        if os.path.exists(last_xyz):
            result['product'] = last_xyz
    
    return result


# ============================================================================
# Main Workflow
# ============================================================================
def run_workflow(input_jsonl: str, reactant_xyz: str, output_dir: str) -> Dict[str, Any]:
    """
    Run complete SSM + IRC workflow.
    
    Returns result dictionary with all outputs.
    """
    result = {
        'status': 'unknown',
        'ssm_status': None,
        'tsopt_status': None,
        'irc_status': None,
        'error': None,
    }
    
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    
    # ========================================================================
    # 1. Parse input JSONL
    # ========================================================================
    print("=" * 60)
    print("Step 1: Parsing input JSONL")
    print("=" * 60)
    
    try:
        with open(input_jsonl, 'r') as f:
            input_data = json.loads(f.readline().strip())
    except Exception as e:
        result['status'] = 'input_error'
        result['error'] = f"Failed to parse input JSONL: {e}"
        return result
    
    # Extract required fields
    charge = input_data.get('charge', 0)
    mult = input_data.get('mult', 1)
    prediction = input_data.get('prediction', '')
    
    print(f"  Charge: {charge}")
    print(f"  Multiplicity: {mult}")
    print(f"  Prediction: {prediction}")
    
    # Parse prediction to bond changes
    cleaned_prediction, changes = parse_prediction(prediction)
    print(f"  Parsed changes: {changes}")
    
    if not changes:
        result['status'] = 'no_bond_changes'
        result['error'] = "No valid bond changes in prediction"
        return result
    
    # Copy input data to result
    result['input_data'] = input_data
    
    # Read reactant to get elements
    elements, coords, _ = read_xyz(reactant_xyz)
    print(f"  Reactant atoms: {len(elements)}")
    
    # ========================================================================
    # 2. Set up and run SSM
    # ========================================================================
    print("\n" + "=" * 60)
    print("Step 2: Running SSM")
    print("=" * 60)
    
    ssm_dir = os.path.join(output_dir, 'ssm')
    
    success, msg = setup_ssm_job(ssm_dir, reactant_xyz, changes, charge, mult)
    if not success:
        result['status'] = 'ssm_setup_failed'
        result['ssm_status'] = msg
        result['error'] = msg
        return result
    
    print(f"  SSM job set up in {ssm_dir}")
    print("  Running SSM (this may take a while)...")
    
    success, ssm_status, barrier = run_ssm(ssm_dir)
    result['ssm_status'] = ssm_status
    result['ssm_barrier'] = barrier
    
    print(f"  SSM status: {ssm_status}")
    if barrier is not None:
        print(f"  Barrier: {barrier:.2f} kcal/mol")
    
    # ========================================================================
    # 3. Extract and analyze SSM structures
    # ========================================================================
    print("\n" + "=" * 60)
    print("Step 3: Analyzing SSM results")
    print("=" * 60)
    
    structures = extract_ssm_structures(ssm_dir)
    
    # Generate geom_graph for each structure
    ssm_results = {
        'reactant_geom_graph': '',
        'product_geom_graph': '',
        'ts_geom_graph': '',
        'bond_changes': '',
    }
    
    bem_r = None
    bem_p = None
    
    # Reactant
    if structures['reactant']:
        print("  Analyzing reactant...")
        bem_path = os.path.join(output_dir, 'reactant_bem.csv')
        geom_graph, bem_r = generate_geom_graph(
            structures['reactant'], charge, elements, bem_path
        )
        ssm_results['reactant_geom_graph'] = geom_graph
        shutil.copy2(structures['reactant'], os.path.join(output_dir, 'reactant.xyz'))
    
    # Product
    if structures['product']:
        print("  Analyzing product...")
        bem_path = os.path.join(output_dir, 'product_bem.csv')
        geom_graph, bem_p = generate_geom_graph(
            structures['product'], charge, elements, bem_path
        )
        ssm_results['product_geom_graph'] = geom_graph
        shutil.copy2(structures['product'], os.path.join(output_dir, 'product.xyz'))
    
    # TS
    if structures['ts']:
        print("  Analyzing TS...")
        bem_path = os.path.join(output_dir, 'ts_bem.csv')
        geom_graph, bem_ts = generate_geom_graph(
            structures['ts'], charge, elements, bem_path
        )
        ssm_results['ts_geom_graph'] = geom_graph
        shutil.copy2(structures['ts'], os.path.join(output_dir, 'ts.xyz'))
    
    # Calculate actual bond changes from BEMs
    if bem_r is not None and bem_p is not None:
        ssm_results['bond_changes'] = format_bond_changes(bem_r, bem_p, elements)
        print(f"  Computed bond changes: {ssm_results['bond_changes']}")
    
    result['ssm_results'] = ssm_results
    
    # Write SSM output JSONL
    ssm_output = {**input_data, **ssm_results, 'ssm_status': ssm_status, 'ssm_barrier': barrier}
    with open(os.path.join(output_dir, 'SSM_output.jsonl'), 'w') as f:
        f.write(json.dumps(ssm_output) + '\n')
    
    # Cleanup SSM scratch
    print("  Cleaning up SSM scratch directory...")
    cleanup_ssm_scratch(os.path.join(ssm_dir, 'scratch'))
    
    # ========================================================================
    # 4. Run TSOPT + IRC if TS was found
    # ========================================================================
    if structures['ts'] is None or barrier is None or barrier <= 0:
        print("\n  No valid TS found, skipping TSOPT+IRC")
        result['status'] = 'ssm_complete_no_ts'
        return result
    
    print("\n" + "=" * 60)
    print("Step 4: Running TSOPT")
    print("=" * 60)
    
    tsopt_dir = os.path.join(output_dir, 'tsopt_irc')
    setup_tsopt(tsopt_dir, structures['ts'], charge, mult)
    
    print(f"  TSOPT job set up in {tsopt_dir}")
    print("  Running TSOPT...")
    
    success, tsopt_status = run_tsopt(tsopt_dir)
    result['tsopt_status'] = tsopt_status
    print(f"  TSOPT status: {tsopt_status}")
    
    if not success:
        result['status'] = 'tsopt_failed'
        # Cleanup even on failure
        cleanup_tsopt_irc(tsopt_dir)
        return result
    
    # ========================================================================
    # 5. Run IRC
    # ========================================================================
    print("\n" + "=" * 60)
    print("Step 5: Running IRC")
    print("=" * 60)
    
    setup_irc(tsopt_dir, charge, mult)
    print("  Running IRC...")
    
    success, irc_status = run_irc(tsopt_dir)
    result['irc_status'] = irc_status
    print(f"  IRC status: {irc_status}")
    
    if not success:
        result['status'] = 'irc_failed'
        # Cleanup even on failure
        cleanup_tsopt_irc(tsopt_dir)
        return result
    
    # ========================================================================
    # 6. Analyze IRC results
    # ========================================================================
    print("\n" + "=" * 60)
    print("Step 6: Analyzing IRC results")
    print("=" * 60)
    
    # Extract optimized IRC structures
    irc_structures = extract_irc_structures(tsopt_dir)
    
    irc_results = {
        'reactant_geom_graph': '',
        'product_geom_graph': '',
        'ts_geom_graph': '',
        'bond_changes': '',
        'irc_barrier': None,
    }
    
    irc_bem_r = None
    irc_bem_p = None
    
    # IRC reactant (from forward_end_optimization.trj last frame)
    if irc_structures['reactant']:
        print("  Analyzing IRC reactant (optimized)...")
        bem_path = os.path.join(output_dir, 'irc_reactant_bem.csv')
        geom_graph, irc_bem_r = generate_geom_graph(irc_structures['reactant'], charge, elements, bem_path)
        irc_results['reactant_geom_graph'] = geom_graph
        shutil.copy2(irc_structures['reactant'], os.path.join(output_dir, 'irc_reactant.xyz'))
    
    # IRC product (from backward_end_optimization.trj last frame)
    if irc_structures['product']:
        print("  Analyzing IRC product (optimized)...")
        bem_path = os.path.join(output_dir, 'irc_product_bem.csv')
        geom_graph, irc_bem_p = generate_geom_graph(irc_structures['product'], charge, elements, bem_path)
        irc_results['product_geom_graph'] = geom_graph
        shutil.copy2(irc_structures['product'], os.path.join(output_dir, 'irc_product.xyz'))
    
    # IRC TS (ts_final_geometry.xyz)
    if irc_structures['ts']:
        print("  Analyzing IRC TS...")
        bem_path = os.path.join(output_dir, 'irc_ts_bem.csv')
        geom_graph, irc_bem_ts = generate_geom_graph(irc_structures['ts'], charge, elements, bem_path)
        irc_results['ts_geom_graph'] = geom_graph
        shutil.copy2(irc_structures['ts'], os.path.join(output_dir, 'irc_ts.xyz'))
    
    # Calculate bond changes from IRC BEMs
    if irc_bem_r is not None and irc_bem_p is not None:
        irc_results['bond_changes'] = format_bond_changes(irc_bem_r, irc_bem_p, elements)
        print(f"  IRC bond changes: {irc_results['bond_changes']}")
    
    # Parse IRC barrier from irc.out
    irc_barrier = parse_irc_barrier(os.path.join(tsopt_dir, 'irc.out'))
    irc_results['irc_barrier'] = irc_barrier
    if irc_barrier is not None:
        print(f"  IRC barrier: {irc_barrier:.2f} kcal/mol")
    
    result['irc_results'] = irc_results
    
    # Write IRC output JSONL
    irc_output = {**input_data, **irc_results, 'irc_status': irc_status}
    with open(os.path.join(output_dir, 'IRC_output.jsonl'), 'w') as f:
        f.write(json.dumps(irc_output) + '\n')
    
    # Cleanup TSOPT/IRC directory
    print("  Cleaning up TSOPT/IRC directory...")
    cleanup_tsopt_irc(tsopt_dir)
    
    result['status'] = 'complete'
    print("\n" + "=" * 60)
    print("Workflow completed successfully!")
    print("=" * 60)
    
    return result


# ============================================================================
# CLI Entry Point
# ============================================================================
def main():
    parser = argparse.ArgumentParser(
        description="SSM + TSOPT/IRC Workflow Runner",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python ssm_irc_runner.py --input input.jsonl --xyz reactant.xyz --output-dir ./output
  python ssm_irc_runner.py -i input.jsonl -x reactant.xyz -o ./results
        """
    )
    
    parser.add_argument('-i', '--input', required=True,
                        help='Input JSONL file (single line)')
    parser.add_argument('-x', '--xyz', required=True,
                        help='Reactant XYZ file')
    parser.add_argument('-o', '--output-dir', default='./output',
                        help='Output directory (default: ./output)')
    
    args = parser.parse_args()
    
    # Run workflow
    result = run_workflow(args.input, args.xyz, args.output_dir)
    
    # Write final status
    status_file = os.path.join(args.output_dir, 'workflow_status.json')
    with open(status_file, 'w') as f:
        json.dump(result, f, indent=2, default=str)
    
    print(f"\nFinal status: {result['status']}")
    print(f"Results saved to: {args.output_dir}")
    
    # Return appropriate exit code
    if result['status'] == 'complete':
        sys.exit(0)
    elif result['status'].startswith('ssm_complete'):
        sys.exit(0)  # SSM completed, even if no TS
    else:
        sys.exit(1)


if __name__ == '__main__':
    main()

