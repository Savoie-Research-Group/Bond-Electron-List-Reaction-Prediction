#!/usr/bin/env python3
"""
xyz_to_hashjsonl.py — Unified pipeline: XYZ → BEM → BEL → WL hash → JSONL

Architecture:
    HOST (this script)                     CONTAINER (.sif)
    ──────────────────                     ─────────────────
    1. Find XYZ files                      
    2. RDKit validation                    
    3. ──── singularity exec ──────────►   YARP BEM
       ◄── JSON on stdout ────────────     BEM → BEL (fixed bem_to_adj_list.py)
                                           molSimplify geometry
    4. WL hash from BEL (host)             
    5. Metal count / bond filtering        
    6. Write JSONL                         

BEL is generated inside the container by the FIXED bem_to_adj_list.py,
which correctly reads valence from BEM diagonal, detects dative bonds
via the adjacency matrix, and places valence on source atoms.

Output JSONL (one line per XYZ):
    {
      "xyz_path":        "/absolute/path/to/file.xyz",
      "wl_hash":         "a1b2c3d4e5f67890",
      "wl_hashes":       ["hash1", "hash2", ...],
      "bel":             "Pd0/10-P2^/2,C26^,C28^ ...",
      "subgraph_bels":   ["Pd0/10-P2^/2,...", "H1-O2/4"],
      "geom_string":     "Pd0[P2,C26,C28]/tp",
      "n_atoms":         42,
      "charge":          0,
      "num_metals":      1,
      "metal_elements":  ["Pd"]
    }

Usage:
    python xyz_to_hashjsonl.py ./xyz_folder/ -o output.jsonl \
        --sif /path/to/container.sif

    python xyz_to_hashjsonl.py ./xyzs/ -o out.jsonl \
        --sif container.sif --min-metals 1 --max-metals 2 \
        --filter-invalid-bonds -v

    # Without container (requires YARP + molSimplify in current env):
    python xyz_to_hashjsonl.py ./xyzs/ -o out.jsonl --no-container

Dependencies (host):
    - numpy
    - rdkit  (optional, for XYZ validation)

Dependencies (container .sif):
    - yarp, molSimplify, geometry_analyzer.py, xyz_bem_geom.py
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np


# ╔═══════════════════════════════════════════════════════════════════════╗
# ║  ELEMENT CLASSIFICATION  (from filter_adj_list.py)                  ║
# ╚═══════════════════════════════════════════════════════════════════════╝

TRANSITION_METALS = {
    'Sc','Ti','V','Cr','Mn','Fe','Co','Ni','Cu','Zn',
    'Y','Zr','Nb','Mo','Tc','Ru','Rh','Pd','Ag','Cd',
    'La','Hf','Ta','W','Re','Os','Ir','Pt','Au','Hg',
    'Ce','Pr','Nd','Pm','Sm','Eu','Gd','Tb','Dy','Ho','Er','Tm','Yb','Lu',
    'Ac','Th','Pa','U','Np','Pu','Am',
}
ALKALI_METALS          = {'Li','Na','K','Rb','Cs','Fr'}
ALKALINE_EARTH_METALS  = {'Be','Mg','Ca','Sr','Ba','Ra'}
POST_TRANSITION_METALS = {'Al','Ga','In','Sn','Tl','Pb','Bi','Po'}
METALLOIDS             = {'B','Si','Ge','As','Sb','Te'}

ALL_METALS = (TRANSITION_METALS | ALKALI_METALS | ALKALINE_EARTH_METALS
              | POST_TRANSITION_METALS | METALLOIDS)

def is_metal(el: str) -> bool:
    return el in ALL_METALS

def is_transition_metal(el: str) -> bool:
    return el in TRANSITION_METALS


# ╔═══════════════════════════════════════════════════════════════════════╗
# ║  STEP 0 — READ XYZ  (host-side, for validation)                    ║
# ╚═══════════════════════════════════════════════════════════════════════╝

def read_xyz(filepath: str) -> Tuple[List[str], np.ndarray, int]:
    """Read a single-frame XYZ file. Raises ValueError for multi-frame."""
    with open(filepath) as f:
        text = f.read()
    lines = text.strip().splitlines()
    if not lines:
        raise ValueError("empty file")
    try:
        n_atoms = int(lines[0].strip())
    except ValueError:
        raise ValueError(f"first line is not an atom count: {lines[0]!r}")

    expected = n_atoms + 2
    remaining = [l for l in lines[expected:] if l.strip()]
    if remaining:
        try:
            int(remaining[0].strip())
            raise ValueError(
                f"multi-frame XYZ detected ({len(lines)} lines, "
                f"expected {expected} for {n_atoms} atoms)")
        except ValueError as e:
            if "multi-frame" in str(e):
                raise

    comment = lines[1].strip() if len(lines) > 1 else ""
    charge = 0
    m = re.search(r'[cCqQ](?:harge)?\s*=\s*(-?\d+)', comment)
    if m:
        charge = int(m.group(1))

    elements, coords = [], []
    for line in lines[2:2 + n_atoms]:
        parts = line.split()
        if len(parts) < 4:
            raise ValueError(f"bad coordinate line: {line!r}")
        elements.append(parts[0])
        coords.append([float(parts[1]), float(parts[2]), float(parts[3])])

    if len(elements) != n_atoms:
        raise ValueError(f"atom count mismatch: header={n_atoms}, found={len(elements)}")
    return elements, np.array(coords), charge


# ╔═══════════════════════════════════════════════════════════════════════╗
# ║  STEP 1 — RDKIT VALIDATION  (host-side)                            ║
# ║                                                                     ║
# ║  NOTE: RDKit's DetermineBonds hangs or crashes on transition-metal  ║
# ║  complexes (tries to parse "Co-N" as element, etc.).  We SKIP bond  ║
# ║  perception for molecules containing metals.  For organic-only      ║
# ║  molecules we still do full sanitisation + fragment check.          ║
# ╚═══════════════════════════════════════════════════════════════════════╝

_RDKIT_AVAILABLE = False
try:
    from rdkit import Chem
    from rdkit.Geometry import Point3D
    try:
        from rdkit.Chem import rdDetermineBonds as rdb
    except ImportError:
        rdb = None
    _RDKIT_AVAILABLE = True
except ImportError:
    pass

# Elements for which RDKit bond perception is unreliable
_SKIP_BOND_PERCEPTION = ALL_METALS | {
    'Se', 'At', 'Rn', 'Fr', 'Ra',
}


def _mol_from_xyz_block_fallback(block: str):
    lines = [l.strip() for l in block.strip().splitlines()]
    n_atoms = int(lines[0])
    mol = Chem.RWMol()
    conf = Chem.Conformer(n_atoms)
    for i in range(n_atoms):
        parts = lines[i + 2].split()
        idx = mol.AddAtom(Chem.Atom(parts[0]))
        conf.SetAtomPosition(idx, Point3D(float(parts[1]),
                                          float(parts[2]),
                                          float(parts[3])))
    mol.AddConformer(conf, assignId=True)
    return mol.GetMol()


def rdkit_validate_xyz(filepath: str, cov_factor: float = 1.3) -> Optional[str]:
    """Validate XYZ via RDKit.  Returns error string, or None if OK.

    For metal complexes: only checks that atoms load successfully
    (bond perception is skipped — it hangs/crashes on TM complexes).
    For organic molecules: full bond perception + sanitisation + fragment check.
    """
    if not _RDKIT_AVAILABLE:
        return "rdkit not installed"
    block = Path(filepath).read_text()

    # ── Load atoms ──────────────────────────────────────────────────────
    mol = None
    try:
        mol = Chem.MolFromXYZBlock(block, sanitize=False)
    except (AttributeError, TypeError):
        pass
    if mol is None or mol.GetNumAtoms() == 0:
        try:
            mol = _mol_from_xyz_block_fallback(block)
        except Exception as e:
            return f"rdkit load failed: {e}"

    # ── Check if molecule contains metals ───────────────────────────────
    has_metal = False
    for atom in mol.GetAtoms():
        if atom.GetSymbol() in _SKIP_BOND_PERCEPTION:
            has_metal = True
            break

    if has_metal:
        # For metal complexes: skip bond perception entirely.
        # Just verify all atoms loaded (no fragment check possible without bonds).
        return None

    # ── Organic molecule: full validation ───────────────────────────────
    if rdb is not None:
        try:
            if hasattr(rdb, "DetermineConnectivity"):
                rdb.DetermineConnectivity(mol, covFactor=cov_factor, charge=0)
            else:
                rdb.DetermineBonds(mol, covFactor=cov_factor, charge=0)
        except Exception as e:
            return f"rdkit bond perception failed: {e}"
    try:
        Chem.SanitizeMol(mol, sanitizeOps=Chem.SanitizeFlags.SANITIZE_ADJUSTHS)
    except Exception as e:
        return f"rdkit sanitisation failed: {e}"

    frags = Chem.GetMolFrags(mol)
    if len(frags) > 1:
        return f"multiple fragments ({len(frags)})"
    return None


# ╔═══════════════════════════════════════════════════════════════════════╗
# ║  STEP 2 — CALL CONTAINER  (BEM + geometry via singularity exec)     ║
# ╚═══════════════════════════════════════════════════════════════════════╝

def call_container(sif_path: str, xyz_path: str, charge: Optional[int],
                   loose_geom: bool = False,
                   bind_dirs: Optional[List[str]] = None,
                   timeout: int = 300) -> Dict[str, Any]:
    """Call container → get BEM + geometry JSON for one XYZ."""
    abs_xyz = os.path.abspath(xyz_path)
    xyz_dir = os.path.dirname(abs_xyz)

    runtime = "apptainer" if _has_apptainer() else "singularity"
    cmd = [runtime, "exec"]

    binds = {xyz_dir}
    if bind_dirs:
        binds.update(os.path.abspath(d) for d in bind_dirs)
    for d in sorted(binds):
        cmd.extend(["--bind", f"{d}:{d}"])

    cmd.append(sif_path)
    cmd.extend(["python", "/opt/workflow/xyz_bem_geom.py", abs_xyz])
    if charge is not None:
        cmd.extend(["--charge", str(charge)])
    if loose_geom:
        cmd.append("--loose-geom")

    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return {"error": f"container timeout ({timeout}s)"}
    except FileNotFoundError:
        return {"error": f"runtime not found: {runtime}"}

    if proc.returncode != 0:
        stderr = (proc.stderr or "").strip()[:200]
        return {"error": f"container exit {proc.returncode}: {stderr}"}

    stdout = proc.stdout.strip()
    if not stdout:
        return {"error": "container produced no output"}

    for line in reversed(stdout.splitlines()):
        line = line.strip()
        if line.startswith('{'):
            try:
                return json.loads(line)
            except json.JSONDecodeError as e:
                return {"error": f"JSON parse: {e}"}
    return {"error": f"no JSON in output: {stdout[:200]}"}


_apptainer_cache = None
def _has_apptainer() -> bool:
    global _apptainer_cache
    if _apptainer_cache is None:
        from shutil import which
        _apptainer_cache = which("apptainer") is not None
    return _apptainer_cache


# ╔═══════════════════════════════════════════════════════════════════════╗
# ║  STEP 2b — LOCAL FALLBACK  (--no-container mode)                    ║
# ╚═══════════════════════════════════════════════════════════════════════╝

_YARP_AVAILABLE = False
_silent_yarpecule = None
_GEOM_FUNC = None

def _setup_local():
    global _YARP_AVAILABLE, _silent_yarpecule, _GEOM_FUNC
    for p in ['/opt/workflow/',
              os.path.expanduser('~/metal_ligand_pkg_clean/')]:
        if os.path.isdir(p) and p not in sys.path:
            sys.path.insert(0, p)
    for mod in ['yarp_helpers', 'metal_ligand.yarp_helpers']:
        try:
            m = __import__(mod, fromlist=['silent_yarpecule'])
            _silent_yarpecule = m.silent_yarpecule
            _YARP_AVAILABLE = True
            break
        except ImportError:
            pass
    if not _YARP_AVAILABLE:
        try:
            import contextlib, yarp as yp
            def _fb(p, charge=None, **kw):
                with open(os.devnull,'w') as dn, \
                     contextlib.redirect_stdout(dn), contextlib.redirect_stderr(dn):
                    if charge is not None:
                        return yp.yarpecule((str(p),int(charge)),**kw)
                    return yp.yarpecule(str(p),**kw)
            _silent_yarpecule = _fb; _YARP_AVAILABLE = True
        except ImportError:
            pass
    try:
        from geometry_analyzer import get_geometry_string as gf
        _GEOM_FUNC = gf
    except ImportError:
        pass

def local_bem_geom(xyz_path, charge, loose_geom=False):
    if not _YARP_AVAILABLE:
        return {"error": "YARP not available locally"}
    try:
        with open(xyz_path) as f: lines = f.readlines()
        n = int(lines[0].strip())
        elements = [lines[i+2].split()[0] for i in range(n)]
        coords = np.array([[float(x) for x in lines[i+2].split()[1:4]] for i in range(n)])
    except Exception as e:
        return {"error": f"read_xyz: {e}"}
    try:
        y = _silent_yarpecule(xyz_path, charge=charge, canon=False)
        bem = y.bond_mats[0].astype(np.int32)
    except Exception as e:
        return {"error": f"yarp: {e}"}

    # BEL conversion: try container's bem_to_adj_list locally
    bel = ""
    try:
        from bem_to_adj_list import bem_to_compressed_adj_list_from_arrays
        bel = bem_to_compressed_adj_list_from_arrays(
            bem, elements, xyz_path=xyz_path, coords=coords)
    except ImportError:
        return {"error": "bem_to_adj_list not available locally — use --sif"}
    except Exception as e:
        return {"error": f"bel conversion: {e}"}

    geom = ""
    if _GEOM_FUNC:
        try: geom = _GEOM_FUNC(xyz_path, strict=not loose_geom)
        except Exception as e: geom = f"error:{str(e)[:80]}"
    return {"elements": elements, "bel": bel,
            "geom_string": geom, "n_atoms": n, "charge": charge, "error": None}


# ╔═══════════════════════════════════════════════════════════════════════╗
# ║  STEP 3 — BEL comes from the container (or local fallback)         ║
# ║                                                                     ║
# ║  BEL is generated inside the container by the FIXED                 ║
# ║  bem_to_adj_list.py, which correctly:                               ║
# ║    - reads valence from BEM diagonal (not a lookup table)           ║
# ║    - uses adjacency matrix for dative bond detection                ║
# ║    - places valence on source atom: Au0/6-C1,C2  (not Au0-C1,C2/6) ║
# ║                                                                     ║
# ║  No host-side BEM→BEL conversion needed.                           ║
# ╚═══════════════════════════════════════════════════════════════════════╝


# ╔═══════════════════════════════════════════════════════════════════════╗
# ║  STEP 4 — WL HASH  (host-side, pure Python)                        ║
# ╚═══════════════════════════════════════════════════════════════════════╝

def _det_hash(obj) -> int:
    return int(hashlib.md5(str(obj).encode()).hexdigest(), 16)

def _extract_element(aid: str) -> str:
    m = re.match(r'([A-Za-z]+)', aid)
    return m.group(1) if m else 'X'

def wl_hash_from_bel(bel_str: str, rounds: int = 6) -> str:
    atom_ids, elements, valences, adj = _parse_bel(bel_str)
    if not atom_ids:
        return hashlib.sha256(b'empty').hexdigest()[:16]
    labels = {a: _det_hash((elements.get(a,'X'), valences.get(a,0))) for a in atom_ids}
    for _ in range(rounds):
        new = {}
        for a in atom_ids:
            ns = tuple(sorted((labels[n],bo) for n,bo in adj.get(a,[])))
            new[a] = _det_hash((labels[a], ns))
        labels = new
    return hashlib.sha256(str(tuple(sorted(labels.values()))).encode()).hexdigest()[:16]


def _wl_hash_atoms(atoms, elements, valences, adj, rounds=6):
    """Core WL hash on an explicit atom set."""
    labels = {a: _det_hash((elements.get(a,'X'), valences.get(a,0))) for a in atoms}
    for _ in range(rounds):
        new = {}
        for a in atoms:
            ns = tuple(sorted((labels[n],bo) for n,bo in adj.get(a,[])))
            new[a] = _det_hash((labels[a], ns))
        labels = new
    return hashlib.sha256(str(tuple(sorted(labels.values()))).encode()).hexdigest()[:16]


def _find_connected_components(atom_ids, adj):
    """BFS decomposition into connected components (largest first)."""
    visited = set()
    components = []
    for start in atom_ids:
        if start in visited:
            continue
        queue = [start]
        comp = []
        while queue:
            atom = queue.pop(0)
            if atom in visited:
                continue
            visited.add(atom)
            comp.append(atom)
            for nb, _ in adj.get(atom, []):
                if nb not in visited:
                    queue.append(nb)
        components.append(comp)
    components.sort(key=lambda c: (-len(c), c[0]))
    return components


def _atom_sort_key(a):
    m = re.match(r'([A-Za-z]+)(\d+)', a)
    return (m.group(1), int(m.group(2))) if m else (a, 0)


_BOND_SYM = {0: '^', 1: '', 2: '=', 3: '#'}

def _reconstruct_subgraph_bel(comp_atoms, valences, adj):
    """Rebuild a minimal BEL string for one connected component."""
    comp_set = set(comp_atoms)
    listed_bonds = set()
    mentioned = set()
    entries = []

    sorted_atoms = sorted(comp_atoms, key=_atom_sort_key)

    for atom in sorted_atoms:
        nbs = []
        for nb, bo in sorted(
            ((n, b) for n, b in adj.get(atom, []) if n in comp_set),
            key=lambda x: _atom_sort_key(x[0]),
        ):
            bond_key = frozenset({atom, nb})
            if bond_key in listed_bonds:
                continue
            listed_bonds.add(bond_key)
            nb_str = nb + _BOND_SYM.get(bo, '')
            if nb in valences:
                nb_str += f'/{valences[nb]}'
            nbs.append(nb_str)
            mentioned.add(nb)

        if nbs:
            src = atom
            if atom in valences:
                src += f'/{valences[atom]}'
            entries.append(f'{src}-{",".join(nbs)}')
            mentioned.add(atom)

    # Isolated atoms
    for atom in sorted_atoms:
        if atom not in mentioned:
            s = atom
            if atom in valences:
                s += f'/{valences[atom]}'
            entries.append(s)

    return ' '.join(entries)


def wl_hashes_and_graphs_from_bel(bel_str: str, rounds: int = 6):
    """Decompose BEL into connected components, return sorted (hash, bel) per subgraph."""
    atom_ids, elements, valences, adj = _parse_bel(bel_str)
    if not atom_ids:
        h = hashlib.sha256(b'empty').hexdigest()[:16]
        return [(h, '')]

    components = _find_connected_components(atom_ids, adj)
    results = []

    for comp_atoms in components:
        comp_set = set(comp_atoms)
        sub_adj = defaultdict(list)
        for a in comp_atoms:
            for nb, bo in adj.get(a, []):
                if nb in comp_set:
                    sub_adj[a].append((nb, bo))
        sub_el = {a: elements[a] for a in comp_atoms}
        sub_val = {a: valences[a] for a in comp_atoms if a in valences}

        h = _wl_hash_atoms(comp_atoms, sub_el, sub_val, sub_adj, rounds)
        bel = _reconstruct_subgraph_bel(comp_atoms, sub_val, sub_adj)
        results.append((h, bel))

    results.sort(key=lambda x: x[0])
    return results

def _parse_bel(bel_str):
    all_atoms: Set[str] = set()
    bonds = []
    valences: Dict[str,int] = {}
    graph_line = None
    for line in bel_str.strip().split('\n'):
        line = line.strip()
        if not line or line.startswith('@'): continue
        if '-' in line and re.search(r'[A-Z][a-z]?\d+\s*-', line):
            graph_line = line; break
    if not graph_line:
        return [],[],{},{}
    def _pn(ns):
        raw,val = ns, None
        vm = re.search(r'/(\d+)$', raw)
        if vm: val=int(vm.group(1)); raw=raw[:vm.start()]
        bo=1
        if raw.endswith('^'): bo,raw=0,raw[:-1]
        elif raw.endswith('='): bo,raw=2,raw[:-1]
        elif raw.endswith('#'): bo,raw=3,raw[:-1]
        else:
            cm=re.search(r':(\d+)$',raw)
            if cm: bo,raw=int(cm.group(1)),raw[:cm.start()]
        return raw,bo,val
    for entry in graph_line.split():
        if '-' in entry:
            sr,nr = entry.split('-',1)
            if '/' in sr:
                sp=sr.rsplit('/',1); src=sp[0]
                try: valences[src]=int(sp[1])
                except ValueError: src=sr
            else: src=sr
            all_atoms.add(src)
            for ns in nr.split(','):
                ns=ns.strip()
                if not ns: continue
                nb,bo,nv = _pn(ns)
                all_atoms.add(nb); bonds.append((src,nb,bo))
                if nv is not None: valences[nb]=nv
        else:
            raw=entry
            if '/' in raw:
                sp=raw.rsplit('/',1); aid=sp[0]
                try: valences[aid]=int(sp[1])
                except ValueError: aid=raw
            else: aid=raw
            all_atoms.add(aid)
    all_atoms.discard('')
    def _sk(a):
        m=re.match(r'([A-Za-z]+)(\d+)',a)
        return (m.group(1),int(m.group(2))) if m else (a,0)
    atom_ids=sorted(all_atoms,key=_sk)
    elements={a:_extract_element(a) for a in atom_ids}
    adj: Dict[str,List[Tuple[str,int]]]=defaultdict(list)
    for a1,a2,bo in bonds: adj[a1].append((a2,bo)); adj[a2].append((a1,bo))
    return atom_ids,elements,valences,adj


# ╔═══════════════════════════════════════════════════════════════════════╗
# ║  STEP 5 — FILTERING  (host-side)                                   ║
# ╚═══════════════════════════════════════════════════════════════════════╝

def analyse_bel(bel_str, elements_list):
    metal_els = [el for el in elements_list if is_metal(el)]
    _,_,_,adj = _parse_bel(bel_str)
    invalid = []
    seen: Set[frozenset] = set()
    for atom, nbs in adj.items():
        for nb, bo in nbs:
            key = frozenset({atom,nb})
            if key in seen: continue
            seen.add(key)
            if bo > 3:
                e1,e2 = _extract_element(atom), _extract_element(nb)
                if not (is_transition_metal(e1) and is_transition_metal(e2)):
                    invalid.append((atom,nb,bo))
    return {'num_metals':len(metal_els), 'metal_elements':sorted(set(metal_els)),
            'has_invalid_bonds':len(invalid)>0, 'invalid_bonds':invalid}


# ╔═══════════════════════════════════════════════════════════════════════╗
# ║  PIPELINE — process one XYZ (multiple charge states)               ║
# ╚═══════════════════════════════════════════════════════════════════════╝

def process_one(xyz_path, sif_path, charges, do_rdkit, cov_factor,
                loose_geom, bind_dirs, timeout, max_atoms=200):
    """Process one XYZ file across multiple charge states.

    Returns:
        (records_list, skip_reason_or_None)

        records_list: list of (record_dict, analysis_dict) for each
                      successful charge state
        skip_reason:  string if the file should be skipped entirely
                      (bad XYZ, too many atoms, rdkit fail)
                      None if at least one charge state was attempted
    """
    abs_path = os.path.abspath(xyz_path)

    # ── Pre-validation (once per file) ──────────────────────────────────
    try:
        elements, coords, file_charge = read_xyz(xyz_path)
    except Exception as e:
        return [], f"read_xyz: {e}"

    if len(elements) > max_atoms:
        return [], f"too many atoms ({len(elements)} > {max_atoms})"

    if do_rdkit:
        err = rdkit_validate_xyz(xyz_path, cov_factor=cov_factor)
        if err:
            return [], f"rdkit: {err}"

    # ── Per-charge processing ───────────────────────────────────────────
    results = []

    for q in charges:
        if sif_path:
            cdata = call_container(sif_path, xyz_path, q,
                                   loose_geom=loose_geom, bind_dirs=bind_dirs,
                                   timeout=timeout)
        else:
            cdata = local_bem_geom(xyz_path, q, loose_geom=loose_geom)

        if cdata.get("error"):
            # Per-charge failure: skip this charge, continue others
            results.append((None, f"charge={q}: {cdata['error']}"))
            continue

        bel = cdata.get("bel", "")
        geom = cdata.get("geom_string", "")
        c_el = cdata.get("elements", elements)

        if not bel:
            results.append((None, f"charge={q}: container returned empty BEL"))
            continue

        wl = wl_hash_from_bel(bel)
        sub = wl_hashes_and_graphs_from_bel(bel)
        analysis = analyse_bel(bel, c_el)

        record = {'xyz_path': abs_path, 'wl_hash': wl,
                  'wl_hashes': [h for h, _ in sub],
                  'bel': bel,
                  'subgraph_bels': [b for _, b in sub],
                  'geom_string': geom, 'n_atoms': len(c_el), 'charge': q,
                  'num_metals': analysis['num_metals'],
                  'metal_elements': analysis['metal_elements']}
        results.append((record, analysis))

    return results, None


# ╔═══════════════════════════════════════════════════════════════════════╗
# ║  MAIN                                                               ║
# ╚═══════════════════════════════════════════════════════════════════════╝

def find_xyz_files(path):
    p = Path(path)
    if p.is_file() and p.suffix.lower()=='.xyz': return [str(p)]
    if p.is_dir(): return sorted(str(f) for f in p.rglob('*.xyz'))
    raise FileNotFoundError(f"not found: {path}")

def main():
    ap = argparse.ArgumentParser(
        description="XYZ → BEL + WL hash + geometry string → JSONL",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Single charge (default q=0)
  python xyz_to_hashjsonl.py ./xyzs/ -o out.jsonl --sif container.sif

  # Three charge states (use = sign for negative values)
  python xyz_to_hashjsonl.py ./xyzs/ -o out.jsonl --sif container.sif \\
      --charges=-1,0,1

  # With filtering
  python xyz_to_hashjsonl.py ./xyzs/ -o out.jsonl --sif container.sif \\
      --charges=-1,0,1 --min-metals 1 --max-metals 2 --filter-invalid-bonds

  # Without container
  python xyz_to_hashjsonl.py ./xyzs/ -o out.jsonl --no-container --charges 0
        """)
    ap.add_argument("input", help="XYZ file or directory")
    ap.add_argument("-o","--output", required=True, help="Output JSONL")
    ap.add_argument("--charges", type=str, default="0",
                    help="Comma-separated charge states to sample "
                         "(default: 0, e.g. \"-1,0,1\"  — use quotes or "
                         "= sign: --charges=-1,0,1)")

    g = ap.add_mutually_exclusive_group()
    g.add_argument("--sif", type=str, default=None, help="Singularity/Apptainer .sif")
    g.add_argument("--no-container", action="store_true")
    ap.add_argument("--bind", type=str, action="append", default=None,
                    help="Extra bind dirs (repeatable)")
    ap.add_argument("--timeout", type=int, default=300, help="Per-file timeout (s)")

    ap.add_argument("--skip-rdkit", action="store_true")
    ap.add_argument("--cov-factor", type=float, default=1.3)
    ap.add_argument("--min-metals", type=int, default=None)
    ap.add_argument("--max-metals", type=int, default=None)
    ap.add_argument("--filter-invalid-bonds", action="store_true")
    ap.add_argument("--max-atoms", type=int, default=200,
                    help="Skip XYZ files with more than N atoms (default 200)")
    ap.add_argument("--loose-geom", action="store_true")
    ap.add_argument("-j","--workers", type=int, default=None,
                    help="Parallel workers (default: auto from $NSLOTS / "
                         "$SLURM_CPUS_PER_TASK, or 1)")
    ap.add_argument("-v","--verbose", action="store_true")
    ap.add_argument("--save-rejects", type=str, default=None)

    args = ap.parse_args()

    # Parse charges
    try:
        charges = [int(q.strip()) for q in args.charges.split(',')]
    except ValueError:
        print(f"ERROR: invalid --charges: {args.charges}", file=sys.stderr)
        sys.exit(1)

    use_container = not args.no_container
    sif = args.sif
    if use_container and sif is None:
        for c in [os.environ.get("XYZ_PIPELINE_SIF",""), "container.sif",
                  os.path.expanduser("~/container.sif")]:
            if c and os.path.isfile(c): sif=c; break
        if sif is None:
            print("ERROR: No .sif. Use --sif PATH or --no-container.", file=sys.stderr)
            sys.exit(1)
    if use_container and not os.path.isfile(sif):
        print(f"ERROR: .sif not found: {sif}", file=sys.stderr); sys.exit(1)
    if not use_container: _setup_local()
    do_rdkit = (not args.skip_rdkit) and _RDKIT_AVAILABLE

    print(f"{'='*60}")
    print("xyz_to_hashjsonl.py — Unified XYZ Pipeline")
    print(f"{'='*60}")
    if use_container:
        rt = "apptainer" if _has_apptainer() else "singularity"
        print(f"  Mode:       container ({rt})")
        print(f"  SIF:        {sif}")
    else:
        print(f"  Mode:       local (no container)")
        print(f"  YARP:       {'OK' if _YARP_AVAILABLE else 'NOT FOUND'}")
        print(f"  Geometry:   {'OK' if _GEOM_FUNC else 'NOT FOUND'}")
    print(f"  RDKit:      {'OK' if _RDKIT_AVAILABLE else 'NOT FOUND'}"
          f"{'  (skipped)' if args.skip_rdkit else ''}")
    print(f"  Charges:    {charges}")
    print()

    xyz_files = find_xyz_files(args.input)
    if not xyz_files:
        print(f"ERROR: no .xyz in {args.input}", file=sys.stderr); sys.exit(1)
    n_total = len(xyz_files)
    print(f"Found {n_total} XYZ file(s)\n")

    # ── Determine worker count ──────────────────────────────────────────
    n_workers = args.workers
    if n_workers is None:
        for env_var in ['NSLOTS', 'SLURM_CPUS_PER_TASK', 'PBS_NP', 'OMP_NUM_THREADS']:
            val = os.environ.get(env_var)
            if val and val.isdigit() and int(val) > 0:
                n_workers = int(val)
                print(f"  Auto-detected {n_workers} workers from ${env_var}")
                break
        if n_workers is None:
            n_workers = 1
    n_workers = min(n_workers, n_total)
    print(f"  Workers: {n_workers}\n")

    stats = Counter()
    reject_log: List[Dict] = []
    t_start = time.time()
    rpt_every = max(1, n_total//100) if n_total>500 else n_total+1

    # Shared args for process_one
    common_kw = dict(
        sif_path=sif if use_container else None,
        charges=charges, do_rdkit=do_rdkit, cov_factor=args.cov_factor,
        loose_geom=args.loose_geom, bind_dirs=args.bind, timeout=args.timeout,
        max_atoms=args.max_atoms,
    )

    def _apply_filters(record, analysis):
        """Apply post-processing filters. Returns (rejected:bool, reason:str|None, stat_key)."""
        if args.min_metals is not None and analysis['num_metals'] < args.min_metals:
            return True, f"num_metals={analysis['num_metals']}<{args.min_metals}", 'filter_min_metals'
        if args.max_metals is not None and analysis['num_metals'] > args.max_metals:
            return True, f"num_metals={analysis['num_metals']}>{args.max_metals}", 'filter_max_metals'
        if args.filter_invalid_bonds and analysis['has_invalid_bonds']:
            return True, f"invalid bonds: {analysis['invalid_bonds'][:3]}", 'filter_invalid_bonds'
        return False, None, None

    def _handle_results(xyz_path, results_list, skip_reason):
        """Process results from process_one. Writes to out_fh, updates stats/rejects."""
        if skip_reason is not None:
            if skip_reason.startswith("too many atoms"):
                stats['skip_max_atoms'] += 1
            elif skip_reason.startswith("read_xyz"):
                stats['skip_bad_xyz'] += 1
            else:
                stats['fail_pipeline'] += 1
            reject_log.append({'xyz_path': os.path.abspath(xyz_path), 'reason': skip_reason})
            if args.verbose:
                print(f"\n  ✗ {xyz_path}: {skip_reason}")
            return

        for record, result2 in results_list:
            if record is None:
                # Per-charge failure
                stats['fail_charge'] += 1
                reject_log.append({'xyz_path': os.path.abspath(xyz_path), 'reason': result2})
                if args.verbose:
                    print(f"\n  ✗ {xyz_path}: {result2}")
                continue

            rejected, reason, stat_key = _apply_filters(record, result2)
            if rejected:
                stats[stat_key] += 1
                reject_log.append({'xyz_path': record['xyz_path'],
                                   'reason': f"charge={record['charge']}: {reason}"})
                if args.verbose:
                    print(f"\n  ⊘ {xyz_path} q={record['charge']}: {reason}")
                continue

            out_fh.write(json.dumps(record, ensure_ascii=False) + '\n')
            out_fh.flush()
            stats['kept'] += 1
            if args.verbose:
                print(f"\n  ✓ {xyz_path} q={record['charge']}  wl={record['wl_hash']}  "
                      f"metals={record['num_metals']}  geom={record['geom_string']}")

    out_fh = open(args.output, 'w')
    completed = 0

    if n_workers == 1:
        # ── Serial mode ─────────────────────────────────────────────────
        for xyz_path in xyz_files:
            completed += 1
            stats['total'] += 1
            if completed % rpt_every == 0 or completed == n_total:
                pct = 100 * completed / n_total
                print(f"\r  [{completed:>{len(str(n_total))}d}/{n_total}] "
                      f"{pct:5.1f}%  kept={stats['kept']}  "
                      f"skip={stats['skip_max_atoms']+stats['skip_bad_xyz']}  "
                      f"fail={stats['fail_pipeline']}+{stats['fail_charge']}",
                      end='', flush=True)

            results_list, skip_reason = process_one(xyz_path, **common_kw)
            _handle_results(xyz_path, results_list, skip_reason)
    else:
        # ── Parallel mode ───────────────────────────────────────────────
        with ThreadPoolExecutor(max_workers=n_workers) as pool:
            future_to_path = {
                pool.submit(process_one, xyz_path, **common_kw): xyz_path
                for xyz_path in xyz_files
            }

            for future in as_completed(future_to_path):
                xyz_path = future_to_path[future]
                completed += 1
                stats['total'] += 1

                if completed % rpt_every == 0 or completed == n_total:
                    pct = 100 * completed / n_total
                    print(f"\r  [{completed:>{len(str(n_total))}d}/{n_total}] "
                          f"{pct:5.1f}%  kept={stats['kept']}  "
                          f"skip={stats['skip_max_atoms']+stats['skip_bad_xyz']}  "
                          f"fail={stats['fail_pipeline']}+{stats['fail_charge']}",
                          end='', flush=True)

                try:
                    results_list, skip_reason = future.result()
                except Exception as e:
                    stats['fail_pipeline'] += 1
                    reject_log.append({'xyz_path': os.path.abspath(xyz_path),
                                       'reason': f"exception: {e}"})
                    if args.verbose:
                        print(f"\n  ✗ {xyz_path}: {e}")
                    continue

                _handle_results(xyz_path, results_list, skip_reason)

    out_fh.close()
    print()

    if args.save_rejects and reject_log:
        with open(args.save_rejects,'w') as rf:
            for e in reject_log:
                rf.write(json.dumps(e, ensure_ascii=False)+'\n')

    elapsed = time.time()-t_start
    rate = stats['total']/elapsed if elapsed>0 else 0
    print(f"{'='*60}")
    print("SUMMARY")
    print(f"{'='*60}")
    print(f"  Total XYZ files:      {stats['total']}")
    print(f"  Charge states:        {charges}")
    print(f"  Skipped (>max atoms): {stats['skip_max_atoms']}")
    print(f"  Skipped (bad XYZ):    {stats['skip_bad_xyz']}")
    print(f"  Container failures:   {stats['fail_pipeline']}")
    print(f"  Per-charge failures:  {stats['fail_charge']}")
    if args.min_metals is not None:
        print(f"  Filtered (min metals):{stats['filter_min_metals']}")
    if args.max_metals is not None:
        print(f"  Filtered (max metals):{stats['filter_max_metals']}")
    if args.filter_invalid_bonds:
        print(f"  Filtered (bad bonds): {stats['filter_invalid_bonds']}")
    print(f"  ────────────────────")
    print(f"  Kept (output lines):  {stats['kept']}")
    print(f"\n  Elapsed: {elapsed:.1f}s  ({rate:.1f} files/s)")
    print(f"  Output: {args.output}")
    if args.save_rejects and reject_log:
        print(f"  Rejects: {args.save_rejects} ({len(reject_log)} entries)")
    print()

if __name__ == "__main__":
    main()
