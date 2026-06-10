#!/usr/bin/env python3
"""
xyz_bem_geom.py — Container entry-point for xyz_to_hashjsonl.py

Runs inside the container to compute:
  1. BEM via YARP
  2. BEL via bem_to_adj_list.py (container's fixed version)
  3. Geometry string via molSimplify

Outputs a single JSON line to stdout. All logging goes to stderr.

Usage (from host):
    singularity exec container.sif python /opt/workflow/xyz_bem_geom.py mol.xyz
    singularity exec container.sif python /opt/workflow/xyz_bem_geom.py mol.xyz --charge -1

Output JSON:
    {
      "elements": ["Pd","P","C",...],
      "bel": "Pd0/10-P2^/2,C26^,C28^ ...",
      "geom_string": "Pd0[P2,C26,C28]/tp",
      "n_atoms": 42,
      "charge": 0,
      "error": null
    }
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import numpy as np
from pathlib import Path

# ── Container workflow imports ──────────────────────────────────────────
sys.path.insert(0, '/opt/workflow')

try:
    from yarp_helpers import silent_yarpecule
    YARP_OK = True
except ImportError:
    YARP_OK = False

try:
    from bem_to_adj_list import (
        bem_to_compressed_adj_list_from_arrays,
        read_xyz as bta_read_xyz,
    )
    BEL_OK = True
except ImportError:
    BEL_OK = False

try:
    from geometry_analyzer import get_geometry_string
    GEOM_OK = True
except ImportError:
    GEOM_OK = False


def read_xyz_charge(filepath: str) -> int:
    """Try to extract charge from the XYZ comment line."""
    with open(filepath) as f:
        f.readline()
        comment = f.readline().strip()
    m = re.search(r'[cCqQ](?:harge)?\s*=\s*(-?\d+)', comment)
    return int(m.group(1)) if m else 0


def main():
    ap = argparse.ArgumentParser(description="Container BEM+BEL+geometry helper")
    ap.add_argument("xyz", help="Path to XYZ file")
    ap.add_argument("--charge", type=int, default=None,
                    help="Molecular charge (overrides XYZ comment)")
    ap.add_argument("--strict-geom", action="store_true", default=True)
    ap.add_argument("--loose-geom", action="store_true")
    args = ap.parse_args()

    result = {
        "elements": None,
        "bel": "",
        "geom_string": "",
        "n_atoms": 0,
        "charge": 0,
        "error": None,
    }

    xyz_path = args.xyz
    if not os.path.isfile(xyz_path):
        result["error"] = f"file not found: {xyz_path}"
        print(json.dumps(result))
        sys.exit(1)

    charge = args.charge if args.charge is not None else read_xyz_charge(xyz_path)
    result["charge"] = charge

    # ── Read elements + coords ──────────────────────────────────────────
    try:
        with open(xyz_path) as f:
            lines = f.readlines()
        n_atoms = int(lines[0].strip())
        elements = []
        coords = []
        for line in lines[2:2 + n_atoms]:
            parts = line.split()
            elements.append(parts[0])
            coords.append([float(parts[1]), float(parts[2]), float(parts[3])])
        coords = np.array(coords)
        result["elements"] = elements
        result["n_atoms"] = n_atoms
    except Exception as e:
        result["error"] = f"read_xyz: {e}"
        print(json.dumps(result))
        sys.exit(1)

    # ── YARP BEM ────────────────────────────────────────────────────────
    if not YARP_OK:
        result["error"] = "yarp not available in container"
        print(json.dumps(result), flush=True)
        sys.exit(1)

    try:
        y = silent_yarpecule(xyz_path, charge=charge, canon=False)
        bem = y.bond_mats[0].astype(np.int32)
    except Exception as e:
        result["error"] = f"yarp: {e}"
        print(json.dumps(result), flush=True)
        sys.exit(1)

    # ── BEM → BEL (using container's fixed bem_to_adj_list.py) ─────────
    if BEL_OK:
        try:
            bel = bem_to_compressed_adj_list_from_arrays(
                bem, elements, xyz_path=xyz_path, coords=coords
            )
            result["bel"] = bel
        except Exception as e:
            result["error"] = f"bel conversion: {e}"
            print(json.dumps(result), flush=True)
            sys.exit(1)
    else:
        result["error"] = "bem_to_adj_list not available in container"
        print(json.dumps(result), flush=True)
        sys.exit(1)

    # ── Geometry string ─────────────────────────────────────────────────
    if GEOM_OK:
        try:
            strict = not args.loose_geom
            result["geom_string"] = get_geometry_string(xyz_path, strict=strict)
        except Exception as e:
            result["geom_string"] = f"error:{str(e)[:80]}"
            print(f"WARNING: geometry failed: {e}", file=sys.stderr)
    else:
        result["geom_string"] = ""
        print("WARNING: geometry_analyzer not available", file=sys.stderr)

    # ── Output ──────────────────────────────────────────────────────────
    result["error"] = None
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
