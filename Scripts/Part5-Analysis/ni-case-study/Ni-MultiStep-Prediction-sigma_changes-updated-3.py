#!/usr/bin/env python3
"""
sigma_changes.py — Compute σ-bond changes between reactant and product XYZ files.

Uses YARP (via container) to generate BEMs, then computes σ-crossing bond changes.

Usage:
    python sigma_changes.py reactant.xyz product.xyz
    python sigma_changes.py reactant.xyz product.xyz --charge 0
    python sigma_changes.py reactant.xyz product.xyz --container /path/to/ssm_irc_workflow.sif
    python sigma_changes.py reactant.xyz product.xyz --all   # show ALL bond changes, not just σ

Output:
    C42-Cl50:n>1;C42-Ni38:1>0;Cl50-Ni38:1>n
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np

# ============================================================================
# YARP availability
# ============================================================================
try:
    import yarp as yp
    YARP_OK = True
except ImportError:
    YARP_OK = False


# ============================================================================
# Read XYZ
# ============================================================================

def read_xyz(filepath: str) -> Tuple[List[str], np.ndarray]:
    with open(filepath) as f:
        lines = f.readlines()
    n = int(lines[0].strip())
    elements, coords = [], []
    for line in lines[2 : 2 + n]:
        parts = line.split()
        elements.append(parts[0])
        coords.append([float(parts[1]), float(parts[2]), float(parts[3])])
    return elements, np.array(coords)


# ============================================================================
# BEM from YARP (native)
# ============================================================================

def get_bem_native(xyz_path: str, charge: int = 0) -> Optional[np.ndarray]:
    if not YARP_OK:
        return None
    devnull = open(os.devnull, "w")
    import contextlib
    with contextlib.redirect_stdout(devnull), contextlib.redirect_stderr(devnull):
        y = yp.yarpecule(xyz_path, q=charge, canon=False)
    return y.bond_mats[0].astype(np.int32)


# ============================================================================
# BEM from container
# ============================================================================

_CONTAINER_SCRIPT = r'''
import sys, json, os, contextlib
import numpy as np
sys.path.insert(0, "/opt/workflow")
from yarp_helpers import silent_yarpecule

# Parse --output first
outpath = None
skip_indices = set()
for i, a in enumerate(sys.argv):
    if a == "--output" and i + 1 < len(sys.argv):
        outpath = sys.argv[i + 1]
        skip_indices.add(i)
        skip_indices.add(i + 1)
        break

results = {}
for idx, spec in enumerate(sys.argv[1:], start=1):
    if idx in skip_indices or spec.startswith("--"):
        continue
    if ":" in spec:
        path, q = spec.rsplit(":", 1)
        try: charge = int(q)
        except ValueError: path, charge = spec, 0
    else:
        path, charge = spec, 0
    try:
        y = silent_yarpecule(path, charge=charge, canon=False)
        bem = y.bond_mats[0].astype(np.int32)
        results[path] = {"bem": bem.tolist(), "n": len(bem)}
    except Exception as e:
        results[path] = {"error": str(e)}
        print(f"  [warn] BEM failed for {path}: {e}", file=sys.stderr)

if outpath:
    with open(outpath, "w") as f:
        json.dump(results, f)
else:
    print(json.dumps(results))
'''


def get_bems_via_container(
    xyz_paths: List[str], charges: List[int], container_image: str
) -> dict:
    """Run YARP inside the container, return {abs_path: np.ndarray} for each file."""
    # Write the helper script to a temp file in CWD (which we bind into the container)
    tmp_script = Path(tempfile.mktemp(suffix=".py", dir=str(Path.cwd())))
    tmp_script.write_text(_CONTAINER_SCRIPT)
    tmp_out = Path.cwd() / ".bems_tmp.json"

    # The container's conda env python — from run_ssm_irc.sh:
    #   export PATH="/opt/conda/envs/classy_yarp/bin:${PATH}"
    CONTAINER_PYTHON = "/opt/conda/envs/classy_yarp/bin/python"

    try:
        # Build specs: "abs_path:charge" for each file
        specs = [f"{str(Path(p).resolve())}:{q}" for p, q in zip(xyz_paths, charges)]

        # Collect all directories that need binding into the container
        bind_dirs = set()
        for p in xyz_paths:
            bind_dirs.add(str(Path(p).resolve().parent))
        bind_dirs.add(str(Path.cwd()))
        bind_arg = ",".join(f"{d}:{d}" for d in sorted(bind_dirs))

        cmd = [
            "apptainer", "exec",
            "--env", "PYTHONPATH=/opt/workflow",
            "--bind", bind_arg,
            container_image,
            CONTAINER_PYTHON,
            str(tmp_script), "--output", str(tmp_out),
        ] + specs

        print(f"  [container] Running apptainer exec ...", file=sys.stderr)
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=300)

        if result.returncode != 0:
            # Try singularity as fallback
            cmd[0] = "singularity"
            print(f"  [container] apptainer failed, trying singularity ...", file=sys.stderr)
            result = subprocess.run(cmd, capture_output=True, text=True, timeout=300)

        # Always print container output for diagnostics
        if result.stdout.strip():
            for line in result.stdout.strip().splitlines():
                print(f"  [container stdout] {line}", file=sys.stderr)
        if result.stderr.strip():
            for line in result.stderr.strip().splitlines():
                print(f"  [container stderr] {line}", file=sys.stderr)

        if result.returncode != 0:
            print(f"[error] Container exited with code {result.returncode}", file=sys.stderr)
            sys.exit(1)

        if not tmp_out.exists():
            print(f"[error] Container did not produce output file: {tmp_out}", file=sys.stderr)
            sys.exit(1)

        with open(tmp_out) as f:
            raw = json.load(f)

        bems = {}
        for p in xyz_paths:
            abs_p = str(Path(p).resolve())
            entry = raw.get(abs_p, {})
            if "bem" in entry:
                bems[p] = np.array(entry["bem"], dtype=np.int32)
            else:
                err = entry.get("error", "unknown")
                print(f"[error] BEM failed for {p}: {err}", file=sys.stderr)
        return bems

    finally:
        tmp_script.unlink(missing_ok=True)
        tmp_out.unlink(missing_ok=True)


# ============================================================================
# σ-bond change computation (from fix_geom_graph.py / ssm_irc_runner.py)
# ============================================================================

def compute_bond_changes(
    bem_r: np.ndarray, bem_p: np.ndarray, elements: List[str], sigma_only: bool = True
) -> List[dict]:
    """
    Compare two BEMs and return bond changes.

    σ-crossing filter: keep only changes where one side is in {n,0}
    and the other is in {1,2,3}.  Excludes n↔0 and ≥1↔≥1.
    """
    n = len(elements)
    labels = [f"{elements[i]}{i}" for i in range(n)]
    changes = []

    for i in range(n):
        for j in range(i + 1, n):
            r_order = int(bem_r[i, j])
            p_order = int(bem_p[i, j])
            if r_order == p_order:
                continue

            if sigma_only:
                r_bonded = r_order >= 1
                p_bonded = p_order >= 1
                if r_bonded == p_bonded:
                    continue  # ≥1↔≥1 or 0↔0 — not σ-crossing

            r_str = "n" if r_order == 0 else str(r_order)
            p_str = "n" if p_order == 0 else str(p_order)
            changes.append({
                "pair": f"{labels[i]}-{labels[j]}",
                "change": f"{r_str}>{p_str}",
                "i": i, "j": j,
                "before": r_order, "after": p_order,
            })

    return changes


def format_changes(changes: List[dict]) -> str:
    """Format as semicolon-separated string: C42-Cl50:n>1;C42-Ni38:1>0"""
    return ";".join(f"{c['pair']}:{c['change']}" for c in changes)


# ============================================================================
# CLI
# ============================================================================

def main():
    ap = argparse.ArgumentParser(
        description="Compute σ-bond changes between reactant and product XYZ files.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="Example: python sigma_changes.py int3.xyz int4.xyz --charge 0",
    )
    ap.add_argument("reactant", help="Reactant XYZ file")
    ap.add_argument("product", help="Product XYZ file")
    ap.add_argument("--charge", type=int, default=0, help="Molecular charge (default: 0)")
    ap.add_argument("--container", type=str, default=None,
                    help="Path to .sif container with YARP (used if YARP not in env)")
    ap.add_argument("--all", action="store_true",
                    help="Show ALL bond changes, not just σ-crossings")
    ap.add_argument("--verbose", "-v", action="store_true",
                    help="Verbose output with per-pair details")
    args = ap.parse_args()

    for f in [args.reactant, args.product]:
        if not Path(f).exists():
            print(f"[error] File not found: {f}", file=sys.stderr)
            sys.exit(1)

    # Read elements (for labeling)
    r_elements, _ = read_xyz(args.reactant)
    p_elements, _ = read_xyz(args.product)
    if len(r_elements) != len(p_elements):
        print(f"[error] Atom count mismatch: {args.reactant} has {len(r_elements)}, "
              f"{args.product} has {len(p_elements)}", file=sys.stderr)
        sys.exit(1)

    # Get BEMs
    use_container = args.container is not None or not YARP_OK
    if use_container and args.container is None:
        print("[error] YARP not installed. Pass --container /path/to/ssm_irc_workflow.sif",
              file=sys.stderr)
        sys.exit(1)

    if use_container:
        bems = get_bems_via_container(
            [args.reactant, args.product],
            [args.charge, args.charge],
            args.container,
        )
        bem_r = bems.get(args.reactant)
        bem_p = bems.get(args.product)
        if bem_r is None or bem_p is None:
            print("[error] Failed to compute BEMs.", file=sys.stderr)
            sys.exit(1)
    else:
        bem_r = get_bem_native(args.reactant, args.charge)
        bem_p = get_bem_native(args.product, args.charge)
        if bem_r is None or bem_p is None:
            print("[error] YARP BEM computation failed.", file=sys.stderr)
            sys.exit(1)

    # Compute changes
    sigma_only = not args.all
    changes = compute_bond_changes(bem_r, bem_p, r_elements, sigma_only=sigma_only)

    if not changes:
        label = "σ-bond" if sigma_only else "bond"
        print(f"No {label} changes detected.")
        return

    # Output
    if args.verbose:
        mode = "σ-crossing" if sigma_only else "all"
        print(f"Bond changes ({mode}): {args.reactant} → {args.product}")
        print(f"{'Pair':<20} {'Before':>6} {'After':>6}  Type")
        print("-" * 50)
        for c in changes:
            btype = ""
            if c["before"] == 0 and c["after"] >= 1:
                btype = "forming"
            elif c["before"] >= 1 and c["after"] == 0:
                btype = "breaking"
            elif c["before"] >= 1 and c["after"] >= 1:
                btype = "order change"
            elif c["before"] == 0 and c["after"] == 0:
                btype = "dative"
            print(f"{c['pair']:<20} {c['change']:>12}  {btype}")
        print()

    print(format_changes(changes))


if __name__ == "__main__":
    main()
