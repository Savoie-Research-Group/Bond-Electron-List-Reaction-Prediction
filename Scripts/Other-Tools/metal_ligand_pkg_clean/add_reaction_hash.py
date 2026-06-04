#!/usr/bin/env python3
"""
add_reaction_hash.py — Add a ``reaction_hash`` field to JSONL files.

Auto-detects format:

  Set A (results_merged.jsonl from batch pipeline):
    - Reactant BEL from ``reactant_bel`` key
    - Bond changes from ``bond_changes_sigma`` key

  Set B (existing rxnclass / multiclass dataset):
    - Reactant BEL extracted after ``reactant_graph:\\n`` in
      ``rxnclass_prompt`` or ``multiclass_prompt``
    - Bond changes from ``response`` key:
        "P|B5-C7:n>1;..."  → strip "P|"
        "N|NONE"            → empty (no reaction)
        "B5-C7:n>1;..."    → use as-is

Usage:
    # Hash a results_merged.jsonl (set A)
    python add_reaction_hash.py results_merged.jsonl -o results_hashed.jsonl

    # Hash an existing dataset (set B)
    python add_reaction_hash.py existing_data.jsonl -o existing_hashed.jsonl

    # In-place (overwrites)
    python add_reaction_hash.py data.jsonl --inplace

Lines that already have ``reaction_hash`` are passed through unchanged.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


# ---------------------------------------------------------------------------
# Extraction helpers
# ---------------------------------------------------------------------------

def _extract_set_a(rec: dict) -> tuple[str, str]:
    """Extract (reactant_bel, bond_changes_sigma) from a set-A record."""
    return rec.get("reactant_bel", ""), rec.get("bond_changes_sigma", "")


def _extract_bel_from_prompt(prompt: str) -> str:
    """Extract reactant BEL from a prompt string (after 'reactant_graph:\\n')."""
    marker = "reactant_graph:\n"
    idx = prompt.find(marker)
    if idx < 0:
        return ""
    return prompt[idx + len(marker):].strip()


def _extract_bc_from_response(response: str) -> str:
    """
    Extract bond changes from a response string.
      "P|B5-C7:n>1;..."  → "B5-C7:n>1;..."
      "N|NONE"            → ""
      "B5-C7:n>1;..."    → "B5-C7:n>1;..."
    """
    resp = response.strip()
    if not resp:
        return ""
    if resp.startswith("N|"):
        return ""
    if resp.startswith("P|"):
        return resp[2:]
    return resp


def _extract_set_b(rec: dict) -> tuple[str, str]:
    """Extract (reactant_bel, bond_changes) from a set-B record."""
    prompt = rec.get("rxnclass_prompt") or rec.get("multiclass_prompt") or ""
    bel = _extract_bel_from_prompt(prompt)
    bc = _extract_bc_from_response(rec.get("response", ""))
    return bel, bc


def _detect_and_extract(rec: dict) -> tuple[str, str]:
    """Auto-detect format and extract (reactant_bel, bond_changes_sigma)."""
    # Set A: has 'reactant_bel' key
    if "reactant_bel" in rec:
        return _extract_set_a(rec)
    # Set B: has a prompt key
    if "rxnclass_prompt" in rec or "multiclass_prompt" in rec:
        return _extract_set_b(rec)
    return "", ""


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def process(input_path: Path, output_path: Path) -> None:
    # Lazy import so the script fails fast on bad args before loading the package
    from bel_parser import reaction_hash_from_bel

    total = 0
    hashed = 0
    skipped = 0
    errors = 0

    with input_path.open() as fin, output_path.open("w") as fout:
        for lineno, line in enumerate(fin, 1):
            line = line.strip()
            if not line:
                continue
            total += 1
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                print(f"  [warn] line {lineno}: invalid JSON, copying as-is", file=sys.stderr)
                fout.write(line + "\n")
                errors += 1
                continue

            # Skip if already hashed
            if "reaction_hash" in rec:
                fout.write(json.dumps(rec) + "\n")
                skipped += 1
                continue

            bel, bc = _detect_and_extract(rec)
            if not bel:
                print(f"  [warn] line {lineno}: could not extract reactant BEL, copying as-is",
                      file=sys.stderr)
                fout.write(json.dumps(rec) + "\n")
                errors += 1
                continue

            try:
                rec["reaction_hash"] = reaction_hash_from_bel(bel, bc)
                hashed += 1
            except Exception as exc:
                print(f"  [warn] line {lineno}: hash failed ({exc}), copying as-is",
                      file=sys.stderr)
                errors += 1

            fout.write(json.dumps(rec) + "\n")

    print(f"Done.  total={total}  hashed={hashed}  already_had_hash={skipped}  errors={errors}")


def main():
    ap = argparse.ArgumentParser(
        description="Add reaction_hash to JSONL files (auto-detects set A vs set B format).",
    )
    ap.add_argument("input", type=Path, help="Input JSONL file.")
    ap.add_argument("-o", "--output", type=Path, default=None,
                    help="Output JSONL file.  Default: <input>_hashed.jsonl")
    ap.add_argument("--inplace", action="store_true",
                    help="Overwrite the input file in place.")
    ap.add_argument("--pkg-dir", type=Path, default=None,
                    help="Package directory (for imports).  Default: same as this script.")
    args = ap.parse_args()

    pkg_dir = (args.pkg_dir or Path(__file__).resolve().parent).resolve()
    if str(pkg_dir) not in sys.path:
        sys.path.insert(0, str(pkg_dir))

    if args.inplace:
        import tempfile
        tmp = Path(tempfile.mktemp(suffix=".jsonl", dir=args.input.parent))
        process(args.input, tmp)
        tmp.replace(args.input)
        print(f"Wrote {args.input}")
    else:
        out = args.output or args.input.with_name(args.input.stem + "_hashed.jsonl")
        process(args.input, out)
        print(f"Wrote {out}")


if __name__ == "__main__":
    main()

