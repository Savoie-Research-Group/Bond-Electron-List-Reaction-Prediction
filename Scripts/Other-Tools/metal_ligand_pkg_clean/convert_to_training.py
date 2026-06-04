#!/usr/bin/env python3
"""
convert_to_training.py — Convert classified reaction JSONL (from the batch
pipeline) into the prompt/response training format used by rxnclass and
multiclass models.

Usage:
    # Convert to rxnclass format
    python convert_to_training.py novel.jsonl -m rxnclass -o train_rxnclass.jsonl

    # Convert to multiclass format
    python convert_to_training.py novel.jsonl -m multiclass -o train_multiclass.jsonl

    # Both formats at once
    python convert_to_training.py novel.jsonl -m both \
        --out-rxnclass train_rxn.jsonl --out-multiclass train_mc.jsonl

Input format (from batch pipeline / filter_by_hash):
    {"reactant_bel": "...", "bond_changes_sigma": "...", "positive_classes": [...],
     "parent_path": "...", "direction": "...", "reaction_hash": "...", ...}

Output format (rxnclass):
    {"rxnclass_prompt": "You are a computational chemist. ...\nreactant_graph:\n@...",
     "response": "P|...",  "parent_path": "...", "direction": "...",
     "reaction_hash": "..."}

Output format (multiclass):
    {"multiclass_prompt": "You are a computational chemist. ...\nreactant_graph:\n@...",
     "response": "...",  "zip_path": "...", "direction": "...",
     "reaction_hash": "..."}
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

# ---------------------------------------------------------------------------
# Prompt preambles (must match the existing training data exactly)
# ---------------------------------------------------------------------------

_RXNCLASS_PREAMBLE = (
    "You are a computational chemist. Given the reaction class and reactant "
    "graph, predict reactive site pairs.\n"
    "Schema: ID-neighbors bond:1=default,^=dative,==dbl,#=trpl /e=valence(default 0).\n"
    "Geometry: Metal{trans-pairs}/geom or Metal[ligands]/geom. A~B=trans.\n"
    "Output: P|ID1-ID2:b>a;... or N|NONE. n=NaN. "
    "Only \u03c3-crossing:{n,0}\u2194{1,2,3}. Exclude n\u21940,\u22651\u2194\u22651.\n"
    "reactant_graph:\n"
)

_MULTICLASS_PREAMBLE = (
    "You are a computational chemist. Predict which atom pairs change bond "
    "order (\u03c3-crossing only).\n"
    "Schema: ID-neighbors bond:1=default,^=dative,==dbl,#=trpl /e=valence(default 0).\n"
    "Geometry: Metal{trans-pairs}/geom or Metal[ligands]/geom. A~B=trans.\n"
    "Output: ID1-ID2:b>a;... n=NaN. "
    "Only:{n,0}\u2194{1,2,3}. Exclude n\u21940,\u22651\u2194\u22651.\n"
    "reactant_graph:\n"
)


# ---------------------------------------------------------------------------
# BEL formatting
# ---------------------------------------------------------------------------

def _add_at_prefix(bel: str) -> str:
    """
    Add ``@`` prefix to the geometry header line if not already present.

    Input:   ``"Pd0[C2,C34]/ss\\nPd0/7-C2,C34"``
    Output:  ``"@Pd0[C2,C34]/ss\\nPd0/7-C2,C34"``
    """
    if not bel:
        return bel
    # Handle both real newlines and literal \n
    if "\n" in bel:
        header, rest = bel.split("\n", 1)
        if not header.startswith("@"):
            header = "@" + header
        return header + "\n" + rest
    elif "\\n" in bel:
        header, rest = bel.split("\\n", 1)
        if not header.startswith("@"):
            header = "@" + header
        return header + "\\n" + rest
    # No header separator — return as-is
    return bel


# ---------------------------------------------------------------------------
# Conversion
# ---------------------------------------------------------------------------

def to_rxnclass(rec: dict) -> dict | None:
    """
    Convert a pipeline record to rxnclass training format.

    - positive_classes non-empty → response = ``P|bond_changes_sigma``
    - positive_classes empty     → response = ``N|NONE``
    """
    bel = rec.get("reactant_bel", "")
    if not bel:
        return None

    bel_formatted = _add_at_prefix(bel)
    prompt = _RXNCLASS_PREAMBLE + bel_formatted

    pos = rec.get("positive_classes") or []
    bc = rec.get("bond_changes_sigma", "")
    if pos and bc:
        response = "P|" + bc
    else:
        response = "N|NONE"

    return {
        "rxnclass_prompt": prompt,
        "response": response,
        "parent_path": rec.get("parent_path", ""),
        "direction": rec.get("direction", ""),
        "source_tar": rec.get("source_tar", ""),
        "reaction_hash": rec.get("reaction_hash", ""),
    }


def _to_rxnclass_negative(rec: dict) -> dict | None:
    """
    Convert a pipeline record to a rxnclass **negative** training example.
    Response is always ``N|NONE``.
    """
    bel = rec.get("reactant_bel", "")
    if not bel:
        return None

    bel_formatted = _add_at_prefix(bel)
    prompt = _RXNCLASS_PREAMBLE + bel_formatted

    return {
        "rxnclass_prompt": prompt,
        "response": "N|NONE",
        "parent_path": rec.get("parent_path", ""),
        "direction": rec.get("direction", ""),
        "source_tar": rec.get("source_tar", ""),
        "reaction_hash": rec.get("reaction_hash", ""),
    }


def to_multiclass(rec: dict) -> dict | None:
    """
    Convert a pipeline record to multiclass training format.

    All reactions with σ bond changes are valid — response is the
    bond_changes_sigma string directly (no P|/N| prefix).
    """
    bel = rec.get("reactant_bel", "")
    bc = rec.get("bond_changes_sigma", "")
    if not bel or not bc:
        return None

    bel_formatted = _add_at_prefix(bel)
    prompt = _MULTICLASS_PREAMBLE + bel_formatted

    return {
        "multiclass_prompt": prompt,
        "response": bc,
        "zip_path": rec.get("parent_path", ""),
        "direction": rec.get("direction", ""),
        "source_tar": rec.get("source_tar", ""),
        "reaction_hash": rec.get("reaction_hash", ""),
    }


def convert_file(
    input_path: Path,
    mode: str,
    out_rxn: Path | None,
    out_mc: Path | None,
    negatives_path: Path | None = None,
) -> None:
    total = 0
    counts = {"rxnclass": 0, "rxnclass_neg": 0, "multiclass": 0, "skipped": 0}

    fh_rxn = out_rxn.open("w") if out_rxn else None
    fh_mc = out_mc.open("w") if out_mc else None

    try:
        # ---- Positives from input ----
        with input_path.open() as fin:
            for line in fin:
                line = line.strip()
                if not line:
                    continue
                total += 1
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    counts["skipped"] += 1
                    continue

                if mode in ("rxnclass", "both") and fh_rxn:
                    out_rec = to_rxnclass(rec)
                    if out_rec:
                        fh_rxn.write(json.dumps(out_rec, ensure_ascii=False) + "\n")
                        counts["rxnclass"] += 1

                if mode in ("multiclass", "both") and fh_mc:
                    out_rec = to_multiclass(rec)
                    if out_rec:
                        fh_mc.write(json.dumps(out_rec, ensure_ascii=False) + "\n")
                        counts["multiclass"] += 1

                if mode == "rxnclass" and not fh_rxn:
                    counts["skipped"] += 1
                elif mode == "multiclass" and not fh_mc:
                    counts["skipped"] += 1

        # ---- Negatives (rxnclass only) ----
        if negatives_path and fh_rxn:
            with negatives_path.open() as fneg:
                for line in fneg:
                    line = line.strip()
                    if not line:
                        continue
                    total += 1
                    try:
                        rec = json.loads(line)
                    except json.JSONDecodeError:
                        counts["skipped"] += 1
                        continue

                    out_rec = _to_rxnclass_negative(rec)
                    if out_rec:
                        fh_rxn.write(json.dumps(out_rec, ensure_ascii=False) + "\n")
                        counts["rxnclass_neg"] += 1

    finally:
        if fh_rxn:
            fh_rxn.close()
        if fh_mc:
            fh_mc.close()

    print(f"Done.  input={total}")
    if out_rxn:
        pos = counts['rxnclass']
        neg = counts['rxnclass_neg']
        print(f"  rxnclass:   {pos + neg} records ({pos} positive, {neg} negative) → {out_rxn}")
    if out_mc:
        print(f"  multiclass: {counts['multiclass']} records → {out_mc}")
    if counts["skipped"]:
        print(f"  skipped:    {counts['skipped']}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(
        description="Convert classified reaction JSONL into training format.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    ap.add_argument("input", type=Path, help="Input JSONL (from batch pipeline or filter).")
    ap.add_argument(
        "-m", "--mode", choices=["rxnclass", "multiclass", "both"], default="both",
        help="Output format.  Default: both",
    )
    ap.add_argument(
        "-o", "--output", type=Path, default=None,
        help="Output file (for single-mode: rxnclass or multiclass).  "
             "Ignored when --mode both.",
    )
    ap.add_argument(
        "--out-rxnclass", type=Path, default=None,
        help="Output file for rxnclass format (used with --mode both).",
    )
    ap.add_argument(
        "--out-multiclass", type=Path, default=None,
        help="Output file for multiclass format (used with --mode both).",
    )
    ap.add_argument(
        "--negatives", type=Path, default=None,
        help="JSONL file of negative examples for rxnclass mode.  "
             "These are reactions not classified as the target class "
             "(e.g., other classes or no class).  Each gets response=N|NONE.  "
             "Only used with --mode rxnclass or both.",
    )
    args = ap.parse_args()

    stem = args.input.stem

    if args.mode == "both":
        out_rxn = args.out_rxnclass or args.input.with_name(f"{stem}_rxnclass.jsonl")
        out_mc = args.out_multiclass or args.input.with_name(f"{stem}_multiclass.jsonl")
    elif args.mode == "rxnclass":
        out_rxn = args.output or args.input.with_name(f"{stem}_rxnclass.jsonl")
        out_mc = None
    else:
        out_rxn = None
        out_mc = args.output or args.input.with_name(f"{stem}_multiclass.jsonl")

    convert_file(args.input, args.mode, out_rxn, out_mc,
                 negatives_path=args.negatives)


if __name__ == "__main__":
    main()

