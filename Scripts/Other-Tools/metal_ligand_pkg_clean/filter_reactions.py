#!/usr/bin/env python3
"""
filter_reactions.py — Apply quality filters to classified reaction JSONL.

Sits between filter_by_hash.py and split_by_class.py in the pipeline.

Usage:
    # Remove reactions with >4 reactive pairs
    python filter_reactions.py novel.jsonl --max-pairs 4

    # Remove reactions with null irc_barrier
    python filter_reactions.py novel.jsonl --require-irc-barrier

    # Both filters
    python filter_reactions.py novel.jsonl --max-pairs 4 --require-irc-barrier

    # Custom output
    python filter_reactions.py novel.jsonl --max-pairs 4 -o novel_filtered.jsonl

Workflow:
    filter_by_hash.py → filter_reactions.py → split_by_class.py → convert_to_training.py
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def count_pairs(bond_changes_sigma: str) -> int:
    """Count the number of reactive pairs (semicolon-separated entries)."""
    if not bond_changes_sigma:
        return 0
    return len(bond_changes_sigma.split(";"))


def apply_filters(
    input_path: Path,
    output_path: Path,
    max_pairs: int | None = None,
    require_irc_barrier: bool = False,
) -> None:
    total = 0
    kept = 0
    reasons: dict[str, int] = {
        "max_pairs": 0,
        "null_irc_barrier": 0,
        "parse_error": 0,
    }

    with input_path.open() as fin, output_path.open("w") as fout:
        for line in fin:
            line = line.strip()
            if not line:
                continue
            total += 1

            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                reasons["parse_error"] += 1
                continue

            # --- Filter: max reactive pairs ---
            if max_pairs is not None:
                bc = rec.get("bond_changes_sigma", "")
                if count_pairs(bc) > max_pairs:
                    reasons["max_pairs"] += 1
                    continue

            # --- Filter: require irc_barrier ---
            if require_irc_barrier:
                irc = rec.get("irc_barrier")
                if irc is None:
                    reasons["null_irc_barrier"] += 1
                    continue

            fout.write(line + "\n")
            kept += 1

    removed = total - kept
    print(f"Done.  input={total}  kept={kept}  removed={removed}")
    if removed:
        for reason, count in reasons.items():
            if count:
                print(f"  removed by {reason}: {count}")
    print(f"  Output: {output_path}")


def main():
    ap = argparse.ArgumentParser(
        description="Apply quality filters to classified reaction JSONL.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    ap.add_argument("input", type=Path, help="Input JSONL.")
    ap.add_argument(
        "-o", "--output", type=Path, default=None,
        help="Output JSONL.  Default: <input>_filtered.jsonl",
    )
    ap.add_argument(
        "--max-pairs", type=int, default=None,
        help="Remove reactions with more than N reactive pairs in bond_changes_sigma.",
    )
    ap.add_argument(
        "--require-irc-barrier", action="store_true",
        help="Remove reactions where irc_barrier is null.",
    )
    args = ap.parse_args()

    if args.max_pairs is None and not args.require_irc_barrier:
        ap.error("No filters specified.  Use --max-pairs and/or --require-irc-barrier.")

    output = args.output or args.input.with_name(f"{args.input.stem}_filtered.jsonl")
    apply_filters(args.input, output, args.max_pairs, args.require_irc_barrier)


if __name__ == "__main__":
    main()

