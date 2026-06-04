#!/usr/bin/env python3
"""
split_by_class.py — Split a JSONL file into class-specific positives and
balanced negatives for rxnclass training.

Usage:
    # Split for TM training (1:1 balanced)
    python split_by_class.py novel.jsonl --class TM

    # 2:1 negative:positive ratio
    python split_by_class.py novel.jsonl --class TM --ratio 2

    # Reproducible sampling
    python split_by_class.py novel.jsonl --class TM --seed 42

    # Custom output names
    python split_by_class.py novel.jsonl --class TM \
        --out-pos TM_pos.jsonl --out-neg TM_neg.jsonl

This reads the full JSONL (e.g. from filter_by_hash.py), splits it into:
  - Positives: records where ``positive_classes`` contains the target class
  - Negatives: records where ``positive_classes`` does NOT contain the target
    class (other classes or no class), randomly sampled to match the positive
    count (or at the specified ratio).

Then feed both into convert_to_training.py:
    python convert_to_training.py TM_positives.jsonl -m rxnclass \
        --negatives TM_negatives.jsonl -o train_TM.jsonl
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path


def split_and_sample(
    input_path: Path,
    target_class: str,
    out_pos: Path,
    out_neg: Path,
    ratio: float = 1.0,
    seed: int | None = None,
) -> None:
    positives: list[str] = []
    negatives: list[str] = []

    with input_path.open() as fin:
        for line in fin:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue

            pos_classes = set(rec.get("positive_classes") or [])
            if target_class in pos_classes:
                positives.append(line)
            else:
                negatives.append(line)

    n_pos = len(positives)
    n_neg_available = len(negatives)
    n_neg_wanted = min(int(n_pos * ratio), n_neg_available)

    print(f"Class: {target_class}")
    print(f"  Positives:           {n_pos}")
    print(f"  Negatives available: {n_neg_available}")
    print(f"  Negatives sampled:   {n_neg_wanted}  (ratio={ratio})")

    if n_neg_wanted < int(n_pos * ratio):
        print(f"  [warn] Not enough negatives for {ratio}:1 ratio, "
              f"using all {n_neg_available}", file=sys.stderr)

    if seed is not None:
        random.seed(seed)
    sampled_neg = random.sample(negatives, n_neg_wanted)

    with out_pos.open("w") as fout:
        for line in positives:
            fout.write(line + "\n")

    with out_neg.open("w") as fout:
        for line in sampled_neg:
            fout.write(line + "\n")

    print(f"  Output positives: {out_pos}")
    print(f"  Output negatives: {out_neg}")


def main():
    ap = argparse.ArgumentParser(
        description="Split JSONL by class and sample balanced negatives.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    ap.add_argument("input", type=Path, help="Input JSONL (full set, all classes).")
    ap.add_argument(
        "--class", dest="target_class", required=True,
        help="Target reaction class (e.g. TM, BXA, RE, OA, MI, CH, MET, BXE).",
    )
    ap.add_argument(
        "--ratio", type=float, default=1.0,
        help="Negative:positive ratio.  Default: 1.0 (balanced 1:1).",
    )
    ap.add_argument(
        "--seed", type=int, default=None,
        help="Random seed for reproducible sampling.",
    )
    ap.add_argument(
        "--out-pos", type=Path, default=None,
        help="Output positives JSONL.  Default: <input>_<CLASS>_pos.jsonl",
    )
    ap.add_argument(
        "--out-neg", type=Path, default=None,
        help="Output negatives JSONL.  Default: <input>_<CLASS>_neg.jsonl",
    )
    args = ap.parse_args()

    stem = args.input.stem
    cls = args.target_class
    out_pos = args.out_pos or args.input.with_name(f"{stem}_{cls}_pos.jsonl")
    out_neg = args.out_neg or args.input.with_name(f"{stem}_{cls}_neg.jsonl")

    split_and_sample(args.input, cls, out_pos, out_neg, args.ratio, args.seed)


if __name__ == "__main__":
    main()

