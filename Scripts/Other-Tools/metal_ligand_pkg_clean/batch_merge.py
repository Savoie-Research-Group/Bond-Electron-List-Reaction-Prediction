#!/usr/bin/env python3
"""
batch_merge.py — Merge per-chunk JSONL results into a single deduplicated output.

Usage:
    python batch_merge.py /path/to/results_dir -o results_merged.jsonl -d duplicates_merged.jsonl

    # Or merge specific files
    python batch_merge.py results_0000.jsonl results_0001.jsonl -o merged.jsonl

    # Merge into an existing registry (append, skip known hashes)
    python batch_merge.py /path/to/results_dir -o existing_results.jsonl --append

Reads all results_*.jsonl and dupes_*.jsonl from the given directory (or
explicit file list), deduplicates by hash, and writes a single merged output.
Cross-chunk duplicates go to the duplicates file.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List


def collect_jsonl_files(paths: List[Path], prefix: str = "results_") -> List[Path]:
    """Gather all matching JSONL files from paths (files or directories)."""
    files: List[Path] = []
    for p in paths:
        if p.is_file() and p.suffix == ".jsonl":
            files.append(p)
        elif p.is_dir():
            files.extend(sorted(p.glob(f"{prefix}*.jsonl")))
    return files


def merge(
    input_paths: List[Path],
    output_path: Path,
    dupes_path: Path,
    append: bool = False,
) -> None:
    # ---- Load existing hashes if appending ----
    seen: Dict[str, str] = {}
    if append and output_path.exists():
        with output_path.open() as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                    h = rec.get("hash")
                    if h:
                        seen[h] = rec.get("source_tar", "")
                except json.JSONDecodeError:
                    continue
        print(f"Loaded {len(seen)} existing hashes from {output_path}")

    # ---- Collect result files ----
    result_files = collect_jsonl_files(input_paths, prefix="results_")
    dupes_files  = collect_jsonl_files(input_paths, prefix="dupes_")
    print(f"Found {len(result_files)} result files, {len(dupes_files)} dupes files.")

    # ---- Merge results with dedup ----
    new_count = 0
    dup_count = 0
    class_counts: Dict[str, int] = {}

    mode = "a" if append else "w"
    with output_path.open(mode) as out_fh, dupes_path.open(mode) as dup_fh:

        # First pass: copy existing per-chunk dupes straight through
        for df in dupes_files:
            with df.open() as fh:
                for line in fh:
                    line = line.strip()
                    if line:
                        dup_fh.write(line + "\n")

        # Second pass: merge results, dedup by hash
        for rf in result_files:
            with rf.open() as fh:
                for line in fh:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        rec = json.loads(line)
                    except json.JSONDecodeError:
                        continue

                    h = rec.get("hash")
                    if not h:
                        continue

                    if h in seen:
                        # Cross-chunk duplicate
                        dup_rec = {
                            "hash": h,
                            "skipped_tar": rec.get("source_tar"),
                            "skipped_idx": rec.get("idx"),
                            "original_tar": seen[h],
                        }
                        dup_fh.write(json.dumps(dup_rec) + "\n")
                        dup_count += 1
                        continue

                    seen[h] = rec.get("source_tar", "")
                    out_fh.write(json.dumps(rec) + "\n")
                    new_count += 1

                    # Track class counts
                    pos = rec.get("positive_classes", [])
                    if pos:
                        for cname in pos:
                            class_counts[cname] = class_counts.get(cname, 0) + 1
                    else:
                        class_counts["no_class"] = class_counts.get("no_class", 0) + 1

    print(f"\nMerge complete.")
    print(f"  Unique reactions:       {new_count}")
    print(f"  Cross-chunk duplicates: {dup_count}")
    print(f"  Total in registry:      {len(seen)}")
    print(f"  Output: {output_path}")
    print(f"  Dupes:  {dupes_path}")

    # ---- Classification summary ----
    if class_counts:
        total = sum(class_counts.values())
        print(f"\nClassification counts ({total} total):")
        for cname in sorted(class_counts, key=lambda k: (k == "no_class", k)):
            count = class_counts[cname]
            pct = 100.0 * count / total if total else 0
            print(f"  {cname:>12s} = {count:>6d}  ({pct:5.1f}%)")


def main():
    ap = argparse.ArgumentParser(
        description="Merge per-chunk JSONL results with cross-chunk deduplication.",
    )
    ap.add_argument(
        "inputs", nargs="+", type=Path,
        help="Result JSONL files or directories containing results_*.jsonl files.",
    )
    ap.add_argument(
        "-o", "--output", type=Path, default=Path("results_merged.jsonl"),
        help="Merged output JSONL.  Default: results_merged.jsonl",
    )
    ap.add_argument(
        "-d", "--duplicates", type=Path, default=Path("duplicates_merged.jsonl"),
        help="Merged duplicates log.  Default: duplicates_merged.jsonl",
    )
    ap.add_argument(
        "--append", action="store_true",
        help="Append to existing output (skip known hashes).  "
             "Use this for incremental rounds.",
    )
    args = ap.parse_args()
    merge(args.inputs, args.output, args.duplicates, args.append)


if __name__ == "__main__":
    main()

