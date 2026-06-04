#!/usr/bin/env python3
import argparse
import json
import hashlib
from pathlib import Path
from typing import Dict, Any, Optional, List

def get_reaction_name(rec: Dict[str, Any]) -> Optional[str]:
    """
    Derive a reaction_name from the zip_path by stripping charge/mult suffix.

    Example:
        zip_path = ".../18_1_2.zip"          -> reaction_name = ".../18"
        zip_path = ".../18_1_2-crashed.zip" -> reaction_name = ".../18"

    If parsing fails or yields an empty base, fall back to using the full stem.
    """
    zp = rec.get("zip_path")
    if not zp:
        return None

    p = Path(zp)
    stem = p.stem  # e.g. "18_1_2" or "18_1_2-crashed" or maybe something odd

    # Drop "-crashed" or other suffix after '-'
    core = stem.split("-")[0]

    # Take the part before the first underscore as the reaction ID
    parts = core.split("_")
    base = parts[0] if parts else core

    # Guard against empty base
    if not base:
        # Fallback: use the whole stem; if that's empty, use the filename
        base = stem or p.name

    # We don't need an actual filesystem path here, just a stable group key
    return f"{p.parent.as_posix()}/{base}"


def shard_index(key: str, num_shards: int) -> int:
    """
    Deterministic shard index from a string key, using md5 hash.

    We only use the first 8 hex chars (32 bits) to get an int and mod by num_shards.
    """
    h = hashlib.md5(key.encode("utf-8")).hexdigest()
    h_int = int(h[:8], 16)
    return h_int % num_shards


def shard_jsonl(
    in_path: Path,
    outdir: Path,
    num_shards: int,
) -> None:
    outdir.mkdir(parents=True, exist_ok=True)

    # Open shard files
    shard_files: List[Any] = []
    for i in range(num_shards):
        shard_path = outdir / f"{in_path.stem}_shard_{i:02d}.jsonl"
        shard_files.append(shard_path.open("w"))

    total_lines = 0
    total_records = 0
    total_with_zip = 0
    unique_reaction_names = set()
    shard_counts = [0] * num_shards

    try:
        with in_path.open("r") as fin:
            for idx, line in enumerate(fin):
                total_lines += 1
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except Exception:
                    # malformed JSON; skip
                    continue

                total_records += 1
                rn = get_reaction_name(rec)
                if rn is not None:
                    total_with_zip += 1
                    unique_reaction_names.add(rn)
                    key = rn
                else:
                    # No zip_path: treat each such record as its own group
                    key = f"__ungrouped__{idx}"

                sid = shard_index(key, num_shards)
                shard_files[sid].write(line + "\n")
                shard_counts[sid] += 1
    finally:
        for f in shard_files:
            f.close()

    # Summary
    print(f"[info] Input file: {in_path}")
    print(f"[info] Total lines read:        {total_lines}")
    print(f"[info] Total JSON records:      {total_records}")
    print(f"[info] Records with zip_path:   {total_with_zip}")
    print(f"[info] Unique reaction_name(s): {len(unique_reaction_names)}")
    print(f"[info] Shards written to:       {outdir}")
    for i, c in enumerate(shard_counts):
        print(f"  shard_{i:02d}: {c} records")


def main():
    ap = argparse.ArgumentParser(
        description=(
            "Shard a large JSONL file into smaller JSONLs by reaction_name, "
            "so that all net-charge variants of the same reaction end up in the same shard."
        )
    )
    ap.add_argument("jsonl", type=Path, help="Input .jsonl file")
    ap.add_argument(
        "--num-shards",
        type=int,
        default=10,
        help="Number of shard files to create (default: 10).",
    )
    ap.add_argument(
        "--outdir",
        type=Path,
        default=None,
        help=(
            "Output directory for shard files. "
            "If not given, uses <input_dir>/<input_stem>_shards/."
        ),
    )
    args = ap.parse_args()

    in_path: Path = args.jsonl
    if args.outdir is None:
        outdir = in_path.parent / f"{in_path.stem}_shards"
    else:
        outdir = args.outdir

    shard_jsonl(in_path, outdir, args.num_shards)


if __name__ == "__main__":
    main()

