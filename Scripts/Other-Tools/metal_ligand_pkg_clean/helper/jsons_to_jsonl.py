#!/usr/bin/env python3
import sys, json, argparse
from pathlib import Path
from typing import Iterable, List

def iter_json_files(inputs: List[str], patterns: List[str], recursive: bool) -> Iterable[Path]:
    for item in inputs:
        p = Path(item)
        if p.is_file():
            yield p
        elif p.is_dir():
            for patt in patterns:
                globber = p.rglob(patt) if recursive else p.glob(patt)
                for fp in globber:
                    if fp.is_file():
                        yield fp
        else:
            print(f"[warn] Not found or not a file/dir: {item}", file=sys.stderr)

def main():
    ap = argparse.ArgumentParser(description="Convert rxnclass_Failed JSON files to JSONL (one object per line).")
    ap.add_argument("inputs", nargs="+", help="Files or directories to read")
    ap.add_argument("-o", "--output", default="-", help="Output path (default: stdout)")
    ap.add_argument("-p", "--pattern", action="append",
                    default=None,
                    help="Glob pattern for JSONs inside dirs (can be repeated)")
    ap.add_argument("-r", "--recursive", action="store_true", help="Recurse into subdirectories")
    ap.add_argument("--annotate-path", action="store_true", help="Add 'source_path' field to each JSON object")
    ap.add_argument("--strict", action="store_true",
                    help="Error on bad JSON (default: skip with warning)")
    args = ap.parse_args()

    out = sys.stdout if args.output == "-" else open(args.output, "w", encoding="utf-8")
    wrote = 0

    patterns = args.pattern if args.pattern is not None else ["OA_Failed-*.clean.json"]

    try:
        for jf in iter_json_files(args.inputs, patterns, args.recursive):
            try:
                with open(jf, "r", encoding="utf-8") as fh:
                    obj = json.load(fh)
                # handle either a single dict or a list of dicts
                rows = obj if isinstance(obj, list) else [obj]
                for row in rows:
                    if not isinstance(row, dict):
                        print(f"[warn] Skipping non-object in {jf}", file=sys.stderr)
                        continue
                    if args.annotate_path and "source_path" not in row:
                        row["source_path"] = str(jf.resolve())
                    out.write(json.dumps(row, ensure_ascii=False) + "\n")
                    wrote += 1
            except Exception as e:
                if args.strict:
                    raise
                print(f"[warn] Failed {jf}: {e}", file=sys.stderr)
    finally:
        if out is not sys.stdout:
            out.close()

    print(f"[info] Wrote {wrote} JSONL rows", file=sys.stderr)

if __name__ == "__main__":
    main()

