#!/usr/bin/env python3
# tm_oxidation_state_matrix.py
# Usage examples:
#   python tm_oxidation_state_matrix.py /path/to/dir1 /path/to/dir2 -o tm_os_matrix.csv
#   python tm_oxidation_state_matrix.py --from-file folders.txt -o tm_os_matrix.csv
#
# folders.txt contains one folder path per line.

import argparse, json, sys
from pathlib import Path
from collections import defaultdict, Counter
import csv

# ---- 1) Valence electrons per neutral element (provided) ----
el_valence = {
    'h':1, 'he':2,
    'li':1, 'be':2, 'b':3,  'c':4,  'n':5,  'o':6,  'f':7, 'ne':8,
    'na':1, 'mg':2, 'al':3, 'si':4, 'p':5,  's':6, 'cl':7, 'ar':8,
    'k':1, 'ca':2, 'sc':3, 'ti':4, 'v':5, 'cr':6, 'mn':7, 'fe':8, 'co':9, 'ni':10, 'cu':11, 'zn':12,
    'ga':3, 'ge':4, 'as':5, 'se':6, 'br':7, 'kr':8,
    'rb':1, 'sr':2, 'y':3, 'zr':4, 'nb':5, 'mo':6, 'tc':7, 'ru':8, 'rh':9, 'pd':10, 'ag':11, 'cd':12,
    'in':3, 'sn':4, 'sb':5, 'te':6, 'i':7, 'xe':8,
    'cs':1, 'ba':2, 'la':3, 'hf':4, 'ta':5, 'w':6, 're':7, 'os':8, 'ir':9, 'pt':10, 'au':11, 'hg':12,
    'tl':3, 'pb':4, 'bi':5, 'po':6, 'at':7, 'rn':8
}

# ---- 2) "Transition metal region" set (d-block 3d/4d/5d; include Zn/Cd/Hg) ----
TM_SET = {
    # 3d
    'sc','ti','v','cr','mn','fe','co','ni','cu','zn',
    # 4d
    'y','zr','nb','mo','tc','ru','rh','pd','ag','cd',
    # 5d
    'hf','ta','w','re','os','ir','pt','au','hg'
}
# If you want to add La, etc., put them into TM_SET.

def proper_symbol(sym_lower: str) -> str:
    """Return element symbol in Proper case (e.g., 'pd' -> 'Pd')."""
    if not sym_lower:
        return sym_lower
    return sym_lower[0].upper() + sym_lower[1:].lower()

def read_dirs_from_file(file_path: Path):
    with file_path.open('r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if line and not line.startswith('#'):
                yield Path(line)

def extract_atoms_from_clean_json(clean_path: Path):
    """Return list of (el, e) tuples for reactant+product atoms, or [] if missing/bad."""
    try:
        with clean_path.open('r', encoding='utf-8') as f:
            data = json.load(f)
    except Exception as exc:
        print(f"[warn] Failed to read JSON: {clean_path} ({exc})", file=sys.stderr)
        return []

    atoms = []
    try:
        react = data["input_graphs"]["reactant"]["atoms"]
        prod  = data["input_graphs"]["product"]["atoms"]
        for a in react + prod:
            el = str(a.get("el","")).strip().lower()
            e  = a.get("e", None)
            if el and e is not None:
                atoms.append((el, e))
    except Exception as exc:
        # Some older schemas might differ; try top-level fallback if needed
        print(f"[warn] Unexpected schema in {clean_path} ({exc})", file=sys.stderr)
        return []
    return atoms

def main():
    ap = argparse.ArgumentParser(description="Build Transition Metal × Oxidation-State count matrix from deterministic_forward.clean.json files.")
    ap.add_argument("folders", nargs="*", type=Path, help="Folders containing deterministic_forward.clean.json")
    ap.add_argument("--from-file", type=Path, help="Text file listing folders (one per line).")
    ap.add_argument("-o", "--out", type=Path, default=Path("tm_oxidation_state_matrix.csv"), help="Output CSV path.")
    ap.add_argument("--json-name", default="deterministic_forward.clean.json", help="Filename to read inside each folder.")
    ap.add_argument("--skip-missing", action="store_true", help="Skip folders missing the JSON file (default warns).")
    args = ap.parse_args()

    # Build list of directories to process
    dirs = []
    if args.from_file:
        dirs.extend(list(read_dirs_from_file(args.from_file)))
    if args.folders:
        dirs.extend(args.folders)
    if not dirs:
        print("No input folders provided. Use positional folder paths or --from-file.", file=sys.stderr)
        sys.exit(2)

    # Aggregation: counts[MetalSymbol][OS] = count
    counts = defaultdict(Counter)
    missing_json = 0
    processed = 0
    seen_os_values = set()

    for d in dirs:
        if not d.exists() or not d.is_dir():
            print(f"[warn] Not a directory or missing: {d}", file=sys.stderr)
            continue
        fjson = d / args.json_name
        if not fjson.exists():
            msg = f"[warn] Missing {args.json_name} in {d}"
            if args.skip_missing:
                pass
            print(msg, file=sys.stderr)
            missing_json += 1
            continue

        atoms = extract_atoms_from_clean_json(fjson)
        if not atoms:
            continue

        for el_lower, e_val in atoms:
            if el_lower not in TM_SET:
                continue
            if el_lower not in el_valence:
                print(f"[warn] el_valence missing group valence for element: {el_lower} in {fjson}", file=sys.stderr)
                continue
            try:
                # e may be float; OS expected integer. Round sensibly.
                e_int = int(round(float(e_val)))
            except Exception:
                print(f"[warn] Bad 'e' value for {el_lower} in {fjson}: {e_val}", file=sys.stderr)
                continue
            os_val = el_valence[el_lower] - e_int  # per your definition
            counts[proper_symbol(el_lower)][os_val] += 1
            seen_os_values.add(os_val)

        processed += 1

    if not counts:
        print("No data collected. Check inputs.", file=sys.stderr)
        sys.exit(1)

    # Prepare CSV columns
    os_cols = sorted(seen_os_values)  # integers ascending
    metals_sorted = sorted(counts.keys(), key=lambda m: m)  # alphabetical; customize if you want 3d→5d order

    # Write CSV
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open('w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        header = ["Metal"] + [str(k) for k in os_cols] + ["Total"]
        writer.writerow(header)
        for metal in metals_sorted:
            row_counts = [counts[metal].get(k, 0) for k in os_cols]
            writer.writerow([metal] + row_counts + [sum(row_counts)])
        # Optional: write a bottom “AllMetals” total row
        total_by_os = [sum(counts[metal].get(k, 0) for metal in metals_sorted) for k in os_cols]
        writer.writerow(["AllMetals"] + total_by_os + [sum(total_by_os)])

    print(f"✓ Wrote matrix: {args.out.resolve()}")
    print(f"Processed folders: {processed} | Missing JSON: {missing_json}")
    print(f"Metals found: {len(metals_sorted)} | OS bins: {len(os_cols)} (min={min(os_cols)}, max={max(os_cols)})")

if __name__ == "__main__":
    main()

