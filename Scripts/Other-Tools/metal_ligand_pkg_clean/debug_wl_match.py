#!/usr/bin/env python3
"""Quick diagnostic: why are WL hashes not matching between pipeline and exclude?"""
import json, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from wl_hash import wl_hash_from_bel

# ---------- Check 1: exclude file self-consistency ----------
# Take first few records from exclude, recompute WL from their BEL, compare
print("=" * 60)
print("CHECK 1: Exclude file — stored vs recomputed WL hashes")
print("=" * 60)

exclude_path = sys.argv[1] if len(sys.argv) > 1 else None
input_path = sys.argv[2] if len(sys.argv) > 2 else None

if exclude_path:
    match = 0
    mismatch = 0
    with open(exclude_path) as f:
        for i, line in enumerate(f):
            if i >= 20:
                break
            rec = json.loads(line)
            r_graph = rec.get("reactant_graph", "")
            p_graph = rec.get("product_graph", "")
            stored_r = rec.get("reactant_wl_hash", "")
            stored_p = rec.get("product_wl_hash", "")
            if not r_graph or not stored_r:
                continue
            computed_r = wl_hash_from_bel(r_graph)
            computed_p = wl_hash_from_bel(p_graph)
            r_ok = "OK" if computed_r == stored_r else "MISMATCH"
            p_ok = "OK" if computed_p == stored_p else "MISMATCH"
            if r_ok == "OK" and p_ok == "OK":
                match += 1
            else:
                mismatch += 1
            if i < 5 or r_ok != "OK" or p_ok != "OK":
                print(f"\n  Record {i}:")
                print(f"    reactant stored={stored_r}  computed={computed_r}  {r_ok}")
                print(f"    product  stored={stored_p}  computed={computed_p}  {p_ok}")
    print(f"\n  Summary (first 20): {match} match, {mismatch} mismatch")

# ---------- Check 2: input file — show what BEL fields exist ----------
print("\n" + "=" * 60)
print("CHECK 2: Input file — BEL fields and sample WL hashes")
print("=" * 60)

if input_path:
    with open(input_path) as f:
        for i, line in enumerate(f):
            if i >= 5:
                break
            rec = json.loads(line)
            r_bel = rec.get("reactant_bel", "")
            r_graph = rec.get("reactant_graph", "")
            p_bel = rec.get("product_bel", "")
            p_graph = rec.get("product_graph", "")

            # Show which fields exist
            bel_src = r_bel if r_bel else r_graph
            bel_field = "reactant_bel" if r_bel else ("reactant_graph" if r_graph else "NONE")

            print(f"\n  Record {i} (field: {bel_field}):")
            # Show first 80 chars of BEL
            bel_preview = bel_src.replace('\n', '\\n')[:100]
            print(f"    BEL: {bel_preview}...")

            if bel_src:
                p_src = p_bel if p_bel else p_graph
                r_wl = wl_hash_from_bel(bel_src)
                p_wl = wl_hash_from_bel(p_src) if p_src else "N/A"
                print(f"    reactant_wl={r_wl}  product_wl={p_wl}")

# ---------- Check 3: cross-check overlap ----------
print("\n" + "=" * 60)
print("CHECK 3: Cross-check — any overlap at all?")
print("=" * 60)

if exclude_path and input_path:
    # Load all exclude WL pairs (from stored hashes)
    exclude_pairs = set()
    with open(exclude_path) as f:
        for line in f:
            rec = json.loads(line)
            rh = rec.get("reactant_wl_hash")
            ph = rec.get("product_wl_hash")
            if rh and ph:
                exclude_pairs.add((rh, ph))

    # Load all exclude reactant hashes individually
    exclude_r = set()
    with open(exclude_path) as f:
        for line in f:
            rec = json.loads(line)
            rh = rec.get("reactant_wl_hash")
            if rh:
                exclude_r.add(rh)

    # Compute input WL hashes and check
    pair_hits = 0
    reactant_only_hits = 0
    checked = 0
    with open(input_path) as f:
        for line in f:
            if checked >= 50000:
                break
            rec = json.loads(line)
            r_bel = rec.get("reactant_bel") or rec.get("reactant_graph", "")
            p_bel = rec.get("product_bel") or rec.get("product_graph", "")
            if not r_bel or not p_bel:
                continue
            checked += 1
            try:
                r_wl = wl_hash_from_bel(r_bel)
                p_wl = wl_hash_from_bel(p_bel)
            except Exception:
                continue

            if (r_wl, p_wl) in exclude_pairs:
                pair_hits += 1
            if r_wl in exclude_r:
                reactant_only_hits += 1

    print(f"  Checked first {checked} input records against {len(exclude_pairs)} exclude pairs")
    print(f"  Full pair (R+P) matches:   {pair_hits}")
    print(f"  Reactant-only matches:     {reactant_only_hits}")
    if pair_hits == 0 and reactant_only_hits == 0:
        print("\n  >>> No overlap at all — likely a BEL correction mismatch.")
        print("  >>> The pipeline's reactant_bel has been through correct_bel(),")
        print("  >>> but the exclude file's WL hashes were computed from raw BEL.")
else:
    print("  (Provide both exclude and input paths to run this check)")
    print(f"  Usage: python {sys.argv[0]} <exclude.jsonl> <input.jsonl>")

