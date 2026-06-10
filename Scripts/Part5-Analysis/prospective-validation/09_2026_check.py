#!/usr/bin/env python3
"""
2026 Near-Miss Analysis
========================
For 2026 molecules NOT in the KG, how close are they to what the KG contains?

Three analyses:
  1. Isomer matching:  same formula, different WL hash
  2. Network connectivity: matched 2026 molecules connected via TRANSFORMS_TO
  3. Element-count distance: nearest KG molecule by atom-count difference

Usage:
  python 09_2026_check.py <2026_molecules.jsonl> [output_prefix]
"""

import json
import sys
import os
import re
import csv
from collections import Counter, defaultdict
from neo4j import GraphDatabase

# ============================================================================
# Configuration
# ============================================================================

URI = os.environ.get("NEO4J_URI", "bolt://localhost:7687")
USER = os.environ.get("NEO4J_USER", "neo4j")
PASS = os.environ.get("NEO4J_PASS", "your_password")
BATCH_SIZE = 2000

ATOM_RE = re.compile(r'([A-Z][a-z]?\d+)')
ELEM_RE = re.compile(r'^([A-Z][a-z]?)')
FORMULA_RE = re.compile(r'([A-Z][a-z]?)(\d*)')


# ============================================================================
# Utilities
# ============================================================================

def formula_from_bel(bel: str) -> str:
    """Compute Hill-system formula from a BEL string."""
    atoms = set(ATOM_RE.findall(bel))
    counts = {}
    for label in atoms:
        m = ELEM_RE.match(label)
        if m:
            elem = m.group(1)
            counts[elem] = counts.get(elem, 0) + 1
    parts = []
    for elem in ['C', 'H']:
        if elem in counts:
            parts.append(f"{elem}{counts[elem]}" if counts[elem] > 1 else elem)
            del counts[elem]
    for elem in sorted(counts):
        parts.append(f"{elem}{counts[elem]}" if counts[elem] > 1 else elem)
    return "".join(parts)


def parse_formula(formula: str) -> dict:
    """Parse formula string to element counts: 'C24H26PdS' -> {'C':24,'H':26,'Pd':1,'S':1}"""
    counts = {}
    for match in FORMULA_RE.finditer(formula):
        elem = match.group(1)
        num = match.group(2)
        if elem:
            counts[elem] = int(num) if num else 1
    return counts


def element_distance(formula1: dict, formula2: dict) -> int:
    """Sum of absolute differences in element counts between two formulas."""
    all_elems = set(formula1.keys()) | set(formula2.keys())
    return sum(abs(formula1.get(e, 0) - formula2.get(e, 0)) for e in all_elems)


def heavy_atom_count_from_formula(parsed: dict) -> int:
    """Count non-hydrogen atoms from parsed formula."""
    return sum(v for k, v in parsed.items() if k != 'H')


def extract_doi_from_path(xyz_path: str) -> str:
    """Extract DOI from xyz_path."""
    m = re.search(r'(10\.\d{4,}/[^/]+)', xyz_path)
    return m.group(1) if m else ""


# ============================================================================
# Main
# ============================================================================

def main():
    if len(sys.argv) < 2:
        print(f"Usage: {sys.argv[0]} <2026_molecules.jsonl> [output_prefix]")
        sys.exit(1)

    jsonl_path = sys.argv[1]
    prefix = sys.argv[2] if len(sys.argv) > 2 else "nearmiss_results"

    # ------------------------------------------------------------------
    # Step 1: Read 2026 JSONL
    # ------------------------------------------------------------------
    print("=" * 70)
    print("STEP 1: Reading 2026 molecules")
    print("=" * 70)

    hash_info = {}  # wl_hash -> {formula, parsed_formula, heavy, doi, bel}
    total_entries = 0

    with open(jsonl_path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            entry = json.loads(line)
            total_entries += 1

            sub_hashes = entry.get("wl_hashes", [])
            sub_bels = entry.get("subgraph_bels", [])
            if not sub_hashes:
                wh = entry.get("wl_hash")
                if wh:
                    sub_hashes = [wh]
                    sub_bels = [entry.get("bel", "")]

            doi = extract_doi_from_path(entry.get("xyz_path", ""))

            for i, h in enumerate(sub_hashes):
                if h in hash_info:
                    continue
                bel = sub_bels[i] if i < len(sub_bels) else ""
                formula = formula_from_bel(bel) if bel else ""
                parsed = parse_formula(formula)
                heavy = heavy_atom_count_from_formula(parsed)
                hash_info[h] = {
                    "formula": formula,
                    "parsed": parsed,
                    "heavy": heavy,
                    "doi": doi,
                    "bel": bel,
                }

    print(f"  Total entries:      {total_entries:,}")
    print(f"  Unique sub-hashes:  {len(hash_info):,}")

    # ------------------------------------------------------------------
    # Step 2: Query KG for exact matches (which are in, which are out)
    # ------------------------------------------------------------------
    print()
    print("=" * 70)
    print("STEP 2: Finding exact matches in KG")
    print("=" * 70)

    driver = GraphDatabase.driver(URI, auth=(USER, PASS))
    hash_list = list(hash_info.keys())
    matched_hashes = {}  # wl_hash -> {formula_kg, sources}

    for i in range(0, len(hash_list), BATCH_SIZE):
        batch = hash_list[i:i + BATCH_SIZE]
        with driver.session() as session:
            result = session.run("""
                UNWIND $hashes AS h
                MATCH (m:Molecule {wl_hash: h})
                OPTIONAL MATCH (m)-[:IS_REACTANT|YIELDS|SPECTATES]-
                    (:Reaction)-[:HAS_REPORT]->(rpt:Report)
                WITH m.wl_hash AS wl_hash, m.formula AS formula,
                     collect(DISTINCT rpt.status) AS sources
                RETURN wl_hash, formula, sources
            """, hashes=batch)
            for record in result:
                matched_hashes[record["wl_hash"]] = {
                    "formula_kg": record["formula"] or "",
                    "sources": set(record["sources"]),
                }
        checked = min(i + BATCH_SIZE, len(hash_list))
        if checked % 50000 == 0 or checked == len(hash_list):
            print(f"  Checked {checked:>10,} / {len(hash_list):,} | "
                  f"Matched: {len(matched_hashes):,}")

    unmatched_hashes = [h for h in hash_info if h not in matched_hashes]
    print(f"\n  Matched:   {len(matched_hashes):,}")
    print(f"  Unmatched: {len(unmatched_hashes):,}")

    # ------------------------------------------------------------------
    # Analysis 1: Isomer matching (same formula, different hash)
    # ------------------------------------------------------------------
    print()
    print("=" * 70)
    print("ANALYSIS 1: Isomer matching (same formula in KG, different hash)")
    print("=" * 70)

    # Collect unique formulas from unmatched molecules (heavy > 5)
    unmatched_formulas = set()
    for h in unmatched_hashes:
        info = hash_info[h]
        if info["heavy"] > 5 and info["formula"]:
            unmatched_formulas.add(info["formula"])

    print(f"  Unique formulas from unmatched molecules (heavy>5): "
          f"{len(unmatched_formulas):,}")

    # Query KG for these formulas
    formula_list = list(unmatched_formulas)
    formula_hits = {}  # formula -> {count, sources}

    for i in range(0, len(formula_list), 500):
        batch = formula_list[i:i + 500]
        with driver.session() as session:
            result = session.run("""
                UNWIND $formulas AS f
                MATCH (m:Molecule {formula: f})
                OPTIONAL MATCH (m)-[:IS_REACTANT|YIELDS|SPECTATES]-
                    (:Reaction)-[:HAS_REPORT]->(rpt:Report)
                WITH f, count(DISTINCT m) AS isomer_count,
                     collect(DISTINCT rpt.status) AS all_sources
                WHERE isomer_count > 0
                RETURN f AS formula, isomer_count, all_sources
            """, formulas=batch)
            for record in result:
                formula_hits[record["formula"]] = {
                    "count": record["isomer_count"],
                    "sources": set(record["all_sources"]),
                }
        checked = min(i + 500, len(formula_list))
        if checked % 5000 == 0 or checked == len(formula_list):
            print(f"  Checked {checked:>10,} / {len(formula_list):,} | "
                  f"Formulas with isomers: {len(formula_hits):,}")

    # Count unmatched molecules that have isomers
    has_isomer = 0
    has_isomer_r1 = 0
    has_isomer_orig = 0
    has_isomer_both = 0
    for h in unmatched_hashes:
        info = hash_info[h]
        if info["heavy"] <= 5 or not info["formula"]:
            continue
        if info["formula"] in formula_hits:
            has_isomer += 1
            sources = formula_hits[info["formula"]]["sources"]
            if "R1-Enumerated" in sources and "Original" not in sources:
                has_isomer_r1 += 1
            elif "Original" in sources and "R1-Enumerated" not in sources:
                has_isomer_orig += 1
            else:
                has_isomer_both += 1

    unmatched_heavy = sum(1 for h in unmatched_hashes
                          if hash_info[h]["heavy"] > 5)
    pct = 100 * has_isomer / unmatched_heavy if unmatched_heavy else 0

    print(f"\n  Unmatched molecules (heavy>5):       {unmatched_heavy:,}")
    print(f"  Have isomers in KG:                  {has_isomer:,} ({pct:.1f}%)")
    print(f"    Isomers from R1-Enumerated only:   {has_isomer_r1:,}")
    print(f"    Isomers from Original only:        {has_isomer_orig:,}")
    print(f"    Isomers from Both:                 {has_isomer_both:,}")

    # ------------------------------------------------------------------
    # Analysis 2: Network connectivity among matched 2026 molecules
    # ------------------------------------------------------------------
    print()
    print("=" * 70)
    print("ANALYSIS 2: Network connectivity among matched 2026 molecules")
    print("=" * 70)

    matched_list = [h for h in matched_hashes
                    if hash_info[h]["heavy"] > 5]
    print(f"  Matched molecules (heavy>5): {len(matched_list):,}")

    # Check TRANSFORMS_TO connections between matched molecules
    # Do in batches to avoid memory issues
    connected_pairs = []
    if len(matched_list) > 1:
        # Query for 1-hop connections
        with driver.session() as session:
            result = session.run("""
                UNWIND $hashes AS h1
                MATCH (m1:Molecule {wl_hash: h1})-[t:TRANSFORMS_TO]->(m2:Molecule)
                WHERE m2.wl_hash IN $hashes AND m1 <> m2
                RETURN m1.wl_hash AS from_hash, m1.formula AS from_formula,
                       m2.wl_hash AS to_hash, m2.formula AS to_formula,
                       t.response AS bond_change
            """, hashes=matched_list)
            for record in result:
                connected_pairs.append({
                    "from": record["from_hash"],
                    "from_formula": record["from_formula"],
                    "to": record["to_hash"],
                    "to_formula": record["to_formula"],
                    "bond_change": record["bond_change"],
                })

        print(f"  1-hop TRANSFORMS_TO connections:  {len(connected_pairs):,}")

        # Check 2-hop connections
        result_2hop = []
        with driver.session() as session:
            result = session.run("""
                UNWIND $hashes AS h1
                MATCH (m1:Molecule {wl_hash: h1})-[t1:TRANSFORMS_TO]->
                      (mid:Molecule)-[t2:TRANSFORMS_TO]->(m2:Molecule)
                WHERE m2.wl_hash IN $hashes AND m1 <> m2
                  AND m1 <> mid AND mid <> m2
                RETURN DISTINCT m1.wl_hash AS from_hash,
                       m1.formula AS from_formula,
                       mid.formula AS via_formula,
                       m2.wl_hash AS to_hash,
                       m2.formula AS to_formula
                LIMIT 500
            """, hashes=matched_list)
            for record in result:
                result_2hop.append(record)

        print(f"  2-hop TRANSFORMS_TO connections:  {len(result_2hop):,}")

        # Count unique molecules involved in connections
        connected_mols = set()
        for p in connected_pairs:
            connected_mols.add(p["from"])
            connected_mols.add(p["to"])
        pct_connected = (100 * len(connected_mols) / len(matched_list)
                         if matched_list else 0)
        print(f"  Matched molecules in connected pairs: "
              f"{len(connected_mols):,} ({pct_connected:.1f}%)")

        if connected_pairs:
            print(f"\n  Sample 1-hop connections:")
            for p in connected_pairs[:10]:
                print(f"    {p['from_formula']} --[{p['bond_change']}]--> "
                      f"{p['to_formula']}")
    else:
        print("  Too few matched molecules for connectivity analysis.")

    # ------------------------------------------------------------------
    # Analysis 3: Element-count distance to nearest KG molecule
    # ------------------------------------------------------------------
    print()
    print("=" * 70)
    print("ANALYSIS 3: Element-count distance to nearest KG molecule")
    print("=" * 70)

    # Pull all unique formulas from KG (with their parsed counts)
    print("  Loading KG formulas...")
    kg_formulas = {}  # formula_str -> parsed_counts
    with driver.session() as session:
        result = session.run("""
            MATCH (m:Molecule)
            WHERE m.formula IS NOT NULL AND m.heavy_atom_count > 5
            RETURN DISTINCT m.formula AS formula
        """)
        for record in result:
            f = record["formula"]
            if f:
                kg_formulas[f] = parse_formula(f)

    print(f"  Unique KG formulas (heavy>5): {len(kg_formulas):,}")

    # For each unmatched molecule, find nearest KG formula
    print("  Computing distances...")
    distances = []  # (wl_hash, formula_2026, nearest_kg_formula, distance)
    unmatched_heavy_list = [(h, hash_info[h]) for h in unmatched_hashes
                            if hash_info[h]["heavy"] > 5
                            and hash_info[h]["formula"]]

    # Pre-parse KG formulas list for vectorized comparison
    kg_formula_items = list(kg_formulas.items())

    for idx, (h, info) in enumerate(unmatched_heavy_list):
        parsed_2026 = info["parsed"]
        if not parsed_2026:
            continue

        best_dist = float('inf')
        best_formula = ""

        for kg_f_str, kg_parsed in kg_formula_items:
            d = element_distance(parsed_2026, kg_parsed)
            if d < best_dist:
                best_dist = d
                best_formula = kg_f_str
                if d == 0:
                    break  # Exact formula match (isomer)

        distances.append((h, info["formula"], best_formula, best_dist))

        if (idx + 1) % 2000 == 0:
            print(f"    Processed {idx + 1:,} / {len(unmatched_heavy_list):,}")

    print(f"  Computed distances for {len(distances):,} molecules")

    # Compute distribution
    dist_values = [d[3] for d in distances]
    dist_counter = Counter()
    for d in dist_values:
        if d == 0:
            dist_counter["0 (isomer)"] += 1
        elif d <= 2:
            dist_counter["1-2 atoms"] += 1
        elif d <= 5:
            dist_counter["3-5 atoms"] += 1
        elif d <= 10:
            dist_counter["6-10 atoms"] += 1
        elif d <= 20:
            dist_counter["11-20 atoms"] += 1
        else:
            dist_counter[">20 atoms"] += 1

    print(f"\n  Element-count distance distribution:")
    print(f"  {'Distance':<20s} {'Count':>8s} {'%':>8s}")
    print(f"  {'-'*38}")
    bins = ["0 (isomer)", "1-2 atoms", "3-5 atoms",
            "6-10 atoms", "11-20 atoms", ">20 atoms"]
    cumulative = 0
    for b in bins:
        count = dist_counter.get(b, 0)
        cumulative += count
        pct = 100 * count / len(distances) if distances else 0
        cum_pct = 100 * cumulative / len(distances) if distances else 0
        print(f"  {b:<20s} {count:>8,} {pct:>7.1f}%  (cumul: {cum_pct:.1f}%)")

    # Stats
    if dist_values:
        import statistics
        print(f"\n  Median distance: {statistics.median(dist_values):.0f} atoms")
        print(f"  Mean distance:   {statistics.mean(dist_values):.1f} atoms")
        print(f"  Min distance:    {min(dist_values)} atoms")
        print(f"  Max distance:    {max(dist_values)} atoms")

    driver.close()

    # ------------------------------------------------------------------
    # Save results
    # ------------------------------------------------------------------
    print()
    print("=" * 70)
    print("SAVING RESULTS")
    print("=" * 70)

    # Save isomer matches
    iso_path = f"{prefix}_isomers.csv"
    with open(iso_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["wl_hash", "formula", "heavy_atoms",
                         "has_isomer_in_kg", "isomer_sources",
                         "isomer_count"])
        for h in unmatched_hashes:
            info = hash_info[h]
            if info["heavy"] <= 5:
                continue
            if info["formula"] in formula_hits:
                fh = formula_hits[info["formula"]]
                writer.writerow([
                    h, info["formula"], info["heavy"], "yes",
                    ";".join(sorted(fh["sources"])),
                    fh["count"],
                ])
            else:
                writer.writerow([
                    h, info["formula"], info["heavy"], "no", "", 0,
                ])
    print(f"  Isomer results:     {iso_path}")

    # Save connected pairs
    conn_path = f"{prefix}_connections.csv"
    with open(conn_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["from_hash", "from_formula", "to_hash",
                         "to_formula", "bond_change"])
        for p in connected_pairs:
            writer.writerow([
                p["from"], p["from_formula"],
                p["to"], p["to_formula"],
                p["bond_change"],
            ])
    print(f"  Connection results: {conn_path}")

    # Save distance results
    dist_path = f"{prefix}_distances.csv"
    with open(dist_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["wl_hash", "formula_2026", "heavy_atoms",
                         "nearest_kg_formula", "element_distance"])
        for h, f2026, fkg, d in sorted(distances, key=lambda x: x[3]):
            writer.writerow([h, f2026, hash_info[h]["heavy"], fkg, d])
    print(f"  Distance results:   {dist_path}")

    print()
    print("Done!")


if __name__ == "__main__":
    main()
