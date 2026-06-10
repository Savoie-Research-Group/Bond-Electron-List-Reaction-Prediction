#!/usr/bin/env python3
"""
Check 2026 Molecules Against Knowledge Graph
=============================================
For each molecule (subgraph WL hash) in a 2026 JSONL file, check whether
it exists in the KG and whether it was found via R1-Enumeration (prediction)
or from the Original published literature.

Usage:
  python 08_check_2026_predictions.py <2026_molecules.jsonl> [output_prefix]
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

# Common transition metals
METALS = {"Sc","Ti","V","Cr","Mn","Fe","Co","Ni","Cu","Zn",
          "Y","Zr","Nb","Mo","Ru","Rh","Pd","Ag",
          "Hf","Ta","W","Re","Os","Ir","Pt","Au"}


def extract_doi_from_path(xyz_path: str) -> str:
    """Extract DOI from xyz_path like .../10.1002/advs.202521442/..."""
    # Match 10.XXXX/... pattern
    m = re.search(r'(10\.\d{4,}/[^/]+)', xyz_path)
    return m.group(1) if m else ""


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


def get_metals_from_entry(entry: dict) -> set:
    """Get metal elements from an entry."""
    metals = set()
    mel = entry.get("metal_elements", [])
    for m in mel:
        if m in METALS:
            metals.add(m)
    return metals


# ============================================================================
# Main
# ============================================================================

def main():
    if len(sys.argv) < 2:
        print(f"Usage: {sys.argv[0]} <2026_molecules.jsonl> [output_prefix]")
        sys.exit(1)

    jsonl_path = sys.argv[1]
    prefix = sys.argv[2] if len(sys.argv) > 2 else "prediction_results"

    # ------------------------------------------------------------------
    # Step 1: Read 2026 JSONL
    # ------------------------------------------------------------------
    print("=" * 70)
    print("STEP 1: Reading 2026 molecules")
    print("=" * 70)

    # hash -> metadata from 2026 file
    hash_info = {}      # wl_hash -> {dois, metals, n_atoms, formula, ...}
    doi_hashes = defaultdict(set)  # doi -> set of hashes
    total_entries = 0

    with open(jsonl_path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            entry = json.loads(line)
            total_entries += 1

            # Use subgraph hashes
            sub_hashes = entry.get("wl_hashes", [])
            sub_bels = entry.get("subgraph_bels", [])
            if not sub_hashes:
                wh = entry.get("wl_hash")
                if wh:
                    sub_hashes = [wh]
                    sub_bels = [entry.get("bel", "")]

            doi = extract_doi_from_path(entry.get("xyz_path", ""))
            metals = get_metals_from_entry(entry)
            n_atoms = entry.get("n_atoms", 0)

            for i, h in enumerate(sub_hashes):
                bel = sub_bels[i] if i < len(sub_bels) else ""
                formula = formula_from_bel(bel) if bel else ""
                # Count heavy atoms
                atoms = set(ATOM_RE.findall(bel)) if bel else set()
                heavy = sum(1 for a in atoms
                            if ELEM_RE.match(a).group(1) != 'H') if atoms else 0

                if h not in hash_info:
                    hash_info[h] = {
                        "dois": set(),
                        "metals": set(),
                        "formula": formula,
                        "heavy_atom_count": heavy,
                        "n_atoms": len(atoms),
                    }
                hash_info[h]["dois"].add(doi)
                hash_info[h]["metals"].update(metals)
                if doi:
                    doi_hashes[doi].add(h)

    unique_hashes = len(hash_info)
    unique_dois = len(doi_hashes)
    print(f"  Total entries:      {total_entries:,}")
    print(f"  Unique sub-hashes:  {unique_hashes:,}")
    print(f"  Unique 2026 DOIs:   {unique_dois:,}")

    # ------------------------------------------------------------------
    # Step 2: Query Neo4j for matches
    # ------------------------------------------------------------------
    print()
    print("=" * 70)
    print("STEP 2: Querying KG for matches")
    print("=" * 70)

    driver = GraphDatabase.driver(URI, auth=(USER, PASS))
    hash_list = list(hash_info.keys())

    # Results: wl_hash -> {sources: set, formula_kg, heavy_atom_count_kg}
    kg_matches = {}

    for i in range(0, len(hash_list), BATCH_SIZE):
        batch = hash_list[i:i + BATCH_SIZE]
        with driver.session() as session:
            result = session.run("""
                UNWIND $hashes AS h
                MATCH (m:Molecule {wl_hash: h})
                OPTIONAL MATCH (m)-[:IS_REACTANT|YIELDS|SPECTATES]-
                    (:Reaction)-[:HAS_REPORT]->(rpt:Report)
                WITH m.wl_hash AS wl_hash, m.formula AS formula,
                     m.heavy_atom_count AS heavy,
                     collect(DISTINCT rpt.status) AS sources
                RETURN wl_hash, formula, heavy, sources
            """, hashes=batch)
            for record in result:
                kg_matches[record["wl_hash"]] = {
                    "sources": set(record["sources"]),
                    "formula_kg": record["formula"] or "",
                    "heavy_kg": record["heavy"] or 0,
                }
        checked = min(i + BATCH_SIZE, len(hash_list))
        if checked % 50000 == 0 or checked == len(hash_list):
            print(f"  Checked {checked:>10,} / {len(hash_list):,} | "
                  f"Found: {len(kg_matches):,}")

    driver.close()

    # ------------------------------------------------------------------
    # Step 3: Categorize results
    # ------------------------------------------------------------------
    print()
    print("=" * 70)
    print("STEP 3: Categorizing results")
    print("=" * 70)

    categories = {
        "r1_only": [],       # True predictions
        "original_only": [],
        "both": [],
        "in_kg_no_reports": [],
        "not_in_kg": [],
    }

    for h, info in hash_info.items():
        if h not in kg_matches:
            categories["not_in_kg"].append(h)
        else:
            sources = kg_matches[h]["sources"]
            if not sources:
                categories["in_kg_no_reports"].append(h)
            elif sources == {"R1-Enumerated"}:
                categories["r1_only"].append(h)
            elif sources == {"Original"}:
                categories["original_only"].append(h)
            else:
                categories["both"].append(h)

    # ------------------------------------------------------------------
    # Step 4: Print summary
    # ------------------------------------------------------------------
    found = len(kg_matches)
    pct = 100 * found / unique_hashes if unique_hashes else 0

    print()
    print("=" * 70)
    print("RESULTS: ALL MOLECULES")
    print("=" * 70)
    print(f"  2026 unique molecules:     {unique_hashes:,}")
    print(f"  Found in KG:               {found:,} ({pct:.1f}%)")
    print(f"    R1-Enumerated only:      {len(categories['r1_only']):,}  "
          f"← TRUE PREDICTIONS")
    print(f"    Original only:           {len(categories['original_only']):,}")
    print(f"    Both:                    {len(categories['both']):,}")
    print(f"    In KG, no reports:       {len(categories['in_kg_no_reports']):,}")
    print(f"  Not in KG:                 {len(categories['not_in_kg']):,}")

    # --- Filtered: heavy_atom_count > 5 ---
    def filter_heavy(hash_list, min_heavy=5):
        return [h for h in hash_list
                if hash_info[h]["heavy_atom_count"] > min_heavy]

    print()
    print("-" * 70)
    print("FILTERED: heavy_atom_count > 5")
    print("-" * 70)
    all_heavy = [h for h in hash_info if hash_info[h]["heavy_atom_count"] > 5]
    r1_heavy = filter_heavy(categories["r1_only"])
    orig_heavy = filter_heavy(categories["original_only"])
    both_heavy = filter_heavy(categories["both"])
    notkg_heavy = filter_heavy(categories["not_in_kg"])
    found_heavy = len(r1_heavy) + len(orig_heavy) + len(both_heavy)
    pct_heavy = 100 * found_heavy / len(all_heavy) if all_heavy else 0

    print(f"  2026 molecules (heavy>5):  {len(all_heavy):,}")
    print(f"  Found in KG:               {found_heavy:,} ({pct_heavy:.1f}%)")
    print(f"    R1-Enumerated only:      {len(r1_heavy):,}  ← TRUE PREDICTIONS")
    print(f"    Original only:           {len(orig_heavy):,}")
    print(f"    Both:                    {len(both_heavy):,}")
    print(f"  Not in KG:                 {len(notkg_heavy):,}")

    # ------------------------------------------------------------------
    # Step 5: Breakdown by metal
    # ------------------------------------------------------------------
    print()
    print("=" * 70)
    print("BREAKDOWN BY METAL (heavy_atom_count > 5)")
    print("=" * 70)

    # Collect all metals
    all_metals = set()
    for info in hash_info.values():
        all_metals.update(info["metals"])
    all_metals = sorted(all_metals & METALS)

    print(f"{'Metal':>6s} {'2026_mols':>10s} {'In_KG':>8s} {'R1_only':>8s} "
          f"{'Orig':>8s} {'Both':>8s} {'NotKG':>8s} {'R1_pct':>8s}")
    print("-" * 72)

    for metal in all_metals:
        # Hashes associated with this metal, heavy > 5
        metal_hashes = [h for h, info in hash_info.items()
                        if metal in info["metals"]
                        and info["heavy_atom_count"] > 5]
        if not metal_hashes:
            continue
        m_r1 = sum(1 for h in metal_hashes if h in categories["r1_only"]
                   or h in set(categories["r1_only"]))
        m_r1 = len([h for h in metal_hashes
                     if h in kg_matches
                     and kg_matches[h]["sources"] == {"R1-Enumerated"}])
        m_orig = len([h for h in metal_hashes
                      if h in kg_matches
                      and kg_matches[h]["sources"] == {"Original"}])
        m_both = len([h for h in metal_hashes
                      if h in kg_matches
                      and "Original" in kg_matches[h]["sources"]
                      and "R1-Enumerated" in kg_matches[h]["sources"]])
        m_found = m_r1 + m_orig + m_both
        m_notkg = len(metal_hashes) - m_found
        r1_pct = f"{100*m_r1/len(metal_hashes):.1f}%" if metal_hashes else "-"

        print(f"{metal:>6s} {len(metal_hashes):>10,} {m_found:>8,} {m_r1:>8,} "
              f"{m_orig:>8,} {m_both:>8,} {m_notkg:>8,} {r1_pct:>8s}")

    # ------------------------------------------------------------------
    # Step 6: Per-DOI analysis (2026 papers)
    # ------------------------------------------------------------------
    print()
    print("=" * 70)
    print("TOP 2026 PAPERS BY R1 PREDICTIONS (heavy > 5)")
    print("=" * 70)

    doi_stats = []
    for doi, hashes in doi_hashes.items():
        heavy_hashes = [h for h in hashes
                        if hash_info[h]["heavy_atom_count"] > 5]
        if not heavy_hashes:
            continue
        n_total = len(heavy_hashes)
        n_r1 = len([h for h in heavy_hashes
                     if h in kg_matches
                     and kg_matches[h]["sources"] == {"R1-Enumerated"}])
        n_orig = len([h for h in heavy_hashes
                      if h in kg_matches
                      and kg_matches[h]["sources"] == {"Original"}])
        n_both = len([h for h in heavy_hashes
                      if h in kg_matches
                      and "Original" in kg_matches[h]["sources"]
                      and "R1-Enumerated" in kg_matches[h]["sources"]])
        n_found = n_r1 + n_orig + n_both
        doi_stats.append({
            "doi": doi,
            "total": n_total,
            "found": n_found,
            "r1_only": n_r1,
            "original": n_orig,
            "both": n_both,
        })

    doi_stats.sort(key=lambda x: x["r1_only"], reverse=True)

    print(f"{'DOI':<45s} {'mols':>6s} {'in_KG':>6s} "
          f"{'R1':>4s} {'Orig':>5s} {'Both':>5s}")
    print("-" * 75)
    for d in doi_stats[:30]:
        print(f"{d['doi']:<45s} {d['total']:>6,} {d['found']:>6,} "
              f"{d['r1_only']:>4,} {d['original']:>5,} {d['both']:>5,}")

    # ------------------------------------------------------------------
    # Step 7: Save detailed CSV
    # ------------------------------------------------------------------
    csv_path = f"{prefix}_detailed.csv"
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "wl_hash", "formula_2026", "heavy_atoms", "metals",
            "in_kg", "category", "formula_kg", "dois_2026"
        ])
        for h, info in sorted(hash_info.items()):
            if h in kg_matches:
                sources = kg_matches[h]["sources"]
                if sources == {"R1-Enumerated"}:
                    cat = "r1_only"
                elif sources == {"Original"}:
                    cat = "original_only"
                elif not sources:
                    cat = "in_kg_no_reports"
                else:
                    cat = "both"
                formula_kg = kg_matches[h]["formula_kg"]
            else:
                cat = "not_in_kg"
                formula_kg = ""

            writer.writerow([
                h,
                info["formula"],
                info["heavy_atom_count"],
                ";".join(sorted(info["metals"])),
                "yes" if h in kg_matches else "no",
                cat,
                formula_kg,
                ";".join(sorted(info["dois"])),
            ])
    print()
    print(f"Detailed results saved to: {csv_path}")

    # Save R1-only predictions as separate file
    r1_path = f"{prefix}_r1_predictions.csv"
    with open(r1_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["wl_hash", "formula", "heavy_atoms", "metals",
                         "dois_2026"])
        for h in sorted(categories["r1_only"],
                        key=lambda x: hash_info[x]["heavy_atom_count"],
                        reverse=True):
            info = hash_info[h]
            writer.writerow([
                h,
                info["formula"],
                info["heavy_atom_count"],
                ";".join(sorted(info["metals"])),
                ";".join(sorted(info["dois"])),
            ])
    print(f"R1-only predictions saved to: {r1_path}")


if __name__ == "__main__":
    main()
