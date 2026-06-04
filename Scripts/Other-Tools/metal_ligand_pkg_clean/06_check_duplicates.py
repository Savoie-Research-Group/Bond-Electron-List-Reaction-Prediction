#!/usr/bin/env python3
"""
Check Duplicate Molecules Against Knowledge Graph
===================================================
Reads a "duplicate" JSONL file, extracts all unique WL hashes,
and queries Neo4j to find which of those molecules appear in
more than one paper.

Usage:
  pip install neo4j --break-system-packages
  python 06_check_duplicates.py /path/to/duplicates.jsonl

Output:
  - Prints molecules found in multiple papers
  - Saves results to duplicate_multi_paper_hits.csv
"""

import json
import csv
import sys
import os
from neo4j import GraphDatabase

# ============================================================================
# Configuration
# ============================================================================

NEO4J_URI = os.environ.get("NEO4J_URI", "bolt://localhost:7687")
NEO4J_USER = os.environ.get("NEO4J_USER", "neo4j")
NEO4J_PASSWORD = os.environ.get("NEO4J_PASSWORD", "your_new_password")

BATCH_SIZE = 500  # Hashes per query batch

# ============================================================================
# Cypher query: given a list of hashes, find those in multiple papers
# ============================================================================

MULTI_PAPER_QUERY = """
UNWIND $hashes AS wl_hash
MATCH (m:Molecule {wl_hash: wl_hash})-[:IS_REACTANT|YIELDS]-(:Reaction)-[:HAS_REPORT]->(:Report)-[:REPORTED_IN]->(p:Paper)
WITH wl_hash, collect(DISTINCT p.doi) AS papers
WHERE size(papers) > 1
RETURN wl_hash, size(papers) AS num_papers, papers
ORDER BY num_papers DESC
"""


def main():
    if len(sys.argv) < 2:
        print(f"Usage: {sys.argv[0]} <duplicates.jsonl> [output.csv]")
        sys.exit(1)

    jsonl_path = sys.argv[1]
    output_path = sys.argv[2] if len(sys.argv) > 2 else "duplicate_multi_paper_hits.csv"

    # --- Step 1: Collect unique hashes from the duplicate JSONL ---
    print(f"Reading {jsonl_path} ...")
    hashes = set()
    n_lines = 0

    with open(jsonl_path, "r") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                entry = json.loads(line)
            except json.JSONDecodeError:
                continue

            r_hash = entry.get("reactant_wl_hash")
            p_hash = entry.get("product_wl_hash")
            if r_hash:
                hashes.add(r_hash)
            if p_hash:
                hashes.add(p_hash)
            n_lines += 1

    print(f"  Read {n_lines:,} entries")
    print(f"  Found {len(hashes):,} unique molecule hashes to check")

    # --- Step 2: Query Neo4j in batches ---
    print(f"\nConnecting to Neo4j at {NEO4J_URI} ...")
    driver = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD))
    driver.verify_connectivity()
    print("Connected.\n")

    hash_list = list(hashes)
    results = []
    checked = 0

    for i in range(0, len(hash_list), BATCH_SIZE):
        batch = hash_list[i : i + BATCH_SIZE]
        checked += len(batch)

        with driver.session() as session:
            records = session.run(MULTI_PAPER_QUERY, hashes=batch)
            for record in records:
                results.append({
                    "wl_hash": record["wl_hash"],
                    "num_papers": record["num_papers"],
                    "papers": ";".join(record["papers"]),
                })

        if checked % 5000 == 0 or checked == len(hash_list):
            print(f"  Checked {checked:>10,} / {len(hash_list):,} hashes | Hits so far: {len(results):,}")

    driver.close()

    # --- Step 3: Report results ---
    print(f"\n{'=' * 60}")
    print(f"RESULTS: {len(results):,} molecules found in multiple papers")
    print(f"{'=' * 60}")

    if results:
        # Sort by number of papers descending
        results.sort(key=lambda x: x["num_papers"], reverse=True)

        # Print top hits
        print(f"\nTop hits (up to 20):")
        print(f"{'WL Hash':<20} {'Papers':>7}  DOIs")
        print("-" * 70)
        for r in results[:20]:
            dois = r["papers"].split(";")
            doi_display = ", ".join(dois[:3])
            if len(dois) > 3:
                doi_display += f", ... (+{len(dois) - 3} more)"
            print(f"{r['wl_hash']:<20} {r['num_papers']:>7}  {doi_display}")

        # Save to CSV
        with open(output_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=["wl_hash", "num_papers", "papers"])
            writer.writeheader()
            writer.writerows(results)
        print(f"\nFull results saved to: {output_path}")
    else:
        print("\nNo molecules from the duplicate set appear in multiple papers.")


if __name__ == "__main__":
    main()

