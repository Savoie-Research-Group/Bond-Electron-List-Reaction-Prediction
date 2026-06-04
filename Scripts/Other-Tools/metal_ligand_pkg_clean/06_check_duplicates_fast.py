#!/usr/bin/env python3
"""
Check Duplicate Molecules Against Knowledge Graph (Optimized)
==============================================================
Faster version that:
  1. First checks which hashes exist in the graph at all (fast index lookup)
  2. Only queries paper connections for existing hashes
  3. Limits traversal depth to avoid getting stuck on hub molecules
  4. Saves progress so you can resume if interrupted

Usage:
  python 06_check_duplicates_fast.py /path/to/duplicates.jsonl [output.csv]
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

EXISTENCE_BATCH = 5000   # Large batches for fast existence check
PAPER_BATCH = 100        # Small batches for paper traversal (avoids hub explosion)

# ============================================================================
# Queries
# ============================================================================

# Phase 1: Which of these hashes exist in the graph? (index-only, very fast)
EXISTENCE_QUERY = """
UNWIND $hashes AS wl_hash
MATCH (m:Molecule {wl_hash: wl_hash})
RETURN m.wl_hash AS wl_hash
"""

# Phase 2: For existing molecules, count distinct papers.
# Uses count() aggregation instead of collecting all DOIs to reduce memory.
# Limits to 200 reactions per molecule to cap traversal on hub nodes.
PAPER_COUNT_QUERY = """
UNWIND $hashes AS wl_hash
MATCH (m:Molecule {wl_hash: wl_hash})
CALL (m) {
    MATCH (m)-[:IS_REACTANT|YIELDS]-(rxn:Reaction)
    WITH rxn LIMIT 200
    MATCH (rxn)-[:HAS_REPORT]->(:Report)-[:REPORTED_IN]->(p:Paper)
    RETURN collect(DISTINCT p.doi) AS papers
}
WITH wl_hash, papers
WHERE size(papers) > 1
RETURN wl_hash, size(papers) AS num_papers, papers
"""

# Fallback for older Neo4j versions that don't support CALL subqueries
PAPER_COUNT_QUERY_FALLBACK = """
UNWIND $hashes AS wl_hash
MATCH (m:Molecule {wl_hash: wl_hash})-[:IS_REACTANT|YIELDS]-(rxn:Reaction)
WITH wl_hash, rxn LIMIT 200
MATCH (rxn)-[:HAS_REPORT]->(:Report)-[:REPORTED_IN]->(p:Paper)
WITH wl_hash, collect(DISTINCT p.doi) AS papers
WHERE size(papers) > 1
RETURN wl_hash, size(papers) AS num_papers, papers
"""


def main():
    if len(sys.argv) < 2:
        print(f"Usage: {sys.argv[0]} <duplicates.jsonl> [output.csv]")
        sys.exit(1)

    jsonl_path = sys.argv[1]
    output_path = sys.argv[2] if len(sys.argv) > 2 else "duplicate_multi_paper_hits.csv"
    progress_path = output_path + ".progress"

    # --- Load previous progress if resuming ---
    already_checked = set()
    results = []
    if os.path.exists(progress_path):
        print(f"Found progress file, resuming...")
        with open(progress_path, "r") as f:
            for line in f:
                already_checked.add(line.strip())
        print(f"  Already checked: {len(already_checked):,} hashes")
    if os.path.exists(output_path):
        with open(output_path, "r") as f:
            reader = csv.DictReader(f)
            for row in reader:
                results.append(row)
        print(f"  Previous hits loaded: {len(results):,}")

    # --- Step 1: Collect unique hashes from JSONL ---
    print(f"\nReading {jsonl_path} ...")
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

    # Remove already-checked hashes
    hashes -= already_checked
    print(f"  Read {n_lines:,} entries")
    print(f"  Total unique hashes: {len(hashes) + len(already_checked):,}")
    print(f"  Remaining to check: {len(hashes):,}")

    if not hashes:
        print("Nothing to check!")
        return

    # --- Connect to Neo4j ---
    print(f"\nConnecting to Neo4j at {NEO4J_URI} ...")
    driver = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD))
    driver.verify_connectivity()
    print("Connected.")

    hash_list = list(hashes)

    # --- Phase 1: Fast existence check ---
    print(f"\n{'=' * 60}")
    print(f"PHASE 1: Checking which hashes exist in graph...")
    print(f"{'=' * 60}")

    existing_hashes = set()
    checked = 0

    for i in range(0, len(hash_list), EXISTENCE_BATCH):
        batch = hash_list[i : i + EXISTENCE_BATCH]
        checked += len(batch)

        with driver.session() as session:
            records = session.run(EXISTENCE_QUERY, hashes=batch)
            for record in records:
                existing_hashes.add(record["wl_hash"])

        if checked % 50_000 == 0 or checked >= len(hash_list):
            print(f"  Checked {checked:>10,} / {len(hash_list):,} | "
                  f"Found in graph: {len(existing_hashes):,}")

    print(f"\n  {len(existing_hashes):,} hashes exist in the graph out of {len(hash_list):,}")
    print(f"  ({len(hash_list) - len(existing_hashes):,} hashes not in graph, skipped)")

    if not existing_hashes:
        print("No matching molecules found in the graph.")
        driver.close()
        return

    # --- Phase 2: Check paper connections (only for existing hashes) ---
    print(f"\n{'=' * 60}")
    print(f"PHASE 2: Checking paper connections for {len(existing_hashes):,} molecules...")
    print(f"{'=' * 60}")

    existing_list = list(existing_hashes)
    checked = 0
    new_results = []

    # Detect which query syntax works
    use_fallback = False
    with driver.session() as session:
        try:
            session.run(PAPER_COUNT_QUERY, hashes=[existing_list[0]]).consume()
        except Exception:
            print("  (Using fallback query for older Neo4j version)")
            use_fallback = True

    query = PAPER_COUNT_QUERY_FALLBACK if use_fallback else PAPER_COUNT_QUERY

    # Open progress file for appending
    progress_file = open(progress_path, "a")

    try:
        for i in range(0, len(existing_list), PAPER_BATCH):
            batch = existing_list[i : i + PAPER_BATCH]
            checked += len(batch)

            with driver.session() as session:
                records = session.run(query, hashes=batch)
                for record in records:
                    new_results.append({
                        "wl_hash": record["wl_hash"],
                        "num_papers": str(record["num_papers"]),
                        "papers": ";".join(record["papers"]),
                    })

            # Save progress
            for h in batch:
                progress_file.write(h + "\n")
            progress_file.flush()

            if checked % 1000 == 0 or checked >= len(existing_list):
                print(f"  Checked {checked:>8,} / {len(existing_list):,} | "
                      f"Multi-paper hits: {len(new_results):,}")

    except KeyboardInterrupt:
        print(f"\n\nInterrupted! Progress saved. Re-run to resume.")
    finally:
        progress_file.close()

    # --- Step 3: Save results ---
    all_results = results + new_results
    all_results.sort(key=lambda x: int(x["num_papers"]), reverse=True)

    driver.close()

    print(f"\n{'=' * 60}")
    print(f"RESULTS: {len(all_results):,} molecules found in multiple papers")
    print(f"{'=' * 60}")

    if all_results:
        print(f"\nTop hits (up to 20):")
        print(f"{'WL Hash':<20} {'Papers':>7}  DOIs")
        print("-" * 70)
        for r in all_results[:20]:
            dois = r["papers"].split(";")
            doi_display = ", ".join(dois[:3])
            if len(dois) > 3:
                doi_display += f", ... (+{len(dois) - 3} more)"
            print(f"{r['wl_hash']:<20} {r['num_papers']:>7}  {doi_display}")

        with open(output_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=["wl_hash", "num_papers", "papers"])
            writer.writeheader()
            writer.writerows(all_results)
        print(f"\nFull results saved to: {output_path}")

    # Clean up progress file on successful completion
    if os.path.exists(progress_path) and checked >= len(existing_list):
        os.remove(progress_path)
        print("Progress file cleaned up (run completed).")


if __name__ == "__main__":
    main()

