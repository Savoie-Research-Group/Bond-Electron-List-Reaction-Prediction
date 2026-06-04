#!/usr/bin/env python3
"""
Incremental JSONL Loader
=========================
Use this script to add NEW reaction data to an already-running Neo4j instance.
Unlike the bulk import (which requires a stopped DB), this connects via Bolt
and uses MERGE to avoid duplicates.

Usage:
  pip install neo4j --break-system-packages
  python 05_incremental_load.py /path/to/new_reactions.jsonl

Configuration:
  Set NEO4J_URI, NEO4J_USER, NEO4J_PASSWORD below or via environment variables.
"""

import json
import os
import sys
import hashlib
from neo4j import GraphDatabase

# ============================================================================
# Configuration
# ============================================================================

NEO4J_URI = os.environ.get("NEO4J_URI", "bolt://localhost:7687")
NEO4J_USER = os.environ.get("NEO4J_USER", "neo4j")
NEO4J_PASSWORD = os.environ.get("NEO4J_PASSWORD", "your_password")

BATCH_SIZE = 5_000  # Number of JSONL entries per transaction


# ============================================================================
# Cypher template for batched MERGE
# ============================================================================

MERGE_QUERY = """
UNWIND $batch AS row

// Molecule nodes
MERGE (r_mol:Molecule {wl_hash: row.reactant_wl_hash})
  ON CREATE SET r_mol.graph = row.reactant_graph

MERGE (p_mol:Molecule {wl_hash: row.product_wl_hash})
  ON CREATE SET p_mol.graph = row.product_graph

// Reaction node
MERGE (rxn:Reaction {reaction_id: row.reaction_id})
  ON CREATE SET rxn.response = row.response

// Paper node (only if DOI exists)
FOREACH (_ IN CASE WHEN row.doi <> '' THEN [1] ELSE [] END |
  MERGE (paper:Paper {doi: row.doi})
)

// Report node
MERGE (rpt:Report {report_id: row.report_id})
  ON CREATE SET
    rpt.direction    = row.direction,
    rpt.status       = row.status,
    rpt.zip_path     = row.zip_path,
    rpt.ssm_barrier  = CASE WHEN row.ssm_barrier <> '' THEN toFloat(row.ssm_barrier) END,
    rpt.irc_barrier  = CASE WHEN row.irc_barrier <> '' THEN toFloat(row.irc_barrier) END,
    rpt.prediction   = row.prediction,
    rpt.source_tar   = row.source_tar

// Relationships
MERGE (r_mol)-[:IS_REACTANT]->(rxn)
MERGE (rxn)-[:YIELDS]->(p_mol)
MERGE (rxn)-[:HAS_REPORT]->(rpt)

// Paper relationship (only if DOI exists)
FOREACH (_ IN CASE WHEN row.doi <> '' THEN [1] ELSE [] END |
  MERGE (paper_ref:Paper {doi: row.doi})
  MERGE (rpt)-[:REPORTED_IN]->(paper_ref)
)
"""


# ============================================================================
# Helpers
# ============================================================================

def make_reaction_id(r_hash, p_hash):
    return f"{r_hash}_{p_hash}"


def make_report_id(entry, line_idx):
    if "zip_path" in entry and entry["zip_path"]:
        raw = f"{entry['zip_path']}_{line_idx}"
    elif "source_tar" in entry:
        raw = f"{entry['source_tar']}_{entry.get('idx', line_idx)}_{line_idx}"
    else:
        raw = f"line_{line_idx}"
    return hashlib.md5(raw.encode()).hexdigest()[:16]


def entry_to_row(entry, line_idx):
    """Convert a JSONL entry into the flat dict expected by the Cypher query."""
    r_hash = entry["reactant_wl_hash"]
    p_hash = entry["product_wl_hash"]
    return {
        "reactant_wl_hash": r_hash,
        "product_wl_hash": p_hash,
        "reactant_graph": entry.get("reactant_graph", ""),
        "product_graph": entry.get("product_graph", ""),
        "reaction_id": make_reaction_id(r_hash, p_hash),
        "response": entry.get("response", ""),
        "doi": entry.get("doi", ""),
        "report_id": make_report_id(entry, line_idx),
        "direction": entry.get("direction", ""),
        "status": entry.get("status", ""),
        "zip_path": entry.get("zip_path", ""),
        "ssm_barrier": str(entry.get("ssm_barrier", "")),
        "irc_barrier": str(entry.get("irc_barrier", "")),
        "prediction": entry.get("prediction", ""),
        "source_tar": entry.get("source_tar", ""),
    }


# ============================================================================
# Main
# ============================================================================

def main():
    if len(sys.argv) < 2:
        print(f"Usage: {sys.argv[0]} <new_reactions.jsonl>")
        sys.exit(1)

    jsonl_path = sys.argv[1]

    print(f"Connecting to Neo4j at {NEO4J_URI} ...")
    driver = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD))

    # Verify connection
    driver.verify_connectivity()
    print("Connected.")

    batch = []
    total = 0
    skipped = 0

    print(f"Reading {jsonl_path} ...")

    with open(jsonl_path, "r") as f:
        for line_idx, line in enumerate(f):
            line = line.strip()
            if not line:
                continue

            try:
                entry = json.loads(line)
            except json.JSONDecodeError:
                skipped += 1
                continue

            if not entry.get("reactant_wl_hash") or not entry.get("product_wl_hash"):
                skipped += 1
                continue

            batch.append(entry_to_row(entry, line_idx))
            total += 1

            # Flush batch
            if len(batch) >= BATCH_SIZE:
                with driver.session() as session:
                    session.run(MERGE_QUERY, batch=batch)
                print(f"  Loaded {total:>10,} entries ...")
                batch = []

    # Flush remaining
    if batch:
        with driver.session() as session:
            session.run(MERGE_QUERY, batch=batch)

    driver.close()

    print()
    print(f"Done. Loaded {total:,} entries, skipped {skipped:,}.")


if __name__ == "__main__":
    main()

