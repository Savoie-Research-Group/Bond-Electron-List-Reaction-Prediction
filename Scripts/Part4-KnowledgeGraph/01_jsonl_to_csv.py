#!/usr/bin/env python3
"""
JSONL → Neo4j Bulk Import CSV Converter (Subgraph WL-Hash Edition)
===================================================================
Reads reaction JSONL files with per-fragment subgraph WL hashes and
per-fragment BEL graph strings, producing CSV files for neo4j-admin
bulk import.

Each disconnected molecular fragment gets its own Molecule node
(keyed by subgraph WL hash) with:
  - formula:          Hill-system molecular formula (e.g. C5H12Sn)
  - graph:            BEL adjacency string for this fragment
  - atom_count:       total number of atoms
  - heavy_atom_count: number of non-hydrogen atoms

Spectator fragments (unchanged between reactant and product) are linked
with SPECTATES relationships instead of IS_REACTANT/YIELDS.

Graph Schema:
  (:Molecule {wl_hash, formula, graph, atom_count, heavy_atom_count})
      -[:IS_REACTANT]->(:Reaction)-[:YIELDS]->(:Molecule)
  (:Molecule)-[:SPECTATES]->(:Reaction)
                                    |
                              [:HAS_REPORT]
                                    |
                               (:Report)---[:REPORTED_IN]--->(:Paper)

Usage:
  python 01_jsonl_to_csv.py /path/to/reactions.jsonl /path/to/output_dir/
"""

import json
import csv
import sys
import os
import re
import hashlib
from collections import OrderedDict

# ============================================================================
# Configuration
# ============================================================================

BATCH_LOG_INTERVAL = 100_000  # Print progress every N lines

# Regex to extract atom labels and element symbols
ATOM_RE = re.compile(r'([A-Z][a-z]?\d+)')
ELEM_RE = re.compile(r'^([A-Z][a-z]?)')


# ============================================================================
# Chemistry utilities
# ============================================================================

def graph_to_formula(graph_str: str) -> str:
    """
    Compute Hill-system molecular formula from a BEL graph string.
    Hill system: C first, then H, then all others alphabetically.
    """
    if not graph_str:
        return ""

    atoms = set(ATOM_RE.findall(graph_str))
    counts = {}
    for label in atoms:
        m = ELEM_RE.match(label)
        if m:
            elem = m.group(1)
            counts[elem] = counts.get(elem, 0) + 1

    parts = []
    for elem in ['C', 'H']:
        if elem in counts:
            parts.append(f"{elem}{counts[elem]}" if counts[elem] > 1
                         else elem)
            del counts[elem]
    for elem in sorted(counts):
        parts.append(f"{elem}{counts[elem]}" if counts[elem] > 1
                     else elem)
    return "".join(parts)


def graph_to_atom_counts(graph_str: str) -> tuple:
    """
    Count total atoms and heavy (non-H) atoms in a BEL graph string.
    Returns (atom_count, heavy_atom_count).
    """
    if not graph_str:
        return 0, 0

    atoms = set(ATOM_RE.findall(graph_str))
    total = len(atoms)
    heavy = sum(1 for a in atoms if not ELEM_RE.match(a).group(1) == 'H')
    return total, heavy


# ============================================================================
# ID generation
# ============================================================================

def make_reaction_id(active_reactants: list, active_products: list,
                     spectators: list, response: str) -> str:
    """
    Deterministic reaction ID from active fragment hashes and response.
    Spectators are excluded — the reaction is defined by what changes.
    """
    r_part = "+".join(sorted(active_reactants))
    p_part = "+".join(sorted(active_products))
    raw = f"{r_part}>>{p_part}|{response}"
    return hashlib.md5(raw.encode()).hexdigest()[:16]


def make_report_id(entry: dict, line_idx: int) -> str:
    """Deterministic report ID, unique per JSONL line."""
    if "zip_path" in entry and entry["zip_path"]:
        raw = f"{entry['zip_path']}_{line_idx}"
    elif "source_tar" in entry:
        raw = f"{entry['source_tar']}_{entry.get('idx', line_idx)}_{line_idx}"
    else:
        raw = f"line_{line_idx}"
    return hashlib.md5(raw.encode()).hexdigest()[:16]


def classify_fragments(reactant_hashes: list, product_hashes: list):
    """
    Classify each fragment as active or spectator.
    Spectator = same hash on both reactant and product side.
    """
    r_set = set(reactant_hashes)
    p_set = set(product_hashes)
    spectator_set = r_set & p_set

    active_reactants = [h for h in reactant_hashes if h not in spectator_set]
    active_products = [h for h in product_hashes if h not in spectator_set]
    spectators = list(spectator_set)

    return active_reactants, active_products, spectators


# ============================================================================
# Pass 1: Scan JSONL, collect unique entities
# ============================================================================

def scan_jsonl(jsonl_path: str):
    """
    Single pass through the JSONL file. Collects:
      - unique molecules  (wl_hash -> {formula, graph, atom_count, heavy_atom_count})
      - unique reactions  (reaction_id -> response)
      - unique papers     (doi)
      - all reports       (list of dicts)
      - all relationships (lists of tuples)
    """

    molecules = OrderedDict()
    reactions = OrderedDict()
    papers = OrderedDict()
    reports = []

    rel_is_reactant = []
    rel_yields = []
    rel_spectates = []
    rel_transforms_to = set()  # (reactant_hash, product_hash, response)
    rel_has_report = []
    rel_reported_in = []

    n_lines = 0
    n_skipped = 0
    n_multi_fragment = 0
    n_with_spectators = 0

    with open(jsonl_path, "r") as f:
        for line_idx, line in enumerate(f):
            line = line.strip()
            if not line:
                continue

            try:
                entry = json.loads(line)
            except json.JSONDecodeError as e:
                print(f"  WARNING: Skipping line {line_idx + 1}, "
                      f"invalid JSON: {e}")
                n_skipped += 1
                continue

            n_lines += 1

            # --- Extract fragment hashes ---
            r_hashes = entry.get("reactant_wl_hashes")
            p_hashes = entry.get("product_wl_hashes")

            if r_hashes is None or p_hashes is None:
                # Backward compatibility with old single-hash format
                r_hash = entry.get("reactant_wl_hash")
                p_hash = entry.get("product_wl_hash")
                if not r_hash or not p_hash:
                    print(f"  WARNING: Skipping line {line_idx + 1}, "
                          f"missing WL hashes")
                    n_skipped += 1
                    continue
                r_hashes = [r_hash]
                p_hashes = [p_hash]

            if not r_hashes or not p_hashes:
                print(f"  WARNING: Skipping line {line_idx + 1}, "
                      f"empty hash lists")
                n_skipped += 1
                continue

            # --- Extract per-fragment graph strings ---
            # New format: reactant_graphs / product_graphs (1:1 with hash lists)
            # Fallback: single reactant_graph / product_graph for single-fragment
            r_graphs = entry.get("reactant_graphs")
            p_graphs = entry.get("product_graphs")

            if r_graphs is None:
                rg = entry.get("reactant_graph", "")
                r_graphs = [rg] if len(r_hashes) == 1 else [""] * len(r_hashes)
            if p_graphs is None:
                pg = entry.get("product_graph", "")
                p_graphs = [pg] if len(p_hashes) == 1 else [""] * len(p_hashes)

            # --- Classify fragments ---
            active_r, active_p, spectators = classify_fragments(
                r_hashes, p_hashes
            )

            if len(r_hashes) > 1 or len(p_hashes) > 1:
                n_multi_fragment += 1
            if spectators:
                n_with_spectators += 1

            # --- Molecule nodes (one per unique fragment hash) ---
            for hashes, graphs in [(r_hashes, r_graphs),
                                   (p_hashes, p_graphs)]:
                for wl_hash, graph_str in zip(hashes, graphs):
                    if wl_hash not in molecules:
                        formula = graph_to_formula(graph_str)
                        atom_count, heavy_count = graph_to_atom_counts(
                            graph_str
                        )
                        molecules[wl_hash] = {
                            "formula": formula,
                            "graph": graph_str,
                            "atom_count": atom_count,
                            "heavy_atom_count": heavy_count,
                        }

            # --- Reaction node ---
            response = entry.get("response", "")
            reaction_id = make_reaction_id(
                active_r, active_p, spectators, response
            )
            if reaction_id not in reactions:
                reactions[reaction_id] = {"response": response}

            # --- Paper node ---
            doi = entry.get("doi", "")
            if doi and doi not in papers:
                papers[doi] = True

            # --- Report node ---
            report_id = make_report_id(entry, line_idx)
            report = {
                "report_id": report_id,
                "direction": entry.get("direction", ""),
                "status": entry.get("status", ""),
                "zip_path": entry.get("zip_path", ""),
                "ssm_barrier": entry.get("ssm_barrier", ""),
                "irc_barrier": entry.get("irc_barrier", ""),
                "prediction": entry.get("prediction", ""),
                "source_tar": entry.get("source_tar", ""),
                "idx": entry.get("idx", ""),
            }
            reports.append(report)

            # --- Relationships ---
            for h in active_r:
                rel_is_reactant.append((h, reaction_id))
            for h in active_p:
                rel_yields.append((reaction_id, h))
            for h in spectators:
                rel_spectates.append((h, reaction_id))

            # Direct molecule-to-molecule shortcuts
            for rh in active_r:
                for ph in active_p:
                    rel_transforms_to.add((rh, ph, response))

            rel_has_report.append((reaction_id, report_id))
            if doi:
                rel_reported_in.append((report_id, doi))

            # --- Progress ---
            if n_lines % BATCH_LOG_INTERVAL == 0:
                print(
                    f"  Processed {n_lines:>10,} lines | "
                    f"Molecules: {len(molecules):>10,} | "
                    f"Reactions: {len(reactions):>10,} | "
                    f"Papers: {len(papers):>7,}"
                )

    n_rels = (len(rel_is_reactant) + len(rel_yields) +
              len(rel_spectates) + len(rel_transforms_to) +
              len(rel_has_report) + len(rel_reported_in))
    n_with_formula = sum(1 for m in molecules.values() if m["formula"])
    n_no_formula = sum(1 for m in molecules.values() if not m["formula"])

    print(f"\n  DONE scanning.")
    print(f"  Total lines:        {n_lines:,}")
    print(f"  Skipped:            {n_skipped:,}")
    print(f"  Unique molecules:   {len(molecules):,}")
    print(f"    with formula:     {n_with_formula:,}")
    print(f"    without formula:  {n_no_formula:,}")
    print(f"  Unique reactions:   {len(reactions):,}")
    print(f"  Unique papers:      {len(papers):,}")
    print(f"  Reports:            {len(reports):,}")
    print(f"  Multi-fragment:     {n_multi_fragment:,}")
    print(f"  With spectators:    {n_with_spectators:,}")
    print(f"  Relationships:      {n_rels:,}")
    print(f"    IS_REACTANT:      {len(rel_is_reactant):,}")
    print(f"    YIELDS:           {len(rel_yields):,}")
    print(f"    SPECTATES:        {len(rel_spectates):,}")
    print(f"    TRANSFORMS_TO:    {len(rel_transforms_to):,}")
    print(f"    HAS_REPORT:       {len(rel_has_report):,}")
    print(f"    REPORTED_IN:      {len(rel_reported_in):,}")

    return {
        "molecules": molecules,
        "reactions": reactions,
        "papers": papers,
        "reports": reports,
        "rel_is_reactant": rel_is_reactant,
        "rel_yields": rel_yields,
        "rel_spectates": rel_spectates,
        "rel_transforms_to": rel_transforms_to,
        "rel_has_report": rel_has_report,
        "rel_reported_in": rel_reported_in,
    }


# ============================================================================
# Pass 2: Write CSV files for neo4j-admin import
# ============================================================================

def write_node_csvs(data: dict, output_dir: str):
    """Write node CSV files with Neo4j bulk import headers."""

    os.makedirs(output_dir, exist_ok=True)

    # --- molecules.csv ---
    path = os.path.join(output_dir, "molecules.csv")
    print(f"  Writing {path} ...")
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "wl_hash:ID(Molecule)",
            "formula",
            "graph",
            "atom_count:int",
            "heavy_atom_count:int",
            ":LABEL",
        ])
        for wl_hash, info in data["molecules"].items():
            writer.writerow([
                wl_hash,
                info["formula"],
                info["graph"],
                info["atom_count"],
                info["heavy_atom_count"],
                "Molecule",
            ])
    print(f"    → {len(data['molecules']):,} rows")

    # --- reactions.csv ---
    path = os.path.join(output_dir, "reactions.csv")
    print(f"  Writing {path} ...")
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["reaction_id:ID(Reaction)", "response", ":LABEL"])
        for rxn_id, rxn_data in data["reactions"].items():
            writer.writerow([rxn_id, rxn_data["response"], "Reaction"])
    print(f"    → {len(data['reactions']):,} rows")

    # --- papers.csv ---
    path = os.path.join(output_dir, "papers.csv")
    print(f"  Writing {path} ...")
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["doi:ID(Paper)", ":LABEL"])
        for doi in data["papers"]:
            writer.writerow([doi, "Paper"])
    print(f"    → {len(data['papers']):,} rows")

    # --- reports.csv ---
    path = os.path.join(output_dir, "reports.csv")
    print(f"  Writing {path} ...")
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "report_id:ID(Report)",
            "direction",
            "status",
            "zip_path",
            "ssm_barrier:float",
            "irc_barrier:float",
            "prediction",
            "source_tar",
            "idx:int",
            ":LABEL",
        ])
        for report in data["reports"]:
            writer.writerow([
                report["report_id"],
                report["direction"],
                report["status"],
                report["zip_path"],
                report["ssm_barrier"],
                report["irc_barrier"],
                report["prediction"],
                report["source_tar"],
                report["idx"],
                "Report",
            ])
    print(f"    → {len(data['reports']):,} rows")


def write_relationship_csvs(data: dict, output_dir: str):
    """Write relationship CSV files with Neo4j bulk import headers."""

    for name, rels, start_ns, end_ns, rtype in [
        ("is_reactant", data["rel_is_reactant"],
         "Molecule", "Reaction", "IS_REACTANT"),
        ("yields", data["rel_yields"],
         "Reaction", "Molecule", "YIELDS"),
        ("spectates", data["rel_spectates"],
         "Molecule", "Reaction", "SPECTATES"),
        ("has_report", data["rel_has_report"],
         "Reaction", "Report", "HAS_REPORT"),
        ("reported_in", data["rel_reported_in"],
         "Report", "Paper", "REPORTED_IN"),
    ]:
        path = os.path.join(output_dir, f"{name}.csv")
        print(f"  Writing {path} ...")
        with open(path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([
                f":START_ID({start_ns})",
                f":END_ID({end_ns})",
                ":TYPE",
            ])
            for start, end in rels:
                writer.writerow([start, end, rtype])
        print(f"    → {len(rels):,} rows")

    # --- transforms_to.csv (has response property) ---
    rels_tt = data["rel_transforms_to"]
    path = os.path.join(output_dir, "transforms_to.csv")
    print(f"  Writing {path} ...")
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            ":START_ID(Molecule)",
            ":END_ID(Molecule)",
            "response",
            ":TYPE",
        ])
        for r_hash, p_hash, response in sorted(rels_tt):
            writer.writerow([r_hash, p_hash, response, "TRANSFORMS_TO"])
    print(f"    → {len(rels_tt):,} rows")


# ============================================================================
# Main
# ============================================================================

def main():
    if len(sys.argv) < 3:
        print(f"Usage: {sys.argv[0]} <input.jsonl> <output_dir>")
        print(f"  Example: python {sys.argv[0]} reactions.jsonl ./neo4j_csv/")
        sys.exit(1)

    jsonl_path = sys.argv[1]
    output_dir = sys.argv[2]

    if not os.path.exists(jsonl_path):
        print(f"ERROR: Input file not found: {jsonl_path}")
        sys.exit(1)

    print("=" * 70)
    print("STEP 1: Scanning JSONL and collecting unique entities")
    print("=" * 70)
    data = scan_jsonl(jsonl_path)

    print()
    print("=" * 70)
    print("STEP 2: Writing node CSVs")
    print("=" * 70)
    write_node_csvs(data, output_dir)

    print()
    print("=" * 70)
    print("STEP 3: Writing relationship CSVs")
    print("=" * 70)
    write_relationship_csvs(data, output_dir)

    print()
    print("=" * 70)
    print("DONE! CSV files written to:", output_dir)
    print("=" * 70)
    print()
    print("Next step: run the bulk import:")
    print()
    print("  neo4j-admin database import full \\")
    print("      --overwrite-destination=true \\")
    print("      --skip-bad-relationships=true \\")
    print("      --skip-duplicate-nodes=true \\")
    print("      --multiline-fields=true \\")
    print("      --threads=4 \\")
    print(f"      --nodes=Molecule={output_dir}/molecules.csv \\")
    print(f"      --nodes=Reaction={output_dir}/reactions.csv \\")
    print(f"      --nodes=Paper={output_dir}/papers.csv \\")
    print(f"      --nodes=Report={output_dir}/reports.csv \\")
    print(f"      --relationships={output_dir}/is_reactant.csv \\")
    print(f"      --relationships={output_dir}/yields.csv \\")
    print(f"      --relationships={output_dir}/spectates.csv \\")
    print(f"      --relationships={output_dir}/transforms_to.csv \\")
    print(f"      --relationships={output_dir}/has_report.csv \\")
    print(f"      --relationships={output_dir}/reported_in.csv")


if __name__ == "__main__":
    main()

