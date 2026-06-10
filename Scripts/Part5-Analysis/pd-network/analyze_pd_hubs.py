#!/usr/bin/env python3
"""
analyze_pd_hubs.py
==================
Analyze the degree distribution of molecular species in the Pd knowledge graph
and report the top hub molecules that dominate network connectivity.

Two analysis modes:

  basic     -- requires only pd_nodes.csv + pd_edges.csv with columns
               (id, formula, degree) and (src, dst, status).

  bel       -- additionally accepts a hub_results.csv exported from a
               Cypher query against Neo4j, with columns
               (hash, formula, atoms, heavy_atoms, bel_graph, degree).
               Parses the BEL graph string to interpret each hub's
               coordination state and bond pattern.

Usage:
    python analyze_pd_hubs.py basic --nodes pd_nodes.csv --edges pd_edges.csv
    python analyze_pd_hubs.py bel --hub-results hub_results.csv
"""

import argparse
import csv
import re
import statistics
from collections import Counter


# =============================================================================
# Basic analysis (no BEL parsing required)
# =============================================================================

def load_nodes(path):
    nodes = []
    with open(path) as f:
        for row in csv.DictReader(f, skipinitialspace=True):
            nodes.append({
                "id": row["id"].strip('"'),
                "formula": row["formula"].strip('"'),
                "degree": int(row["degree"]),
            })
    return nodes


def load_edges(path):
    status_counts = Counter()
    with open(path) as f:
        for row in csv.DictReader(f, skipinitialspace=True):
            status_counts[row["status"].strip('"').lower()] += 1
    return status_counts


def report_basic(nodes, edges_by_status, top_n=20):
    total_nodes = len(nodes)
    total_degree = sum(n["degree"] for n in nodes)

    print(f"\n=== Pd knowledge graph summary ===")
    print(f"  Molecules:       {total_nodes:>10,}")
    print(f"  Sum of degrees:  {total_degree:>10,}")

    print(f"\n=== Edges by provenance status ===")
    total_edges = sum(edges_by_status.values())
    for s, c in edges_by_status.most_common():
        print(f"  {s:<14} {c:>10,}  ({100*c/total_edges:5.1f}%)")
    print(f"  {'TOTAL':<14} {total_edges:>10,}")

    top_nodes = sorted(nodes, key=lambda n: -n["degree"])[:top_n]
    print(f"\n=== Top-{top_n} hubs (by WL-hash identity) ===")
    print(f"{'rank':>4}  {'formula':<14}  {'degree':>8}  {'%_sum':>7}")
    for i, n in enumerate(top_nodes, 1):
        pct = 100 * n["degree"] / total_degree
        print(f"{i:>4}  {n['formula']:<14}  {n['degree']:>8,}  {pct:>6.2f}%")

    print(f"\n=== Cumulative share of total-degree ===")
    sorted_nodes = sorted(nodes, key=lambda n: -n["degree"])
    for target in [1, 3, 5, 10, 20, 50, 100]:
        s = sum(n["degree"] for n in sorted_nodes[:target])
        print(f"  Top {target:>3}  =  {100*s/total_degree:6.2f}% of total connectivity")

    by_formula = Counter()
    formula_isomer_count = Counter()
    for n in nodes:
        by_formula[n["formula"]] += n["degree"]
        formula_isomer_count[n["formula"]] += 1

    print(f"\n=== Top-{top_n} hubs (aggregated by formula) ===")
    print(f"{'rank':>4}  {'formula':<14}  {'agg_degree':>10}  {'isomers':>8}")
    for i, (f, d) in enumerate(by_formula.most_common(top_n), 1):
        iso = formula_isomer_count[f]
        print(f"{i:>4}  {f:<14}  {d:>10,}  {iso:>8}")

    degs = [n["degree"] for n in nodes]
    print(f"\n=== Degree distribution ===")
    print(f"  min:     {min(degs)}")
    print(f"  median:  {statistics.median(degs):.1f}")
    print(f"  mean:    {statistics.mean(degs):.1f}")
    print(f"  max:     {max(degs):,}")
    for threshold in [1, 5, 10, 100, 1000, 10000]:
        if threshold == 1:
            n = sum(1 for d in degs if d == 1)
            label = "deg == 1"
        else:
            n = sum(1 for d in degs if d >= threshold)
            label = f"deg >= {threshold}"
        print(f"  nodes with {label:<14} {n:>10,}  ({100*n/total_nodes:5.2f}%)")

    print(f"\n=== Formula diversity ===")
    print(f"  Distinct formulas:              {len(by_formula):>10,}")
    n_multi = sum(1 for v in formula_isomer_count.values() if v > 1)
    print(f"  Formulas with multiple isomers: {n_multi:>10,}")
    print(f"  Max isomers for single formula: {max(formula_isomer_count.values()):>10,}")


# =============================================================================
# BEL-aware analysis
# =============================================================================
#
# BEL serialization (as observed in this knowledge graph):
#   atoms are tagged like 'C0', 'H42', 'Pd15'
#   '/N' suffix on an atom denotes a valence/charge/H-count marker, e.g.
#     'O41/4'  → oxygen with valence-4 marker (typical for neutral water O)
#     'Pd15^/9' → Pd with dative-bond marker '^' and valence-9 marker
#   bond syntax: 'A-B,C,D' means A is single-bonded to B, C, D
#                'A=B' or 'A,B='  means double bond between A and B
#                'A#B'    means triple bond
#   space-separated entries are atom-centric

ATOM_TOKEN_RE = re.compile(r'([A-Z][a-z]?)(\d+)(\^?)(?:/(\d+))?')

METAL_SET = {"Pd", "Ni", "Pt", "Rh", "Ir", "Cu", "Ag", "Au",
             "Fe", "Co", "Ru", "Mn", "Zn", "Cr", "V", "Ti", "Mo", "W"}


def parse_bel_atoms_with_markers(bel_graph):
    """
    Returns a list of dicts (one per atom mentioned in the graph) with
    keys: elem, idx, dative, val_marker.
    """
    atoms = []
    for elem, idx, dat, val in ATOM_TOKEN_RE.findall(bel_graph):
        atoms.append({
            "elem": elem,
            "idx": int(idx),
            "dative": (dat == "^"),
            "val_marker": int(val) if val else None,
        })
    return atoms


def metal_coordination_summary(bel_graph):
    """
    For each metal atom, return its neighbor list extracted from the
    atom-centric BEL entries.
    """
    summaries = []
    for entry in bel_graph.split():
        m = ATOM_TOKEN_RE.match(entry)
        if not m:
            continue
        elem = m.group(1)
        if elem not in METAL_SET:
            continue
        rest = entry[m.end():].lstrip("-,")
        neighbors = [n for n in re.split(r"[,]", rest) if n]
        clean_neighbors = []
        for nb in neighbors:
            mm = ATOM_TOKEN_RE.match(nb)
            if mm:
                clean_neighbors.append(mm.group(1) + mm.group(2))
        summaries.append({
            "metal": f"{elem}{m.group(2)}",
            "dative": (m.group(3) == "^"),
            "val_marker": int(m.group(4)) if m.group(4) else None,
            "neighbors": clean_neighbors,
        })
    return summaries


def interpret_hash(formula, bel_graph, degree):
    """
    One-line chemistry interpretation of a single WL-hash.
    """
    parts = [f"deg={degree}"]
    summaries = metal_coordination_summary(bel_graph)
    if summaries:
        for s in summaries:
            elem_counts = Counter()
            for nb in s["neighbors"]:
                mm = re.match(r"([A-Z][a-z]?)", nb)
                if mm:
                    elem_counts[mm.group(1)] += 1
            elem_str = ",".join(f"{e}{c}" if c > 1 else e
                                 for e, c in sorted(elem_counts.items()))
            val = s["val_marker"]
            dat = "(dat)" if s["dative"] else ""
            parts.append(f"{s['metal'][:3]}{dat}/v{val}: bonded to {elem_str}")
    else:
        atoms = parse_bel_atoms_with_markers(bel_graph)
        elems = Counter(a["elem"] for a in atoms)
        elem_str = ",".join(f"{e}{c}" if c > 1 else e
                             for e, c in sorted(elems.items()))
        key_atoms = [a for a in atoms if a["elem"] != "H"]
        val_summary = ",".join(
            f"{a['elem']}{a['idx']}/v{a['val_marker']}"
            for a in key_atoms if a["val_marker"] is not None)
        if val_summary:
            parts.append(f"valence markers: {val_summary}")
        parts.append(f"atoms: {elem_str}")
    return "; ".join(parts)


def report_bel(hub_csv_path, top_n=10):
    rows = []
    with open(hub_csv_path) as f:
        # The CSV may contain multiple Cypher-result blocks separated by
        # repeated header rows. Walk line-by-line, re-detect the header
        # whenever it changes, and only collect rows that have a parseable
        # bel_graph + degree.
        current_header = None
        reader = csv.reader(f, skipinitialspace=True)
        for raw in reader:
            row = [c.strip(' "') for c in raw]
            if not row or all(not c for c in row):
                continue
            # Heuristic: if the first cell is a known column-name token,
            # treat this row as a new header.
            if row[0].lower() in ("hash", "neutral_hash", "formula"):
                current_header = [c.lower().strip() for c in row]
                continue
            if current_header is None:
                continue
            d = dict(zip(current_header, row))
            # Find the bel_graph and degree fields
            graph_field = (d.get("bel_graph")
                           or d.get("graph")
                           or d.get("neutral_graph")
                           or d.get("anion_graph"))
            deg_str = (d.get("degree")
                       or d.get("deg_neutral")
                       or d.get("deg_anion"))
            if not graph_field or not deg_str:
                continue
            try:
                degree = int(deg_str)
            except ValueError:
                continue
            rows.append({
                "hash": (d.get("hash") or d.get("neutral_hash")
                         or d.get("anion_hash") or ""),
                "formula": d.get("formula", ""),
                "bel_graph": graph_field,
                "degree": degree,
            })

    print(f"\n=== BEL-aware hub interpretation ({len(rows)} rows) ===\n")
    for r in rows[:top_n]:
        interp = interpret_hash(r["formula"], r["bel_graph"], r["degree"])
        print(f"hash={r['hash'][:12]}...  formula={r['formula']:<14}")
        print(f"  graph: {r['bel_graph'][:120]}"
              f"{'...' if len(r['bel_graph'])>120 else ''}")
        print(f"  → {interp}")
        print()


# =============================================================================
# CLI
# =============================================================================

def main():
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    sub = p.add_subparsers(dest="mode", required=True)

    pb = sub.add_parser("basic", help="basic statistics from CSV")
    pb.add_argument("--nodes", default="pd_nodes.csv")
    pb.add_argument("--edges", default="pd_edges.csv")
    pb.add_argument("--top", type=int, default=20)

    pa = sub.add_parser("bel", help="BEL-aware interpretation")
    pa.add_argument("--hub-results", required=True,
                    help="CSV from hub_inspection_queries.cypher")
    pa.add_argument("--top", type=int, default=10)

    args = p.parse_args()

    if args.mode == "basic":
        nodes = load_nodes(args.nodes)
        edges = load_edges(args.edges)
        report_basic(nodes, edges, top_n=args.top)
    elif args.mode == "bel":
        report_bel(args.hub_results, top_n=args.top)


if __name__ == "__main__":
    main()
