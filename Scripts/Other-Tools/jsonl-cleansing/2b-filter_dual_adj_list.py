#!/usr/bin/env python3
"""
2b-filter_dual_adj_list.py

Filter for dual-graph compressed adjacency list format JSONL files.
Adapted from 2-filter_adj_list.py to handle records with separate
"reactant_graph" and "product_graph" keys.

Applies filtering to BOTH graphs — if either graph fails a condition,
the entry is removed.

Filters:
  1. Metal count: Filter by number of metal/metalloid atoms
  2. Pair count: Filter by number of reactive pairs
  3. Invalid bonds: Filter examples with invalid bond orders (>3 for non-TM bonds)
  4. Invalid transitions: Filter examples with invalid bond order transitions

Usage:
    # Show statistics only
    python 2b-filter_dual_adj_list.py input.jsonl

    # Filter by metal count (1-2 metals)
    python 2b-filter_dual_adj_list.py input.jsonl --min-metals 1 --max-metals 2 -o filtered.jsonl

    # Filter by pair count
    python 2b-filter_dual_adj_list.py input.jsonl --max-pairs 4 -o filtered.jsonl

    # Filter invalid bonds in either graph
    python 2b-filter_dual_adj_list.py input.jsonl --filter-invalid-bonds -o filtered.jsonl

    # Combined filtering
    python 2b-filter_dual_adj_list.py input.jsonl --min-metals 1 --max-metals 2 --max-pairs 4 --filter-invalid-bonds -o filtered.jsonl
"""

import json
import re
import argparse
from pathlib import Path
from collections import Counter, defaultdict
from typing import List, Tuple, Dict, Optional, Set


# =============================================================================
# Element Classification — copied from 2-filter_adj_list.py
# =============================================================================

TRANSITION_METALS = {
    # 3d
    'Sc', 'Ti', 'V', 'Cr', 'Mn', 'Fe', 'Co', 'Ni', 'Cu', 'Zn',
    # 4d
    'Y', 'Zr', 'Nb', 'Mo', 'Tc', 'Ru', 'Rh', 'Pd', 'Ag', 'Cd',
    # 5d
    'La', 'Hf', 'Ta', 'W', 'Re', 'Os', 'Ir', 'Pt', 'Au', 'Hg',
    # Lanthanides
    'Ce', 'Pr', 'Nd', 'Pm', 'Sm', 'Eu', 'Gd', 'Tb', 'Dy', 'Ho', 'Er', 'Tm', 'Yb', 'Lu',
    # Actinides
    'Ac', 'Th', 'Pa', 'U', 'Np', 'Pu', 'Am',
}

ALKALI_METALS = {'Li', 'Na', 'K', 'Rb', 'Cs', 'Fr'}
ALKALINE_EARTH_METALS = {'Be', 'Mg', 'Ca', 'Sr', 'Ba', 'Ra'}
POST_TRANSITION_METALS = {'Al', 'Ga', 'In', 'Sn', 'Tl', 'Pb', 'Bi', 'Po'}
METALLOIDS = {'B', 'Si', 'Ge', 'As', 'Sb', 'Te'}

ALL_METALS = TRANSITION_METALS | ALKALI_METALS | ALKALINE_EARTH_METALS | POST_TRANSITION_METALS | METALLOIDS


def extract_element(atom_id: str) -> str:
    """Extract element symbol from atom ID like 'Fe28' -> 'Fe'"""
    atom_id = atom_id.split('/')[0]
    match = re.match(r'([A-Za-z]+)\d*', atom_id)
    return match.group(1) if match else atom_id


def is_metal(element: str) -> bool:
    return element in ALL_METALS


def is_transition_metal(element: str) -> bool:
    return element in TRANSITION_METALS


def get_metal_category(element: str) -> Optional[str]:
    if element in TRANSITION_METALS:
        return 'transition'
    elif element in ALKALI_METALS:
        return 'alkali'
    elif element in ALKALINE_EARTH_METALS:
        return 'alkaline_earth'
    elif element in POST_TRANSITION_METALS:
        return 'post_transition'
    elif element in METALLOIDS:
        return 'metalloid'
    return None


# =============================================================================
# Graph Parsing — adapted for dual-graph format
# =============================================================================

def parse_graph_string(graph_str: str) -> Tuple[Set[str], List[Tuple[str, str, int]]]:
    """
    Parse compressed adjacency list from a graph string value.

    The graph string may start with a @geometry line, followed by the
    adjacency list on the next line.

    Format: @Pd0[P2,C26]/tp
            P2/2-C13,C15,Pd0^/8,C4 C13-H14,H21,H22 ...

    Returns:
        (set of atom IDs, list of (atom1, atom2, bond_order) tuples)
    """
    atoms = set()
    bonds = []

    if not graph_str or not graph_str.strip():
        return atoms, bonds

    lines = graph_str.strip().split('\n')

    # Find the adjacency list line (skip @geometry line)
    graph_line = None
    for line in lines:
        line = line.strip()
        if line.startswith('@'):
            continue  # Skip geometry line
        if line:
            graph_line = line
            break

    if not graph_line:
        return atoms, bonds

    # Bond order symbols: ^=0 (dative), (none)=1, ==2, #=3, :N=N
    def parse_bond_order(neighbor_str: str) -> Tuple[str, int]:
        """Parse neighbor string and extract atom ID and bond order."""
        # Remove valence suffix first: C13/4 -> C13
        if '/' in neighbor_str:
            neighbor_str = neighbor_str.split('/')[0]

        # Check for bond order symbols at end
        if neighbor_str.endswith('^'):
            return neighbor_str[:-1], 0  # Dative
        elif neighbor_str.endswith('='):
            return neighbor_str[:-1], 2  # Double
        elif neighbor_str.endswith('#'):
            return neighbor_str[:-1], 3  # Triple
        elif ':' in neighbor_str:
            parts = neighbor_str.rsplit(':', 1)
            try:
                return parts[0], int(parts[1])
            except ValueError:
                return parts[0], 1
        else:
            return neighbor_str, 1  # Single (default)

    # Parse each entry in the graph line
    entries = graph_line.split()

    for entry in entries:
        if '-' in entry:
            parts = entry.split('-', 1)
            source = parts[0]
            source_atom = source.split('/')[0]
            atoms.add(source_atom)

            neighbors_str = parts[1]
            for neighbor in neighbors_str.split(','):
                neighbor = neighbor.strip()
                if not neighbor:
                    continue

                neighbor_atom, bond_order = parse_bond_order(neighbor)
                neighbor_atom = neighbor_atom.split('/')[0]
                atoms.add(neighbor_atom)
                bonds.append((source_atom, neighbor_atom, bond_order))
        else:
            atom_id = entry.split('/')[0]
            atoms.add(atom_id)

    return atoms, bonds


def parse_adj_list_from_prompt(prompt: str) -> Tuple[Set[str], List[Tuple[str, str, int]]]:
    """
    Parse compressed adjacency list from a prompt string (original format).
    Falls back to searching for 'reactant_graph:\\n' pattern.
    """
    match = re.search(r'reactant_graph:\s*\n(?:@[^\n]*\n)?([^\n]+)', prompt)
    if not match:
        return set(), []
    return parse_graph_string(match.group(0))


# =============================================================================
# Response Parsing — copied from 2-filter_adj_list.py
# =============================================================================

def parse_response_pairs(response: str) -> Tuple[int, int, int]:
    """
    Parse response and return (total_pairs, forming_pairs, breaking_pairs).

    Forming: n>1, n>2, n>3, 0>1, 0>2, 0>3
    Breaking: 1>n, 2>n, 3>n, 1>0, 2>0, 3>0
    """
    body = response.strip()

    if body.startswith('P|'):
        body = body[2:]
    elif body.startswith('N|'):
        body = body[2:]

    if body.upper() == 'NONE' or not body:
        return 0, 0, 0

    pairs = body.split(';')
    total = len([p for p in pairs if p.strip()])

    forming = len(re.findall(r'[n0]>[123]', body))
    breaking = len(re.findall(r'[123]>[n0]', body))

    return total, forming, breaking


def check_invalid_response_transitions(response: str) -> List[Tuple[str, str, str, str]]:
    """
    Check if response contains transitions with invalid bond orders (>3 for non-TM bonds).
    """
    invalid = []
    body = response.strip()

    if body.startswith('P|'):
        body = body[2:]
    elif body.startswith('N|'):
        body = body[2:]

    if body.upper() == 'NONE' or not body:
        return invalid

    pattern = r'([A-Za-z]+\d+)-([A-Za-z]+\d+):([nN0-9]+)>([nN0-9]+)'

    for match in re.finditer(pattern, body):
        a1, a2, before, after = match.groups()

        try:
            before_int = None if before.lower() == 'n' else int(before)
        except ValueError:
            before_int = None

        try:
            after_int = None if after.lower() == 'n' else int(after)
        except ValueError:
            after_int = None

        has_high_order = (before_int is not None and before_int > 3) or \
                         (after_int is not None and after_int > 3)

        if has_high_order:
            e1 = extract_element(a1)
            e2 = extract_element(a2)
            if not (is_transition_metal(e1) and is_transition_metal(e2)):
                invalid.append((a1, a2, before, after))

    return invalid


# =============================================================================
# Analysis
# =============================================================================

def analyze_graph(graph_str: str) -> Dict:
    """
    Analyze a single graph string and return stats.

    Returns dict with: atoms, bonds, metal_count, metal_categories,
                       metal_elements, invalid_bonds, has_invalid_bonds
    """
    atoms, bonds = parse_graph_string(graph_str)

    metal_count = 0
    metal_categories = Counter()
    metal_elements = []

    for atom_id in atoms:
        elem = extract_element(atom_id)
        if is_metal(elem):
            metal_count += 1
            cat = get_metal_category(elem)
            if cat:
                metal_categories[cat] += 1
            metal_elements.append(elem)

    # Check for invalid bonds (order > 3 for non-TM bonds)
    invalid_bonds = []
    for atom1, atom2, order in bonds:
        if order > 3:
            elem1 = extract_element(atom1)
            elem2 = extract_element(atom2)
            if not (is_transition_metal(elem1) and is_transition_metal(elem2)):
                invalid_bonds.append((atom1, atom2, order))

    return {
        'atoms': atoms,
        'bonds': bonds,
        'metal_count': metal_count,
        'metal_categories': dict(metal_categories),
        'metal_elements': metal_elements,
        'invalid_bonds': invalid_bonds,
        'has_invalid_bonds': len(invalid_bonds) > 0,
    }


def analyze_record(record: Dict) -> Dict:
    """
    Analyze a single record with dual-graph format.

    Supports both:
      - New format: 'reactant_graph' + 'product_graph' keys
      - Old format: 'prompt' with embedded reactant_graph
    """
    response = record.get('response', '')

    # Detect format
    is_dual = 'reactant_graph' in record and 'product_graph' in record

    if is_dual:
        r_analysis = analyze_graph(record['reactant_graph'])
        p_analysis = analyze_graph(record['product_graph'])

        # Use max metal count across both graphs (should be equal)
        metal_count = max(r_analysis['metal_count'], p_analysis['metal_count'])
        metal_categories = Counter(r_analysis['metal_categories'])
        metal_categories.update(p_analysis['metal_categories'])
        # Deduplicate: since same atoms, take reactant's element list
        metal_elements = r_analysis['metal_elements']

        # Invalid bonds: union from both graphs
        invalid_bonds = r_analysis['invalid_bonds'] + p_analysis['invalid_bonds']
        has_invalid_bonds = r_analysis['has_invalid_bonds'] or p_analysis['has_invalid_bonds']

        all_atoms = r_analysis['atoms'] | p_analysis['atoms']
        all_bonds = r_analysis['bonds'] + p_analysis['bonds']
    else:
        # Fall back to old format (prompt-based)
        prompt = record.get('prompt', '')
        atoms, bonds = parse_adj_list_from_prompt(prompt)

        metal_count = 0
        metal_categories = Counter()
        metal_elements = []

        for atom_id in atoms:
            elem = extract_element(atom_id)
            if is_metal(elem):
                metal_count += 1
                cat = get_metal_category(elem)
                if cat:
                    metal_categories[cat] += 1
                metal_elements.append(elem)

        invalid_bonds = []
        for atom1, atom2, order in bonds:
            if order > 3:
                elem1 = extract_element(atom1)
                elem2 = extract_element(atom2)
                if not (is_transition_metal(elem1) and is_transition_metal(elem2)):
                    invalid_bonds.append((atom1, atom2, order))

        has_invalid_bonds = len(invalid_bonds) > 0
        all_atoms = atoms
        all_bonds = bonds

    # Check invalid transitions in response
    invalid_transitions = check_invalid_response_transitions(response)

    # Parse response pairs
    n_pairs, n_forming, n_breaking = parse_response_pairs(response)

    return {
        'record': record,
        'atoms': all_atoms,
        'bonds': all_bonds,
        'metal_count': metal_count,
        'metal_categories': dict(metal_categories),
        'metal_elements': metal_elements,
        'n_pairs': n_pairs,
        'n_forming': n_forming,
        'n_breaking': n_breaking,
        'invalid_bonds': invalid_bonds,
        'has_invalid_bonds': has_invalid_bonds,
        'invalid_transitions': invalid_transitions,
        'has_invalid_transitions': len(invalid_transitions) > 0,
    }


# =============================================================================
# Main
# =============================================================================

def main():
    parser = argparse.ArgumentParser(
        description="Filter dual-graph compressed adjacency list JSONL files",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Show statistics only
  python 2b-filter_dual_adj_list.py input.jsonl

  # Filter by metal count
  python 2b-filter_dual_adj_list.py input.jsonl --min-metals 1 --max-metals 2 -o filtered.jsonl

  # Filter by pair count
  python 2b-filter_dual_adj_list.py input.jsonl --max-pairs 4 -o filtered.jsonl

  # Combined filtering
  python 2b-filter_dual_adj_list.py input.jsonl --min-metals 1 --max-metals 2 --max-pairs 4 --filter-invalid-bonds -o filtered.jsonl

  # Also works with old prompt-based format
  python 2b-filter_dual_adj_list.py old_format.jsonl --max-metals 2 -o filtered.jsonl
        """
    )

    parser.add_argument("input", type=Path, help="Input JSONL file")
    parser.add_argument("-o", "--output", type=Path, default=None,
                        help="Output file for filtered records")
    parser.add_argument("--outliers", type=Path, default=None,
                        help="Output file for removed records")

    # Metal filtering
    parser.add_argument("--min-metals", type=int, default=None,
                        help="Minimum number of metals")
    parser.add_argument("--max-metals", type=int, default=None,
                        help="Maximum number of metals")

    # Pair filtering
    parser.add_argument("--max-pairs", type=int, default=None,
                        help="Maximum number of reactive pairs")

    # Invalid bond filtering
    parser.add_argument("--filter-invalid-bonds", action="store_true",
                        help="Filter examples with invalid bond orders in either graph")
    parser.add_argument("--filter-invalid-transitions", action="store_true",
                        help="Filter examples with invalid bond order transitions in response")

    # Output control
    parser.add_argument("--no-stats", action="store_true",
                        help="Skip printing statistics")

    args = parser.parse_args()

    # ==========================================================================
    # Read and Analyze
    # ==========================================================================
    print(f"Analyzing: {args.input}")

    records = []
    with open(args.input) as f:
        for line_num, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
                analysis = analyze_record(record)
                analysis['line_num'] = line_num
                records.append(analysis)
            except Exception as e:
                print(f"Warning: Line {line_num}: {e}")

    if not records:
        print("No records found!")
        return

    # Detect format
    first_record = records[0]['record']
    is_dual = 'reactant_graph' in first_record and 'product_graph' in first_record
    fmt = "dual-graph" if is_dual else "prompt-based"
    print(f"Detected format: {fmt}")

    # ==========================================================================
    # Statistics
    # ==========================================================================
    if not args.no_stats:
        # Metal statistics
        metal_counts = [r['metal_count'] for r in records]
        print("\n" + "=" * 70)
        print("METAL COUNT STATISTICS")
        print("=" * 70)
        print(f"Total examples: {len(records)}")
        print(f"Min metals:     {min(metal_counts)}")
        print(f"Max metals:     {max(metal_counts)}")
        print(f"Mean metals:    {sum(metal_counts)/len(metal_counts):.2f}")

        metal_dist = Counter(metal_counts)
        print(f"\nDistribution:")
        for k in sorted(metal_dist.keys()):
            pct = 100 * metal_dist[k] / len(records)
            bar = "█" * int(50 * metal_dist[k] / max(metal_dist.values()))
            print(f"  {k:2d} metals: {metal_dist[k]:5d} ({pct:5.1f}%) {bar}")

        # Category breakdown
        category_totals = Counter()
        element_totals = Counter()
        for r in records:
            for cat, cnt in r['metal_categories'].items():
                category_totals[cat] += cnt
            for elem in r['metal_elements']:
                element_totals[elem] += 1

        print(f"\nBy category:")
        for cat, cnt in category_totals.most_common():
            print(f"  {cat:<20s}: {cnt:5d}")

        print(f"\nTop metal elements:")
        for elem, cnt in element_totals.most_common(10):
            cat = get_metal_category(elem) or 'unknown'
            print(f"  {elem:<4s} ({cat:<15s}): {cnt:5d}")

        # Pair statistics
        pair_counts = [r['n_pairs'] for r in records]
        print("\n" + "=" * 70)
        print("REACTIVE PAIRS STATISTICS")
        print("=" * 70)
        print(f"Min pairs:  {min(pair_counts)}")
        print(f"Max pairs:  {max(pair_counts)}")
        print(f"Mean pairs: {sum(pair_counts)/len(pair_counts):.2f}")
        print(f"Zero pairs: {pair_counts.count(0)} ({100*pair_counts.count(0)/len(records):.1f}%)")

        pair_dist = Counter(pair_counts)
        print(f"\nDistribution:")
        for k in sorted(pair_dist.keys()):
            pct = 100 * pair_dist[k] / len(records)
            bar = "█" * int(50 * pair_dist[k] / max(pair_dist.values()))
            print(f"  {k:2d} pairs: {pair_dist[k]:5d} ({pct:5.1f}%) {bar}")

        # Forming vs Breaking
        total_forming = sum(r['n_forming'] for r in records)
        total_breaking = sum(r['n_breaking'] for r in records)
        print(f"\nForming vs Breaking:")
        print(f"  Total forming:  {total_forming}")
        print(f"  Total breaking: {total_breaking}")
        if total_forming > 0:
            print(f"  Ratio (B/F):    {total_breaking/total_forming:.2f}")

        # Invalid bonds
        invalid_count = sum(1 for r in records if r['has_invalid_bonds'])
        print("\n" + "=" * 70)
        print("INVALID BOND ANALYSIS (in graph)")
        print("=" * 70)
        print(f"Examples with invalid bonds: {invalid_count} ({100*invalid_count/len(records):.2f}%)")

        if invalid_count > 0:
            invalid_bond_counter = Counter()
            invalid_element_pairs = Counter()

            for r in records:
                for a1, a2, order in r['invalid_bonds']:
                    invalid_bond_counter[order] += 1
                    e1, e2 = extract_element(a1), extract_element(a2)
                    pair_key = tuple(sorted([e1, e2]))
                    invalid_element_pairs[pair_key] += 1

            print(f"\nInvalid bond orders:")
            for order, count in invalid_bond_counter.most_common():
                print(f"  Order {order}: {count}")

            print(f"\nElement pairs with invalid bonds:")
            for (e1, e2), count in invalid_element_pairs.most_common(10):
                print(f"  {e1}-{e2}: {count}")

        # Invalid transitions in response
        invalid_trans_count = sum(1 for r in records if r['has_invalid_transitions'])
        print("\n" + "=" * 70)
        print("INVALID TRANSITION ANALYSIS (in response)")
        print("=" * 70)
        print(f"Examples with invalid transitions: {invalid_trans_count} ({100*invalid_trans_count/len(records):.2f}%)")

        if invalid_trans_count > 0:
            invalid_trans_orders = Counter()
            for r in records:
                for a1, a2, before, after in r['invalid_transitions']:
                    invalid_trans_orders[f"{before}>{after}"] += 1

            print(f"\nInvalid transition types:")
            for trans, count in invalid_trans_orders.most_common():
                print(f"  {trans}: {count}")

    # ==========================================================================
    # Filtering
    # ==========================================================================
    print("\n" + "=" * 70)
    print("FILTERING")
    print("=" * 70)

    # Build filter conditions
    conditions = []
    condition_names = []

    if args.min_metals is not None:
        conditions.append(lambda r: r['metal_count'] >= args.min_metals)
        condition_names.append(f"metals >= {args.min_metals}")

    if args.max_metals is not None:
        conditions.append(lambda r: r['metal_count'] <= args.max_metals)
        condition_names.append(f"metals <= {args.max_metals}")

    if args.max_pairs is not None:
        conditions.append(lambda r: r['n_pairs'] <= args.max_pairs)
        condition_names.append(f"pairs <= {args.max_pairs}")

    if args.filter_invalid_bonds:
        conditions.append(lambda r: not r['has_invalid_bonds'])
        condition_names.append("no invalid bonds (either graph)")

    if args.filter_invalid_transitions:
        conditions.append(lambda r: not r['has_invalid_transitions'])
        condition_names.append("no invalid transitions")

    if not conditions:
        print("No filters applied. Use --min-metals, --max-metals, --max-pairs, "
              "--filter-invalid-bonds, or --filter-invalid-transitions")
        filtered = records
        outliers = []
    else:
        print(f"Conditions: {' AND '.join(condition_names)}")

        filtered = []
        outliers = []

        for r in records:
            if all(cond(r) for cond in conditions):
                filtered.append(r)
            else:
                outliers.append(r)

        print(f"\nResults:")
        print(f"  Kept:    {len(filtered):5d} ({100*len(filtered)/len(records):.1f}%)")
        print(f"  Removed: {len(outliers):5d} ({100*len(outliers)/len(records):.1f}%)")

        if outliers:
            removal_reasons = Counter()

            for r in outliers:
                if args.min_metals is not None and r['metal_count'] < args.min_metals:
                    removal_reasons['below min metals'] += 1
                if args.max_metals is not None and r['metal_count'] > args.max_metals:
                    removal_reasons['above max metals'] += 1
                if args.max_pairs is not None and r['n_pairs'] > args.max_pairs:
                    removal_reasons['above max pairs'] += 1
                if args.filter_invalid_bonds and r['has_invalid_bonds']:
                    removal_reasons['invalid bonds'] += 1
                if args.filter_invalid_transitions and r['has_invalid_transitions']:
                    removal_reasons['invalid transitions'] += 1

            print(f"\n  Removal breakdown:")
            for reason, count in removal_reasons.most_common():
                print(f"    {reason}: {count}")

    # ==========================================================================
    # Write Output
    # ==========================================================================
    if args.output:
        with open(args.output, 'w') as f:
            for r in filtered:
                f.write(json.dumps(r['record'], ensure_ascii=False) + '\n')
        print(f"\nFiltered written to: {args.output} ({len(filtered)} records)")

    if args.outliers and outliers:
        with open(args.outliers, 'w') as f:
            for r in outliers:
                f.write(json.dumps(r['record'], ensure_ascii=False) + '\n')
        print(f"Outliers written to: {args.outliers} ({len(outliers)} records)")

    if not args.output and conditions:
        print(f"\nUse -o OUTPUT.jsonl to save filtered records")


if __name__ == "__main__":
    main()

