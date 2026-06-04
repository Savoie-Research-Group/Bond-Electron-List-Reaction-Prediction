#!/usr/bin/env python3
"""
C-H Activation: Hybridization Analysis
Analyzes the connectivity (sp3/sp2/sp) of:
- Carbon atoms losing hydrogen (donors)
- Atoms gaining hydrogen (acceptors)

Based on number of connected atoms:
- 4 connections = sp3
- 3 connections = sp2
- 2 connections = sp
- 1 connection = terminal
"""

import json
import re
import sys
from collections import Counter, defaultdict


def parse_reactant_graph(graph_str: str) -> dict:
    """
    Parse reactant graph into connectivity map.
    Returns: {atom_id: [list of neighbor atom_ids]}
    """
    connectivity = defaultdict(set)
    
    # Split by space to get individual atom definitions
    entries = graph_str.strip().split()
    
    for entry in entries:
        # Format: C1-H4,H8,H9,H10 or C3-H5,H6,N0/1=
        match = re.match(r'(\w+)-(.+)', entry)
        if not match:
            continue
        
        atom = match.group(1)
        neighbors_str = match.group(2)
        
        # Parse neighbors (split by comma)
        neighbors = neighbors_str.split(',')
        for neighbor in neighbors:
            # Remove bond annotations like /4=, /6, /1=, =, etc.
            # Extract just the atom ID
            neighbor_clean = re.match(r'([A-Za-z]+\d+)', neighbor)
            if neighbor_clean:
                neighbor_atom = neighbor_clean.group(1)
                connectivity[atom].add(neighbor_atom)
                connectivity[neighbor_atom].add(atom)  # Bidirectional
    
    # Convert sets to lists
    return {k: list(v) for k, v in connectivity.items()}


def parse_response(response: str) -> list:
    """Parse response to get bond changes."""
    if response.startswith('N|'):
        return []
    
    if not response.startswith('P|'):
        return []
    
    bond_changes = []
    content = response[2:]
    changes = content.split(';')
    
    for change in changes:
        if not change.strip():
            continue
        match = re.match(r'(\w+)-(\w+):(\w+)>(\w+)', change.strip())
        if match:
            atom1, atom2, before, after = match.groups()
            bond_changes.append({
                'atom1': atom1,
                'atom2': atom2,
                'before': before,
                'after': after
            })
    
    return bond_changes


def get_element(atom_id: str) -> str:
    """Extract element from atom ID (e.g., 'C1' -> 'C')"""
    match = re.match(r'([A-Za-z]+)', atom_id)
    return match.group(1) if match else ''


def analyze_file(filepath: str):
    """Analyze JSONL file for hybridization distribution."""
    
    # Track connectivity counts
    c_donor_connectivity = Counter()  # How many atoms C (losing H) is connected to
    acceptor_connectivity = Counter()  # How many atoms acceptor is connected to
    acceptor_element_connectivity = defaultdict(Counter)  # By element type
    
    # For debugging/details
    examples = []
    
    with open(filepath, 'r') as f:
        for line_num, line in enumerate(f):
            if not line.strip():
                continue
            
            entry = json.loads(line)
            prompt = entry.get('prompt', '')
            response = entry.get('response', '')
            
            # Extract reactant graph
            graph_match = re.search(r'reactant_graph:\n(.+?)(?:\n\n|$)', prompt, re.DOTALL)
            if not graph_match:
                continue
            
            graph_str = graph_match.group(1).strip()
            connectivity = parse_reactant_graph(graph_str)
            
            # Parse bond changes
            bond_changes = parse_response(response)
            if not bond_changes:
                continue
            
            # Find H transfers: C-H breaking and X-H forming
            for bc in bond_changes:
                atom1_elem = get_element(bc['atom1'])
                atom2_elem = get_element(bc['atom2'])
                
                # C-H bond breaking (C is donor)
                if bc['before'] != 'n' and bc['after'] == 'n':
                    if atom1_elem == 'C' and atom2_elem == 'H':
                        c_atom = bc['atom1']
                        num_neighbors = len(connectivity.get(c_atom, []))
                        c_donor_connectivity[num_neighbors] += 1
                    elif atom2_elem == 'C' and atom1_elem == 'H':
                        c_atom = bc['atom2']
                        num_neighbors = len(connectivity.get(c_atom, []))
                        c_donor_connectivity[num_neighbors] += 1
                
                # X-H bond forming (X is acceptor)
                if bc['before'] == 'n' and bc['after'] != 'n':
                    if atom1_elem == 'H':
                        acceptor = bc['atom2']
                    elif atom2_elem == 'H':
                        acceptor = bc['atom1']
                    else:
                        continue
                    
                    acceptor_elem = get_element(acceptor)
                    num_neighbors = len(connectivity.get(acceptor, []))
                    acceptor_connectivity[num_neighbors] += 1
                    acceptor_element_connectivity[acceptor_elem][num_neighbors] += 1
    
    # Print results
    print("=" * 70)
    print("HYBRIDIZATION ANALYSIS (Based on Connectivity)")
    print("=" * 70)
    
    # C Donor analysis
    print("\n" + "=" * 70)
    print("CARBON DONOR (C losing H) - Connectivity Distribution")
    print("=" * 70)
    print("\nConnectivity -> Hybridization mapping:")
    print("  4 neighbors = sp³ (tetrahedral)")
    print("  3 neighbors = sp² (trigonal planar)")
    print("  2 neighbors = sp  (linear)")
    print("  1 neighbor  = terminal")
    print()
    
    total_c = sum(c_donor_connectivity.values())
    if total_c > 0:
        max_count = max(c_donor_connectivity.values())
        bar_scale = 50 / max_count
        
        print(f"Total C-H activations: {total_c:,}\n")
        print("Distribution:")
        
        hybridization_labels = {4: 'sp³', 3: 'sp²', 2: 'sp', 1: 'terminal'}
        
        for num_conn in sorted(c_donor_connectivity.keys()):
            count = c_donor_connectivity[num_conn]
            pct = 100 * count / total_c
            bar_len = int(count * bar_scale)
            bar = '█' * bar_len
            label = hybridization_labels.get(num_conn, f'{num_conn}-conn')
            print(f"  {num_conn} neighbors ({label:>8}): {count:>6,} ({pct:>5.1f}%) {bar}")
    
    # Acceptor analysis
    print("\n" + "=" * 70)
    print("H ACCEPTOR (atom gaining H) - Connectivity Distribution")
    print("=" * 70)
    
    total_acc = sum(acceptor_connectivity.values())
    if total_acc > 0:
        max_count = max(acceptor_connectivity.values())
        bar_scale = 50 / max_count
        
        print(f"\nTotal H acceptances: {total_acc:,}\n")
        print("Distribution (all elements):")
        
        for num_conn in sorted(acceptor_connectivity.keys()):
            count = acceptor_connectivity[num_conn]
            pct = 100 * count / total_acc
            bar_len = int(count * bar_scale)
            bar = '█' * bar_len
            print(f"  {num_conn} neighbors: {count:>6,} ({pct:>5.1f}%) {bar}")
        
        # By element breakdown
        print("\n" + "-" * 40)
        print("Breakdown by acceptor element:")
        
        for elem in sorted(acceptor_element_connectivity.keys()):
            elem_counts = acceptor_element_connectivity[elem]
            elem_total = sum(elem_counts.values())
            print(f"\n  {elem} ({elem_total:,} total):")
            
            if elem_total > 0:
                for num_conn in sorted(elem_counts.keys()):
                    count = elem_counts[num_conn]
                    pct = 100 * count / elem_total
                    print(f"    {num_conn} neighbors: {count:>6,} ({pct:>5.1f}%)")


if __name__ == '__main__':
    if len(sys.argv) < 2:
        print("Usage: python hybridization_analysis.py <input.jsonl>")
        sys.exit(1)
    
    analyze_file(sys.argv[1])

