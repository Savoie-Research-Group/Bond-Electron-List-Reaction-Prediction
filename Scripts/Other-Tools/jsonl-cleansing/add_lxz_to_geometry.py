#!/usr/bin/env python
"""
Add L/X/Z labels to geometry string based on adjacency list bond types.

Rules:
  - ^ (dative) → L-type
  - no ^ (covalent) → X-type
  - Z-type is rare, not handled here

Input:  @Mo24[S20,S23,S25,O26]/tet
Output: @Mo24[S20X,S23L,S25L,O26L]/tet
"""

import re
import json
import sys
from typing import Dict, Set, Tuple, Optional


def parse_adjacency_list(graph_str: str) -> Dict[str, Dict[str, bool]]:
    """
    Parse adjacency list and return dict of {atom: {neighbor: is_dative}}.
    
    Example input:
        S20/4-C21=,Mo24^ C21-C22,H28 Mo24-S23^/4,S25^/8,O26^/8
    
    Returns:
        {
            'S20': {'C21': False, 'Mo24': True},
            'Mo24': {'S23': True, 'S25': True, 'O26': True},
            ...
        }
    """
    connections = {}
    
    # Split by spaces to get each atom's connections
    # But first, remove the geometry string if present (starts with @)
    lines = graph_str.strip().split('\n')
    
    adjacency_part = []
    for line in lines:
        if line.startswith('@'):
            continue  # Skip geometry string
        adjacency_part.append(line)
    
    adjacency_str = ' '.join(adjacency_part)
    
    # Split into atom blocks
    atom_blocks = adjacency_str.split()
    
    for block in atom_blocks:
        if not block or '-' not in block:
            continue
        
        # Parse: ATOM/valence-NEIGHBOR1^,NEIGHBOR2=,... 
        # or: ATOM-NEIGHBOR1,NEIGHBOR2
        
        # Split on first '-' to get atom and neighbors
        match = re.match(r'^([A-Za-z]+\d+)(/\d+)?-(.+)$', block)
        if not match:
            continue
        
        atom_id = match.group(1)
        neighbors_str = match.group(3)
        
        if atom_id not in connections:
            connections[atom_id] = {}
        
        # Parse neighbors: N1^/4,N2=,N3
        # Remove trailing/leading whitespace and split by comma
        neighbor_parts = neighbors_str.split(',')
        
        for part in neighbor_parts:
            if not part:
                continue
            
            # Extract neighbor ID and check for ^
            # Pattern: AtomID followed by optional ^, =, #, /number
            neighbor_match = re.match(r'^([A-Za-z]+\d+)(\^)?(=|#)?(/\d+)?$', part.strip())
            if neighbor_match:
                neighbor_id = neighbor_match.group(1)
                is_dative = neighbor_match.group(2) == '^'
                
                connections[atom_id][neighbor_id] = is_dative
                
                # Add reverse connection if not exists
                if neighbor_id not in connections:
                    connections[neighbor_id] = {}
                # Reverse dative: if A-B^, then B's connection to A is also dative
                if neighbor_id not in connections or atom_id not in connections[neighbor_id]:
                    connections[neighbor_id][atom_id] = is_dative
    
    return connections


def get_metal_ligand_bonds(connections: Dict[str, Dict[str, bool]], 
                           metal_id: str) -> Dict[str, str]:
    """
    Get L/X classification for each ligand of a metal.
    
    Returns: {ligand_id: 'L' or 'X'}
    """
    ligand_types = {}
    
    # Collect all bonds to metal from both directions
    metal_bonds = {}
    
    # From metal's perspective
    if metal_id in connections:
        for neighbor, is_dative in connections[metal_id].items():
            metal_bonds[neighbor] = is_dative
    
    # From ligands' perspective (in case metal appears with ^)
    for atom, neighbors in connections.items():
        if metal_id in neighbors:
            is_dative = neighbors[metal_id]
            if atom not in metal_bonds:
                metal_bonds[atom] = is_dative
            else:
                # If either direction shows dative, it's dative
                metal_bonds[atom] = metal_bonds[atom] or is_dative
    
    # Convert to L/X
    for ligand, is_dative in metal_bonds.items():
        ligand_types[ligand] = 'L' if is_dative else 'X'
    
    return ligand_types


def extract_metal_from_geometry(geom_str: str) -> Optional[str]:
    """
    Extract metal ID from geometry string.
    
    @Mo24[S20,S23,S25,O26]/tet -> Mo24
    @Rh0{C1~C2,C3~C4}/sq -> Rh0
    """
    match = re.match(r'^@([A-Za-z]+\d+)', geom_str)
    if match:
        return match.group(1)
    return None


def extract_ligands_from_geometry(geom_str: str) -> list:
    """
    Extract ligand IDs from geometry string.
    
    @Mo24[S20,S23,S25,O26]/tet -> ['S20', 'S23', 'S25', 'O26']
    @Rh0{C1~C2,C3~C4}/sq -> ['C1', 'C2', 'C3', 'C4']
    """
    # Match [...] or {...}
    bracket_match = re.search(r'[\[{]([^\]}]+)[\]}]', geom_str)
    if not bracket_match:
        return []
    
    content = bracket_match.group(1)
    
    # Extract atom IDs (handles both A~B trans pairs and A,B,C lists)
    ligands = re.findall(r'([A-Za-z]+\d+)', content)
    return ligands


def add_lxz_to_geometry(geom_str: str, ligand_types: Dict[str, str]) -> str:
    """
    Add L/X/Z labels to ligands in geometry string.
    
    @Mo24[S20,S23,S25,O26]/tet -> @Mo24[S20X,S23L,S25L,O26L]/tet
    @Rh0{C1~C2,C3~C4}/sq -> @Rh0{C1L~C2X,C3X~C4X}/sq
    """
    result = geom_str
    
    # Sort by length descending to avoid replacing substrings
    # e.g., replace C10 before C1
    for ligand in sorted(ligand_types.keys(), key=len, reverse=True):
        lxz = ligand_types[ligand]
        
        # Replace ligand with ligand+type in geometry context
        # Be careful to only replace within brackets, not arbitrary places
        # Pattern: ligand followed by ~, ,, ], or }
        pattern = rf'({ligand})([~,\]\}}])'
        replacement = rf'\1{lxz}\2'
        result = re.sub(pattern, replacement, result)
    
    return result


def process_prompt(prompt_text: str) -> str:
    """
    Process a full prompt and add L/X labels to geometry string.
    """
    lines = prompt_text.strip().split('\n')
    
    # Find geometry string and graph
    geom_line_idx = None
    geom_str = None
    graph_lines = []
    
    for i, line in enumerate(lines):
        if line.startswith('@'):
            geom_line_idx = i
            geom_str = line
        elif geom_line_idx is not None:
            graph_lines.append(line)
        elif 'reactant_graph:' in line:
            continue
        elif '-' in line and any(c.isalpha() for c in line):
            # Likely part of adjacency list
            graph_lines.append(line)
    
    if not geom_str:
        return prompt_text  # No geometry string found
    
    # Parse adjacency list
    graph_str = '\n'.join(graph_lines)
    connections = parse_adjacency_list(graph_str)
    
    # Get metal ID
    metal_id = extract_metal_from_geometry(geom_str)
    if not metal_id:
        return prompt_text
    
    # Get L/X for each ligand
    ligand_types = get_metal_ligand_bonds(connections, metal_id)
    
    # Add L/X to geometry string
    new_geom = add_lxz_to_geometry(geom_str, ligand_types)
    
    # Replace in original prompt
    result = prompt_text.replace(geom_str, new_geom)
    
    return result


def process_jsonl_entry(entry: dict) -> dict:
    """
    Process a single JSONL entry and update the prompt.
    """
    if 'prompt' not in entry:
        return entry
    
    entry['prompt'] = process_prompt(entry['prompt'])
    return entry


def main():
    """
    Process JSONL from stdin or file argument.
    """
    if len(sys.argv) > 1:
        input_file = sys.argv[1]
        with open(input_file, 'r') as f:
            lines = f.readlines()
    else:
        lines = sys.stdin.readlines()
    
    for line in lines:
        line = line.strip()
        if not line:
            continue
        
        try:
            entry = json.loads(line)
            updated = process_jsonl_entry(entry)
            print(json.dumps(updated, ensure_ascii=False))
        except json.JSONDecodeError:
            # Not JSON, try processing as raw text
            print(process_prompt(line))


# ============================================================================
# Testing
# ============================================================================

def test():
    """Test with example cases."""
    
    # Test 1: Simple case
    test1 = """@Mo24[S20,S23,S25,O26]/tet
S20/4-C21=,Mo24^ C21-C22,H28 Mo24-S23^/4,S25^/8,O26^/8 C22-S23=,H29"""
    
    print("Test 1:")
    print("Input:", test1.split('\n')[0])
    result1 = process_prompt(test1)
    print("Output:", result1.split('\n')[0])
    print()
    
    # Test 2: With trans pairs
    test2 = """@Cu7{O6~C12,O8~O18}/sq
O6-Cu7^/9 Cu7-O8^,C12,O18/4"""
    
    print("Test 2:")
    print("Input:", test2.split('\n')[0])
    result2 = process_prompt(test2)
    print("Output:", result2.split('\n')[0])
    print()
    
    # Test 3: Cp ring case
    test3 = """@Rh0[C1,C2,C3,C5,C7,N48,C60,C61]/tet
Rh0/3-C1^,C2^,C3^,C4^,C5^/2,C7,N48^/4,C60,C61"""
    
    print("Test 3:")
    print("Input:", test3.split('\n')[0])
    result3 = process_prompt(test3)
    print("Output:", result3.split('\n')[0])
    print()
    
    # Test 4: Full prompt
    test4 = """You are a computational chemist.
reactant_graph:
@Mo24[S20,S23,S25,O26]/tet
C9-C8,N10/4 S20/4-C21=,Mo24^ Mo24-S23^/4,S25^/8,O26^/8"""
    
    print("Test 4 (full prompt):")
    print("Input geom:", "@Mo24[S20,S23,S25,O26]/tet")
    result4 = process_prompt(test4)
    # Extract geometry line
    for line in result4.split('\n'):
        if line.startswith('@'):
            print("Output geom:", line)
    print()


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--test":
        test()
    else:
        main()

