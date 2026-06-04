#!/usr/bin/env python3
"""
example_usage.py

Example showing how to convert BEM to LLM format for reaction prediction.

This demonstrates the typical workflow:
1. Define or load a BEM matrix
2. Convert to compressed adjacency format
3. Generate LLM prompt/JSONL
"""

import numpy as np
import json
from bem_converter import (
    bem_to_compressed, 
    create_llm_prompt, 
    create_jsonl_entry,
    parse_response
)

def example_basic():
    """Basic example: Convert a simple BEM to LLM format."""
    print("=" * 60)
    print("Example 1: Basic BEM Conversion")
    print("=" * 60)
    
    # Example: Acetaldehyde (CH3-CHO)
    # Atoms: C0, C1, O2, H3, H4, H5, H6
    bem = np.array([
        [0, 1, 0, 1, 1, 1, 0],  # C0: bonded to C1, H3, H4, H5
        [1, 0, 2, 0, 0, 0, 1],  # C1: bonded to C0, O2(double), H6
        [0, 2, 0, 0, 0, 0, 0],  # O2: double bond to C1
        [1, 0, 0, 0, 0, 0, 0],  # H3: bonded to C0
        [1, 0, 0, 0, 0, 0, 0],  # H4: bonded to C0
        [1, 0, 0, 0, 0, 0, 0],  # H5: bonded to C0
        [0, 1, 0, 0, 0, 0, 0],  # H6: bonded to C1
    ])
    elements = ['C', 'C', 'O', 'H', 'H', 'H', 'H']
    
    # Convert to compressed format
    graph = bem_to_compressed(bem, elements)
    print(f"Compressed graph: {graph}")
    
    # Create JSONL entry
    entry = create_jsonl_entry(graph, source="acetaldehyde")
    print(f"\nJSONL entry:")
    print(json.dumps(entry, indent=2))
    return entry


def example_with_metals():
    """Example with transition metals and dative bonds."""
    print("\n" + "=" * 60)
    print("Example 2: Metal Complex with Dative Bonds")
    print("=" * 60)
    
    # Example: Simple metal-ligand complex
    # Fe-O complex with dative bond
    bem = np.array([
        [0, 0, 1, 1, 0],  # Fe0: dative to O2, single to N3
        [0, 0, 0, 1, 1],  # C1: single to N3, single to H4
        [0, 0, 0, 0, 0],  # O2: dative from Fe0 (stored as 0 for dative)
        [1, 1, 0, 0, 0],  # N3: from Fe0, from C1
        [0, 1, 0, 0, 0],  # H4: from C1
    ])
    elements = ['Fe', 'C', 'O', 'N', 'H']
    
    # For dative bonds, we set the bond order to 0 in the conversion
    # Let's modify to show the dative bond properly
    bem_with_dative = np.array([
        [0, 0, 0, 1, 0],  # Fe0: dative (0) to O2, single to N3
        [0, 0, 0, 1, 1],  # C1: single to N3, single to H4
        [0, 0, 0, 0, 0],  # O2: dative from Fe0 
        [1, 1, 0, 0, 0],  # N3: from Fe0, from C1
        [0, 1, 0, 0, 0],  # H4: from C1
    ])
    
    # Note: In YARP BEM, dative bonds might be represented differently
    # This is a simplified example
    graph = bem_to_compressed(bem_with_dative, elements)
    print(f"Compressed graph: {graph}")
    
    entry = create_jsonl_entry(graph, source="metal_complex")
    print(f"\nJSONL entry (truncated):")
    print(json.dumps(entry, indent=2)[:500])


def example_batch_processing():
    """Example: Process multiple molecules to JSONL file."""
    print("\n" + "=" * 60)
    print("Example 3: Batch Processing")
    print("=" * 60)
    
    molecules = [
        {
            'name': 'ethene',
            'bem': np.array([
                [0, 2, 1, 1, 0, 0],
                [2, 0, 0, 0, 1, 1],
                [1, 0, 0, 0, 0, 0],
                [1, 0, 0, 0, 0, 0],
                [0, 1, 0, 0, 0, 0],
                [0, 1, 0, 0, 0, 0],
            ]),
            'elements': ['C', 'C', 'H', 'H', 'H', 'H'],
        },
        {
            'name': 'formaldehyde',
            'bem': np.array([
                [0, 2, 1, 1],
                [2, 0, 0, 0],
                [1, 0, 0, 0],
                [1, 0, 0, 0],
            ]),
            'elements': ['C', 'O', 'H', 'H'],
        },
    ]
    
    entries = []
    for mol in molecules:
        graph = bem_to_compressed(mol['bem'], mol['elements'])
        entry = create_jsonl_entry(graph, source=mol['name'])
        entries.append(entry)
        print(f"{mol['name']}: {graph}")
    
    # Save to JSONL
    output_file = 'batch_predictions.jsonl'
    with open(output_file, 'w') as f:
        for entry in entries:
            f.write(json.dumps(entry, ensure_ascii=False) + '\n')
    print(f"\nSaved {len(entries)} entries to {output_file}")


def example_parse_response():
    """Example: Parse LLM response to extract bond changes."""
    print("\n" + "=" * 60)
    print("Example 4: Parse LLM Response")
    print("=" * 60)
    
    # Simulated LLM response
    response = "C0-O1:n>1;C2-C3:1>n;Fe4-N5:n>1"
    
    print(f"LLM Response: {response}")
    print("\nParsed bond changes:")
    
    changes = parse_response(response)
    for change in changes:
        before = 'none' if change['before'] is None else change['before']
        after = 'none' if change['after'] is None else change['after']
        
        action = ""
        if change['is_forming']:
            action = " (FORMING)"
        elif change['is_breaking']:
            action = " (BREAKING)"
        
        print(f"  {change['atom1']}-{change['atom2']}: {before} → {after}{action}")


def example_with_yarp():
    """Example: Using with YARP (requires metal_ligand package)."""
    print("\n" + "=" * 60)
    print("Example 5: Integration with YARP")
    print("=" * 60)
    
    print("""
# This example shows how to use with YARP
# Requires: metal_ligand package

import sys
sys.path.append('/home/li1724/metal_ligand_pkg_clean/')
from metal_ligand.yarp_helpers import silent_yarpecule
import numpy as np
from bem_converter import bem_to_compressed, create_jsonl_entry

# Load molecule
xyz_file = 'molecule.xyz'
charge = 0

# Generate BEM using YARP
y = silent_yarpecule(xyz_file, charge=charge, canon=False)
bem = y.bond_mats[0].astype(np.int32)

# Read elements from XYZ
with open(xyz_file) as f:
    lines = f.readlines()
    n_atoms = int(lines[0])
    elements = [l.split()[0] for l in lines[2:2+n_atoms]]

# Convert to LLM format
graph = bem_to_compressed(bem, elements)
entry = create_jsonl_entry(graph, source=xyz_file)

# Save
with open('prediction_input.jsonl', 'w') as f:
    f.write(json.dumps(entry) + '\\n')
""")


if __name__ == '__main__':
    example_basic()
    example_with_metals()
    example_batch_processing()
    example_parse_response()
    example_with_yarp()
    
    print("\n" + "=" * 60)
    print("All examples completed!")
    print("=" * 60)

