"""
I/O utilities for saving and loading graph datasets.

This module provides functions to:
- Load JSON/JSONL files
- Save parsed data in DGL-compatible pickle format
- Save metadata in JSON format
"""

import json
import os
import pickle
from typing import Dict, List, Any
from tqdm import tqdm


def load_json_file(file_path: str) -> List[Dict[str, Any]]:
    """
    Load JSON or JSONL file.
    
    Args:
        file_path: Path to JSON or JSONL file
        
    Returns:
        List of dictionaries, one per entry
    """
    data = []
    
    if not os.path.exists(file_path):
        print(f"File {file_path} does not exist.")
        return []
    
    try:
        if file_path.endswith('.jsonl'):
            with open(file_path, 'r') as f:
                for line in tqdm(f, desc="Loading JSONL", unit="line"):
                    line = line.strip()
                    if line:
                        data.append(json.loads(line))
        else:
            with open(file_path, 'r') as f:
                data = json.load(f)
                if not isinstance(data, list):
                    data = [data]
    except Exception as e:
        print(f"Error loading file {file_path}: {e}")
        return []
    
    return data


def save_to_dgl_format(parsed_data: List[Dict[str, Any]], output_dir: str):
    """
    Save data in DGL-compatible format.
    
    Args:
        parsed_data: List of parsed entry dictionaries
        output_dir: Directory to save pickle files
    """
    os.makedirs(output_dir, exist_ok=True)
    
    # Save each graph as a separate pickle file
    for i, entry in enumerate(tqdm(parsed_data, desc="Saving DGL format", unit="graph")):
        graph_data = {
            'node_features': entry['node_features'],
            'edge_features': entry['edge_features'],
            'src_nodes': entry['src_nodes'],
            'dst_nodes': entry['dst_nodes'],
            'node_labels': entry['node_labels'],
            'edge_labels': entry['edge_labels'],
            # Include forming/breaking pairs with transition strings
            'forming_pairs_idx': entry.get('forming_pairs_idx', []),
            'breaking_pairs_idx': entry.get('breaking_pairs_idx', []),
            'forming_pairs_ids': entry.get('forming_pairs_ids', []),
            'breaking_pairs_ids': entry.get('breaking_pairs_ids', []),
            # Include atom and bond information for visualization
            'atom_elements': entry.get('atom_elements', []),
            'atom_ids': entry.get('atom_ids', []),
            'bond_orders': entry.get('bond_orders', []),
            'raw_atoms': entry.get('raw_atoms', []),  # Full atom data
            'raw_bonds': entry.get('raw_bonds', []),  # Full bond data
            'metadata': {
                'reaction_class': entry['reaction_class'],
                'plausible_class': entry['plausible_class'],
                'num_atoms': entry['num_atoms'],
                'num_bonds': entry['num_bonds'],
                'num_reactive_atoms': entry['num_reactive_atoms'],
                'num_reactive_pairs': entry['num_reactive_pairs'],
                'forming_count': entry.get('forming_count'),
                'breaking_count': entry.get('breaking_count'),
                'source_index': entry.get('source_index'),
                'source_file': entry.get('source_file'),
            }
        }
        
        with open(os.path.join(output_dir, f'graph_{i}.pkl'), 'wb') as f:
            pickle.dump(graph_data, f, protocol=pickle.HIGHEST_PROTOCOL)
    
    # Save metadata
    metadata = {
        'total_graphs': len(parsed_data),
        'reaction_classes': list(set(entry['reaction_class'] for entry in parsed_data)),
        'graph_files': [f'graph_{i}.pkl' for i in range(len(parsed_data))]
    }
    
    with open(os.path.join(output_dir, 'metadata.json'), 'w') as f:
        json.dump(metadata, f, indent=2)
    
    print(f"DGL format data saved to: {output_dir}")


def save_to_json(parsed_data: List[Dict[str, Any]], output_file: str):
    """
    Save data to JSON format (without numpy arrays).
    
    Args:
        parsed_data: List of parsed entry dictionaries
        output_file: Path to output JSON file
    """
    # Convert to JSON-friendly format
    json_data = []
    for entry in tqdm(parsed_data, desc="Saving JSON format", unit="entry"):
        # Convert numpy arrays to lists for JSON serialization
        json_entry = {
            'reaction_class': entry['reaction_class'],
            'plausible_class': entry['plausible_class'],
            'clean_prompt': entry['clean_prompt'],
            'raw_response': entry['raw_response'],
            'num_atoms': entry['num_atoms'],
            'num_bonds': entry['num_bonds'],
            'num_reactive_atoms': entry['num_reactive_atoms'],
            'num_reactive_pairs': entry['num_reactive_pairs'],
            'schema_version': entry.get('schema_version'),
            'bond_codes_info': entry.get('bond_codes_info', ''),
            'unique_elements': entry.get('unique_elements', []),
            'element_counts': entry.get('element_counts', {}),
            'unique_bond_orders': entry.get('unique_bond_orders', []),
            'bond_order_counts': entry.get('bond_order_counts', {}),
            'reactive_atoms': entry['reactive_atoms'],
            'reactive_pairs': entry['reactive_pairs'],
            'atom_ids': entry.get('atom_ids', []),
            'atom_elements': entry.get('atom_elements', []),
            'atom_valence_electrons': entry.get('atom_valence_electrons', []),
            'bond_sources': entry.get('bond_sources', []),
            'bond_targets': entry.get('bond_targets', []),
            'bond_orders': entry.get('bond_orders', []),
            # Include transition strings in JSON output
            'breaking_pairs_ids': entry.get('breaking_pairs_ids', []),
            'forming_pairs_ids': entry.get('forming_pairs_ids', []),
            'breaking_count': entry.get('breaking_count', 0),
            'forming_count': entry.get('forming_count', 0),
        }
        json_data.append(json_entry)
    
    with open(output_file, 'w') as f:
        json.dump(json_data, f, indent=2)
    print(f"Metadata saved to JSON: {output_file}")

