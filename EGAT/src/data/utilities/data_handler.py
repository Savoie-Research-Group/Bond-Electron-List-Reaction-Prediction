import json
import re
from typing import Dict, Any

def extract_reaction_class(prompt: str) -> str:
    """Extract reaction class from the prompt text."""
    match = re.search(r'REACTION_CLASS \(TARGET\): (\w+)', prompt)
    return match.group(1) if match else "Unknown"

def parse_graph_json(graph_json_str: str) -> Dict[str, Any]:
    """Parse the graph JSON string from the prompt."""
    try:
        return json.loads(graph_json_str)
    except json.JSONDecodeError:
        return {}

def parse_response(response_str: str) -> Dict[str, Any]:
    """Parse the response JSON string."""
    try:
        return json.loads(response_str)
    except json.JSONDecodeError:
        return {}

def extract_clean_prompt(prompt: str) -> str:
    """Extract only the relevant parts of the prompt, skipping the intro text."""
    clean_prompt = re.sub(r'^You are a computational chemist\.\s*', '', prompt)
    clean_prompt = re.sub(r'^Predict reactive site pairs based on the reaction class and reactant graph\.\s*', '', clean_prompt)
    return clean_prompt.strip()
