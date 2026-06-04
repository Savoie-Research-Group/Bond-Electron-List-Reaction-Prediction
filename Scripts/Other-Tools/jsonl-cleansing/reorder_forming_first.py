#!/usr/bin/env python3
"""reorder_forming_first.py - Put forming bonds first in response."""

import json
import re
import argparse
from pathlib import Path

def is_forming(pair):
    """Check if pair is forming: n>1, n>2, n>3, 0>1, 0>2, 0>3"""
    return bool(re.search(r'[n0]>[123]', pair))

def reorder_response(response):
    """Put forming bonds before breaking bonds."""
    if not response or response in ('NONE', 'N|NONE'):
        return response
    
    # Handle P| prefix
    prefix = ''
    body = response
    if response.startswith('P|'):
        prefix = 'P|'
        body = response[2:]
    elif response.startswith('N|'):
        return response  # No pairs to reorder
    
    pairs = body.split(';')
    forming = [p for p in pairs if is_forming(p)]
    breaking = [p for p in pairs if not is_forming(p)]
    
    reordered = forming + breaking
    return prefix + ';'.join(reordered)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('input', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    
    with open(args.input) as f, open(args.output, 'w') as out:
        for line in f:
            ex = json.loads(line)
            ex['response'] = reorder_response(ex.get('response', ''))
            out.write(json.dumps(ex) + '\n')
    
    print(f"Reordered: {args.input} -> {args.output}")

if __name__ == '__main__':
    main()

