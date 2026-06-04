#!/usr/bin/env python3
"""
balance_forming_breaking.py

Upsample examples with forming bonds to balance the dataset.
"""

import json
import re
import argparse
from pathlib import Path
from collections import Counter

def count_transitions(response):
    """Count forming and breaking transitions."""
    forming = len(re.findall(r'[n0]>[123]', response))
    breaking = len(re.findall(r'[123]>[n0]', response))
    return forming, breaking

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('input', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--target-ratio', type=float, default=1.0,
                        help='Target forming:breaking ratio (default: 1.0 = equal)')
    parser.add_argument('--max-copies', type=int, default=3,
                        help='Max copies of any single example')
    args = parser.parse_args()
    
    # Load and analyze
    examples = []
    total_forming = 0
    total_breaking = 0
    
    with open(args.input) as f:
        for line in f:
            ex = json.loads(line)
            forming, breaking = count_transitions(ex.get('response', ''))
            examples.append((ex, forming, breaking))
            total_forming += forming
            total_breaking += breaking
    
    print(f"Original distribution:")
    print(f"  Forming:  {total_forming}")
    print(f"  Breaking: {total_breaking}")
    print(f"  Ratio:    {total_breaking/total_forming:.2f}x more breaking")
    
    # Calculate how much to upsample forming
    current_ratio = total_forming / total_breaking if total_breaking > 0 else 1
    target_ratio = args.target_ratio
    
    # Upsample examples with forming bonds
    balanced = []
    new_forming = 0
    new_breaking = 0
    
    for ex, forming, breaking in examples:
        balanced.append(ex)
        new_forming += forming
        new_breaking += breaking
        
        # Add extra copies for forming-heavy examples
        if forming > 0:
            # More copies for examples with more forming bonds
            copies = min(args.max_copies - 1, forming)
            for _ in range(copies):
                balanced.append(ex)
                new_forming += forming
                new_breaking += breaking
    
    print(f"\nBalanced distribution:")
    print(f"  Forming:  {new_forming}")
    print(f"  Breaking: {new_breaking}")
    print(f"  Ratio:    {new_breaking/new_forming:.2f}x more breaking")
    print(f"  Examples: {len(examples)} -> {len(balanced)}")
    
    # Shuffle
    import random
    random.shuffle(balanced)
    
    # Write
    with open(args.output, 'w') as f:
        for ex in balanced:
            f.write(json.dumps(ex) + '\n')
    
    print(f"\nWritten to: {args.output}")

if __name__ == '__main__':
    main()

