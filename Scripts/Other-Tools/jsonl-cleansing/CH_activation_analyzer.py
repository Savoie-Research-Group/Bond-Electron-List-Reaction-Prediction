#!/usr/bin/env python3
"""
C-H Activation: Reactive Pairs Distribution Analyzer
Counts the number of reactive pairs (bond changes) per reaction entry.
"""

import json
import re
import sys
from collections import Counter


def count_pairs(response: str) -> int:
    """Count number of reactive pairs in a response."""
    if response.startswith('N|'):
        return 0
    
    if not response.startswith('P|'):
        return 0
    
    content = response[2:]  # Remove 'P|'
    pairs = [p.strip() for p in content.split(';') if p.strip()]
    return len(pairs)


def analyze_file(filepath: str):
    """Analyze JSONL file and print distribution."""
    pair_counts = []
    
    with open(filepath, 'r') as f:
        for line in f:
            if line.strip():
                entry = json.loads(line)
                response = entry.get('response', '')
                pair_counts.append(count_pairs(response))
    
    total = len(pair_counts)
    distribution = Counter(pair_counts)
    
    print("=" * 70)
    print("REACTIVE PAIRS DISTRIBUTION")
    print("=" * 70)
    print(f"\nTotal reactions: {total:,}\n")
    print("Distribution:")
    
    max_count = max(distribution.values())
    bar_scale = 50 / max_count  # Scale bars to max 50 chars
    
    for num_pairs in sorted(distribution.keys()):
        count = distribution[num_pairs]
        pct = 100 * count / total
        bar_len = int(count * bar_scale)
        bar = '█' * bar_len
        print(f"  {num_pairs:2d} pairs: {count:>6,} ({pct:>5.1f}%) {bar}")
    
    # Summary stats
    print("\n" + "-" * 40)
    print("Summary:")
    print(f"  Reactions with 0 pairs (negative): {distribution.get(0, 0):,}")
    print(f"  Reactions with ≥1 pairs (positive): {total - distribution.get(0, 0):,}")
    
    if pair_counts:
        non_zero = [p for p in pair_counts if p > 0]
        if non_zero:
            avg = sum(non_zero) / len(non_zero)
            print(f"  Average pairs (positive only): {avg:.2f}")


if __name__ == '__main__':
    if len(sys.argv) < 2:
        print("Usage: python reactive_pairs_distribution.py <input.jsonl>")
        sys.exit(1)
    
    analyze_file(sys.argv[1])

