#!/usr/bin/env python3
"""
C-H Activation: Reactive Pairs Distribution with Breaking/Forming Analysis
Counts the number of reactive pairs per reaction AND analyzes the
breakdown of bond breaking vs bond forming.
"""

import json
import re
import sys
from collections import Counter, defaultdict


def parse_pairs(response: str) -> list:
    """
    Parse response and return list of (atom1, atom2, before, after) tuples.
    """
    if response.startswith('N|'):
        return []
    
    if not response.startswith('P|'):
        return []
    
    content = response[2:]  # Remove 'P|'
    pairs = []
    
    for part in content.split(';'):
        part = part.strip()
        if not part:
            continue
        # Format: C1-H4:1>n
        match = re.match(r'(\w+)-(\w+):(\w+)>(\w+)', part)
        if match:
            atom1, atom2, before, after = match.groups()
            pairs.append((atom1, atom2, before.lower(), after.lower()))
    
    return pairs


def classify_pair(before: str, after: str) -> str:
    """
    Classify a pair as 'break' or 'form' based on bond order change.
    - break: going from bonded (1,2,3) to not bonded (n,0)
    - form: going from not bonded (n,0) to bonded (1,2,3)
    """
    bonded = {'1', '2', '3'}
    not_bonded = {'n', '0', 'nan'}
    
    before_bonded = before in bonded
    after_bonded = after in bonded
    
    if before_bonded and not after_bonded:
        return 'break'
    elif not before_bonded and after_bonded:
        return 'form'
    else:
        return 'other'


def analyze_file(filepath: str):
    """Analyze JSONL file for reactive pairs distribution with break/form details."""
    
    # Track total pairs distribution
    pair_counts = []
    
    # Track (num_pairs, num_break, num_form) combinations
    detailed_counts = Counter()
    
    # Track specific patterns for each pair count
    patterns_by_count = defaultdict(Counter)
    
    with open(filepath, 'r') as f:
        for line in f:
            if line.strip():
                entry = json.loads(line)
                response = entry.get('response', '')
                pairs = parse_pairs(response)
                
                num_pairs = len(pairs)
                pair_counts.append(num_pairs)
                
                # Count breaking and forming
                num_break = 0
                num_form = 0
                num_other = 0
                
                for atom1, atom2, before, after in pairs:
                    kind = classify_pair(before, after)
                    if kind == 'break':
                        num_break += 1
                    elif kind == 'form':
                        num_form += 1
                    else:
                        num_other += 1
                
                detailed_counts[(num_pairs, num_break, num_form, num_other)] += 1
                
                # Create pattern string
                if num_pairs > 0:
                    pattern = f"{num_break}B-{num_form}F"
                    if num_other > 0:
                        pattern += f"-{num_other}O"
                    patterns_by_count[num_pairs][pattern] += 1
    
    total = len(pair_counts)
    distribution = Counter(pair_counts)
    
    # Print overall distribution
    print("=" * 70)
    print("REACTIVE PAIRS DISTRIBUTION")
    print("=" * 70)
    print(f"\nTotal reactions: {total:,}\n")
    print("Distribution:")
    
    max_count = max(distribution.values())
    bar_scale = 50 / max_count
    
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
    
    non_zero = [p for p in pair_counts if p > 0]
    if non_zero:
        avg = sum(non_zero) / len(non_zero)
        print(f"  Average pairs (positive only): {avg:.2f}")
    
    # Detailed breaking/forming analysis
    print("\n" + "=" * 70)
    print("BREAKING/FORMING ANALYSIS BY PAIR COUNT")
    print("(B = Breaking bonds, F = Forming bonds, O = Other)")
    print("=" * 70)
    
    for num_pairs in sorted(patterns_by_count.keys()):
        patterns = patterns_by_count[num_pairs]
        subtotal = sum(patterns.values())
        
        print(f"\n{num_pairs} pairs ({subtotal:,} reactions):")
        print("-" * 50)
        
        # Sort patterns by count descending
        for pattern, count in sorted(patterns.items(), key=lambda x: -x[1]):
            pct = 100 * count / subtotal
            bar_len = int(50 * count / subtotal)
            bar = '█' * bar_len
            
            # Parse pattern to give description
            parts = pattern.split('-')
            num_b = int(parts[0].replace('B', ''))
            num_f = int(parts[1].replace('F', ''))
            
            if num_b == num_f:
                desc = "(balanced)"
            elif num_b > num_f:
                desc = "(more breaking)"
            else:
                desc = "(more forming)"
            
            # Flag unusual patterns
            flag = ""
            if num_pairs > 0:
                if num_b == 0:
                    flag = " ⚠️ NO BREAKING"
                elif num_f == 0:
                    flag = " ⚠️ NO FORMING"
            
            print(f"  {pattern:>10}: {count:>6,} ({pct:>5.1f}%) {bar} {desc}{flag}")
    
    # Special analysis for unusual patterns
    print("\n" + "=" * 70)
    print("UNUSUAL PATTERNS SUMMARY")
    print("(Reactions with only breaking or only forming)")
    print("=" * 70)
    
    only_breaking = 0
    only_forming = 0
    only_breaking_details = Counter()
    only_forming_details = Counter()
    
    for (num_pairs, num_break, num_form, num_other), count in detailed_counts.items():
        if num_pairs == 0:
            continue
        if num_form == 0 and num_break > 0:
            only_breaking += count
            only_breaking_details[num_pairs] += count
        if num_break == 0 and num_form > 0:
            only_forming += count
            only_forming_details[num_pairs] += count
    
    positive_total = total - distribution.get(0, 0)
    
    print(f"\nReactions with ONLY BREAKING (no forming):")
    print(f"  Total: {only_breaking:,} ({100*only_breaking/positive_total:.2f}% of positive)")
    for np in sorted(only_breaking_details.keys()):
        print(f"    {np} pairs: {only_breaking_details[np]:,}")
    
    print(f"\nReactions with ONLY FORMING (no breaking):")
    print(f"  Total: {only_forming:,} ({100*only_forming/positive_total:.2f}% of positive)")
    for np in sorted(only_forming_details.keys()):
        print(f"    {np} pairs: {only_forming_details[np]:,}")
    
    # Balanced vs unbalanced
    print("\n" + "=" * 70)
    print("BALANCE ANALYSIS")
    print("=" * 70)
    
    balanced = 0
    unbalanced = 0
    
    for (num_pairs, num_break, num_form, num_other), count in detailed_counts.items():
        if num_pairs == 0:
            continue
        if num_break == num_form:
            balanced += count
        else:
            unbalanced += count
    
    print(f"\nBalanced reactions (equal breaking and forming):")
    print(f"  Total: {balanced:,} ({100*balanced/positive_total:.1f}% of positive)")
    
    print(f"\nUnbalanced reactions:")
    print(f"  Total: {unbalanced:,} ({100*unbalanced/positive_total:.1f}% of positive)")
    
    # Common patterns summary
    print("\n" + "=" * 70)
    print("MOST COMMON PATTERNS (Top 10)")
    print("=" * 70)
    
    all_patterns = Counter()
    for (num_pairs, num_break, num_form, num_other), count in detailed_counts.items():
        if num_pairs > 0:
            pattern = f"{num_pairs}pairs: {num_break}B-{num_form}F"
            if num_other > 0:
                pattern += f"-{num_other}O"
            all_patterns[pattern] = count
    
    print(f"\n{'Pattern':<25} {'Count':>10} {'% of Positive':>15}")
    print("-" * 52)
    for pattern, count in all_patterns.most_common(10):
        pct = 100 * count / positive_total
        print(f"{pattern:<25} {count:>10,} {pct:>14.1f}%")


if __name__ == '__main__':
    if len(sys.argv) < 2:
        print("Usage: python reactive_pairs_detailed.py <input.jsonl>")
        sys.exit(1)
    
    analyze_file(sys.argv[1])

