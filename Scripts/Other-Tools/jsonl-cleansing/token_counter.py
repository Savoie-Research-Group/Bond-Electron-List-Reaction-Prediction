#!/usr/bin/env python3
"""
Token counter for JSONL files.

Features:
- CLI arguments for input file and options
- Statistics: min, max, mean, median, percentiles
- Token budget compliance checking
- Histogram visualization
- Export longest/shortest entries
"""

import json
import argparse
import sys
from pathlib import Path
from collections import Counter

try:
    from transformers import AutoTokenizer
except ImportError:
    print("Error: transformers not installed. Run: pip install transformers")
    sys.exit(1)

try:
    from tqdm import tqdm
except ImportError:
    # Fallback if tqdm not available
    def tqdm(iterable, **kwargs):
        return iterable


def count_tokens(input_file: str, tokenizer, field: str = "prompt") -> list:
    """Count tokens for each entry in JSONL file."""
    token_counts = []
    entries = []
    
    with open(input_file, "r") as f:
        lines = f.readlines()
    
    for line in tqdm(lines, desc=f"Tokenizing {Path(input_file).name}"):
        data = json.loads(line)
        text = data.get(field, "")
        count = len(tokenizer.encode(text, add_special_tokens=False))
        token_counts.append(count)
        entries.append(data)
    
    return token_counts, entries


def compute_stats(token_counts: list) -> dict:
    """Compute comprehensive statistics."""
    sorted_counts = sorted(token_counts)
    n = len(sorted_counts)
    
    def percentile(p):
        idx = int(n * p / 100)
        return sorted_counts[min(idx, n - 1)]
    
    return {
        "count": n,
        "min": sorted_counts[0],
        "max": sorted_counts[-1],
        "mean": sum(sorted_counts) / n,
        "median": sorted_counts[n // 2],
        "p25": percentile(25),
        "p75": percentile(75),
        "p90": percentile(90),
        "p95": percentile(95),
        "p99": percentile(99),
    }


def check_budget_compliance(token_counts: list, budgets: list) -> dict:
    """Check what percentage of entries fit within token budgets."""
    n = len(token_counts)
    compliance = {}
    for budget in budgets:
        fits = sum(1 for c in token_counts if c <= budget)
        compliance[budget] = {
            "fits": fits,
            "total": n,
            "percent": 100 * fits / n
        }
    return compliance


def print_histogram(token_counts: list, bins: int = 10):
    """Print ASCII histogram of token distribution."""
    min_val, max_val = min(token_counts), max(token_counts)
    bin_width = (max_val - min_val) / bins
    
    if bin_width == 0:
        print(f"  All entries have {min_val} tokens")
        return
    
    # Count entries in each bin
    bin_counts = Counter()
    for count in token_counts:
        bin_idx = min(int((count - min_val) / bin_width), bins - 1)
        bin_counts[bin_idx] += 1
    
    # Find max for scaling
    max_count = max(bin_counts.values())
    bar_width = 40
    
    print(f"\n  Token Distribution (n={len(token_counts)}):")
    print(f"  {'Range':>15} {'Count':>7}  Bar")
    print(f"  {'-'*15} {'-'*7}  {'-'*bar_width}")
    
    for i in range(bins):
        low = int(min_val + i * bin_width)
        high = int(min_val + (i + 1) * bin_width)
        count = bin_counts.get(i, 0)
        bar_len = int(bar_width * count / max_count) if max_count > 0 else 0
        bar = "█" * bar_len
        print(f"  {low:>6}-{high:<6} {count:>7}  {bar}")


def main():
    parser = argparse.ArgumentParser(
        description="Count tokens in JSONL files using HuggingFace tokenizers.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python token_counter.py train.jsonl
  python token_counter.py train.jsonl --model gpt2
  python token_counter.py train.jsonl --field text --budgets 512 1024 2048
  python token_counter.py train.jsonl --save-longest longest.json
  python token_counter.py *.jsonl --compare
        """
    )
    
    parser.add_argument("input", nargs="+", help="Input JSONL file(s)")
    parser.add_argument("--model", "-m", default="Qwen/Qwen2.5-3B-Instruct",
                        help="HuggingFace tokenizer model (default: Qwen/Qwen2.5-3B-Instruct)")
    parser.add_argument("--field", "-f", default="prompt",
                        help="JSON field to tokenize (default: prompt)")
    parser.add_argument("--budgets", "-b", type=int, nargs="+", default=[512, 1024, 1536, 2048],
                        help="Token budgets to check compliance (default: 512 1024 1536 2048)")
    parser.add_argument("--save-longest", type=str, metavar="FILE",
                        help="Save longest entry to JSON file")
    parser.add_argument("--save-shortest", type=str, metavar="FILE",
                        help="Save shortest entry to JSON file")
    parser.add_argument("--no-histogram", action="store_true",
                        help="Skip histogram output")
    parser.add_argument("--compare", action="store_true",
                        help="Compare multiple files side by side")
    parser.add_argument("--bins", type=int, default=10,
                        help="Number of histogram bins (default: 10)")
    
    args = parser.parse_args()
    
    # Load tokenizer
    print(f"Loading tokenizer: {args.model}")
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    
    all_results = {}
    
    for input_file in args.input:
        if not Path(input_file).exists():
            print(f"Warning: {input_file} not found, skipping")
            continue
        
        print(f"\n{'='*60}")
        print(f"File: {input_file}")
        print(f"{'='*60}")
        
        # Count tokens
        token_counts, entries = count_tokens(input_file, tokenizer, args.field)
        
        if not token_counts:
            print("  No entries found!")
            continue
        
        # Compute stats
        stats = compute_stats(token_counts)
        all_results[input_file] = stats
        
        # Find extremes
        max_idx = token_counts.index(max(token_counts))
        min_idx = token_counts.index(min(token_counts))
        
        # Print statistics
        print(f"\n  Statistics:")
        print(f"    Entries:  {stats['count']:,}")
        print(f"    Min:      {stats['min']:,} tokens (line {min_idx + 1})")
        print(f"    Max:      {stats['max']:,} tokens (line {max_idx + 1})")
        print(f"    Mean:     {stats['mean']:,.1f} tokens")
        print(f"    Median:   {stats['median']:,} tokens")
        print(f"    P25:      {stats['p25']:,} tokens")
        print(f"    P75:      {stats['p75']:,} tokens")
        print(f"    P90:      {stats['p90']:,} tokens")
        print(f"    P95:      {stats['p95']:,} tokens")
        print(f"    P99:      {stats['p99']:,} tokens")
        
        # Budget compliance
        compliance = check_budget_compliance(token_counts, args.budgets)
        print(f"\n  Budget Compliance:")
        for budget, data in sorted(compliance.items()):
            status = "✓" if data['percent'] == 100 else "✗" if data['percent'] < 90 else "~"
            print(f"    {status} ≤{budget:>5} tokens: {data['fits']:>6,}/{data['total']:,} ({data['percent']:.1f}%)")
        
        # Histogram
        if not args.no_histogram:
            print_histogram(token_counts, args.bins)
        
        # Save longest/shortest
        if args.save_longest and len(args.input) == 1:
            with open(args.save_longest, "w") as f:
                json.dump({"line": max_idx + 1, "tokens": stats['max'], "entry": entries[max_idx]}, f, indent=2)
            print(f"\n  Saved longest entry to {args.save_longest}")
        
        if args.save_shortest and len(args.input) == 1:
            with open(args.save_shortest, "w") as f:
                json.dump({"line": min_idx + 1, "tokens": stats['min'], "entry": entries[min_idx]}, f, indent=2)
            print(f"\n  Saved shortest entry to {args.save_shortest}")
    
    # Compare multiple files
    if args.compare and len(all_results) > 1:
        print(f"\n{'='*60}")
        print("Comparison Summary")
        print(f"{'='*60}")
        print(f"  {'File':<25} {'Count':>8} {'Min':>6} {'Max':>6} {'Mean':>8} {'Median':>7}")
        print(f"  {'-'*25} {'-'*8} {'-'*6} {'-'*6} {'-'*8} {'-'*7}")
        for fname, stats in all_results.items():
            name = Path(fname).name[:25]
            print(f"  {name:<25} {stats['count']:>8,} {stats['min']:>6} {stats['max']:>6} {stats['mean']:>8.1f} {stats['median']:>7}")


if __name__ == "__main__":
    main()

