#!/usr/bin/env python3
"""
clean_jsonl.py

Clean up JSONL files to keep only prompt and response fields.
Removes all metadata fields (zip_path, direction, geom_string, num_metals, metals, etc.)

Usage:
    python clean_jsonl.py input.jsonl output.jsonl
    python clean_jsonl.py input.jsonl output.jsonl --keep geom_string direction
"""

import json
import argparse
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(
        description="Clean JSONL to keep only prompt and response"
    )
    parser.add_argument("input", type=Path, help="Input JSONL file")
    parser.add_argument("output", type=Path, help="Output JSONL file")
    parser.add_argument("--keep", nargs="+", default=[],
                        help="Additional fields to keep (besides prompt and response)")
    
    args = parser.parse_args()
    
    # Fields to always keep
    keep_fields = {'prompt', 'response'} | set(args.keep)
    
    count = 0
    removed_fields = set()
    
    with open(args.input) as fin, open(args.output, 'w') as fout:
        for line in fin:
            if not line.strip():
                continue
            
            record = json.loads(line)
            
            # Track removed fields
            for key in record.keys():
                if key not in keep_fields:
                    removed_fields.add(key)
            
            # Keep only specified fields
            clean_record = {k: v for k, v in record.items() if k in keep_fields}
            
            fout.write(json.dumps(clean_record, ensure_ascii=False) + '\n')
            count += 1
    
    print(f"Processed: {count} records")
    print(f"Kept fields: {sorted(keep_fields)}")
    if removed_fields:
        print(f"Removed fields: {sorted(removed_fields)}")
    print(f"Output: {args.output}")


if __name__ == "__main__":
    main()

