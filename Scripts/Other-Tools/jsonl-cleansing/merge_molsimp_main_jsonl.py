# Usage
# for n in {1..9}; do python ~/jsonl-cleansing/merge_molsimp_main_jsonl.py COMBINED.molecular_shard_0$n-2metal.kept.jsonl All-molsimp-geom-forward_reverse.jsonl COMBINED.molecular_shard_0$n-2metal.kept-molsimp.jsonl; echo $n; done

import json
import sys
from tqdm import tqdm

if len(sys.argv) != 4:
    print("Usage: python script.py large.jsonl merged.jsonl output.jsonl")
    sys.exit(1)

large_file = sys.argv[1]
merged_file = sys.argv[2]
output_file = sys.argv[3]

# Load small data into dict
small_data = {}
with open(merged_file) as f:
    for line in f:
        if line.strip():
            d = json.loads(line)
            key = (d["zip_path"], d["direction"].lower())
            small_data[key] = d

# Process large file
with open(large_file) as f:
    total_lines = sum(1 for line in f if line.strip())
    f.seek(0)
    with open(output_file, 'w') as out, tqdm(total=total_lines, desc="Processing") as pbar:
        for line in f:
            if line.strip():
                d = json.loads(line)
                zip_p = d["zip_path"]
                direc = d["direction"].lower()
                key = (zip_p, direc)
                if key in small_data:
                    sm = small_data[key]
                    for side in ["reactant", "product"]:
                        d["input_graphs"][side]["geom_string"] = sm[side]["geom_string"]
                        d["input_graphs"][side]["num_metals"] = sm[side]["num_metals"]
                        try:
                            d["input_graphs"][side]["metals"] = sm[side]["metals"]
                        except KeyError:
                            d["input_graphs"][side]["metals"] = []
                    out.write(json.dumps(d) + '\n')
                else:
                    print(f"No match for {key}")
                pbar.update(1)

