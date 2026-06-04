#!/bin/bash
#$ -pe smp 8
#$ -q long
#$ -N final-merge-dedup
#$ -l h_rt=04:00:00
#$ -cwd

echo "=== Final merge + dedup started at $(date) ==="

mkdir -p merged_results/duplicates

# Move ONLY the renamed individual job results (skip bundles)
find . -name '*_results.tar.gz' ! -name 'bundle_*_results.tar.gz' -print0 | \
    xargs -0 mv -t merged_results/ 2>/dev/null || true

cd merged_results

echo "Total files before dedup: $(ls -1 *_results.tar.gz 2>/dev/null | wc -l)"

cat > dedup.py << 'PY'
import os, json, hashlib, shutil
from collections import defaultdict

files = [f for f in os.listdir('.') if f.endswith('_results.tar.gz')]
print(f"Processing {len(files)} files...")

hash_to_files = defaultdict(list)

for f in files:
    try:
        json_str = os.popen(f"tar -xOf '{f}' output/workflow_status.json 2>/dev/null").read().strip()
        if not json_str: continue
        data = json.loads(json_str)
        inp = data.get("input_data", {})
        key = f'{inp.get("parent_path","")}|{inp.get("mode","")}|{inp.get("source","")}|{inp.get("prediction","")}'
        h = hashlib.md5(key.encode()).hexdigest()
        status = data.get("status", "unknown")
        hash_to_files[h].append((f, status))
    except:
        print(f"Failed to read {f}")
        continue

kept = 0
dups_moved = 0
for h, flist in hash_to_files.items():
    if len(flist) == 1:
        kept += 1
        continue
    
    # Best = "complete" first, then alphabetical filename
    flist.sort(key=lambda x: (x[1] != "complete", x[0]))
    keeper, _ = flist[0]
    kept += 1
    
    for i, (dupfile, _) in enumerate(flist[1:], 1):
        newname = dupfile.replace("_results.tar.gz", f"_dup{str(i).zfill(2)}.tar.gz")
        os.rename(dupfile, newname)          # rename in main
        shutil.move(newname, "duplicates/")  # ← MOVED (not copied) → main stays clean
        dups_moved += 1

print("\n=== DEDUPLICATION SUMMARY ===")
print(f"Unique reactions (hashes)      : {len(hash_to_files)}")
print(f"Files kept in main folder      : {kept}")
print(f"Duplicate copies moved         : {dups_moved}")
print(f"Main folder now has            : {kept} clean files")
print(f"Duplicates folder has          : {dups_moved} files")
print("Done at", os.popen("date").read().strip())
PY

python3 dedup.py

echo "=== Final job finished at $(date) ==="
echo "Clean merged folder → merged_results/"
echo "Duplicates          → merged_results/duplicates/"

