#!/bin/bash
# split_batches.sh — divide 60k+ bundles into 1000-per-folder

BATCH_SIZE=1000
BATCH_PARENT="batches"

mkdir -p "$BATCH_PARENT"

echo "Counting files..."
total=$(find . -maxdepth 1 -name 'bundle_*_results.tar.gz' | wc -l)
echo "Found $total bundle files to split."

if [ "$total" -eq 0 ]; then
    echo "No bundle files found. Done."
    exit 0
fi

batch_num=0
count=0

find . -maxdepth 1 -name 'bundle_*_results.tar.gz' -print0 | sort -z | \
while IFS= read -r -d '' file; do
    if (( count % BATCH_SIZE == 0 )); then
        ((batch_num++))
        mkdir -p "$BATCH_PARENT/batch_$(printf '%04d' $batch_num)"
        echo "→ Creating $BATCH_PARENT/batch_$(printf '%04d' $batch_num)"
    fi
    mv "$file" "$BATCH_PARENT/batch_$(printf '%04d' $batch_num)/"
    ((count++))
done

echo "✅ Split finished! $batch_num batches created in $BATCH_PARENT/"
ls "$BATCH_PARENT"/batch_*

