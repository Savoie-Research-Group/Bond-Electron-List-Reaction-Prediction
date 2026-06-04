#!/usr/bin/env bash
#
# prepare_fix_jobs.sh
#
# Find all results tar.gz files, split into chunks of ~10000,
# and generate SGE array job submission script.
#
# Usage:
#   bash prepare_fix_jobs.sh /path/to/search/root [chunk_size]
#
# Output:
#   fix_jobs/
#     all_tarballs.txt        - Full list of tar.gz files found
#     chunk_000.txt           - First chunk of ~10000 paths
#     chunk_001.txt           - Second chunk
#     ...
#     submit_fix.sh           - SGE submission script

set -euo pipefail

SEARCH_ROOT="${1:?Usage: bash prepare_fix_jobs.sh /path/to/search/root [chunk_size]}"
CHUNK_SIZE="${2:-10000}"

OUTDIR="fix_jobs"
mkdir -p "$OUTDIR"

echo "Searching for results tar.gz files in: $SEARCH_ROOT"
find "$SEARCH_ROOT" -name "*.tar.gz" -type f > "$OUTDIR/all_tarballs.txt"

TOTAL=$(wc -l < "$OUTDIR/all_tarballs.txt")
echo "Found $TOTAL tar.gz files"

if [ "$TOTAL" -eq 0 ]; then
    echo "No tar.gz files found!"
    exit 1
fi

# Split into chunks
cd "$OUTDIR"
split -l "$CHUNK_SIZE" -d -a 3 --additional-suffix=.txt all_tarballs.txt chunk_
cd ..

N_CHUNKS=$(ls "$OUTDIR"/chunk_*.txt 2>/dev/null | wc -l)
echo "Split into $N_CHUNKS chunks of ~$CHUNK_SIZE each"

# Show chunk sizes
for chunk in "$OUTDIR"/chunk_*.txt; do
    n=$(wc -l < "$chunk")
    echo "  $(basename "$chunk"): $n files"
done

# Get the directory where this script lives (for locating fix_geom_graph.py)
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# Generate SGE submission script
cat > "$OUTDIR/submit_fix.sh" << 'SGEOF'
#!/usr/bin/env bash
#$ -N fix_geom_graph
#$ -t 1-NUM_JOBS
#$ -l h_rt=12:00:00
#$ -l h_vmem=4G
#$ -o fix_jobs/logs/
#$ -e fix_jobs/logs/
#$ -cwd

# ---- EDIT THESE ----
CONDA_ENV="classy-yarp"
FIX_SCRIPT="SCRIPT_DIR_PLACEHOLDER/fix_geom_graph.py"
# ---------------------

# Create log dir
mkdir -p fix_jobs/logs

# Activate conda
#source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "$CONDA_ENV"

# Get chunk file (SGE_TASK_ID is 1-based, chunks are 0-based)
CHUNK_IDX=$(printf "%03d" $((SGE_TASK_ID - 1)))
CHUNK_FILE="fix_jobs/chunk_${CHUNK_IDX}.txt"

if [ ! -f "$CHUNK_FILE" ]; then
    echo "Chunk file not found: $CHUNK_FILE"
    exit 0
fi

N_FILES=$(wc -l < "$CHUNK_FILE")
echo "Job $SGE_TASK_ID: Processing $N_FILES files from $CHUNK_FILE"
echo "Start time: $(date)"

python "$FIX_SCRIPT" --filelist "$CHUNK_FILE"

echo "End time: $(date)"
echo "Done."
SGEOF

# Fill in placeholders
sed -i "s|NUM_JOBS|$N_CHUNKS|g" "$OUTDIR/submit_fix.sh"
sed -i "s|SCRIPT_DIR_PLACEHOLDER|$SCRIPT_DIR|g" "$OUTDIR/submit_fix.sh"

echo ""
echo "=== READY ==="
echo "Review and edit:  $OUTDIR/submit_fix.sh"
echo "  - Set CONDA_ENV if different from 'classy-yarp'"
echo "  - Set FIX_SCRIPT path to fix_geom_graph.py"
echo ""
echo "Submit with:"
echo "  qsub $OUTDIR/submit_fix.sh"
echo ""
echo "Monitor with:"
echo "  qstat -u \$USER"
echo "  tail -f $OUTDIR/logs/fix_geom_graph.o*"

