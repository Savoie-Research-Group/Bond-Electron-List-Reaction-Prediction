#!/bin/bash
# ============================================================================
# SSM + TSOPT/IRC Workflow Runner
# 
# This script handles the complete workflow for reaction path finding:
# 1. Parse inputs (JSONL + XYZ)
# 2. Run Single-ended String Method (SSM)
# 3. Analyze results with YARP and molsimplify
# 4. Run TSOPT + IRC if TS was found
# 5. Pack results into tar.gz
#
# Usage:
#   ./run_ssm_irc.sh <input.jsonl> <reactant.xyz>
#   ./run_ssm_irc.sh /path/to/job_folder  (folder contains input.jsonl and reactant.xyz)
#
# ============================================================================

set -e  # Exit on error

# ============================================================================
# 1. Parse Arguments and Setup
# ============================================================================
echo "============================================================"
echo "SSM + TSOPT/IRC Workflow Runner"
echo "============================================================"
echo ""

# Check if argument is a folder or individual files
if [ -d "$1" ]; then
    # Folder mode
    WORK_DIR="$1"
    INPUT_JSONL="${WORK_DIR}/input.jsonl"
    REACTANT_XYZ="${WORK_DIR}/reactant.xyz"
    echo "Mode: Folder input"
    echo "  Working directory: $WORK_DIR"
elif [ -f "$1" ]; then
    # File mode
    INPUT_JSONL="$1"
    REACTANT_XYZ="$2"
    WORK_DIR=$(pwd)
    echo "Mode: File input"
    echo "  Input JSONL: $INPUT_JSONL"
    echo "  Reactant XYZ: $REACTANT_XYZ"
else
    echo "Error: Invalid input. Provide either a folder or JSONL + XYZ files."
    echo "Usage:"
    echo "  $0 <input.jsonl> <reactant.xyz>"
    echo "  $0 <job_folder>"
    exit 1
fi

# Validate inputs exist
if [ ! -f "$INPUT_JSONL" ]; then
    echo "Error: Input JSONL not found: $INPUT_JSONL"
    exit 1
fi

if [ ! -f "$REACTANT_XYZ" ]; then
    echo "Error: Reactant XYZ not found: $REACTANT_XYZ"
    exit 1
fi

# Set up output directory
OUTPUT_DIR="${WORK_DIR}/output"
mkdir -p "$OUTPUT_DIR"

echo ""
echo "Output directory: $OUTPUT_DIR"
echo ""

# ============================================================================
# 2. Environment Setup
# ============================================================================
echo "Setting up environment..."

# Ensure conda is available and activate the environment
if [ -f "/opt/conda/etc/profile.d/conda.sh" ]; then
    source /opt/conda/etc/profile.d/conda.sh
    conda activate classy_yarp
fi

# Set environment variables
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1

# Add workflow scripts to path
export PYTHONPATH="/opt/workflow:${PYTHONPATH}"
export PATH="/opt/gsm:/opt/workflow:/opt/conda/envs/classy_yarp/bin:${PATH}"

# Verify key executables
echo "  Checking xTB..."
which xtb > /dev/null 2>&1 || { echo "Error: xTB not found"; exit 1; }

echo "  Checking GSM..."
which gsm.orca > /dev/null 2>&1 || [ -f /opt/gsm/gsm.orca ] || { echo "Error: GSM not found"; exit 1; }

echo "  Checking pysisyphus..."
which pysis > /dev/null 2>&1 || { echo "Warning: pysisyphus not in PATH, trying python -m"; }

echo "  Environment OK"
echo ""

# ============================================================================
# 3. Run Main Workflow
# ============================================================================
echo "============================================================"
echo "Running SSM + IRC Workflow"
echo "============================================================"
echo ""

cd "$WORK_DIR"

# Run the Python workflow script
python /opt/workflow/ssm_irc_runner.py \
    --input "$INPUT_JSONL" \
    --xyz "$REACTANT_XYZ" \
    --output-dir "$OUTPUT_DIR"

WORKFLOW_EXIT_CODE=$?

echo ""
echo "Workflow completed with exit code: $WORKFLOW_EXIT_CODE"
echo ""

# ============================================================================
# 4. Collect Output Files
# ============================================================================
echo "============================================================"
echo "Collecting Output Files"
echo "============================================================"
echo ""

# Create a staging directory for the final archive
STAGE_DIR="${WORK_DIR}/results_staging"
rm -rf "$STAGE_DIR"
mkdir -p "$STAGE_DIR"

# Always copy these files if they exist
ALWAYS_COPY=(
    "input.jsonl"
    "reactant.xyz"
)

for f in "${ALWAYS_COPY[@]}"; do
    [ -f "${WORK_DIR}/$f" ] && cp "${WORK_DIR}/$f" "$STAGE_DIR/"
done

# Copy output directory contents
if [ -d "$OUTPUT_DIR" ]; then
    cp -r "$OUTPUT_DIR"/* "$STAGE_DIR/" 2>/dev/null || true
fi

# SSM outputs
SSM_DIR="${OUTPUT_DIR}/ssm"
if [ -d "$SSM_DIR" ]; then
    mkdir -p "$STAGE_DIR/ssm"
    
    # Copy stringfile
    [ -f "$SSM_DIR/stringfile.xyz0001" ] && cp "$SSM_DIR/stringfile.xyz0001" "$STAGE_DIR/ssm/"
    
    # Copy scratch outputs
    if [ -d "$SSM_DIR/scratch" ]; then
        mkdir -p "$STAGE_DIR/ssm/scratch"
        
        # TS geometry
        [ -f "$SSM_DIR/scratch/tsq0001.xyz" ] && cp "$SSM_DIR/scratch/tsq0001.xyz" "$STAGE_DIR/ssm/scratch/"
        
        # All XYZ files in scratch
        cp "$SSM_DIR/scratch"/*.xyz "$STAGE_DIR/ssm/scratch/" 2>/dev/null || true
        
        # Input files
        cp "$SSM_DIR/scratch"/*.in "$STAGE_DIR/ssm/scratch/" 2>/dev/null || true
        
        # Output files
        cp "$SSM_DIR/scratch"/*.out "$STAGE_DIR/ssm/scratch/" 2>/dev/null || true
        cp "$SSM_DIR/scratch"/*.xtbout "$STAGE_DIR/ssm/scratch/" 2>/dev/null || true
        
        # GSM output
        [ -f "$SSM_DIR/scratch/paragsm0001" ] && cp "$SSM_DIR/scratch/paragsm0001" "$STAGE_DIR/ssm/scratch/"
    fi
fi

# TSOPT+IRC outputs
TSOPT_DIR="${OUTPUT_DIR}/tsopt_irc"
if [ -d "$TSOPT_DIR" ]; then
    mkdir -p "$STAGE_DIR/tsopt_irc"
    
    # IRC trajectory
    [ -f "$TSOPT_DIR/finished_irc.trj" ] && cp "$TSOPT_DIR/finished_irc.trj" "$STAGE_DIR/tsopt_irc/"
    
    # IRC endpoints
    [ -f "$TSOPT_DIR/finished_first.xyz" ] && cp "$TSOPT_DIR/finished_first.xyz" "$STAGE_DIR/tsopt_irc/"
    [ -f "$TSOPT_DIR/finished_last.xyz" ] && cp "$TSOPT_DIR/finished_last.xyz" "$STAGE_DIR/tsopt_irc/"
    
    # TS geometry
    [ -f "$TSOPT_DIR/ts_final_geometry.xyz" ] && cp "$TSOPT_DIR/ts_final_geometry.xyz" "$STAGE_DIR/tsopt_irc/"
    
    # TS vibrational modes
    cp "$TSOPT_DIR"/ts_imaginary_mode_*.trj "$STAGE_DIR/tsopt_irc/" 2>/dev/null || true
    
    # Output files
    cp "$TSOPT_DIR"/*.out "$STAGE_DIR/tsopt_irc/" 2>/dev/null || true
    
    # Forward/backward trajectories
    cp "$TSOPT_DIR"/forward_*.xyz "$STAGE_DIR/tsopt_irc/" 2>/dev/null || true
    cp "$TSOPT_DIR"/backward_*.xyz "$STAGE_DIR/tsopt_irc/" 2>/dev/null || true
fi

# Copy BEM CSVs and analysis outputs
cp "$OUTPUT_DIR"/*.csv "$STAGE_DIR/" 2>/dev/null || true
cp "$OUTPUT_DIR"/*.xyz "$STAGE_DIR/" 2>/dev/null || true
cp "$OUTPUT_DIR"/*.jsonl "$STAGE_DIR/" 2>/dev/null || true
cp "$OUTPUT_DIR"/*.json "$STAGE_DIR/" 2>/dev/null || true

echo "Files staged for archiving:"
find "$STAGE_DIR" -type f | head -50
TOTAL_FILES=$(find "$STAGE_DIR" -type f | wc -l)
echo "... Total: $TOTAL_FILES files"
echo ""

# ============================================================================
# 5. Create Final Archive
# ============================================================================
echo "============================================================"
echo "Creating Results Archive"
echo "============================================================"
echo ""

cd "$WORK_DIR"

# Create tar.gz of results
tar -czf results.tar.gz -C "$STAGE_DIR" .

# Report archive size
ARCHIVE_SIZE=$(du -h results.tar.gz | cut -f1)
echo "Created: results.tar.gz ($ARCHIVE_SIZE)"

# Cleanup staging directory
rm -rf "$STAGE_DIR"

echo ""
echo "============================================================"
echo "Workflow Complete"
echo "============================================================"
echo ""
echo "Results archive: ${WORK_DIR}/results.tar.gz"
echo "Exit code: $WORKFLOW_EXIT_CODE"

exit $WORKFLOW_EXIT_CODE

