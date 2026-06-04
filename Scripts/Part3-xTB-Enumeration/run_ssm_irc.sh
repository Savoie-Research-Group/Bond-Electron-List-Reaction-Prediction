#!/bin/bash
# file: run_ssm_irc.sh
# Runs SSM/IRC workflow inside the container
# Used by both HTCondor and SLURM batch systems

# 1. Setup Arguments
ZIP_ARGUMENT=$1

if [ -z "$ZIP_ARGUMENT" ]; then
    echo "Error: No zip file provided."
    exit 1
fi

ZIP_FILENAME=$(basename "$ZIP_ARGUMENT")
ZIP_BASENAME=$(basename "$ZIP_FILENAME" .zip)

echo "=============================================="
echo "SSM/IRC Workflow"
echo "Input: $ZIP_FILENAME"
echo "=============================================="

# 2. Unzip input files
unzip -q -o "$ZIP_FILENAME"

# Verify required files
if [ ! -f "input.jsonl" ]; then
    echo "Error: input.jsonl not found in zip"
    exit 1
fi

if [ ! -f "reactant.xyz" ]; then
    echo "Error: reactant.xyz not found in zip"
    exit 1
fi

# 3. Run the SSM/IRC workflow
echo "Starting SSM/IRC workflow..."

python /opt/workflow/ssm_irc_runner.py \
    -i input.jsonl \
    -x reactant.xyz \
    -o output

WORKFLOW_EXIT=$?

echo "Workflow exit code: $WORKFLOW_EXIT"

# 4. Pack Results
if [ -d "output" ]; then
    echo "Packing results..."
    tar -czf results.tar.gz output/
    echo "Results saved to results.tar.gz"
else
    echo "Warning: output directory not created"
    # Pack whatever we have
    tar -czf results.tar.gz *.jsonl *.xyz 2>/dev/null || echo "No files to pack"
fi

# 5. Cleanup (optional - remove intermediate files)
rm -f "$ZIP_FILENAME"
rm -f input.jsonl reactant.xyz

echo "=============================================="
echo "Done."
echo "=============================================="

exit $WORKFLOW_EXIT

