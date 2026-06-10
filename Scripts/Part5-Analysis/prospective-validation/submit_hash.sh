#!/bin/bash
#$ -pe smp 16
#$ -N Hash
#$ -o Hash.out
#$ -e Hash.err
#$ -cwd
#$ -V

source activate base

# Set GOLDDIGR_DATA to the unpacked Zenodo data record (-V exports it to the job).
python xyz_to_hashjsonl.py \
    "${GOLDDIGR_DATA:-/path/to/zenodo-data}/2026-corpus-xyz/" \
    -o output.jsonl \
    --sif "${GOLDDIGR_DATA:-/path/to/zenodo-data}/ssm_irc_workflow-v9.sif" \
    --charges=-1,0,1 \
    --skip-rdkit \
    --min-metals 1 \
    --max-metals 2 \
    --max-atoms 300 \
    --filter-invalid-bonds \
    --save-rejects rejects.jsonl \
    -v
