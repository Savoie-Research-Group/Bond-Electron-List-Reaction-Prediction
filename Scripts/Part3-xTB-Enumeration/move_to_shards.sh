#!/bin/bash
#$ -N SEC_move_to_shards
#$ -cwd
#$ -j y
#$ -S /bin/bash
#$ -pe smp 16          # You requested 24 cores here (Python will only use 12 workers)
#$ -l h_rt=08:00:00    # 8-hour limit — safe for 1.85M files

echo "=================================================================="
echo "=== SGE Job started at $(date) ==="
echo "Job ID      : $JOB_ID"
echo "Hostname    : $(hostname)"
echo "Requested   : 16 cores (Python using NUM_WORKERS=8)"
echo "Working dir : $(pwd)"
echo "=================================================================="

# ====================== LOAD PYTHON ENVIRONMENT ======================
# Uncomment / adjust ONE of the following depending on how you run Python on CRC:

# Option 1: System Python (most common on CRC)
#module load python/3.11   # or python/3.10, python/3.9 — check with "module avail python"

# Option 2: Conda environment (if you have one with tqdm installed)
# source /path/to/your/miniconda3/etc/profile.d/conda.sh
# conda activate your_env_name

# Option 3: If you installed tqdm with --user
# export PYTHONUSERBASE=$HOME/.local
conda activate classy-yarp

echo "Python version: $(python3 --version)"
echo "tqdm version  : $(python3 -c 'import tqdm; print(tqdm.__version__)' 2>/dev/null || echo 'not found')"

# ====================== RUN THE REGROUP ======================
echo ""
echo "Starting regroup.py (NUM_WORKERS=12) ..."
echo ""

python3 move_to_shards_from_src.py

echo ""
echo "=================================================================="
echo "=== SGE Job finished at $(date) ==="
echo "=================================================================="

