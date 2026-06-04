#!/bin/bash
#$ -N shard_one
#$ -cwd
#$ -j y
#$ -S /bin/bash
#$ -pe smp 24
#$ -l h_rt=01:00:00

echo "=================================================================="
echo "=== Sharding job started at $(date) ==="
echo "Job name    : $JOB_NAME"
echo "Shard       : $1"
echo "Hostname    : $(hostname)"
echo "=================================================================="

# ====================== CONDA ACTIVATION ======================
# Try common locations on Notre Dame CRC

conda activate classy-yarp

echo "Conda environment activated: $(conda info --envs | grep '*' | awk '{print $1}')"

# ====================== RUN THE SHARDER ======================
if [ -z "$1" ]; then
    echo "ERROR: No shard folder given!"
    echo "Usage: qsub -N shard_XX shard_one_submit.sh XX"
    echo "Example: qsub -N shard_fd shard_one_submit.sh fd"
    exit 1
fi

SHARD="$1"
FULL_PATH="/groups/bsavoie2/GoldDIGR-Enumeration/Round-1-Negatives/combined/${SHARD}"

echo "Sharding folder: ${FULL_PATH}"

python3 shard_one_folder.py "${FULL_PATH}"

echo "=== Sharding job finished at $(date) ==="
echo "=================================================================="

