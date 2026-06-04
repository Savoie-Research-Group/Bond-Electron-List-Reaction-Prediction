#!/bin/bash
#$ -M bpiguave@nd.edu
#$ -m abe
#$ -pe smp 12
#$ -q gpu@@crc_a10
#$ -l gpu_card=1
#$ -N eval_bin_bxa
#$ -o /groups/bsavoie2/bpiguave/EGAT_Reaction_Exploration/checkpoints/EXPERIMENTS_FILTERED_DATA/binary_hierarchical/bxa/eval_output.log
#$ -e /groups/bsavoie2/bpiguave/EGAT_Reaction_Exploration/checkpoints/EXPERIMENTS_FILTERED_DATA/binary_hierarchical/bxa/eval_error.log

module load conda
module load cuda
conda activate MMFSL

PROJECT_ROOT='/groups/bsavoie2/bpiguave/EGAT_Reaction_Exploration'
DATASET_FOLDER="${PROJECT_ROOT}/Datasets/NEW_FILTERED_DATA/BXA"
TRAIN_FOLDER=$DATASET_FOLDER/train
VAL_FOLDER=$DATASET_FOLDER/val
TEST_FOLDER=$DATASET_FOLDER/test

CHECKPOINT_DIR="${PROJECT_ROOT}/checkpoints/EXPERIMENTS_FILTERED_DATA/binary_hierarchical/bxa"
CHECKPOINT="${CHECKPOINT_DIR}/last.pth"
OUT_CSV="${CHECKPOINT_DIR}/evaluation_metrics.csv"

which python
echo "Binary hierarchical evaluation — NEW_FILTERED_DATA / BXA"
echo "================================================"
echo "Start time: $(date)"
echo "Running on: $(hostname)"
echo "CHECKPOINT: $CHECKPOINT"
echo "OUT_CSV: $OUT_CSV"
echo "================================================"

cd "$PROJECT_ROOT"

~/.conda/envs/MMFSL/bin/python -m src.eval.evaluate_faster_hierarchical \
    --train_folder "$TRAIN_FOLDER/dgl_format" \
    --val_folder "$VAL_FOLDER/dgl_format" \
    --test_folder "$TEST_FOLDER/dgl_format" \
    --checkpoint "$CHECKPOINT" \
    --in_node_feats 8 \
    --in_edge_feats 8 \
    --hidden_dim 64 \
    --num_heads 4 \
    --num_layers 3 \
    --dropout 0.1 \
    --batch_size 32 \
    --num_workers 8 \
    --device cuda \
    --plaus_threshold 0.5 \
    --out_csv "$OUT_CSV"

echo "================================================"
echo "End time: $(date)"
echo "================================================"
