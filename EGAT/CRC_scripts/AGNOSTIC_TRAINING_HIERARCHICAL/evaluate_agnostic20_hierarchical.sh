#!/bin/bash
#$ -M bpiguave@nd.edu
#$ -m abe
#$ -pe smp 12
#$ -q gpu@@crc_a10
#$ -l gpu_card=1
#$ -N evaluate_agnostic20_hierarchical

module load conda
module load cuda
conda activate MMFSL

cd /groups/bsavoie2/bpiguave/EGAT_Reaction_Exploration

DATASET_ROOT="/groups/bsavoie2/bpiguave/EGAT_Reaction_Exploration/Datasets/agnostic20"
TRAIN_FOLDER="$DATASET_ROOT/train/dgl_format"
VAL_FOLDER="$DATASET_ROOT/val/dgl_format"
TEST_FOLDER="$DATASET_ROOT/test/dgl_format"

CHECKPOINT="checkpoints/agnostic20_hierarchical/best.pth"
SAVE_DIR="checkpoints/agnostic20_hierarchical"
EVAL_CSV="$SAVE_DIR/eval_metrics.csv"

BATCH_SIZE=256
HIDDEN_DIM=128
NUM_HEADS=5
NUM_LAYERS=4
DEVICE="cuda"
NUM_WORKERS=10
EVAL_TOPK="1,3,5"

mkdir -p "$SAVE_DIR"
echo "Date: $(date)"
echo "Host: $(hostname)"
echo "================================================"
echo "Agnostic-20 Hierarchical Evaluation"
echo "Checkpoint : $CHECKPOINT"
echo "================================================"

~/.conda/envs/MMFSL/bin/python -m src.eval.evaluate_hierarchical \
    --train_folder "$TRAIN_FOLDER" \
    --val_folder   "$VAL_FOLDER" \
    --test_folder  "$TEST_FOLDER" \
    --checkpoint   "$CHECKPOINT" \
    --batch_size   $BATCH_SIZE \
    --hidden_dim   $HIDDEN_DIM \
    --num_heads    $NUM_HEADS \
    --num_layers   $NUM_LAYERS \
    --num_workers  $NUM_WORKERS \
    --device       $DEVICE \
    --eval_topk    $EVAL_TOPK \
    --out_csv      "$EVAL_CSV"

STATUS=$?
echo "================================================"
echo "End: $(date)"
[ $STATUS -eq 0 ] && echo "OK — results: $EVAL_CSV" || echo "FAILED (exit $STATUS)"
echo "================================================"
exit $STATUS
