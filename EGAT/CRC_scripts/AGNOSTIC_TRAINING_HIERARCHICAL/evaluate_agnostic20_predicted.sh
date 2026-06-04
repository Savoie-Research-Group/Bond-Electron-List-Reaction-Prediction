#!/bin/bash
#$ -M bpiguave@nd.edu
#$ -m abe
#$ -pe smp 12
#$ -q gpu@@crc_a10
#$ -l gpu_card=1
#$ -N eval_agnostic20_predicted

module load conda
module load cuda
conda activate MMFSL

cd /groups/bsavoie2/bpiguave/EGAT_Reaction_Exploration

DATASET_ROOT="/groups/bsavoie2/bpiguave/EGAT_Reaction_Exploration/Datasets/agnostic20"
TRAIN_FOLDER="$DATASET_ROOT/train/dgl_format"
VAL_FOLDER="$DATASET_ROOT/val/dgl_format"
TEST_FOLDER="$DATASET_ROOT/test/dgl_format"

CHECKPOINT="checkpoints/agnostic20_hierarchical/last.pth"
SAVE_DIR="checkpoints/agnostic20_hierarchical"
EVAL_CSV="$SAVE_DIR/eval_metrics_predicted_last.csv"

HIDDEN_DIM=128
NUM_HEADS=5
NUM_LAYERS=4
BATCH_SIZE=1024
NUM_WORKERS=10
DEVICE="cuda"

NODE_CAND_THRESHOLD=0.3   # lower threshold for candidate generation
FORM_TOPK=20              # max candidates passed to form head per graph
BREAK_THRESHOLD=0.5
FORM_THRESHOLD=0.5

mkdir -p "$SAVE_DIR"
echo "Date: $(date)"
echo "Host: $(hostname)"
echo "================================================"
echo "Agnostic-20 Predicted-mode Evaluation"
echo "Checkpoint         : $CHECKPOINT"
echo "node_cand_threshold: $NODE_CAND_THRESHOLD"
echo "form_topk          : $FORM_TOPK"
echo "================================================"

~/.conda/envs/MMFSL/bin/python -m src.eval.evaluate_hierarchical_predicted \
    --train_folder "$TRAIN_FOLDER" \
    --val_folder   "$VAL_FOLDER" \
    --test_folder  "$TEST_FOLDER" \
    --checkpoint   "$CHECKPOINT" \
    --hidden_dim   $HIDDEN_DIM \
    --num_heads    $NUM_HEADS \
    --num_layers   $NUM_LAYERS \
    --batch_size   $BATCH_SIZE \
    --num_workers  $NUM_WORKERS \
    --device       $DEVICE \
    --node_cand_threshold $NODE_CAND_THRESHOLD \
    --form_topk    $FORM_TOPK \
    --break_threshold $BREAK_THRESHOLD \
    --form_threshold  $FORM_THRESHOLD \
    --out_csv      "$EVAL_CSV"

STATUS=$?
echo "================================================"
echo "End: $(date)"
[ $STATUS -eq 0 ] && echo "OK — results: $EVAL_CSV" || echo "FAILED (exit $STATUS)"
echo "================================================"
exit $STATUS
