#!/bin/bash
#$ -M bpiguave@nd.edu
#$ -m abe
#$ -pe smp 12
#$ -q gpu@@crc_a10
#$ -l gpu_card=1
#$ -N agnostic100_hierarchical

module load conda
module load cuda
conda activate MMFSL

cd /groups/bsavoie2/bpiguave/EGAT_Reaction_Exploration

DATASET_ROOT="/groups/bsavoie2/bpiguave/EGAT_Reaction_Exploration/Datasets/agnostic100"
TRAIN_FOLDER="$DATASET_ROOT/train/dgl_format"
VAL_FOLDER="$DATASET_ROOT/val/dgl_format"
TEST_FOLDER="$DATASET_ROOT/test/dgl_format"

BATCH_SIZE=360
NUM_EPOCHS=100
LEARNING_RATE=0.001
WEIGHT_DECAY=0.0001
HIDDEN_DIM=128
NUM_HEADS=5
NUM_LAYERS=4
DROPOUT=0.1
SCHEDULER_TYPE="cosine"
NODE_WARMUP_EPOCHS=25
SET_METRICS_EVERY=10
SAVE_DIR="checkpoints/agnostic100_hierarchical"
DEVICE="cuda"
NUM_WORKERS=10

mkdir -p "$SAVE_DIR"
echo "Date: $(date)"
echo "Host: $(hostname)"
echo "================================================"
echo "Agnostic-100 Hierarchical Training (no plausibility)"
echo "eval_dense   : full N×N on val/test each epoch (set + break/form metrics in CSV)"
echo "================================================"
echo "Batch size   : $BATCH_SIZE"
echo "Epochs       : $NUM_EPOCHS"
echo "LR           : $LEARNING_RATE"
echo "Hidden dim   : $HIDDEN_DIM"
echo "Heads        : $NUM_HEADS"
echo "Layers       : $NUM_LAYERS"
echo "Node warmup  : $NODE_WARMUP_EPOCHS"
echo "Workers      : $NUM_WORKERS"
echo "Save dir     : $SAVE_DIR"
echo "================================================"

~/.conda/envs/MMFSL/bin/python -m src.train.agnostic_hierarchical_training \
    --train_folder "$TRAIN_FOLDER" \
    --val_folder   "$VAL_FOLDER" \
    --test_folder  "$TEST_FOLDER" \
    --batch_size $BATCH_SIZE \
    --num_epochs $NUM_EPOCHS \
    --learning_rate $LEARNING_RATE \
    --weight_decay $WEIGHT_DECAY \
    --hidden_dim $HIDDEN_DIM \
    --num_heads $NUM_HEADS \
    --num_layers $NUM_LAYERS \
    --dropout $DROPOUT \
    --use_focal_loss_break \
    --use_focal_loss_node \
    --scheduler_type $SCHEDULER_TYPE \
    --node_warmup_epochs $NODE_WARMUP_EPOCHS \
    --set_metrics_every $SET_METRICS_EVERY \
    --device $DEVICE \
    --save_dir "$SAVE_DIR" \
    --num_workers $NUM_WORKERS \
    --preload \
    --metrics_csv "$SAVE_DIR/training_log.csv"

STATUS=$?
echo "================================================"
echo "End: $(date)"
[ $STATUS -eq 0 ] && echo "OK" || echo "FAILED (exit $STATUS)"
echo "================================================"
exit $STATUS
