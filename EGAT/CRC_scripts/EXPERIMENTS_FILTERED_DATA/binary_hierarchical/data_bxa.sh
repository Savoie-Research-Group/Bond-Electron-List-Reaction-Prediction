#!/bin/bash
#$ -M bpiguave@nd.edu
#$ -m abe
#$ -pe smp 12
#$ -q gpu@@crc_a10
#$ -l gpu_card=1
#$ -N filtered_bin_bxa
#$ -o /groups/bsavoie2/bpiguave/EGAT_Reaction_Exploration/checkpoints/EXPERIMENTS_FILTERED_DATA/binary_hierarchical/bxa/output.log
#$ -e /groups/bsavoie2/bpiguave/EGAT_Reaction_Exploration/checkpoints/EXPERIMENTS_FILTERED_DATA/binary_hierarchical/bxa/error.log

module load conda
module load cuda
conda activate MMFSL

PROJECT_ROOT='/groups/bsavoie2/bpiguave/EGAT_Reaction_Exploration'
DATASET_FOLDER="${PROJECT_ROOT}/Datasets/NEW_FILTERED_DATA/BXA"
TRAIN_FOLDER=$DATASET_FOLDER/train
VAL_FOLDER=$DATASET_FOLDER/val
TEST_FOLDER=$DATASET_FOLDER/test

SAVE_DIR="${PROJECT_ROOT}/checkpoints/EXPERIMENTS_FILTERED_DATA/binary_hierarchical/bxa"
METRICS_CSV="${SAVE_DIR}/training_log.csv"
mkdir -p "$SAVE_DIR"

which python
echo "Binary hierarchical training — NEW_FILTERED_DATA / BXA"
echo "================================================"
echo "Start time: $(date)"
echo "Running on: $(hostname)"
echo "SAVE_DIR: $SAVE_DIR"
echo "================================================"

cd "$PROJECT_ROOT"

~/.conda/envs/MMFSL/bin/python src/train/faster_hierarchical_training_with_plausibility.py \
    --train_folder "$TRAIN_FOLDER/dgl_format" \
    --val_folder "$VAL_FOLDER/dgl_format" \
    --test_folder "$TEST_FOLDER/dgl_format" \
    --in_node_feats 8 \
    --in_edge_feats 8 \
    --batch_size 32 \
    --num_epochs 100 \
    --learning_rate 0.0001 \
    --weight_decay 0.0001 \
    --hidden_dim 64 \
    --num_heads 4 \
    --num_layers 3 \
    --dropout 0.1 \
    --plaus_loss_weight 1.0 \
    --node_loss_weight 1.0 \
    --break_loss_weight 1.0 \
    --form_loss_weight 2.0 \
    --edge_weight 5.0 \
    --use_focal_loss \
    --focal_alpha 0.25 \
    --focal_gamma 2.0 \
    --plaus_warmup_epochs 15 \
    --node_warmup_epochs 25 \
    --plaus_threshold 0.5 \
    --mask_non_plausible \
    --early_stop_patience 20 \
    --device cuda \
    --random_seed 42 \
    --num_workers 12 \
    --preload \
    --save_dir "$SAVE_DIR" \
    --metrics_csv "$METRICS_CSV"

echo "================================================"
echo "End time: $(date)"
echo "================================================"
