# Binary Hierarchical Training Scripts - Update Summary

## Date: 2026-04-13

## Overview
Updated all bash scripts in this directory to use `faster_hierarchical_training_with_plausibility.py` with the new atomic embedding model architecture.

---

## Changes Made to All Scripts

### 1. **Corrected Training Script**
- **Old:** `binary_hierarchical_training.py`
- **New:** `faster_hierarchical_training_with_plausibility.py` ✓

### 2. **Fixed PROJECT_ROOT Path**
- **Old:** `/groups/bsavoie2/bpiguave/EGAT_LINK_PREDICTION`
- **New:** `/groups/bsavoie2/bpiguave/EGAT_Reaction_Exploration` ✓

### 3. **Added Required Feature Dimension Arguments**
```bash
--in_node_feats 8 \
--in_edge_feats 8 \
```
These are required for the new atomic embedding architecture.

### 4. **Removed Invalid Arguments**
- ❌ Removed: `--negative_ratio 2.0` (doesn't exist in this script)
- ❌ Removed: `--break_pos_weight 1.0` (use `--pos_weight_edge` instead)
- ❌ Removed: `--form_pos_weight 1.0` (not used in this script)

### 5. **Updated Arguments**
- ✓ Added: `--edge_weight 5.0` (replaces break_pos_weight/form_pos_weight)
- ✓ Updated: `--early_stop_patience 20` (consistent with data_bxa.sh)

### 6. **Fixed Output/Error Log Paths**
All scripts now correctly point to:
```bash
/groups/bsavoie2/bpiguave/EGAT_Reaction_Exploration/checkpoints/EXPERIMENTS_FILTERED_DATA/binary_hierarchical/{reaction_class}/
```

---

## Updated Scripts

All 7 reaction class scripts have been corrected:

1. ✓ `data_bxa.sh` - Bond Breaking/Addition reactions
2. ✓ `data_ch.sh` - Cyclization/Heterocyclization reactions
3. ✓ `data_mi.sh` - Migration reactions
4. ✓ `data_mt.sh` - Metal coordination reactions
5. ✓ `data_oa.sh` - Oxidative Addition reactions
6. ✓ `data_re.sh` - Reductive Elimination reactions
7. ✓ `data_tm.sh` - Transmetallation reactions

---

## Complete Training Configuration

Each script now runs with these parameters:

```bash
~/.conda/envs/MMFSL/bin/python src/train/faster_hierarchical_training_with_plausibility.py \
    --train_folder "$TRAIN_FOLDER/dgl_format" \
    --val_folder "$VAL_FOLDER/dgl_format" \
    --test_folder "$TEST_FOLDER/dgl_format" \
    --in_node_feats 8 \                    # NEW: Featurizer output dimension
    --in_edge_feats 8 \                    # NEW: Edge feature dimension
    --batch_size 32 \
    --num_epochs 100 \
    --learning_rate 0.0001 \
    --weight_decay 0.0001 \
    --hidden_dim 64 \
    --num_heads 4 \
    --num_layers 3 \
    --dropout 0.1 \
    --plaus_loss_weight 1.0 \              # Plausibility head loss weight
    --node_loss_weight 1.0 \               # Node/reactivity loss weight
    --break_loss_weight 1.0 \              # Bond breaking loss weight
    --form_loss_weight 2.0 \               # Bond forming loss weight (higher)
    --edge_weight 5.0 \                    # UPDATED: Weight for positive edges
    --use_focal_loss \                     # Use focal loss for form prediction
    --focal_alpha 0.25 \                   # Focal loss alpha parameter
    --focal_gamma 2.0 \                    # Focal loss gamma parameter
    --plaus_warmup_epochs 15 \             # Train only plausibility for 15 epochs
    --node_warmup_epochs 25 \              # Train only node/plausibility for 25 epochs
    --plaus_threshold 0.5 \                # Plausibility classification threshold
    --mask_non_plausible \                 # Mask non-plausible graphs in loss
    --early_stop_patience 20 \             # UPDATED: Early stopping patience
    --device cuda \
    --random_seed 42 \
    --num_workers 12 \
    --preload \                            # Preload data into memory
    --save_dir "$SAVE_DIR" \
    --metrics_csv "$METRICS_CSV"
```

---

## Model Architecture

The scripts now train models with:

### Input Features
- **Node features:** 8 dimensions
  - [0]: Atomic number (embedded to 32-dim)
  - [1-7]: 7 scalar features (valence, mass, neighbors, ring flag)
  
- **Edge features:** 8 dimensions (unchanged)

### Model Components
1. **Atomic Embedding Layer:** `nn.Embedding(100, 32)`
   - Maps atomic numbers → 32-dimensional learned vectors
   
2. **EGAT Backbone:** Processes 39-dim node features (32 + 7)
   - 3 layers, 4 heads, 64 hidden dim
   
3. **Prediction Heads:**
   - Plausibility head (graph-level)
   - Node reactivity head (node-level)
   - Bond breaking head (edge-level)
   - Bond forming head (pair-level)

---

## Training Pipeline

### Phase 1: Plausibility Warmup (Epochs 1-15)
- Train only the plausibility head
- Learn to distinguish plausible vs non-plausible reactions

### Phase 2: Node Warmup (Epochs 16-40)
- Train plausibility + node reactivity heads
- Learn which atoms are reactive

### Phase 3: Full Training (Epochs 41-100)
- Train all heads (plausibility, node, break, form)
- Learn complete reaction prediction
- Early stopping if no improvement for 20 epochs

---

## Datasets

Each script uses a different reaction class from:
```
/groups/bsavoie2/bpiguave/EGAT_Reaction_Exploration/Datasets/NEW_FILTERED_DATA/
```

Reaction classes:
- **BXA:** Bond Breaking/Addition
- **CH:** Cyclization/Heterocyclization
- **MI:** Migration
- **MT:** Metal coordination
- **OA:** Oxidative Addition
- **RE:** Reductive Elimination
- **TM:** Transmetallation

---

## Output Locations

### Checkpoints
```
/groups/bsavoie2/bpiguave/EGAT_Reaction_Exploration/checkpoints/EXPERIMENTS_FILTERED_DATA/binary_hierarchical/{reaction_class}/
├── best.pth              # Best validation checkpoint
├── last.pth              # Latest checkpoint
├── training_log.csv      # Detailed metrics per epoch
├── output.log            # Standard output
└── error.log             # Error messages
```

### Metrics CSV
Each `training_log.csv` contains:
- Epoch number
- Train/val/test losses (plausibility, node, break, form, total)
- Train/val/test metrics (AP, F1, AUC, precision, recall)
- Plausible-only metrics (filtered by plausibility threshold)
- Learning rate

---

## How to Use

### Submit All Jobs at Once
```bash
cd /groups/bsavoie2/bpiguave/EGAT_Reaction_Exploration/CRC_scripts/EXPERIMENTS_FILTERED_DATA/binary_hierarchical
./submit_all.sh
```

### Submit Individual Jobs
```bash
qsub data_bxa.sh   # Bond Breaking/Addition
qsub data_ch.sh    # Cyclization/Heterocyclization
qsub data_mi.sh    # Migration
qsub data_mt.sh    # Metal coordination
qsub data_oa.sh    # Oxidative Addition
qsub data_re.sh    # Reductive Elimination
qsub data_tm.sh    # Transmetallation
```

### Check Job Status
```bash
qstat -u bpiguave
```

### Monitor Training Progress
```bash
# Check live output
tail -f /groups/bsavoie2/bpiguave/EGAT_Reaction_Exploration/checkpoints/EXPERIMENTS_FILTERED_DATA/binary_hierarchical/bxa/output.log

# Check for errors
tail -f /groups/bsavoie2/bpiguave/EGAT_Reaction_Exploration/checkpoints/EXPERIMENTS_FILTERED_DATA/binary_hierarchical/bxa/error.log

# Plot training curves
python analysis/plot_hierarchical_plausibility_metrics.py \
    --csv checkpoints/EXPERIMENTS_FILTERED_DATA/binary_hierarchical/bxa/training_log.csv \
    --output checkpoints/EXPERIMENTS_FILTERED_DATA/binary_hierarchical/bxa/training_curves.png
```

---

## GPU Requirements

Each job requests:
- **Cores:** 12 CPUs
- **GPU:** 1× A10 GPU
- **Queue:** `gpu@@crc_a10`
- **Memory:** Default for this configuration

Estimated runtime per job: 6-12 hours (depends on dataset size)

---

## Troubleshooting

### If you get "module not found" errors:
```bash
# Verify conda environment
conda activate MMFSL
python -c "import torch; import dgl; print('All imports OK')"
```

### If you get "file not found" errors:
```bash
# Verify dataset paths exist
ls -la /groups/bsavoie2/bpiguave/EGAT_Reaction_Exploration/Datasets/NEW_FILTERED_DATA/BXA/train/dgl_format/
```

### If you get "embedding dimension mismatch" errors:
- This means you're loading old checkpoints trained without embeddings
- Delete old checkpoints or use `--save_dir` pointing to a new directory

### If training is very slow:
- Check if `--preload` is working (should load data into memory)
- Verify GPU utilization: `nvidia-smi`
- Check number of workers: `--num_workers 12` (should match CPU cores)

---

## Verification Checklist

Before submitting jobs, verify:

- [x] All scripts use `faster_hierarchical_training_with_plausibility.py`
- [x] PROJECT_ROOT points to `EGAT_Reaction_Exploration`
- [x] `--in_node_feats 8` and `--in_edge_feats 8` are specified
- [x] Invalid arguments removed (`--negative_ratio`, `--break_pos_weight`, `--form_pos_weight`)
- [x] Output/error log paths corrected
- [x] All scripts are executable (`chmod +x`)
- [x] Dataset paths exist and contain `dgl_format/` subdirectories
- [x] Output directories will be created automatically

---

## Expected Results

After training completes, you should see:

1. **Checkpoints:** `best.pth` and `last.pth` in each reaction class folder
2. **Metrics CSV:** Complete training history with all metrics
3. **Test Performance:** Final test metrics printed in output.log
4. **Learned Embeddings:** Atomic embeddings saved in checkpoint['model_state']['atom_embed.weight']

Typical performance (approximate, depends on data quality):
- Plausibility AP: 0.85-0.95
- Node AP: 0.70-0.85
- Break AP: 0.65-0.80
- Form AP: 0.60-0.75

---

**Status: ✓ ALL SCRIPTS UPDATED AND READY TO USE**

**Date:** 2026-04-13  
**Updated by:** Claude (AI Assistant)  
**Reviewed for:** Atomic embedding architecture compatibility
