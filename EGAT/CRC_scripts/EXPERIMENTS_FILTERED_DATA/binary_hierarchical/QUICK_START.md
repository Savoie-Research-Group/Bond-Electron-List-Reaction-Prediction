# Quick Start Guide - Binary Hierarchical Training

## ✓ All Scripts Ready to Use

All bash scripts have been updated to use `faster_hierarchical_training_with_plausibility.py` with the new atomic embedding architecture.

---

## Submit All Jobs

```bash
cd /groups/bsavoie2/bpiguave/EGAT_Reaction_Exploration/CRC_scripts/EXPERIMENTS_FILTERED_DATA/binary_hierarchical
./submit_all.sh
```

This will submit 7 jobs (one per reaction class):
- BXA (Bond Breaking/Addition)
- CH (Cyclization/Heterocyclization)
- MI (Migration)
- MT (Metal coordination)
- OA (Oxidative Addition)
- RE (Reductive Elimination)
- TM (Transmetallation)

---

## Submit Individual Jobs

```bash
cd /groups/bsavoie2/bpiguave/EGAT_Reaction_Exploration/CRC_scripts/EXPERIMENTS_FILTERED_DATA/binary_hierarchical

qsub data_bxa.sh   # Bond Breaking/Addition
qsub data_ch.sh    # Cyclization/Heterocyclization
qsub data_mi.sh    # Migration
qsub data_mt.sh    # Metal coordination
qsub data_oa.sh    # Oxidative Addition
qsub data_re.sh    # Reductive Elimination
qsub data_tm.sh    # Transmetallation
```

---

## Monitor Jobs

### Check job status
```bash
qstat -u bpiguave
```

### Watch live output (example for BXA)
```bash
tail -f /groups/bsavoie2/bpiguave/EGAT_Reaction_Exploration/checkpoints/EXPERIMENTS_FILTERED_DATA/binary_hierarchical/bxa/output.log
```

### Check for errors
```bash
tail -f /groups/bsavoie2/bpiguave/EGAT_Reaction_Exploration/checkpoints/EXPERIMENTS_FILTERED_DATA/binary_hierarchical/bxa/error.log
```

---

## Key Changes Made

✓ **Script:** Now uses `faster_hierarchical_training_with_plausibility.py`  
✓ **Path:** Fixed to `EGAT_Reaction_Exploration` (was EGAT_LINK_PREDICTION)  
✓ **Features:** Added `--in_node_feats 8` and `--in_edge_feats 8`  
✓ **Arguments:** Removed invalid arguments (negative_ratio, break_pos_weight, form_pos_weight)  
✓ **Weight:** Using `--edge_weight 5.0` for positive class weighting  
✓ **Logs:** Output/error paths corrected  

---

## Training Configuration

Each job trains with:
- **Architecture:** 64 hidden dim, 4 heads, 3 layers
- **Atomic embeddings:** 32-dimensional learned embeddings for 100 elements
- **Training phases:**
  - Phase 1 (epochs 1-15): Plausibility warmup
  - Phase 2 (epochs 16-40): Node reactivity warmup
  - Phase 3 (epochs 41-100): Full training
- **GPU:** 1× A10
- **CPUs:** 12 cores
- **Memory preloading:** Enabled for faster training

---

## Output Locations

Checkpoints and logs are saved to:
```
/groups/bsavoie2/bpiguave/EGAT_Reaction_Exploration/checkpoints/EXPERIMENTS_FILTERED_DATA/binary_hierarchical/{reaction_class}/
```

Each folder contains:
- `best.pth` - Best validation checkpoint
- `last.pth` - Latest checkpoint
- `training_log.csv` - All metrics per epoch
- `output.log` - Standard output
- `error.log` - Error messages

---

## Estimated Runtime

Per job: **6-12 hours** (depends on dataset size)

---

## After Training

### Load best model
```python
import torch
checkpoint = torch.load('checkpoints/EXPERIMENTS_FILTERED_DATA/binary_hierarchical/bxa/best.pth')
model.load_state_dict(checkpoint['model_state'])
```

### Inspect learned atomic embeddings
```python
embeddings = checkpoint['model_state']['atom_embed.weight']
print(f"Embedding shape: {embeddings.shape}")  # Should be [100, 32]

# Check embeddings for common elements
print(f"C (Z=6): {embeddings[6][:8]}")  # First 8 dimensions
print(f"N (Z=7): {embeddings[7][:8]}")
print(f"O (Z=8): {embeddings[8][:8]}")
```

### Plot training curves
```python
import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv('checkpoints/EXPERIMENTS_FILTERED_DATA/binary_hierarchical/bxa/training_log.csv')

# Plot losses
plt.figure(figsize=(12, 8))
plt.subplot(2, 2, 1)
plt.plot(df['epoch'], df['train_plaus_loss'], label='Train')
plt.plot(df['epoch'], df['val_plaus_loss'], label='Val')
plt.title('Plausibility Loss')
plt.legend()

plt.subplot(2, 2, 2)
plt.plot(df['epoch'], df['train_node_loss'], label='Train')
plt.plot(df['epoch'], df['val_node_loss'], label='Val')
plt.title('Node Loss')
plt.legend()

plt.subplot(2, 2, 3)
plt.plot(df['epoch'], df['train_break_loss'], label='Train')
plt.plot(df['epoch'], df['val_break_loss'], label='Val')
plt.title('Break Loss')
plt.legend()

plt.subplot(2, 2, 4)
plt.plot(df['epoch'], df['train_form_loss'], label='Train')
plt.plot(df['epoch'], df['val_form_loss'], label='Val')
plt.title('Form Loss')
plt.legend()

plt.tight_layout()
plt.savefig('training_curves.png')
```

---

## Troubleshooting

### "Module not found" error
```bash
conda activate MMFSL
python -c "import torch; import dgl; print('OK')"
```

### "Dataset not found" error
```bash
# Check if datasets exist
ls /groups/bsavoie2/bpiguave/EGAT_Reaction_Exploration/Datasets/NEW_FILTERED_DATA/BXA/train/dgl_format/
```

### "Embedding dimension mismatch" error
- Old checkpoints are incompatible
- Use a new `--save_dir` or delete old checkpoints

---

**Ready to submit!** 🚀

See `SCRIPT_UPDATE_SUMMARY.md` for detailed documentation.
