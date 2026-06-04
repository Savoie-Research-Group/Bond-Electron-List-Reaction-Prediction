#!/bin/bash
# Submit all binary hierarchical evaluation jobs (one per reaction class).
# Evaluates trained models on train/val/test splits using the corrected evaluation script.

cd "$(dirname "$0")"

echo "================================================"
echo "Submitting Binary Hierarchical Evaluation Jobs"
echo "================================================"
echo ""

for script in eval_bxa.sh eval_ch.sh eval_mi.sh eval_mt.sh eval_oa.sh eval_re.sh eval_tm.sh; do
  echo "Submitting $script"
  qsub "$script"
done

echo ""
echo "================================================"
echo "All evaluation jobs submitted!"
echo "================================================"
echo ""
echo "Jobs submitted:"
echo "  - eval_bin_bxa (BXA - β-X abstraction)"
echo "  - eval_bin_ch  (CH - C-H activation)"
echo "  - eval_bin_mi  (MI - Migratory insertion)"
echo "  - eval_bin_mt  (MT - Metathesis)"
echo "  - eval_bin_oa  (OA - Oxidative addition)"
echo "  - eval_bin_re  (RE - Reductive elimination)"
echo "  - eval_bin_tm  (TM - Transmetallation)"
echo ""
echo "Monitor jobs with: qstat -u $USER"
echo "Check logs in: checkpoints/EXPERIMENTS_FILTERED_DATA/binary_hierarchical/*/eval_*.log"
echo ""
echo "Output CSVs will be saved to:"
echo "  checkpoints/EXPERIMENTS_FILTERED_DATA/binary_hierarchical/*/evaluation_metrics.csv"
echo "================================================"
