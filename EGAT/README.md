# EGAT expert model

Edge-augmented Graph Attention (EGAT) expert model — the structural baseline
compared against the BEL-LLM in *"LLM and Expert model for Reaction Exploration
for Organometallics and Catalysis."*

- **Per-class** (`binary_hierarchical`): `HierarchicalReactionModel` + a plausibility
  head; hidden 64 / 4 heads / 3 layers; train
  `src/train/faster_hierarchical_training_with_plausibility.py`, eval
  `src/eval/evaluate_faster_hierarchical.py`.
- **Class-agnostic**: same model without the plausibility head; hidden 128 / 5 heads
  / 4 layers; train `src/train/agnostic_hierarchical_training.py`, eval
  `src/eval/evaluate_hierarchical_predicted.py`; dataset parser
  `src/data/agnostic20_dataset_parser.py`.
- Trained/evaluated on the same molSimplify data and labels as the BEL-LLM.
  Submission scripts under `CRC_scripts/`. Weights archived at Zenodo
  `https://doi.org/10.5281/zenodo.20534536`.

Requires `torch`, `dgl`, `scikit-learn`, `numpy`, `networkx`, `rdkit`.

Author: Bryan Piguave (Savoie Research Group). Released under the MIT License;
see the repository LICENSE. Zhao Li and Bryan Piguave contributed equally.
