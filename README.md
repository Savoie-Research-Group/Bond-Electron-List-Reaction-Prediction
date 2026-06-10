# Code — *LLM and Expert model for Reaction Exploration for Organometallics and Catalysis*

Data-curation, model-training, evaluation, and analysis code for the BEL-LLM
approach to organometallic reactive-site prediction (and the surrounding
reaction-exploration pipeline). The code is organized into the stages of the
workflow described in the paper.

## Repository layout

```
Scripts/
├── Other-Tools/
│   ├── jsonl-cleansing/         # raw JSONL -> compressed adjacency/BEL; filtering, balancing, token counts
│   │   └── bem2llm/             # bond-electron-matrix (BEM) -> LLM BEL text format
│   └── metal_ligand_pkg_clean/  # rule-based reaction-class checkers + corpus building
│       ├── *_only_checker.py     # the seven per-class checkers (OA/RE/CH/BXA(=BAE)/MI/TM/MET) + Fail* variants
│       ├── bel_parser.py         # parse BEL files into the records the checkers consume
│       ├── helper/               # SFT-corpus builders (positives/negatives, path/direction handling)
│       └── metal_ligand/         # importable package: matrices, electron counting, labels, YARP helpers
├── Part1-LLM-Finetune/          # LoRA fine-tuning + evaluation (Unsloth/trl)
│   ├── train_unsloth_h200_v3.py  #   training entrypoint
│   ├── eval_pn_format_v2.py      #   evaluation (applicability + pair/atom/breaking/forming metrics)
│   └── gpu_job.submit            #   SGE submission example (+ example .out logs)
├── Part2-LLM-Enumerate/         # batched prediction / reaction enumeration with a trained model
├── Part3-xTB-Enumeration/       # xTB + SSM/IRC enumeration workflow (incl. container workflow + GSM templates)
├── Part4-KnowledgeGraph/        # Neo4j import + example Cypher queries
└── Part5-Analysis/              # reaction-exploration paper: prospective validation, statistical case study, Pd network, Ni case study
    ├── prospective-validation/  #   2026 KG-matching + near-miss (SI S9, Fig 4)
    ├── statistical-case-study/  #   per-metal OOD + beam-10 shortlist (SI S11, Table 1)
    ├── pd-network/              #   Pd subgraph panels + hub species (SI S6.5/S8, Fig 3)
    └── ni-case-study/           #   gold sigma-bond-change derivation (SI S10, Fig 2)
```

Parts 1–4 cover the BEL-LLM pipeline (train -> enumerate -> xTB-validate -> knowledge
graph); Part 5 holds the downstream analyses for the reaction-exploration paper and
consumes that paper's Zenodo data record. See `Part5-Analysis/README.md`.

Note: a few scratch/alternate variants are kept for completeness (e.g.
`*-wrong.py`, `bad-*.sh`, `debug_*.py`, `SECOND-*`, `*-new`); the canonical
scripts are the unsuffixed ones.

## Dependencies

See `requirements.txt` for the Python packages. Several stages also rely on
external tools that are **not** pip-installable and must be available separately:

- **YARP** (Savoie-group reaction toolkit) — adjacency/`table_generator`, used by `metal_ligand`.
- **xTB**, **GSM/SSM**, and **ORCA** — semiempirical optimization, growing-string, and IRC for Part 3.
- **molSimplify** — geometry strings used in the dataset (see the paper/SI).
- **Neo4j** — graph database for Part 4.
- **Unsloth** — accelerates LoRA fine-tuning in Part 1 (install per Unsloth's instructions for your CUDA/torch).

## Data and models

- **Reaction dataset (Gold-DIGR):** Zenodo `https://zenodo.org/records/17503279`
- **Trained models (BEL-LLM LoRA adapters + EGAT checkpoints):** Zenodo `https://doi.org/10.5281/zenodo.20534536`
- **LoRA adapters (loadable with PEFT):** Hugging Face `https://huggingface.co/Savoie-Lab/bel-llm-qwen2.5-3b-adapters`

## Reproducing the main result (BEL-LLM)

1. Build corpora: `Other-Tools/jsonl-cleansing` (serialization) + `Other-Tools/metal_ligand_pkg_clean` (class assignment + SFT-corpus building).
2. Fine-tune: `Part1-LLM-Finetune/train_unsloth_h200_v3.py` (LoRA r=128, α=2048 on `Qwen2.5-3B-Instruct`).
3. Evaluate: `Part1-LLM-Finetune/eval_pn_format_v2.py` (produces the applicability / pair / atom / breaking / forming metrics in Tables 1–5).

## Authors and contributions

- **Zhao Li** — BEL-LLM approach: dataset curation, BEL serialization, rule-based
  reaction-class checkers, LoRA fine-tuning and evaluation, enumeration, knowledge graph
  (`Scripts/`).
- **Bryan Piguave** — EGAT expert model: graph construction, model, training and
  evaluation (`EGAT/`, added separately).

**Zhao Li and Bryan Piguave (Savoie Research Group) contributed equally to this
work.** The two halves are released together to support the paper; each author
retains authorship of their respective subtree in the commit history.

## License

Released under the **MIT License** (see [`LICENSE`](LICENSE)).
Copyright (c) 2026 Zhao Li and Bryan Piguave, Savoie Research Group.

