# Part 5 — Reaction-Exploration Analysis

Analysis and figure-generation scripts for the reaction-exploration paper
(*Language-Model-Guided Reaction Enumeration Anticipates Emerging Organometallic
Chemistry*). Parts 1–4 cover the pipeline (fine-tune → enumerate → xTB-validate →
knowledge graph); Part 5 covers the downstream analyses that produce the figures
and tables of that paper.

These scripts consume the **enumerated + xTB-validated reaction set** and the
**Neo4j knowledge graph** released in this paper's Zenodo record (see the root
README for the DOI), plus the 2026 out-of-distribution corpora. They do **not**
retrain or re-enumerate.

## Layout

| Subdirectory | Paper ref | SI section | What it does |
|---|---|---|---|
| `prospective-validation/` | §3.3, Fig. 4, Tables 3–4 | S9 | Extract 2026 molecules → WL-hash → match against the KG → R1/Original/Both provenance + near-miss analyses |
| `statistical-case-study/` | §3.2, Fig. (Statistical), Table 1 | S11 | Per-metal in-distribution→OOD generalization on the 2026 IRC corpus; beam-10 shortlist (Recall@10, oracle) |
| `pd-network/` | §3.2, Fig. 3, Table 2 | S6.5, S8 | Pd reaction-network panels (literature vs enumerated) and frequently-occurring "hub" species |
| `network-topology/` | §3.3.1, §3.5 | Long-range completion; Network topology | Full-KG network structure: long-range completion (percolation, bridges, path collapse), scale-free γ fit, preferential attachment, target utility |
| `ni-case-study/` | §3.1, Fig. 2, Table 1 (Ni) | S10 | Gold σ-bond-change derivation for the Ni carboacylation cycle |

### `prospective-validation/`
- `xyz_to_hashjsonl.py` — XYZ → BEM (via the `ssm_irc_workflow-v9.sif` container) → BEL → WL-hash JSONL; multi-charge sampling (`--charges=-1,0,1`), metal/size/valence filters.
- `submit_hash.sh` — batch wrapper for the above over the 2026 SI corpus.
- `08_check_2026_predictions.py` — matches the 2026 hash set against the KG; classifies each into `r1_only` / `original_only` / `both` / `not_in_kg`; per-paper aggregation (Fig. 4c).
- `09_2026_check.py` — near-miss analyses for unmatched species (isomer coverage, element-count distance, `TRANSFORMS_TO` connectivity).
- `base_rate_null.py` — base-rate null for the R1-only/Original-only provenance ratio: KG composition ratio + subsample slide showing the 3.7 ratio is a volume artifact (SI base-rate-null subsection).
- `bootstrap_prospective.py` — paper-level cluster (block) bootstrap CIs for the coverage fraction and the provenance ratio over the 141 contributing publications (SI bootstrap subsection).

### `statistical-case-study/`
- `make_fig_statistical_case_study.py` — builds the statistical-case-study figure (per-metal dumbbells; F1 vs σ-pair count k).
- `per_element_beam_vs_greedy.py` — per-metal beam-10 vs greedy Top-1 table (S11).
- `shortlist_size_per_element.py` — shortlist size / candidate-space reduction per metal (S11).

### `pd-network/`
- `build_panel_b_real.py`, `build_panel_b_comparison.py` — force-directed Pd-subgraph panels (combined / literature-only / enumeration-only).
- `analyze_pd_hubs.py` — reaction-count ranking and BEL-graph identification of the most frequent species (S6.5).
- `hub_inspection_queries.cypher` — Neo4j/Cypher queries that pull the full chemical-environment of the top hub molecules (charge / coordination / isomer) for the §3.2.1 hub-molecule discussion.
- `interpret_hub_results.py` — parses the Cypher output (CSV/JSON) and renders a human-readable interpretation of each WL-hash's chemical species (Pd-coordination, charge proxy, constitutional isomer).

### `network-topology/`
Full-knowledge-graph network-structure analyses (§3.3.1 long-range completion and §3.5 topology).
All read the Neo4j CSV export directly via `GOLDDIGR_DATA` (no live Neo4j connection needed); stdlib + union-find/BFS.
- `percolation_fullkg.py` — adds enumerated edges to the literature graph and tracks giant-component growth + bridge fraction (long-range completion curve).
- `shortest_path_collapse.py` — same-pair shortest-path contraction and giant-component geodesics/effective diameter (small-world signature).
- `fit_gamma_literature.py` — Clauset–Shalizi–Newman discrete-MLE power-law fit of the literature metal-network degree distribution (γ, k_min).
- `gamma_robustness.py` — subsample-flatness and Mo–S hub-family-removal robustness checks on γ.
- `gamma_consistent.py` — γ under an identical single-role degree definition for the literature vs enumerated networks (the exponent-preservation check).
- `gamma_gof_bootstrap.py` — semiparametric bootstrap goodness-of-fit p-value for the power-law model.
- `pref_attachment.py` — degree enrichment of matched 2026 species versus a size-matched random-KG null.
- `pref_attachment_robust.py` — recomputes the hub enrichment on literature-only edges (enumeration-inflation control).
- `pref_attachment_permtest.py` — permutation test for the hub-enrichment significance (median degree, top-1% fraction).
- `target_utility.py` — mechanistic-neighborhood size of 2026 targets under literature-only vs full (enumeration-augmented) edges.
- `densification.py` — densification exponent (cumulative reactions versus species, by publication year).
- `make_figure_scalefree.py` — builds the scale-free figure (degree CCDF + 2026 hub enrichment); reads `GOLDDIGR_DATA`, writes to `GOLDDIGR_OUT`.

### `ni-case-study/`
- `Ni-MultiStep-Prediction-sigma_changes-updated-3.py` — derives the gold σ-bond-change strings for each of the six Ni-cycle steps from DFT-optimized reactant/product geometries (the `sigma_changes.py` of SI S10).

## Running notes
- **Neo4j scripts** (`08_*`, `09_*`, `pd-network/*`) connect via the Bolt driver.
  Set `NEO4J_URI`, `NEO4J_USER`, `NEO4J_PASS` (the in-script defaults are
  placeholders — `bolt://localhost:7687`, `neo4j`, `your_password`). Load the KG
  dump from the Zenodo record first (Part 4 import path).
- **Input data paths** in several scripts are absolute paths from the original
  HPC runs. Edit the `BASE` / input-path constants at the top of each script to
  point at the corresponding files unpacked from the Zenodo data record (the
  enumerated-reaction JSONL, the 2026 corpora, and the prediction CSVs).
- The container reference is `ssm_irc_workflow-v9.sif`, distributed with the
  Zenodo data record (see SI S5).
