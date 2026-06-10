# Reaction Knowledge Graph Pipeline

Build a Neo4j knowledge graph from reaction JSONL data for synthesis route
planning and literature linking.

## Graph Schema

```
(:Molecule)-[:IS_REACTANT]->(:Reaction)-[:YIELDS]->(:Molecule)
                                  |
                            [:HAS_REPORT]
                                  |
                             (:Report)---[:REPORTED_IN]--->(:Paper)
```

- **Molecule** — keyed by `wl_hash` (unique molecular graph topology)
- **Reaction** — keyed by `reactant_hash + "_" + product_hash` (the transformation)
- **Report** — one per JSONL entry (an observation: barriers, direction, source file)
- **Paper** — keyed by `doi`

## Workflow

### Step 1: Convert JSONL → CSV

```bash
python 01_jsonl_to_csv.py /path/to/reactions.jsonl ./neo4j_csv/
```

This reads your full JSONL, deduplicates molecules/reactions/papers, and writes
10 CSV files (4 node files + 6 relationship files: `is_reactant`, `yields`,
`spectates`, `transforms_to`, `has_report`, `reported_in`) in Neo4j bulk import
format.

Memory: ~4-8 GB for 1.3M entries. Request an interactive HPC node with
sufficient memory.

### Step 2: Bulk import into Neo4j

```bash
neo4j stop
bash 02_import.sh ./neo4j_csv/
```

This runs `neo4j-admin database import full` against the stopped database.
Should complete in a few minutes for 1.3M entries.

To rebuild the published graph without regenerating the CSVs, download
`neo4j_csv.tar.gz` from this paper's Zenodo data record (see the root README for
the DOI), `tar xf neo4j_csv.tar.gz`, and point Step 2 at the extracted directory.
A small `example_neo4j_csv/` (generated from `a55a573b9e55f0e5.jsonl`) is included
here so the import path can be smoke-tested without the full 1.2 GB download:

```bash
bash 02_import.sh ./example_neo4j_csv/
```

### Step 3: Post-import setup

```bash
neo4j start
sleep 30  # wait for startup
cypher-shell -u neo4j -p your_password < 03_post_import.cypher
```

Creates constraints, indexes, and runs validation queries to verify the graph
looks correct.

### Step 4: Explore

Open Neo4j Browser (http://localhost:7474) and try queries from
`04_example_queries.cypher`. Key capabilities:

- **One-step retrosynthesis**: find all precursors of a target molecule
- **Multi-step route finding**: variable-length paths through the reaction network
- **Shortest path**: between any two molecules
- **Barrier filtering**: find low-energy pathways (for enumerated reactions)
- **Literature lookup**: which papers report a given transformation

### Step 5 (later): Incremental updates

```bash
pip install neo4j --break-system-packages
export NEO4J_PASSWORD=your_password
python 05_incremental_load.py /path/to/new_reactions.jsonl
```

Uses the Python driver with batched MERGE statements to add new data to the
running database without duplicates.

## Files

| File | Purpose |
|------|---------|
| `01_jsonl_to_csv.py` | JSONL → Neo4j bulk import CSVs |
| `02_import.sh` | Run `neo4j-admin database import` |
| `03_post_import.cypher` | Constraints, indexes, validation |
| `04_example_queries.cypher` | Route planning & analytics queries |
| `05_incremental_load.py` | Add new data to running DB |

## Requirements

- Python 3.8+ (no external packages needed for steps 1-4)
- Neo4j Community 5.x with Java 17+
- `neo4j` Python package (only for step 5, incremental loads)

