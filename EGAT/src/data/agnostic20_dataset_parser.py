"""
Dataset parser for Agnostic-20 reaction data.

Prompt format: compact text graph (reactant_graph: block, no JSON).
Response format: ATOM1-ATOM2:before>after;... (no P|/N| prefix).

All reactions assumed plausible (no plausibility filtering needed).
Produces DGL-compatible pickle files identical in schema to existing datasets.

Parallelism: --workers N uses multiprocessing.Pool for parsing.
Each worker initializes its own MoleculeFeaturizer to avoid fork-safety issues.
"""

import json
import argparse
import os
import pickle
import multiprocessing as mp
from functools import partial
from typing import Any, Dict, List, Optional, Tuple
from tqdm import tqdm
import numpy as np

# Project imports — run from EGAT_Reaction_Exploration root
from compact_text_graph import (
    parse_compact_reactant_graph_body,
    extract_reactant_graph_body,
)
from src.data.featurizer import MoleculeFeaturizer
from src.data.utilities.graph_parser import (
    _parse_transition_strings,
    create_reactive_labels,
)

# ── response token normalisation ───────────────────────────────────────────
_NORM = {"n": "NaN", "nan": "NaN", "none": "NaN", "null": "NaN"}


def _norm(s: str) -> str:
    return _NORM.get(s.strip().lower(), s.strip())


# ── worker-process featurizer (initialised once per worker via Pool initializer)
_worker_featurizer: Optional[MoleculeFeaturizer] = None


def _init_worker() -> None:
    global _worker_featurizer
    _worker_featurizer = MoleculeFeaturizer()


# ── response parser ─────────────────────────────────────────────────────────

def parse_agnostic_response(response: str) -> Dict[str, Any]:
    """
    Parse bare semicolon-delimited response (no P|/N| prefix).
    Example: Al0-N1:n>1;Al0-O62:1>n;C63-O61:1>n
    """
    response = (response or "").strip()
    if not response or response.upper() in ("NONE", "N|NONE"):
        return {"reactive_pairs": [], "reactive_atoms": [], "Plausible": False}

    if "|" in response:
        kind, response = response.split("|", 1)
        if kind.strip().upper() == "N":
            return {"reactive_pairs": [], "reactive_atoms": [], "Plausible": False}

    pairs: List[List[str]] = []
    for seg in response.split(";"):
        seg = seg.strip()
        if not seg or ":" not in seg:
            continue
        left, right = seg.rsplit(":", 1)
        if "-" not in left or ">" not in right:
            continue
        a1, a2 = left.split("-", 1)
        before, after = right.split(">", 1)
        pairs.append([a1.strip(), a2.strip(), f"{_norm(before)} -> {_norm(after)}"])

    reactive_atoms = sorted({str(p[i]) for p in pairs for i in (0, 1)})
    return {"reactive_pairs": pairs, "reactive_atoms": reactive_atoms, "Plausible": bool(pairs)}


# ── single-entry parser ──────────────────────────────────────────────────────

def parse_entry(entry: Dict[str, Any], source_index: int, source_file: str) -> Dict[str, Any]:
    featurizer = _worker_featurizer
    if featurizer is None:
        # Fallback for single-process mode
        featurizer = MoleculeFeaturizer()

    prompt = entry.get("prompt", "")
    response = entry.get("response", "")

    graph_body = extract_reactant_graph_body(prompt)
    if graph_body is None:
        raise ValueError("No reactant_graph: block in prompt")

    graph_data = parse_compact_reactant_graph_body(graph_body)
    atoms = graph_data.get("atoms", [])
    bonds = graph_data.get("bonds", [])

    if not atoms or not bonds:
        raise ValueError(f"Empty graph: {len(atoms)} atoms, {len(bonds)} bonds")

    resp = parse_agnostic_response(response)
    reactive_pairs = resp.get("reactive_pairs", []) or []
    reactive_atoms = resp.get("reactive_atoms", []) or []

    if reactive_pairs and not reactive_atoms:
        reactive_atoms = sorted({str(p[i]) for p in reactive_pairs for i in (0, 1)})
    if not reactive_pairs:
        reactive_atoms = []

    atom_id_map = {atom["id"]: i for i, atom in enumerate(atoms)}

    node_features = featurizer.create_node_features(atoms, bonds)
    edge_features = featurizer.create_edge_features(bonds, atoms)
    node_labels = create_reactive_labels(atoms, reactive_atoms)

    (
        breaking_pairs_ids,
        breaking_pairs_idx,
        forming_pairs_ids,
        forming_pairs_idx,
        break_labels_initial,
        edge_labels_initial,
    ) = _parse_transition_strings(reactive_pairs, bonds, atoms, atom_id_map)

    src = np.array([atom_id_map.get(b["i"], -1) for b in bonds])
    dst = np.array([atom_id_map.get(b["j"], -1) for b in bonds])
    src_full = np.concatenate([src, dst])
    dst_full = np.concatenate([dst, src])
    edge_feats = np.concatenate([edge_features, edge_features])
    edge_lbls = np.concatenate([edge_labels_initial, edge_labels_initial])
    edge_break_lbls = np.concatenate([break_labels_initial, break_labels_initial])

    all_idx = set(range(len(atoms)))
    isolated = sorted(all_idx - (set(src_full) | set(dst_full)))
    if isolated:
        iso = np.array(isolated)
        src_full = np.concatenate([src_full, iso])
        dst_full = np.concatenate([dst_full, iso])
        edge_feats = np.concatenate([edge_feats, np.zeros((len(iso), edge_feats.shape[1]))])
        edge_lbls = np.concatenate([edge_lbls, np.zeros(len(iso))])
        edge_break_lbls = np.concatenate([edge_break_lbls, np.zeros(len(iso), dtype=np.int32)])

    return {
        "node_features": node_features,
        "edge_features": edge_feats,
        "src_nodes": src_full,
        "dst_nodes": dst_full,
        "node_labels": node_labels,
        "edge_labels": edge_lbls,
        "edge_break_labels": edge_break_lbls,
        "breaking_pairs_ids": breaking_pairs_ids,
        "breaking_pairs_idx": breaking_pairs_idx,
        "forming_pairs_ids": forming_pairs_ids,
        "forming_pairs_idx": forming_pairs_idx,
        "breaking_count": len(breaking_pairs_ids),
        "forming_count": len(forming_pairs_ids),
        "atom_ids": [a["id"] for a in atoms],
        "atom_elements": [a["el"] for a in atoms],
        "atom_valence_electrons": [a.get("e", 0) for a in atoms],
        "bond_sources": [b["i"] for b in bonds],
        "bond_targets": [b["j"] for b in bonds],
        "bond_orders": [b["order"] for b in bonds],
        "raw_atoms": atoms,
        "raw_bonds": bonds,
        "atom_id_map": atom_id_map,
        "reactive_atoms": reactive_atoms,
        "reactive_pairs": reactive_pairs,
        "num_atoms": len(atoms),
        "num_bonds": len(bonds),
        "num_reactive_atoms": int(node_labels.sum()),
        "num_reactive_pairs": len(reactive_pairs),
        "source_index": source_index,
        "source_file": source_file,
        "reaction_class": "agnostic",
        "plausible_class": "True",
        "raw_response": response,
    }


# ── worker shim (must be module-level for pickle) ────────────────────────────

def _parse_worker(args: Tuple[Dict[str, Any], int, str]) -> Tuple[int, Optional[Dict], Optional[str]]:
    entry, idx, source_file = args
    try:
        result = parse_entry(entry, idx, source_file)
        return idx, result, None
    except Exception as exc:
        return idx, None, str(exc)


# ── I/O helpers ──────────────────────────────────────────────────────────────

def load_jsonl(path: str) -> List[Dict[str, Any]]:
    data = []
    with open(path, "r") as f:
        for line in tqdm(f, desc=f"Loading {os.path.basename(path)}", unit="line"):
            line = line.strip()
            if line:
                data.append(json.loads(line))
    return data


def save_dgl_format(parsed: List[Dict[str, Any]], out_dir: str) -> None:
    os.makedirs(out_dir, exist_ok=True)
    for i, entry in enumerate(tqdm(parsed, desc="Saving pickles", unit="graph")):
        record = {
            "node_features": entry["node_features"],
            "edge_features": entry["edge_features"],
            "src_nodes": entry["src_nodes"],
            "dst_nodes": entry["dst_nodes"],
            "node_labels": entry["node_labels"],
            "edge_labels": entry["edge_labels"],
            "edge_break_labels": entry["edge_break_labels"],
            "forming_pairs_idx": entry["forming_pairs_idx"],
            "breaking_pairs_idx": entry["breaking_pairs_idx"],
            "forming_pairs_ids": entry["forming_pairs_ids"],
            "breaking_pairs_ids": entry["breaking_pairs_ids"],
            "atom_elements": entry["atom_elements"],
            "atom_ids": entry["atom_ids"],
            "bond_orders": entry["bond_orders"],
            "raw_atoms": entry["raw_atoms"],
            "raw_bonds": entry["raw_bonds"],
            "metadata": {
                "reaction_class": entry["reaction_class"],
                "plausible_class": entry["plausible_class"],
                "num_atoms": entry["num_atoms"],
                "num_bonds": entry["num_bonds"],
                "num_reactive_atoms": entry["num_reactive_atoms"],
                "num_reactive_pairs": entry["num_reactive_pairs"],
                "forming_count": entry["forming_count"],
                "breaking_count": entry["breaking_count"],
                "source_index": entry["source_index"],
                "source_file": entry["source_file"],
            },
        }
        with open(os.path.join(out_dir, f"graph_{i}.pkl"), "wb") as f:
            pickle.dump(record, f, protocol=pickle.HIGHEST_PROTOCOL)

    with open(os.path.join(out_dir, "metadata.json"), "w") as f:
        json.dump(
            {"total_graphs": len(parsed), "graph_files": [f"graph_{i}.pkl" for i in range(len(parsed))]},
            f, indent=2,
        )


# ── main ──────────────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser(description="Build Agnostic-20 graph dataset (parallel)")
    ap.add_argument("--input_file", required=True)
    ap.add_argument("--output_dir", required=True)
    ap.add_argument("--workers", type=int, default=max(1, mp.cpu_count() - 1),
                    help="Worker processes for parallel parsing (default: nCPU-1)")
    ap.add_argument("--chunksize", type=int, default=64,
                    help="Entries per Pool task (default: 64)")
    args = ap.parse_args()

    import datetime
    print(f"Input  : {args.input_file}")
    print(f"Output : {args.output_dir}")
    print(f"Workers: {args.workers}")
    print(f"Start  : {datetime.datetime.now()}")

    data = load_jsonl(args.input_file)
    n = len(data)
    print(f"Loaded {n} entries")

    tasks = [(entry, i, args.input_file) for i, entry in enumerate(data)]

    parsed_map: Dict[int, Dict] = {}
    failed: List[Dict] = []

    with mp.Pool(processes=args.workers, initializer=_init_worker) as pool:
        for idx, result, err in tqdm(
            pool.imap_unordered(_parse_worker, tasks, chunksize=args.chunksize),
            total=n, desc="Parsing", unit="entry"
        ):
            if err is not None:
                failed.append({"index": idx, "reason": err})
            else:
                parsed_map[idx] = result

    # Restore original order for deterministic file naming
    parsed = [parsed_map[i] for i in sorted(parsed_map)]

    print(f"\nParsed OK : {len(parsed)}")
    print(f"Failed    : {len(failed)}")

    os.makedirs(args.output_dir, exist_ok=True)
    save_dgl_format(parsed, os.path.join(args.output_dir, "dgl_format"))

    if failed:
        failed_path = os.path.join(args.output_dir, "failed_entries.json")
        with open(failed_path, "w") as f:
            json.dump(failed, f, indent=2)
        print(f"Failed entries -> {failed_path}")

    if parsed:
        na  = sum(e["num_atoms"]          for e in parsed) / len(parsed)
        nb  = sum(e["num_bonds"]          for e in parsed) / len(parsed)
        nra = sum(e["num_reactive_atoms"] for e in parsed) / len(parsed)
        nrp = sum(e["num_reactive_pairs"] for e in parsed) / len(parsed)
        brk = sum(e["breaking_count"]     for e in parsed) / len(parsed)
        frm = sum(e["forming_count"]      for e in parsed) / len(parsed)
        print(f"\nMeans — atoms:{na:.1f}  bonds:{nb:.1f}  react-atoms:{nra:.2f}"
              f"  react-pairs:{nrp:.2f}  break:{brk:.2f}  form:{frm:.2f}")

    print(f"Done: {datetime.datetime.now()}")


if __name__ == "__main__":
    main()
