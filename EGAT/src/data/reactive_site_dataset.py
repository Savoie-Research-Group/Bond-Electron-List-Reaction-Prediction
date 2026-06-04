import os
import json
import pickle
import numpy as np
import torch
import dgl
from torch.utils.data import Dataset
from typing import List, Dict, Tuple, Optional, Any
import random
import re
import sys


class ReactiveSiteDataset(Dataset):
    """
    Dataset for reactive site prediction based on pickles produced by graph_dataset_parser.py.

    For Graphormer (global attention + shortest-path distance bias on all atom pairs), use
    ``graphormer_pipeline.data.graphormer_dataset.GraphormerReactionDataset`` and
    ``graphormer_collate_fn`` instead of this class.

    Each sample is a tuple:
      (graph, node_labels, edge_labels, forming_pairs_idx, breaking_pairs_idx, plaus_label)

    - graph: DGLGraph with node/edge features loaded from pickle
    - node_labels: LongTensor shape [num_nodes] with 0/1 for reactive atoms
    - edge_labels: LongTensor shape [num_edges] with 0/1 for breaking edges (duplicated directions)
    - forming_pairs_idx: list of (u, v) or (u, v, transition_str) from pickle (response order)
    - breaking_pairs_idx: same shape; collate uses only u, v
    """
    
    def __init__(
        self,
        data_folder: str,
        random_seed: int = 42,
        preload: bool = False,
        max_samples: Optional[int] = None,
        edit_labels_jsonl: Optional[str] = None,
    ):
        self.data_folder = data_folder
        self.random_seed = random_seed
        self.preload = preload
        self.max_samples = max_samples
        self.edit_labels_jsonl = edit_labels_jsonl
        self._edit_labels_by_file: Dict[str, Dict[str, Any]] = {}
        if edit_labels_jsonl:
            with open(edit_labels_jsonl, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    rec = json.loads(line)
                    abs_p = rec.get("pickle_abs_path")
                    if abs_p:
                        self._edit_labels_by_file[os.path.normpath(abs_p)] = rec
                    # Legacy: basename-only keys collide when train/val/test share graph_*.pkl names
                    self._edit_labels_by_file.setdefault(rec["file"], rec)

        self._file_paths: List[str] = []
        self._samples: List[Any] = []

        random.seed(random_seed)
        np.random.seed(random_seed)
        torch.manual_seed(random_seed)

        self._load_data()

    def _list_pickle_files(self) -> List[str]:
        paths: List[str] = []
        if not os.path.isdir(self.data_folder):
            return paths
        pattern = re.compile(r'^graph_(\d+)\.pkl$')
        for fname in os.listdir(self.data_folder):
            m = pattern.match(fname)
            if m:
                paths.append(os.path.join(self.data_folder, fname))
        # sort by index
        paths.sort(key=lambda p: int(re.search(r'(\d+)', os.path.basename(p)).group(1)))
        if self.max_samples is not None:
            paths = paths[: self.max_samples]
        return paths

    def _load_data(self):
        self._file_paths = self._list_pickle_files()
        if self.preload:
            for fp in self._file_paths:
                self._samples.append(self._load_single(fp))

    def _load_single(self, pickle_path: str):
        with open(pickle_path, 'rb') as f:
            data: Dict[str, Any] = pickle.load(f)
        # features
        node_feats = data.get('node_features', None)
        edge_feats = data.get('edge_features', None)
        src = data.get('src_nodes', None)
        dst = data.get('dst_nodes', None)
        node_labels_np = data.get('node_labels', None)
        edge_labels_np = data.get('edge_labels', None)

        if node_feats is None or edge_feats is None or src is None or dst is None:
            raise ValueError(f"Missing fields in {pickle_path}")

        def _tensor_row_count(x: Any) -> int:
            if isinstance(x, np.ndarray):
                return int(x.shape[0])
            if torch.is_tensor(x):
                return int(x.shape[0])
            return len(x)

        # Build DGLGraph
        g = dgl.graph((torch.as_tensor(src, dtype=torch.int64), torch.as_tensor(dst, dtype=torch.int64)))
        nn_g, ne_g = g.num_nodes(), g.num_edges()
        nr, er = _tensor_row_count(node_feats), _tensor_row_count(edge_feats)
        if nr != nn_g:
            raise ValueError(
                f"{pickle_path}: node_features has {nr} rows but DGL graph has {nn_g} nodes "
                "(src/dst imply max index + 1); fix pickle or parser."
            )
        if er != ne_g:
            raise ValueError(
                f"{pickle_path}: edge_features has {er} rows but DGL graph has {ne_g} edges."
            )

        if isinstance(node_feats, np.ndarray):
            g.ndata['feat'] = torch.as_tensor(node_feats, dtype=torch.float32)
        else:
            g.ndata['feat'] = torch.tensor(node_feats, dtype=torch.float32)
        if isinstance(edge_feats, np.ndarray):
            g.edata['feat'] = torch.as_tensor(edge_feats, dtype=torch.float32)
        else:
            g.edata['feat'] = torch.tensor(edge_feats, dtype=torch.float32)

        # Labels
        node_labels = torch.as_tensor(node_labels_np, dtype=torch.long) if node_labels_np is not None else torch.zeros(g.num_nodes(), dtype=torch.long)
        # Handle edge_labels: for graphs with no reactions, edge_labels_np might be empty array []
        # We need to ensure edge_labels matches g.num_edges() for proper batching
        if edge_labels_np is None:
            edge_labels = torch.zeros(g.num_edges(), dtype=torch.long)
        else:
            edge_labels_tmp = torch.as_tensor(edge_labels_np, dtype=torch.long)
            # If edge_labels is empty or wrong size, pad/truncate to match num_edges
            if edge_labels_tmp.size(0) == 0 or edge_labels_tmp.size(0) != g.num_edges():
                # For graphs with no reactions, all edges should be labeled as 0 (non-breaking)
                edge_labels = torch.zeros(g.num_edges(), dtype=torch.long)
            else:
                edge_labels = edge_labels_tmp
        if 'edge_break_labels' in data:
            # keep explicit break labels as separate channel if desired later
            g.edata['break'] = torch.as_tensor(data['edge_break_labels'], dtype=torch.long)

        # Pairs metadata
        forming_pairs_idx = data.get('forming_pairs_idx', []) or []
        breaking_pairs_idx = data.get('breaking_pairs_idx', []) or []

        # Plausibility label from metadata (string -> boolean int)
        meta = data.get('metadata', {}) or {}
        plaus_raw = meta.get('plausible_class', None)
        if isinstance(plaus_raw, str):
            plaus_label = 1 if plaus_raw.lower() == 'true' else 0
        elif isinstance(plaus_raw, (bool, np.bool_)):
            plaus_label = 1 if bool(plaus_raw) else 0
        else:
            # Fallback: treat any presence of reactive nodes in labels as plausible
            plaus_label = int(torch.as_tensor(node_labels, dtype=torch.long).sum().item() > 0)

        base = (g, node_labels, edge_labels, forming_pairs_idx, breaking_pairs_idx, plaus_label)
        if self.edit_labels_jsonl:
            key_abs = os.path.normpath(os.path.abspath(pickle_path))
            rec = self._edit_labels_by_file.get(key_abs)
            if rec is None:
                rec = self._edit_labels_by_file.get(os.path.basename(pickle_path))
            if rec is None:
                raise KeyError(
                    f"No edit label row for {pickle_path} (try abs path or basename) in {self.edit_labels_jsonl}"
                )
            focal = int(rec["focal_atom_label"])
            edit_c = int(rec["edit_class_label"])
            n_nodes = g.num_nodes()
            if focal >= 0 and n_nodes > 0:
                focal = min(focal, n_nodes - 1)
            focal_t = torch.tensor([focal], dtype=torch.long)
            edit_t = torch.tensor([edit_c], dtype=torch.long)
            return base + (focal_t, edit_t)
        return base

    def __len__(self) -> int:
        return len(self._file_paths) if not self.preload else len(self._samples)

    def __getitem__(self, idx: int):
        if self.preload:
            return self._samples[idx]
        return self._load_single(self._file_paths[idx])


def reactive_site_collate_fn(
    batch: List[Tuple[dgl.DGLGraph, torch.Tensor, torch.Tensor, list, list, int]],
) -> Tuple[dgl.DGLGraph, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    graphs, node_labels_list, edge_labels_list, forming_pairs_lists, breaking_pairs_lists, plaus_labels_list = zip(*batch)
    batched_graph = dgl.batch(graphs)

    # Concatenate node and edge labels to match DGL concatenation
    node_labels = torch.cat(node_labels_list, dim=0)
    edge_labels = torch.cat(edge_labels_list, dim=0)
    plaus_labels = torch.as_tensor(plaus_labels_list, dtype=torch.long)

    # Adjust forming/breaking indices with node offsets per graph
    node_offset = 0
    forming_pairs = []
    breaking_pairs = []
    for g, forming_pairs_idx, breaking_pairs_idx in zip(graphs, forming_pairs_lists, breaking_pairs_lists):
        for pair in forming_pairs_idx:
            if isinstance(pair, (list, tuple)) and len(pair) >= 2:
                u, v = int(pair[0]), int(pair[1])
                forming_pairs.append((u + node_offset, v + node_offset))
        for pair in breaking_pairs_idx:
            if isinstance(pair, (list, tuple)) and len(pair) >= 2:
                u, v = int(pair[0]), int(pair[1])
                breaking_pairs.append((u + node_offset, v + node_offset))
        node_offset += g.number_of_nodes()

    if len(forming_pairs) == 0:
        forming_pairs_tensor = torch.empty((0, 2), dtype=torch.long)
    else:
        forming_pairs_tensor = torch.tensor(forming_pairs, dtype=torch.long)

    if len(breaking_pairs) == 0:
        breaking_pairs_tensor = torch.empty((0, 2), dtype=torch.long)
    else:
        breaking_pairs_tensor = torch.tensor(breaking_pairs, dtype=torch.long)

    return batched_graph, node_labels, edge_labels, forming_pairs_tensor, breaking_pairs_tensor, plaus_labels


def reactive_site_edit_collate_fn(
    batch: List[Tuple],
) -> Tuple:
    """
    Collate when the dataset returns 8-tuple with focal_atom_label and edit_class_label.
    """
    graphs = []
    node_labels_list = []
    edge_labels_list = []
    forming_pairs_lists = []
    breaking_pairs_lists = []
    plaus_labels_list = []
    focal_list = []
    edit_list = []

    node_offset = 0
    for item in batch:
        if len(item) == 8:
            g, nl, el, fpl, bpl, pl, focal_t, ecl = item
            fi = int(focal_t.item())
            if fi >= 0:
                focal_list.append(fi + node_offset)
            else:
                focal_list.append(-1)
            edit_list.append(int(ecl.item()))
        else:
            g, nl, el, fpl, bpl, pl = item
            focal_list.append(-1)
            edit_list.append(0)

        graphs.append(g)
        node_labels_list.append(nl)
        edge_labels_list.append(el)
        forming_pairs_lists.append(fpl)
        breaking_pairs_lists.append(bpl)
        plaus_labels_list.append(pl)
        node_offset += g.number_of_nodes()

    batched_graph = dgl.batch(graphs)
    node_labels = torch.cat(node_labels_list, dim=0)
    edge_labels = torch.cat(edge_labels_list, dim=0)
    plaus_labels = torch.as_tensor(plaus_labels_list, dtype=torch.long)

    forming_pairs = []
    breaking_pairs = []
    node_offset = 0
    for g, forming_pairs_idx, breaking_pairs_idx in zip(graphs, forming_pairs_lists, breaking_pairs_lists):
        for pair in forming_pairs_idx:
            if isinstance(pair, (list, tuple)) and len(pair) >= 2:
                u, v = int(pair[0]), int(pair[1])
                forming_pairs.append((u + node_offset, v + node_offset))
        for pair in breaking_pairs_idx:
            if isinstance(pair, (list, tuple)) and len(pair) >= 2:
                u, v = int(pair[0]), int(pair[1])
                breaking_pairs.append((u + node_offset, v + node_offset))
        node_offset += g.number_of_nodes()

    if len(forming_pairs) == 0:
        forming_pairs_tensor = torch.empty((0, 2), dtype=torch.long)
    else:
        forming_pairs_tensor = torch.tensor(forming_pairs, dtype=torch.long)

    if len(breaking_pairs) == 0:
        breaking_pairs_tensor = torch.empty((0, 2), dtype=torch.long)
    else:
        breaking_pairs_tensor = torch.tensor(breaking_pairs, dtype=torch.long)

    focal_global = torch.as_tensor(focal_list, dtype=torch.long)
    edit_class = torch.as_tensor(edit_list, dtype=torch.long)

    return (
        batched_graph,
        node_labels,
        edge_labels,
        forming_pairs_tensor,
        breaking_pairs_tensor,
        plaus_labels,
        focal_global,
        edit_class,
    )