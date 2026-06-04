"""
Agnostic hierarchical training (no plausibility head).

Architecture matches faster_hierarchical_training.py:
- HierarchicalReactionModel with three sparse heads (node, break, form).
- Node BCE on all atoms, break BCE on existing edges, form BCE on (forming + breaking) pairs.
- No N×N pair tensor, no bucketed distance matrix, no unified-edge head.

Set-level metrics (break_set_f1, form_set_f1, reactive_pair_f1, atom_f1) are
computed every `--set_metrics_every` epochs on val/test (and on the final epoch).
They are gated to keep per-epoch wall clock low.

Shell-script flags from the previous unified-head version
(`--unified_mlp_hidden`, `--eval_dense_every_pct`, `--best_metric`,
`--n_nonedge`, `--on_edge_noch_max`, `--pair_subsample`, `--eval_dense`,
`--restrict_form_to_reactive`, `--delta_class_weights`, `--aux_node_*`)
are accepted as no-ops with a deprecation note so existing qsubs still parse.
"""
import argparse
import os
import sys
import csv
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import DataLoader
import numpy as np
import dgl
from tqdm import tqdm
from typing import List, Tuple, Set

sys.path.append('/groups/bsavoie2/bpiguave/EGAT_Reaction_Exploration')
from src.models.reaction_model import HierarchicalReactionModel
from src.data.reactive_site_dataset import ReactiveSiteDataset, reactive_site_collate_fn

from sklearn.metrics import average_precision_score, f1_score, roc_auc_score


def focal_loss_with_logits(logits, targets, alpha=0.25, gamma=2.0, reduction='mean'):
    bce = F.binary_cross_entropy_with_logits(logits, targets, reduction='none')
    p_t = torch.exp(-bce)
    alpha_t = alpha * targets + (1.0 - alpha) * (1.0 - targets)
    loss = alpha_t * (1.0 - p_t).pow(gamma) * bce
    if reduction == 'mean':
        return loss.mean()
    if reduction == 'sum':
        return loss.sum()
    return loss


def tensor_pairs_to_local_canonical_set(pairs: torch.Tensor, graph_start: int) -> Set[Tuple[int, int]]:
    """Map global pair indices back to canonical (local_min, local_max) for a single graph."""
    out: Set[Tuple[int, int]] = set()
    if pairs.numel() == 0:
        return out
    for ab in pairs.detach().cpu().tolist():
        a = int(ab[0]) - graph_start
        b = int(ab[1]) - graph_start
        if a == b:
            continue
        lo, hi = (a, b) if a < b else (b, a)
        out.add((lo, hi))
    return out


def atoms_from_pair_set(pair_set: Set[Tuple[int, int]]) -> Set[int]:
    out: Set[int] = set()
    for a, b in pair_set:
        out.add(int(a))
        out.add(int(b))
    return out


def calculate_set_precision_recall_f1(
    pred_sets: List[Set], gold_sets: List[Set]
) -> Tuple[float, float, float]:
    """Micro-averaged set precision/recall/F1 over a list of (pred, gold) per-graph sets."""
    tp = fp = fn = 0
    for p, g in zip(pred_sets, gold_sets):
        tp += len(p & g)
        fp += len(p - g)
        fn += len(g - p)
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    return precision, recall, f1


BATCH_SIZE = 512
NUM_EPOCHS = 50
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-4


def main():
    parser = argparse.ArgumentParser(description='Agnostic hierarchical training (sparse heads, no plausibility)')
    parser.add_argument('--train_folder', type=str, required=True)
    parser.add_argument('--val_folder', type=str, required=True)
    parser.add_argument('--test_folder', type=str, required=True)
    parser.add_argument('--batch_size', type=int, default=BATCH_SIZE)
    parser.add_argument('--num_epochs', type=int, default=NUM_EPOCHS)
    parser.add_argument('--learning_rate', type=float, default=LEARNING_RATE)
    parser.add_argument('--weight_decay', type=float, default=WEIGHT_DECAY)
    parser.add_argument('--hidden_dim', type=int, default=128)
    parser.add_argument('--num_heads', type=int, default=4)
    parser.add_argument('--num_layers', type=int, default=4)
    parser.add_argument('--dropout', type=float, default=0.1)
    parser.add_argument('--node_loss_weight', type=float, default=1.0)
    parser.add_argument('--break_loss_weight', type=float, default=1.0)
    parser.add_argument('--form_loss_weight', type=float, default=2.0)
    parser.add_argument('--edge_weight', type=float, default=5.0,
                        help='Multiplier on positive-class weight for break/form BCE.')
    parser.add_argument('--use_focal_loss', action='store_true', default=True,
                        help='Focal loss for form prediction (default True).')
    parser.add_argument('--no_focal_loss', dest='use_focal_loss', action='store_false')
    parser.add_argument('--use_focal_loss_break', action='store_true', default=False)
    parser.add_argument('--use_focal_loss_node', action='store_true', default=False)
    parser.add_argument('--focal_alpha', type=float, default=0.25)
    parser.add_argument('--focal_gamma', type=float, default=2.0)
    parser.add_argument('--break_focal_alpha', type=float, default=0.5)
    parser.add_argument('--break_focal_gamma', type=float, default=2.0)
    parser.add_argument('--node_focal_alpha', type=float, default=0.25)
    parser.add_argument('--node_focal_gamma', type=float, default=2.0)
    parser.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--save_dir', type=str, default='checkpoints')
    parser.add_argument('--random_seed', type=int, default=42)
    parser.add_argument('--preload', action='store_true')
    parser.add_argument('--num_workers', type=int, default=8)
    parser.add_argument('--scheduler_type', type=str, default='cosine',
                        choices=['plateau', 'cosine', 'cosine_warm_restart', 'step'])
    parser.add_argument('--pos_weight_edge', type=float, default=None)
    parser.add_argument('--node_warmup_epochs', type=int, default=5,
                        help='Train only node head for first N epochs.')
    parser.add_argument('--lr_reset_factor', type=float, default=1.0)
    parser.add_argument('--metrics_csv', type=str, default='checkpoints/agnostic_hierarchical/training_log.csv')
    parser.add_argument('--early_stop_patience', type=int, default=10)
    parser.add_argument('--in_node_feats', type=int, default=None)
    parser.add_argument('--in_edge_feats', type=int, default=None)
    parser.add_argument('--max_samples', type=int, default=None)
    parser.add_argument('--set_metrics_every', type=int, default=10,
                        help='Compute set-level metrics (break_set_f1, form_set_f1, reactive_pair_f1, atom_f1) '
                             'on val/test every N epochs (and on final epoch). 0 disables.')
    parser.add_argument('--form_hard_neg_per_graph', type=int, default=0,
                        help='Per graph, sample up to N additional non-edge pairs from gold reactive '
                             'nodes (excluding existing edges and gold forming pairs) and add as form '
                             'negatives during training only. 0 disables. Closes the train->deploy gap '
                             'for the form head. Eval-time set metrics are unaffected.')
    parser.add_argument('--predicted_set_metrics', action='store_true', default=False,
                        help='If set, val/test set metrics use predicted-node candidates for the form '
                             'head instead of gold forming+breaking pairs. Reflects deployment '
                             'performance. Default off for backward compatibility.')
    parser.add_argument('--set_node_cand_threshold', type=float, default=0.3,
                        help='node prob threshold for picking reactive candidates in predicted-mode set metrics.')
    parser.add_argument('--set_form_topk', type=int, default=20,
                        help='Max form candidate pairs per graph in predicted-mode set metrics (0=unlimited).')
    parser.add_argument('--set_break_threshold', type=float, default=0.5)
    parser.add_argument('--set_form_threshold',  type=float, default=0.5)

    # Deprecated unified-head flags (accepted, ignored).
    parser.add_argument('--unified_mlp_hidden', type=int, default=None, help='[deprecated, ignored]')
    parser.add_argument('--unified_mlp_layers', type=int, default=None, help='[deprecated, ignored]')
    parser.add_argument('--eval_dense_every_pct', type=float, default=None, help='[deprecated, use --set_metrics_every]')
    parser.add_argument('--best_metric', type=str, default='val_loss', help='[deprecated, val_loss only]')
    parser.add_argument('--n_nonedge', type=int, default=None, help='[deprecated, ignored]')
    parser.add_argument('--on_edge_noch_max', type=int, default=None, help='[deprecated, ignored]')
    parser.add_argument('--pair_subsample', action='store_true', default=False, help='[deprecated, ignored]')
    parser.add_argument('--eval_dense', action='store_true', default=False, help='[deprecated, ignored]')
    parser.add_argument('--restrict_form_to_reactive', action='store_true', default=True, help='[deprecated, ignored]')
    parser.add_argument('--no_restrict_form_to_reactive', dest='restrict_form_to_reactive', action='store_false')
    parser.add_argument('--delta_class_weights', type=str, default=None, help='[deprecated, ignored]')
    parser.add_argument('--aux_node_weight', type=float, default=None, help='[deprecated, ignored]')
    parser.add_argument('--aux_node_pos_weight', type=float, default=None, help='[deprecated, ignored]')
    parser.add_argument('--aux_node_hidden', type=int, default=None, help='[deprecated, ignored]')
    parser.add_argument('--aux_node_layers', type=int, default=None, help='[deprecated, ignored]')
    args = parser.parse_args()

    deprecated_used = [
        k for k in (
            'unified_mlp_hidden', 'unified_mlp_layers', 'eval_dense_every_pct',
            'n_nonedge', 'on_edge_noch_max', 'delta_class_weights',
            'aux_node_weight', 'aux_node_pos_weight', 'aux_node_hidden', 'aux_node_layers',
        ) if getattr(args, k) is not None
    ]
    if args.pair_subsample or args.eval_dense:
        deprecated_used.append('pair_subsample/eval_dense')
    if args.best_metric != 'val_loss':
        deprecated_used.append('best_metric')
    if deprecated_used:
        print(f"[deprecated, ignored] {', '.join(deprecated_used)}")

    torch.manual_seed(args.random_seed)
    np.random.seed(args.random_seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(args.random_seed)

    train_dataset = ReactiveSiteDataset(args.train_folder, random_seed=args.random_seed,
                                        preload=args.preload, max_samples=args.max_samples)
    val_dataset = ReactiveSiteDataset(args.val_folder, random_seed=args.random_seed,
                                      preload=args.preload, max_samples=args.max_samples)
    test_dataset = ReactiveSiteDataset(args.test_folder, random_seed=args.random_seed,
                                       preload=args.preload, max_samples=args.max_samples)

    in_node_feats = args.in_node_feats
    in_edge_feats = args.in_edge_feats
    if in_node_feats is None or in_edge_feats is None:
        try:
            g0, *_ = train_dataset[0]
            if in_node_feats is None:
                in_node_feats = g0.ndata['feat'].shape[1]
            if in_edge_feats is None:
                in_edge_feats = g0.edata['feat'].shape[1]
        except Exception:
            in_node_feats = in_node_feats or args.hidden_dim
            in_edge_feats = in_edge_feats or args.hidden_dim

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True,
                              num_workers=args.num_workers, collate_fn=reactive_site_collate_fn,
                              pin_memory=True, prefetch_factor=2,
                              persistent_workers=args.num_workers > 0)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False,
                            num_workers=args.num_workers, collate_fn=reactive_site_collate_fn,
                            pin_memory=True, prefetch_factor=2,
                            persistent_workers=args.num_workers > 0)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False,
                             num_workers=args.num_workers, collate_fn=reactive_site_collate_fn,
                             pin_memory=True, prefetch_factor=2,
                             persistent_workers=args.num_workers > 0)
    print(f"Loaded {len(train_dataset)} train, {len(val_dataset)} val, {len(test_dataset)} test graphs")

    model = HierarchicalReactionModel(
        in_node_feats=in_node_feats,
        in_edge_feats=in_edge_feats,
        hidden_dim=args.hidden_dim,
        num_heads=args.num_heads,
        num_layers=args.num_layers,
        dropout=args.dropout,
    ).to(args.device)
    print(f"Model: HierarchicalReactionModel hidden={args.hidden_dim} heads={args.num_heads} layers={args.num_layers}")
    print(f"Set metrics every {args.set_metrics_every} epochs (0 = off); final epoch always computes them.")

    optimizer = optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)

    def make_scheduler(remaining_epochs):
        if args.scheduler_type == 'cosine':
            return optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=remaining_epochs, eta_min=0)
        if args.scheduler_type == 'cosine_warm_restart':
            return optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer, T_0=10, T_mult=2)
        if args.scheduler_type == 'step':
            return optim.lr_scheduler.StepLR(optimizer, step_size=max(remaining_epochs // 3, 1), gamma=0.5)
        if args.scheduler_type == 'plateau':
            return optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=5)
        return None

    scheduler = make_scheduler(args.num_epochs)
    os.makedirs(args.save_dir, exist_ok=True)

    csv_path = args.metrics_csv
    csv_fieldnames = None

    SET_KEYS = [
        'break_set_precision', 'break_set_recall', 'break_set_f1',
        'form_set_precision', 'form_set_recall', 'form_set_f1',
        'reactive_pair_precision', 'reactive_pair_recall', 'reactive_pair_f1',
        'atom_precision', 'atom_recall', 'atom_f1',
    ]

    def append_metrics_row(epoch, train_m=None, val_m=None, test_m=None):
        nonlocal csv_fieldnames
        if csv_path is None:
            return
        os.makedirs(os.path.dirname(csv_path) or '.', exist_ok=True)
        if csv_fieldnames is None:
            phases = ['train', 'val', 'test']
            keys = [
                'loss', 'node_loss', 'break_loss', 'form_loss',
                'break_mean_weight', 'form_mean_weight', 'lr',
                'node_ap', 'node_f1_at_0p5', 'node_auc',
                'node_precision_at_0p5', 'node_recall_at_0p5',
                'break_ap', 'break_f1_at_0p5', 'break_auc',
                'break_precision_at_0p5', 'break_recall_at_0p5',
                'form_ap', 'form_f1_at_0p5', 'form_auc',
                'form_precision_at_0p5', 'form_recall_at_0p5',
            ] + SET_KEYS
            csv_fieldnames = ['epoch'] + [f'{p}_{k}' for p in phases for k in keys]
            if os.path.exists(csv_path):
                os.remove(csv_path)
            write_header = True
        else:
            write_header = False
        with open(csv_path, 'a', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=csv_fieldnames)
            if write_header:
                writer.writeheader()
            row = {fn: '' for fn in csv_fieldnames}
            row['epoch'] = epoch
            for prefix, m in [('train', train_m), ('val', val_m), ('test', test_m)]:
                if m:
                    for k, v in m.items():
                        col = f'{prefix}_{k}'
                        if col in csv_fieldnames:
                            row[col] = v
            writer.writerow(row)

    pos_weight_edge = None
    if args.pos_weight_edge is not None:
        pos_weight_edge = torch.tensor(args.pos_weight_edge, dtype=torch.float32, device=args.device)

    def _ap_block(scores_list, labels_list, prefix):
        if not scores_list:
            return {}
        logits_cat = torch.cat(scores_list)
        truth = torch.cat(labels_list).numpy()
        probs = torch.sigmoid(logits_cat).numpy()
        out = {}
        try:
            out[f'{prefix}_ap'] = float(average_precision_score(truth, probs))
        except Exception:
            pass
        try:
            pred_bin = (probs >= 0.5).astype(np.int32)
            truth_bin = truth.astype(np.int32)
            out[f'{prefix}_f1_at_0p5'] = float(f1_score(truth_bin, pred_bin, zero_division=0))
            tp = ((pred_bin == 1) & (truth_bin == 1)).sum()
            fp = ((pred_bin == 1) & (truth_bin == 0)).sum()
            fn = ((pred_bin == 0) & (truth_bin == 1)).sum()
            out[f'{prefix}_precision_at_0p5'] = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
            out[f'{prefix}_recall_at_0p5'] = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
        except Exception:
            pass
        try:
            out[f'{prefix}_auc'] = float(roc_auc_score(truth, probs))
        except Exception:
            pass
        return out

    def run_epoch(loader, train_mode: bool, include_break: bool, include_form: bool,
                  with_set_metrics: bool = False):
        model.train() if train_mode else model.eval()

        total_node = 0.0
        total_break = 0.0
        total_form = 0.0
        total_break_w = 0.0
        total_form_w = 0.0
        total_loss = 0.0
        n_batches = 0

        all_node_scores: List[torch.Tensor] = []
        all_node_labels: List[torch.Tensor] = []
        all_edge_scores: List[torch.Tensor] = []
        all_edge_labels: List[torch.Tensor] = []
        all_form_scores: List[torch.Tensor] = []
        all_form_labels: List[torch.Tensor] = []

        pred_break_sets: List[Set[Tuple[int, int]]] = []
        gold_break_sets: List[Set[Tuple[int, int]]] = []
        pred_form_sets: List[Set[Tuple[int, int]]] = []
        gold_form_sets: List[Set[Tuple[int, int]]] = []
        pred_reactive_sets: List[Set[Tuple[int, int]]] = []
        gold_reactive_sets: List[Set[Tuple[int, int]]] = []
        pred_atom_sets: List[Set[int]] = []
        gold_atom_sets: List[Set[int]] = []

        for batched in tqdm(loader, disable=False):
            graph, node_labels, edge_labels, forming_pairs, breaking_pairs, _ = batched
            graph = graph.to(args.device)
            node_labels = node_labels.to(args.device).float()
            edge_labels = edge_labels.to(args.device).float()
            forming_pairs = forming_pairs.to(args.device)
            breaking_pairs = breaking_pairs.to(args.device)

            if train_mode:
                optimizer.zero_grad(set_to_none=True)

            node_logits, edge_embeds, node_embeds = model(graph)

            if args.use_focal_loss_node:
                node_loss = focal_loss_with_logits(node_logits, node_labels,
                                                   alpha=args.node_focal_alpha,
                                                   gamma=args.node_focal_gamma)
            else:
                node_loss = F.binary_cross_entropy_with_logits(node_logits, node_labels)
            all_node_scores.append(node_logits.detach().cpu())
            all_node_labels.append(node_labels.detach().cpu())

            break_logits = None
            if include_break:
                break_logits = model.compute_break_logits(graph, node_embeds, edge_embeds)
                y_break = edge_labels
                w_break = torch.ones(break_logits.size(0), device=args.device, dtype=torch.float32)
                w_break[y_break == 1.0] = args.edge_weight
                if args.use_focal_loss_break:
                    bvec = focal_loss_with_logits(break_logits, y_break,
                                                  alpha=args.break_focal_alpha,
                                                  gamma=args.break_focal_gamma,
                                                  reduction='none')
                    break_loss = (w_break * bvec).sum() / w_break.sum().clamp(min=1.0)
                else:
                    if pos_weight_edge is not None:
                        bvec = F.binary_cross_entropy_with_logits(break_logits, y_break,
                                                                  pos_weight=pos_weight_edge,
                                                                  reduction='none')
                    else:
                        bvec = F.binary_cross_entropy_with_logits(break_logits, y_break,
                                                                  reduction='none')
                    break_loss = (w_break * bvec).sum() / w_break.sum().clamp(min=1.0)
                total_break_w += float(w_break.mean().item())
                all_edge_scores.append(break_logits.detach().cpu())
                all_edge_labels.append(y_break.detach().cpu())
            else:
                break_loss = torch.tensor(0.0, device=args.device)

            form_logits_full = None
            all_pairs_full = None
            if include_form and forming_pairs.numel() > 0:
                pos_pairs = forming_pairs
                pos_labels = torch.ones(pos_pairs.size(0), device=args.device, dtype=torch.float32)
                neg_pairs = breaking_pairs
                neg_labels = torch.zeros(neg_pairs.size(0), device=args.device, dtype=torch.float32)

                extra_neg_pairs_t = None
                if (train_mode and args.form_hard_neg_per_graph > 0):
                    K = args.form_hard_neg_per_graph
                    batch_n_nodes = graph.batch_num_nodes().tolist()
                    batch_n_edges = graph.batch_num_edges().tolist()
                    eu_b, ev_b = graph.edges()
                    graph_starts = []
                    _off = 0
                    for nn in batch_n_nodes:
                        graph_starts.append(_off)
                        _off += nn

                    edge_off = 0
                    existing_per_graph = []
                    for n_e in batch_n_edges:
                        s = set()
                        if n_e > 0:
                            eu_g = eu_b[edge_off:edge_off + n_e].tolist()
                            ev_g = ev_b[edge_off:edge_off + n_e].tolist()
                            for u_, v_ in zip(eu_g, ev_g):
                                if u_ == v_:
                                    continue
                                lo, hi = (u_, v_) if u_ < v_ else (v_, u_)
                                s.add((lo, hi))
                        existing_per_graph.append(s)
                        edge_off += n_e

                    gold_form_per_graph = [set() for _ in batch_n_nodes]
                    if forming_pairs.numel() > 0:
                        fp_cpu = forming_pairs.cpu().tolist()
                        for ab in fp_cpu:
                            a = int(ab[0]); b = int(ab[1])
                            for gi, gs in enumerate(graph_starts):
                                ge = gs + batch_n_nodes[gi]
                                if gs <= a < ge and gs <= b < ge:
                                    lo, hi = (a, b) if a < b else (b, a)
                                    gold_form_per_graph[gi].add((lo, hi))
                                    break

                    extra_pairs_list = []
                    node_labels_cpu = node_labels.detach().cpu()
                    for gi, (n_n, gs) in enumerate(zip(batch_n_nodes, graph_starts)):
                        if n_n < 2:
                            continue
                        nl = node_labels_cpu[gs:gs + n_n]
                        react_local = (nl >= 0.5).nonzero(as_tuple=False).flatten().tolist()
                        if len(react_local) < 2:
                            continue
                        excl = existing_per_graph[gi] | gold_form_per_graph[gi]
                        avail = []
                        for i_, a in enumerate(react_local):
                            for b in react_local[i_ + 1:]:
                                lo, hi = (a, b) if a < b else (b, a)
                                if (lo, hi) in excl:
                                    continue
                                avail.append((lo + gs, hi + gs))
                        if not avail:
                            continue
                        if len(avail) > K:
                            idx = torch.randperm(len(avail))[:K].tolist()
                            avail = [avail[i] for i in idx]
                        extra_pairs_list.extend(avail)

                    if extra_pairs_list:
                        extra_neg_pairs_t = torch.tensor(extra_pairs_list, dtype=torch.long,
                                                         device=args.device)

                if extra_neg_pairs_t is not None and extra_neg_pairs_t.numel() > 0:
                    extra_labels = torch.zeros(extra_neg_pairs_t.size(0), device=args.device,
                                               dtype=torch.float32)
                    all_pairs = torch.cat([pos_pairs, neg_pairs, extra_neg_pairs_t], dim=0)
                    y_form = torch.cat([pos_labels, neg_labels, extra_labels], dim=0)
                else:
                    all_pairs = torch.cat([pos_pairs, neg_pairs], dim=0)
                    y_form = torch.cat([pos_labels, neg_labels], dim=0)
                form_logits = model.compute_form_logits(all_pairs, node_embeds, graph)
                p_nodes = torch.sigmoid(node_logits)
                u_idx = all_pairs[:, 0]
                v_idx = all_pairs[:, 1]
                w_form = (p_nodes[u_idx] * p_nodes[v_idx]).clamp(min=1e-6)
                w_form[y_form == 1.0] *= args.edge_weight
                if args.use_focal_loss:
                    fvec = focal_loss_with_logits(form_logits, y_form,
                                                  alpha=args.focal_alpha,
                                                  gamma=args.focal_gamma,
                                                  reduction='none')
                    form_loss = (w_form * fvec).sum() / w_form.sum().clamp(min=1e-6)
                else:
                    fvec = F.binary_cross_entropy_with_logits(form_logits, y_form, reduction='none')
                    form_loss = (w_form * fvec).sum() / w_form.sum().clamp(min=1e-6)
                total_form_w += float(w_form.mean().item())
                all_form_scores.append(form_logits.detach().cpu())
                all_form_labels.append(y_form.detach().cpu())
                form_logits_full = form_logits.detach()
                all_pairs_full = all_pairs.detach()
            else:
                form_loss = torch.tensor(0.0, device=args.device)

            eff_break = args.break_loss_weight if include_break else 0.0
            eff_form = args.form_loss_weight if include_form else 0.0
            loss = (args.node_loss_weight * node_loss
                    + eff_break * break_loss
                    + eff_form * form_loss)

            if train_mode:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
                optimizer.step()

            total_node += float(node_loss.item())
            total_break += float(break_loss.item()) if torch.is_tensor(break_loss) else float(break_loss)
            total_form += float(form_loss.item()) if torch.is_tensor(form_loss) else float(form_loss)
            total_loss += float(loss.item())
            n_batches += 1

            # Per-graph set-level predictions/golds (val/test only, gated)
            if with_set_metrics and not train_mode:
                with torch.no_grad():
                    batch_n_nodes = graph.batch_num_nodes().tolist()
                    batch_n_edges = graph.batch_num_edges().tolist()
                    eu, ev = graph.edges()
                    node_off = 0
                    graph_starts = []
                    for nn in batch_n_nodes:
                        graph_starts.append(node_off)
                        node_off += nn

                    # Predicted break sets per graph
                    if break_logits is not None:
                        break_probs_sm = torch.sigmoid(break_logits)
                        b_thr = args.set_break_threshold if args.predicted_set_metrics else 0.5
                        break_pred_mask = break_probs_sm >= b_thr
                    else:
                        break_pred_mask = None

                    form_pred_per_graph: List[Set[Tuple[int, int]]] = [set() for _ in batch_n_nodes]

                    if args.predicted_set_metrics:
                        # Predicted-mode form candidates: from sigmoid(node_logits) >= threshold,
                        # exclude existing edges, capped by set_form_topk per graph.
                        p_nodes_sm = torch.sigmoid(node_logits)
                        eoff = 0
                        existing_per_graph: List[Set[Tuple[int, int]]] = []
                        for n_e in batch_n_edges:
                            s = set()
                            if n_e > 0:
                                eu_g = eu[eoff:eoff + n_e].tolist()
                                ev_g = ev[eoff:eoff + n_e].tolist()
                                for u_, v_ in zip(eu_g, ev_g):
                                    if u_ == v_:
                                        continue
                                    lo, hi = (u_, v_) if u_ < v_ else (v_, u_)
                                    s.add((lo, hi))
                            existing_per_graph.append(s)
                            eoff += n_e

                        cand_pairs_global: List[List[int]] = []
                        cand_graph_idx: List[int] = []
                        for gi, (n_n, gs) in enumerate(zip(batch_n_nodes, graph_starts)):
                            if n_n < 2:
                                continue
                            p_g = p_nodes_sm[gs:gs + n_n]
                            react_local = (p_g >= args.set_node_cand_threshold).nonzero(as_tuple=False).flatten().tolist()
                            if len(react_local) < 2:
                                continue
                            excl = existing_per_graph[gi]
                            pair_scores: List[Tuple[float, int, int]] = []
                            for i_, a_local in enumerate(react_local):
                                for b_local in react_local[i_ + 1:]:
                                    lo, hi = (a_local, b_local) if a_local < b_local else (b_local, a_local)
                                    a_glob = lo + gs
                                    b_glob = hi + gs
                                    if (a_glob, b_glob) in excl:
                                        continue
                                    score = float(p_g[lo].item() + p_g[hi].item())
                                    pair_scores.append((score, a_glob, b_glob))
                            if not pair_scores:
                                continue
                            if args.set_form_topk > 0 and len(pair_scores) > args.set_form_topk:
                                pair_scores.sort(key=lambda x: -x[0])
                                pair_scores = pair_scores[:args.set_form_topk]
                            for _, a_glob, b_glob in pair_scores:
                                cand_pairs_global.append([a_glob, b_glob])
                                cand_graph_idx.append(gi)

                        if cand_pairs_global:
                            cand_tensor = torch.tensor(cand_pairs_global, dtype=torch.long, device=args.device)
                            form_logits_pred = model.compute_form_logits(cand_tensor, node_embeds, graph)
                            form_probs_pred = torch.sigmoid(form_logits_pred)
                            fmask = form_probs_pred >= args.set_form_threshold
                            if fmask.any():
                                sel = cand_tensor[fmask].cpu().tolist()
                                sel_gi = [gi for gi, m in zip(cand_graph_idx, fmask.cpu().tolist()) if m]
                                for gi, pa in zip(sel_gi, sel):
                                    gs = graph_starts[gi]
                                    a = int(pa[0]) - gs
                                    b = int(pa[1]) - gs
                                    if a == b:
                                        continue
                                    lo, hi = (a, b) if a < b else (b, a)
                                    form_pred_per_graph[gi].add((lo, hi))
                    else:
                        # Gold-conditioned form candidates (legacy)
                        if form_logits_full is not None and all_pairs_full is not None:
                            form_probs = torch.sigmoid(form_logits_full)
                            form_pred_mask = form_probs >= 0.5
                            if form_pred_mask.any():
                                sel_pairs = all_pairs_full[form_pred_mask].cpu().tolist()
                                for pa in sel_pairs:
                                    a = int(pa[0]); b = int(pa[1])
                                    for gi, gs in enumerate(graph_starts):
                                        ge = gs + batch_n_nodes[gi]
                                        if gs <= a < ge and gs <= b < ge:
                                            la, lb = a - gs, b - gs
                                            lo, hi = (la, lb) if la < lb else (lb, la)
                                            form_pred_per_graph[gi].add((lo, hi))
                                            break

                    edge_off = 0
                    node_off = 0
                    for gi, (n_n, n_e) in enumerate(zip(batch_n_nodes, batch_n_edges)):
                        gs = node_off

                        # break pred set (canonical local)
                        if break_pred_mask is not None and n_e > 0:
                            mask_g = break_pred_mask[edge_off:edge_off + n_e]
                            if mask_g.any():
                                u_g = eu[edge_off:edge_off + n_e][mask_g] - gs
                                v_g = ev[edge_off:edge_off + n_e][mask_g] - gs
                                pb_set = set()
                                for u_, v_ in zip(u_g.cpu().tolist(), v_g.cpu().tolist()):
                                    if u_ == v_:
                                        continue
                                    lo, hi = (u_, v_) if u_ < v_ else (v_, u_)
                                    pb_set.add((lo, hi))
                            else:
                                pb_set = set()
                        else:
                            pb_set = set()

                        # gold break set
                        gb_set = set()
                        if n_e > 0:
                            el_g = edge_labels[edge_off:edge_off + n_e]
                            gold_mask = el_g >= 0.5
                            if gold_mask.any():
                                gu = eu[edge_off:edge_off + n_e][gold_mask] - gs
                                gv = ev[edge_off:edge_off + n_e][gold_mask] - gs
                                for u_, v_ in zip(gu.cpu().tolist(), gv.cpu().tolist()):
                                    if u_ == v_:
                                        continue
                                    lo, hi = (u_, v_) if u_ < v_ else (v_, u_)
                                    gb_set.add((lo, hi))

                        # gold form set
                        if forming_pairs.numel() > 0:
                            in_g = (forming_pairs[:, 0] >= gs) & (forming_pairs[:, 0] < gs + n_n)
                            gold_form_pairs = forming_pairs[in_g]
                        else:
                            gold_form_pairs = torch.empty((0, 2), dtype=torch.long, device=args.device)
                        gf_set = tensor_pairs_to_local_canonical_set(gold_form_pairs, gs)

                        pf_set = form_pred_per_graph[gi]

                        gr_set = gb_set | gf_set
                        pr_set = pb_set | pf_set

                        pred_break_sets.append(pb_set)
                        gold_break_sets.append(gb_set)
                        pred_form_sets.append(pf_set)
                        gold_form_sets.append(gf_set)
                        pred_reactive_sets.append(pr_set)
                        gold_reactive_sets.append(gr_set)
                        pred_atom_sets.append(atoms_from_pair_set(pr_set))
                        gold_atom_sets.append(atoms_from_pair_set(gr_set))

                        edge_off += n_e
                        node_off += n_n

        nb = max(n_batches, 1)
        current_lr = float(optimizer.param_groups[0]['lr']) if optimizer.param_groups else None
        metrics = {
            'loss': total_loss / nb,
            'node_loss': total_node / nb,
            'break_loss': total_break / nb,
            'form_loss': total_form / nb,
            'break_mean_weight': (total_break_w / nb) if include_break else None,
            'form_mean_weight': (total_form_w / nb) if include_form else None,
            'lr': current_lr,
        }
        metrics.update(_ap_block(all_node_scores, all_node_labels, 'node'))
        metrics.update(_ap_block(all_edge_scores, all_edge_labels, 'break'))
        metrics.update(_ap_block(all_form_scores, all_form_labels, 'form'))

        if with_set_metrics and pred_break_sets:
            for prefix, preds, golds in [
                ('break_set', pred_break_sets, gold_break_sets),
                ('form_set', pred_form_sets, gold_form_sets),
                ('reactive_pair', pred_reactive_sets, gold_reactive_sets),
            ]:
                p, r, f = calculate_set_precision_recall_f1(preds, golds)
                metrics[f'{prefix}_precision'] = p
                metrics[f'{prefix}_recall'] = r
                metrics[f'{prefix}_f1'] = f
            p, r, f = calculate_set_precision_recall_f1(pred_atom_sets, gold_atom_sets)
            metrics['atom_precision'] = p
            metrics['atom_recall'] = r
            metrics['atom_f1'] = f

        return metrics

    best_val = float('inf')
    epochs_without_improve = 0
    best_path = os.path.join(args.save_dir, 'best.pth')
    last_path = os.path.join(args.save_dir, 'last.pth')
    scheduler_reset_done = False

    for epoch in range(1, args.num_epochs + 1):
        include_break = epoch > args.node_warmup_epochs
        include_form = epoch > args.node_warmup_epochs
        phase = 'warmup-node' if not include_break else 'full'

        is_final = epoch == args.num_epochs
        is_periodic = args.set_metrics_every > 0 and (epoch % args.set_metrics_every == 0)
        with_set = is_final or is_periodic

        if include_break and not scheduler_reset_done and args.lr_reset_factor is not None:
            reset_lr = args.learning_rate * args.lr_reset_factor
            for pg in optimizer.param_groups:
                pg['lr'] = reset_lr
            remaining = args.num_epochs - args.node_warmup_epochs
            scheduler = make_scheduler(remaining) if remaining > 0 else scheduler
            scheduler_reset_done = True
            print(f"LR reset at epoch {epoch} -> {reset_lr:.2e} (remaining {remaining})")

        train_m = run_epoch(train_loader, train_mode=True,
                            include_break=include_break, include_form=include_form,
                            with_set_metrics=False)
        val_m = run_epoch(val_loader, train_mode=False,
                          include_break=include_break, include_form=include_form,
                          with_set_metrics=with_set)
        test_m = run_epoch(test_loader, train_mode=False,
                           include_break=include_break, include_form=include_form,
                           with_set_metrics=with_set)

        ckpt = {
            'epoch': epoch,
            'model_state': model.state_dict(),
            'optimizer_state': optimizer.state_dict(),
            'scheduler_state': scheduler.state_dict() if scheduler is not None else None,
            'train': train_m, 'val': val_m,
            'config': vars(args),
        }
        torch.save(ckpt, last_path)
        append_metrics_row(epoch, train_m, val_m, test_m)

        if include_break and include_form:
            if isinstance(scheduler, optim.lr_scheduler.ReduceLROnPlateau):
                scheduler.step(val_m['loss'])
            elif scheduler is not None:
                scheduler.step()

        if include_break and include_form:
            if val_m['loss'] < best_val:
                best_val = val_m['loss']
                torch.save(ckpt, best_path)
                epochs_without_improve = 0
            else:
                epochs_without_improve += 1
        else:
            epochs_without_improve = 0

        if (include_break and include_form and args.early_stop_patience is not None
                and epochs_without_improve >= args.early_stop_patience and epoch >= 50):
            print(f"Early stop at epoch {epoch} (no val_loss improvement for {epochs_without_improve} epochs)")
            break

        print(f"Epoch {epoch:03d} [{phase}] | train: {train_m} | val: {val_m} | test: {test_m}")

    if os.path.exists(best_path):
        state = torch.load(best_path, map_location=args.device)
        model.load_state_dict(state['model_state'])
    final_test = run_epoch(test_loader, train_mode=False,
                           include_break=True, include_form=True,
                           with_set_metrics=True)
    print(f"Test metrics (best.pth): {final_test}")


if __name__ == "__main__":
    main()
