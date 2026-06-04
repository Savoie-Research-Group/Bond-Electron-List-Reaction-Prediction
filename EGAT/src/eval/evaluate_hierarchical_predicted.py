"""
Evaluator for the unified Δ-adjacency ReactionModel (3-class pairwise head).

Inference: full N×N symmetric logits; break/form sets taken from the strict upper
triangle (argmax or class-probability thresholds). Node ranking uses the same
proxy as training: max over partners of P(break)+P(form).

Usage
  python -m src.eval.evaluate_hierarchical_predicted \
      --checkpoint checkpoints/agnostic20_hierarchical/best.pth \
      --break_threshold 0.5 --form_threshold 0.5
"""

import argparse
import csv
import os
import sys
from typing import List, Set, Tuple

import numpy as np
import torch
import torch.nn.functional as F
import dgl
from torch.utils.data import DataLoader
from tqdm import tqdm

sys.path.append('/groups/bsavoie2/bpiguave/EGAT_LINK_PREDICTION')
from src.models.reaction_model import ReactionModel
from src.data.reactive_site_dataset import ReactiveSiteDataset, reactive_site_collate_fn

try:
    from sklearn.metrics import average_precision_score, roc_auc_score
except Exception:
    average_precision_score = None
    roc_auc_score = None


def set_prf(pred_sets: List[Set], gold_sets: List[Set]):
    tp = fp = fn = 0
    for pred, gold in zip(pred_sets, gold_sets):
        tp += len(pred & gold)
        fp += len(pred - gold)
        fn += len(gold - pred)
    p = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    r = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f = 2 * p * r / (p + r) if (p + r) > 0 else 0.0
    return p, r, f


def _node_reactivity_scores_from_probs(probs: torch.Tensor) -> torch.Tensor:
    n = probs.size(0)
    p_act = probs[:, :, 1] + probs[:, :, 2]
    if n > 0:
        p_act = p_act.clone()
        p_act[torch.arange(n, device=p_act.device), torch.arange(n, device=p_act.device)] = 0.0
    return p_act.max(dim=1).values


def evaluate(args, loader, model):
    model.eval()
    if args.device == 'cuda':
        torch.cuda.empty_cache()

    all_node_scores: List[torch.Tensor] = []
    all_node_labels: List[torch.Tensor] = []
    all_node_graph_ns: List[int] = []
    all_break_scores: List[torch.Tensor] = []
    all_break_labels: List[torch.Tensor] = []

    pred_break_sets: List[Set[Tuple[int, int]]] = []
    gold_break_sets: List[Set[Tuple[int, int]]] = []
    pred_form_sets: List[Set[Tuple[int, int]]] = []
    gold_form_sets: List[Set[Tuple[int, int]]] = []
    pred_atom_sets: List[Set[int]] = []
    gold_atom_sets: List[Set[int]] = []

    with torch.no_grad():
        for batched in tqdm(loader):
            graph, node_labels, edge_labels, forming_pairs, _, _ = batched
            graph = graph.to(args.device)
            node_labels = node_labels.to(args.device).float()
            edge_labels = edge_labels.to(args.device).float()
            forming_pairs = forming_pairs.to(args.device)

            pair_logits_list, _, _ = model(graph)
            graphs = dgl.unbatch(graph)

            edges_u, edges_v = graph.edges()
            batch_num_edges = graph.batch_num_edges().tolist()

            gold_form_global: Set[Tuple[int, int]] = set()
            if forming_pairs.numel() > 0:
                for p in forming_pairs.cpu().tolist():
                    u, v = int(p[0]), int(p[1])
                    gold_form_global.add((min(u, v), max(u, v)))

            node_offset = 0
            edge_offset = 0
            for g_i, logits in zip(graphs, pair_logits_list):
                n = g_i.num_nodes()
                ne = g_i.num_edges()
                gs = node_offset
                ge = node_offset + n

                graph_u = edges_u[edge_offset : edge_offset + ne]
                graph_v = edges_v[edge_offset : edge_offset + ne]
                graph_el = edge_labels[edge_offset : edge_offset + ne]

                probs = F.softmax(logits, dim=-1)
                preds = logits.argmax(dim=-1)

                nscore = _node_reactivity_scores_from_probs(probs)
                all_node_scores.append(nscore.detach().cpu())
                all_node_labels.append(node_labels[gs:ge].detach().cpu())
                all_node_graph_ns.append(n)

                eu, ev = g_i.edges()
                for e in range(ne):
                    u = int(eu[e].item())
                    v = int(ev[e].item())
                    all_break_scores.append(probs[u, v, 1].detach().cpu().view(1))
                    all_break_labels.append(graph_el[e].detach().cpu().view(1))

                gold_break_mask = graph_el >= 0.5
                if gold_break_mask.any():
                    gb_u = (graph_u[gold_break_mask] - gs).cpu().tolist()
                    gb_v = (graph_v[gold_break_mask] - gs).cpu().tolist()
                    gold_brk = {(min(u, v), max(u, v)) for u, v in zip(gb_u, gb_v)}
                else:
                    gold_brk = set()

                gold_frm = {(p[0] - gs, p[1] - gs) for p in gold_form_global if gs <= p[0] < ge}
                gold_frm = {(min(a, b), max(a, b)) for a, b in gold_frm}

                pred_brk: Set[Tuple[int, int]] = set()
                pred_frm: Set[Tuple[int, int]] = set()
                for a in range(n):
                    for b in range(a + 1, n):
                        c = int(preds[a, b].item())
                        if c == 1:
                            pred_brk.add((a, b))
                        elif c == 2:
                            pred_frm.add((a, b))

                pred_break_sets.append(pred_brk)
                gold_break_sets.append(gold_brk)
                pred_form_sets.append(pred_frm)
                gold_form_sets.append(gold_frm)

                gold_atoms = {a for u, v in (gold_brk | gold_frm) for a in (u, v)}
                pred_atoms = {a for u, v in (pred_brk | pred_frm) for a in (u, v)}
                gold_atom_sets.append(gold_atoms)
                pred_atom_sets.append(pred_atoms)

                node_offset += n
                edge_offset += ne

            if args.device == 'cuda':
                torch.cuda.empty_cache()

    node_scores_cat = torch.cat(all_node_scores)
    node_labels_cat = torch.cat(all_node_labels).numpy()
    node_probs_np = node_scores_cat.numpy()

    break_probs_np = torch.cat(all_break_scores).numpy()
    break_labels_cat = torch.cat(all_break_labels).numpy()

    def ranking_metrics(probs, labels, prefix):
        out = {}
        if average_precision_score is not None:
            out[f'{prefix}_ap']  = float(average_precision_score(labels, probs))
        if roc_auc_score is not None:
            try:
                out[f'{prefix}_auc'] = float(roc_auc_score(labels, probs))
            except Exception:
                pass
        for thresh in [0.3, 0.4, 0.5, 0.6]:
            pred = (probs >= thresh).astype(np.int32)
            tp = ((pred==1)&(labels==1)).sum()
            fp = ((pred==1)&(labels==0)).sum()
            fn = ((pred==0)&(labels==1)).sum()
            p  = tp/(tp+fp) if (tp+fp)>0 else 0.0
            r  = tp/(tp+fn) if (tp+fn)>0 else 0.0
            f  = 2*p*r/(p+r) if (p+r)>0 else 0.0
            ts = str(thresh).replace('.','p')
            out[f'{prefix}_P@{ts}'] = p
            out[f'{prefix}_R@{ts}'] = r
            out[f'{prefix}_F1@{ts}'] = f
        return out

    node_metrics  = ranking_metrics(node_probs_np,  node_labels_cat,  'node')
    break_metrics = ranking_metrics(break_probs_np, break_labels_cat, 'break')

    # Top-k node precision per graph
    ks = [int(k) for k in args.eval_topk.split(',') if k.strip().isdigit()]
    offset = 0
    for k in ks:
        correct = total = 0
        offset = 0
        for n in all_node_graph_ns:
            pg = node_probs_np[offset:offset+n]
            lg = node_labels_cat[offset:offset+n]
            ke = min(k, n)
            top = np.argsort(-pg)[:ke]
            correct += int(lg[top].sum())
            total   += ke
            offset  += n
        node_metrics[f'node_topk_prec@{k}'] = correct / max(total,1)

    # ── Set-level metrics ────────────────────────────────────────────────────
    bp_P, bp_R, bp_F = set_prf(pred_break_sets, gold_break_sets)
    fp_P, fp_R, fp_F = set_prf(pred_form_sets,  gold_form_sets)
    rp_P, rp_R, rp_F = set_prf(
        [pb|pf for pb,pf in zip(pred_break_sets, pred_form_sets)],
        [gb|gf for gb,gf in zip(gold_break_sets, gold_form_sets)],
    )
    at_P, at_R, at_F = set_prf(pred_atom_sets, gold_atom_sets)

    set_metrics = {
        'break_set_P': bp_P, 'break_set_R': bp_R, 'break_set_F1': bp_F,
        'form_set_P':  fp_P, 'form_set_R':  fp_R, 'form_set_F1':  fp_F,
        'reactive_pair_P': rp_P, 'reactive_pair_R': rp_R, 'reactive_pair_F1': rp_F,
        'atom_P': at_P, 'atom_R': at_R, 'atom_F1': at_F,
    }

    return {**node_metrics, **break_metrics, **set_metrics}


def main():
    parser = argparse.ArgumentParser(
        description='Evaluate ReactionModel in deployment mode: predicted nodes + cosine sim.')
    parser.add_argument('--train_folder', type=str, default='graph_dataset/train/dgl_format')
    parser.add_argument('--val_folder',   type=str, default='graph_dataset/val/dgl_format')
    parser.add_argument('--test_folder',  type=str, default='graph_dataset/test/dgl_format')
    parser.add_argument('--checkpoint',   type=str, default='checkpoints/best.pth')
    parser.add_argument('--batch_size',   type=int, default=256)
    parser.add_argument('--num_workers',  type=int, default=8)
    parser.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--eval_topk',          type=str,   default='1,3,5')
    parser.add_argument('--node_cand_threshold', type=float, default=0.3,
                        help='Node prob threshold for form candidate generation')
    parser.add_argument('--form_topk',          type=int,   default=20,
                        help='Max candidate pairs passed to form head per graph')
    parser.add_argument('--break_threshold',     type=float, default=0.5)
    parser.add_argument('--form_threshold',      type=float, default=0.5)
    parser.add_argument('--hidden_dim',  type=int,   default=None)
    parser.add_argument('--num_heads',   type=int,   default=None)
    parser.add_argument('--num_layers',  type=int,   default=None)
    parser.add_argument('--dropout',     type=float, default=0.1)
    parser.add_argument('--in_node_feats', type=int, default=None)
    parser.add_argument('--in_edge_feats', type=int, default=None)
    parser.add_argument('--out_csv', type=str, default='analysis/eval/metrics_eval_predicted.csv')
    args = parser.parse_args()

    os.makedirs(os.path.dirname(args.out_csv), exist_ok=True)

    # Load checkpoint
    assert os.path.exists(args.checkpoint), f"Checkpoint not found: {args.checkpoint}"
    ckpt = torch.load(args.checkpoint, map_location=args.device, weights_only=False)
    ckpt_config = ckpt.get('config', {}) if isinstance(ckpt, dict) else {}

    in_node_feats = args.in_node_feats or ckpt_config.get('in_node_feats')
    in_edge_feats = args.in_edge_feats or ckpt_config.get('in_edge_feats')
    hidden_dim    = args.hidden_dim    or ckpt_config.get('hidden_dim')
    num_heads     = args.num_heads     or ckpt_config.get('num_heads')
    num_layers    = args.num_layers    or ckpt_config.get('num_layers')

    # Infer from dataset if needed
    if in_node_feats is None or in_edge_feats is None:
        tmp = ReactiveSiteDataset(args.train_folder, random_seed=42, preload=False)
        g0, *_ = tmp[0]
        in_node_feats = in_node_feats or g0.ndata['feat'].shape[1]
        in_edge_feats = in_edge_feats or g0.edata['feat'].shape[1]

    assert hidden_dim is not None, "Provide --hidden_dim or ensure checkpoint has config"
    assert num_heads  is not None, "Provide --num_heads or ensure checkpoint has config"
    assert num_layers is not None, "Provide --num_layers or ensure checkpoint has config"

    model = ReactionModel(
        in_node_feats=int(in_node_feats),
        in_edge_feats=int(in_edge_feats),
        hidden_dim=int(hidden_dim),
        num_heads=int(num_heads),
        num_layers=int(num_layers),
        dropout=float(args.dropout),
    ).to(args.device)

    state = ckpt['model_state'] if isinstance(ckpt, dict) and 'model_state' in ckpt else ckpt
    model.load_state_dict(state, strict=True)
    print(f"Loaded checkpoint: {args.checkpoint}")
    print(f"node_cand_threshold={args.node_cand_threshold}  form_topk={args.form_topk}  "
          f"break_threshold={args.break_threshold}  form_threshold={args.form_threshold}")

    def make_loader(folder):
        ds = ReactiveSiteDataset(folder, random_seed=42, preload=False)
        return DataLoader(ds, batch_size=args.batch_size, shuffle=False,
                          num_workers=args.num_workers,
                          collate_fn=reactive_site_collate_fn, pin_memory=True)

    results = {}
    for split, folder in [('train', args.train_folder),
                           ('val',   args.val_folder),
                           ('test',  args.test_folder)]:
        print(f'\n--- {split} ---')
        results[split] = evaluate(args, make_loader(folder), model)
        # Print set metrics immediately
        m = results[split]
        print(f"  break_set  P={m['break_set_P']:.3f} R={m['break_set_R']:.3f} F1={m['break_set_F1']:.3f}")
        print(f"  form_set   P={m['form_set_P']:.3f} R={m['form_set_R']:.3f} F1={m['form_set_F1']:.3f}")
        print(f"  react_pair P={m['reactive_pair_P']:.3f} R={m['reactive_pair_R']:.3f} F1={m['reactive_pair_F1']:.3f}")
        print(f"  atom       P={m['atom_P']:.3f} R={m['atom_R']:.3f} F1={m['atom_F1']:.3f}")
        print(f"  node_ap={m.get('node_ap',float('nan')):.3f}  break_ap={m.get('break_ap',float('nan')):.3f}")
        if args.device == 'cuda':
            torch.cuda.empty_cache()

    # Save CSV
    all_keys = sorted({k for m in results.values() for k in m})
    with open(args.out_csv, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=['split'] + all_keys)
        writer.writeheader()
        for split, m in results.items():
            writer.writerow({'split': split, **{k: m.get(k) for k in all_keys}})
    print(f'\nSaved: {args.out_csv}')


if __name__ == '__main__':
    main()
