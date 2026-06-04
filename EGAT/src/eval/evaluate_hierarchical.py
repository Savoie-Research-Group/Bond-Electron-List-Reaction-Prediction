"""
Standalone evaluator for the hierarchical reaction link-prediction model.

What it does
- Loads a trained `ReactionModel` checkpoint (best.pth or last.pth).
- Evaluates on train/val/test datasets using the same metrics as training:
  - Node: AP, ROC-AUC, F1@0.5, Precision@0.5, Recall@0.5, Top-k precision per-graph.
  - Break: AP, ROC-AUC, F1@0.5, Precision@0.5, Recall@0.5.
  - Form: AP, ROC-AUC, F1@0.5, Precision@0.5, Recall@0.5 (evaluated on all reactive node pairs).
- Prints a concise summary for each split and writes a CSV to `--out_csv`.

Usage
  python -m src.eval.evaluate_hierarchical --checkpoint checkpoints/best.pth --eval_topk 1,3,5

Notes
- For form evaluation, all possible pairs from reactive nodes are considered as candidates,
  excluding existing edges (breaking pairs). This provides a comprehensive evaluation
  rather than using random negatives from training.
- TP = intersection of predicted forming edges and positive labels
- FP = predicted forming edges - positive labels
- FN = positive labels - predicted forming edges
- All precision and recall metrics use a threshold of 0.50.
"""

import argparse
import os
import sys
from typing import List, Set, Tuple
from tqdm import tqdm
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

sys.path.append('/groups/bsavoie2/bpiguave/EGAT_LINK_PREDICTION')
from src.models.reaction_model import HierarchicalReactionModel
from src.data.reactive_site_dataset import ReactiveSiteDataset, reactive_site_collate_fn

try:
    from sklearn.metrics import average_precision_score, f1_score, roc_auc_score, precision_score, recall_score
except Exception:
    average_precision_score = None
    f1_score = None
    roc_auc_score = None
    precision_score = None
    recall_score = None


def compute_metrics_at_thresholds(probs, labels, thresholds=[0.1, 0.15, 0.25, 0.3, 0.5]):
    """
    Compute precision, recall, and F1 at multiple thresholds.
    
    Args:
        probs: numpy array of probabilities
        labels: numpy array of binary labels
        thresholds: list of threshold values
    
    Returns:
        dict with keys like 'precision_at_0.1', 'recall_at_0.1', 'f1_at_0.1', etc.
    """
    metrics = {}
    
    for threshold in thresholds:
        # Threshold predictions
        pred = (probs >= threshold).astype(np.int32)
        
        # Compute TP, FP, FN
        tp = ((pred == 1) & (labels == 1)).sum()
        fp = ((pred == 1) & (labels == 0)).sum()
        fn = ((pred == 0) & (labels == 1)).sum()
        
        # Precision = TP / (TP + FP)
        precision = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
        # Recall = TP / (TP + FN)
        recall = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
        # F1 = 2 * precision * recall / (precision + recall)
        f1 = float(2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
        
        # Store with threshold in key name
        thresh_str = str(threshold).replace('.', 'p')  # 0.1 -> 0p1, 0.25 -> 0p25, 0.5 -> 0p5
        metrics[f'precision_at_{thresh_str}'] = precision
        metrics[f'recall_at_{thresh_str}'] = recall
        metrics[f'f1_at_{thresh_str}'] = f1
    
    return metrics


def evaluate_hierarchical(args, loader, model, device):
    model.eval()
    # Clear GPU cache to reduce fragmentation
    if args.device == 'cuda':
        torch.cuda.empty_cache()
    
    all_node_scores: List[torch.Tensor] = []
    all_node_labels: List[torch.Tensor] = []
    all_node_graph_ns: List[int] = []
    all_edge_scores: List[torch.Tensor] = []
    all_edge_labels: List[torch.Tensor] = []
    all_forming_pairs_scores: List[Set[Tuple[int, int]]] = []
    all_forming_pairs_labels: List[Set[Tuple[int, int]]] = []
    # For AP and AUC calculation on full candidate set
    all_form_scores: List[torch.Tensor] = []
    all_form_labels: List[torch.Tensor] = []

    for batched in tqdm(loader, disable=False):
        # Collate now returns: (graph, node_labels, edge_labels, forming_pairs, breaking_pairs, plaus_labels)
        graph, node_labels, edge_labels, forming_pairs, breaking_pairs, _plaus_labels = batched
        graph = graph.to(args.device)
        node_labels = node_labels.to(args.device).float()
        edge_labels = edge_labels.to(args.device).float()
        forming_pairs = forming_pairs.to(args.device)
        breaking_pairs = breaking_pairs.to(args.device)
            
        # Forward
        node_logits, edge_embeds, node_embeds = model(graph)
        # Collect for metrics in all phases
        all_node_scores.append(node_logits.detach().cpu())
        all_node_labels.append(node_labels.detach().cpu())
        # derive per-graph node counts
        n_per_g = graph.batch_num_nodes().tolist()
        all_node_graph_ns.extend(n_per_g)
         
        # Break prediction
        break_logits = model.compute_break_logits(graph, node_embeds, edge_embeds)
        all_edge_scores.append(break_logits.detach().cpu())
        all_edge_labels.append(edge_labels.detach().cpu())
        
        # Form prediction: Use all reactive node pairs, excluding breaking edges
        # Get existing edges (breaking pairs) - these should be excluded from forming candidates
        existing_u, existing_v = graph.edges()
        existing_edges_set = {tuple(edge.tolist()) for edge in torch.stack([existing_u, existing_v], dim=1)}
        
        # Ground truth positive forming pairs
        positive_pairs_set = {tuple(pair.tolist()) for pair in forming_pairs} if forming_pairs.numel() > 0 else set()
        
        # Process each graph in the batch separately
        node_offset = 0
        for i, n_nodes in enumerate(n_per_g):
            # Get reactive nodes for this graph (nodes with label == 1)
            graph_node_labels = node_labels[node_offset:node_offset + n_nodes]
            reactive_nodes = torch.where(graph_node_labels == 1.0)[0] + node_offset
            reactive_nodes_list = reactive_nodes.tolist()
            
            if len(reactive_nodes_list) < 2:
                # Not enough reactive nodes to form pairs
                all_forming_pairs_scores.append(set())
                all_forming_pairs_labels.append(set())
                node_offset += n_nodes
                continue
            
            # Generate all possible pairs from reactive nodes (excluding self-loops)
            candidate_pairs = []
            for u_idx, u in enumerate(reactive_nodes_list):
                for v in reactive_nodes_list[u_idx + 1:]:  # Avoid duplicates and self-loops
                    pair = (u, v)
                    # Exclude existing edges (breaking pairs)
                    if pair not in existing_edges_set and (v, u) not in existing_edges_set:
                        candidate_pairs.append(pair)
            
            if len(candidate_pairs) == 0:
                all_forming_pairs_scores.append(set())
                all_forming_pairs_labels.append(set())
                node_offset += n_nodes
                continue
            
            # Convert to tensor for model evaluation
            candidate_pairs_tensor = torch.tensor(candidate_pairs, device=args.device, dtype=torch.long)
            
            # Get predictions for all candidate pairs
            form_logits = model.compute_form_logits(candidate_pairs_tensor, node_embeds, graph)
            form_probs = torch.sigmoid(form_logits)
            
            # Get predicted pairs at 0.5 threshold
            predicted_mask = (form_probs >= 0.5)
            predicted_forming_pairs = candidate_pairs_tensor[predicted_mask]
            predicted_forming_pairs_set = {tuple(pair.tolist()) for pair in predicted_forming_pairs}
            
            # Get ground truth positives for this graph (check both directions)
            graph_positive_pairs = set()
            for pair in positive_pairs_set:
                # Check if both nodes are in this graph's range
                if node_offset <= pair[0] < node_offset + n_nodes and node_offset <= pair[1] < node_offset + n_nodes:
                    graph_positive_pairs.add(pair)
                    # Also add reverse direction for consistency
                    graph_positive_pairs.add((pair[1], pair[0]))
            
            # Store predictions and labels
            all_forming_pairs_scores.append(predicted_forming_pairs_set)
            all_forming_pairs_labels.append(graph_positive_pairs)
            
            # Store scores and labels for AP/AUC calculation
            # Create binary labels: 1 if pair is in positive_pairs_set (check both directions), 0 otherwise
            candidate_labels = torch.tensor([
                1 if (tuple(pair.tolist()) in positive_pairs_set or (pair[1].item(), pair[0].item()) in positive_pairs_set)
                else 0 
                for pair in candidate_pairs_tensor
            ], device=args.device, dtype=torch.float32)
            
            all_form_scores.append(form_probs.detach().cpu())
            all_form_labels.append(candidate_labels.detach().cpu())
            
            node_offset += n_nodes
        
        # Clear GPU cache periodically to reduce fragmentation
        if args.device == 'cuda':
            torch.cuda.empty_cache()

            
    
    ############ METRICS ############

    # Calculate the forming pairs precision and recall
    form_TP = 0
    form_FP = 0
    form_FN = 0

    if len(all_forming_pairs_scores) > 0:
        for i in range(len(all_forming_pairs_scores)):
            # TP: intersection of predicted and positive labels
            tp = len(all_forming_pairs_scores[i].intersection(all_forming_pairs_labels[i]))
            # FP: predicted pairs that are not in positive labels
            fp = len(all_forming_pairs_scores[i].difference(all_forming_pairs_labels[i]))
            # FN: positive labels that are not in predicted pairs
            fn = len(all_forming_pairs_labels[i].difference(all_forming_pairs_scores[i]))
            form_TP += tp
            form_FP += fp
            form_FN += fn
    
    form_precision = form_TP / (form_TP + form_FP) if (form_TP + form_FP) > 0 else 0.0
    form_recall = form_TP / (form_TP + form_FN) if (form_TP + form_FN) > 0 else 0.0
    form_f1 = 2 * form_precision * form_recall / (form_precision + form_recall) if (form_precision + form_recall) > 0 else 0.0
    
    # Calculate AP and AUC from full candidate set
    form_ap = None
    form_auc = None
    form_scores_all = None
    form_labels_all = None
    if len(all_form_scores) > 0 and average_precision_score is not None:
        form_scores_all = torch.cat(all_form_scores).numpy()
        form_labels_all = torch.cat(all_form_labels).numpy()
        form_ap = float(average_precision_score(form_labels_all, form_scores_all))
        if roc_auc_score is not None:
            try:
                form_auc = float(roc_auc_score(form_labels_all, form_scores_all))
            except Exception:
                form_auc = None
    
    # Compute metrics at multiple thresholds for form
    form_threshold_metrics = {}
    if form_scores_all is not None and form_labels_all is not None:
        form_threshold_metrics = compute_metrics_at_thresholds(form_scores_all, form_labels_all)
        # Rename keys to include 'form_' prefix
        form_threshold_metrics = {f'form_{k}': v for k, v in form_threshold_metrics.items()}
    
    form_metrics = {
        'form_ap': form_ap,
        'form_precision': form_precision,  # Keep backward compatibility (0.5 threshold)
        'form_recall': form_recall,
        'form_f1_at_0p5': form_f1,
        **form_threshold_metrics,  # Add all threshold metrics
    }
    if form_auc is not None:
        form_metrics['form_auc'] = form_auc
        
    # Calculate the node AUC, precision and recall for the reactive nodes
    node_metrics = {}
    if len(all_node_scores) > 0 and average_precision_score is not None:
        node_logits = torch.cat(all_node_scores)  # These are logits, not probabilities
        node_truth = torch.cat(all_node_labels).numpy()
        # Convert logits to probabilities for threshold-based metrics
        node_probs = torch.sigmoid(node_logits).numpy()
        
        node_ap = float(average_precision_score(node_truth, node_probs))
        node_auc = None
        node_precision = None
        node_recall = None
        node_f1 = None
        
        if roc_auc_score is not None:
            try:
                # Use probabilities for AUC
                node_auc = float(roc_auc_score(node_truth, node_probs))
            except Exception:
                node_auc = None
        
        # Compute metrics at multiple thresholds for node
        node_threshold_metrics = compute_metrics_at_thresholds(node_probs, node_truth)
        # Rename keys to include 'node_' prefix
        node_threshold_metrics = {f'node_{k}': v for k, v in node_threshold_metrics.items()}
        
        # Extract 0.5 threshold metrics for backward compatibility (no redundant computation)
        node_precision = node_threshold_metrics.get('node_precision_at_0p5', None)
        node_recall = node_threshold_metrics.get('node_recall_at_0p5', None)
        node_f1 = node_threshold_metrics.get('node_f1_at_0p5', None)
        
        # Top-k precision per graph
        ks = [int(k) for k in args.eval_topk.split(',') if k.strip().isdigit()]
        topk_precisions = {}
        offset = 0
        for k in ks:
            correct = 0
            total = 0
            offset = 0
            for n in all_node_graph_ns:
                if n == 0:
                    continue
                probs_g = node_probs[offset:offset + n]  # Use probabilities
                labels_g = node_truth[offset:offset + n]
                k_eff = min(k, n)
                top_idx = np.argsort(-probs_g)[:k_eff]  # Sort by probabilities
                correct += int(labels_g[top_idx].sum())
                total += k_eff
                offset += n
            topk_precisions[f'node_topk_prec@{k}'] = (correct / max(total, 1))
        
        node_metrics = {
            'node_ap': node_ap,
            **topk_precisions,
            **node_threshold_metrics,  # Add all threshold metrics
        }
        if node_auc is not None:
            node_metrics['node_auc'] = node_auc
        if node_precision is not None:
            node_metrics['node_precision'] = node_precision  # Keep backward compatibility
        if node_recall is not None:
            node_metrics['node_recall'] = node_recall
        if node_f1 is not None:
            node_metrics['node_f1'] = node_f1

    # Calculate the break AUC, precision and recall for the edges
    break_metrics = {}
    if len(all_edge_scores) > 0 and average_precision_score is not None:
        break_logits = torch.cat(all_edge_scores)  # These are logits, not probabilities
        edge_truth = torch.cat(all_edge_labels).numpy()
        # Convert logits to probabilities for threshold-based metrics
        edge_probs = torch.sigmoid(break_logits).numpy()
        
        break_ap = float(average_precision_score(edge_truth, edge_probs))
        break_auc = None
        break_precision = None
        break_recall = None
        break_f1 = None
        
        if roc_auc_score is not None:
            try:
                # Use probabilities for AUC
                break_auc = float(roc_auc_score(edge_truth, edge_probs))
            except Exception:
                break_auc = None
        
        # Compute metrics at multiple thresholds for break
        break_threshold_metrics = compute_metrics_at_thresholds(edge_probs, edge_truth)
        # Rename keys to include 'break_' prefix
        break_threshold_metrics = {f'break_{k}': v for k, v in break_threshold_metrics.items()}
        
        # Extract 0.5 threshold metrics for backward compatibility (no redundant computation)
        break_precision = break_threshold_metrics.get('break_precision_at_0p5', None)
        break_recall = break_threshold_metrics.get('break_recall_at_0p5', None)
        break_f1 = break_threshold_metrics.get('break_f1_at_0p5', None)
        
        # Diagnostic: Log if no predictions but we have positive labels (at 0.5 threshold)
        if break_precision == 0.0 and break_recall == 0.0 and edge_truth.sum() > 0:
            max_prob = float(edge_probs.max())
            mean_prob_positives = float(edge_probs[edge_truth == 1].mean()) if edge_truth.sum() > 0 else 0.0
            print(f"Warning: No break predictions at 0.5 threshold (max_prob={max_prob:.4f}, "
                  f"mean_prob_for_positives={mean_prob_positives:.4f}). Consider using a lower threshold.")
        
        break_metrics = {
            'break_ap': break_ap,
            **break_threshold_metrics,  # Add all threshold metrics
        }
        if break_auc is not None:
            break_metrics['break_auc'] = break_auc
        if break_precision is not None:
            break_metrics['break_precision'] = break_precision  # Keep backward compatibility
        if break_recall is not None:
            break_metrics['break_recall'] = break_recall
        if break_f1 is not None:
            break_metrics['break_f1'] = break_f1

    return form_metrics, node_metrics, break_metrics



def main():
    parser = argparse.ArgumentParser(description='Evaluate ReactionModel on train/val/test.')
    parser.add_argument('--train_folder', type=str, default='graph_dataset/train/dgl_format')
    parser.add_argument('--val_folder', type=str, default='graph_dataset/val/dgl_format')
    parser.add_argument('--test_folder', type=str, default='graph_dataset/test/dgl_format')
    parser.add_argument('--checkpoint', type=str, default='checkpoints/best.pth', help='Path to model checkpoint (best.pth/last.pth)')
    parser.add_argument('--batch_size', type=int, default=512)
    parser.add_argument('--num_workers', type=int, default=8)
    parser.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--eval_topk', type=str, default='1,3,5')
    parser.add_argument('--in_node_feats', type=int, default=None, help='Override inferred node feature dim')
    parser.add_argument('--in_edge_feats', type=int, default=None, help='Override inferred edge feature dim')
    parser.add_argument('--hidden_dim', type=int, default=None, help='Override hidden_dim (else from ckpt)')
    parser.add_argument('--num_heads', type=int, default=None, help='Override num_heads (else from ckpt)')
    parser.add_argument('--num_layers', type=int, default=None, help='Override num_layers (else from ckpt)')
    parser.add_argument('--dropout', type=float, default=0.1, help='Override dropout (else from ckpt)')
    parser.add_argument('--out_csv', type=str, default='analysis/eval/metrics_eval.csv')
    args = parser.parse_args()

    os.makedirs(os.path.dirname(args.out_csv), exist_ok=True)
    print(f'GPU available: {torch.cuda.is_available()}')
    # Load checkpoint FIRST (if present) to fetch saved config and infer dimensions
    ckpt = None
    if os.path.exists(args.checkpoint):
        ckpt = torch.load(args.checkpoint, map_location=args.device, weights_only=False)
    ckpt_config = None
    if isinstance(ckpt, dict) and 'config' in ckpt and isinstance(ckpt['config'], dict):
        ckpt_config = ckpt['config']
    
    # Infer dimensions: CLI override > checkpoint config > dataset inference
    # Start with CLI args or checkpoint config
    in_node_feats = args.in_node_feats
    in_edge_feats = args.in_edge_feats
    hidden_dim = args.hidden_dim
    
    # Try checkpoint config if CLI args not provided
    if in_node_feats is None and ckpt_config is not None:
        in_node_feats = ckpt_config.get('in_node_feats', None)
    if in_edge_feats is None and ckpt_config is not None:
        in_edge_feats = ckpt_config.get('in_edge_feats', None)
    if hidden_dim is None and ckpt_config is not None:
        hidden_dim = ckpt_config.get('hidden_dim', None)
    
    # Data - load to infer dimensions if still needed
    train_dataset = ReactiveSiteDataset(args.train_folder, random_seed=42, preload=False)
    val_dataset = ReactiveSiteDataset(args.val_folder, random_seed=42, preload=False)
    test_dataset = ReactiveSiteDataset(args.test_folder, random_seed=42, preload=False)

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, collate_fn=reactive_site_collate_fn, pin_memory=True)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, collate_fn=reactive_site_collate_fn, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, collate_fn=reactive_site_collate_fn, pin_memory=True)
    
    # Infer from dataset if still not set
    if in_node_feats is None or in_edge_feats is None:
        try:
            g0, node_lbl0, edge_lbl0, forming0, breaking0, _plaus0 = train_dataset[0]
            if in_node_feats is None:
                in_node_feats = g0.ndata['feat'].shape[1]
            if in_edge_feats is None:
                in_edge_feats = g0.edata['feat'].shape[1]
        except Exception:
            # Fallback to defaults if inference fails
            if in_node_feats is None:
                in_node_feats = 7  # Common default
            if in_edge_feats is None:
                in_edge_feats = 5  # Common default
    
    # Final validation - ensure we have valid values
    assert in_node_feats is not None, "in_node_feats must be set (provide --in_node_feats or ensure checkpoint has config)"
    assert in_edge_feats is not None, "in_edge_feats must be set (provide --in_edge_feats or ensure checkpoint has config)"
    assert hidden_dim is not None, "hidden_dim must be set (provide --hidden_dim or ensure checkpoint has config)"
    num_heads = args.num_heads
    num_layers = args.num_layers 
    dropout = args.dropout 

    # Create model with verified values
    model = HierarchicalReactionModel(
        in_node_feats=int(in_node_feats),  # Ensure integer
        in_edge_feats=int(in_edge_feats),  # Ensure integer
        hidden_dim=int(hidden_dim),        # Ensure integer
        num_heads=int(num_heads),
        num_layers=int(num_layers),
        dropout=float(dropout),
    ).to(args.device)
    
    # Load parameters with strict=True first, then fallback to strict=False if needed
    if ckpt is not None:
        state_to_load = ckpt['model_state'] if isinstance(ckpt, dict) and 'model_state' in ckpt else ckpt
        try:
            missing, unexpected = model.load_state_dict(state_to_load, strict=True)
        except Exception as e:
            print(f"Strict load failed ({e}). Retrying with strict=False (this may reduce validity).")
            model.load_state_dict(state_to_load, strict=False)
    else:
        print(f"Warning: checkpoint not found: {args.checkpoint}. Exiting.")
        exit(1)

    # Evaluate splits
    # Clear GPU cache before evaluation to reduce fragmentation
    if args.device == 'cuda':
        torch.cuda.empty_cache()
    
    train_metrics = evaluate_hierarchical(args, loader=train_loader, model=model, device=args.device)
    
    # Clear cache between splits
    if args.device == 'cuda':
        torch.cuda.empty_cache()
    
    val_metrics = evaluate_hierarchical(args, loader=val_loader, model=model, device=args.device)
    
    # Clear cache between splits
    if args.device == 'cuda':
        torch.cuda.empty_cache()
    
    test_metrics = evaluate_hierarchical(args, loader=test_loader, model=model, device=args.device)

    # Print summary
    def fmt(d):
        return {k: (None if v is None else float(v)) for k, v in d.items()}

    print('\n' + '='*80)
    print('SUMMARY METRICS (All Thresholds)')
    print('='*80)
    print('Train:', fmt(train_metrics[0]), fmt(train_metrics[1]), fmt(train_metrics[2]))
    print('Val  :', fmt(val_metrics[0]), fmt(val_metrics[1]), fmt(val_metrics[2]))
    print('Test :', fmt(test_metrics[0]), fmt(test_metrics[1]), fmt(test_metrics[2]))
    
    # Print formatted table for each task type
    def print_metrics_table(task_name, train_m, val_m, test_m, thresholds=[0.1, 0.15, 0.25, 0.3, 0.5]):
        """Print a formatted table of metrics at different thresholds."""
        print(f'\n{"="*80}')
        print(f'{task_name.upper()} METRICS AT DIFFERENT THRESHOLDS')
        print('='*80)
        
        # Get AP and AUC (threshold-independent)
        ap_train = train_m.get(f'{task_name}_ap', None)
        ap_val = val_m.get(f'{task_name}_ap', None)
        ap_test = test_m.get(f'{task_name}_ap', None)
        auc_train = train_m.get(f'{task_name}_auc', None)
        auc_val = val_m.get(f'{task_name}_auc', None)
        auc_test = test_m.get(f'{task_name}_auc', None)
        
        print(f'\nAP (Average Precision):')
        train_str = f'{ap_train:.4f}' if ap_train is not None else 'N/A'
        val_str = f'{ap_val:.4f}' if ap_val is not None else 'N/A'
        test_str = f'{ap_test:.4f}' if ap_test is not None else 'N/A'
        print(f'  Train: {train_str:>8}')
        print(f'  Val:   {val_str:>8}')
        print(f'  Test:  {test_str:>8}')
        
        if auc_train is not None or auc_val is not None or auc_test is not None:
            print(f'\nAUC (ROC-AUC):')
            train_auc_str = f'{auc_train:.4f}' if auc_train is not None else 'N/A'
            val_auc_str = f'{auc_val:.4f}' if auc_val is not None else 'N/A'
            test_auc_str = f'{auc_test:.4f}' if auc_test is not None else 'N/A'
            print(f'  Train: {train_auc_str:>8}')
            print(f'  Val:   {val_auc_str:>8}')
            print(f'  Test:  {test_auc_str:>8}')
        
        print(f'\n{"Threshold":<12} {"Metric":<12} {"Train":<10} {"Val":<10} {"Test":<10}')
        print('-'*80)
        
        for threshold in thresholds:
            thresh_str = str(threshold).replace('.', 'p')
            for metric in ['precision', 'recall', 'f1']:
                key = f'{task_name}_{metric}_at_{thresh_str}'
                train_val = train_m.get(key, None)
                val_val = val_m.get(key, None)
                test_val = test_m.get(key, None)
                
                train_str = f'{train_val:.4f}' if train_val is not None else 'N/A'
                val_str = f'{val_val:.4f}' if val_val is not None else 'N/A'
                test_str = f'{test_val:.4f}' if test_val is not None else 'N/A'
                
                print(f'{threshold:<12} {metric.capitalize():<12} {train_str:<10} {val_str:<10} {test_str:<10}')
    
    # Print tables for each task
    print_metrics_table('break', train_metrics[2], val_metrics[2], test_metrics[2])
    print_metrics_table('form', train_metrics[0], val_metrics[0], test_metrics[0])
    print_metrics_table('node', train_metrics[1], val_metrics[1], test_metrics[1])
    
    print('\n' + '='*80)

    # Save CSV with one row per split, combining all metrics (form, node, break)
    import csv
    fieldnames = ['split']
    # Collect all unique keys from all metrics
    all_keys = set()
    all_keys.update(train_metrics[0].keys())  # form
    all_keys.update(train_metrics[1].keys())  # node
    all_keys.update(train_metrics[2].keys())  # break
    all_keys.update(val_metrics[0].keys())
    all_keys.update(val_metrics[1].keys())
    all_keys.update(val_metrics[2].keys())
    all_keys.update(test_metrics[0].keys())
    all_keys.update(test_metrics[1].keys())
    all_keys.update(test_metrics[2].keys())
    keys = sorted(all_keys)
    fieldnames += keys
    
    with open(args.out_csv, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        # Write one row per split with all metrics combined
        for split_name, form_m, node_m, break_m in [
            ('train', train_metrics[0], train_metrics[1], train_metrics[2]),
            ('val', val_metrics[0], val_metrics[1], val_metrics[2]),
            ('test', test_metrics[0], test_metrics[1], test_metrics[2])
        ]:
            row = {'split': split_name}
            # Combine all metrics from form, node, and break
            combined_metrics = {**form_m, **node_m, **break_m}
            for k in keys:
                row[k] = combined_metrics.get(k, None)
            writer.writerow(row)
    print(f'Saved: {args.out_csv}')


if __name__ == '__main__':
    main()


