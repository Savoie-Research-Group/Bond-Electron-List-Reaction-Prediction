"""
Standalone evaluator for the faster hierarchical reaction link-prediction model.

What it does
- Loads a trained `ReactionModel` + `PlausibilityHead` checkpoint from faster hierarchical training.
- Evaluates on train/val/test datasets using the EXACT same metrics as training:
  - Plausibility: AP, AUC, F1@0.5, accuracy, sensitivity, specificity
  - Node: AP, AUC, F1@0.5 (all graphs + plausible-only)
  - Break: AP, AUC, F1@0.5 (all graphs + plausible-only)
  - Form: AP, AUC, F1@0.5 (all graphs + plausible-only)
  - Set-based: reactive_pair, break_set, form_set, atom metrics
- Prints a concise summary for each split and writes a CSV to `--out_csv`.

Usage
  python -m src.eval.evaluate_faster_hierarchical --checkpoint checkpoints/best.pth

Notes
- Form prediction uses MODEL-PREDICTED reactive nodes (not ground truth)
- Set-based metrics evaluate complete reaction prediction quality
- Evaluation matches training script exactly
"""

import argparse
import os
import sys
from typing import List, Set, Tuple
from tqdm import tqdm
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

sys.path.append('/groups/bsavoie2/bpiguave/EGAT_LINK_PREDICTION')
from src.models.reaction_model import HierarchicalReactionModel, ResidualMLP
from src.data.reactive_site_dataset import ReactiveSiteDataset, reactive_site_collate_fn

try:
    from sklearn.metrics import average_precision_score, f1_score, roc_auc_score, precision_score, recall_score
except Exception:
    average_precision_score = None
    f1_score = None
    roc_auc_score = None
    precision_score = None
    recall_score = None


class PlausibilityHead(nn.Module):
    """
    Plausibility classification head using Option B aggregation:
    Mean pooling of node embeddings + mean pooling of edge embeddings, then concatenate.
    """
    def __init__(self, hidden_dim: int, num_heads: int, dropout: float = 0.1):
        super(PlausibilityHead, self).__init__()
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        
        input_dim = 2 * hidden_dim * num_heads
        
        self.classifier = ResidualMLP(
            input_dim=input_dim,
            hidden_dim=hidden_dim,
            output_dim=1,
            num_layers=4,
            dropout=dropout,
            use_batchnorm=False
        )
    
    def forward(self, node_embeds: torch.Tensor, edge_embeds: torch.Tensor, 
                batch_num_nodes: List[int], batch_num_edges: List[int]) -> torch.Tensor:
        """
        Compute plausibility logits for each graph in the batch.
        """
        batch_size = len(batch_num_nodes)
        device = node_embeds.device
        
        graph_embeds = []
        node_offset = 0
        edge_offset = 0
        
        for i in range(batch_size):
            n_nodes = batch_num_nodes[i]
            n_edges = batch_num_edges[i]
            
            if n_nodes > 0:
                node_embed_i = node_embeds[node_offset:node_offset + n_nodes].mean(dim=0)
            else:
                node_embed_i = torch.zeros(self.hidden_dim * self.num_heads, device=device)
            
            if n_edges > 0:
                edge_embed_i = edge_embeds[edge_offset:edge_offset + n_edges].mean(dim=0)
            else:
                edge_embed_i = torch.zeros(self.hidden_dim * self.num_heads, device=device)
            
            graph_embed = torch.cat([node_embed_i, edge_embed_i], dim=0)
            graph_embeds.append(graph_embed)
            
            node_offset += n_nodes
            edge_offset += n_edges
        
        graph_embeds = torch.stack(graph_embeds, dim=0)
        plaus_logits = self.classifier(graph_embeds).squeeze(-1)
        
        return plaus_logits


def tensor_pairs_to_local_canonical_set(pairs: torch.Tensor, graph_start: int) -> Set[Tuple[int, int]]:
    """Convert global-index pair tensor to a local-index unordered set."""
    if pairs.numel() == 0:
        return set()
    pairs_cpu = pairs.detach().cpu().long()
    out: Set[Tuple[int, int]] = set()
    for p in pairs_cpu:
        u = int(p[0].item()) - graph_start
        v = int(p[1].item()) - graph_start
        out.add((u, v) if u <= v else (v, u))
    return out


def atoms_from_pair_set(pair_set: Set[Tuple[int, int]]) -> Set[int]:
    """Build atom set by taking the union of pair endpoints."""
    atoms: Set[int] = set()
    for u, v in pair_set:
        atoms.add(u)
        atoms.add(v)
    return atoms


def calculate_set_precision_recall_f1(pred_sets: List[Set], gold_sets: List[Set]) -> Tuple[float, float, float]:
    """Micro-averaged set precision/recall/F1 across examples."""
    tp_total = 0
    pred_total = 0
    gold_total = 0
    for pred, gold in zip(pred_sets, gold_sets):
        tp_total += len(pred.intersection(gold))
        pred_total += len(pred)
        gold_total += len(gold)
    precision = tp_total / pred_total if pred_total > 0 else 0.0
    recall = tp_total / gold_total if gold_total > 0 else 0.0
    f1 = 2.0 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    return precision, recall, f1


def evaluate_faster_hierarchical(args, loader, model, plausibility_head, device):
    """
    Evaluate faster hierarchical model matching training script EXACTLY.
    
    This evaluation includes:
    - Plausibility prediction and metrics
    - Node/break/form predictions with plausible-only variants
    - Set-based metrics (reactive pairs, break sets, form sets, atoms)
    - Uses MODEL-PREDICTED reactive nodes for form candidates (not ground truth)
    """
    model.eval()
    plausibility_head.eval()
    # Clear GPU cache to reduce fragmentation
    if args.device == 'cuda':
        torch.cuda.empty_cache()
    
    # Accumulators matching training script
    all_plaus_scores: List[torch.Tensor] = []
    all_plaus_labels: List[torch.Tensor] = []
    
    all_node_scores: List[torch.Tensor] = []
    all_node_labels: List[torch.Tensor] = []
    all_node_graph_ns: List[int] = []
    all_node_plausible_mask: List[torch.Tensor] = []
    
    all_edge_scores: List[torch.Tensor] = []
    all_edge_labels: List[torch.Tensor] = []
    all_edge_plausible_mask: List[torch.Tensor] = []
    
    all_form_scores: List[torch.Tensor] = []
    all_form_labels: List[torch.Tensor] = []
    all_form_plausible_mask: List[torch.Tensor] = []
    
    # Set-based protocol metrics
    plaus_tp = 0
    plaus_tn = 0
    plaus_fp = 0
    plaus_fn = 0
    pred_reactive_pair_sets: List[Set[Tuple[int, int]]] = []
    gold_reactive_pair_sets: List[Set[Tuple[int, int]]] = []
    pred_break_pair_sets: List[Set[Tuple[int, int]]] = []
    gold_break_pair_sets: List[Set[Tuple[int, int]]] = []
    pred_form_pair_sets: List[Set[Tuple[int, int]]] = []
    gold_form_pair_sets: List[Set[Tuple[int, int]]] = []
    pred_atom_sets: List[Set[int]] = []
    gold_atom_sets: List[Set[int]] = []

    with torch.no_grad():
        for batched in tqdm(loader, disable=False):
            # Collate returns: (graph, node_labels, edge_labels, forming_pairs, breaking_pairs, plaus_labels)
            graph, node_labels, edge_labels, forming_pairs, breaking_pairs, plaus_labels = batched
            graph = graph.to(args.device)
            node_labels = node_labels.to(args.device).float()
            edge_labels = edge_labels.to(args.device).float()
            forming_pairs = forming_pairs.to(args.device)
            breaking_pairs = breaking_pairs.to(args.device)
            plaus_labels = plaus_labels.to(args.device).float()
            
            # Forward pass through ReactionModel
            node_logits, edge_embeds, node_embeds = model(graph)
            
            # Get batch info
            batch_num_nodes = graph.batch_num_nodes().tolist()
            batch_num_edges = graph.batch_num_edges().tolist()
            
            # Forward pass through plausibility head
            plaus_logits = plausibility_head(node_embeds, edge_embeds, batch_num_nodes, batch_num_edges)
            
            # Collect plausibility metrics
            all_plaus_scores.append(plaus_logits.detach().cpu())
            all_plaus_labels.append(plaus_labels.detach().cpu())
            
            # Determine which graphs are plausible
            plaus_probs = torch.sigmoid(plaus_logits)
            plaus_mask = plaus_probs >= args.plaus_threshold
            
            # Plausibility confusion matrix
            pred_plaus_np = plaus_mask.detach().cpu().numpy().astype(np.int32)
            gold_plaus_np = (plaus_labels.detach().cpu().numpy() >= 0.5).astype(np.int32)
            plaus_tp += int(((pred_plaus_np == 1) & (gold_plaus_np == 1)).sum())
            plaus_tn += int(((pred_plaus_np == 0) & (gold_plaus_np == 0)).sum())
            plaus_fp += int(((pred_plaus_np == 1) & (gold_plaus_np == 0)).sum())
            plaus_fn += int(((pred_plaus_np == 0) & (gold_plaus_np == 1)).sum())
            
            # Create per-node/per-edge masks for plausible graphs
            node_plaus_mask = torch.zeros(node_logits.size(0), dtype=torch.bool, device=args.device)
            edge_plaus_mask = torch.zeros(edge_labels.size(0), dtype=torch.bool, device=args.device)
            
            node_offset = 0
            edge_offset = 0
            for i, (n_nodes, n_edges) in enumerate(zip(batch_num_nodes, batch_num_edges)):
                if plaus_mask[i]:
                    node_plaus_mask[node_offset:node_offset + n_nodes] = True
                    edge_plaus_mask[edge_offset:edge_offset + n_edges] = True
                node_offset += n_nodes
                edge_offset += n_edges
            
            # Collect node metrics
            all_node_scores.append(node_logits.detach().cpu())
            all_node_labels.append(node_labels.detach().cpu())
            all_node_graph_ns.extend(batch_num_nodes)
            plaus_mask_expanded = []
            for i in range(len(batch_num_nodes)):
                plaus_mask_expanded.append(plaus_mask[i].item())
            all_node_plausible_mask.append(torch.tensor(plaus_mask_expanded, dtype=torch.bool))
            
            # Break prediction
            break_logits = model.compute_break_logits(graph, node_embeds, edge_embeds)
            all_edge_scores.append(break_logits.detach().cpu())
            all_edge_labels.append(edge_labels.detach().cpu())
            all_edge_plausible_mask.append(edge_plaus_mask.detach().cpu())
            
            # Form prediction using FORMING PAIRS (positive) + BREAKING PAIRS (negative)
            if forming_pairs.size(0) > 0:
                pos_pairs = forming_pairs
                pos_labels = torch.ones(pos_pairs.size(0), device=args.device, dtype=torch.float32)
                neg_pairs = breaking_pairs
                neg_labels = torch.zeros(neg_pairs.size(0), device=args.device, dtype=torch.float32)
                all_pairs = torch.cat([pos_pairs, neg_pairs], dim=0)
                y_form = torch.cat([pos_labels, neg_labels], dim=0)
                
                form_logits = model.compute_form_logits(all_pairs, node_embeds, graph)
                
                # Determine which form pairs belong to plausible graphs
                form_plaus_mask = torch.zeros(all_pairs.size(0), dtype=torch.bool, device=args.device)
                node_offset = 0
                for i, n_nodes in enumerate(batch_num_nodes):
                    graph_start = node_offset
                    graph_end = node_offset + n_nodes
                    pair_in_graph = (all_pairs[:, 0] >= graph_start) & (all_pairs[:, 0] < graph_end)
                    if plaus_mask[i]:
                        form_plaus_mask[pair_in_graph] = True
                    node_offset += n_nodes
                
                all_form_scores.append(form_logits.detach().cpu())
                all_form_labels.append(y_form.detach().cpu())
                all_form_plausible_mask.append(form_plaus_mask.detach().cpu())
            
            # Set-based protocol evaluation (on gold-plausible graphs only)
            node_probs = torch.sigmoid(node_logits)
            break_probs = torch.sigmoid(break_logits)
            edges_u, edges_v = graph.edges()
            
            node_offset = 0
            edge_offset = 0
            for i, (n_nodes, n_edges) in enumerate(zip(batch_num_nodes, batch_num_edges)):
                graph_start = node_offset
                graph_end = node_offset + n_nodes
                
                # Protocol items are defined only on gold-plausible examples
                is_gold_plausible = bool(plaus_labels[i].item() >= 0.5)
                if not is_gold_plausible:
                    node_offset += n_nodes
                    edge_offset += n_edges
                    continue
                
                # Gold forming pairs
                if forming_pairs.numel() > 0:
                    in_graph_form = (forming_pairs[:, 0] >= graph_start) & (forming_pairs[:, 0] < graph_end)
                    gold_form_pairs = forming_pairs[in_graph_form]
                else:
                    gold_form_pairs = torch.empty((0, 2), dtype=torch.long, device=args.device)
                gold_form_set = tensor_pairs_to_local_canonical_set(gold_form_pairs, graph_start)
                
                # Gold breaking pairs
                graph_u = edges_u[edge_offset:edge_offset + n_edges]
                graph_v = edges_v[edge_offset:edge_offset + n_edges]
                graph_edge_labels = edge_labels[edge_offset:edge_offset + n_edges]
                gold_break_mask = graph_edge_labels >= 0.5
                if gold_break_mask.any():
                    gold_break_pairs = torch.stack([graph_u[gold_break_mask], graph_v[gold_break_mask]], dim=1)
                else:
                    gold_break_pairs = torch.empty((0, 2), dtype=torch.long, device=args.device)
                gold_break_set = tensor_pairs_to_local_canonical_set(gold_break_pairs, graph_start)
                
                # Predicted breaking pairs
                graph_break_probs = break_probs[edge_offset:edge_offset + n_edges]
                pred_break_mask = graph_break_probs >= 0.5
                if pred_break_mask.any():
                    pred_break_pairs = torch.stack([graph_u[pred_break_mask], graph_v[pred_break_mask]], dim=1)
                else:
                    pred_break_pairs = torch.empty((0, 2), dtype=torch.long, device=args.device)
                pred_break_set = tensor_pairs_to_local_canonical_set(pred_break_pairs, graph_start)
                
                # Predicted forming pairs from MODEL-PREDICTED reactive nodes
                graph_node_probs = node_probs[graph_start:graph_end]
                reactive_nodes = torch.where(graph_node_probs >= 0.5)[0].tolist()
                
                existing_edges_set = set()
                for j in range(n_edges):
                    u_local = int((graph_u[j] - graph_start).item())
                    v_local = int((graph_v[j] - graph_start).item())
                    existing_edges_set.add((u_local, v_local) if u_local <= v_local else (v_local, u_local))
                
                candidate_pairs_local: List[Tuple[int, int]] = []
                candidate_scores: List[float] = []
                if len(reactive_nodes) >= 2:
                    for r_idx, u_local in enumerate(reactive_nodes):
                        for v_local in reactive_nodes[r_idx + 1:]:
                            pair = (u_local, v_local) if u_local <= v_local else (v_local, u_local)
                            if pair in existing_edges_set:
                                continue
                            score = float(graph_node_probs[u_local].item() * graph_node_probs[v_local].item())
                            candidate_pairs_local.append((u_local, v_local))
                            candidate_scores.append(score)
                
                if len(candidate_pairs_local) > 0:
                    sorted_idx = sorted(range(len(candidate_scores)), key=lambda k: candidate_scores[k], reverse=True)
                    top_k = min(20, len(candidate_pairs_local))
                    top_local = [candidate_pairs_local[k] for k in sorted_idx[:top_k]]
                    candidate_local_tensor = torch.tensor(top_local, dtype=torch.long, device=args.device)
                    candidate_global_tensor = candidate_local_tensor + graph_start
                    candidate_logits = model.compute_form_logits(candidate_global_tensor, node_embeds, graph)
                    pred_form_mask = torch.sigmoid(candidate_logits) >= 0.5
                    if pred_form_mask.any():
                        pred_form_pairs = candidate_global_tensor[pred_form_mask]
                    else:
                        pred_form_pairs = torch.empty((0, 2), dtype=torch.long, device=args.device)
                else:
                    pred_form_pairs = torch.empty((0, 2), dtype=torch.long, device=args.device)
                pred_form_set = tensor_pairs_to_local_canonical_set(pred_form_pairs, graph_start)
                
                # Combined reactive pairs and derived atom sets
                gold_reactive_set = gold_break_set.union(gold_form_set)
                pred_reactive_set = pred_break_set.union(pred_form_set)
                
                gold_atoms = atoms_from_pair_set(gold_reactive_set)
                pred_atoms = atoms_from_pair_set(pred_reactive_set)
                
                gold_form_pair_sets.append(gold_form_set)
                pred_form_pair_sets.append(pred_form_set)
                gold_break_pair_sets.append(gold_break_set)
                pred_break_pair_sets.append(pred_break_set)
                gold_reactive_pair_sets.append(gold_reactive_set)
                pred_reactive_pair_sets.append(pred_reactive_set)
                gold_atom_sets.append(gold_atoms)
                pred_atom_sets.append(pred_atoms)
                
                node_offset += n_nodes
                edge_offset += n_edges
            
            # Clear GPU cache periodically
            if args.device == 'cuda':
                torch.cuda.empty_cache()

    
    ############ COMPUTE METRICS (matching training script) ############
    metrics = {}
    
    # Plausibility metrics
    if len(all_plaus_scores) > 0 and average_precision_score is not None:
        plaus_logits = torch.cat(all_plaus_scores)
        plaus_truth = torch.cat(all_plaus_labels).numpy()
        plaus_probs = torch.sigmoid(plaus_logits).numpy()
        
        plaus_ap = float(average_precision_score(plaus_truth, plaus_probs))
        metrics['plaus_ap'] = plaus_ap
        
        if roc_auc_score is not None:
            try:
                plaus_auc = float(roc_auc_score(plaus_truth, plaus_probs))
                metrics['plaus_auc'] = plaus_auc
            except Exception:
                pass
        
        pred_fixed = (plaus_probs >= 0.5).astype(np.int32)
        metrics['plaus_f1_at_0p5'] = float(f1_score(plaus_truth, pred_fixed))
        tp = ((pred_fixed == 1) & (plaus_truth == 1)).sum()
        fp = ((pred_fixed == 1) & (plaus_truth == 0)).sum()
        fn = ((pred_fixed == 0) & (plaus_truth == 1)).sum()
        metrics['plaus_precision_at_0p5'] = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        metrics['plaus_recall_at_0p5'] = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    
    # Plausibility confusion matrix metrics
    total_plaus = plaus_tp + plaus_tn + plaus_fp + plaus_fn
    if total_plaus > 0:
        metrics['plaus_accuracy'] = (plaus_tp + plaus_tn) / total_plaus
        metrics['plaus_sensitivity'] = plaus_tp / (plaus_tp + plaus_fn) if (plaus_tp + plaus_fn) > 0 else 0.0
        metrics['plaus_specificity'] = plaus_tn / (plaus_tn + plaus_fp) if (plaus_tn + plaus_fp) > 0 else 0.0
    
    # Node metrics
    if len(all_node_scores) > 0 and average_precision_score is not None:
        node_logits = torch.cat(all_node_scores)
        node_truth = torch.cat(all_node_labels).numpy()
        node_probs = torch.sigmoid(node_logits).numpy()
        
        # All nodes metrics
        ap_all = float(average_precision_score(node_truth, node_probs))
        metrics['node_ap'] = ap_all
        
        # Plausible-only metrics
        plaus_mask_all = torch.cat(all_node_plausible_mask)
        node_graph_ns_all = torch.tensor(all_node_graph_ns)
        
        node_plaus_mask_expanded = torch.zeros(node_logits.size(0), dtype=torch.bool)
        node_offset = 0
        for i, n_nodes in enumerate(node_graph_ns_all):
            if plaus_mask_all[i]:
                node_plaus_mask_expanded[node_offset:node_offset + n_nodes] = True
            node_offset += n_nodes
        
        if node_plaus_mask_expanded.any():
            ap_plausible_only = float(average_precision_score(
                node_truth[node_plaus_mask_expanded.numpy()],
                node_probs[node_plaus_mask_expanded.numpy()]
            ))
            metrics['node_ap_plausible_only'] = ap_plausible_only
        
        if roc_auc_score is not None:
            try:
                metrics['node_auc'] = float(roc_auc_score(node_truth, node_probs))
            except Exception:
                pass
        
        pred_fixed = (node_probs >= 0.5).astype(np.int32)
        metrics['node_f1_at_0p5'] = float(f1_score(node_truth, pred_fixed))
        tp = ((pred_fixed == 1) & (node_truth == 1)).sum()
        fp = ((pred_fixed == 1) & (node_truth == 0)).sum()
        fn = ((pred_fixed == 0) & (node_truth == 1)).sum()
        metrics['node_precision_at_0p5'] = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        metrics['node_recall_at_0p5'] = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    
    # Break metrics
    if len(all_edge_scores) > 0 and average_precision_score is not None:
        break_logits = torch.cat(all_edge_scores)
        edge_truth = torch.cat(all_edge_labels).numpy()
        edge_probs = torch.sigmoid(break_logits).numpy()
        
        # All edges metrics
        edge_ap_all = float(average_precision_score(edge_truth, edge_probs))
        metrics['break_ap'] = edge_ap_all
        
        # Plausible-only metrics
        edge_plaus_mask_all = torch.cat(all_edge_plausible_mask).numpy()
        if edge_plaus_mask_all.any():
            edge_ap_plausible_only = float(average_precision_score(
                edge_truth[edge_plaus_mask_all],
                edge_probs[edge_plaus_mask_all]
            ))
            metrics['break_ap_plausible_only'] = edge_ap_plausible_only
        
        if roc_auc_score is not None:
            try:
                metrics['break_auc'] = float(roc_auc_score(edge_truth, edge_probs))
            except Exception:
                pass
        
        pred_fixed = (edge_probs >= 0.5).astype(np.int32)
        metrics['break_f1_at_0p5'] = float(f1_score(edge_truth, pred_fixed))
        tp = ((pred_fixed == 1) & (edge_truth == 1)).sum()
        fp = ((pred_fixed == 1) & (edge_truth == 0)).sum()
        fn = ((pred_fixed == 0) & (edge_truth == 1)).sum()
        metrics['break_precision_at_0p5'] = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        metrics['break_recall_at_0p5'] = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    
    # Form metrics
    if len(all_form_scores) > 0 and average_precision_score is not None:
        form_logits = torch.cat(all_form_scores)
        form_truth = torch.cat(all_form_labels).numpy()
        form_probs = torch.sigmoid(form_logits).numpy()
        
        # All form pairs metrics
        form_ap_all = float(average_precision_score(form_truth, form_probs))
        metrics['form_ap'] = form_ap_all
        
        # Plausible-only metrics
        form_plaus_mask_all = torch.cat(all_form_plausible_mask).numpy()
        if form_plaus_mask_all.any():
            form_ap_plausible_only = float(average_precision_score(
                form_truth[form_plaus_mask_all],
                form_probs[form_plaus_mask_all]
            ))
            metrics['form_ap_plausible_only'] = form_ap_plausible_only
        
        if roc_auc_score is not None:
            try:
                metrics['form_auc'] = float(roc_auc_score(form_truth, form_probs))
            except Exception:
                pass
        
        pred_fixed = (form_probs >= 0.5).astype(np.int32)
        metrics['form_f1_at_0p5'] = float(f1_score(form_truth, pred_fixed))
        tp = ((pred_fixed == 1) & (form_truth == 1)).sum()
        fp = ((pred_fixed == 1) & (form_truth == 0)).sum()
        fn = ((pred_fixed == 0) & (form_truth == 1)).sum()
        metrics['form_precision_at_0p5'] = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        metrics['form_recall_at_0p5'] = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    
    # Set-based protocol metrics (CRITICAL - these are the most important!)
    if len(gold_reactive_pair_sets) > 0:
        reactive_p, reactive_r, reactive_f1 = calculate_set_precision_recall_f1(pred_reactive_pair_sets, gold_reactive_pair_sets)
        brk_p, brk_r, brk_f1 = calculate_set_precision_recall_f1(pred_break_pair_sets, gold_break_pair_sets)
        frm_p, frm_r, frm_f1 = calculate_set_precision_recall_f1(pred_form_pair_sets, gold_form_pair_sets)
        atom_p, atom_r, atom_f1 = calculate_set_precision_recall_f1(pred_atom_sets, gold_atom_sets)
        metrics.update({
            'reactive_pair_precision': reactive_p,
            'reactive_pair_recall': reactive_r,
            'reactive_pair_f1': reactive_f1,
            'break_set_precision': brk_p,
            'break_set_recall': brk_r,
            'break_set_f1': brk_f1,
            'form_set_precision': frm_p,
            'form_set_recall': frm_r,
            'form_set_f1': frm_f1,
            'atom_precision': atom_p,
            'atom_recall': atom_r,
            'atom_f1': atom_f1,
        })
    
    return metrics



def main():
    parser = argparse.ArgumentParser(description='Evaluate Faster Hierarchical ReactionModel on train/val/test.')
    parser.add_argument('--train_folder', type=str, default='graph_dataset/train/dgl_format')
    parser.add_argument('--val_folder', type=str, default='graph_dataset/val/dgl_format')
    parser.add_argument('--test_folder', type=str, default='graph_dataset/test/dgl_format')
    parser.add_argument('--checkpoint', type=str, default='checkpoints/best.pth', help='Path to model checkpoint (best.pth/last.pth)')
    parser.add_argument('--batch_size', type=int, default=512)
    parser.add_argument('--num_workers', type=int, default=8)
    parser.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--plaus_threshold', type=float, default=0.5, help='Plausibility threshold (default: 0.5)')
    parser.add_argument('--in_node_feats', type=int, default=None, help='Override inferred node feature dim')
    parser.add_argument('--in_edge_feats', type=int, default=None, help='Override inferred edge feature dim')
    parser.add_argument('--hidden_dim', type=int, default=None, help='Override hidden_dim (else from ckpt)')
    parser.add_argument('--num_heads', type=int, default=None, help='Override num_heads (else from ckpt)')
    parser.add_argument('--num_layers', type=int, default=None, help='Override num_layers (else from ckpt)')
    parser.add_argument('--dropout', type=float, default=0.1, help='Override dropout (else from ckpt)')
    parser.add_argument('--out_csv', type=str, default='analysis/eval/metrics_eval_faster_hierarchical.csv')
    args = parser.parse_args()

    os.makedirs(os.path.dirname(args.out_csv), exist_ok=True)
    print(f'GPU available: {torch.cuda.is_available()}')
    print('Evaluating Faster Hierarchical Model with Plausibility (matching training script)')
    
    # Load checkpoint FIRST (if present) to fetch saved config and infer dimensions
    ckpt = None
    if os.path.exists(args.checkpoint):
        ckpt = torch.load(args.checkpoint, map_location=args.device, weights_only=False)
    else:
        print(f"Error: Checkpoint not found: {args.checkpoint}")
        exit(1)
    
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
    
    # Load num_heads and num_layers from checkpoint or CLI
    num_heads = args.num_heads
    if num_heads is None and ckpt_config is not None:
        num_heads = ckpt_config.get('num_heads', None)
    if num_heads is None:
        num_heads = 4  # Default fallback
    
    num_layers = args.num_layers
    if num_layers is None and ckpt_config is not None:
        num_layers = ckpt_config.get('num_layers', None)
    if num_layers is None:
        num_layers = 3  # Default fallback
    
    dropout = args.dropout
    if dropout is None and ckpt_config is not None:
        dropout = ckpt_config.get('dropout', 0.1) 

    # Create model with verified values
    model = HierarchicalReactionModel(
        in_node_feats=int(in_node_feats),
        in_edge_feats=int(in_edge_feats),
        hidden_dim=int(hidden_dim),
        num_heads=int(num_heads),
        num_layers=int(num_layers),
        dropout=float(dropout),
    ).to(args.device)
    
    # Create plausibility head
    plausibility_head = PlausibilityHead(
        hidden_dim=int(hidden_dim),
        num_heads=int(num_heads),
        dropout=float(dropout)
    ).to(args.device)
    
    # Load parameters
    if isinstance(ckpt, dict):
        # Load model state
        if 'model_state' in ckpt:
            try:
                model.load_state_dict(ckpt['model_state'], strict=True)
                print("Model loaded successfully (strict=True)")
            except Exception as e:
                print(f"Strict load failed ({e}). Retrying with strict=False.")
                model.load_state_dict(ckpt['model_state'], strict=False)
        else:
            print("Warning: 'model_state' not found in checkpoint")
        
        # Load plausibility head state
        if 'plausibility_head_state' in ckpt:
            try:
                plausibility_head.load_state_dict(ckpt['plausibility_head_state'], strict=True)
                print("Plausibility head loaded successfully (strict=True)")
            except Exception as e:
                print(f"Plausibility head strict load failed ({e}). Retrying with strict=False.")
                plausibility_head.load_state_dict(ckpt['plausibility_head_state'], strict=False)
        else:
            print("WARNING: 'plausibility_head_state' not found in checkpoint!")
            print("This evaluation will not have valid plausibility predictions.")
    else:
        print("Error: Checkpoint format not recognized.")
        exit(1)

    # Evaluate splits
    # Clear GPU cache before evaluation to reduce fragmentation
    if args.device == 'cuda':
        torch.cuda.empty_cache()
    
    print('\nEvaluating on train set...')
    train_metrics = evaluate_faster_hierarchical(args, loader=train_loader, model=model, plausibility_head=plausibility_head, device=args.device)
    
    # Clear cache between splits
    if args.device == 'cuda':
        torch.cuda.empty_cache()
    
    print('\nEvaluating on val set...')
    val_metrics = evaluate_faster_hierarchical(args, loader=val_loader, model=model, plausibility_head=plausibility_head, device=args.device)
    
    # Clear cache between splits
    if args.device == 'cuda':
        torch.cuda.empty_cache()
    
    print('\nEvaluating on test set...')
    test_metrics = evaluate_faster_hierarchical(args, loader=test_loader, model=model, plausibility_head=plausibility_head, device=args.device)

    # Print summary
    print('\n' + '='*80)
    print('EVALUATION SUMMARY (Matching Training Script)')
    print('='*80)
    
    # Print key metrics in a concise table
    key_metrics = [
        'plaus_f1_at_0p5',
        'node_ap',
        'break_f1_at_0p5',
        'form_f1_at_0p5',
        'reactive_pair_f1',
        'break_set_f1',
        'form_set_f1',
        'atom_f1'
    ]
    
    print(f'\n{"Metric":<25} {"Train":<12} {"Val":<12} {"Test":<12}')
    print('-'*80)
    for metric in key_metrics:
        train_val = train_metrics.get(metric, None)
        val_val = val_metrics.get(metric, None)
        test_val = test_metrics.get(metric, None)
        
        train_str = f'{train_val:.4f}' if train_val is not None else 'N/A'
        val_str = f'{val_val:.4f}' if val_val is not None else 'N/A'
        test_str = f'{test_val:.4f}' if test_val is not None else 'N/A'
        
        print(f'{metric:<25} {train_str:<12} {val_str:<12} {test_str:<12}')
    
    print('\n' + '='*80)
    print('FULL METRICS (All available)')
    print('='*80)
    print(f'\nTrain: {len(train_metrics)} metrics')
    for k, v in sorted(train_metrics.items()):
        val_str = f'{v:.4f}' if v is not None else 'N/A'
        print(f'  {k}: {val_str}')
    
    print(f'\nVal: {len(val_metrics)} metrics')
    for k, v in sorted(val_metrics.items()):
        val_str = f'{v:.4f}' if v is not None else 'N/A'
        print(f'  {k}: {val_str}')
    
    print(f'\nTest: {len(test_metrics)} metrics')
    for k, v in sorted(test_metrics.items()):
        val_str = f'{v:.4f}' if v is not None else 'N/A'
        print(f'  {k}: {val_str}')
    
    print('\n' + '='*80)

    # Save CSV with one row per split
    import csv
    fieldnames = ['split']
    # Collect all unique keys from all metrics
    all_keys = set()
    all_keys.update(train_metrics.keys())
    all_keys.update(val_metrics.keys())
    all_keys.update(test_metrics.keys())
    keys = sorted(all_keys)
    fieldnames += keys
    
    with open(args.out_csv, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        # Write one row per split
        for split_name, metrics_dict in [
            ('train', train_metrics),
            ('val', val_metrics),
            ('test', test_metrics)
        ]:
            row = {'split': split_name}
            for k in keys:
                row[k] = metrics_dict.get(k, None)
            writer.writerow(row)
    print(f'\nSaved: {args.out_csv}')
    print('='*80)


if __name__ == '__main__':
    main()

