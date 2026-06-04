import argparse
import os
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import DataLoader
import numpy as np
import dgl
from tqdm import tqdm
from typing import List, Tuple, Set
import csv
import sys
import random
sys.path.append('/groups/bsavoie2/bpiguave/EGAT_Reaction_Exploration')  # Adjust this path as needed
from src.models.reaction_model import HierarchicalReactionModel
from src.models.reaction_model import ResidualMLP
from src.data.reactive_site_dataset import ReactiveSiteDataset, reactive_site_collate_fn

# Optional evaluation dependencies
from sklearn.metrics import average_precision_score, precision_recall_curve, f1_score, roc_auc_score, precision_score, recall_score


TRAIN_FOLDER = 'graph_dataset/train/dgl_format'
VAL_FOLDER = 'graph_dataset/val/dgl_format'
TEST_FOLDER = 'graph_dataset/test/dgl_format'


def focal_loss_with_logits(logits, targets, alpha=0.25, gamma=2.0, reduction='mean'):
    """
    Focal Loss for binary classification.
    
    FL(p_t) = -alpha_t * (1 - p_t)^gamma * log(p_t)
    
    Args:
        logits: [N] tensor of logits (before sigmoid)
        targets: [N] tensor of binary labels (0 or 1)
        alpha: Weighting factor for rare class (default 0.25)
        gamma: Focusing parameter (default 2.0, higher = more focus on hard examples)
        reduction: 'mean', 'sum', or 'none'
    
    Returns:
        Focal loss value(s)
    """
    # Compute BCE with logits (numerically stable)
    bce_loss = F.binary_cross_entropy_with_logits(logits, targets, reduction='none')
    
    # Compute p_t: probability of true class
    p_t = torch.exp(-bce_loss)  # p_t = sigmoid(logit) if target=1, else 1-sigmoid(logit)
    
    # Compute focal weight: (1 - p_t)^gamma
    focal_weight = (1 - p_t) ** gamma
    
    # Apply alpha weighting: alpha for positive class, (1-alpha) for negative class
    alpha_t = alpha * targets + (1 - alpha) * (1 - targets)
    
    # Combine: focal_loss = alpha_t * focal_weight * bce_loss
    focal_loss = alpha_t * focal_weight * bce_loss
    
    if reduction == 'mean':
        return focal_loss.mean()
    elif reduction == 'sum':
        return focal_loss.sum()
    else:  # 'none'
        return focal_loss


def normalize_pairs_to_canonical(pairs):
    """
    Normalize pairs to canonical order (u < v) for undirected graphs.
    
    Args:
        pairs: [N, 2] tensor of node pairs
    
    Returns:
        normalized_pairs: [N, 2] tensor with pairs in canonical order (u < v)
    """
    u = pairs[:, 0]
    v = pairs[:, 1]
    u_min = torch.min(u, v)
    v_max = torch.max(u, v)
    return torch.stack([u_min, v_max], dim=1)


def is_pair_in_exclusion_set(candidate_pairs, exclusion_pairs):
    """
    Check if candidate pairs are in exclusion set using memory-efficient approach.
    Uses chunked comparison or hash set depending on sizes to avoid OOM.
    
    Args:
        candidate_pairs: [N, 2] tensor of candidate pairs
        exclusion_pairs: [M, 2] tensor of pairs to exclude
    
    Returns:
        is_excluded: [N] boolean tensor indicating if each candidate is excluded
    """
    if exclusion_pairs.numel() == 0:
        return torch.zeros(candidate_pairs.size(0), dtype=torch.bool, device=candidate_pairs.device)
    
    N = candidate_pairs.size(0)
    M = exclusion_pairs.size(0)
    
    # Normalize both to canonical order
    candidates_norm = normalize_pairs_to_canonical(candidate_pairs)  # [N, 2]
    exclusion_norm = normalize_pairs_to_canonical(exclusion_pairs)   # [M, 2]
    
    # Memory-efficient approach: use hash set for large cases
    # If N * M > threshold, use CPU hash set (more memory efficient)
    # Otherwise use chunked GPU comparison
    MEMORY_THRESHOLD = 100_000_000  # 100M elements
    
    if N * M > MEMORY_THRESHOLD:
        # Convert exclusion pairs to CPU set for O(1) lookup
        exclusion_set = {tuple(pair.tolist()) for pair in exclusion_norm.cpu()}
        
        # Process candidates in chunks and check against set
        is_excluded = torch.zeros(N, dtype=torch.bool, device=candidate_pairs.device)
        CHUNK_SIZE = 100_000  # Process 100K candidates at a time
        
        for i in range(0, N, CHUNK_SIZE):
            end_idx = min(i + CHUNK_SIZE, N)
            chunk = candidates_norm[i:end_idx].cpu()
            chunk_excluded = torch.tensor([
                tuple(pair.tolist()) in exclusion_set for pair in chunk
            ], dtype=torch.bool)
            is_excluded[i:end_idx] = chunk_excluded.to(candidate_pairs.device)
    else:
        # Use chunked GPU comparison for smaller cases
        # Process candidates in chunks to avoid creating huge intermediate tensors
        is_excluded = torch.zeros(N, dtype=torch.bool, device=candidate_pairs.device)
        CHUNK_SIZE = 50_000  # Process 50K candidates at a time
        
        for i in range(0, N, CHUNK_SIZE):
            end_idx = min(i + CHUNK_SIZE, N)
            chunk = candidates_norm[i:end_idx]  # [chunk_size, 2]
            
            # Use broadcasting: [chunk_size, 1, 2] vs [1, M, 2]
            chunk_expanded = chunk.unsqueeze(1)  # [chunk_size, 1, 2]
            exclusion_expanded = exclusion_norm.unsqueeze(0)  # [1, M, 2]
            
            # Check matches: [chunk_size, M]
            matches = torch.all(chunk_expanded == exclusion_expanded, dim=2)
            is_excluded[i:end_idx] = torch.any(matches, dim=1)
    
    return is_excluded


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


class PlausibilityHead(nn.Module):
    """
    Plausibility classification head using Option B aggregation:
    Mean pooling of node embeddings + mean pooling of edge embeddings, then concatenate.
    """
    def __init__(self, hidden_dim: int, num_heads: int, dropout: float = 0.1):
        super(PlausibilityHead, self).__init__()
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        
        # Input: concatenated mean node + mean edge embeddings
        # [batch_size, 2 * hidden_dim * num_heads]
        input_dim = 2 * hidden_dim * num_heads
        
        # MLP classifier similar to other heads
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
        
        Args:
            node_embeds: [total_nodes, hidden_dim * num_heads] node embeddings
            edge_embeds: [total_edges, hidden_dim * num_heads] edge embeddings
            batch_num_nodes: List of node counts per graph
            batch_num_edges: List of edge counts per graph
        
        Returns:
            plaus_logits: [batch_size] logits (one per graph)
        """
        batch_size = len(batch_num_nodes)
        device = node_embeds.device
        
        # Aggregate per graph: mean pooling
        graph_embeds = []
        node_offset = 0
        edge_offset = 0
        
        for i in range(batch_size):
            n_nodes = batch_num_nodes[i]
            n_edges = batch_num_edges[i]
            
            # Mean pool node embeddings for this graph
            if n_nodes > 0:
                node_embed_i = node_embeds[node_offset:node_offset + n_nodes].mean(dim=0)  # [hidden_dim * num_heads]
            else:
                node_embed_i = torch.zeros(self.hidden_dim * self.num_heads, device=device)
            
            # Mean pool edge embeddings for this graph
            if n_edges > 0:
                edge_embed_i = edge_embeds[edge_offset:edge_offset + n_edges].mean(dim=0)  # [hidden_dim * num_heads]
            else:
                edge_embed_i = torch.zeros(self.hidden_dim * self.num_heads, device=device)
            
            # Concatenate node + edge mean embeddings
            graph_embed = torch.cat([node_embed_i, edge_embed_i], dim=0)  # [2 * hidden_dim * num_heads]
            graph_embeds.append(graph_embed)
            
            node_offset += n_nodes
            edge_offset += n_edges
        
        # Stack to [batch_size, 2 * hidden_dim * num_heads]
        graph_embeds = torch.stack(graph_embeds, dim=0)
        
        # Classify
        plaus_logits = self.classifier(graph_embeds).squeeze(-1)  # [batch_size]
        
        return plaus_logits


BATCH_SIZE = 512
NUM_EPOCHS = 50
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-4

def main():
    parser = argparse.ArgumentParser(description='Train ReactionModel with plausibility head for hierarchical tasks')
    parser.add_argument('--train_folder', type=str, default=TRAIN_FOLDER,
                       help='Directory containing training DGL format data')
    parser.add_argument('--val_folder', type=str, default=VAL_FOLDER,
                       help='Directory containing validation DGL format data')
    parser.add_argument('--test_folder', type=str, default=TEST_FOLDER,
                       help='Directory containing test DGL format data')
    parser.add_argument('--batch_size', type=int, default=BATCH_SIZE,
                       help='Batch size for training')
    parser.add_argument('--num_epochs', type=int, default=NUM_EPOCHS,
                       help='Number of training epochs')
    parser.add_argument('--learning_rate', type=float, default=LEARNING_RATE,
                       help='Learning rate')
    parser.add_argument('--weight_decay', type=float, default=WEIGHT_DECAY,
                       help='Weight decay for regularization')
    parser.add_argument('--hidden_dim', type=int, default=64,
                       help='Hidden dimension size')
    parser.add_argument('--num_heads', type=int, default=4,
                       help='Number of attention heads')
    parser.add_argument('--num_layers', type=int, default=3,
                       help='Number of GAT layers')
    parser.add_argument('--dropout', type=float, default=0.1,
                       help='Dropout rate')
    parser.add_argument('--node_loss_weight', type=float, default=1.0,
                       help='Weight for node/reactivity loss')
    parser.add_argument('--break_loss_weight', type=float, default=1.0,
                       help='Weight for bond-breaking loss')
    parser.add_argument('--form_loss_weight', type=float, default=2.0,
                       help='Weight for bond-forming loss')
    parser.add_argument('--plaus_loss_weight', type=float, default=1.0,
                       help='Weight for plausibility loss')
    parser.add_argument('--edge_weight', type=float, default=5.0,
                       help='Weight for edge weight')
    parser.add_argument('--use_focal_loss', action='store_true', default=True,
                       help='Use focal loss instead of BCE for form prediction (default: True)')
    parser.add_argument('--no_focal_loss', dest='use_focal_loss', action='store_false',
                       help='Disable focal loss and use BCE instead')
    parser.add_argument('--use_focal_loss_break', action='store_true', default=False,
                       help='Use focal loss for break prediction (helps with class imbalance, default: False)')
    parser.add_argument('--use_focal_loss_node', action='store_true', default=False,
                       help='Use focal loss for node/reactivity prediction (helps with class imbalance, default: False)')
    parser.add_argument('--use_focal_loss_plaus', action='store_true', default=False,
                       help='Use focal loss for plausibility prediction (helps with class imbalance, default: False)')
    parser.add_argument('--focal_alpha', type=float, default=0.25,
                       help='Alpha parameter for focal loss (class weighting, default: 0.25)')
    parser.add_argument('--focal_gamma', type=float, default=2.0,
                       help='Gamma parameter for focal loss (focusing parameter, default: 2.0)')
    parser.add_argument('--break_focal_alpha', type=float, default=0.5,
                       help='Alpha parameter for break focal loss (higher = more weight on positives, default: 0.5)')
    parser.add_argument('--break_focal_gamma', type=float, default=2.0,
                       help='Gamma parameter for break focal loss (focusing parameter, default: 2.0)')
    parser.add_argument('--node_focal_alpha', type=float, default=0.25,
                       help='Alpha parameter for node focal loss (class weighting, default: 0.25)')
    parser.add_argument('--node_focal_gamma', type=float, default=2.0,
                       help='Gamma parameter for node focal loss (focusing parameter, default: 2.0)')
    parser.add_argument('--plaus_focal_alpha', type=float, default=0.25,
                       help='Alpha parameter for plausibility focal loss (class weighting, default: 0.25)')
    parser.add_argument('--plaus_focal_gamma', type=float, default=2.0,
                       help='Gamma parameter for plausibility focal loss (focusing parameter, default: 2.0)')
    parser.add_argument('--plaus_threshold', type=float, default=0.5,
                       help='Threshold for plausible/non-plausible classification (default: 0.5)')
    parser.add_argument('--mask_non_plausible', action='store_true', default=True,
                       help='Mask out non-plausible graphs from node/break/form losses (default: True)')
    parser.add_argument('--no_mask_non_plausible', dest='mask_non_plausible', action='store_false',
                       help='Disable masking of non-plausible graphs')
    parser.add_argument('--plaus_warmup_epochs', type=int, default=10,
                       help='Train only plausibility head for this many initial epochs (default: 10)')
    parser.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu',
                       help='Device to use for training')
    parser.add_argument('--save_dir', type=str, default='checkpoints',
                       help='Directory to save checkpoints')
    parser.add_argument('--random_seed', type=int, default=42,
                       help='Random seed for reproducibility')
    parser.add_argument('--preload', action='store_true',
                       help='Preload all data into memory')
    parser.add_argument('--num_workers', type=int, default=8,
                       help='Number of workers for data loading')
    parser.add_argument('--scheduler_type', type=str, default='cosine',
                       choices=['plateau', 'cosine', 'cosine_warm_restart', 'step'],
                       help='Learning rate scheduler type')
    parser.add_argument('--pos_weight_edge', type=float, default=None,
                       help='Optional positive class weight for break BCE loss')
    parser.add_argument('--save_best_only', action='store_true',
                       help='Save only the best validation checkpoint')
    parser.add_argument('--node_warmup_epochs', type=int, default=20,
                       help='Train only node/reactivity head for this many initial epochs (after plausibility warmup)')
    parser.add_argument('--lr_reset_factor', type=float, default=1,
                       help='Factor to multiply initial LR when resetting scheduler after warmup (0.5 = 50%% of initial LR, 1.0 = full reset, None = no reset)')
    parser.add_argument('--metrics_csv', type=str, default='checkpoints/hierarchical_plaus/training_log.csv',
                       help='Path to CSV file to track all metrics across epochs (train/val/test)')
    parser.add_argument('--early_stop_patience', type=int, default=10,
                       help='Early stopping patience measured in epochs without val loss improvement')
    parser.add_argument('--best_metric', type=str, default='val_loss',
                       choices=['val_loss', 'reactive_pair_f1', 'form_set_f1', 'break_set_f1', 'atom_f1'],
                       help='Metric for selecting best checkpoint. Higher-is-better: reactive_pair_f1, form_set_f1, break_set_f1, atom_f1. Lower-is-better: val_loss.')
    parser.add_argument('--in_node_feats', type=int, default=None,
                       help='Override inferred node feature dimension (defaults to dataset-inferred)')
    parser.add_argument('--in_edge_feats', type=int, default=None,
                       help='Override inferred edge feature dimension (defaults to dataset-inferred)')
    parser.add_argument('--max_samples', type=int, default=None,
                       help='Maximum number of samples to use from each dataset (useful for quick testing/debugging)')
    args = parser.parse_args()

    # Set random seed
    torch.manual_seed(args.random_seed)
    np.random.seed(args.random_seed)
    torch.cuda.manual_seed(args.random_seed)

    # Create datasets
    train_dataset = ReactiveSiteDataset(args.train_folder, random_seed=args.random_seed, preload=args.preload, max_samples=args.max_samples)
    val_dataset = ReactiveSiteDataset(args.val_folder, random_seed=args.random_seed, preload=args.preload, max_samples=args.max_samples)
    test_dataset = ReactiveSiteDataset(args.test_folder, random_seed=args.random_seed, preload=args.preload, max_samples=args.max_samples)
    
    if args.max_samples is not None:
        print(f"Using max_samples={args.max_samples} for quick testing/debugging")

    # Determine input feature sizes: CLI override > dataset inference > hidden_dim fallback
    in_node_feats = args.in_node_feats if args.in_node_feats is not None else None
    in_edge_feats = args.in_edge_feats if args.in_edge_feats is not None else None
    if in_node_feats is None or in_edge_feats is None:
        try:
            # Dataset now returns: (graph, node_labels, edge_labels, forming_pairs, breaking_pairs, plaus_label)
            g0, node_lbl0, edge_lbl0, forming0, breaking0, _plaus0 = train_dataset[0]
            if in_node_feats is None:
                in_node_feats = g0.ndata['feat'].shape[1]
            if in_edge_feats is None:
                in_edge_feats = g0.edata['feat'].shape[1]
        except Exception:
            # Fallback to defaults
            if in_node_feats is None:
                in_node_feats = args.hidden_dim
            if in_edge_feats is None:
                in_edge_feats = args.hidden_dim

    # DataLoaders with optimizations for GPU utilization
    train_loader = DataLoader(
        train_dataset, 
        batch_size=args.batch_size, 
        shuffle=True, 
        num_workers=args.num_workers, 
        collate_fn=reactive_site_collate_fn, 
        pin_memory=True,
        prefetch_factor=2,
        persistent_workers=True if args.num_workers > 0 else False
    )
    val_loader = DataLoader(
        val_dataset, 
        batch_size=args.batch_size, 
        shuffle=False, 
        num_workers=args.num_workers, 
        collate_fn=reactive_site_collate_fn, 
        pin_memory=True,
        prefetch_factor=2,
        persistent_workers=True if args.num_workers > 0 else False
    )
    test_loader = DataLoader(
        test_dataset, 
        batch_size=args.batch_size, 
        shuffle=False, 
        num_workers=args.num_workers, 
        collate_fn=reactive_site_collate_fn, 
        pin_memory=True,
        prefetch_factor=2,
        persistent_workers=True if args.num_workers > 0 else False
    )
    print(f"Loaded {len(train_dataset)} train graphs, {len(val_dataset)} val graphs, {len(test_dataset)} test graphs")
    
    # Model
    model = HierarchicalReactionModel(
        in_node_feats=in_node_feats,
        in_edge_feats=in_edge_feats,
        hidden_dim=args.hidden_dim,
        num_heads=args.num_heads,
        num_layers=args.num_layers,
        dropout=args.dropout,
    ).to(args.device)
    
    # Plausibility head (separate from ReactionModel)
    plausibility_head = PlausibilityHead(
        hidden_dim=args.hidden_dim,
        num_heads=args.num_heads,
        dropout=args.dropout
    ).to(args.device)
    
    print(f"Model created with {in_node_feats} node features and {in_edge_feats} edge features")
    print(f"Plausibility head created with input dim: {2 * args.hidden_dim * args.num_heads}")
    
    # Optimizer and Scheduler - include both model and plausibility head
    all_params = list(model.parameters()) + list(plausibility_head.parameters())
    optimizer = optim.AdamW(all_params, lr=args.learning_rate, weight_decay=args.weight_decay)
    
    if args.scheduler_type == 'cosine':
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.num_epochs, eta_min=0)
    elif args.scheduler_type == 'cosine_warm_restart':
        scheduler = optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer, T_0=10, T_mult=2)
    elif args.scheduler_type == 'step':
        scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=max(args.num_epochs // 3, 1), gamma=0.5)
    elif args.scheduler_type == 'plateau':
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=5)
    else:
        scheduler = None

    os.makedirs(args.save_dir, exist_ok=True)

    # Single CSV for all metrics tracking
    csv_path = args.metrics_csv
    csv_fieldnames = None

    def append_metrics_row(epoch: int, train_metrics: dict = None, val_metrics: dict = None, test_metrics: dict = None):
        nonlocal csv_fieldnames
        if csv_path is None:
            return
        os.makedirs(os.path.dirname(csv_path), exist_ok=True)
        # Establish fieldnames once per run for stability
        if csv_fieldnames is None:
            csv_fieldnames = ['epoch']
            phases = ['train', 'val', 'test']
            # Core losses
            core_losses = ['plaus_loss', 'node_loss', 'break_loss', 'form_loss', 'loss']
            # Diagnostics
            diagnostics = ['break_mean_weight', 'form_mean_weight']
            # Known eval metrics
            plaus_metrics = ['plaus_ap', 'plaus_f1_at_0p5', 'plaus_auc', 'plaus_precision_at_0p5', 'plaus_recall_at_0p5']
            node_metrics = ['node_ap', 'node_ap_plausible_only', 'node_f1_at_0p5', 'node_auc', 'node_precision_at_0p5', 'node_recall_at_0p5']
            break_metrics = ['break_ap', 'break_ap_plausible_only', 'break_f1_at_0p5', 'break_auc', 'break_precision_at_0p5', 'break_recall_at_0p5']
            form_metrics = ['form_ap', 'form_ap_plausible_only', 'form_f1_at_0p5', 'form_auc', 'form_precision_at_0p5', 'form_recall_at_0p5']
            # Protocol metrics (exact evaluator)
            protocol_metrics = [
                'plaus_accuracy', 'plaus_sensitivity', 'plaus_specificity',
                'reactive_pair_precision', 'reactive_pair_recall', 'reactive_pair_f1',  # Union of breaking + forming
                'break_set_precision', 'break_set_recall', 'break_set_f1',
                'form_set_precision', 'form_set_recall', 'form_set_f1',
                'atom_precision', 'atom_recall', 'atom_f1'
            ]
            # lr will be added as a generic metric under each phase (train_lr, val_lr, test_lr)
            optimization_metrics = ['lr']
            known_keys = core_losses + diagnostics + optimization_metrics + plaus_metrics + node_metrics + break_metrics + form_metrics + protocol_metrics
            for p in phases:
                for key in known_keys:
                    csv_fieldnames.append(f'{p}_{key}')
            # Delete existing CSV to start fresh with proper headers
            if os.path.exists(csv_path):
                os.remove(csv_path)
            write_header = True
        else:
            write_header = False
        with open(csv_path, mode='a', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=csv_fieldnames)
            if write_header:
                writer.writeheader()
            row = {'epoch': epoch}
            # Add train metrics if provided
            if train_metrics is not None:
                for key, value in train_metrics.items():
                    row[f'train_{key}'] = value
            # Add val metrics if provided
            if val_metrics is not None:
                for key, value in val_metrics.items():
                    row[f'val_{key}'] = value
            # Add test metrics if provided
            if test_metrics is not None:
                for key, value in test_metrics.items():
                    row[f'test_{key}'] = value
            writer.writerow(row)

    pos_weight_edge = None
    if args.pos_weight_edge is not None:
        pos_weight_edge = torch.tensor(args.pos_weight_edge, dtype=torch.float32, device=args.device)

    def run_epoch(loader, train_mode: bool, include_break: bool, include_form: bool, include_node: bool, is_plaus_warmup: bool):
        if train_mode:
            model.train()
            plausibility_head.train()
        else:
            model.eval()
            plausibility_head.eval()

        total_plaus_loss = 0.0
        total_node_loss = 0.0
        total_break_loss = 0.0
        total_form_loss = 0.0
        total_break_mean_w = 0.0
        total_form_mean_w = 0.0
        total_loss = 0.0
        num_batches = 0

        # Accumulators for eval metrics
        all_plaus_scores: List[torch.Tensor] = []
        all_plaus_labels: List[torch.Tensor] = []
        
        all_node_scores: List[torch.Tensor] = []
        all_node_labels: List[torch.Tensor] = []
        all_node_graph_ns: List[int] = []
        all_node_plausible_mask: List[torch.Tensor] = []  # Track which graphs are plausible for node metrics

        all_edge_scores: List[torch.Tensor] = []
        all_edge_labels: List[torch.Tensor] = []
        all_edge_plausible_mask: List[torch.Tensor] = []  # Track which edges belong to plausible graphs

        all_form_scores: List[torch.Tensor] = []
        all_form_labels: List[torch.Tensor] = []
        all_form_plausible_mask: List[torch.Tensor] = []  # Track which form pairs belong to plausible graphs

        # Exact protocol accumulators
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

        for batched in tqdm(loader, disable=False):
            # Collate returns: (graph, node_labels, edge_labels, forming_pairs, breaking_pairs, plaus_labels)
            graph, node_labels, edge_labels, forming_pairs, breaking_pairs, plaus_labels = batched
            graph = graph.to(args.device)
            node_labels = node_labels.to(args.device).float()
            edge_labels = edge_labels.to(args.device).float()
            forming_pairs = forming_pairs.to(args.device)
            breaking_pairs = breaking_pairs.to(args.device)
            plaus_labels = plaus_labels.to(args.device).float()  # [batch_size]

            if train_mode:
                optimizer.zero_grad(set_to_none=True)

            # Forward pass through ReactionModel
            node_logits, edge_embeds, node_embeds = model(graph)
            
            # Get batch info for graph-level aggregation
            batch_num_nodes = graph.batch_num_nodes().tolist()
            batch_num_edges = graph.batch_num_edges().tolist()
            
            # Forward pass through plausibility head
            plaus_logits = plausibility_head(node_embeds, edge_embeds, batch_num_nodes, batch_num_edges)  # [batch_size]
            
            # Plausibility loss
            if args.use_focal_loss_plaus:
                plaus_loss = focal_loss_with_logits(
                    plaus_logits,
                    plaus_labels,
                    alpha=args.plaus_focal_alpha,
                    gamma=args.plaus_focal_gamma,
                    reduction='mean'
                )
            else:
                plaus_loss = F.binary_cross_entropy_with_logits(plaus_logits, plaus_labels)
            
            # Collect plausibility metrics
            all_plaus_scores.append(plaus_logits.detach().cpu())
            all_plaus_labels.append(plaus_labels.detach().cpu())
            
            # Determine which graphs are plausible (for masking)
            plaus_probs = torch.sigmoid(plaus_logits)  # [batch_size]
            plaus_mask = plaus_probs >= args.plaus_threshold  # [batch_size] boolean

            # Applicability confusion matrix at configured threshold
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
                if plaus_mask[i] or not args.mask_non_plausible:
                    # This graph is plausible (or masking disabled), include all nodes/edges
                    node_plaus_mask[node_offset:node_offset + n_nodes] = True
                    edge_plaus_mask[edge_offset:edge_offset + n_edges] = True
                node_offset += n_nodes
                edge_offset += n_edges
            
            # Node/reactivity loss (only on plausible graphs if masking enabled)
            if include_node and not is_plaus_warmup:
                if args.mask_non_plausible:
                    # Only compute loss on nodes from plausible graphs
                    if node_plaus_mask.any():
                        if args.use_focal_loss_node:
                            node_loss_vec = focal_loss_with_logits(
                                node_logits[node_plaus_mask],
                                node_labels[node_plaus_mask],
                                alpha=args.node_focal_alpha,
                                gamma=args.node_focal_gamma,
                                reduction='none'
                            )
                            node_loss = node_loss_vec.mean()
                        else:
                            node_loss = F.binary_cross_entropy_with_logits(
                                node_logits[node_plaus_mask],
                                node_labels[node_plaus_mask]
                            )
                    else:
                        # No plausible graphs in this batch
                        node_loss = torch.tensor(0.0, device=args.device)
                else:
                    # No masking: compute on all nodes
                    if args.use_focal_loss_node:
                        node_loss = focal_loss_with_logits(
                            node_logits,
                            node_labels,
                            alpha=args.node_focal_alpha,
                            gamma=args.node_focal_gamma,
                            reduction='mean'
                        )
                    else:
                        node_loss = F.binary_cross_entropy_with_logits(node_logits, node_labels)
                
                # Collect node metrics (always collect all, will filter later for plausible-only metrics)
                all_node_scores.append(node_logits.detach().cpu())
                all_node_labels.append(node_labels.detach().cpu())
                all_node_graph_ns.extend(batch_num_nodes)
                # Store plausibility mask per graph for filtering metrics
                plaus_mask_expanded = []
                node_offset = 0
                for i, n_nodes in enumerate(batch_num_nodes):
                    plaus_mask_expanded.append(plaus_mask[i].item())
                    node_offset += n_nodes
                all_node_plausible_mask.append(torch.tensor(plaus_mask_expanded, dtype=torch.bool))
            else:
                node_loss = torch.tensor(0.0, device=args.device)
            
            ### Break loss #########################################################################
            if include_break and not is_plaus_warmup:
                break_logits = model.compute_break_logits(graph, node_embeds, edge_embeds)
                y_break = edge_labels
                
                # Compute per-edge soft weights
                u_idx, v_idx = graph.edges()
                w_break = torch.ones(u_idx.size(0), device=args.device, dtype=torch.float32)
                w_break[y_break == 1.0] = args.edge_weight
                
                # Apply plausibility masking if enabled
                if args.mask_non_plausible:
                    w_break = w_break * edge_plaus_mask.float()
                    if w_break.sum() > 0:
                        if args.use_focal_loss_break:
                            focal_vec = focal_loss_with_logits(
                                break_logits,
                                y_break,
                                alpha=args.break_focal_alpha,
                                gamma=args.break_focal_gamma,
                                reduction='none'
                            )
                            break_loss = (w_break * focal_vec).sum() / w_break.sum()
                        else:
                            if pos_weight_edge is not None:
                                bce_vec = F.binary_cross_entropy_with_logits(break_logits, y_break, pos_weight=pos_weight_edge, reduction='none')
                            else:
                                bce_vec = F.binary_cross_entropy_with_logits(break_logits, y_break, reduction='none')
                            break_loss = (w_break * bce_vec).sum() / w_break.sum()
                    else:
                        break_loss = torch.tensor(0.0, device=args.device)
                else:
                    # No masking
                    if args.use_focal_loss_break:
                        focal_vec = focal_loss_with_logits(
                            break_logits,
                            y_break,
                            alpha=args.break_focal_alpha,
                            gamma=args.break_focal_gamma,
                            reduction='none'
                        )
                        break_loss = (w_break * focal_vec).sum() / w_break.sum()
                    else:
                        if pos_weight_edge is not None:
                            bce_vec = F.binary_cross_entropy_with_logits(break_logits, y_break, pos_weight=pos_weight_edge, reduction='none')
                        else:
                            bce_vec = F.binary_cross_entropy_with_logits(break_logits, y_break, reduction='none')
                        break_loss = (w_break * bce_vec).sum() / w_break.sum()
                
                total_break_mean_w += float(w_break.mean().item())
                
                # Collect break metrics
                all_edge_scores.append(break_logits.detach().cpu())
                all_edge_labels.append(y_break.detach().cpu())
                # Store edge plausibility mask (which edges belong to plausible graphs)
                all_edge_plausible_mask.append(edge_plaus_mask.detach().cpu())
            else:
                break_loss = torch.tensor(0.0, device=args.device)

            ### Form loss #########################################################################
            if include_form and not is_plaus_warmup and len(forming_pairs) > 0:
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
                    # Check if pairs belong to this graph and if graph is plausible
                    pair_in_graph = (all_pairs[:, 0] >= graph_start) & (all_pairs[:, 0] < graph_end)
                    if plaus_mask[i] or not args.mask_non_plausible:
                        form_plaus_mask[pair_in_graph] = True
                    node_offset += n_nodes
                
                p_nodes = torch.sigmoid(node_logits)
                u_form_idx = all_pairs[:, 0]
                v_form_idx = all_pairs[:, 1]
                w_form = (p_nodes[u_form_idx] * p_nodes[v_form_idx]).clamp(min=1e-6)
                w_form[y_form == 1.0] *= args.edge_weight
                
                # Apply plausibility masking if enabled
                if args.mask_non_plausible:
                    w_form = w_form * form_plaus_mask.float()
                    if w_form.sum() > 0:
                        if args.use_focal_loss:
                            focal_vec = focal_loss_with_logits(
                                form_logits, 
                                y_form, 
                                alpha=args.focal_alpha, 
                                gamma=args.focal_gamma, 
                                reduction='none'
                            )
                            form_loss = (w_form * focal_vec).sum() / w_form.sum()
                        else:
                            bce_vec = F.binary_cross_entropy_with_logits(form_logits, y_form, reduction='none')
                            form_loss = (w_form * bce_vec).sum() / w_form.sum()
                    else:
                        form_loss = torch.tensor(0.0, device=args.device)
                else:
                    # No masking
                    if args.use_focal_loss:
                        focal_vec = focal_loss_with_logits(
                            form_logits, 
                            y_form, 
                            alpha=args.focal_alpha, 
                            gamma=args.focal_gamma, 
                            reduction='none'
                        )
                        form_loss = (w_form * focal_vec).sum() / w_form.sum()
                    else:
                        bce_vec = F.binary_cross_entropy_with_logits(form_logits, y_form, reduction='none')
                        form_loss = (w_form * bce_vec).sum() / w_form.sum()
                
                total_form_mean_w += float(w_form.mean().item())
                
                # Collect form metrics
                all_form_scores.append(form_logits.detach().cpu())
                all_form_labels.append(y_form.detach().cpu())
                all_form_plausible_mask.append(form_plaus_mask.detach().cpu())
            else:
                form_loss = torch.tensor(0.0, device=args.device)

            # Exact protocol set-based metrics are evaluated on gold-plausible graphs.
            if (not train_mode) and (not is_plaus_warmup) and include_node and include_break and include_form:
                node_probs = torch.sigmoid(node_logits)
                break_probs = torch.sigmoid(break_logits)
                edges_u, edges_v = graph.edges()

                node_offset = 0
                edge_offset = 0
                for i, (n_nodes, n_edges) in enumerate(zip(batch_num_nodes, batch_num_edges)):
                    graph_start = node_offset
                    graph_end = node_offset + n_nodes

                    # Protocol items 2/3/4 are defined only on gold-plausible examples.
                    is_gold_plausible = bool(plaus_labels[i].item() >= 0.5)
                    if not is_gold_plausible:
                        node_offset += n_nodes
                        edge_offset += n_edges
                        continue

                    # Gold forming pairs for this graph.
                    if forming_pairs.numel() > 0:
                        in_graph_form = (forming_pairs[:, 0] >= graph_start) & (forming_pairs[:, 0] < graph_end)
                        gold_form_pairs = forming_pairs[in_graph_form]
                    else:
                        gold_form_pairs = torch.empty((0, 2), dtype=torch.long, device=args.device)
                    gold_form_set = tensor_pairs_to_local_canonical_set(gold_form_pairs, graph_start)

                    # Gold breaking pairs from edge labels.
                    graph_u = edges_u[edge_offset:edge_offset + n_edges]
                    graph_v = edges_v[edge_offset:edge_offset + n_edges]
                    graph_edge_labels = edge_labels[edge_offset:edge_offset + n_edges]
                    gold_break_mask = graph_edge_labels >= 0.5
                    if gold_break_mask.any():
                        gold_break_pairs = torch.stack([graph_u[gold_break_mask], graph_v[gold_break_mask]], dim=1)
                    else:
                        gold_break_pairs = torch.empty((0, 2), dtype=torch.long, device=args.device)
                    gold_break_set = tensor_pairs_to_local_canonical_set(gold_break_pairs, graph_start)

                    # Predicted breaking pairs (thresholded existing-edge logits).
                    graph_break_probs = break_probs[edge_offset:edge_offset + n_edges]
                    pred_break_mask = graph_break_probs >= 0.5
                    if pred_break_mask.any():
                        pred_break_pairs = torch.stack([graph_u[pred_break_mask], graph_v[pred_break_mask]], dim=1)
                    else:
                        pred_break_pairs = torch.empty((0, 2), dtype=torch.long, device=args.device)
                    pred_break_set = tensor_pairs_to_local_canonical_set(pred_break_pairs, graph_start)

                    # Predicted forming pairs from reactive-node-derived candidate pairs.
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

                    # Combined reactive pairs: union of ALL bond changes (breaking + forming).
                    # This represents the complete set of pairs that undergo any change in the reaction.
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

            # Total loss computation
            if is_plaus_warmup:
                # Warmup phase: only plausibility loss
                loss = args.plaus_loss_weight * plaus_loss
            else:
                # Full training: all losses
                effective_break_w = args.break_loss_weight if include_break else 0.0
                effective_form_w = args.form_loss_weight if include_form else 0.0
                effective_node_w = args.node_loss_weight if include_node else 0.0
                loss = (
                    args.plaus_loss_weight * plaus_loss +
                    effective_node_w * node_loss +
                    effective_break_w * break_loss +
                    effective_form_w * form_loss
                )

            if train_mode:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(all_params, max_norm=5.0)
                optimizer.step()

            total_plaus_loss += plaus_loss.item()
            total_node_loss += node_loss.item() if torch.is_tensor(node_loss) else float(node_loss)
            total_break_loss += break_loss.item() if torch.is_tensor(break_loss) else float(break_loss)
            total_form_loss += form_loss.item() if torch.is_tensor(form_loss) else float(form_loss)
            total_loss += loss.item()
            num_batches += 1

        # Learning rate
        current_lr = None
        if len(optimizer.param_groups) > 0 and 'lr' in optimizer.param_groups[0]:
            current_lr = float(optimizer.param_groups[0]['lr'])

        metrics = {
            'loss': total_loss / max(num_batches, 1),
            'plaus_loss': total_plaus_loss / max(num_batches, 1),
            'node_loss': total_node_loss / max(num_batches, 1) if not is_plaus_warmup else None,
            'break_loss': total_break_loss / max(num_batches, 1) if not is_plaus_warmup else None,
            'form_loss': total_form_loss / max(num_batches, 1) if not is_plaus_warmup else None,
            'break_mean_weight': (total_break_mean_w / max(num_batches, 1)) if (include_break and not is_plaus_warmup and num_batches > 0) else None,
            'form_mean_weight': (total_form_mean_w / max(num_batches, 1)) if (include_form and not is_plaus_warmup and num_batches > 0) else None,
            'lr': current_lr,
        }
        
        ############# Evaluation metrics #########################################################
        # Plausibility metrics
        if len(all_plaus_scores) > 0 and average_precision_score is not None:
            plaus_logits = torch.cat(all_plaus_scores)
            plaus_truth = torch.cat(all_plaus_labels).numpy()
            plaus_probs = torch.sigmoid(plaus_logits).numpy()
            
            plaus_ap = float(average_precision_score(plaus_truth, plaus_probs))
            f1_at_0p5 = None
            auc = None
            precision_at_0p5 = None
            recall_at_0p5 = None
            
            if f1_score is not None:
                pred_fixed = (plaus_probs >= 0.5).astype(np.int32)
                f1_at_0p5 = float(f1_score(plaus_truth, pred_fixed))
                tp = ((pred_fixed == 1) & (plaus_truth == 1)).sum()
                fp = ((pred_fixed == 1) & (plaus_truth == 0)).sum()
                fn = ((pred_fixed == 0) & (plaus_truth == 1)).sum()
                precision_at_0p5 = tp / (tp + fp) if (tp + fp) > 0 else 0.0
                recall_at_0p5 = tp / (tp + fn) if (tp + fn) > 0 else 0.0
            
            if roc_auc_score is not None:
                try:
                    auc = float(roc_auc_score(plaus_truth, plaus_probs))
                except Exception:
                    auc = None
            
            out = {'plaus_ap': plaus_ap}
            if f1_at_0p5 is not None:
                out['plaus_f1_at_0p5'] = f1_at_0p5
            if auc is not None:
                out['plaus_auc'] = auc
            if precision_at_0p5 is not None:
                out['plaus_precision_at_0p5'] = precision_at_0p5
            if recall_at_0p5 is not None:
                out['plaus_recall_at_0p5'] = recall_at_0p5
            metrics.update(out)

        # Exact protocol item 1: applicability classification
        total_plaus = plaus_tp + plaus_tn + plaus_fp + plaus_fn
        if total_plaus > 0:
            metrics['plaus_accuracy'] = (plaus_tp + plaus_tn) / total_plaus
            metrics['plaus_sensitivity'] = plaus_tp / (plaus_tp + plaus_fn) if (plaus_tp + plaus_fn) > 0 else 0.0
            metrics['plaus_specificity'] = plaus_tn / (plaus_tn + plaus_fp) if (plaus_tn + plaus_fp) > 0 else 0.0

        # Node metrics (only if not in warmup)
        if not is_plaus_warmup and len(all_node_scores) > 0 and average_precision_score is not None:
            node_logits = torch.cat(all_node_scores)
            node_truth = torch.cat(all_node_labels).numpy()
            node_probs = torch.sigmoid(node_logits).numpy()
            
            # All nodes metrics
            ap_all = float(average_precision_score(node_truth, node_probs))
            
            # Plausible-only metrics
            plaus_mask_all = torch.cat(all_node_plausible_mask)  # [num_graphs] boolean
            node_graph_ns_all = torch.tensor(all_node_graph_ns)  # [num_graphs]
            
            # Expand plaus_mask to per-node level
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
            else:
                ap_plausible_only = None
            
            f1_at_0p5 = None
            auc = None
            precision_at_0p5 = None
            recall_at_0p5 = None
            
            if f1_score is not None:
                pred_fixed = (node_probs >= 0.5).astype(np.int32)
                f1_at_0p5 = float(f1_score(node_truth, pred_fixed))
                tp = ((pred_fixed == 1) & (node_truth == 1)).sum()
                fp = ((pred_fixed == 1) & (node_truth == 0)).sum()
                fn = ((pred_fixed == 0) & (node_truth == 1)).sum()
                precision_at_0p5 = tp / (tp + fp) if (tp + fp) > 0 else 0.0
                recall_at_0p5 = tp / (tp + fn) if (tp + fn) > 0 else 0.0
            
            if roc_auc_score is not None:
                try:
                    auc = float(roc_auc_score(node_truth, node_probs))
                except Exception:
                    auc = None
            
            out = {
                'node_ap': ap_all,
                'node_ap_plausible_only': ap_plausible_only,
            }
            if f1_at_0p5 is not None:
                out['node_f1_at_0p5'] = f1_at_0p5
            if auc is not None:
                out['node_auc'] = auc
            if precision_at_0p5 is not None:
                out['node_precision_at_0p5'] = precision_at_0p5
            if recall_at_0p5 is not None:
                out['node_recall_at_0p5'] = recall_at_0p5
            metrics.update(out)

        # Break metrics (only if not in warmup)
        if not is_plaus_warmup and len(all_edge_scores) > 0 and average_precision_score is not None:
            break_logits = torch.cat(all_edge_scores)
            edge_truth = torch.cat(all_edge_labels).numpy()
            edge_probs = torch.sigmoid(break_logits).numpy()
            
            # All edges metrics
            edge_ap_all = float(average_precision_score(edge_truth, edge_probs))
            
            # Plausible-only metrics
            edge_plaus_mask_all = torch.cat(all_edge_plausible_mask).numpy()
            if edge_plaus_mask_all.any():
                edge_ap_plausible_only = float(average_precision_score(
                    edge_truth[edge_plaus_mask_all],
                    edge_probs[edge_plaus_mask_all]
                ))
            else:
                edge_ap_plausible_only = None
            
            f1_at_0p5 = None
            auc = None
            precision_at_0p5 = None
            recall_at_0p5 = None
            
            if f1_score is not None:
                pred_fixed = (edge_probs >= 0.5).astype(np.int32)
                f1_at_0p5 = float(f1_score(edge_truth, pred_fixed))
                tp = ((pred_fixed == 1) & (edge_truth == 1)).sum()
                fp = ((pred_fixed == 1) & (edge_truth == 0)).sum()
                fn = ((pred_fixed == 0) & (edge_truth == 1)).sum()
                precision_at_0p5 = tp / (tp + fp) if (tp + fp) > 0 else 0.0
                recall_at_0p5 = tp / (tp + fn) if (tp + fn) > 0 else 0.0
            
            if roc_auc_score is not None:
                try:
                    auc = float(roc_auc_score(edge_truth, edge_probs))
                except Exception:
                    auc = None
            
            out = {
                'break_ap': edge_ap_all,
                'break_ap_plausible_only': edge_ap_plausible_only,
            }
            if f1_at_0p5 is not None:
                out['break_f1_at_0p5'] = f1_at_0p5
            if auc is not None:
                out['break_auc'] = auc
            if precision_at_0p5 is not None:
                out['break_precision_at_0p5'] = precision_at_0p5
            if recall_at_0p5 is not None:
                out['break_recall_at_0p5'] = recall_at_0p5
            metrics.update(out)

        # Form metrics (only if not in warmup)
        if not is_plaus_warmup and len(all_form_scores) > 0 and average_precision_score is not None:
            form_logits = torch.cat(all_form_scores)
            form_truth = torch.cat(all_form_labels).numpy()
            form_probs = torch.sigmoid(form_logits).numpy()
            
            # All form pairs metrics
            form_ap_all = float(average_precision_score(form_truth, form_probs))
            
            # Plausible-only metrics
            form_plaus_mask_all = torch.cat(all_form_plausible_mask).numpy()
            if form_plaus_mask_all.any():
                form_ap_plausible_only = float(average_precision_score(
                    form_truth[form_plaus_mask_all],
                    form_probs[form_plaus_mask_all]
                ))
            else:
                form_ap_plausible_only = None
            
            f1_at_0p5 = None
            auc = None
            precision_at_0p5 = None
            recall_at_0p5 = None
            
            if f1_score is not None:
                pred_fixed = (form_probs >= 0.5).astype(np.int32)
                f1_at_0p5 = float(f1_score(form_truth, pred_fixed))
                tp = ((pred_fixed == 1) & (form_truth == 1)).sum()
                fp = ((pred_fixed == 1) & (form_truth == 0)).sum()
                fn = ((pred_fixed == 0) & (form_truth == 1)).sum()
                precision_at_0p5 = tp / (tp + fp) if (tp + fp) > 0 else 0.0
                recall_at_0p5 = tp / (tp + fn) if (tp + fn) > 0 else 0.0
            
            if roc_auc_score is not None:
                try:
                    auc = float(roc_auc_score(form_truth, form_probs))
                except Exception:
                    auc = None
            
            out = {
                'form_ap': form_ap_all,
                'form_ap_plausible_only': form_ap_plausible_only,
            }
            if f1_at_0p5 is not None:
                out['form_f1_at_0p5'] = f1_at_0p5
            if auc is not None:
                out['form_auc'] = auc
            if precision_at_0p5 is not None:
                out['form_precision_at_0p5'] = precision_at_0p5
            if recall_at_0p5 is not None:
                out['form_recall_at_0p5'] = recall_at_0p5
            metrics.update(out)

        # Exact protocol items 2/3/4: set-based localization metrics on gold-plausible examples
        if len(gold_reactive_pair_sets) > 0:
            # Reactive pairs = union of breaking + forming pairs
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

    _HIGHER_IS_BETTER = {'reactive_pair_f1', 'form_set_f1', 'break_set_f1', 'atom_f1'}
    best_val = float('-inf') if args.best_metric in _HIGHER_IS_BETTER else float('inf')
    full_phase_started = False
    epochs_without_improve = 0
    best_path = os.path.join(args.save_dir, 'best.pth')
    last_path = os.path.join(args.save_dir, 'last.pth')
    scheduler_reset_done = False
    
    for epoch in range(1, args.num_epochs + 1):
        # Determine training phase
        is_plaus_warmup = epoch <= args.plaus_warmup_epochs
        if is_plaus_warmup:
            include_node = False
            include_break = False
            include_form = False
            phase = 'warmup-plausibility'
        else:
            # After plausibility warmup, check node warmup
            include_node = True
            include_break = epoch > (args.plaus_warmup_epochs + args.node_warmup_epochs)
            include_form = epoch > (args.plaus_warmup_epochs + args.node_warmup_epochs)
            phase = 'warmup-node' if not include_break and not include_form else 'full'

        # Reset scheduler when break/form losses are first included
        if (include_break or include_form) and not scheduler_reset_done and scheduler is not None and args.lr_reset_factor is not None:
            reset_lr = args.learning_rate * args.lr_reset_factor
            for param_group in optimizer.param_groups:
                param_group['lr'] = reset_lr
            
            remaining_epochs = args.num_epochs - (args.plaus_warmup_epochs + args.node_warmup_epochs)
            if args.scheduler_type == 'cosine':
                scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=remaining_epochs, eta_min=0)
            elif args.scheduler_type == 'cosine_warm_restart':
                scheduler = optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer, T_0=10, T_mult=2)
            elif args.scheduler_type == 'step':
                scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=max(remaining_epochs // 3, 1), gamma=0.5)
            scheduler_reset_done = True
            print(f"Learning rate scheduler reset at epoch {epoch} (LR: {reset_lr:.2e}, remaining epochs: {remaining_epochs})")

        train_metrics = run_epoch(train_loader, train_mode=True, include_break=include_break, include_form=include_form, include_node=include_node, is_plaus_warmup=is_plaus_warmup)
        val_metrics = run_epoch(val_loader, train_mode=False, include_break=include_break, include_form=include_form, include_node=include_node, is_plaus_warmup=is_plaus_warmup)
        test_metrics_epoch = run_epoch(test_loader, train_mode=False, include_break=include_break, include_form=include_form, include_node=include_node, is_plaus_warmup=is_plaus_warmup)
        
        # Save latest checkpoint
        ckpt = {
            'epoch': epoch,
            'model_state': model.state_dict(),
            'plausibility_head_state': plausibility_head.state_dict(),
            'optimizer_state': optimizer.state_dict(),
            'scheduler_state': scheduler.state_dict() if scheduler is not None else None,
            'train': train_metrics,
            'val': val_metrics,
            'config': vars(args),
        }
        torch.save(ckpt, last_path)

        # Append metrics to CSV
        append_metrics_row(epoch, train_metrics, val_metrics, test_metrics_epoch)

        # Step scheduler
        if include_break and include_form:
            if isinstance(scheduler, optim.lr_scheduler.ReduceLROnPlateau):
                scheduler.step(val_metrics['loss'])
            elif scheduler is not None:
                scheduler.step()

        # Update best checkpoint
        # Reset best_val when full phase starts so warmup val_loss doesn't pollute metric comparison
        if include_break and include_form and not full_phase_started:
            full_phase_started = True
            best_val = float('-inf') if args.best_metric in _HIGHER_IS_BETTER else float('inf')

        if include_break and include_form and args.best_metric in _HIGHER_IS_BETTER:
            current_metric = val_metrics.get(args.best_metric, 0.0)
            is_better = current_metric > best_val
        else:
            current_metric = val_metrics['loss']
            is_better = current_metric < best_val

        if is_better:
            best_val = current_metric
            torch.save(ckpt, best_path)
            epochs_without_improve = 0
        else:
            if include_break and include_form:
                epochs_without_improve += 1
            else:
                epochs_without_improve = 0

        # Early stopping check
        if include_break and include_form and args.early_stop_patience is not None and epochs_without_improve >= args.early_stop_patience and epoch >= 50:
            print(f"Early stopping triggered after {epochs_without_improve} epochs without improvement post-warmup (patience={args.early_stop_patience}).")
            break

        print(f"Epoch {epoch:03d} [{phase}] | train: {train_metrics} | val: {val_metrics} | test: {test_metrics_epoch}")

    # Final test evaluation using best checkpoint
    if os.path.exists(best_path):
        state = torch.load(best_path, map_location=args.device)
        model.load_state_dict(state['model_state'])
        plausibility_head.load_state_dict(state['plausibility_head_state'])
    test_metrics = run_epoch(test_loader, train_mode=False, include_break=True, include_form=True, include_node=True, is_plaus_warmup=False)
    print(f"Test metrics (best checkpoint): {test_metrics}")

if __name__ == "__main__":
    main()
