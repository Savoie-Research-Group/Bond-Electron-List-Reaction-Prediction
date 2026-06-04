import torch
import torch.nn as nn
import torch.nn.functional as F
import sys
import numpy as np
import dgl
from typing import Dict, List, Optional, Set, Tuple

sys.path.append('/groups/bsavoie2/bpiguave/EGAT_LINK_PREDICTION')
from src.models.egat_model import EGAT_BACKBONE
from src.data.featurizer import MoleculeFeaturizer


class ResidualMLP(nn.Module):
    """MLP with residual connections between hidden layers."""

    def __init__(self, input_dim, hidden_dim, output_dim, num_layers=3, dropout=0.1, use_batchnorm=False):
        super(ResidualMLP, self).__init__()
        self.num_layers = num_layers
        self.use_batchnorm = use_batchnorm

        self.layers = nn.ModuleList()
        self.bn_layers = nn.ModuleList() if use_batchnorm else None
        self.dropouts = nn.ModuleList()

        self.layers.append(nn.Linear(input_dim, hidden_dim, bias=True))
        if use_batchnorm:
            self.bn_layers.append(nn.BatchNorm1d(hidden_dim))
        self.dropouts.append(nn.Dropout(dropout))

        for _ in range(num_layers - 1):
            self.layers.append(nn.Linear(hidden_dim, hidden_dim, bias=True))
            if use_batchnorm:
                self.bn_layers.append(nn.BatchNorm1d(hidden_dim))
            self.dropouts.append(nn.Dropout(dropout))

        self.output_layer = nn.Linear(hidden_dim, output_dim, bias=True)

    def forward(self, x):
        batch_size = x.size(0)
        skip_bn = self.use_batchnorm and batch_size == 1

        x = self.layers[0](x)
        if self.use_batchnorm and not skip_bn:
            x = self.bn_layers[0](x)
        x = F.gelu(x)
        x = self.dropouts[0](x)

        for i in range(1, self.num_layers):
            residual = x
            x = self.layers[i](x)
            if self.use_batchnorm:
                x = self.bn_layers[i](x)
            x = F.gelu(x)
            x = self.dropouts[i](x)
            x = x + residual

        x = self.output_layer(x)
        return x


def bucketed_distance_matrix(
    g_i: dgl.DGLGraph, max_bucket: int = 4, device: Optional[torch.device] = None
) -> torch.Tensor:
    """[N,N] long graph-distance buckets: 0=self, 1=bond, ..., max_bucket=disconnected/far."""
    n = g_i.num_nodes()
    dev = device if device is not None else g_i.device
    if n == 0:
        return torch.zeros(0, 0, dtype=torch.long, device=dev)
    eu, ev = g_i.edges()
    A = torch.zeros(n, n, dtype=torch.bool, device=dev)
    if eu.numel() > 0:
        A[eu, ev] = True
        A[ev, eu] = True
    A.fill_diagonal_(False)
    dist = torch.full((n, n), max_bucket, dtype=torch.long, device=dev)
    dist.fill_diagonal_(0)
    reach = torch.eye(n, dtype=torch.bool, device=dev)
    frontier = reach.clone()
    Af = A.float()
    for k in range(1, max_bucket):
        next_f = (frontier.float() @ Af) > 0
        new_f = next_f & ~reach
        if not new_f.any():
            break
        dist[new_f] = k
        reach = reach | new_f
        frontier = new_f
    return dist


class UnifiedEdgeHead(nn.Module):
    """
    Pairwise head for Δ-adjacency: 3-class logits per (i, j).
    Features: [h_i, h_j, |h_i - h_j|, h_i ⊙ h_j, chem_ij, dist_emb_ij].
    chem = [EN_diff, coordination_diff, metal_flag]. Logits symmetrized over (i,j) swap.
    """

    def __init__(
        self,
        node_embed_dim: int,
        mlp_hidden: int = 128,
        num_mlp_layers: int = 4,
        dropout: float = 0.1,
        use_batchnorm: bool = False,
        dist_emb_dim: int = 8,
        dist_max_bucket: int = 4,
    ):
        super().__init__()
        self.dist_max_bucket = dist_max_bucket
        self.dist_emb = nn.Embedding(dist_max_bucket + 1, dist_emb_dim)
        in_dim = node_embed_dim * 4 + 3 + dist_emb_dim
        self.mlp = ResidualMLP(
            input_dim=in_dim,
            hidden_dim=mlp_hidden,
            output_dim=3,
            num_layers=num_mlp_layers,
            dropout=dropout,
            use_batchnorm=use_batchnorm,
        )

    def forward(
        self,
        node_embeds: torch.Tensor,
        chem_features_nnm: torch.Tensor,
        dist_buckets_nn: torch.Tensor,
    ) -> torch.Tensor:
        """
        node_embeds: [N, H]; chem: [N, N, 3]; dist_buckets: [N, N] long.
        Returns logits [N, N, 3] symmetric in (i, j).
        """
        n = node_embeds.size(0)
        hi = node_embeds.unsqueeze(1).expand(n, n, -1)
        hj = node_embeds.unsqueeze(0).expand(n, n, -1)
        diff = (hi - hj).abs()
        prod = hi * hj
        d_emb = self.dist_emb(dist_buckets_nn)
        pair = torch.cat([hi, hj, diff, prod, chem_features_nnm, d_emb], dim=-1)
        flat = pair.reshape(n * n, -1)
        out = self.mlp(flat).view(n, n, 3)
        out = 0.5 * (out + out.transpose(0, 1))
        return out


def symmetrize_pair_logits(logits: torch.Tensor) -> torch.Tensor:
    """Symmetrize [N, N, C] pairwise logits (e.g. before loss if recomputed outside the head)."""
    return 0.5 * (logits + logits.transpose(0, 1))


def build_delta_adjacency_target(
    g_i: dgl.DGLGraph,
    edge_labels_slice: torch.Tensor,
    forming_pairs_global: torch.Tensor,
    node_offset: int,
    device: torch.device,
) -> torch.Tensor:
    """Dense [N, N] long targets: 0 = no change, 1 = break, 2 = form (undirected, symmetric)."""
    n = g_i.num_nodes()
    target = torch.zeros(n, n, dtype=torch.long, device=device)
    eu, ev = g_i.edges()
    for e in range(edge_labels_slice.size(0)):
        if edge_labels_slice[e] >= 0.5:
            u = int(eu[e].item())
            v = int(ev[e].item())
            target[u, v] = 1
            target[v, u] = 1
    if forming_pairs_global.numel() > 0:
        lo = node_offset
        hi = node_offset + n
        mask = (forming_pairs_global[:, 0] >= lo) & (forming_pairs_global[:, 0] < hi)
        sub = forming_pairs_global[mask]
        for p in sub:
            u = int(p[0].item()) - node_offset
            v = int(p[1].item()) - node_offset
            target[u, v] = 2
            target[v, u] = 2
    return target


def upper_triu_indices_form_eval(
    n: int,
    node_labels_graph: torch.Tensor,
    device: torch.device,
    full_graph: bool,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Upper-triangle indices (i, j), i < j, used for **forming** AP / bucketed labels in eval.

    Agnostic graphs include `node_labels` marking a reactive candidate pool; new bonds should
    be scored only among pairs of reactive atoms, not the full N(N-1)/2 simplex.

    If ``full_graph`` is False, keep only pairs where both endpoints have label >= 0.5. If that
    removes every pair (degenerate labels), fall back to the full upper triangle so metrics
    remain defined.
    """
    ii, jj = torch.triu_indices(n, n, offset=1, device=device)
    if full_graph or n < 2:
        return ii, jj
    if node_labels_graph.numel() != n:
        return ii, jj
    nl = node_labels_graph.float().view(-1)
    mask = (nl[ii] >= 0.5) & (nl[jj] >= 0.5)
    ii_f, jj_f = ii[mask], jj[mask]
    if ii_f.numel() < 1:
        return ii, jj
    return ii_f, jj_f


def unified_delta_cross_entropy_loss(
    pair_logits_list,
    target_list,
    class_weight: torch.Tensor,
) -> torch.Tensor:
    """Mean CE over strict upper triangle (i < j) per graph."""
    if not pair_logits_list:
        return torch.tensor(0.0, device=class_weight.device)
    total = 0.0
    count = 0
    for logits, target in zip(pair_logits_list, target_list):
        n = logits.size(0)
        if n < 2:
            continue
        ii, jj = torch.triu_indices(n, n, offset=1, device=logits.device)
        total = total + F.cross_entropy(
            logits[ii, jj],
            target[ii, jj],
            weight=class_weight,
        )
        count += 1
    if count == 0:
        return torch.tensor(0.0, device=class_weight.device)
    return total / count


def _undirected_edge_max_labels(
    g_i: dgl.DGLGraph, edge_labels_slice: torch.Tensor
) -> Dict[Tuple[int, int], float]:
    """Canonical (a, b) with a < b -> max break label across directed parallel edges."""
    eu, ev = g_i.edges()
    out: Dict[Tuple[int, int], float] = {}
    n_e = int(eu.size(0))
    for e in range(n_e):
        u, v = int(eu[e].item()), int(ev[e].item())
        if u == v:
            continue
        a, b = (u, v) if u < v else (v, u)
        lab = float(edge_labels_slice[e].item())
        out[(a, b)] = max(out.get((a, b), 0.0), lab)
    return out


def _local_form_set_canonical(
    forming_pairs_global: torch.Tensor, node_offset: int, n: int
) -> Set[Tuple[int, int]]:
    s: Set[Tuple[int, int]] = set()
    if forming_pairs_global.numel() == 0:
        return s
    lo, hi = node_offset, node_offset + n
    m = (forming_pairs_global[:, 0] >= lo) & (forming_pairs_global[:, 0] < hi)
    sub = forming_pairs_global[m]
    for r in range(sub.size(0)):
        u = int(sub[r, 0].item()) - node_offset
        v = int(sub[r, 1].item()) - node_offset
        if u == v:
            continue
        a, b = (u, v) if u < v else (v, u)
        s.add((a, b))
    return s


def _sample_nonedge_class0(
    n: int,
    n_nonedge: int,
    edge_set: Set[Tuple[int, int]],
    form_set: Set[Tuple[int, int]],
    rng: np.random.Generator,
    reactive_atoms: Optional[Set[int]] = None,
) -> List[Tuple[int, int]]:
    """Sample distinct pairs (a,b) with a<b, not a graph bond, not a forming target.

    If ``reactive_atoms`` is given and has >=2 members, sample only from that pool — keeps
    train negative distribution aligned with reactive-pool eval (no easy non-reactive negs).
    """
    out: List[Tuple[int, int]] = []
    if n < 2 or n_nonedge <= 0:
        return out
    used: Set[Tuple[int, int]] = set()
    pool: Optional[List[int]] = None
    if reactive_atoms is not None and len(reactive_atoms) >= 2:
        pool = sorted(reactive_atoms)
    max_tries = min(max(20 * n_nonedge, 1000), 200000)
    tries = 0
    while len(out) < n_nonedge and tries < max_tries:
        tries += 1
        if pool is not None:
            i = int(pool[rng.integers(0, len(pool))])
            j = int(pool[rng.integers(0, len(pool))])
        else:
            i = int(rng.integers(0, n))
            j = int(rng.integers(0, n))
        if i == j:
            continue
        a, b = (i, j) if i < j else (j, i)
        if (a, b) in edge_set or (a, b) in form_set or (a, b) in used:
            continue
        out.append((a, b))
        used.add((a, b))
    return out


def _undirected_edge_exclusion_mask(
    g_i: dgl.DGLGraph, n: int, device: torch.device
) -> torch.Tensor:
    """[N, N] bool, True (u,v) if an (undirected) edge exists, including both directions."""
    m = torch.zeros(n, n, dtype=torch.bool, device=device)
    eu, ev = g_i.edges()
    for e in range(int(eu.size(0))):
        u, v = int(eu[e].item()), int(ev[e].item())
        if u == v:
            continue
        m[u, v] = True
        m[v, u] = True
    return m


def build_delta_pair_training_set(
    g_i: dgl.DGLGraph,
    edge_labels_slice: torch.Tensor,
    forming_pairs_global: torch.Tensor,
    node_offset: int,
    device: torch.device,
    n_nonedge: int = 256,
    on_edge_noch_max: Optional[int] = 128,
    rng: Optional[np.random.Generator] = None,
    node_labels_slice: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Legacy random non-edge sampling (no retrieval). For retrieval-based training use
    ReactionModel.forward_subsampled_retrieval.

    Canonical undirected pairs (a,b) with a < b, multilabel target in {0,1,2}.
    Always includes: every breaking (1) and every forming (2) pair.
    No-change (0) on-bond: all if on_edge_noch_max is None, else a random subset (cap).
    No-change (0) off-bond: up to n_nonedge random pairs that are not bonds and not forms.
    """
    n = g_i.num_nodes()
    if n < 2:
        return (
            torch.empty(0, 2, dtype=torch.long, device=device),
            torch.empty(0, dtype=torch.long, device=device),
        )
    if rng is None:
        rng = np.random.default_rng(0)
    udl = _undirected_edge_max_labels(g_i, edge_labels_slice)
    form_set = _local_form_set_canonical(forming_pairs_global, node_offset, n)
    edge_set = set(udl.keys())

    target: Dict[Tuple[int, int], int] = {}
    for ab in form_set:
        target[ab] = 2
    for ab, lab in udl.items():
        if ab in target:
            continue
        target[ab] = 1 if lab >= 0.5 else 0

    rows: List[Tuple[Tuple[int, int], int]] = []
    for ab, y in target.items():
        if y == 1 or y == 2:
            rows.append((ab, y))
    cands_noch = [ab for ab, y in target.items() if y == 0 and ab in edge_set]
    if on_edge_noch_max is not None and len(cands_noch) > on_edge_noch_max:
        cands_noch = list(cands_noch)
        rng.shuffle(cands_noch)
        cands_noch = cands_noch[:on_edge_noch_max]
    for ab in cands_noch:
        rows.append((ab, 0))

    reactive_atoms: Optional[Set[int]] = None
    if node_labels_slice is not None and node_labels_slice.numel() == n:
        nl = node_labels_slice.detach().float().view(-1)
        reactive_atoms = {int(i) for i in torch.nonzero(nl >= 0.5, as_tuple=False).view(-1).tolist()}
    noned = _sample_nonedge_class0(
        n, n_nonedge, edge_set, form_set, rng, reactive_atoms=reactive_atoms
    )
    for ab in noned:
        rows.append((ab, 0))
    if not rows:
        return (
            torch.empty(0, 2, dtype=torch.long, device=device),
            torch.empty(0, dtype=torch.long, device=device),
        )
    pair_arr = np.array([[a, b] for (a, b), _ in rows], dtype=np.int64)
    y_arr = np.array([y for _, y in rows], dtype=np.int64)
    ord_idx = rng.permutation(len(rows))
    pair_t = torch.as_tensor(pair_arr[ord_idx], dtype=torch.long, device=device)
    y_t = torch.as_tensor(y_arr[ord_idx], dtype=torch.long, device=device)
    return pair_t, y_t


def unified_delta_cross_entropy_loss_sparse(
    pair_logits_list: List[torch.Tensor],
    target_list: List[torch.Tensor],
    class_weight: torch.Tensor,
) -> torch.Tensor:
    """CE on aligned sparse rows; one loss term per graph, mean over non-empty graphs."""
    if not pair_logits_list:
        return torch.tensor(0.0, device=class_weight.device)
    tot = 0.0
    cnt = 0
    for lg, t in zip(pair_logits_list, target_list):
        m = int(lg.size(0))
        if m == 0 or t.numel() == 0:
            continue
        tot = tot + F.cross_entropy(lg, t, weight=class_weight)
        cnt += 1
    if cnt == 0:
        return torch.tensor(0.0, device=class_weight.device)
    return tot / cnt


class ReactionModel(nn.Module):
    """
    Unified Δ-adjacency reaction model: EGAT backbone + symmetric pairwise 3-class head.
    Classes: 0 no change, 1 break (−1), 2 form (+1).
    """

    def __init__(
        self,
        in_node_feats: int,
        in_edge_feats: int,
        hidden_dim: int = 64,
        num_heads: int = 4,
        num_layers: int = 3,
        dropout: float = 0.1,
        atom_embedding_dim: int = 32,
        max_atomic_num: int = 100,
        unified_mlp_hidden: int = 128,
        unified_mlp_layers: int = 4,
        delta_class_weights=(0.1, 5.0, 10.0),
        retrieval_dim: int = 64,
    ):
        super(ReactionModel, self).__init__()
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.num_layers = num_layers
        self.dropout = dropout
        self.atom_embedding_dim = atom_embedding_dim
        self.node_embed_dim = hidden_dim * num_heads
        self.retrieval_dim = retrieval_dim

        self.atom_embed = nn.Embedding(num_embeddings=max_atomic_num, embedding_dim=atom_embedding_dim)
        effective_node_feats = atom_embedding_dim + 7

        self.egat_backbone = EGAT_BACKBONE(
            in_node_feats=effective_node_feats,
            in_edge_feats=in_edge_feats,
            out_node_feats=hidden_dim,
            out_edge_feats=hidden_dim,
            hidden_dim=hidden_dim,
            num_heads=num_heads,
            num_layers=num_layers,
        )

        self.unified_head = UnifiedEdgeHead(
            node_embed_dim=self.node_embed_dim,
            mlp_hidden=unified_mlp_hidden,
            num_mlp_layers=unified_mlp_layers,
            dropout=dropout,
            use_batchnorm=False,
        )
        mlp_in_retrieval = 2 * self.node_embed_dim + 2 * retrieval_dim + 3
        self.sparse_mlp = ResidualMLP(
            input_dim=mlp_in_retrieval,
            hidden_dim=unified_mlp_hidden,
            output_dim=3,
            num_layers=unified_mlp_layers,
            dropout=dropout,
            use_batchnorm=False,
        )
        self.retrieval_query = nn.Linear(self.node_embed_dim, retrieval_dim, bias=True)
        self.retrieval_key = nn.Linear(self.node_embed_dim, retrieval_dim, bias=True)
        self.featurizer = MoleculeFeaturizer()

        w = torch.tensor(delta_class_weights, dtype=torch.float32)
        self.register_buffer("_delta_class_weights", w)

    def compute_pairwise_features(self, pairs_uv, graph):
        """[M, 3] chemistry features for (u, v) pairs — same definition as legacy form head."""
        if pairs_uv.numel() == 0:
            device = graph.device if hasattr(graph, "device") else pairs_uv.device
            return torch.empty((0, 3), device=device)

        u_idx = pairs_uv[:, 0]
        v_idx = pairs_uv[:, 1]
        device = pairs_uv.device
        atomic_nums = graph.ndata["atomic_nums"]
        u_atomic_nums = atomic_nums[u_idx]
        v_atomic_nums = atomic_nums[v_idx]

        u_degrees = graph.out_degrees(u_idx).float()
        v_degrees = graph.out_degrees(v_idx).float()

        en_map = self.featurizer.electronegativity_map
        u_atomic_nums_np = u_atomic_nums.cpu().numpy()
        v_atomic_nums_np = v_atomic_nums.cpu().numpy()
        u_en_np = np.array([en_map.get(int(an), 2.0) for an in u_atomic_nums_np], dtype=np.float32)
        v_en_np = np.array([en_map.get(int(an), 2.0) for an in v_atomic_nums_np], dtype=np.float32)
        u_en = torch.from_numpy(u_en_np).to(device)
        v_en = torch.from_numpy(v_en_np).to(device)
        en_diff = torch.abs(u_en - v_en) / 3.0

        cn_diff = torch.abs(u_degrees - v_degrees)
        cn_diff = torch.clamp(cn_diff / 8.0, 0.0, 1.0)

        metal_set = self.featurizer.metal_atomic_nums
        u_is_metal_np = np.array([int(an) in metal_set for an in u_atomic_nums_np], dtype=np.float32)
        v_is_metal_np = np.array([int(an) in metal_set for an in v_atomic_nums_np], dtype=np.float32)
        u_is_metal = torch.from_numpy(u_is_metal_np).to(device)
        v_is_metal = torch.from_numpy(v_is_metal_np).to(device)
        metal_flag = (u_is_metal + v_is_metal).clamp(0.0, 1.0)

        return torch.stack([en_diff, cn_diff, metal_flag], dim=1)

    def pairwise_chemistry_dense(self, graph) -> torch.Tensor:
        """All-pair [N, N, 3] chemistry features for a single (unbatched) graph."""
        n = graph.num_nodes()
        device = graph.device
        u = torch.arange(n, device=device).unsqueeze(1).expand(n, n).reshape(-1)
        v = torch.arange(n, device=device).unsqueeze(0).expand(n, n).reshape(-1)
        pairs = torch.stack([u, v], dim=1)
        feat = self.compute_pairwise_features(pairs, graph)
        return feat.view(n, n, 3)

    def _nonedge_topk_canonical(
        self, z: torch.Tensor, g_i: dgl.DGLGraph, k_top: int
    ) -> torch.Tensor:
        """Top non-edge pairs (a,b) with a<b from symmetrized q·k^T; selection is non-differentiable."""
        n = z.size(0)
        if n < 2 or k_top <= 0:
            return z.new_empty(0, 2, dtype=torch.long)
        dev = z.device
        q = self.retrieval_query(z)
        k_vec = self.retrieval_key(z)
        sim = torch.matmul(q, k_vec.transpose(0, 1))
        sim = 0.5 * (sim + sim.transpose(0, 1))
        edge_m = _undirected_edge_exclusion_mask(g_i, n, dev)
        triu = torch.triu_indices(n, n, offset=1, device=dev)
        r, c = triu[0], triu[1]
        s = sim[r, c]
        valid = ~edge_m[r, c]
        n_valid = int(valid.sum().item())
        if n_valid == 0:
            return z.new_empty(0, 2, dtype=torch.long)
        k_eff = min(k_top, n_valid)
        s_flat = s.masked_fill(~valid, -1.0e4)
        _vals, topi = torch.topk(s_flat, k_eff, largest=True, sorted=False)
        sr, sc = r[topi], c[topi]
        return torch.stack([sr, sc], dim=1)

    def _build_unified_retrieval_batch(
        self,
        z: torch.Tensor,
        g_i: dgl.DGLGraph,
        edge_labels_slice: torch.Tensor,
        forming_pairs_global: torch.Tensor,
        node_offset: int,
        device: torch.device,
        retrieval_top_k: int,
        n_neg_per_side: int,
        rng: np.random.Generator,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Candidates = (all undirected edges) ∪ (top-K non-edges) ∪ (all form; may be off-graph). Loss rows =
        all break+form + balanced class-0 subsample from the candidate set (on-edge vs off-edge).
        """
        n = g_i.num_nodes()
        if n < 2:
            return (
                torch.empty(0, 2, dtype=torch.long, device=device),
                torch.empty(0, dtype=torch.long, device=device),
            )
        udl = _undirected_edge_max_labels(g_i, edge_labels_slice)
        form_set = _local_form_set_canonical(forming_pairs_global, node_offset, n)
        edge_set = set(udl.keys())
        topk_t = self._nonedge_topk_canonical(z, g_i, retrieval_top_k)
        topk_set: Set[Tuple[int, int]] = set()
        for t in range(int(topk_t.size(0))):
            uu, vv = int(topk_t[t, 0].item()), int(topk_t[t, 1].item())
            a, b = (uu, vv) if uu < vv else (vv, uu)
            if a != b:
                topk_set.add((a, b))

        target: Dict[Tuple[int, int], int] = {}
        for ab in form_set:
            target[ab] = 2
        for ab, lab in udl.items():
            if ab in target:
                continue
            target[ab] = 1 if lab >= 0.5 else 0
        for ab in topk_set:
            if ab not in target:
                target[ab] = 0

        full_cand: Set[Tuple[int, int]] = set(edge_set) | form_set | topk_set
        pos: List[Tuple[Tuple[int, int], int]] = [
            (p, y) for p, y in target.items() if y in (1, 2)
        ]
        neg_e = [p for p in full_cand if p in edge_set and target.get(p, 0) == 0]
        neg_n = [p for p in full_cand if p not in edge_set and target.get(p, 0) == 0]
        rng.shuffle(neg_e)
        rng.shuffle(neg_n)
        n_edge_take = min(n_neg_per_side, len(neg_e))
        n_non_take = min(n_neg_per_side, len(neg_n))
        ne_take = neg_e[:n_edge_take]
        nn_take = neg_n[:n_non_take]
        rows: List[Tuple[Tuple[int, int], int]] = list(pos) + [
            (p, 0) for p in ne_take
        ] + [(p, 0) for p in nn_take]
        if not rows:
            return (
                torch.empty(0, 2, dtype=torch.long, device=device),
                torch.empty(0, dtype=torch.long, device=device),
            )
        rng.shuffle(rows)
        pair_arr = np.array([[a, b] for (a, b), _ in rows], dtype=np.int64)
        y_arr = np.array([y for _, y in rows], dtype=np.int64)
        return (
            torch.as_tensor(pair_arr, device=device, dtype=torch.long),
            torch.as_tensor(y_arr, device=device, dtype=torch.long),
        )

    def _pair_mlp_unified_retrieval(
        self, z: torch.Tensor, g_i: dgl.DGLGraph, pairs_uv: torch.Tensor, q: torch.Tensor, k_vec: torch.Tensor
    ) -> torch.Tensor:
        """
        Symmetrized 3-class logits: 0.5 * (mlp(f(u,v)) + mlp(f(v,u))) with [h, q, k, chem] features.
        """
        if pairs_uv.numel() == 0:
            return z.new_empty(0, 3)
        chem = self.compute_pairwise_features(pairs_uv, g_i)
        u, v = pairs_uv[:, 0].long(), pairs_uv[:, 1].long()
        h_u, h_v = z[u], z[v]
        qu, kv_v = q[u], k_vec[v]
        qv, ku = q[v], k_vec[u]
        x1 = torch.cat([h_u, h_v, qu, kv_v, chem], dim=-1)
        x2 = torch.cat([h_v, h_u, qv, ku, chem], dim=-1)
        return 0.5 * (self.sparse_mlp(x1) + self.sparse_mlp(x2))

    def _pair_mlp_sparse(self, z: torch.Tensor, g_i: dgl.DGLGraph, pairs_uv: torch.Tensor) -> torch.Tensor:
        """[M,3] logits — features [h_i, h_j, |h_i-h_j|, h_i*h_j, chem, dist_emb], symmetrized."""
        if pairs_uv.numel() == 0:
            return z.new_empty(0, 3)
        chem = self.compute_pairwise_features(pairs_uv, g_i)
        u = pairs_uv[:, 0].long()
        v = pairs_uv[:, 1].long()
        hi = z[u]
        hj = z[v]
        diff = (hi - hj).abs()
        prod = hi * hj
        dist_nn = bucketed_distance_matrix(
            g_i, max_bucket=self.unified_head.dist_max_bucket, device=z.device
        )
        d_emb = self.unified_head.dist_emb(dist_nn[u, v])
        x_uv = torch.cat([hi, hj, diff, prod, chem, d_emb], dim=-1)
        x_vu = torch.cat([hj, hi, diff, prod, chem, d_emb], dim=-1)
        return 0.5 * (self.unified_head.mlp(x_uv) + self.unified_head.mlp(x_vu))

    def forward(
        self,
        graph,
        per_graph_pair_idx: Optional[List[torch.Tensor]] = None,
    ):
        """
        If per_graph_pair_idx is set, one [M,2] long tensor per unbatched graph (canonical u < v),
        returns sparse [M,3] logits per graph. Otherwise full dense [N,N,3] (symmetrized).
        """
        x = graph.ndata["feat"]
        atomic_numbers = x[:, 0].long()
        graph.ndata["atomic_nums"] = atomic_numbers
        embedded_atoms = self.atom_embed(atomic_numbers)
        scalar_features = x[:, 1:]
        x_enriched = torch.cat([embedded_atoms, scalar_features], dim=-1)
        graph.ndata["feat"] = x_enriched

        node_embeds, edge_embeds = self.egat_backbone(graph)

        batch_sizes = graph.batch_num_nodes().tolist()
        graphs = dgl.unbatch(graph)
        embed_parts = torch.split(node_embeds, batch_sizes, dim=0)

        pair_logits_list = []
        if per_graph_pair_idx is None:
            for g_i, z in zip(graphs, embed_parts):
                chem = self.pairwise_chemistry_dense(g_i)
                dist_nn = bucketed_distance_matrix(
                    g_i, max_bucket=self.unified_head.dist_max_bucket, device=z.device
                )
                logits = self.unified_head(z, chem, dist_nn)
                pair_logits_list.append(logits)
        else:
            for g_i, z, pl in zip(graphs, embed_parts, per_graph_pair_idx):
                pair_logits_list.append(self._pair_mlp_sparse(z, g_i, pl))

        return pair_logits_list, edge_embeds, node_embeds

    def compute_unified_loss(
        self,
        pair_logits_list,
        graph,
        edge_labels: torch.Tensor,
        forming_pairs: torch.Tensor,
    ) -> torch.Tensor:
        graphs = dgl.unbatch(graph)
        targets = []
        edge_off = 0
        node_off = 0
        for g_i in graphs:
            ne = g_i.num_edges()
            el = edge_labels[edge_off : edge_off + ne]
            targets.append(
                build_delta_adjacency_target(g_i, el, forming_pairs, node_off, edge_labels.device)
            )
            edge_off += ne
            node_off += g_i.num_nodes()
        return unified_delta_cross_entropy_loss(
            pair_logits_list, targets, self._delta_class_weights
        )

    def compute_unified_loss_sparse(
        self,
        pair_logits_list: List[torch.Tensor],
        per_graph_targets: List[torch.Tensor],
    ) -> torch.Tensor:
        return unified_delta_cross_entropy_loss_sparse(
            pair_logits_list, per_graph_targets, self._delta_class_weights
        )


class HierarchicalReactionModel(nn.Module):
    """
    Legacy three-head model: node reactivity, bond breaking (on edges), bond forming (pairwise + cross-attn).
    Use this class for hierarchical training/eval scripts; agnostic unified training uses ReactionModel.
    """

    def __init__(
        self,
        in_node_feats: int,
        in_edge_feats: int,
        hidden_dim: int = 64,
        num_heads: int = 4,
        num_layers: int = 3,
        dropout: float = 0.1,
        atom_embedding_dim: int = 32,
        max_atomic_num: int = 100,
    ):
        super(HierarchicalReactionModel, self).__init__()

        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.num_layers = num_layers
        self.dropout = dropout
        self.atom_embedding_dim = atom_embedding_dim

        self.atom_embed = nn.Embedding(num_embeddings=max_atomic_num, embedding_dim=atom_embedding_dim)
        effective_node_feats = atom_embedding_dim + 7

        self.egat_backbone = EGAT_BACKBONE(
            in_node_feats=effective_node_feats,
            in_edge_feats=in_edge_feats,
            out_node_feats=hidden_dim,
            out_edge_feats=hidden_dim,
            hidden_dim=hidden_dim,
            num_heads=num_heads,
            num_layers=num_layers,
        )

        self.node_classifier = ResidualMLP(
            input_dim=hidden_dim * num_heads,
            hidden_dim=hidden_dim,
            output_dim=1,
            num_layers=4,
            dropout=dropout,
            use_batchnorm=False,
        )

        break_edge_input_dim = hidden_dim * num_heads * 2 + hidden_dim * num_heads
        self.break_pred_head = ResidualMLP(
            input_dim=break_edge_input_dim,
            hidden_dim=hidden_dim,
            output_dim=1,
            num_layers=4,
            dropout=dropout,
            use_batchnorm=False,
        )

        form_edge_input_dim = hidden_dim * num_heads * 3 + 3
        self.form_pred_head = ResidualMLP(
            input_dim=form_edge_input_dim,
            hidden_dim=hidden_dim,
            output_dim=1,
            num_layers=4,
            dropout=dropout,
            use_batchnorm=True,
        )

        self.cross_attn_dim = hidden_dim * num_heads
        self.cross_attn_query = nn.Linear(self.cross_attn_dim, self.cross_attn_dim, bias=False)
        self.cross_attn_key = nn.Linear(self.cross_attn_dim, self.cross_attn_dim, bias=False)
        self.cross_attn_value = nn.Linear(self.cross_attn_dim, self.cross_attn_dim, bias=False)
        self.cross_attn_out = nn.Linear(self.cross_attn_dim, self.cross_attn_dim, bias=False)
        self.cross_attn_norm = nn.LayerNorm(self.cross_attn_dim)

        self.featurizer = MoleculeFeaturizer()

    def forward(self, graph):
        x = graph.ndata["feat"]
        atomic_numbers = x[:, 0].long()
        graph.ndata["atomic_nums"] = atomic_numbers
        embedded_atoms = self.atom_embed(atomic_numbers)
        scalar_features = x[:, 1:]
        x_enriched = torch.cat([embedded_atoms, scalar_features], dim=-1)
        graph.ndata["feat"] = x_enriched

        node_embeds, edge_embeds = self.egat_backbone(graph)
        node_logits = self.node_classifier(node_embeds).squeeze(-1)
        return node_logits, edge_embeds, node_embeds

    def compute_break_logits(self, graph, node_embeds, edge_embeds):
        u_idx, v_idx = graph.edges()
        u_feat = node_embeds[u_idx]
        v_feat = node_embeds[v_idx]
        edge_feat = edge_embeds
        edge_input = torch.cat([u_feat, edge_feat, v_feat], dim=1)
        return self.break_pred_head(edge_input).squeeze(-1)

    def compute_pairwise_features(self, pairs_uv, graph):
        if pairs_uv.numel() == 0:
            device = graph.device if hasattr(graph, "device") else pairs_uv.device
            return torch.empty((0, 3), device=device)

        u_idx = pairs_uv[:, 0]
        v_idx = pairs_uv[:, 1]
        device = pairs_uv.device
        atomic_nums = graph.ndata["atomic_nums"]
        u_atomic_nums = atomic_nums[u_idx]
        v_atomic_nums = atomic_nums[v_idx]

        u_degrees = graph.out_degrees(u_idx).float()
        v_degrees = graph.out_degrees(v_idx).float()

        en_map = self.featurizer.electronegativity_map
        u_atomic_nums_np = u_atomic_nums.cpu().numpy()
        v_atomic_nums_np = v_atomic_nums.cpu().numpy()
        u_en_np = np.array([en_map.get(int(an), 2.0) for an in u_atomic_nums_np], dtype=np.float32)
        v_en_np = np.array([en_map.get(int(an), 2.0) for an in v_atomic_nums_np], dtype=np.float32)
        u_en = torch.from_numpy(u_en_np).to(device)
        v_en = torch.from_numpy(v_en_np).to(device)
        en_diff = torch.abs(u_en - v_en) / 3.0

        cn_diff = torch.abs(u_degrees - v_degrees)
        cn_diff = torch.clamp(cn_diff / 8.0, 0.0, 1.0)

        metal_set = self.featurizer.metal_atomic_nums
        u_is_metal_np = np.array([int(an) in metal_set for an in u_atomic_nums_np], dtype=np.float32)
        v_is_metal_np = np.array([int(an) in metal_set for an in v_atomic_nums_np], dtype=np.float32)
        u_is_metal = torch.from_numpy(u_is_metal_np).to(device)
        v_is_metal = torch.from_numpy(v_is_metal_np).to(device)
        metal_flag = (u_is_metal + v_is_metal).clamp(0.0, 1.0)

        return torch.stack([en_diff, cn_diff, metal_flag], dim=1)

    def compute_form_logits(self, pairs_uv, node_embeds, graph):
        if pairs_uv.numel() == 0:
            return torch.empty(0, device=node_embeds.device)

        u_idx = pairs_uv[:, 0]
        v_idx = pairs_uv[:, 1]
        u_feat = node_embeds[u_idx]
        v_feat = node_embeds[v_idx]

        q_u = self.cross_attn_query(u_feat)
        k_v = self.cross_attn_key(v_feat)
        v_v = self.cross_attn_value(v_feat)
        attn_scores = torch.sum(q_u * k_v, dim=1, keepdim=True) / np.sqrt(self.cross_attn_dim)
        attn_weights = torch.sigmoid(attn_scores)
        u_attended_v = attn_weights * v_v
        u_attended_v = self.cross_attn_out(u_attended_v)
        u_attended_v = self.cross_attn_norm(u_attended_v + u_feat)

        q_v = self.cross_attn_query(v_feat)
        k_u = self.cross_attn_key(u_feat)
        v_u = self.cross_attn_value(u_feat)
        attn_scores_v = torch.sum(q_v * k_u, dim=1, keepdim=True) / np.sqrt(self.cross_attn_dim)
        attn_weights_v = torch.sigmoid(attn_scores_v)
        v_attended_u = attn_weights_v * v_u
        v_attended_u = self.cross_attn_out(v_attended_u)
        v_attended_u = self.cross_attn_norm(v_attended_u + v_feat)

        cross_attn_feat = (u_attended_v + v_attended_u) / 2.0
        pairwise_features = self.compute_pairwise_features(pairs_uv, graph)
        pair_input = torch.cat([u_feat, v_feat, cross_attn_feat, pairwise_features], dim=1)

        return self.form_pred_head(pair_input).squeeze(-1)


def sample_negative_pairs(graph, num_negative_samples=None, strategy="random", max_distance=3):
    num_nodes = graph.number_of_nodes()
    src_edges, dst_edges = graph.edges()
    existing_edges = set()
    for i in range(len(src_edges)):
        existing_edges.add((src_edges[i].item(), dst_edges[i].item()))
        existing_edges.add((dst_edges[i].item(), src_edges[i].item()))

    negative_pairs = []

    if strategy == "random":
        if num_negative_samples is None:
            num_negative_samples = len(src_edges)
        max_attempts = num_negative_samples * 10
        attempts = 0
        while len(negative_pairs) < num_negative_samples and attempts < max_attempts:
            src = torch.randint(0, num_nodes, (1,)).item()
            dst = torch.randint(0, num_nodes, (1,)).item()
            if src != dst and (src, dst) not in existing_edges:
                negative_pairs.append((src, dst))
            attempts += 1

    elif strategy == "distance_based":
        if num_negative_samples is None:
            num_negative_samples = len(src_edges)
        for _ in range(num_negative_samples):
            src = torch.randint(0, num_nodes, (1,)).item()
            try:
                distances = dgl.shortest_dist(graph, src, return_paths=False)
                candidate_mask = (distances > 1) & (distances <= max_distance)
                candidate_dsts = torch.where(candidate_mask)[0]
                if len(candidate_dsts) > 0:
                    dst_idx = torch.randint(0, len(candidate_dsts), (1,)).item()
                    dst = candidate_dsts[dst_idx].item()
                    if (src, dst) not in existing_edges:
                        negative_pairs.append((src, dst))
            except Exception:
                dst = torch.randint(0, num_nodes, (1,)).item()
                if src != dst and (src, dst) not in existing_edges:
                    negative_pairs.append((src, dst))

    elif strategy == "all_pairs":
        for i in range(num_nodes):
            for j in range(i + 1, num_nodes):
                if (i, j) not in existing_edges:
                    negative_pairs.append((i, j))
        if num_negative_samples is not None and len(negative_pairs) > num_negative_samples:
            indices = torch.randperm(len(negative_pairs))[:num_negative_samples]
            negative_pairs = [negative_pairs[i] for i in indices]

    if len(negative_pairs) == 0:
        negative_pairs = [(0, 1)] if num_nodes > 1 else [(0, 0)]

    src_nodes = torch.tensor([pair[0] for pair in negative_pairs])
    dst_nodes = torch.tensor([pair[1] for pair in negative_pairs])
    return (src_nodes, dst_nodes)


def calculate_break_loss(model, graph, node_feats, edge_feats, y_break_true, pos_weight=None):
    u_idx, v_idx = graph.edges()
    u_feat, v_feat = node_feats[u_idx], node_feats[v_idx]
    edge_feat = torch.cat([u_feat, edge_feats, v_feat], dim=1)
    break_logits = model.break_pred_head(edge_feat).squeeze(-1)
    return F.binary_cross_entropy_with_logits(
        break_logits,
        y_break_true,
        pos_weight=pos_weight.to(break_logits.device) if pos_weight is not None else None,
    )


def calculate_form_loss(model, all_pairs, node_feats, atom_mask, y_form_true):
    u_idx, v_idx = all_pairs
    u_feat, v_feat = node_feats[u_idx], node_feats[v_idx]
    pair_feat = torch.cat([u_feat, v_feat], dim=1)
    form_logits = model.form_pred_head(pair_feat).squeeze(-1)
    pair_mask = atom_mask[u_idx] * atom_mask[v_idx]
    pair_mask = pair_mask.bool()
    masked_form_logits = form_logits[pair_mask]
    masked_y_form_true = y_form_true[pair_mask]
    if masked_form_logits.numel() == 0:
        return torch.tensor(0.0, device=form_logits.device)
    return F.binary_cross_entropy_with_logits(masked_form_logits, masked_y_form_true)


if __name__ == "__main__":
    import os

    project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    sys.path.insert(0, project_root)

    print("=" * 60)
    print("Unified ReactionModel smoke test")
    print("=" * 60)

    g = dgl.graph(([0, 1, 2, 3], [1, 2, 3, 0]))
    g = dgl.add_self_loop(g)
    num_nodes = g.number_of_nodes()
    node_features = torch.randn(num_nodes, 8)
    edge_features = torch.randn(g.number_of_edges(), 5)
    g.ndata["feat"] = node_features
    g.edata["feat"] = edge_features

    model = ReactionModel(in_node_feats=8, in_edge_feats=5, hidden_dim=32, num_heads=2, num_layers=2)
    pair_logits_list, edge_embeds, node_embeds = model(g)
    assert len(pair_logits_list) == 1
    assert pair_logits_list[0].shape == (num_nodes, num_nodes, 3)
    assert torch.allclose(pair_logits_list[0], pair_logits_list[0].transpose(0, 1), atol=1e-6)
    el = torch.zeros(g.num_edges(), device=node_features.device)
    loss = model.compute_unified_loss(pair_logits_list, g, el, torch.empty(0, 2, dtype=torch.long))
    print("OK: unified forward + loss", loss.item())
