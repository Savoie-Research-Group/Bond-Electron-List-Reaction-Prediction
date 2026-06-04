#!/usr/bin/env python3
"""
irc_sankey.py
=============

Make electron-flow Sankey diagrams from an IRC folder that contains per-frame
BEM (bond–electron matrix), AM (adjacency), and a JSON summary, plus a
`ts_frame.txt` giving the TS frame index.

This script builds:
  1) TRANSPORT Sankey (atom -> atom flows of *ownership* R_i)
  2) TWO-RAIL Sankey (atom <-> bond-storage (i-j) <-> atom)

Core definitions (per frame k):
  - U_i(k): atomic (valence/lone-pair) electrons on atom i  [diagonal of BEM]
  - V_ij(k): bond order between i and j                     [off-diagonal of BEM]
  - R_i(k) = U_i(k) + sum_j V_ij(k)                         [owned electrons]
  - E_ij(k) = 2*V_ij(k)                                     [electrons stored in bond (i,j)]
  - ΔR_i = R_i(k+1)-R_i(k); ΔE_ij = E_ij(k+1)-E_ij(k)

Transport flows f satisfy (per step):
  B f = ΔR, where B is the node–edge incidence matrix of the molecular graph.
We take the minimum-norm solution for f (least squares with equality constraints),
then integrate positive/negative parts over a TS-centered window to get link widths.

USAGE
-----
python irc_sankey.py \
  --root /path/to/IRC_Analysis/finished_irc \
  --window 20 \
  --topK 30 \
  --min-frac 0.03 \
  --out out_sankey

Outputs in --out:
  - sankey_transport.html (if plotly available)
  - sankey_two_rail.html  (if plotly available)
  - nodes.csv, links_transport.csv, links_two_rail.csv (for reproducibility)

Notes
-----
- The script tries to be format-agnostic for per-frame data:
  it will look for JSON with keys {"U","V"} first; otherwise it will parse a BEM
  numeric matrix and take diag->U and offdiag->V. If the offdiagonals look like
  {0,2,4,...}, it auto-converts to bond order by dividing by 2.
- AM (adjacency) is optional; if missing, we infer the graph from V>0 threshold.
- Labels: If a per-frame JSON has "atoms" (like ["Pd0","C1",...]) we use those;
  otherwise we label A0, A1, ...
"""

from __future__ import annotations
import argparse
import numpy as np
from pathlib import Path
import json, re, csv

from typing import List, Dict, Tuple, Optional
def _read_text_number(path: Path) -> int:
    txt = Path(path).read_text().strip()
    m = re.search(r'(\d+)', txt)
    if not m:
        raise ValueError(f"Could not parse integer from {path}")
    return int(m.group(1))

def _load_labelled_matrix(path: Path):
    """Load a square matrix that may include row/column labels and metadata.
    Returns (M, labels) where labels is a list of strings (or None)."""
    import pandas as pd, re, numpy as np
    df = pd.read_csv(path, index_col=0, low_memory=False)

    # Drop obvious metadata/string columns (e.g., 'source', 'path', JSON blobs)
    bad_cols = [c for c in df.columns
                if isinstance(c, str) and re.search(r'(source|path|file|meta|json)', c, re.I)]
    if bad_cols:
        df = df.drop(columns=bad_cols, errors="ignore")

    # Coerce to numeric
    num = df.apply(pd.to_numeric, errors="coerce")

    # Align on common labels (index ∩ columns) to get a square numeric block
    common = [c for c in num.columns if c in num.index]
    if len(common) >= 2:
        sub = num.loc[common, common]
    else:
        # Fallback: take rows/cols that contain any numeric values, then trim to square
        row_mask = num.notna().any(axis=1)
        col_mask = num.notna().any(axis=0)
        sub = num.loc[row_mask, col_mask]
        if sub.shape[0] != sub.shape[1]:
            n = min(sub.shape[0], sub.shape[1])
            sub = sub.iloc[:n, :n]

    if sub.shape[0] != sub.shape[1]:
        raise ValueError(f"{path}: could not extract a square numeric matrix")
    sub = sub.fillna(0.0)

    labels = [str(x) for x in sub.index.tolist()]
    M = sub.values.astype(float)
    return M, labels

def _auto_detect_V_from_BEM(B: np.ndarray) -> np.ndarray:
    """Extract bond order V from BEM matrix B.
    Assumes diag(B)=U (valence electrons), offdiag(B)= V or 2*V.
    Heuristic: if median positive offdiagonal ≈ 2 or 4, divide by 2.
    """
    n = B.shape[0]
    off = B.copy()
    np.fill_diagonal(off, 0.0)
    vals = off[np.triu_indices(n, k=1)]
    pos = vals[vals > 1e-12]
    if pos.size == 0:
        return off  # trivial
    med = np.median(pos)
    # If the typical off-diagonal is around 2 or 4, it likely encodes electrons, not BO
    if 1.5 < med < 2.5 or 3.0 < med < 5.0:
        return off / 2.0
    return off

def _load_frame(frame_dir: Path):
    """Return dict with keys: U (N,), V (N,N), AM (N,N) or None, labels (N,)"""
    # Otherwise look for BEM/AM numeric files
    # Heuristics: prefer names containing 'bem' or 'bond' for BEM; 'adj'/'am' for adjacency
    candidates_bem = (
        list(frame_dir.glob("*BEM*.*")) + list(frame_dir.glob("*bem*.*")) +
        list(frame_dir.glob("*bond*electron*.*")) + list(frame_dir.glob("*bond*electrons*.*")) +
        list(frame_dir.glob("*bond*_*electron*.*")) + list(frame_dir.glob("*bond*.*")) + list(frame_dir.glob("*electron*.*")) +
        list(frame_dir.glob("BEM.*"))
    )
    candidates_am  = list(frame_dir.glob("*AM*.*")) + list(frame_dir.glob("*adj*.*")) + list(frame_dir.glob("AM.*"))
    bem_path = candidates_bem[0] if candidates_bem else None
    am_path  = candidates_am[0]  if candidates_am else None
    if bem_path is None:
        raise FileNotFoundError(f"No BEM-like file found in {frame_dir}")
    B, labels = _load_labelled_matrix(bem_path)
    U = np.diag(B).copy()
    V = _auto_detect_V_from_BEM(B)
    AM = None
    if am_path:
        AM, _ = _load_labelled_matrix(am_path)
    return dict(U=U, V=V, AM=AM, labels=labels)

def _node_labels_from_any(labels, N):
    if labels and len(labels)==N:
        return [str(x) for x in labels]
    # fallback: A0, A1, ...
    return [f"A{i}" for i in range(N)]

def _graph_edges_from_AM_or_V(AM: Optional[np.ndarray], V: np.ndarray, thresh=1e-8) -> List[Tuple[int,int]]:
    N = V.shape[0]
    edges = set()
    # Robustify AM: it may come as (matrix, labels) or other array-likes
    if AM is not None:
        if isinstance(AM, tuple):
            AM = AM[0]
        AM = np.asarray(AM, dtype=float)
        if AM.ndim != 2 or AM.shape[0] != AM.shape[1]:
            AM = None

    if AM is not None:
        idx = np.argwhere(AM > thresh)
        for i,j in idx:
            if i<j:
                edges.add((i,j))
    else:
        idx = np.argwhere(np.triu(V,1) > thresh)
        for i,j in idx:
            edges.add((int(i), int(j)))
    return sorted(edges)

def _incidence_matrix(N:int, edges: List[Tuple[int,int]]) -> Tuple[np.ndarray, List[Tuple[int,int]]]:
    # Create oriented edges i->j with i<j (arbitrary but consistent)
    oriented = [(i,j) if i<j else (j,i) for (i,j) in edges]
    E = len(oriented)
    B = np.zeros((N, E), dtype=float)
    for e,(i,j) in enumerate(oriented):
        B[i,e] = -1.0  # tail
        B[j,e] = +1.0  # head
    return B, oriented

def _min_norm_flow(B: np.ndarray, dR: np.ndarray, ridge: float=1e-12) -> np.ndarray:
    """Minimum-norm solution of B f = dR, i.e., f* = B^T (B B^T)^+ dR.
       Solve (B B^T + ridge*I)x = dR; then f = B^T x.
    """
    BBt = B @ B.T
    N = BBt.shape[0]
    # regularize slightly
    A = BBt + ridge*np.eye(N)
    x = np.linalg.solve(A, dR)
    f = B.T @ x
    return f

def _aggregate_window_flows(
    U_seq: List[np.ndarray],
    V_seq: List[np.ndarray],
    AM_seq: List[Optional[np.ndarray]],
    ts_idx: int,
    W: int,
    v_thresh: float = 1e-8
):
    Kp1 = len(U_seq)
    N = U_seq[0].shape[0]
    # bounds for k..k+1 steps inside window
    k0 = max(0, ts_idx - W)
    k1 = min(Kp1-2, ts_idx + W - 1)  # inclusive for k, and uses k->k+1
    # accumulators
    # transport flows F_{i->j}, keyed by (i,j) with i!=j
    F = {}
    # storage flows on bonds: atom->(ij) and (ij)->atom, keyed by ("a", i, (i,j)) or ("b", (i,j), i)
    S_to_bond = {}
    S_from_bond = {}

    for k in range(k0, k1+1):
        U0, U1 = U_seq[k], U_seq[k+1]
        V0, V1 = V_seq[k], V_seq[k+1]
        AM = AM_seq[k] if AM_seq[k] is not None else AM_seq[k+1]
        # R changes
        R0 = U0 + V0.sum(axis=1)
        R1 = U1 + V1.sum(axis=1)
        dR = R1 - R0
        # storage change
        dE = 2.0*(V1 - V0)
        # build graph edges
        edges = _graph_edges_from_AM_or_V(AM, np.maximum(V0,V1), thresh=v_thresh)
        if not edges:
            # fall back to any non-zero in either V
            edges = _graph_edges_from_AM_or_V(None, np.maximum(V0,V1), thresh=v_thresh)
        B, oriented = _incidence_matrix(N, edges)
        f = _min_norm_flow(B, dR)  # oriented flows along edges
        # integrate transport (positive contributions only)
        for e,(i,j) in enumerate(oriented):
            val = f[e]
            if val > 0:
                F[(i,j)] = F.get((i,j), 0.0) + val
            elif val < 0:
                F[(j,i)] = F.get((j,i), 0.0) + (-val)
        # integrate storage: atom<->bond
        # For each bond (i,j), if dE_ij>0, electrons moved into bond storage.
        # Attribute half to each endpoint for visualization (two equal ribbons to bond-node).
        for (i,j) in edges:
            dEij = dE[i,j]
            if abs(dEij) < 1e-12:
                continue
            if dEij > 0:
                S_to_bond[(i,(i,j))] = S_to_bond.get((i,(i,j)),0.0) + 0.5*dEij
                S_to_bond[(j,(i,j))] = S_to_bond.get((j,(i,j)),0.0) + 0.5*dEij
            else:
                # electrons leave the bond and return to atoms (split half-half)
                S_from_bond[((i,j),i)] = S_from_bond.get(((i,j),i),0.0) + 0.5*(-dEij)
                S_from_bond[((i,j),j)] = S_from_bond.get(((i,j),j),0.0) + 0.5*(-dEij)
    return F, S_to_bond, S_from_bond

def _find_bond_events_from_V(V_seq: List[np.ndarray], v_min: float, ts_idx: int):
    """
    Identify 'rearranging' pairs and assign each a single event frame k_event.
    Criteria:
      - A pair (i,j) is 'rearranging' if |V_ij(last) - V_ij(first)| >= v_min (in BO units).
      - Event frame is the step with the largest |ΔV_ij(k)| (finite difference along IRC).
        We report k_event as the *later* frame index (k+1), so it aligns with the new state.
      - kind = 'form' if ΔV_total > 0; 'break' if ΔV_total < 0.
    Returns: list of dicts {i,j,kind,k_event,delta_bo,dist_to_ts}
    """
    Kp1 = len(V_seq)
    N = V_seq[0].shape[0]
    events = []
    V0 = V_seq[0]
    VK = V_seq[-1]
    # Pairs that changed meaningfully between endpoints
    changed = np.argwhere(np.triu(np.abs(VK - V0), 1) >= v_min)
    for (i, j) in changed:
        # per-step ΔV
        dV = np.diff([V[i, j] for V in V_seq])  # length Kp1-1
        if dV.size == 0:
            continue
        k_star = int(np.argmax(np.abs(dV)))      # step with largest change
        k_event = k_star + 1                      # assign to later frame
        delta_total = float(VK[i, j] - V0[i, j])  # net BO change over IRC
        kind = "form" if delta_total > 0 else "break" if delta_total < 0 else "unchanged"
        if kind == "unchanged":
            continue
        events.append(dict(
            i=int(i), j=int(j),
            kind=kind, k_event=k_event,
            delta_bo=delta_total,
            dist_to_ts=int(k_event - ts_idx)
        ))
    return events

def _classify_concerted_sequential(V_seq: List[np.ndarray], ts_idx: int, window: int, v_min: float):
    """
    Concerted if all rearrangement events lie within ±window frames of TS.
    Also computes:
      - synchrony_index S = (max(k_event)-min(k_event)) / (2*window)
      - skew_break_minus_form = median(k_break - ts) - median(k_form - ts)
    """
    events = _find_bond_events_from_V(V_seq, v_min=v_min, ts_idx=ts_idx)
    if not events:
        return dict(label="no-rearrangements", synchrony_index=0.0, skew_break_minus_form=None,
                    n_events=0, n_break=0, n_form=0, within_ts_frac=1.0, events=[])

    k_list = [ev["k_event"] for ev in events]
    within = [abs(k - ts_idx) <= window for k in k_list]
    label = "concerted" if all(within) else "sequential"

    span = max(k_list) - min(k_list)
    S = span / (2.0 * max(window, 1))  # guard divide-by-zero

    krel_break = [ev["k_event"] - ts_idx for ev in events if ev["kind"] == "break"]
    krel_form  = [ev["k_event"] - ts_idx for ev in events if ev["kind"] == "form"]
    skew = None
    if krel_break and krel_form:
        skew = float(np.median(krel_break) - np.median(krel_form))

    return dict(
        label=label,
        synchrony_index=float(S),
        skew_break_minus_form=skew,
        n_events=len(events),
        n_break=sum(1 for ev in events if ev["kind"] == "break"),
        n_form=sum(1 for ev in events if ev["kind"] == "form"),
        within_ts_frac=float(sum(within) / len(within)),
        events=events
    )

def _write_mechanism_summary(outdir: Path, summary: Dict, ts_idx: int, window: int, v_min: float):
    """Write two files:
       - mechanism_summary.csv (one-line scalar metrics)
       - bond_events.csv (one row per event)
    """
    outdir.mkdir(parents=True, exist_ok=True)
    # 1) summary CSV
    path_sum = outdir / "mechanism_summary.csv"
    with open(path_sum, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["label","synchrony_index","skew_break_minus_form",
                    "n_events","n_break","n_form","within_ts_frac","ts_idx","window","event_thresh_bo"])
        w.writerow([
            summary["label"],
            f"{summary['synchrony_index']:.6f}",
            "" if summary["skew_break_minus_form"] is None else f"{summary['skew_break_minus_form']:.6f}",
            summary["n_events"], summary["n_break"], summary["n_form"],
            f"{summary['within_ts_frac']:.6f}",
            ts_idx, window, v_min
        ])
    # 2) events CSV
    path_evt = outdir / "bond_events.csv"
    with open(path_evt, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["i","j","kind","k_event","dist_to_ts","delta_bo"])
        for ev in summary["events"]:
            w.writerow([ev["i"], ev["j"], ev["kind"], ev["k_event"], ev["dist_to_ts"], f"{ev['delta_bo']:.6f}"])

def _parse_bins(spec: str):
    """
    'start:end:step' -> bin edges np.arange(start, end+step, step),
    and bin centers (edges[:-1] + edges[1:]) / 2
    """
    import numpy as np
    try:
        start, end, step = [int(x) for x in spec.split(":")]
    except Exception:
        raise ValueError(f"--hist-bins must be 'start:end:step', got {spec}")
    if step <= 0: 
        raise ValueError("--hist-bins step must be > 0")
    edges = np.arange(start, end + step, step, dtype=int)
    if len(edges) < 2:
        raise ValueError("histogram needs at least 2 edges")
    centers = (edges[:-1] + edges[1:]) / 2.0
    return edges, centers

def _compute_ts_histograms(events, edges):
    """
    events: list of dicts with keys kind ('break'/'form') and dist_to_ts (int)
    edges: bin edges (int array). Returns dict with counts per bin:
      {'break': counts, 'form': counts, 'any': counts}
    """
    import numpy as np
    dists = np.array([e["dist_to_ts"] for e in events], dtype=int) if events else np.empty((0,), dtype=int)
    kinds = [e["kind"] for e in events]
    # any
    any_counts, _ = np.histogram(dists, bins=edges)
    # break
    bd = np.array([e["dist_to_ts"] for e in events if e["kind"] == "break"], dtype=int)
    br_counts, _ = np.histogram(bd, bins=edges)
    # form
    fd = np.array([e["dist_to_ts"] for e in events if e["kind"] == "form"], dtype=int)
    fo_counts, _ = np.histogram(fd, bins=edges)
    return {"break": br_counts, "form": fo_counts, "any": any_counts}

def _compute_cumulative(events, Ns):
    """
    Ns: list of absolute windows [10,20,...]
    Returns list of rows: [N, frac_break, frac_form, frac_any]
    """
    import numpy as np
    if not events:
        return [[N, 0.0, 0.0, 0.0] for N in Ns]
    d_all = np.array([e["dist_to_ts"] for e in events], dtype=int)
    d_br  = np.array([e["dist_to_ts"] for e in events if e["kind"] == "break"], dtype=int)
    d_fo  = np.array([e["dist_to_ts"] for e in events if e["kind"] == "form"], dtype=int)
    rows = []
    for N in Ns:
        if N < 0: N = -N
        any_frac = (np.abs(d_all) <= N).sum() / max(len(d_all), 1)
        br_frac  = (np.abs(d_br)  <= N).sum() / max(len(d_br),  1) if len(d_br) else 0.0
        fo_frac  = (np.abs(d_fo)  <= N).sum() / max(len(d_fo),  1) if len(d_fo) else 0.0
        rows.append([int(N), float(br_frac), float(fo_frac), float(any_frac)])
    return rows

def _write_ts_hist_outputs(outdir, centers, histo, cum_rows):
    """
    Write:
      - ts_histograms.csv with columns: bin_center, count_break, count_form, count_any
      - ts_cumulative.csv with columns: N, frac_break, frac_form, frac_any
    """
    import csv
    outdir.mkdir(parents=True, exist_ok=True)
    # histograms
    with open(outdir / "ts_histograms.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["bin_center", "count_break", "count_form", "count_any"])
        for i in range(len(centers)):
            w.writerow([f"{centers[i]:.1f}", int(histo["break"][i]), int(histo["form"][i]), int(histo["any"][i])])
    # cumulative
    with open(outdir / "ts_cumulative.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["N_frames", "frac_break", "frac_form", "frac_any"])
        for N, fb, ff, fa in cum_rows:
            w.writerow([N, f"{fb:.6f}", f"{ff:.6f}", f"{fa:.6f}"])

def _build_nodes_and_links_transport(
    F: Dict[Tuple[int,int], float],
    labels: List[str],
    topK: int,
    min_frac: float
):
    # Keep topK or >= min_frac of total
    tot = sum(F.values()) if F else 0.0
    if tot <= 0:
        return [], []
    items = sorted(F.items(), key=lambda kv: kv[1], reverse=True)
    kept = []
    other_in = {}
    other_out = {}
    for (i,j), v in items:
        if len(kept) < topK and v >= min_frac*tot:
            kept.append(((i,j), v))
        else:
            # aggregate into Others to preserve conservation; separate by side
            other_out[i] = other_out.get(i, 0.0) + v
            other_in[j]  = other_in.get(j,  0.0) + v
    # Build nodes
    node_ids = {}
    nodes = []
    def add_node(kind, idx, label):
        key = (kind, idx)
        if key not in node_ids:
            node_ids[key] = len(nodes)
            nodes.append(dict(id=len(nodes), key=key, label=label, kind=kind))
        return node_ids[key]
    # atom nodes
    for i, lab in enumerate(labels):
        add_node("atom", i, lab)
    # "Other" nodes per side that appeared
    other_sources = {i for i in other_out.keys()}
    other_targets = {j for j in other_in.keys()}
    for i in sorted(other_sources):
        add_node("other_out", i, f"Other from {labels[i]}")
    for j in sorted(other_targets):
        add_node("other_in", j, f"Other to {labels[j]}")
    # links
    links = []
    for (i,j), v in kept:
        links.append(dict(source=node_ids[("atom", i)],
                          target=node_ids[("atom", j)],
                          value=float(v),
                          kind="transport",
                          edge=f"{labels[i]}->{labels[j]}"))
    # aggregate Others
    for i, v in other_out.items():
        links.append(dict(source=node_ids[("atom", i)],
                          target=node_ids[("other_out", i)],
                          value=float(v),
                          kind="transport-agg-out",
                          edge=f"{labels[i]}->Other"))
    for j, v in other_in.items():
        links.append(dict(source=node_ids[("other_in", j)],
                          target=node_ids[("atom", j)],
                          value=float(v),
                          kind="transport-agg-in",
                          edge=f"Other->{labels[j]}"))
    return nodes, links

def _build_nodes_and_links_two_rail(
    F: Dict[Tuple[int,int], float],
    S_to_bond: Dict[Tuple[int,Tuple[int,int]], float],
    S_from_bond: Dict[Tuple[Tuple[int,int],int], float],
    labels: List[str],
    topK: int,
    min_frac: float
):
    # Merge everything to compute totals for pruning
    tot = sum(F.values()) + sum(S_to_bond.values()) + sum(S_from_bond.values())
    if tot <= 0:
        return [], []
    # Keep topK for each category but prioritize by absolute value overall
    all_links = []
    for (i,j), v in F.items():
        all_links.append(("trans", (i,j), v))
    for (i,ij), v in S_to_bond.items():
        all_links.append(("toBond", (i,ij), v))
    for (ij,i), v in S_from_bond.items():
        all_links.append(("fromBond", (ij,i), v))
    all_links.sort(key=lambda x: x[2], reverse=True)
    kept = []
    rest = []
    for t, key, v in all_links:
        if len(kept) < topK and v >= min_frac*tot:
            kept.append((t, key, v))
        else:
            rest.append((t, key, v))
    # Build nodes
    node_ids = {}
    nodes = []
    def add_node(key, label, kind):
        if key not in node_ids:
            node_ids[key] = len(nodes)
            nodes.append(dict(id=len(nodes), key=str(key), label=label, kind=kind))
        return node_ids[key]
    # atom nodes
    for i, lab in enumerate(labels):
        add_node(("atom", i), lab, "atom")
    # bond nodes for kept storage links and any transport link's endpoints
    kept_bonds = set()
    for t,key,v in kept:
        if t == "toBond":
            _, (i,j) = key
            bond = tuple(sorted((i,j)))
            kept_bonds.add(bond)
        elif t == "fromBond":
            (i,j), _ = key
            bond = tuple(sorted((i,j)))
            kept_bonds.add(bond)
    for (i,j) in sorted(kept_bonds):
        add_node(("bond", i, j), f"({labels[i]}–{labels[j]})", "bond")
    # "Other" nodes per category to keep conservation
    # We will create a single "Other Transport", "Other Storage->Bond", "Other Storage->Atom"
    add_node(("other","trans"), "Other transport", "other_trans")
    add_node(("other","toBond"), "Other -> bond storage", "other_toBond")
    add_node(("other","fromBond"), "Other <- bond storage", "other_fromBond")

    # Build links
    links = []
    # kept
    for t,key,v in kept:
        if t == "trans":
            i,j = key
            links.append(dict(source=node_ids[("atom", i)],
                              target=node_ids[("atom", j)],
                              value=float(v),
                              kind="transport",
                              edge=f"{labels[i]}->{labels[j]}"))
        elif t == "toBond":
            i,(a,b) = key; bond=tuple(sorted((a,b)))
            links.append(dict(source=node_ids[("atom", i)],
                              target=node_ids[("bond", bond[0], bond[1])],
                              value=float(v),
                              kind="storage_in",
                              edge=f"{labels[i]}->({labels[bond[0]]}-{labels[bond[1]]})"))
        else: # fromBond
            (a,b), i = key; bond=tuple(sorted((a,b)))
            links.append(dict(source=node_ids[("bond", bond[0], bond[1])],
                              target=node_ids[("atom", i)],
                              value=float(v),
                              kind="storage_out",
                              edge=f"({labels[bond[0]]}-{labels[bond[1]]})->{labels[i]}"))
    # aggregate rest into Others
    agg = {"trans":0.0, "toBond":0.0, "fromBond":0.0}
    for t,key,v in rest:
        agg[t] += v
    if agg["trans"]>0:
        links.append(dict(source=node_ids[("other","trans")],
                          target=node_ids[("other","trans")],
                          value=float(agg["trans"]),
                          kind="transport-agg",
                          edge="Other transport"))
    if agg["toBond"]>0:
        links.append(dict(source=node_ids[("other","toBond")],
                          target=node_ids[("other","toBond")],
                          value=float(agg["toBond"]),
                          kind="storage_in-agg",
                          edge="Other -> bond storage"))
    if agg["fromBond"]>0:
        links.append(dict(source=node_ids[("other","fromBond")],
                          target=node_ids[("other","fromBond")],
                          value=float(agg["fromBond"]),
                          kind="storage_out-agg",
                          edge="Other <- bond storage"))
    return nodes, links

def _write_csv_nodes_links(outdir: Path, nodes, links, prefix):
    outdir.mkdir(parents=True, exist_ok=True)
    with open(outdir / f"{prefix}_nodes.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id","label","kind","key"])
        for n in nodes:
            w.writerow([n["id"], n["label"], n["kind"], n["key"]])
    with open(outdir / f"{prefix}_links.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["source","target","value","kind","edge"])
        for l in links:
            w.writerow([l["source"], l["target"], f"{l['value']:.6f}", l["kind"], l["edge"]])

def _try_plotly_sankey(out_html: Path, nodes, links, title):
    try:
        import plotly.graph_objects as go
    except Exception as e:
        print(f"[info] plotly not available ({e}); skipping HTML {title}")
        return False
    # build arrays
    source = [l["source"] for l in links]
    target = [l["target"] for l in links]
    value  = [l["value"]  for l in links]
    label  = [n["label"]  for n in nodes]
    node_colors = None  # use default
    link_colors = None  # optional: encode by kind
    fig = go.Figure(data=[go.Sankey(
        arrangement="snap",
        node=dict(label=label, pad=12, thickness=18),
        link=dict(source=source, target=target, value=value)
    )])
    fig.update_layout(title=title, font_size=12)
    fig.write_html(str(out_html), include_plotlyjs="cdn")
    return True

def load_irc_frames(root: Path):
    """Return (U_seq, V_seq, AM_seq, labels, ts_idx)."""
    root = Path(root)
    ts_path = root / "ts_frame.txt"
    if not ts_path.exists():
        raise FileNotFoundError(f"Missing ts_frame.txt at {ts_path}")
    ts_idx = _read_text_number(ts_path)

    # Identify frame subfolders or files. Accept patterns like frame_000/, k000/, 0/, etc.
    # A robust approach: any subdirectory with readable content, sorted by any integer in its name;
    # Else, look for files like BEM_kXXX.* and group by XXX.
    subdirs = [p for p in root.iterdir() if p.is_dir()]
    if subdirs:
        # sort by integer found in name; fallback lexicographic
        def keydir(p):
            m = re.search(r'(\d+)', p.name)
            return (int(m.group(1)) if m else 10**9, p.name)
        subdirs = sorted(subdirs, key=keydir)
        U_seq, V_seq, AM_seq = [], [], []
        labels = None
        for d in subdirs:
            data = _load_frame(d)
            if labels is None:
                labels = _node_labels_from_any(data.get("labels"), len(data["U"]))
            U_seq.append(data["U"]); V_seq.append(data["V"]); AM_seq.append(data["AM"])
        return U_seq, V_seq, AM_seq, labels, ts_idx

    # No subdirs: try to detect per-frame files in the root
    # Expect patterns like BEM_000.csv, AM_000.csv, frame000.json, etc.
    files = list(root.glob("*"))
    # group by first integer in basename
    buckets = {}
    for p in files:
        if p.name == "ts_frame.txt": 
            continue
        m = re.search(r'(\d+)', p.stem)
        if not m: 
            continue
        k = int(m.group(1))
        buckets.setdefault(k, []).append(p)
    if not buckets:
        raise FileNotFoundError(f"No per-frame files or subfolders found in {root}")
    U_seq, V_seq, AM_seq = [], [], []
    labels = None
    for k in sorted(buckets.keys()):
        # Create a temp folder-like object from the files; prefer the one with JSON, else BEM/AM
        # For simplicity, write files to a temporary directory-like API? We'll just scan candidates directly.
        # Build a loader that looks into this list for BEM/JSON/AM.
        # Hack: write a fake folder loader that tries each file set.
        U = V = AM = None
        bems = [p for p in buckets[k] if re.search(r'bem|bond.*electron', p.name, re.I)]
        bem_path = bems[0] if bems else None
        if bem_path is None:
            # last resort: any square numeric matrix?
            squares = []
            for p in buckets[k]:
                try:
                    M, lab = _load_labelled_matrix(p)
                    if M.shape[0] == M.shape[1]:
                        squares.append((p, M, lab))
                except Exception:
                    pass
            if squares:
                bem_path, B, _labels = squares[0]
            else:
                raise FileNotFoundError(f"No BEM-like file for frame {k}")

        else:
            B, _labels = _load_labelled_matrix(bem_path)
        U = np.diag(B).copy()
        V = _auto_detect_V_from_BEM(B)
        # AM
        ams = [p for p in buckets[k] if re.search(r'adj|am', p.name, re.I)]
        AM = None
        if ams:
            AM = _load_labelled_matrix(ams[0])
        if labels is None:
            labels = _node_labels_from_any(_labels, len(U))
        U_seq.append(U); V_seq.append(V); AM_seq.append(AM)
    return U_seq, V_seq, AM_seq, labels, ts_idx

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="Path to IRC folder containing per-frame data and ts_frame.txt")
    ap.add_argument("--window", type=int, default=20, help="Half-window in frames around TS (default: 20)")
    ap.add_argument("--topK", type=int, default=30, help="Max number of explicit links to draw (rest aggregated)")
    ap.add_argument("--min-frac", type=float, default=0.03, help="Drop links < min_frac of total (unless within topK)")
    ap.add_argument("--out", default="out_sankey", help="Output directory")
    # concerted vs. sequential
    ap.add_argument("--event-thresh", type=float, default=0.3,
                help="Minimum |ΔBO| between endpoints to mark a pair as rearranging (default 0.3 BO).")
    ap.add_argument("--hist-bins", default="-50:50:1",
                help="Bins for TS-centered histograms as 'start:end:step' in frames (default -50:50:1).")
    ap.add_argument("--cum-N", default="5,10,20",
                    help="Comma-separated absolute frame windows for cumulative fractions (default '10,20').")
    ap.add_argument("--write-event-times", action="store_true",
                    help="Also write raw per-event times (one row per rearranging bond).")

    args = ap.parse_args()

    root = Path(args.root)
    outdir = Path(args.out); outdir.mkdir(parents=True, exist_ok=True)

    print(f"[info] Loading IRC frames from: {root}")
    U_seq, V_seq, AM_seq, labels, ts_idx = load_irc_frames(root)
    print(f"[info] Frames: {len(U_seq)}, Atoms: {len(labels)}, TS frame index: {ts_idx}")

    # Mechanism classification (concerted vs sequential) from V-sequence
    mech = _classify_concerted_sequential(V_seq, ts_idx=ts_idx, window=args.window, v_min=args.event_thresh)
    _write_mechanism_summary(outdir, mech, ts_idx=ts_idx, window=args.window, v_min=args.event_thresh)
    print(f"[mech] label={mech['label']}  S={mech['synchrony_index']:.3f}  "
          f"skew(break-form)={mech['skew_break_minus_form'] if mech['skew_break_minus_form'] is not None else 'NA'}  "
          f"events={mech['n_events']}  within±{args.window}={mech['within_ts_frac']:.2f}")

    # --- TS-centered timing histograms + cumulative fractions ---
    try:
        edges, centers = _parse_bins(args.hist_bins)
        histo = _compute_ts_histograms(mech["events"], edges)
        Ns = [int(x) for x in args.cum_N.split(",") if x.strip()]
        cum_rows = _compute_cumulative(mech["events"], Ns)
        _write_ts_hist_outputs(outdir, centers, histo, cum_rows)
        print(f"[mech] wrote ts_histograms.csv and ts_cumulative.csv  (bins={args.hist_bins}, cum={args.cum_N})")
    except Exception as e:
        print(f"[warn] histogram/cumulative generation failed: {e}")

    # Optional: raw per-event times for easy dataset aggregation
    if args.write_event_times:
        import csv
        with open(outdir / "event_times.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["i","j","kind","dist_to_ts","k_event","delta_bo"])
            for ev in mech["events"]:
                w.writerow([ev["i"], ev["j"], ev["kind"], ev["dist_to_ts"], ev["k_event"], f"{ev['delta_bo']:.6f}"])
        print("[mech] wrote event_times.csv")

    # Aggregate flows over TS window
    F, S_to_bond, S_from_bond = _aggregate_window_flows(U_seq, V_seq, AM_seq, ts_idx, args.window)

    # TRANSPORT Sankey
    nodes_T, links_T = _build_nodes_and_links_transport(F, labels, args.topK, args.min_frac)
    _write_csv_nodes_links(outdir, nodes_T, links_T, prefix="transport")
    html_T = outdir / "sankey_transport.html"
    ok_T = _try_plotly_sankey(html_T, nodes_T, links_T, title="TS-window electron transport")
    if ok_T:
        print(f"[ok] Wrote {html_T} and CSVs under {outdir}")

    # TWO-RAIL Sankey (transport + storage)
    nodes_B, links_B = _build_nodes_and_links_two_rail(F, S_to_bond, S_from_bond, labels, args.topK, args.min_frac)
    _write_csv_nodes_links(outdir, nodes_B, links_B, prefix="two_rail")
    html_B = outdir / "sankey_two_rail.html"
    ok_B = _try_plotly_sankey(html_B, nodes_B, links_B, title="TS-window transport + bond storage")
    if ok_B:
        print(f"[ok] Wrote {html_B} and CSVs under {outdir}")

    print("[done]")

if __name__ == "__main__":
    main()

