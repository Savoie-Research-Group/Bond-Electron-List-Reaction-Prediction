#!/usr/bin/env python3
"""
build_panel_b_real.py
=====================

Build Figure 3 Panel B from real Neo4j Cypher exports.

INPUTS (in current directory or passed via --nodes / --edges):
  pd_nodes.csv   columns: id, formula, degree
  pd_edges.csv   columns: src, dst, status      (status in {original, enumerated})

OUTPUTS (written to --outdir, default './fig3_real_outputs/'):
  pd_network_real.json         data blob (same schema as synthetic version)
  pd_network_real.svg          publication SVG (variant C, halo aesthetic)
  pd_network_real.png          high-res raster (2400 px wide)
  pd_network_real_interactive.html   standalone widget
  diagnostics.txt              full-graph + downsampled stats

USAGE:
  python build_panel_b_real.py
  python build_panel_b_real.py --hubs 200 --seed 7

REQUIREMENTS:
  pip install pandas networkx numpy cairosvg
"""

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import networkx as nx


# ---------------------------------------------------------------------------
# CSV loading — robust to common cypher-shell quirks
# ---------------------------------------------------------------------------

def load_csv_robust(path, expected_cols):
    """
    cypher-shell --format plain produces CSV with spaces around commas,
    so column names come out as ' formula' instead of 'formula'.
    Strip whitespace from headers and values, plus surrounding quotes from values.
    """
    df = pd.read_csv(path, skipinitialspace=True)
    df.columns = [c.strip() for c in df.columns]
    # Strip whitespace and surrounding quotes from any string columns
    for col in df.columns:
        if df[col].dtype == object:
            df[col] = df[col].astype(str).str.strip().str.strip('"')
    missing = [c for c in expected_cols if c not in df.columns]
    if missing:
        sys.exit(f"ERROR: {path} is missing columns {missing}. Got: {list(df.columns)}")
    return df


# ---------------------------------------------------------------------------
# Graph construction
# ---------------------------------------------------------------------------

def build_graph(nodes_df, edges_df):
    """
    Build an undirected networkx graph. If an edge appears in both directions
    or with multiple statuses, prefer "enumerated" (matches paper definition:
    a reaction is enumerated if ANY report has R1-Enumerated status).
    """
    G = nx.Graph()

    # Add nodes with degree as attribute (not the same as networkx degree —
    # this is the *true* degree in the full Pd subgraph from Neo4j)
    for _, row in nodes_df.iterrows():
        G.add_node(row["id"], deg=int(row["degree"]), formula=row.get("formula", ""))

    # Add edges, dedup by (sorted_pair). Prefer "enumerated" when there's a tie.
    seen = {}
    skipped_self = 0
    skipped_missing = 0
    for _, row in edges_df.iterrows():
        u, v = row["src"], row["dst"]
        if u == v:
            skipped_self += 1
            continue
        if u not in G.nodes or v not in G.nodes:
            skipped_missing += 1
            continue
        key = tuple(sorted((u, v)))
        new_status = row["status"]
        if key in seen:
            # Promote to enumerated if either direction is enumerated
            if seen[key] == "original" and new_status == "enumerated":
                seen[key] = "enumerated"
        else:
            seen[key] = new_status

    for (u, v), status in seen.items():
        G.add_edge(u, v, status=status)

    return G, {"skipped_self_loops": skipped_self,
               "skipped_missing_endpoint": skipped_missing,
               "edges_after_dedup": G.number_of_edges()}


# ---------------------------------------------------------------------------
# Downsample: top-N hubs + their neighbors
# ---------------------------------------------------------------------------

def downsample_hubs_and_neighbors(G, n_hubs=200, max_nodes=2500, restrict_to_gcc=True):
    """
    Pick top N molecules by their *original Neo4j degree* (the 'deg' attribute,
    which reflects the full Pd subgraph), then take their neighbors in G.
    Cap the result at max_nodes to keep the figure renderable.

    If restrict_to_gcc=True, restrict to the giant connected component of G
    BEFORE selecting hubs — this prevents the figure from fragmenting into
    a starburst of disconnected stars.
    """
    if restrict_to_gcc and G.number_of_nodes() > 0:
        components = sorted(nx.connected_components(G), key=len, reverse=True)
        gcc = components[0]
        G_gcc = G.subgraph(gcc).copy()
        gcc_info = {
            "full_components": len(components),
            "gcc_nodes": len(gcc),
            "gcc_pct_of_full": 100 * len(gcc) / G.number_of_nodes(),
        }
        G = G_gcc
    else:
        gcc_info = {}

    # Sort nodes by their original degree (descending)
    nodes_by_deg = sorted(G.nodes, key=lambda n: G.nodes[n]["deg"], reverse=True)
    hub_set = set(nodes_by_deg[:n_hubs])

    # Add all immediate neighbors of hubs
    keep = set(hub_set)
    for h in hub_set:
        keep.update(G.neighbors(h))

    # If the set is too big, drop lowest-degree nodes from the *neighbor* tier
    # (never drop hubs themselves)
    if len(keep) > max_nodes:
        non_hub_neighbors = sorted(
            keep - hub_set,
            key=lambda n: G.nodes[n]["deg"],
            reverse=True
        )
        room = max_nodes - len(hub_set)
        keep = hub_set | set(non_hub_neighbors[:room])

    H = G.subgraph(keep).copy()

    # The downsampled subgraph might itself be disconnected — keep only the GCC
    if H.number_of_nodes() > 0:
        h_components = sorted(nx.connected_components(H), key=len, reverse=True)
        h_gcc = h_components[0]
        nodes_dropped = H.number_of_nodes() - len(h_gcc)
        H = H.subgraph(h_gcc).copy()
    else:
        nodes_dropped = 0

    return H, {"hubs_requested": n_hubs,
               "hubs_kept": len(hub_set & set(H.nodes)),
               "neighbors_added": len(H.nodes) - len(hub_set & set(H.nodes)),
               "downsampled_nodes": H.number_of_nodes(),
               "downsampled_edges": H.number_of_edges(),
               "post_sample_dropped": nodes_dropped,
               **gcc_info}


# ---------------------------------------------------------------------------
# Force-directed layout
# ---------------------------------------------------------------------------

def layout(H, W=680, Hh=520, margin=40, seed=7, iterations=300):
    """
    Layout the (now guaranteed connected) downsampled graph with spring_layout.
    The downsampling step ensures we're working with a single connected
    component, so we don't need the old GCC + sidebar logic.
    """
    n = H.number_of_nodes()
    if n == 0:
        sys.exit("ERROR: downsampled graph is empty")

    pos = nx.spring_layout(
        H,
        k=1.2 / math.sqrt(n),
        iterations=iterations,
        seed=seed,
    )
    xs = np.array([p[0] for p in pos.values()])
    ys = np.array([p[1] for p in pos.values()])
    xs = (xs - xs.min()) / (xs.max() - xs.min() + 1e-9)
    ys = (ys - ys.min()) / (ys.max() - ys.min() + 1e-9)

    out = {}
    for i, n_id in enumerate(H.nodes()):
        x = margin + xs[i] * (W - 2 * margin)
        y = margin + ys[i] * (Hh - 2 * margin)
        out[n_id] = (round(float(x), 2), round(float(y), 2))
    return out


# ---------------------------------------------------------------------------
# Build JSON blob (matches synthetic schema for drop-in compatibility)
# ---------------------------------------------------------------------------

def build_json_blob(H, pos, W=680, Hh=520):
    # Stable integer IDs (the renderer treats them opaquely)
    id_map = {old: i for i, old in enumerate(H.nodes())}

    nodes = [
        {
            "id": id_map[n],
            "x": pos[n][0],
            "y": pos[n][1],
            "deg": int(H.nodes[n]["deg"]),
            "status": "neutral",
        }
        for n in H.nodes()
    ]

    edges_orig = [[id_map[u], id_map[v]] for u, v, d in H.edges(data=True)
                  if d["status"] == "original"]
    edges_enum = [[id_map[u], id_map[v]] for u, v, d in H.edges(data=True)
                  if d["status"] == "enumerated"]

    return {
        "nodes": nodes,
        "edges_orig": edges_orig,
        "edges_enum": edges_enum,
        "meta": {
            "W": W, "H": Hh,
            "n_nodes": len(nodes),
            "n_orig_edges": len(edges_orig),
            "n_enum_edges": len(edges_enum),
        },
    }


# ---------------------------------------------------------------------------
# SVG renderer (variant C, halo aesthetic)
# ---------------------------------------------------------------------------

def render_svg(data, path):
    W, Hh = data["meta"]["W"], data["meta"]["H"]
    nodes = {n["id"]: n for n in data["nodes"]}

    ORIG_STROKE = "#3B6D11"
    ENUM_STROKE = "#BA7517"
    NODE_FILL = "#B5D4F4"
    NODE_STROKE = "#185FA5"

    def node_radius(deg):
        # Long-tail compression: real Pd hubs go to 17,000+ degree.
        # Use log-then-sqrt to keep tiny degrees ~3px and the biggest hub ~12px,
        # rather than letting the max blow up to >100px and eat the canvas.
        import math as _m
        return 2.0 + 1.6 * _m.sqrt(_m.log1p(deg))

    parts = []
    parts.append(f'<svg xmlns="http://www.w3.org/2000/svg" width="100%" '
                 f'viewBox="0 0 {W} {Hh + 70}" role="img">')
    parts.append("<title>Pd-catalyzed reaction network: Original vs Enumerated coverage</title>")
    parts.append(f'<desc>Force-directed layout of {len(nodes)} Pd-containing molecules connected by '
                 f'{data["meta"]["n_orig_edges"] + data["meta"]["n_enum_edges"]} elementary reactions. '
                 f'Amber edges have at least one BEL-LLM-enumerated report; green edges are '
                 f'literature-original only.</desc>')

    # Original underlay (literature scaffold)
    parts.append('<g stroke-linecap="round" opacity="0.85">')
    for u, v in data["edges_orig"]:
        a, b = nodes[u], nodes[v]
        parts.append(f'<line x1="{a["x"]}" y1="{a["y"]}" x2="{b["x"]}" y2="{b["y"]}" '
                     f'stroke="{ORIG_STROKE}" stroke-width="0.7"/>')
    parts.append("</g>")

    # Enumerated multi-pass halo (background glow + sharper line)
    for op, w in [(0.15, 2.5), (0.35, 1.2), (0.55, 0.5)]:
        parts.append(f'<g stroke-linecap="round" opacity="{op}">')
        for u, v in data["edges_enum"]:
            a, b = nodes[u], nodes[v]
            parts.append(f'<line x1="{a["x"]}" y1="{a["y"]}" x2="{b["x"]}" y2="{b["y"]}" '
                         f'stroke="{ENUM_STROKE}" stroke-width="{w}"/>')
        parts.append("</g>")

    # Nodes
    parts.append("<g>")
    for n in data["nodes"]:
        r = node_radius(n["deg"])
        parts.append(f'<circle cx="{n["x"]}" cy="{n["y"]}" r="{r:.2f}" '
                     f'fill="{NODE_FILL}" stroke="{NODE_STROKE}" stroke-width="0.5"/>')
    parts.append("</g>")

    # Legend
    ly = Hh + 30
    parts.append(f'<line x1="40" y1="{ly}" x2="70" y2="{ly}" stroke="{ENUM_STROKE}" '
                 f'stroke-width="2" opacity="0.7"/>')
    parts.append(f'<text font-family="sans-serif" font-size="12" x="78" y="{ly + 4}">'
                 f'Reactions with BEL-LLM enumerated reports '
                 f'(n = {data["meta"]["n_enum_edges"]:,})</text>')
    parts.append(f'<line x1="40" y1="{ly + 22}" x2="70" y2="{ly + 22}" stroke="{ORIG_STROKE}" '
                 f'stroke-width="2"/>')
    parts.append(f'<text font-family="sans-serif" font-size="12" x="78" y="{ly + 26}">'
                 f'Literature-original only '
                 f'(n = {data["meta"]["n_orig_edges"]:,})</text>')

    parts.append("</svg>")
    Path(path).write_text("\n".join(parts))


# ---------------------------------------------------------------------------
# Interactive HTML (data inlined)
# ---------------------------------------------------------------------------

INTERACTIVE_TEMPLATE = r'''<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Pd reaction network — BEL-LLM</title>
<style>
  body { font-family: -apple-system, system-ui, sans-serif; margin: 24px; max-width: 720px; }
  .kg-controls { display: flex; align-items: center; gap: 14px; padding: 8px 0 12px; font-size: 13px; }
  .kg-controls label { display: flex; align-items: center; gap: 6px; cursor: pointer; }
  .kg-controls button { background: #f5f5f5; border: 1px solid #ddd; padding: 4px 10px; border-radius: 6px; font-size: 12px; cursor: pointer; }
  .kg-stats { font-size: 12px; color: #888; margin-left: auto; }
  .kg-canvas { position: relative; border: 1px solid #ddd; border-radius: 6px; background: white; }
  .kg-tip { position: absolute; pointer-events: none; background: white; border: 1px solid #ccc; border-radius: 6px; padding: 6px 10px; font-size: 12px; opacity: 0; transition: opacity .12s; white-space: nowrap; }
  .kg-tip.on { opacity: 1; }
  .kg-legend { display: flex; gap: 18px; padding: 10px 0; font-size: 12px; color: #666; flex-wrap: wrap; }
  .kg-legend .swatch { display: inline-block; width: 22px; height: 2px; margin-right: 6px; vertical-align: middle; }
</style>
</head>
<body>
  <h2 style="margin:0 0 6px 0;font-size:16px;">Pd reaction network (real data)</h2>
  <div class="kg-controls">
    <label><input type="checkbox" id="kg-orig" checked> Original only</label>
    <label><input type="checkbox" id="kg-enum" checked> Enumerated</label>
    <button id="kg-reset">Reset view</button>
    <span class="kg-stats" id="kg-stats">loading...</span>
  </div>
  <div class="kg-canvas" id="kg-canvas" style="height:560px;">
    <canvas id="kg-cv"></canvas>
    <div class="kg-tip" id="kg-tip"></div>
  </div>
  <div class="kg-legend">
    <span><span class="swatch" style="background:#BA7517"></span>Reactions with BEL-LLM enumerated reports</span>
    <span><span class="swatch" style="background:#3B6D11"></span>Literature-original only</span>
    <span style="color:#999">Hover: highlight neighborhood &middot; scroll: zoom &middot; drag: pan</span>
  </div>
<script>
const DATA = __DATA_BLOB__;

(function() {
  const COLORS = { orig:"#3B6D11", enum_:"#BA7517", node:"#B5D4F4", nodeStroke:"#185FA5", dim:"rgba(180,178,169,0.22)" };
  const data = DATA, nodes = data.nodes;
  const nodeById = new Map(nodes.map(n => [n.id, n]));
  const W0 = data.meta.W, H0 = data.meta.H;
  const adj = new Map();
  for (const n of nodes) adj.set(n.id, new Set());
  for (const [u,v] of data.edges_orig) { adj.get(u).add(v); adj.get(v).add(u); }
  for (const [u,v] of data.edges_enum) { adj.get(u).add(v); adj.get(v).add(u); }
  const canvas = document.getElementById("kg-cv");
  const ctx = canvas.getContext("2d");
  const wrap = document.getElementById("kg-canvas");
  const tip = document.getElementById("kg-tip");
  const state = { cw:0, ch:0, scale:1, tx:0, ty:0, hover:null, showOrig:true, showEnum:true };
  function fit() { const pad=24; const sx=(state.cw-2*pad)/W0, sy=(state.ch-2*pad)/H0;
    state.scale=Math.min(sx,sy); state.tx=(state.cw-W0*state.scale)/2; state.ty=(state.ch-H0*state.scale)/2; }
  function toScreen(x,y){return [x*state.scale+state.tx, y*state.scale+state.ty];}
  function toData(sx,sy){return [(sx-state.tx)/state.scale, (sy-state.ty)/state.scale];}
  function nr(d){return 2.0+1.6*Math.sqrt(Math.log1p(d));}
  function resize() { const r=wrap.getBoundingClientRect(); const dpr=devicePixelRatio||1;
    canvas.width=r.width*dpr; canvas.height=r.height*dpr; canvas.style.width=r.width+"px"; canvas.style.height=r.height+"px";
    ctx.setTransform(dpr,0,0,dpr,0,0); state.cw=r.width; state.ch=r.height; fit(); draw(); }
  function drawPass(edges, color, alpha, lw, hov) {
    ctx.strokeStyle=color; ctx.lineWidth=lw; ctx.lineCap="round"; ctx.globalAlpha=alpha; ctx.beginPath();
    for (const [u,v] of edges) {
      if (hov && !(hov.has(u) && hov.has(v))) continue;
      const a=nodeById.get(u), b=nodeById.get(v);
      const [ax,ay]=toScreen(a.x,a.y), [bx,by]=toScreen(b.x,b.y);
      ctx.moveTo(ax,ay); ctx.lineTo(bx,by);
    }
    ctx.stroke();
  }
  function drawDim(edges, hov) {
    if (!hov) return;
    ctx.strokeStyle=COLORS.dim; ctx.lineWidth=0.5; ctx.globalAlpha=1; ctx.beginPath();
    for (const [u,v] of edges) {
      if (hov.has(u) && hov.has(v)) continue;
      const a=nodeById.get(u), b=nodeById.get(v);
      const [ax,ay]=toScreen(a.x,a.y), [bx,by]=toScreen(b.x,b.y);
      ctx.moveTo(ax,ay); ctx.lineTo(bx,by);
    }
    ctx.stroke();
  }
  function draw() {
    ctx.clearRect(0,0,state.cw,state.ch);
    const hov = state.hover ? new Set([state.hover.id, ...adj.get(state.hover.id)]) : null;
    const s = Math.sqrt(state.scale);
    if (state.showOrig) drawPass(data.edges_orig, COLORS.orig, 0.85, 0.7*s, hov);
    if (state.showEnum) {
      drawDim(data.edges_enum, hov);
      drawPass(data.edges_enum, COLORS.enum_, 0.15, 2.5*s, hov);
      drawPass(data.edges_enum, COLORS.enum_, 0.35, 1.2*s, hov);
      drawPass(data.edges_enum, COLORS.enum_, 0.55, 0.5*s, hov);
    }
    ctx.globalAlpha=1;
    for (const n of nodes) {
      const [sx,sy]=toScreen(n.x,n.y);
      const r=nr(n.deg)*s;
      const active = !hov || hov.has(n.id);
      ctx.beginPath(); ctx.arc(sx,sy,r,0,Math.PI*2);
      ctx.fillStyle=active?COLORS.node:"rgba(181,212,244,0.25)"; ctx.fill();
      ctx.strokeStyle=active?COLORS.nodeStroke:"rgba(24,95,165,0.3)"; ctx.lineWidth=0.5; ctx.stroke();
    }
    if (state.hover) {
      const [sx,sy]=toScreen(state.hover.x,state.hover.y);
      const r=nr(state.hover.deg)*s+2;
      ctx.beginPath(); ctx.arc(sx,sy,r,0,Math.PI*2);
      ctx.strokeStyle="#712B13"; ctx.lineWidth=1.5; ctx.stroke();
    }
  }
  function pick(sx, sy) {
    let best=null, bestD2=36;
    const s=Math.sqrt(state.scale);
    for (const n of nodes) {
      const [nx,ny]=toScreen(n.x,n.y);
      const dx=nx-sx, dy=ny-sy, d2=dx*dx+dy*dy;
      const rpx=Math.max(4, nr(n.deg)*s);
      if (d2 < rpx*rpx + 9 && d2 < bestD2) { best=n; bestD2=d2; }
    }
    return best;
  }
  let dragging=false, dragStart=null, origT=null;
  canvas.addEventListener("mousedown", e => { dragging=true; dragStart=[e.offsetX,e.offsetY]; origT=[state.tx,state.ty]; });
  window.addEventListener("mouseup", () => { dragging=false; });
  canvas.addEventListener("mousemove", e => {
    if (dragging) {
      state.tx=origT[0]+(e.offsetX-dragStart[0]); state.ty=origT[1]+(e.offsetY-dragStart[1]);
      draw(); tip.classList.remove("on"); return;
    }
    const n = pick(e.offsetX, e.offsetY);
    if (n !== state.hover) { state.hover=n; draw(); }
    if (n) {
      tip.innerHTML = "<strong>Molecule "+n.id+"</strong><br>degree "+n.deg+" &middot; "+adj.get(n.id).size+" neighbors";
      tip.style.left=(e.offsetX+12)+"px"; tip.style.top=(e.offsetY+12)+"px";
      tip.classList.add("on");
    } else tip.classList.remove("on");
  });
  canvas.addEventListener("mouseleave", () => { state.hover=null; tip.classList.remove("on"); draw(); });
  canvas.addEventListener("wheel", e => {
    e.preventDefault();
    const f = e.deltaY < 0 ? 1.15 : 1/1.15;
    const [dx,dy]=toData(e.offsetX,e.offsetY);
    state.scale = Math.max(0.3, Math.min(12, state.scale*f));
    state.tx = e.offsetX - dx*state.scale; state.ty = e.offsetY - dy*state.scale;
    draw();
  }, { passive:false });
  document.getElementById("kg-orig").addEventListener("change", e => { state.showOrig=e.target.checked; draw(); });
  document.getElementById("kg-enum").addEventListener("change", e => { state.showEnum=e.target.checked; draw(); });
  document.getElementById("kg-reset").addEventListener("click", () => { fit(); draw(); });
  document.getElementById("kg-stats").textContent =
    nodes.length.toLocaleString()+" molecules \u00b7 "+
    (data.edges_orig.length+data.edges_enum.length).toLocaleString()+" reactions (Pd subset, downsampled)";
  window.addEventListener("resize", resize);
  resize();
})();
</script>
</body>
</html>'''


def write_interactive(data, path):
    blob = json.dumps(data, separators=(",", ":"))
    Path(path).write_text(INTERACTIVE_TEMPLATE.replace("__DATA_BLOB__", blob))


# ---------------------------------------------------------------------------
# Diagnostics
# ---------------------------------------------------------------------------

def write_diagnostics(path, full_stats, ds_stats, data, full_edge_counts):
    lines = []
    lines.append("=== Full Pd subgraph (from Cypher exports) ===")
    lines.append(f"Nodes loaded:                {full_stats['n_nodes']:,}")
    lines.append(f"Edges loaded (raw):          {full_stats['n_edges_raw']:,}")
    lines.append(f"Skipped self-loops:          {full_stats.get('skipped_self_loops', 0):,}")
    lines.append(f"Skipped (missing endpoint):  {full_stats.get('skipped_missing_endpoint', 0):,}")
    if full_stats['n_edges_raw'] > 0:
        miss_pct = 100 * full_stats.get('skipped_missing_endpoint', 0) / full_stats['n_edges_raw']
        if miss_pct > 5:
            lines.append(f"  WARNING: {miss_pct:.1f}% of edges have missing endpoints — consider broader nodes query")
    lines.append("")
    lines.append("--- Full graph edge status counts (after dedup) ---")
    lines.append(f"Original-only:  {full_edge_counts['original']:,}")
    lines.append(f"Enumerated:     {full_edge_counts['enumerated']:,}")
    if full_edge_counts['original'] + full_edge_counts['enumerated'] > 0:
        total = full_edge_counts['original'] + full_edge_counts['enumerated']
        lines.append(f"Enumerated %:   {100*full_edge_counts['enumerated']/total:.1f}% (paper reports 64.9%)")
    lines.append("")
    if 'gcc_nodes' in ds_stats:
        lines.append("--- Full graph connectivity ---")
        lines.append(f"Connected components in full graph:  {ds_stats['full_components']:,}")
        lines.append(f"Giant component (GCC):               {ds_stats['gcc_nodes']:,} nodes "
                     f"({ds_stats['gcc_pct_of_full']:.1f}% of full graph)")
        lines.append("")
    lines.append("=== Downsampled subgraph (used for figure) ===")
    lines.append(f"Hubs requested:               {ds_stats['hubs_requested']}")
    lines.append(f"Hubs kept (after GCC trim):   {ds_stats['hubs_kept']}")
    lines.append(f"Neighbors added:              {ds_stats['neighbors_added']}")
    if 'post_sample_dropped' in ds_stats and ds_stats['post_sample_dropped'] > 0:
        lines.append(f"Dropped (disconnected):       {ds_stats['post_sample_dropped']}")
    lines.append(f"Final node count:             {data['meta']['n_nodes']:,}")
    lines.append(f"Final edge count:             {data['meta']['n_orig_edges'] + data['meta']['n_enum_edges']:,}")
    lines.append(f"  - Original-only:            {data['meta']['n_orig_edges']:,}")
    lines.append(f"  - Enumerated:               {data['meta']['n_enum_edges']:,}")
    if data['meta']['n_orig_edges'] + data['meta']['n_enum_edges'] > 0:
        total = data['meta']['n_orig_edges'] + data['meta']['n_enum_edges']
        lines.append(f"  - Enumerated %:             {100*data['meta']['n_enum_edges']/total:.1f}%")
    lines.append("")
    degs = [n["deg"] for n in data["nodes"]]
    lines.append("--- Degree distribution (downsampled) ---")
    lines.append(f"Min: {min(degs)}, Max: {max(degs)}, Mean: {np.mean(degs):.1f}, Median: {np.median(degs):.0f}")
    Path(path).write_text("\n".join(lines))


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nodes", default="pd_nodes.csv")
    ap.add_argument("--edges", default="pd_edges.csv")
    ap.add_argument("--outdir", default="fig3_real_outputs")
    ap.add_argument("--hubs", type=int, default=200, help="Number of hub molecules to seed downsample")
    ap.add_argument("--max-nodes", type=int, default=2500)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--no-png", action="store_true", help="Skip PNG rasterization (no cairosvg needed)")
    args = ap.parse_args()

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    print(f"Loading {args.nodes} ...")
    nodes_df = load_csv_robust(args.nodes, ["id", "degree"])
    print(f"  {len(nodes_df):,} node rows")

    print(f"Loading {args.edges} ...")
    edges_df = load_csv_robust(args.edges, ["src", "dst", "status"])
    print(f"  {len(edges_df):,} edge rows")

    bad_status = edges_df[~edges_df["status"].isin(["original", "enumerated"])]
    if len(bad_status):
        print(f"  WARNING: {len(bad_status)} edges have unexpected status values: "
              f"{bad_status['status'].unique()[:5]}")

    print("Building full graph ...")
    G, edge_stats = build_graph(nodes_df, edges_df)
    full_edge_counts = {"original": 0, "enumerated": 0}
    for _, _, d in G.edges(data=True):
        full_edge_counts[d["status"]] = full_edge_counts.get(d["status"], 0) + 1
    print(f"  Full graph: {G.number_of_nodes():,} nodes, {G.number_of_edges():,} edges")
    print(f"  Original: {full_edge_counts['original']:,}, "
          f"Enumerated: {full_edge_counts['enumerated']:,}")
    full_stats = {"n_nodes": G.number_of_nodes(),
                  "n_edges_raw": len(edges_df),
                  **edge_stats}

    print(f"Downsampling to top {args.hubs} hubs + neighbors (cap {args.max_nodes}) ...")
    H, ds_stats = downsample_hubs_and_neighbors(G, n_hubs=args.hubs, max_nodes=args.max_nodes)
    if 'gcc_nodes' in ds_stats:
        print(f"  Full graph GCC: {ds_stats['gcc_nodes']:,} nodes "
              f"({ds_stats['gcc_pct_of_full']:.1f}% of full graph, "
              f"{ds_stats['full_components']:,} components total)")
    print(f"  Downsampled (connected): {H.number_of_nodes():,} nodes, "
          f"{H.number_of_edges():,} edges")
    if ds_stats.get('post_sample_dropped', 0) > 0:
        print(f"  Note: dropped {ds_stats['post_sample_dropped']} nodes that became "
              f"disconnected after downsampling")

    print(f"Computing layout (spring, seed={args.seed}, 300 iter) ...")
    pos = layout(H, seed=args.seed)

    print("Building JSON blob ...")
    data = build_json_blob(H, pos)

    json_path = outdir / "pd_network_real.json"
    Path(json_path).write_text(json.dumps(data, separators=(",", ":")))
    print(f"  -> {json_path} ({Path(json_path).stat().st_size:,} bytes)")

    svg_path = outdir / "pd_network_real.svg"
    render_svg(data, svg_path)
    print(f"  -> {svg_path} ({Path(svg_path).stat().st_size:,} bytes)")

    if not args.no_png:
        try:
            import cairosvg
            png_path = outdir / "pd_network_real.png"
            cairosvg.svg2png(url=str(svg_path), write_to=str(png_path), output_width=2400)
            print(f"  -> {png_path} ({Path(png_path).stat().st_size:,} bytes)")
        except ImportError:
            print("  (cairosvg not installed; skipping PNG. pip install cairosvg)")

    html_path = outdir / "pd_network_real_interactive.html"
    write_interactive(data, html_path)
    print(f"  -> {html_path} ({Path(html_path).stat().st_size:,} bytes)")

    diag_path = outdir / "diagnostics.txt"
    write_diagnostics(diag_path, full_stats, ds_stats, data, full_edge_counts)
    print(f"  -> {diag_path}")
    print()
    print("Done. Inspect diagnostics.txt first, then open the SVG.")


if __name__ == "__main__":
    main()
