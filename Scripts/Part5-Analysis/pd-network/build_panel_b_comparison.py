#!/usr/bin/env python3
"""
build_panel_b_comparison.py
============================

Generate a side-by-side two-panel comparison from an existing pd_network_real.json:

  Left panel:  Literature-original-only edges (green)
  Right panel: R1-Enumeration-only edges (amber)

Both panels share the SAME node positions (computed from the combined graph),
so a reader can directly compare which regions are present in each. Nodes that
have no edges in a given panel still appear (as isolated dots), making the
"completion" story visually obvious.

USAGE:
  python build_panel_b_comparison.py
  python build_panel_b_comparison.py --json fig3/pd_network_real.json --outdir fig3/
  python build_panel_b_comparison.py --relayout --seed 13   # recompute layout
  python build_panel_b_comparison.py --hide-isolated         # filter Option C

REQUIREMENTS:
  pip install numpy networkx cairosvg
"""

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import networkx as nx


# ---------------------------------------------------------------------------
# Layout (optional re-layout from combined graph)
# ---------------------------------------------------------------------------

def relayout_combined(data, W=680, Hh=520, margin=40, seed=7, iterations=300):
    """Recompute positions using the combined (orig + enum) graph."""
    G = nx.Graph()
    for n in data["nodes"]:
        G.add_node(n["id"], deg=n["deg"])
    for u, v in data["edges_orig"]:
        G.add_edge(u, v)
    for u, v in data["edges_enum"]:
        G.add_edge(u, v)
    n = G.number_of_nodes()
    pos = nx.spring_layout(G, k=1.2 / math.sqrt(n), iterations=iterations, seed=seed)
    xs = np.array([p[0] for p in pos.values()])
    ys = np.array([p[1] for p in pos.values()])
    xs = (xs - xs.min()) / (xs.max() - xs.min() + 1e-9)
    ys = (ys - ys.min()) / (ys.max() - ys.min() + 1e-9)
    for i, n_id in enumerate(G.nodes()):
        x = margin + xs[i] * (W - 2 * margin)
        y = margin + ys[i] * (Hh - 2 * margin)
        for nrec in data["nodes"]:
            if nrec["id"] == n_id:
                nrec["x"] = round(float(x), 2)
                nrec["y"] = round(float(y), 2)
                break
    # Also rebuild from positions list — the loop above is O(N^2), so do it
    # smarter for large graphs:
    by_id = {n["id"]: n for n in data["nodes"]}
    for n_id, (x, y) in pos.items():
        # Already mutated above; this is a no-op but explicit
        pass
    # Faster path:
    nodes_by_id = {n["id"]: n for n in data["nodes"]}
    for i, n_id in enumerate(G.nodes()):
        nodes_by_id[n_id]["x"] = round(float(margin + xs[i] * (W - 2 * margin)), 2)
        nodes_by_id[n_id]["y"] = round(float(margin + ys[i] * (Hh - 2 * margin)), 2)
    return data


# ---------------------------------------------------------------------------
# Node radius (matches main pipeline)
# ---------------------------------------------------------------------------

def node_radius(deg):
    return 2.0 + 1.6 * math.sqrt(math.log1p(deg))


# ---------------------------------------------------------------------------
# Build per-panel node activity (which nodes have edges in this panel)
# ---------------------------------------------------------------------------

def compute_active_nodes(edges):
    active = set()
    for u, v in edges:
        active.add(u)
        active.add(v)
    return active


# ---------------------------------------------------------------------------
# SVG renderer for a single panel
# ---------------------------------------------------------------------------

def render_panel(data, edges, edge_color, panel_label, panel_subtitle,
                 panel_x_offset, panel_w, panel_h, hide_isolated=False):
    """
    Render one panel as a list of SVG element strings.
    panel_x_offset: where this panel starts in the combined SVG canvas.
    """
    nodes = {n["id"]: n for n in data["nodes"]}
    active = compute_active_nodes(edges)
    NODE_FILL = "#B5D4F4"
    NODE_STROKE = "#185FA5"
    DIM_FILL = "#E8E8E4"
    DIM_STROKE = "#C5C3BA"

    parts = []

    # Panel border + subtle background
    parts.append(f'<rect x="{panel_x_offset}" y="0" width="{panel_w}" height="{panel_h}" '
                 f'fill="#FCFCFB" stroke="#D3D1C7" stroke-width="0.5"/>')

    # Panel header
    parts.append(f'<text font-family="sans-serif" font-size="13" font-weight="600" '
                 f'fill="#2C2C2A" x="{panel_x_offset + 16}" y="20">{panel_label}</text>')
    parts.append(f'<text font-family="sans-serif" font-size="11" fill="#888780" '
                 f'x="{panel_x_offset + 16}" y="36">{panel_subtitle}</text>')

    # Edge layer (with halo for the amber panel — single line for green)
    if edge_color == "#BA7517":  # amber halo
        for op, w in [(0.15, 2.5), (0.35, 1.2), (0.55, 0.5)]:
            parts.append(f'<g stroke-linecap="round" opacity="{op}">')
            for u, v in edges:
                a, b = nodes[u], nodes[v]
                x1 = a["x"] + panel_x_offset
                x2 = b["x"] + panel_x_offset
                parts.append(f'<line x1="{x1:.1f}" y1="{a["y"]:.1f}" '
                             f'x2="{x2:.1f}" y2="{b["y"]:.1f}" '
                             f'stroke="{edge_color}" stroke-width="{w}"/>')
            parts.append("</g>")
    else:  # green — single line
        parts.append('<g stroke-linecap="round" opacity="0.85">')
        for u, v in edges:
            a, b = nodes[u], nodes[v]
            x1 = a["x"] + panel_x_offset
            x2 = b["x"] + panel_x_offset
            parts.append(f'<line x1="{x1:.1f}" y1="{a["y"]:.1f}" '
                         f'x2="{x2:.1f}" y2="{b["y"]:.1f}" '
                         f'stroke="{edge_color}" stroke-width="0.8"/>')
        parts.append("</g>")

    # Nodes — active in dark blue, inactive (isolated in this panel) in dim gray
    parts.append("<g>")
    for n in data["nodes"]:
        is_active = n["id"] in active
        if not is_active and hide_isolated:
            continue
        r = node_radius(n["deg"])
        x = n["x"] + panel_x_offset
        if is_active:
            fill, stroke, sw = NODE_FILL, NODE_STROKE, 0.5
        else:
            # Isolated nodes — small, dim, no stroke
            r = max(1.0, r * 0.5)
            fill, stroke, sw = DIM_FILL, DIM_STROKE, 0.3
        parts.append(f'<circle cx="{x:.1f}" cy="{n["y"]:.1f}" r="{r:.2f}" '
                     f'fill="{fill}" stroke="{stroke}" stroke-width="{sw}"/>')
    parts.append("</g>")

    # Per-panel stats badge (bottom-left of panel)
    n_active = len(active)
    n_isolated = len(data["nodes"]) - n_active
    badge_y = panel_h - 18
    parts.append(f'<text font-family="sans-serif" font-size="11" fill="#5F5E5A" '
                 f'x="{panel_x_offset + 16}" y="{badge_y}">'
                 f'{len(edges):,} edges · {n_active:,} connected · '
                 f'{n_isolated:,} isolated</text>')

    return parts


# ---------------------------------------------------------------------------
# Combined two-panel SVG
# ---------------------------------------------------------------------------

def render_comparison(data, outdir, hide_isolated=False, panel_w=680, panel_h=560):
    gap = 12  # space between the two panels
    legend_h = 50
    total_w = panel_w * 2 + gap
    total_h = panel_h + legend_h

    parts = []
    parts.append(f'<svg xmlns="http://www.w3.org/2000/svg" width="100%" '
                 f'viewBox="0 0 {total_w} {total_h}" role="img">')
    parts.append("<title>Pd reaction network: literature vs enumeration</title>")
    parts.append(f'<desc>Side-by-side comparison of the same {len(data["nodes"])} Pd-touching '
                 f'molecules. Left panel shows only literature-original reaction edges; '
                 f'right panel shows only BEL-LLM enumerated edges. Node positions are shared '
                 f'across panels so the same molecule appears at the same coordinates in both.</desc>')

    # Left panel — original
    left = render_panel(
        data, data["edges_orig"],
        edge_color="#3B6D11",
        panel_label="Literature-original only",
        panel_subtitle="Reactions reported in published Pd-catalysis papers",
        panel_x_offset=0,
        panel_w=panel_w,
        panel_h=panel_h,
        hide_isolated=hide_isolated,
    )
    parts.extend(left)

    # Right panel — enumerated
    right = render_panel(
        data, data["edges_enum"],
        edge_color="#BA7517",
        panel_label="R1-Enumeration only",
        panel_subtitle="Reactions added by BEL-LLM enumeration",
        panel_x_offset=panel_w + gap,
        panel_w=panel_w,
        panel_h=panel_h,
        hide_isolated=hide_isolated,
    )
    parts.extend(right)

    # Bottom unified legend
    ly = panel_h + 24
    cx_node = 40
    parts.append(f'<circle cx="{cx_node}" cy="{ly - 4}" r="3" fill="#B5D4F4" '
                 f'stroke="#185FA5" stroke-width="0.5"/>')
    parts.append(f'<text font-family="sans-serif" font-size="11" fill="#5F5E5A" '
                 f'x="{cx_node + 12}" y="{ly}">connected molecule</text>')
    parts.append(f'<circle cx="{cx_node + 160}" cy="{ly - 4}" r="2" fill="#E8E8E4" '
                 f'stroke="#C5C3BA" stroke-width="0.3"/>')
    parts.append(f'<text font-family="sans-serif" font-size="11" fill="#888780" '
                 f'x="{cx_node + 172}" y="{ly}">isolated in this panel '
                 f'(connected only in the other)</text>')

    parts.append("</svg>")

    out_svg = Path(outdir) / "pd_network_comparison.svg"
    out_svg.write_text("\n".join(parts))

    try:
        import cairosvg
        out_png = Path(outdir) / "pd_network_comparison.png"
        cairosvg.svg2png(url=str(out_svg), write_to=str(out_png), output_width=2800)
        print(f"  -> {out_png}")
    except ImportError:
        print("  (cairosvg not installed; SVG only)")
        out_png = None

    print(f"  -> {out_svg}")
    return out_svg, out_png


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", default="fig3/pd_network_real.json",
                    help="Path to pd_network_real.json from build_panel_b_real.py")
    ap.add_argument("--outdir", default="fig3/")
    ap.add_argument("--relayout", action="store_true",
                    help="Recompute layout from combined graph (slower; only needed "
                         "if the existing layout looks bad)")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--hide-isolated", action="store_true",
                    help="Hide nodes that are isolated in a given panel (cleaner "
                         "visuals; loses the empty-region completion story)")
    args = ap.parse_args()

    json_path = Path(args.json)
    if not json_path.exists():
        sys.exit(f"ERROR: {json_path} not found. Run build_panel_b_real.py first.")

    print(f"Loading {json_path} ...")
    with open(json_path) as f:
        data = json.load(f)

    n_nodes = len(data["nodes"])
    n_orig = len(data["edges_orig"])
    n_enum = len(data["edges_enum"])
    print(f"  {n_nodes:,} nodes, {n_orig:,} original edges, {n_enum:,} enumerated edges")

    if args.relayout:
        print(f"Re-laying out from combined graph (seed={args.seed}) ...")
        data = relayout_combined(data, seed=args.seed)

    # Active node counts per panel
    active_orig = compute_active_nodes(data["edges_orig"])
    active_enum = compute_active_nodes(data["edges_enum"])
    print(f"  Nodes connected in literature-only panel:    {len(active_orig):,} "
          f"({100 * len(active_orig) / n_nodes:.1f}%)")
    print(f"  Nodes connected in enumeration-only panel:   {len(active_enum):,} "
          f"({100 * len(active_enum) / n_nodes:.1f}%)")
    print(f"  Nodes only reachable through enumeration:    "
          f"{len(active_enum - active_orig):,}")
    print(f"  Nodes only reachable through literature:     "
          f"{len(active_orig - active_enum):,}")

    Path(args.outdir).mkdir(parents=True, exist_ok=True)
    print("Rendering comparison ...")
    render_comparison(data, args.outdir, hide_isolated=args.hide_isolated)
    print("Done.")


if __name__ == "__main__":
    main()
