#!/usr/bin/env python3
"""
Average shortest-path collapse (small-world) on the full KG molecule network.

Same edge/projection/tagging as percolation_fullkg.py:
    (m1)-IS_REACTANT->rxn-YIELDS->(m2); lit = rxn w/ >=1 Original report,
    enum-only = rxn w/ only R1-Enumerated reports.

Two measurements, both via sampled BFS (paths defined only within components):

(A) SAME-PAIR COLLAPSE (the rigorous small-world claim):
    Sample source nodes from the LITERATURE-only giant component. For each, BFS in
    the lit-only graph AND in the full graph. For every target also in the lit-only
    GCC (so the pair is connected in BOTH graphs -> apples-to-apples), compare the
    distance before (lit) vs after (full). Does enumeration shortcut the path?

(B) GIANT-COMPONENT GEODESICS (context):
    Mean shortest path + effective (90th-pct) diameter within each graph's own GCC.

Pure stdlib; sampled BFS. A few minutes.
"""
import os
import csv, sys, random
from collections import defaultdict, deque

KG = os.path.join(os.environ.get("GOLDDIGR_DATA", "/path/to/zenodo-data"), "neo4j_csv")
N_SRC = 300          # BFS source samples
SEED  = 7
csv.field_size_limit(10**7)

# ---------------- molecule id map
mol_id = {}
def mid(h):
    i = mol_id.get(h)
    if i is None: i = len(mol_id); mol_id[h] = i
    return i

# ---------------- 1. reaction status
print("[1/5] reports ...", file=sys.stderr)
rep_stat = {}
with open(f"{KG}/reports.csv") as fh:
    r = csv.reader(fh); next(r)
    for row in r:
        if len(row) < 3: continue
        if row[2] == "Original": rep_stat[row[0]] = "O"
        elif row[2] == "R1-Enumerated": rep_stat[row[0]] = "R"
rxn_orig, rxn_r1 = set(), set()
with open(f"{KG}/has_report.csv") as fh:
    r = csv.reader(fh); next(r)
    for row in r:
        if len(row) < 2: continue
        st = rep_stat.get(row[1])
        if st == "O": rxn_orig.add(row[0])
        elif st == "R": rxn_r1.add(row[0])

# ---------------- 2. reactants / products
print("[2/5] is_reactant + yields ...", file=sys.stderr)
reactants = defaultdict(list)
with open(f"{KG}/is_reactant.csv") as fh:
    r = csv.reader(fh); next(r)
    for row in r:
        if len(row) < 2: continue
        reactants[row[1]].append(mid(row[0]))
products = defaultdict(list)
with open(f"{KG}/yields.csv") as fh:
    r = csv.reader(fh); next(r)
    for row in r:
        if len(row) < 2: continue
        products[row[0]].append(mid(row[1]))

# ---------------- 3. edges, tag lit vs enum-only
print("[3/5] edges ...", file=sys.stderr)
edge_lit = {}
for rxn in (set(reactants) | set(products)):
    is_lit = rxn in rxn_orig
    is_enum_only = (rxn in rxn_r1) and not is_lit
    if not (is_lit or is_enum_only): continue
    for a in reactants.get(rxn, ()):
        for b in products.get(rxn, ()):
            if a == b: continue
            key = (a, b) if a < b else (b, a)
            if is_lit: edge_lit[key] = True
            else:      edge_lit.setdefault(key, False)

# compact remap
remap = {}
def rid(x):
    i = remap.get(x)
    if i is None: i = len(remap); remap[x] = i
    return i
for a, b in edge_lit: rid(a); rid(b)
M = len(remap)

# adjacency: lit-only and full (undirected)
lit_adj  = [[] for _ in range(M)]
full_adj = [[] for _ in range(M)]
for (a, b), is_lit in edge_lit.items():
    ra, rb = remap[a], remap[b]
    full_adj[ra].append(rb); full_adj[rb].append(ra)
    if is_lit:
        lit_adj[ra].append(rb); lit_adj[rb].append(ra)
print(f"# nodes {M:,}  lit-edges {sum(v for v in edge_lit.values()):,}  "
      f"enum-edges {sum(1 for v in edge_lit.values() if not v):,}", file=sys.stderr)

# ---------------- BFS helpers
def bfs(adj, s, limit_nodes=None):
    """distances from s; optionally only over nodes in limit_nodes (a set/array of bools)."""
    dist = {s: 0}
    q = deque([s])
    while q:
        u = q.popleft(); du = dist[u]
        for v in adj[u]:
            if v not in dist:
                if limit_nodes is not None and not limit_nodes[v]: continue
                dist[v] = du + 1; q.append(v)
    return dist

def giant_component(adj):
    seen = [False]*M; best = []
    for s in range(M):
        if seen[s]:
            continue
        comp = []; q = deque([s]); seen[s] = True
        while q:
            u = q.popleft(); comp.append(u)
            for v in adj[u]:
                if not seen[v]: seen[v] = True; q.append(v)
        if len(comp) > len(best): best = comp
    return best

# ---------------- 4. identify giant components
print("[4/5] giant components ...", file=sys.stderr)
lit_gcc = giant_component(lit_adj)
full_gcc = giant_component(full_adj)
lit_gcc_set = [False]*M
for x in lit_gcc: lit_gcc_set[x] = True
print(f"  lit GCC  {len(lit_gcc):,} nodes   full GCC {len(full_gcc):,} nodes", file=sys.stderr)

rng = random.Random(SEED)
sources = rng.sample(lit_gcc, min(N_SRC, len(lit_gcc)))

# ---------------- 5A. same-pair collapse
print("[5/5] sampled BFS (same-pair collapse) ...", file=sys.stderr)
sum_lit = sum_full = 0          # summed distances over matched pairs
npairs = 0
shorter = equal = longer = 0
for s in sources:
    dL = bfs(lit_adj, s)                 # explores lit GCC only (s is in it)
    dF = bfs(full_adj, s)                # explores full graph
    for t, dl in dL.items():
        if t == s: continue
        df = dF.get(t)                   # always reachable in full (superset edges)
        sum_lit += dl; sum_full += df; npairs += 1
        if df < dl: shorter += 1
        elif df == dl: equal += 1
        else: longer += 1
mean_lit = sum_lit / npairs
mean_full = sum_full / npairs
print()
print("== (A) SAME-PAIR COLLAPSE (pairs connected in literature-only GCC) ==")
print(f"  sampled source nodes        : {len(sources)}")
print(f"  matched connected pairs     : {npairs:,}")
print(f"  mean distance  literature   : {mean_lit:.3f} hops")
print(f"  mean distance  full graph   : {mean_full:.3f} hops")
print(f"  collapse                    : {mean_lit:.3f} -> {mean_full:.3f}  "
      f"({(1-mean_full/mean_lit)*100:+.1f}% , {mean_lit-mean_full:+.3f} hops)")
print(f"  of matched pairs: {shorter/npairs*100:.1f}% shorter, "
      f"{equal/npairs*100:.1f}% equal, {longer/npairs*100:.1f}% longer in full")
print()

# ---------------- 5B. giant-component geodesics (context)
def gcc_geodesics(adj, gcc, gcc_set, label):
    srcs = rng.sample(gcc, min(N_SRC, len(gcc)))
    tot = cnt = 0; alld = []
    for s in srcs:
        d = bfs(adj, s, gcc_set)
        for t, dd in d.items():
            if t == s: continue
            tot += dd; cnt += 1; alld.append(dd)
    alld.sort()
    mean = tot/cnt
    p90 = alld[int(0.9*len(alld))]
    print(f"== (B) {label} GCC geodesics ==")
    print(f"  nodes {len(gcc):,}  mean path {mean:.3f}  effective(90th-pct) diam {p90}  max {alld[-1]}")
    return mean

print("[5/5] GCC geodesics ...", file=sys.stderr)
full_gcc_set = [False]*M
for x in full_gcc: full_gcc_set[x] = True
gcc_geodesics(lit_adj, lit_gcc, lit_gcc_set, "LITERATURE-only")
gcc_geodesics(full_adj, full_gcc, full_gcc_set, "FULL")
