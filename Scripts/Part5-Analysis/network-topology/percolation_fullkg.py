#!/usr/bin/env python3
"""
Percolation curve + bridge fraction on the FULL KG (not just the Pd subnetwork).

Builds the molecule-molecule projection directly from the neo4j export:
    (m1)-[IS_REACTANT]->(reaction)-[YIELDS]->(m2)
and tags each reaction by its report status:
    Original       -> literature-attested
    R1-Enumerated  -> BEL-LLM enumeration

Edge (undirected molecule pair) tagging (the honest "what enumeration ADDS" split):
    lit edge       : produced by >=1 reaction that has an Original report
    enum-only edge : produced ONLY by purely-enumerated reactions (no Original report)

Then: literature-only union-find baseline, full-graph, bridge fraction, and the
incremental percolation curve (enum-only edges added in random order, averaged).

Pure stdlib, union-find. A few minutes on the full KG.
"""
import os
import csv, sys, random
from collections import defaultdict

KG = os.path.join(os.environ.get("GOLDDIGR_DATA", "/path/to/zenodo-data"), "neo4j_csv")
SEEDS = [7, 11, 23, 42, 101]
NBINS = 50
csv.field_size_limit(10**7)  # graph/zip_path fields are large

# ---------------------------------------------------------------- molecule id map
mol_id = {}
def mid(h):
    i = mol_id.get(h)
    if i is None:
        i = len(mol_id); mol_id[h] = i
    return i

# ---------------------------------------------------------------- 1. report status per reaction
# report_id -> 'O' (Original) or 'R' (R1-Enumerated)
print("[1/5] reading reports ...", file=sys.stderr)
rep_stat = {}
with open(f"{KG}/reports.csv") as fh:
    r = csv.reader(fh); next(r)
    for row in r:
        if len(row) < 3: continue
        st = row[2]
        if st == "Original":      rep_stat[row[0]] = "O"
        elif st == "R1-Enumerated": rep_stat[row[0]] = "R"
        # else: 3 malformed rows -> skip

# reaction -> has_orig / has_r1
print("[2/5] reading has_report ...", file=sys.stderr)
rxn_orig = set()   # reactions with >=1 Original report
rxn_r1   = set()   # reactions with >=1 R1 report
with open(f"{KG}/has_report.csv") as fh:
    r = csv.reader(fh); next(r)
    for row in r:
        if len(row) < 2: continue
        rxn, rep = row[0], row[1]
        st = rep_stat.get(rep)
        if st == "O":   rxn_orig.add(rxn)
        elif st == "R": rxn_r1.add(rxn)

# ---------------------------------------------------------------- 2. reactants / products per reaction
print("[3/5] reading is_reactant + yields ...", file=sys.stderr)
reactants = defaultdict(list)
with open(f"{KG}/is_reactant.csv") as fh:
    r = csv.reader(fh); next(r)
    for row in r:
        if len(row) < 2: continue
        reactants[row[1]].append(mid(row[0]))   # END=Reaction, START=Molecule
products = defaultdict(list)
with open(f"{KG}/yields.csv") as fh:
    r = csv.reader(fh); next(r)
    for row in r:
        if len(row) < 2: continue
        products[row[0]].append(mid(row[1]))     # START=Reaction, END=Molecule

# ---------------------------------------------------------------- 3. build edges, tag lit vs enum-only
print("[4/5] building molecule-molecule edges ...", file=sys.stderr)
edge_lit = {}   # (a,b) -> True if produced by any lit reaction (else enum-only)
rxn_ids = set(reactants) | set(products)
n_lit_rxn = n_enum_rxn = 0
for rxn in rxn_ids:
    is_lit = rxn in rxn_orig
    is_enum_only = (rxn in rxn_r1) and not is_lit
    if not (is_lit or is_enum_only):
        continue  # reaction with no usable report status
    if is_lit: n_lit_rxn += 1
    else:      n_enum_rxn += 1
    rs, ps = reactants.get(rxn, ()), products.get(rxn, ())
    for a in rs:
        for b in ps:
            if a == b: continue
            key = (a, b) if a < b else (b, a)
            if is_lit:
                edge_lit[key] = True
            else:
                edge_lit.setdefault(key, False)

lit_edges  = [k for k, v in edge_lit.items() if v]
enum_edges = [k for k, v in edge_lit.items() if not v]
nodes = set()
for a, b in edge_lit:
    nodes.add(a); nodes.add(b)
N = len(nodes)
print(f"\n# molecules (nodes in projection): {N:,}")
print(f"# reactions used: lit={n_lit_rxn:,}  enum-only={n_enum_rxn:,}")
print(f"# distinct molecule-pair edges    : {len(edge_lit):,}")
print(f"   literature edges               : {len(lit_edges):,}")
print(f"   enum-only edges                : {len(enum_edges):,}")
print()

# ---------------------------------------------------------------- union-find
class UF:
    __slots__ = ("p", "sz", "biggest")
    def __init__(self, items):
        self.p = list(range(items)); self.sz = [1]*items; self.biggest = 1 if items else 0
    def find(self, x):
        p = self.p; root = x
        while p[root] != root: root = p[root]
        while p[x] != root: p[x], x = root, p[x]
        return root
    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra == rb: return False
        if self.sz[ra] < self.sz[rb]: ra, rb = rb, ra
        self.p[rb] = ra; self.sz[ra] += self.sz[rb]
        if self.sz[ra] > self.biggest: self.biggest = self.sz[ra]
        return True

# nodes are already 0..M-1 contiguous? No -- mol_id assigns ids across ALL molecules,
# many of which never appear in an edge. Remap to compact range for array UF.
remap = {}
def rid(x):
    i = remap.get(x)
    if i is None: i = len(remap); remap[x] = i
    return i
for a, b in edge_lit:
    rid(a); rid(b)
M = len(remap)
lit_e  = [(remap[a], remap[b]) for a, b in lit_edges]
enum_e = [(remap[a], remap[b]) for a, b in enum_edges]

print("[5/5] union-find analyses ...", file=sys.stderr)

def comp_count_and_top(uf):
    roots = defaultdict(int)
    for x in range(M): roots[uf.find(x)] += 1
    sizes = sorted(roots.values(), reverse=True)
    return len(sizes), sizes[:5]

# ---- literature-only baseline
uf0 = UF(M)
for a, b in lit_e: uf0.union(a, b)
nc0, top0 = comp_count_and_top(uf0)
gcc0 = uf0.biggest / M
lit_root = [uf0.find(x) for x in range(M)]
print("== LITERATURE-ONLY graph ==")
print(f"  components               : {nc0:,}")
print(f"  giant component fraction : {gcc0:.4f}  ({uf0.biggest:,} nodes)")
print(f"  top-5 sizes              : {top0}")
print()

# ---- full graph
ufF = UF(M)
for a, b in lit_e + enum_e: ufF.union(a, b)
ncF, topF = comp_count_and_top(ufF)
print("== FULL graph (literature + enumeration) ==")
print(f"  components               : {ncF:,}")
print(f"  giant component fraction : {ufF.biggest/M:.4f}  ({ufF.biggest:,} nodes)")
print(f"  top-5 sizes              : {topF}")
print()

# ---- bridge fraction
static_bridge = sum(1 for a, b in enum_e if lit_root[a] != lit_root[b])
eff = []
for seed in SEEDS:
    rng = random.Random(seed); order = enum_e[:]; rng.shuffle(order)
    uf = UF(M)
    for a, b in lit_e: uf.union(a, b)
    eff.append(sum(1 for a, b in order if uf.union(a, b)))
eff_mean = sum(eff)/len(eff)
ne = max(1, len(enum_e))
print("== BRIDGE FRACTION (enum-only edges) ==")
print(f"  static bridges (endpoints in different lit components):")
print(f"     {static_bridge:,} / {len(enum_e):,} = {static_bridge/ne*100:.2f}%")
print(f"  effective merges (union events, load-bearing bridges):")
print(f"     {eff_mean:,.0f} / {len(enum_e):,} = {eff_mean/ne*100:.2f}%")
print(f"     => reduce components {nc0:,} -> {ncF:,}")
print()

# ---- percolation curve
n_enum = len(enum_e)
bin_edges = [round(i*n_enum/NBINS) for i in range(NBINS+1)]
curve_acc = [0.0]*(NBINS+1); comp_acc = [0.0]*(NBINS+1)
for seed in SEEDS:
    rng = random.Random(seed); order = enum_e[:]; rng.shuffle(order)
    uf = UF(M)
    for a, b in lit_e: uf.union(a, b)
    ncomp = sum(1 for x in range(M) if uf.find(x) == x)
    bi = 0
    for k in range(n_enum+1):
        while bi <= NBINS and bin_edges[bi] == k:
            curve_acc[bi] += uf.biggest/M; comp_acc[bi] += ncomp; bi += 1
        if k < n_enum:
            a, b = order[k]
            if uf.union(a, b): ncomp -= 1
ns = len(SEEDS)
curve = [c/ns for c in curve_acc]; comps = [c/ns for c in comp_acc]
with open("percolation_curve_fullkg.csv", "w") as fh:
    fh.write("frac_enum_added,n_enum_added,gcc_fraction,n_components\n")
    for i in range(NBINS+1):
        fh.write(f"{bin_edges[i]/n_enum:.4f},{bin_edges[i]},{curve[i]:.5f},{comps[i]:.1f}\n")
print("== PERCOLATION CURVE ==")
for lbl, idx in [("0%",0),("25%",NBINS//4),("50%",NBINS//2),("75%",3*NBINS//4),("100%",NBINS)]:
    print(f"  {lbl:>4} enum  GCC = {curve[idx]:.4f}   components = {comps[idx]:,.0f}")
max_d, max_i = 0.0, 0
for i in range(1, NBINS+1):
    d = curve[i]-curve[i-1]
    if d > max_d: max_d, max_i = d, i
print(f"  steepest rise ~{bin_edges[max_i]/n_enum*100:.0f}% enum (+{max_d:.4f} GCC / {100/NBINS:.0f}% step)")
print(f"  wrote percolation_curve_fullkg.csv")
