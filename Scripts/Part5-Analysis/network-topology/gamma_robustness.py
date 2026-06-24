#!/usr/bin/env python3
"""
Two decisive checks on the literature-only metal-species gamma (~2.42):
 (A) subsample-flatness: thin literature reactions to fractions f and refit gamma.
     A true intensive exponent is FLAT in f (the test that killed 3.7).
 (B) Mo-oxosulfide robustness: refit with the recurring C_xH_yMoO_zS3-type
     cluster family removed, to confirm the scale-free tail is a network
     property and not one motif's WL-hash multiplicity.
Pure stdlib. CSN discrete power-law fit (same as fit_gamma_literature.py).
"""
import os
import csv, math, bisect, re, zlib
from collections import Counter
csv.field_size_limit(10**9)
KG = os.path.join(os.environ.get("GOLDDIGR_DATA", "/path/to/zenodo-data"), "neo4j_csv")

NONMETAL={"H","He","C","N","O","F","Ne","P","S","Cl","Ar","Se","Br","Kr","I","Xe","At","Rn"}
ELEM=re.compile(r"([A-Z][a-z]?)(\d*)")
def has_metal(f):
    return any(s and s not in NONMETAL for s,_ in ELEM.findall(f or ""))
def is_moS(f):
    # recurring Mo-oxosulfide cluster family: contains Mo and S
    d={s:(int(c) if c else 1) for s,c in ELEM.findall(f or "") if s}
    return d.get("Mo",0)>=1 and d.get("S",0)>=1
def rows(path,*idx):
    with open(path,newline="") as fh:
        r=csv.reader(fh); next(r)
        for row in r:
            try: yield tuple(row[i] for i in idx)
            except IndexError: continue
def u(rid): return (zlib.crc32(rid.encode())&0xffffffff)/2**32

print("loading reports/has_report/molecules...",flush=True)
# Original report -> u value (for fractional thinning of literature reactions)
orig_u={rid:u(rid) for rid,st in rows(f"{KG}/reports.csv",0,2) if st=="Original"}
# reaction -> min u over its Original reports (reaction enters at fraction>min u)
rxn_u={}
for rxn,rep in rows(f"{KG}/has_report.csv",0,1):
    uu=orig_u.get(rep)
    if uu is not None and uu<rxn_u.get(rxn,2.0): rxn_u[rxn]=uu
# molecule metal membership + Mo-S flag
metal=set(); moS=set()
for wl,f in rows(f"{KG}/molecules.csv",0,1):
    if has_metal(f):
        metal.add(wl)
        if is_moS(f): moS.add(wl)
print(f"  literature reactions: {len(rxn_u):,}; metal mols: {len(metal):,}; Mo-S mols: {len(moS):,}")

# preload edges (mol,rxn) for reactant+product, only for literature reactions
print("loading edges...",flush=True)
edges=[]
for mol,rxn in rows(f"{KG}/is_reactant.csv",0,1):
    if rxn in rxn_u: edges.append((mol,rxn))
for rxn,mol in rows(f"{KG}/yields.csv",0,1):
    if rxn in rxn_u: edges.append((mol,rxn))
print(f"  literature edges: {len(edges):,}")

def degrees(frac=1.0, drop=None):
    deg=Counter()
    for mol,rxn in edges:
        if mol not in metal: continue
        if drop and mol in drop: continue
        if frac<1.0 and rxn_u[rxn]>=frac: continue   # reaction not yet "kept"
        deg[mol]+=1
    return sorted(v for v in deg.values() if v>0)

KCAP_BASE=20000
def fit(data):
    N=len(data);
    if N<200: return None
    maxd=data[-1]; KCAP=max(KCAP_BASE,2*maxd)
    lns=[math.log(x) for x in data]; pref=[0.0]*(N+1)
    for i in range(N): pref[i+1]=pref[i]+lns[i]
    total=pref[N]; uniq=sorted(set(data))
    cands=[v for v in uniq if (N-bisect.bisect_left(data,v))>=50 and v<=1000]
    def suf(g):
        z=[0.0]*(KCAP+2); z[KCAP+1]=(KCAP+0.5)**(1-g)/(g-1)
        for k in range(KCAP,0,-1): z[k]=z[k+1]+k**(-g)
        return z
    best=None
    for kmin in cands:
        idx=bisect.bisect_left(data,kmin); nt=N-idx
        denom=(total-pref[idx])-nt*math.log(kmin-0.5)
        if denom<=0: continue
        g=1+nt/denom
        if g<=1.01 or g>=6: continue
        z=suf(g); zmin=z[kmin]; D=0.0
        for v in uniq:
            if v<kmin: continue
            emp=(N-bisect.bisect_left(data,v))/nt
            mod=z[v]/zmin if v<=KCAP else 0.0
            if abs(emp-mod)>D: D=abs(emp-mod)
        if best is None or D<best[3]: best=(kmin,g,nt,D)
    return best

print("\n===== (A) subsample-flatness: gamma vs literature-reaction fraction =====")
print(f"  {'frac':>5} {'k_min':>6} {'gamma':>7} {'+/-':>6} {'tail_n':>7} {'KS_D':>7}")
for f in [0.25,0.5,0.75,1.0]:
    d=degrees(frac=f); r=fit(d)
    if r:
        kmin,g,nt,D=r; se=(g-1)/math.sqrt(nt)
        print(f"  {f:>5.2f} {kmin:>6} {g:>7.3f} {se:>6.3f} {nt:>7,} {D:>7.4f}")
print("  (flat gamma across frac => intensive/real; sliding => artifact)")

print("\n===== (B) Mo-oxosulfide cluster removed (full literature) =====")
d_all=degrees(frac=1.0); r_all=fit(d_all)
d_nomoS=degrees(frac=1.0, drop=moS); r_no=fit(d_nomoS)
for label,r,d in [("with Mo-S",r_all,d_all),("Mo-S removed",r_no,d_nomoS)]:
    kmin,g,nt,D=r; se=(g-1)/math.sqrt(nt)
    print(f"  {label:14s}: N={len(d):>8,}  k_min={kmin:>4}  gamma={g:.3f}+/-{se:.3f}  tail_n={nt:,}  D={D:.4f}")
print("\n  (gamma stable after Mo-S removal => not a single-motif artifact)")
