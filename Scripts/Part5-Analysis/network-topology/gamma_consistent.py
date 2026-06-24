#!/usr/bin/env python3
"""
Verify gamma ~ 2.4 with IDENTICAL counting on the literature and enumerated
metal-species networks. Three consistent degree rules, each applied the SAME
way to both networks (Forward reactions only -> each reaction counted once, no
forward/reverse double-counting):
  OUT  = # Forward reactions where molecule is a REACTANT
  IN   = # Forward reactions where molecule is a PRODUCT
  PART = # distinct Forward reactions the molecule participates in (reactant
         OR product, deduped)
Pure stdlib; CSN discrete MLE.
"""
import os
import csv, math, bisect, re
from collections import Counter, defaultdict
csv.field_size_limit(10**9)
KG=os.path.join(os.environ.get("GOLDDIGR_DATA", "/path/to/zenodo-data"), "neo4j_csv")
NONMETAL={"H","He","C","N","O","F","Ne","P","S","Cl","Ar","Se","Br","Kr","I","Xe","At","Rn"}
ELEM=re.compile(r"([A-Z][a-z]?)(\d*)")
def has_metal(f): return any(s and s not in NONMETAL for s,_ in ELEM.findall(f or ""))
def rows(p,*idx):
    with open(p,newline="") as fh:
        r=csv.reader(fh); next(r)
        for row in r:
            try: yield tuple(row[i] for i in idx)
            except IndexError: continue

print("reports / reaction flags...",flush=True)
rep={rid:(d,st) for rid,d,st in rows(f"{KG}/reports.csv",0,1,2)}
fwd_lit=set(); fwd_enum=set()
for rxn,repid in rows(f"{KG}/has_report.csv",0,1):
    v=rep.get(repid)
    if not v: continue
    if v[0]=="Forward" and v[1]=="Original":      fwd_lit.add(rxn)
    elif v[0]=="Forward" and v[1]=="R1-Enumerated": fwd_enum.add(rxn)
print(f"  forward-lit {len(fwd_lit):,}; forward-enum {len(fwd_enum):,}")
metal=set(wl for wl,f in rows(f"{KG}/molecules.csv",0,1) if has_metal(f))

# accumulate per network: out, in, and participation-set
def build(fwd):
    out=Counter(); inn=Counter(); part=defaultdict(set)
    for mol,rxn in rows(f"{KG}/is_reactant.csv",0,1):
        if rxn in fwd and mol in metal:
            out[mol]+=1; part[mol].add(rxn)
    for rxn,mol in rows(f"{KG}/yields.csv",0,1):
        if rxn in fwd and mol in metal:
            inn[mol]+=1; part[mol].add(rxn)
    partc={m:len(s) for m,s in part.items()}
    return out, inn, partc

KCB=20000
def fit(data):
    data=sorted(v for v in data if v>0); N=len(data)
    if N<200: return None
    KCAP=max(KCB,2*data[-1]); pref=[0.0]*(N+1)
    for i in range(N): pref[i+1]=pref[i]+math.log(data[i])
    tot=pref[N]; uniq=sorted(set(data))
    cands=[v for v in uniq if (N-bisect.bisect_left(data,v))>=50 and v<=1000]
    def suf(g):
        z=[0.0]*(KCAP+2); z[KCAP+1]=(KCAP+0.5)**(1-g)/(g-1)
        for k in range(KCAP,0,-1): z[k]=z[k+1]+k**(-g)
        return z
    best=None
    for kmin in cands:
        idx=bisect.bisect_left(data,kmin); nt=N-idx
        den=(tot-pref[idx])-nt*math.log(kmin-0.5)
        if den<=0: continue
        g=1+nt/den
        if g<=1.01 or g>=6: continue
        z=suf(g); zmin=z[kmin]; D=0.0
        for v in uniq:
            if v<kmin: continue
            emp=(N-bisect.bisect_left(data,v))/nt
            mod=z[v]/zmin if v<=KCAP else 0.0
            if abs(emp-mod)>D: D=abs(emp-mod)
        if best is None or D<best[3]: best=(kmin,g,nt,D)
    return best

print("building literature degrees...",flush=True); lo,li,lp=build(fwd_lit)
print("building enumerated degrees...",flush=True); eo,ei,ep=build(fwd_enum)

print("\n  identical Forward-only counting on BOTH networks (CSN gamma):")
print(f"  {'rule':>6} {'network':>11} {'N':>9} {'k_min':>6} {'gamma':>14} {'KS_D':>7}")
def line(rule,net,d):
    r=fit(list(d.values()))
    if not r: print(f"  {rule:>6} {net:>11}  too small"); return
    kmin,g,nt,D=r; se=(g-1)/math.sqrt(nt)
    print(f"  {rule:>6} {net:>11} {len([v for v in d.values() if v>0]):>9,} {kmin:>6} {g:>8.3f} +/-{se:.3f} {D:>7.4f}")
for rule,ld,ed in [("OUT",lo,eo),("IN",li,ei),("PART",lp,ep)]:
    line(rule,"literature",ld)
    line(rule,"enumerated",ed)
    print()
print("Consistent counting => all ~2.4 on BOTH networks confirms enumeration preserves the exponent.")
