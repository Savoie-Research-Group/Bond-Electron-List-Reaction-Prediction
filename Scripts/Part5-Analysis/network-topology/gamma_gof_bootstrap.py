#!/usr/bin/env python3
"""
Clauset-Shalizi-Newman goodness-of-fit bootstrap (fast, tail-restricted variant)
for the literature metal-species degree distribution. Absolute test: is a
power-law an acceptable fit above k_min?

Fix k_min at the observed value; D_obs = KS distance of the fitted tail. Generate
B synthetic tails of size n_tail from the fitted discrete power-law (Clauset
continuous-approx inverse-CDF sampler), refit gamma by closed-form MLE, compute
each KS distance. p = fraction(D_synth >= D_obs). p>=0.1 => not rejected.
zeta via Euler-Maclaurin (no 40k loops). Pure stdlib, deterministic LCG.
"""
import os
import csv, math, bisect, re
from collections import Counter
csv.field_size_limit(10**9)
KG=os.path.join(os.environ.get("GOLDDIGR_DATA", "/path/to/zenodo-data"), "neo4j_csv")
NONMETAL={"H","He","C","N","O","F","Ne","P","S","Cl","Ar","Se","Br","Kr","I","Xe","At","Rn"}
ELEM=re.compile(r"([A-Z][a-z]?)(\d*)")
def has_metal(f): return any(s and s not in NONMETAL for s,_ in ELEM.findall(f or ""))
def rows(p,*i):
    with open(p,newline="") as fh:
        r=csv.reader(fh); next(r)
        for row in r:
            try: yield tuple(row[j] for j in i)
            except IndexError: pass

print("loading degree data...",flush=True)
orig=set(rid for rid,s in rows(f"{KG}/reports.csv",0,2) if s=="Original")
lit=set(rxn for rxn,rep in rows(f"{KG}/has_report.csv",0,1) if rep in orig)
metal=set(wl for wl,f in rows(f"{KG}/molecules.csv",0,1) if has_metal(f))
deg=Counter()
for mol,rxn in rows(f"{KG}/is_reactant.csv",0,1):
    if rxn in lit and mol in metal: deg[mol]+=1
for rxn,mol in rows(f"{KG}/yields.csv",0,1):
    if rxn in lit and mol in metal: deg[mol]+=1
data=sorted(v for v in deg.values() if v>0)
N=len(data)

def zeta(g,m):  # Hurwitz zeta sum_{k>=m} k^-g via Euler-Maclaurin
    m=float(m)
    return (m**(1-g))/(g-1) + 0.5*m**(-g) + (g/12.0)*m**(-g-1)

def gamma_mle(tail,kmin):
    n=len(tail); s=sum(math.log(x/(kmin-0.5)) for x in tail)
    return 1+n/s

def ks(tail,kmin,g):
    tail=sorted(tail); n=len(tail); zmin=zeta(g,kmin); D=0.0
    seen=0; prev=None
    for i,v in enumerate(tail):
        if v==prev: continue
        prev=v
        emp=(n-i)/n                    # empirical CCDF P(X>=v)
        mod=zeta(g,v)/zmin
        if abs(emp-mod)>D: D=abs(emp-mod)
    return D

# fit kmin by KS scan (same as main fit), then fix it
uniq=sorted(set(data))
cands=[v for v in uniq if (N-bisect.bisect_left(data,v))>=50 and v<=1000]
best=None
for kmin in cands:
    idx=bisect.bisect_left(data,kmin); tail=data[idx:]
    if len(tail)<50: continue
    g=gamma_mle(tail,kmin)
    if g<=1.01 or g>=6: continue
    D=ks(tail,kmin,g)
    if best is None or D<best[2]: best=(kmin,g,D,len(tail))
kmin,gobs,Dobs,ntail=best
print(f"  N={N:,}  fit: k_min={kmin}, gamma={gobs:.3f}, n_tail={ntail:,}, D_obs={Dobs:.4f}",flush=True)

class LCG:
    def __init__(s,seed): s.x=seed&0xFFFFFFFFFFFF
    def u(s):
        s.x=(s.x*0x5DEECE66D+0xB)&0xFFFFFFFFFFFF
        return (s.x>>4)/0x100000000000
rng=LCG(987654321)
def sample_pl(kmin,g):
    # Clauset discrete power-law via continuous approximation + floor
    u=rng.u()
    return int(math.floor((kmin-0.5)*(1-u)**(-1.0/(g-1))+0.5))

B=2000; ge=0
for b in range(B):
    synth=[sample_pl(kmin,gobs) for _ in range(ntail)]
    g=gamma_mle(synth,kmin)
    D=ks(synth,kmin,g)
    if D>=Dobs: ge+=1
    if (b+1)%500==0: print(f"   {b+1}/{B}  running p={ge/(b+1):.3f}",flush=True)
p=ge/B
print(f"\n===== CSN goodness-of-fit (tail-restricted, k_min fixed) =====")
print(f"  gamma={gobs:.3f}  k_min={kmin}  D_obs={Dobs:.4f}  n_tail={ntail:,}  B={B}")
print(f"  p-value = {p:.3f}")
print(f"  CSN rule: p>=0.1 => power-law is a PLAUSIBLE fit (NOT rejected)")
print(f"  -> {'POWER-LAW PLAUSIBLE (not rejected)' if p>=0.1 else 'power-law rejected'}")
