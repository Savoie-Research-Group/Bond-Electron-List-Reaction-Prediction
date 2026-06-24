#!/usr/bin/env python3
"""
Permutation test for the preferential-attachment finding: is the matched-2026
hub enrichment (median degree 19, 56% in KG top-1%) beyond what random draws of
the same size produce? Null: draw 279 random heavy>5 KG molecules, recompute the
two statistics; repeat N times; p = fraction of draws >= observed.
Deterministic pseudo-random draws (no random module: stride sampling with varied
prime offsets per replicate). Pure stdlib.
"""
import os
import csv, json, statistics as st
csv.field_size_limit(10**9)
KG=os.path.join(os.environ.get("GOLDDIGR_DATA", "/path/to/zenodo-data"), "neo4j_csv")
F=os.path.join(os.environ.get("GOLDDIGR_DATA", "/path/to/zenodo-data"), "prospective-2026", "GoldDIGR-2026-papers-XYZ.jsonl")
from collections import Counter
def rows(p,*i):
    with open(p,newline="") as fh:
        r=csv.reader(fh); next(r)
        for row in r:
            try: yield tuple(row[j] for j in i)
            except IndexError: pass

h2026=set()
for line in open(F):
    for h in (json.loads(line).get("wl_hashes") or []): h2026.add(h)
deg=Counter()
for mol,rxn in rows(f"{KG}/is_reactant.csv",0,1): deg[mol]+=1
for rxn,mol in rows(f"{KG}/yields.csv",0,1):     deg[mol]+=1
heavy={wl:int(hv) for wl,hv in rows(f"{KG}/molecules.csv",0,4) if hv.isdigit()}

pool=[wl for wl,h in heavy.items() if h>5]            # null universe
pooldeg=[deg.get(wl,0) for wl in pool]
matched=[deg.get(wl,0) for wl in h2026 if wl in heavy and heavy[wl]>5]
n=len(matched)
obs_med=st.median(matched)
# top-1% threshold of the pool degree
def pctl(a,p): a=sorted(a); return a[min(len(a)-1,int(p/100*len(a)))]
thr1=pctl(pooldeg,99)
obs_top1=sum(1 for d in matched if d>=thr1)/n
print(f"observed: n={n}  median deg={obs_med}  top-1% frac={obs_top1:.3f} (thr={thr1})",flush=True)

N=10000; P=len(pool)
primes=[10007,10009,10037,10039,10061,10067,10069,10079,10091,10093]
ge_med=ge_top1=0
maxmed=0; maxtop1=0.0
for k in range(N):
    off=primes[k%len(primes)]*(k+1)
    samp=[pooldeg[(off + k + i*P//n) % P] for i in range(n)]   # spread draw of size n
    m=st.median(samp); t=sum(1 for d in samp if d>=thr1)/n
    if m>=obs_med: ge_med+=1
    if t>=obs_top1: ge_top1+=1
    maxmed=max(maxmed,m); maxtop1=max(maxtop1,t)
print(f"\npermutation null ({N:,} draws of {n}):")
print(f"  median-degree >= observed({obs_med}):   {ge_med}/{N}  -> p {'<'+format(1/N,'.0e') if ge_med==0 else '= '+format(ge_med/N,'.2e')}")
print(f"  top-1%-frac  >= observed({obs_top1:.3f}): {ge_top1}/{N}  -> p {'<'+format(1/N,'.0e') if ge_top1==0 else '= '+format(ge_top1/N,'.2e')}")
print(f"  null max median over {N} draws = {maxmed}  (obs {obs_med}); null max top-1% = {maxtop1:.3f} (obs {obs_top1:.3f})")
print(f"  null median-degree expectation ~ {st.median(pooldeg)} ; null top-1% expectation ~ 0.01")
