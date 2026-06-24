#!/usr/bin/env python3
"""
Preferential-attachment reality-check: do molecules from 297 post-cutoff (2026)
papers preferentially match the KG's HIGH-DEGREE (hub) species, vs a random
KG molecule? Tests the growth mechanism behind the scale-free gamma~2.4 on
held-out future chemistry.

Degree = reaction-participation count (is_reactant + yields over all reactions)
= the manuscript's "reaction count" node metric. Null = all heavy>5 KG molecules
(heavy filter excludes water/H2 etc., so the signal is NOT the tiny megahubs).
Pure stdlib.
"""
import os
import csv, json, statistics as st
from collections import Counter
csv.field_size_limit(10**9)
KG=os.path.join(os.environ.get("GOLDDIGR_DATA", "/path/to/zenodo-data"), "neo4j_csv")
F2026=os.path.join(os.environ.get("GOLDDIGR_DATA", "/path/to/zenodo-data"), "prospective-2026", "GoldDIGR-2026-papers-XYZ.jsonl")
def rows(p,*idx):
    with open(p,newline="") as fh:
        r=csv.reader(fh); next(r)
        for row in r:
            try: yield tuple(row[i] for i in idx)
            except IndexError: continue

print("2026 sub-hashes...",flush=True)
h2026=set()
for line in open(F2026):
    d=json.loads(line)
    for h in (d.get("wl_hashes") or ([d["wl_hash"]] if d.get("wl_hash") else [])):
        h2026.add(h)
print(f"  unique 2026 sub-hashes: {len(h2026):,}")

print("KG degree (is_reactant + yields)...",flush=True)
deg=Counter()
for mol,rxn in rows(f"{KG}/is_reactant.csv",0,1): deg[mol]+=1
for rxn,mol in rows(f"{KG}/yields.csv",0,1):     deg[mol]+=1

print("KG molecules + heavy counts...",flush=True)
heavy={}
for wl,hv in rows(f"{KG}/molecules.csv",0,4):
    if hv.isdigit(): heavy[wl]=int(hv)

# matched 2026 (heavy>5) and the null (all heavy>5 KG)
matched=[deg.get(h,0) for h in h2026 if h in heavy and heavy[h]>5]
nulldeg=[deg.get(wl,0) for wl,h in heavy.items() if h>5]
matched=[d for d in matched if d>0]            # present in >=1 reaction
nulld=[d for d in nulldeg if d>0]

def pct(a,p): a=sorted(a); return a[min(len(a)-1,int(p/100*len(a)))]
def describe(a,label):
    a=sorted(a)
    print(f"  {label:22s} n={len(a):>8,}  median={int(st.median(a))}  mean={sum(a)/len(a):6.2f}  "
          f"p90={pct(a,90)}  p99={pct(a,99)}  max={a[-1]}")
    return a

print("\n===== degree of matched-2026 vs random heavy>5 KG molecule =====")
m=describe(matched,"matched-2026 (h>5)")
n=describe(nulld,  "ALL heavy>5 KG (null)")
print(f"\n  median fold: {st.median(matched)/max(st.median(nulld),1):.1f}x   mean fold: {(sum(matched)/len(matched))/(sum(nulld)/len(nulld)):.2f}x")

# tail enrichment: fraction of matched in the top-1% / top-5% of KG degree
thr1=pct(nulld,99); thr5=pct(nulld,95)
f1=sum(1 for d in matched if d>=thr1)/len(matched)
f5=sum(1 for d in matched if d>=thr5)/len(matched)
print(f"\n  KG top-1% degree threshold = {thr1}; top-5% = {thr5}")
print(f"  matched-2026 in KG top-1% by degree: {100*f1:.1f}%  (random expectation 1%)  -> {f1*100:.0f}x enrichment")
print(f"  matched-2026 in KG top-5% by degree: {100*f5:.1f}%  (random expectation 5%)  -> {f5/0.05:.0f}x enrichment")
print("\n  High enrichment => future chemistry preferentially involves network hubs (preferential attachment).")
