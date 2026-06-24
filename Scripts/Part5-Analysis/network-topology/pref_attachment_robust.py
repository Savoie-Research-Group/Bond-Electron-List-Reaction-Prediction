#!/usr/bin/env python3
"""
Robustness of the preferential-attachment finding: recompute the hub-enrichment
of matched-2026 molecules using LITERATURE-ONLY degree (reactions with >=1
Original report), removing enumeration from the hub measure. If the enrichment
survives, the hubs are genuinely literature-central, not enumeration-inflated.
Reports both total and literature-only degree side by side. Pure stdlib.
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

h2026=set()
for line in open(F2026):
    d=json.loads(line)
    for h in (d.get("wl_hashes") or ([d["wl_hash"]] if d.get("wl_hash") else [])):
        h2026.add(h)

print("lit reactions...",flush=True)
orig=set(rid for rid,st in rows(f"{KG}/reports.csv",0,2) if st=="Original")
lit=set(rxn for rxn,rep in rows(f"{KG}/has_report.csv",0,1) if rep in orig)

print("degrees: total + literature-only...",flush=True)
deg=Counter(); degL=Counter()
for mol,rxn in rows(f"{KG}/is_reactant.csv",0,1):
    deg[mol]+=1
    if rxn in lit: degL[mol]+=1
for rxn,mol in rows(f"{KG}/yields.csv",0,1):
    deg[mol]+=1
    if rxn in lit: degL[mol]+=1

heavy={wl:int(hv) for wl,hv in rows(f"{KG}/molecules.csv",0,4) if hv.isdigit()}
hk=[wl for wl,h in heavy.items() if h>5]          # heavy>5 KG molecules
matched=[wl for wl in h2026 if wl in heavy and heavy[wl]>5]

def pct(a,p): a=sorted(a); return a[min(len(a)-1,int(p/100*len(a)))]
def enrich(degmap,label):
    nd=[degmap.get(wl,0) for wl in hk]
    md=[degmap.get(wl,0) for wl in matched]
    thr1=pct(nd,99)
    mednull=st.median(nd); medm=st.median([d for d in md])
    f1=sum(1 for d in md if d>=thr1 and d>0)/len(md)
    print(f"  {label:18s}: matched median={int(medm)} (null {int(mednull)}), "
          f"top-1% thr={thr1}, matched in top-1%={100*f1:.1f}% -> {f1*100:.0f}x")

print(f"\n  matched-2026 heavy>5: n={len(matched)}")
print("\n===== hub enrichment: total degree vs literature-only degree =====")
enrich(deg ,"total degree")
enrich(degL,"literature-only")
print("\n  If literature-only enrichment is still large => hubs are real (literature-central),")
print("  NOT enumeration-inflated. (Note: 74 R1-only matches have lit-degree 0 by definition.)")
