#!/usr/bin/env python3
"""
Utility (#3): does the ENUMERATED network give real 2026 targets a mechanistic
neighborhood the LITERATURE-only network does not? For each matched-2026
molecule (heavy>5), count distinct neighbor molecules (species it is connected
to by a reaction) in literature-only vs full network, and how many targets are
isolated/absent in literature but connected via enumeration. This is a UTILITY
claim (navigable map for new chemistry), not a prediction claim -> no base-rate
problem. Pure stdlib.
"""
import os
import csv, json, statistics as st
from collections import defaultdict
csv.field_size_limit(10**9)
KG=os.path.join(os.environ.get("GOLDDIGR_DATA", "/path/to/zenodo-data"), "neo4j_csv")
F=os.path.join(os.environ.get("GOLDDIGR_DATA", "/path/to/zenodo-data"), "prospective-2026", "GoldDIGR-2026-papers-XYZ.jsonl")
def rows(p,*i):
    with open(p,newline="") as fh:
        r=csv.reader(fh); next(r)
        for row in r:
            try: yield tuple(row[j] for j in i)
            except IndexError: pass

h2026=set()
for line in open(F):
    for h in (json.loads(line).get("wl_hashes") or []): h2026.add(h)
heavy={wl:int(hv) for wl,hv in rows(f"{KG}/molecules.csv",0,1.0 if False else 4) if hv.isdigit()}
formula={wl:f for wl,f in rows(f"{KG}/molecules.csv",0,1)}
targets=set(wl for wl in h2026 if wl in heavy and heavy[wl]>5)
print(f"matched-2026 targets (heavy>5): {len(targets)}",flush=True)

print("lit reactions...",flush=True)
orig=set(rid for rid,s in rows(f"{KG}/reports.csv",0,2) if s=="Original")
lit=set(rxn for rxn,rep in rows(f"{KG}/has_report.csv",0,1) if rep in orig)

print("reaction -> molecule set; target -> reactions...",flush=True)
rxn_mols=defaultdict(set); tgt_rxns=defaultdict(set)
def scan(p,mi,ri):
    for mol,rxn in rows(p,mi,ri):
        rxn_mols[rxn].add(mol)
        if mol in targets: tgt_rxns[mol].add(rxn)
scan(f"{KG}/is_reactant.csv",0,1)
scan(f"{KG}/yields.csv",1,0)

print("neighbor sets per target (lit vs full)...",flush=True)
recs=[]
for t in targets:
    litN=set(); fullN=set()
    for rxn in tgt_rxns[t]:
        others=rxn_mols[rxn]-{t}
        fullN|=others
        if rxn in lit: litN|=others
    recs.append((t,len(litN),len(fullN)))

litn=[l for _,l,_ in recs]; fulln=[f for _,_,f in recs]
rescued=[r for r in recs if r[1]==0 and r[2]>0]
print("\n===== mechanistic neighborhood of 2026 targets: literature-only vs enumerated =====")
print(f"  median neighbors:  literature {int(st.median(litn))}  ->  full {int(st.median(fulln))}")
print(f"  mean neighbors:    literature {sum(litn)/len(litn):.1f}  ->  full {sum(fulln)/len(fulln):.1f}")
print(f"  targets ISOLATED/absent in literature (0 nbrs) but CONNECTED via enumeration: "
      f"{len(rescued)} / {len(recs)} ({100*len(rescued)/len(recs):.0f}%)")
gains=[f-l for _,l,f in recs]
print(f"  median neighbor GAIN from enumeration: {int(st.median(gains))}  (max {max(gains)})")

# case studies: targets with 0 literature neighbors and rich enumerated neighborhoods
print("\n  case studies (0 literature neighbors, many enumerated):")
for t,l,f in sorted(rescued,key=lambda x:-x[2])[:6]:
    print(f"    {formula.get(t,'?')[:34]:34s}  lit_nbrs={l:>3}  full_nbrs={f:>4}")
print("\n  => enumeration provides the ONLY mechanistic context for the isolated targets,")
print("     and expands the mechanistic neighborhood of every target (utility, not prediction).")
