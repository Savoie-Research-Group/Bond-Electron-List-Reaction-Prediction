#!/usr/bin/env python3
"""
Densification exponent a of the LITERATURE organometallic reaction network,
measured the authentic (temporal) way: R(Y) reactions vs M(Y) molecules at
cumulative year snapshots, a = slope of log R(Y) vs log M(Y) (Leskovec).
a=1 => grows linearly (constant avg degree, no densification);
a>1 => densifies. Social/citation nets ~1.1-1.7; sparse reaction nets ~1.

KEY ROBUSTNESS POINT: a is a RATIO of growth exponents, so a per-year mining/
SI-availability bias that inflates BOTH M and R should cancel -> a may be a
clean intensive number even though the absolute growth rate (19-28%/yr) is a
sampling artifact. Pure stdlib.
"""
import os
import csv, math
from collections import Counter
csv.field_size_limit(10**9)
KG=os.path.join(os.environ.get("GOLDDIGR_DATA", "/path/to/zenodo-data"), "neo4j_csv")
def rows(p,*idx):
    with open(p,newline="") as fh:
        r=csv.reader(fh); next(r)
        for row in r:
            try: yield tuple(row[i] for i in idx)
            except IndexError: continue

paper_year={d:int(y) for d,y in rows(f"{KG}/papers.csv",0,1) if y.isdigit()}
orig=set(rid for rid,st in rows(f"{KG}/reports.csv",0,2) if st=="Original")
rep_year={rid:paper_year[d] for rid,d in rows(f"{KG}/reported_in.csv",0,1)
          if rid in orig and d in paper_year}

# earliest Original year per reaction and per molecule
rxn_year={}
for rxn,rep in rows(f"{KG}/has_report.csv",0,1):
    y=rep_year.get(rep)
    if y is not None and y<rxn_year.get(rxn,9999): rxn_year[rxn]=y
mol_year={}
def fold(p,mi,ri):
    for mol,rxn in rows(p,mi,ri):
        y=rxn_year.get(rxn)
        if y is not None and y<mol_year.get(mol,9999): mol_year[mol]=y
fold(f"{KG}/is_reactant.csv",0,1); fold(f"{KG}/yields.csv",1,0)

newM=Counter(mol_year.values()); newR=Counter(rxn_year.values())
years=sorted(set(newM)|set(newR))
cumM=cumR=0; series=[]
for y in years:
    cumM+=newM.get(y,0); cumR+=newR.get(y,0)
    series.append((y,cumM,cumR))

print("  year   cum_molecules   cum_reactions    R/M")
for y,m,r in series:
    if 2001<=y<=2025 and m>0:
        print(f"  {y}   {m:>12,}   {r:>12,}   {r/m:.3f}")

def fit_a(y0,y1):
    pts=[(math.log(m),math.log(r)) for y,m,r in series if y0<=y<=y1 and m>0 and r>0]
    n=len(pts)
    sx=sum(x for x,_ in pts); sy=sum(y for _,y in pts)
    sxx=sum(x*x for x,_ in pts); sxy=sum(x*y for x,y in pts)
    a=(n*sxy-sx*sy)/(n*sxx-sx*sx)
    # R^2
    mb=sy/n; ss_tot=sum((y-mb)**2 for _,y in pts)
    b=(sy-a*sx)/n; ss_res=sum((y-(a*x+b))**2 for x,y in pts)
    r2=1-ss_res/ss_tot if ss_tot else 0
    return a,r2,n

print("\n  densification exponent a = slope[ log R(Y) vs log M(Y) ] :")
for w in [(2001,2024),(2005,2024),(2010,2024),(2015,2024)]:
    a,r2,n=fit_a(*w)
    print(f"   window {w[0]}-{w[1]} (n={n:>2}): a = {a:.3f}   R^2={r2:.4f}")
print("\n  Reference: Leskovec social/citation a~1.1-1.7; Grzybowski organic ~1 (sparse).")
print("  a flat across windows => intensive; a's bias-robustness = the ratio cancels per-year inflation.")
