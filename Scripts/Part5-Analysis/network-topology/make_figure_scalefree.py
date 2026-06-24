#!/usr/bin/env python3
"""
Figure for the scale-free / preferential-attachment finding. Two panels:
 (a) Log-log complementary CDF (CCDF) of degree for the literature metal-species
     network, with the fitted power-law (gamma=2.42, k_min=34) overlaid.
 (b) Preferential attachment: CCDF of degree for matched-2026 molecules vs a
     random heavy>5 KG molecule (the null) -- future chemistry sits on the hubs.
Outputs PDF + PNG. Reads KG CSVs (same as the analysis scripts).
"""
import os
import csv, math, re
from collections import Counter
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
csv.field_size_limit(10**9)
KG=os.path.join(os.environ.get("GOLDDIGR_DATA", "/path/to/zenodo-data"), "neo4j_csv")
F2026=os.path.join(os.environ.get("GOLDDIGR_DATA", "/path/to/zenodo-data"), "prospective-2026", "GoldDIGR-2026-papers-XYZ.jsonl")
NONMETAL={"H","He","C","N","O","F","Ne","P","S","Cl","Ar","Se","Br","Kr","I","Xe","At","Rn"}
ELEM=re.compile(r"([A-Z][a-z]?)(\d*)")
def has_metal(f): return any(s and s not in NONMETAL for s,_ in ELEM.findall(f or ""))
def rows(p,*i):
    with open(p,newline="") as fh:
        r=csv.reader(fh); next(r)
        for row in r:
            try: yield tuple(row[j] for j in i)
            except IndexError: pass

print("loading...",flush=True)
orig=set(rid for rid,s in rows(f"{KG}/reports.csv",0,2) if s=="Original")
lit=set(rxn for rxn,rep in rows(f"{KG}/has_report.csv",0,1) if rep in orig)
metal=set(); heavy={}
for wl,f,hv in rows(f"{KG}/molecules.csv",0,1,4):
    if has_metal(f): metal.add(wl)
    if hv.isdigit(): heavy[wl]=int(hv)

# literature metal degree (for panel a)
degL=Counter()
for mol,rxn in rows(f"{KG}/is_reactant.csv",0,1):
    if rxn in lit and mol in metal: degL[mol]+=1
for rxn,mol in rows(f"{KG}/yields.csv",0,1):
    if rxn in lit and mol in metal: degL[mol]+=1
litdeg=np.array([v for v in degL.values() if v>0])

# total degree (for panel b: hub measure) + matched-2026
degT=Counter()
for mol,rxn in rows(f"{KG}/is_reactant.csv",0,1): degT[mol]+=1
for rxn,mol in rows(f"{KG}/yields.csv",0,1):     degT[mol]+=1
import json
h2026=set()
for line in open(F2026):
    for h in (json.loads(line).get("wl_hashes") or []): h2026.add(h)
matched=np.array([degT.get(h,0) for h in h2026 if h in heavy and heavy[h]>5 and degT.get(h,0)>0])
nulldeg=np.array([degT[wl] for wl,h in heavy.items() if h>5 and degT.get(wl,0)>0])

def ccdf(a):
    x=np.sort(np.unique(a)); n=len(a)
    y=np.array([(a>=v).sum()/n for v in x])
    return x,y

# ---------- plot ----------
plt.rcParams.update({"font.size":11,"font.family":"sans-serif","axes.linewidth":0.8})
fig,(ax1,ax2)=plt.subplots(1,2,figsize=(9.0,3.9))

# panel a: literature CCDF + power-law fit
x,y=ccdf(litdeg)
ax1.loglog(x,y,'o',ms=3.2,color="#2C5F8A",mfc="#2C5F8A",mec="none",alpha=0.7,label="Literature network")
kmin,g=34,2.417
xf=np.array([kmin,litdeg.max()])
# CCDF of fitted PL anchored at empirical CCDF(kmin)
ck=(litdeg>=kmin).sum()/len(litdeg)
yf=ck*(xf/kmin)**(1-g)
ax1.loglog(xf,yf,'-',color="#C0392B",lw=2,label=fr"Power law $\gamma$={g:.2f}")
ax1.axvline(kmin,ls=":",color="gray",lw=1)
ax1.text(kmin*1.15,3e-5,fr"$k_{{\min}}$={kmin}",color="gray",fontsize=9)
ax1.set_xlabel("Reaction count $k$ (degree)")
ax1.set_ylabel(r"$P(K \geq k)$")
ax1.set_title("(a) Scale-free organometallic network",fontsize=11,loc="left")
ax1.legend(frameon=False,fontsize=9,loc="lower left")
ax1.text(0.97,0.95,f"N={len(litdeg):,}\nGoF p=0.14",transform=ax1.transAxes,
         ha="right",va="top",fontsize=8.5,color="#444")

# panel b: matched-2026 vs null
xn,yn=ccdf(nulldeg); xm,ym=ccdf(matched)
ax2.loglog(xn,yn,'-',color="#888",lw=1.8,label=f"Random KG molecule (null)\nmedian deg 1")
ax2.loglog(xm,ym,'o-',ms=3.2,color="#C0392B",lw=1.2,mec="none",label=f"2026 papers (matched)\nmedian deg 19")
ax2.set_xlabel("Reaction count $k$ (degree)")
ax2.set_ylabel(r"$P(K \geq k)$")
ax2.set_title("(b) Future chemistry attaches to hubs",fontsize=11,loc="left")
ax2.legend(frameon=False,fontsize=8.3,loc="lower left")
ax2.text(0.97,0.95,"56× hub\nenrichment\n$p<10^{-4}$",transform=ax2.transAxes,
         ha="right",va="top",fontsize=8.5,color="#C0392B")

fig.tight_layout()
out=os.environ.get("GOLDDIGR_OUT", ".")
fig.savefig(f"{out}/Fig_scalefree_network.pdf",bbox_inches="tight")
fig.savefig(f"{out}/Fig_scalefree_network.png",dpi=200,bbox_inches="tight")
print(f"wrote Fig_scalefree_network.pdf/.png")
print(f"  panel a: lit metal N={len(litdeg):,}, max deg {litdeg.max()}")
print(f"  panel b: matched n={len(matched)} median {int(np.median(matched))}, null median {int(np.median(nulldeg))}")
