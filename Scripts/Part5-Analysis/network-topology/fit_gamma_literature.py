#!/usr/bin/env python3
"""
Fit the degree-distribution exponent gamma for the LITERATURE-ONLY,
metal/metalloid-containing molecule network of the KG, using the
Clauset-Shalizi-Newman (CSN, SIAM Rev. 2009) discrete power-law method.
Pure stdlib (no numpy/scipy/powerlaw).

degree k(mol) = # LITERATURE reactions (>=1 Original report) in which the
molecule is a reactant or product. Metal membership from molecules.csv formula.

Outputs: CSN k_min, gamma_hat (+stderr), KS distance D, tail size; and a
Vuong log-likelihood-ratio comparison of power-law vs log-normal and vs
exponential on the same tail (is it even power-law, or log-normal?).
"""
import os
import csv, math, bisect, re
from collections import Counter
csv.field_size_limit(10**9)
KG = os.path.join(os.environ.get("GOLDDIGR_DATA", "/path/to/zenodo-data"), "neo4j_csv")

NONMETAL = {"H","He","C","N","O","F","Ne","P","S","Cl","Ar",
            "Se","Br","Kr","I","Xe","At","Rn"}
ELEM = re.compile(r"([A-Z][a-z]?)(\d*)")
def has_metal(formula):
    for sym,_ in ELEM.findall(formula or ""):
        if sym and sym not in NONMETAL:
            return True
    return False

def rows(path,*idx):
    with open(path,newline="") as fh:
        r=csv.reader(fh); next(r)
        for row in r:
            try: yield tuple(row[i] for i in idx)
            except IndexError: continue

# literature reactions = reactions with >=1 Original report
print("reports (Original)...",flush=True)
orig=set(rid for rid,st in rows(f"{KG}/reports.csv",0,2) if st=="Original")
print("has_report -> literature reactions...",flush=True)
lit_rxn=set()
for rxn,rep in rows(f"{KG}/has_report.csv",0,1):
    if rep in orig: lit_rxn.add(rxn)
print(f"  literature reactions: {len(lit_rxn):,}")

# metal molecule set
print("molecules (metal membership)...",flush=True)
metal=set(wl for wl,f in rows(f"{KG}/molecules.csv",0,1) if has_metal(f))
print(f"  metal molecules: {len(metal):,}")

# degree over literature reactions only
print("degree (literature reactant+product)...",flush=True)
deg=Counter()
for mol,rxn in rows(f"{KG}/is_reactant.csv",0,1):
    if rxn in lit_rxn: deg[mol]+=1
for rxn,mol in rows(f"{KG}/yields.csv",0,1):
    if rxn in lit_rxn: deg[mol]+=1

data=sorted(d for wl,d in deg.items() if wl in metal and d>0)
N=len(data); maxd=data[-1]
print(f"\n metal+literature molecules with degree>=1: {N:,}; max degree {maxd}")
mean=sum(data)/N
print(f" mean degree {mean:.3f}, median {data[N//2]}")

# prefix sums of ln(x) for fast MLE across candidate kmin
lns=[math.log(x) for x in data]
pref=[0.0]*(N+1)
for i in range(N): pref[i+1]=pref[i]+lns[i]
total_ln=pref[N]

KCAP=max(20000,2*maxd)
def zeta(g,m):
    # sum_{k>=m} k^-g  (sum to KCAP + integral tail)
    s=(KCAP+0.5)**(1-g)/(g-1)
    for k in range(KCAP,m-1,-1):
        s+=k**(-g)
    return s

def suffix_zeta(g):
    # array z[k] = sum_{j>=k} j^-g for k=1..KCAP
    z=[0.0]*(KCAP+2)
    z[KCAP+1]=(KCAP+0.5)**(1-g)/(g-1)
    for k in range(KCAP,0,-1):
        z[k]=z[k+1]+k**(-g)
    return z

# distinct degree values (for KS evaluation) and as kmin candidates
uniq=sorted(set(data))
# candidate kmin: distinct values with enough tail (>=50) and not too deep
cands=[v for v in uniq if (N-bisect.bisect_left(data,v))>=50 and v<=1000]

print(f"\n scanning {len(cands)} candidate k_min ...",flush=True)
best=None
for kmin in cands:
    idx=bisect.bisect_left(data,kmin)
    nt=N-idx
    sl=total_ln-pref[idx]
    denom=sl-nt*math.log(kmin-0.5)
    if denom<=0: continue
    g=1+nt/denom
    if g<=1.01 or g>=6: continue
    z=suffix_zeta(g); zmin=z[kmin]
    # KS over distinct tail values
    D=0.0
    seen=idx
    for v in uniq:
        if v<kmin: continue
        # empirical CCDF P(X>=v)
        lo=bisect.bisect_left(data,v)
        emp=(N-lo)/nt
        mod=z[v]/zmin if v<=KCAP else 0.0
        d=abs(emp-mod)
        if d>D: D=d
    if best is None or D<best[3]:
        best=(kmin,g,nt,D)

kmin,g,nt,D=best
stderr=(g-1)/math.sqrt(nt)
print("\n===== CSN power-law fit (metal + literature-only) =====")
print(f"  k_min        = {kmin}")
print(f"  gamma_hat    = {g:.3f} +/- {stderr:.3f}")
print(f"  tail size n  = {nt:,}  ({100*nt/N:.1f}% of nodes)")
print(f"  KS distance D= {D:.4f}")
print(f"  (Grzybowski organic chemistry: gamma ~ 2.1 in / 2.7 out)")

# ---- alternative models on the SAME tail (x>=kmin): Vuong LR ----
tail=[x for x in data if x>=kmin]
nt=len(tail)
# power-law per-point loglik
z=suffix_zeta(g); zmin=z[kmin]
def ll_pl(x): return -g*math.log(x)-math.log(zmin)
# exponential (discrete, x>=kmin): p(x)=(1-e^-lam) e^{-lam(x-kmin)}
mt=sum(tail)/nt
lam=math.log(1+1.0/(mt-kmin)) if mt>kmin else 0.5
def ll_exp(x): return math.log(1-math.exp(-lam))-lam*(x-kmin)
# log-normal (continuous approx on tail): mu,sigma of ln x
mu=sum(math.log(x) for x in tail)/nt
sig=math.sqrt(sum((math.log(x)-mu)**2 for x in tail)/nt)
def ll_ln(x):
    return -math.log(x*sig*math.sqrt(2*math.pi))-((math.log(x)-mu)**2)/(2*sig*sig)

def vuong(llA,llB,label):
    diffs=[llA(x)-llB(x) for x in tail]
    R=sum(diffs); m=R/nt
    var=sum((d-m)**2 for d in diffs)/nt
    if var<=0:
        print(f"  vs {label}: degenerate"); return
    LR=R/(math.sqrt(nt*var))   # normalized; >0 favors power-law
    # two-sided normal p
    p=math.erfc(abs(LR)/math.sqrt(2))
    fav="power-law" if R>0 else label
    print(f"  vs {label:11s}: LR(norm)={LR:+.2f}  p={p:.3g}  -> favors {fav}")

print("\n===== model comparison on tail (Vuong; + => power-law preferred) =====")
vuong(ll_pl,ll_ln ,"log-normal")
vuong(ll_pl,ll_exp,"exponential")
print("\nNote: if log-normal is favored, the network is heavy-tailed but NOT scale-free.")
