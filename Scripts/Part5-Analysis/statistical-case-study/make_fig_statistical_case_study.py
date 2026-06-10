#!/usr/bin/env python3
"""
Generates Fig_Statistical_Case_Study.svg for the manuscript's new statistical
case study subsection.

Two panels:
  (a) Per-metal in-distribution -> OOD generalization on the metal_only.le4.no_unk
      subset (top 15 metals by OOD row count). Group-standard plot_bar lollipop
      to the OOD endpoint (filled dot), open dot at the in-distribution baseline
      for the same metal, thin gap line connecting them. Two metrics side-by-side
      per metal: pair F1 (blue, x-0.2) and >=1-pair-correct (green, x+0.2).
      Two dashed reference lines mark the OOD aggregate; per-metal Delta = ID F1
      - OOD F1 annotated above each column.
  (b) Pair F1 vs gold pair count k on Pd-only and Top-5 subsets, with the
      mean predicted-pair-count overlaid.

Inputs (existing CSVs in condor_check/test/100_*/):
  - sigma_predictions.metal_only_le4_no_unk.csv   (Panel A)
  - sigma_predictions.pd.csv                      (Panel B, Pd line)
  - sigma_predictions.top5.csv                    (Panel B, Top-5 line)

Plus:
  - sigma_dataset.metal_only.le4.no_unk.jsonl     (idx -> metal element map for A)
  - sigma_dataset.metal_only.le4.no_unk.pd.jsonl  (idx -> gold k for B)
  - sigma_dataset.metal_only.le4.no_unk.top5.jsonl
"""

import csv
import json
import os
import re
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt

# Point GOLDDIGR_DATA at the unpacked Zenodo data record; outputs go to GOLDDIGR_OUT (cwd default).
DATA = Path(os.environ.get('GOLDDIGR_DATA', '/path/to/zenodo-data'))
BASE = DATA / 'condor_check'
OUT  = Path(os.environ.get('GOLDDIGR_OUT', '.')) / 'Fig_Statistical_Case_Study.svg'

# In-distribution test set + predictions (for Panel C dumbbell prototype).
ID_JSONL = DATA / 'in-distribution' / 'test.jsonl'
ID_CSV   = DATA / 'in-distribution' / 'sigma_predictions.agnostic_100.csv'

ELEM_RE  = re.compile(r'^@([A-Z][a-z]?)\d+')
TOKEN_RE = re.compile(r'^\s*([A-Za-z]+\d+)-([A-Za-z]+\d+):[^;]+$')

def metal_of(prompt):
    body = prompt.split('reactant_graph:\n', 1)[-1]
    head = body.splitlines()[0] if body.strip() else ''
    if head in ('@no_metal', 'no_metal'):
        return None
    m = ELEM_RE.match(head)
    return m.group(1) if m else None

def endpoints(s):
    s = (s or '').strip()
    out = set()
    if not s or s.upper() == 'NONE':
        return out
    for tok in s.split(';'):
        m = TOKEN_RE.match(tok.strip())
        if m: out.add(frozenset({m.group(1), m.group(2)}))
    return out

# ---------------- Panel (a) per-metal F1 ----------------
metal_by_idx = []
with (BASE / 'sigma_dataset.metal_only.le4.no_unk.jsonl').open() as f:
    for line in f:
        d = json.loads(line)
        metal_by_idx.append(metal_of(d['prompt']))

agg = defaultdict(lambda: [0,0,0,0,0])  # [n, tp, fp, fn, n_with_one_correct]
agg_total = [0,0,0,0,0]                 # same fields, summed over all metal rows
with (BASE / 'test/100_clean/sigma_predictions.metal_only_le4_no_unk.csv').open() as f:
    for row in csv.DictReader(f):
        i = int(row['idx'])
        el = metal_by_idx[i] if i < len(metal_by_idx) else None
        if el is None: continue
        tp = int(row['pair_tp']); fp = int(row['pair_fp']); fn = int(row['pair_fn'])
        one = 1 if tp >= 1 else 0
        agg[el][0] += 1; agg[el][1] += tp; agg[el][2] += fp; agg[el][3] += fn; agg[el][4] += one
        agg_total[0] += 1; agg_total[1] += tp; agg_total[2] += fp; agg_total[3] += fn; agg_total[4] += one

def _f1_of(e):
    n, tp, fp, fn, _ = agg[e]
    P = tp/(tp+fp) if tp+fp else 0
    R = tp/(tp+fn) if tp+fn else 0
    return 2*P*R/(P+R) if P+R else 0
def _one_of(e):
    n, _, _, _, one = agg[e]
    return one / n if n else 0

# Top 15 metals by row count, then re-sorted left-to-right by ascending F1.
top15 = sorted(agg.keys(), key=lambda e: -agg[e][0])[:15]
metals_sorted = sorted(top15, key=_f1_of)
metal_rows   = [agg[e][0] for e in metals_sorted]
metal_f1     = [_f1_of(e)  for e in metals_sorted]
metal_one    = [_one_of(e) for e in metals_sorted]

# Aggregate references (full 1,816-row metal_only subset)
n_T, tp_T, fp_T, fn_T, one_T = agg_total
P_T = tp_T/(tp_T+fp_T) if tp_T+fp_T else 0
R_T = tp_T/(tp_T+fn_T) if tp_T+fn_T else 0
agg_f1  = 2*P_T*R_T/(P_T+R_T) if P_T+R_T else 0
agg_one = one_T / n_T if n_T else 0

# ---------------- Panel (c) ID per-metal F1 / >=1 (for the same 15 metals)
id_metal_by_idx = []
with ID_JSONL.open() as f:
    for line in f:
        id_metal_by_idx.append(metal_of(json.loads(line)['prompt']))

id_agg = defaultdict(lambda: [0,0,0,0,0])
with ID_CSV.open() as f:
    for row in csv.DictReader(f):
        i = int(row['idx'])
        el = id_metal_by_idx[i] if i < len(id_metal_by_idx) else None
        if el is None: continue
        tp = int(row['pair_tp']); fp = int(row['pair_fp']); fn = int(row['pair_fn'])
        id_agg[el][0] += 1; id_agg[el][1] += tp; id_agg[el][2] += fp; id_agg[el][3] += fn
        id_agg[el][4] += 1 if tp >= 1 else 0

def _id_f1(e):
    n, tp, fp, fn, _ = id_agg[e]
    P = tp/(tp+fp) if tp+fp else 0
    R = tp/(tp+fn) if tp+fn else 0
    return 2*P*R/(P+R) if P+R else 0
def _id_one(e):
    n, _, _, _, one = id_agg[e]
    return one/n if n else 0

id_f1_per_metal  = [_id_f1(e)  for e in metals_sorted]
id_one_per_metal = [_id_one(e) for e in metals_sorted]
id_n_per_metal   = [id_agg[e][0] for e in metals_sorted]

# ---------------- Panel (b) F1 by gold k ----------------
def load_k_data(jsonl_path, csv_path):
    # idx -> gold pair count
    k_by_idx = []
    with Path(jsonl_path).open() as f:
        for line in f:
            d = json.loads(line)
            r = (d.get('response') or '').strip()
            k_by_idx.append(0 if not r else sum(1 for t in r.split(';') if t.strip()))
    bins = defaultdict(lambda: [0,0,0,0,0])  # n, tp, fp, fn, pred_pairs
    with Path(csv_path).open() as f:
        for row in csv.DictReader(f):
            i = int(row['idx'])
            k = k_by_idx[i] if i < len(k_by_idx) else 0
            ge = endpoints(row['gold_pairs'])
            pe = endpoints(row['pred_pairs'])
            b = bins[k]
            b[0] += 1; b[1] += int(row['pair_tp']); b[2] += int(row['pair_fp']); b[3] += int(row['pair_fn']); b[4] += len(pe)
    out = {}
    for k, (n, tp, fp, fn, pp) in bins.items():
        if n == 0 or k == 0: continue
        P = tp/(tp+fp) if tp+fp else 0
        R = tp/(tp+fn) if tp+fn else 0
        out[k] = {
            'n': n,
            'f1': 2*P*R/(P+R) if P+R else 0,
            'avg_pred_k': pp/n,
        }
    return out

pd_by_k = load_k_data(
    BASE/'sigma_dataset.metal_only.le4.no_unk.pd.jsonl',
    BASE/'test/100_pd/sigma_predictions.pd.csv',
)
top5_by_k = load_k_data(
    BASE/'sigma_dataset.metal_only.le4.no_unk.top5.jsonl',
    BASE/'test/100_top5/sigma_predictions.top5.csv',
)

# ---------------- Plot ----------------
plt.rcParams.update({
    'font.family': 'serif',
    'font.size': 10,
    'axes.linewidth': 0.8,
    'xtick.major.width': 0.8,
    'ytick.major.width': 0.8,
    'svg.fonttype': 'none',
})

fig, (axA, axB) = plt.subplots(2, 1, figsize=(8, 7.5),
                                gridspec_kw={'height_ratios': [1.0, 0.85]})

# Panel A — group-standard two-series lollipop (cf. plot_bar in plot.py):
# blue F1 + green ≥1-correct dumbbells at ±0.2 offsets per metal, value above.
xpos    = list(range(len(metals_sorted)))
xpos_f1 = [x - 0.2 for x in xpos]
xpos_o1 = [x + 0.2 for x in xpos]
F1_COLOR  = '#007ACC'
ONE_COLOR = '#00AF00'

axA.vlines(x=xpos_f1, ymin=0, ymax=metal_f1,  color=F1_COLOR,  alpha=0.4, linewidth=10)
axA.vlines(x=xpos_o1, ymin=0, ymax=metal_one, color=ONE_COLOR, alpha=0.4, linewidth=10)

# Thin "generalization gap" line from each OOD dot up to its ID baseline.
for x, ood, idv in zip(xpos_f1, metal_f1,  id_f1_per_metal):
    axA.plot([x, x], [ood, idv], color=F1_COLOR,  alpha=0.55, linewidth=1.6, zorder=2)
for x, ood, idv in zip(xpos_o1, metal_one, id_one_per_metal):
    axA.plot([x, x], [ood, idv], color=ONE_COLOR, alpha=0.55, linewidth=1.6, zorder=2)

# Filled dots = OOD endpoints (the bar tops, group-standard plot_bar style).
axA.plot(xpos_f1, metal_f1,  'o', markersize=10, color=F1_COLOR,  alpha=0.95,
         zorder=3, label='OOD pair $F_1$')
axA.plot(xpos_o1, metal_one, 'o', markersize=10, color=ONE_COLOR, alpha=0.95,
         zorder=3, label='OOD $\\geq 1$ pair correct')
# Open dots = in-distribution baseline for the same 15 metals.
axA.plot(xpos_f1, id_f1_per_metal,  'o', markersize=10, markerfacecolor='white',
         markeredgecolor=F1_COLOR,  markeredgewidth=1.6, zorder=4,
         label='ID pair $F_1$')
axA.plot(xpos_o1, id_one_per_metal, 'o', markersize=10, markerfacecolor='white',
         markeredgecolor=ONE_COLOR, markeredgewidth=1.6, zorder=4,
         label='ID $\\geq 1$ pair correct')

# Per-metal F1 generalization gap (Delta = ID F1 - OOD F1) above each column.
for x, idv, oodv in zip(xpos, id_f1_per_metal, metal_f1):
    drop = idv - oodv
    axA.annotate(f'$\\Delta$={drop:.2f}',
                 xy=(x, max(id_f1_per_metal[xpos.index(x)], id_one_per_metal[xpos.index(x)])),
                 xytext=(0, 6), textcoords='offset points',
                 ha='center', va='bottom', fontsize=8, fontweight='bold')

# Aggregate OOD reference lines (this 1,816-row subset). The in-distribution
# horizontal lines are now redundant with the per-metal ID open dots above.
LABEL_X = -0.5
axA.axhline(agg_f1,  color=F1_COLOR,  linestyle='--', linewidth=0.9, alpha=0.6)
axA.axhline(agg_one, color=ONE_COLOR, linestyle='--', linewidth=0.9, alpha=0.6)
axA.text(LABEL_X, agg_f1+0.008,
         f'OOD aggregate $F_1$ = {agg_f1:.3f}',
         ha='left', va='bottom', fontsize=10, color=F1_COLOR)
axA.text(LABEL_X, agg_one+0.008,
         f'OOD aggregate $\\geq 1$ = {100*agg_one:.1f}%',
         ha='left', va='bottom', fontsize=10, color=ONE_COLOR)

# X-tick labels carry the metal symbol on top and per-metal n underneath.
axA.set_xticks(xpos)
axA.set_xticklabels([f'{el}\n{n}' for el, n in zip(metals_sorted, metal_rows)],
                    fontsize=9, fontweight='bold')
axA.set_ylabel('Pair $F_1$  /  Fraction with $\\geq 1$ correct', fontweight='bold')
axA.set_xlabel('Metal element (top 15 by row count)', fontweight='bold')
axA.set_ylim(0, 1.22)
axA.set_xlim(-0.6, len(metals_sorted)-0.4)
axA.tick_params(axis='y', direction='in')
axA.set_title('(a) Per-metal in-distribution $\\rightarrow$ OOD generalization on substrate-matched 2026 IRC subset',
              fontsize=10, loc='left')
axA.spines['top'].set_visible(False)
axA.spines['right'].set_visible(False)

axA.legend(loc='upper center', frameon=False, fontsize=9, ncol=4,
           handlelength=1.2, handletextpad=0.4, columnspacing=1.2)

# Panel B
ks = [1,2,3,4]
pd_f1   = [pd_by_k[k]['f1']   if k in pd_by_k   else 0 for k in ks]
top5_f1 = [top5_by_k[k]['f1'] if k in top5_by_k else 0 for k in ks]
pd_n    = [pd_by_k[k]['n']    if k in pd_by_k   else 0 for k in ks]
top5_n  = [top5_by_k[k]['n']  if k in top5_by_k else 0 for k in ks]
pd_avg  = [pd_by_k[k]['avg_pred_k']   if k in pd_by_k   else 0 for k in ks]
top5_avg= [top5_by_k[k]['avg_pred_k'] if k in top5_by_k else 0 for k in ks]

axB.plot(ks, pd_f1,   marker='o', color='#3b6ea8', linewidth=1.8, markersize=8, label='Pd only (n=206)')
axB.plot(ks, top5_f1, marker='s', color='#a04898', linewidth=1.8, markersize=7, label='Top-5 metals (n=1,062)')

# Annotate sample sizes per k for Pd
for k, f1, n in zip(ks, pd_f1, pd_n):
    axB.text(k, f1 + 0.025, f'n={n}', ha='center', va='bottom', fontsize=10, color='#3b6ea8')

# Reference: in-dist mean (training pair count = 2.29)
axB.axvline(2.29, color='gray', linestyle=':', linewidth=0.9, alpha=0.6)
axB.text(2.29 + 0.05, 0.05, 'Training-distribution\nmean ($\\bar{k} = 2.29$)',
         ha='left', va='bottom', fontsize=10, color='gray')

# Reference: aggregate F1 line for context
axB.axhline(0.758, color='#a02020', linestyle='--', linewidth=0.9, alpha=0.5)
axB.text(4.0, 0.758+0.005, 'In-distribution $F_1 = 0.758$', ha='right', va='bottom',
         fontsize=10, color='#a02020')

axB.set_xticks(ks)
axB.set_xlabel('Gold $\\sigma$-pair count, $k$', fontweight='bold')
axB.set_ylabel('Pair $F_1$', fontweight='bold')
axB.set_xlim(0.5, 4.5)
axB.set_ylim(0, 0.85)
axB.set_title('(b) $F_1$ by reaction $\\sigma$-pair count', fontsize=10, loc='left')
axB.spines['top'].set_visible(False)
axB.spines['right'].set_visible(False)
axB.legend(loc='lower right', frameon=False, fontsize=9)

plt.tight_layout()
plt.savefig(OUT, format='svg', bbox_inches='tight')
print(f'wrote {OUT}')
print('Panel A row counts:', dict(zip(metals_sorted, metal_rows)))
print('Panel B Pd by k:',   {k: pd_by_k[k]   for k in pd_by_k})
print('Panel B Top5 by k:', {k: top5_by_k[k] for k in top5_by_k})
