"""Per-element comparison: beam K=10 vs greedy on sigma_dataset.le4.no_unk.

Uses the same metal-extraction convention as make_fig_statistical_case_study.py
(metal symbol from leading @<Metal><Index> token in the geom-graph header).

Two source CSVs aggregated by element bucket:
  - greedy:   ../sigma_predictions.le4_no_unk.csv      (full 10,182 le4_no_unk; pair_tp/fp/fn per row)
  - beam-10:  predictions.A100-OOD.beam10.csv          (same rows; top1_*, oracle_f1, set_cov_endpoints, recall_at_N)

idx column in both CSVs is row index into sigma_dataset.le4.no_unk.jsonl.
"""
import csv, json, os, re, sys
from collections import defaultdict
from pathlib import Path

BASE  = Path(os.environ.get('GOLDDIGR_DATA', '/path/to/zenodo-data')) / 'condor_check'
JSONL = BASE / 'test/sigma_dataset.le4.no_unk.jsonl'
GREEDY_CSV = BASE / 'test/100_le4_no_unk/sigma_predictions.le4_no_unk.csv'
BEAM_CSV   = BASE / 'test/100_le4_no_unk/Re-evaluate/predictions.A100-OOD.beam10.csv'

ELEM_RE = re.compile(r'^@([A-Z][a-z]?)\d+')

def metal_of(prompt):
    body = prompt.split('reactant_graph:\n', 1)[-1]
    head = body.splitlines()[0] if body.strip() else ''
    if head in ('@no_metal', 'no_metal'):
        return 'no_metal'
    m = ELEM_RE.match(head)
    return m.group(1) if m else 'unparsed'

# idx -> element label
metal_by_idx = []
with JSONL.open() as f:
    for line in f:
        metal_by_idx.append(metal_of(json.loads(line)['prompt']))
print(f"Loaded {len(metal_by_idx)} rows from le4.no_unk dataset")

# ---- greedy aggregate per-element ----
g = defaultdict(lambda: dict(n=0, tp=0, fp=0, fn=0, one=0))
with GREEDY_CSV.open() as f:
    for row in csv.DictReader(f):
        i = int(row['idx']); el = metal_by_idx[i]
        tp = int(row['pair_tp']); fp = int(row['pair_fp']); fn = int(row['pair_fn'])
        d = g[el]; d['n'] += 1; d['tp'] += tp; d['fp'] += fp; d['fn'] += fn
        d['one'] += 1 if tp >= 1 else 0

# ---- beam aggregate per-element ----
b = defaultdict(lambda: dict(n=0, tp=0, fp=0, fn=0, one_top1=0,
                              oracle_f1_sum=0.0, set_cov_ep=0, set_cov_lab=0,
                              r5=0.0, r10=0.0, r20=0.0))
with BEAM_CSV.open() as f:
    for row in csv.DictReader(f):
        i = int(row['idx']); el = metal_by_idx[i]
        tp = int(row['top1_tp']); fp = int(row['top1_fp']); fn = int(row['top1_fn'])
        d = b[el]; d['n'] += 1; d['tp'] += tp; d['fp'] += fp; d['fn'] += fn
        d['one_top1']    += 1 if tp >= 1 else 0
        d['oracle_f1_sum'] += float(row['oracle_f1'])
        d['set_cov_ep']  += int(row['set_cov_endpoints'])
        d['set_cov_lab'] += int(row['set_cov_labeled_relaxed'])
        d['r5']  += float(row['recall_at_5'])
        d['r10'] += float(row['recall_at_10'])
        d['r20'] += float(row['recall_at_20'])

def f1_(d):
    P = d['tp']/(d['tp']+d['fp']) if d['tp']+d['fp'] else 0.0
    R = d['tp']/(d['tp']+d['fn']) if d['tp']+d['fn'] else 0.0
    return 2*P*R/(P+R) if P+R else 0.0

# ---- consistency checks ----
assert sum(d['n'] for d in g.values()) == sum(d['n'] for d in b.values()) == 10182

# ---- table: per-metal sorted by row count desc, no_metal at top, then metals, then 'unparsed' ----
all_keys = set(g) | set(b)
metals = sorted([k for k in all_keys if k not in ('no_metal','unparsed')],
                key=lambda k: -g[k]['n'])
order  = (['no_metal'] if 'no_metal' in all_keys else []) + metals + \
         (['unparsed'] if 'unparsed' in all_keys else [])

hdr = ['element','n','greedy_F1','beam_Top1_F1','Top1_one_correct(%)',
       'beam_Oracle_F1','OracleΔ_vs_Top1','SetCov@10_ep(%)','SetCov@10_lab_rlx(%)',
       'Recall@5','Recall@10','Recall@20']
def f(x, n=3): return ('-' if x is None else f"{x:.{n}f}")
def p(x): return ('-' if x is None else f"{100*x:.1f}")

rows = []
for el in order:
    gd, bd = g[el], b[el]
    if gd['n'] == 0: continue
    n = gd['n']
    g_f1   = f1_(gd)
    b_t1f1 = f1_(bd)
    b_one  = bd['one_top1']/n
    b_orc  = bd['oracle_f1_sum']/n
    delta  = b_orc - b_t1f1
    scep   = bd['set_cov_ep']/n
    sclab  = bd['set_cov_lab']/n
    r5  = bd['r5']/n; r10 = bd['r10']/n; r20 = bd['r20']/n
    rows.append([el, n, g_f1, b_t1f1, b_one, b_orc, delta, scep, sclab, r5, r10, r20])

# pretty print
widths = [max(len(str(h)), *(len(str(r[i])) if i in (0,1) else len(f(r[i])) if i not in (4,7,8) else len(p(r[i])) for r in rows)) for i,h in enumerate(hdr)]
fmt = '  '.join('{:>%d}' % w for w in widths)
print('\n' + fmt.format(*hdr))
print('  '.join('-'*w for w in widths))
for r in rows:
    cells = [r[0], r[1],
             f(r[2]), f(r[3]), p(r[4]),
             f(r[5]), f(r[6]),
             p(r[7]), p(r[8]),
             f(r[9]), f(r[10]), f(r[11])]
    print(fmt.format(*cells))

# ---- write CSV side-by-side per-element ----
out_csv = Path(__file__).parent / 'per_element_beam_vs_greedy.csv'
with out_csv.open('w', newline='') as f:
    w = csv.writer(f); w.writerow(hdr)
    for r in rows: w.writerow(r)
print(f"\nWrote: {out_csv}")

# ---- aggregate row (metals only, matching the manuscript convention) ----
metal_keys = [k for k in all_keys if k not in ('no_metal','unparsed')]
def agg(dd, keys):
    out = dict(n=0, tp=0, fp=0, fn=0, one_top1=0, oracle_f1_sum=0.0,
               set_cov_ep=0, set_cov_lab=0, r5=0.0, r10=0.0, r20=0.0)
    for k in keys:
        for fld in out: out[fld] += dd[k].get(fld, 0)
    return out
gM = agg(g, metal_keys); bM = agg(b, metal_keys)
print("\n--- Metal-only aggregate (matches 1,816-row metal_only.le4.no_unk subset convention) ---")
print(f"  n = {bM['n']}")
print(f"  greedy F1        = {f1_(gM):.3f}")
print(f"  beam Top-1 F1    = {f1_(bM):.3f}")
print(f"  ≥1-correct (T1)  = {100*bM['one_top1']/bM['n']:.1f}%")
print(f"  Oracle F1 @ 10   = {bM['oracle_f1_sum']/bM['n']:.3f}")
print(f"  SetCov@10 endpts = {100*bM['set_cov_ep']/bM['n']:.1f}%")
print(f"  Recall@5/10/20   = {bM['r5']/bM['n']:.3f} / {bM['r10']/bM['n']:.3f} / {bM['r20']/bM['n']:.3f}")

print("\n--- no_metal aggregate ---")
nm_g, nm_b = g.get('no_metal', {}), b.get('no_metal', {})
if nm_g and nm_g.get('n'):
    print(f"  n = {nm_b['n']}")
    print(f"  greedy F1        = {f1_(nm_g):.3f}")
    print(f"  beam Top-1 F1    = {f1_(nm_b):.3f}")
    print(f"  Oracle F1 @ 10   = {nm_b['oracle_f1_sum']/nm_b['n']:.3f}")
    print(f"  SetCov@10 endpts = {100*nm_b['set_cov_ep']/nm_b['n']:.1f}%")

print("\n--- Full le4.no_unk aggregate (all 10,182 rows) ---")
gT = agg(g, list(g.keys())); bT = agg(b, list(b.keys()))
print(f"  greedy F1        = {f1_(gT):.3f}   (matches infSigma100_le4_no_unk.out 0.257)")
print(f"  beam Top-1 F1    = {f1_(bT):.3f}   (matches TQAll100-OOD.out 0.256)")
print(f"  Oracle F1 @ 10   = {bT['oracle_f1_sum']/bT['n']:.3f}   (matches 0.500)")
print(f"  SetCov@10 endpts = {100*bT['set_cov_ep']/bT['n']:.1f}%   (matches 23.7%)")
