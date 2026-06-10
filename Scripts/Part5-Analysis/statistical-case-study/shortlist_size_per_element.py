"""Per-element shortlist size: how many distinct candidate atom-pairs does the
chemist see when handed the union of 10 beams? This is the real 'enumerate then
validate' workload, not 10*4=40 (because beams overlap).

union_size column in the beam CSV is the number of distinct gold-shape atom-pairs
(endpoint-frozenset, no bond-order label) in the K-beam union.
"""
import csv, json, os, re
from collections import defaultdict
from pathlib import Path

BASE  = Path(os.environ.get('GOLDDIGR_DATA', '/path/to/zenodo-data')) / 'condor_check'
JSONL = BASE / 'test/sigma_dataset.le4.no_unk.jsonl'
BEAM_CSV = BASE / 'test/100_le4_no_unk/Re-evaluate/predictions.A100-OOD.beam10.csv'

ELEM_RE = re.compile(r'^@([A-Z][a-z]?)\d+')
def metal_of(prompt):
    body = prompt.split('reactant_graph:\n', 1)[-1]
    head = body.splitlines()[0] if body.strip() else ''
    if head in ('@no_metal','no_metal'): return 'no_metal'
    m = ELEM_RE.match(head)
    return m.group(1) if m else 'unparsed'

metal_by_idx = []
with JSONL.open() as f:
    for line in f:
        metal_by_idx.append(metal_of(json.loads(line)['prompt']))

# also need number of atoms per row (for the "vs O(N^2) enumeration" baseline)
n_atoms_by_idx = []
ATOM_RE = re.compile(r'^([A-Z][a-z]?\d+)')
def n_atoms(prompt):
    body = prompt.split('reactant_graph:\n', 1)[-1]
    if not body.strip(): return 0
    atoms = set()
    for line in body.splitlines()[1:]:
        line = line.strip()
        if not line: continue
        for tok in line.split():
            m = ATOM_RE.match(tok.split('/')[0].split('-')[0])
            if m: atoms.add(m.group(1))
            for piece in tok.split('-')[1:]:
                m = ATOM_RE.match(piece.split('/')[0])
                if m: atoms.add(m.group(1))
    return len(atoms)
with JSONL.open() as f:
    for line in f:
        n_atoms_by_idx.append(n_atoms(json.loads(line)['prompt']))

agg = defaultdict(lambda: dict(n=0, sum_union=0, sum_gold=0, sum_atoms=0,
                                sum_pairs_enum=0, sum_recall10=0.0, sum_setcov=0))
with BEAM_CSV.open() as f:
    for row in csv.DictReader(f):
        i = int(row['idx']); el = metal_by_idx[i]
        gold_n = len([t for t in (row['gold_pairs'] or '').split(';') if t.strip()])
        union  = int(row['union_size'])
        N      = n_atoms_by_idx[i]
        pairs_enum = N*(N-1)//2 if N else 0
        d = agg[el]
        d['n'] += 1; d['sum_union'] += union; d['sum_gold'] += gold_n
        d['sum_atoms'] += N; d['sum_pairs_enum'] += pairs_enum
        d['sum_recall10'] += float(row['recall_at_10'])
        d['sum_setcov']   += int(row['set_cov_endpoints'])

# top 15 transition metals only
order = ['Pd','Ru','Fe','Mo','Ni','Rh','Cu','Co','Mn','Re','Au','Ag','Ti','Ir','Os']
order = [e for e in order if e in agg]

print(f"{'el':>4} {'n':>4} {'avg_atoms':>9} {'avg_gold_k':>10} {'avg_union':>10} {'reduction':>10} {'recall@10':>10} {'setcov%':>8}")
print('-'*80)
for el in order:
    d = agg[el]
    n = d['n']
    avg_atoms = d['sum_atoms']/n
    avg_gold  = d['sum_gold']/n
    avg_union = d['sum_union']/n
    avg_enum  = d['sum_pairs_enum']/n
    reduction = avg_enum/avg_union if avg_union else 0
    rec10  = d['sum_recall10']/n
    setcov = 100*d['sum_setcov']/n
    print(f"{el:>4} {n:>4} {avg_atoms:>9.1f} {avg_gold:>10.2f} {avg_union:>10.2f} {reduction:>9.1f}x {rec10:>10.3f} {setcov:>7.1f}%")

# Aggregate over top-15 metals (matches manuscript scope)
top = order
n_tot = sum(agg[e]['n'] for e in top)
u_tot = sum(agg[e]['sum_union'] for e in top)
g_tot = sum(agg[e]['sum_gold']  for e in top)
a_tot = sum(agg[e]['sum_atoms'] for e in top)
e_tot = sum(agg[e]['sum_pairs_enum'] for e in top)
r_tot = sum(agg[e]['sum_recall10'] for e in top)
s_tot = sum(agg[e]['sum_setcov'] for e in top)
print('-'*80)
print(f"{'TOP15':>4} {n_tot:>4} {a_tot/n_tot:>9.1f} {g_tot/n_tot:>10.2f} {u_tot/n_tot:>10.2f} "
      f"{(e_tot/n_tot)/(u_tot/n_tot):>9.1f}x {r_tot/n_tot:>10.3f} {100*s_tot/n_tot:>7.1f}%")
