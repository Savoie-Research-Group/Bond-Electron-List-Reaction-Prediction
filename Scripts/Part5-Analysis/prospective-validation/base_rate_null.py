#!/usr/bin/env python3
"""
Reviewer #2 (base-rate null): is the 2026 prospective ratio (74 R1-only / 20
Original-only = 3.7) anything more than the KG's own molecule-provenance
composition?

The 2026 match query (09_2026_check.py:165) is:
  MATCH (m {wl_hash})-[:IS_REACTANT|YIELDS|SPECTATES]-(:Reaction)-[:HAS_REPORT]->(rpt)
  collect DISTINCT rpt.status
So the relevant KG composition uses the SAME relationship set (incl. SPECTATES)
and the SAME heavy>5 filter applied to the 2026 set. If 2026 recurrence is
independent of provenance, expected R1-only/Original-only among matches =
(#R1-only KG molecules)/(#Original-only KG molecules).
"""
import os
import csv
csv.field_size_limit(10**9)
KG = os.path.join(os.environ.get("GOLDDIGR_DATA", "/path/to/zenodo-data"), "neo4j_csv")
ORIG, R1 = 1, 2

def rows(path, *idx):
    with open(path, newline="") as fh:
        r = csv.reader(fh); next(r)
        for row in r:
            try: yield tuple(row[i] for i in idx)
            except IndexError: continue

print("reports...", flush=True)
rep_bit = {}
for rid, st in rows(f"{KG}/reports.csv", 0, 2):
    if st == "Original": rep_bit[rid] = ORIG
    elif st == "R1-Enumerated": rep_bit[rid] = R1

print("has_report...", flush=True)
rxn_bits = {}
for rxn, rep in rows(f"{KG}/has_report.csv", 0, 1):
    b = rep_bit.get(rep, 0)
    if b: rxn_bits[rxn] = rxn_bits.get(rxn, 0) | b

print("folding reactant+product+spectator...", flush=True)
mol_bits = {}
def fold(path, mi, ri):
    for mol, rxn in rows(path, mi, ri):
        b = rxn_bits.get(rxn, 0)
        if b: mol_bits[mol] = mol_bits.get(mol, 0) | b
fold(f"{KG}/is_reactant.csv", 0, 1)
fold(f"{KG}/yields.csv", 1, 0)
fold(f"{KG}/spectates.csv", 0, 1)

print("classifying (all + heavy>5)...", flush=True)
def tally(heavy_min):
    both = r1 = orig = 0
    for wl, hv in rows(f"{KG}/molecules.csv", 0, 4):  # col4 = heavy_atom_count:int
        if heavy_min and (not hv.isdigit() or int(hv) <= heavy_min):
            continue
        b = mol_bits.get(wl, 0)
        if b == 3: both += 1
        elif b == 2: r1 += 1
        elif b == 1: orig += 1
    return r1, both, orig

for label, hmin in [("ALL molecules", 0), ("heavy>5 (matches 2026 filter)", 5)]:
    r1, both, orig = tally(hmin)
    ratio = r1/orig if orig else float("inf")
    print(f"\n===== KG composition null: {label} =====")
    print(f"  R1-only       : {r1:,}")
    print(f"  both          : {both:,}")
    print(f"  Original-only : {orig:,}")
    print(f"  EXPECTED R1-only/Original-only under random matching = {ratio:.3f}")

print("\nObserved 2026 prospective: 74 R1-only / 20 Original-only = 3.70  (185 both)")
print("If observed ~= composition ratio, the 3.7x carries no anticipation signal beyond base rate.")
