#!/usr/bin/env python3
"""
Generalized SFT corpus builder for *any* reaction class.

Usage example (OA):
  python build_sft_corpus.py OA.000.jsonl OA_Failed.000.jsonl \
    --rxnclass oxidative_addition --outdir data --mix 1:1 \
    --pairs-mode sigma_plus_order --include-product

Key behaviors
- Pos/Neg mixing at --mix POS:NEG (default 1:1)
- 'Plausible' added to target (True for positives, False for negatives)
- 'deterministic.explanation' moved into target (model predicts it)
- --pairs-mode sigma_only | sigma_plus_order (merge bond_order_changes into reactive_pairs)
- Optional --include-product (adds product_graph_json to the prompt)
- Outputs only {"prompt": "...", "response": "..."} JSONL lines
"""

from __future__ import annotations
import argparse, json, random, sys, math, re
from pathlib import Path
from typing import Dict, Any, List, Tuple

# ----------------------------- Legend --------------------------------- #

BASE_LEGEND = (
    "Schema v3: graphs use atoms=[{id,el,e}] (e = valence electrons), "
    "bonds=[{i,j,order}] with bond-order codes: NaN = none, 0 = dative, 1 = single, "
    "2 = double, 3 = triple."
)

SIGMA_ONLY_TGT = (
    "Return strictly valid JSON with keys reactive_pairs, reactive_atoms, Plausible, and explanation. "
    "reactive_pairs include only pairs whose bond crosses the σ threshold: "
    "(before ∈ {NaN,0} and after ∈ {1,2,3}) OR (before ∈ {1,2,3} and after ∈ {NaN,0}). "
    "Tag each reactive pair with the exact transition as a string 'BEFORE -> AFTER' using BEFORE/AFTER ∈ {NaN,0,1,2,3}. "
    "If both BEFORE and AFTER are ≥1 (e.g., 2->1, 1->2, 3->2), do not include it in reactive_pairs. "
    "Do not include {NaN<->0} alone in reactive_pairs."
)

SIGMA_PLUS_ORDER_TGT = (
    #" Return strictly valid JSON with keys reactive_pairs, reactive_atoms, "
    #"Plausible, and explanation. reactive_pairs must include both sigma-bond changes "
    #"and bond-order changes (e.g., 2->1, 1->2) merged into a single list."
    
    "Return strictly valid JSON with keys reactive_pairs, reactive_atoms, Plausible, explanation, "
    "and bond_order_changes. "
    "reactive_pairs include only pairs whose bond crosses the σ threshold: "
    "(before ∈ {NaN,0} and after ∈ {1,2,3}) OR (before ∈ {1,2,3} and after ∈ {NaN,0}). "
    "Tag each reactive pair with the exact transition as a string 'BEFORE -> AFTER' using BEFORE/AFTER ∈ {NaN,0,1,2,3}. "
    "If both BEFORE and AFTER are ≥1 (e.g., 2->1, 1->2, 3->2), put that pair in bond_order_changes, not in reactive_pairs. "
    "Do not include {NaN<->0} alone in reactive_pairs."
)

# --- Legend variants that OMIT reactive_atoms (when we derive them later) ---
SIGMA_ONLY_TGT_NO_ATOMS = (
    "Return strictly valid JSON with keys reactive_pairs, Plausible, and explanation. "
    "reactive_pairs include only pairs whose bond crosses the σ threshold: "
    "(before ∈ {NaN,0} and after ∈ {1,2,3}) OR (before ∈ {1,2,3} and after ∈ {NaN,0}). "
    "Tag each reactive pair with the exact transition as 'BEFORE -> AFTER' with BEFORE/AFTER ∈ {NaN,0,1,2,3}. "
    "If both BEFORE and AFTER are ≥1 (e.g., 2->1, 1->2, 3->2), do not include it in reactive_pairs. "
    "Do not include {NaN<->0} alone in reactive_pairs."
)

SIGMA_PLUS_ORDER_TGT_NO_ATOMS = (
    "Return strictly valid JSON with keys reactive_pairs, Plausible, explanation, and bond_order_changes. "
    "reactive_pairs include only pairs whose bond crosses the σ threshold: "
    "(before ∈ {NaN,0} and after ∈ {1,2,3}) OR (before ∈ {1,2,3} and after ∈ {NaN,0}). "
    "Tag each reactive pair with the exact transition as 'BEFORE -> AFTER' with BEFORE/AFTER ∈ {NaN,0,1,2,3}. "
    "If both BEFORE and AFTER are ≥1 (e.g., 2->1, 1->2, 3->2), put that pair in bond_order_changes, not in reactive_pairs. "
    "Do not include {NaN<->0} alone in reactive_pairs."
)

# ----------------------------- Helpers -------------------------------- #

ALIASES = {
    # canonical → canonical
    "oxidative_addition": "oxidative_addition",
    "reductive_elimination": "reductive_elimination",
    "migratory_insertion": "migratory_insertion",
    "beta_hydride_elimination": "beta_hydride_elimination",
    "transmetalation": "transmetalation",       # project spelling
    "c_h_activation": "c_h_activation",
    # aliases → canonical
    "oa": "oxidative_addition",
    "oxidativeaddition": "oxidative_addition",
    "re": "reductive_elimination",
    "reductiveelimination": "reductive_elimination",
    "mi": "migratory_insertion",
    "migratoryinsertion": "migratory_insertion",
    "bhe": "beta_hydride_elimination",
    "betahydrideelimination": "beta_hydride_elimination",
    "tm": "transmetalation",
    "transmetallation": "transmetalation",      # normalize variant
    "ch": "c_h_activation",
    "chactivation": "c_h_activation",
}

# ===== Negative reason parsing / balancing =====

REASON_PRIORITY = ["no_xy_broken", "no_mx_or_my", "not_oxidized", "no_metal_present"]

_reason_trim_patterns = [
    # strip trailing metal-ID details after the generic clause
    re.compile(r"(metal center is not oxidized \(electron count does not decrease\)).*$", re.IGNORECASE),
]

def _canon_reason_text(txt: str) -> str:
    s = _strip_dashes(txt or "").strip()
    # normalize whitespace and case for matching
    low = re.sub(r"\s+", " ", s).lower()

    # collapse metal-ID tails on the oxidation message
    for pat in _reason_trim_patterns:
        m = pat.match(low)
        if m:
            low = m.group(1)

    if low.startswith("no nonmetal") or ("nonmetal–nonmetal" in s) or ("nonmetal-nonmetal" in s):
        return "no_xy_broken"
    if low.startswith("no metal center"):
        return "no_metal_present"
    if low.startswith("neither m") and "formed" in low and ("x" in low and "y" in low):
        return "no_mx_or_my"
    if low.startswith("metal center is not oxidized"):
        return "not_oxidized"

    # generic fallback: keep a short stable token so 'other' reasons can still balance
    low = re.sub(r"\s+", " ", low).strip()
    return f"other:{low[:64]}"

def extract_neg_reason_codes(rec: Dict[str, Any]) -> List[str]:
    """Return canonical reason codes for a *negative* record."""
    det = rec.get("deterministic") or {}
    rules = det.get("failed_rules")
    if isinstance(rules, list) and rules:
        raw = [str(x) for x in rules if isinstance(x, str)]
    else:
        expl = str(det.get("explanation", ""))
        raw = [seg.strip() for seg in expl.split(";") if seg.strip()]
    # de-dup canonical codes while preserving order
    seen, out = set(), []
    for r in raw:
        code = _canon_reason_text(r)
        if code not in seen:
            seen.add(code)
            out.append(code)
    return out or ["other:unspecified"]

def primary_reason_code(codes: List[str]) -> str:
    """Pick one primary bucket for balancing."""
    for p in REASON_PRIORITY:
        if p in codes:
            return p
    return codes[0]  # first canonical otherwise

def _group_negs_by_reason(neg_rows: List[Dict[str, Any]]) -> Dict[str, List[Dict[str, Any]]]:
    buckets: Dict[str, List[Dict[str, Any]]] = {}
    for r in neg_rows:
        codes = extract_neg_reason_codes(r)
        key = primary_reason_code(codes)
        buckets.setdefault(key, []).append(r)
    return buckets

def balance_negatives_by_reason(neg_rows: List[Dict[str, Any]], target_n: int, seed: int) -> List[Dict[str, Any]]:
    """Evenly sample negatives across reason buckets up to target_n."""
    if target_n <= 0 or not neg_rows:
        return []

    rnd = random.Random(seed)
    buckets = _group_negs_by_reason(neg_rows)

    # shuffle inside each bucket
    for b in buckets.values():
        rnd.shuffle(b)

    keys = sorted(buckets.keys())  # stable order
    B = len(keys)
    if B == 0:
        rnd.shuffle(neg_rows)
        return neg_rows[:target_n]

    # per-bucket quota (floor), then distribute remainder
    base_q = target_n // B
    rem = target_n - base_q * B
    quota = {k: base_q for k in keys}
    # give +1 to the first 'rem' buckets that have at least one item
    for k in keys:
        if rem == 0:
            break
        if len(buckets[k]) > 0:
            quota[k] += 1
            rem -= 1

    chosen, used_ids = [], set()
    # first pass: take up to quota from each bucket
    for k in keys:
        take = quota[k]
        pool = buckets[k]
        i = 0
        while i < len(pool) and take > 0:
            rec = pool[i]; i += 1
            rid = id(rec)
            if rid in used_ids:
                continue
            chosen.append(rec); used_ids.add(rid); take -= 1

    # fill remainder, if any, from leftover negatives
    if len(chosen) < target_n:
        leftover = [r for r in neg_rows if id(r) not in used_ids]
        rnd.shuffle(leftover)
        needed = target_n - len(chosen)
        chosen.extend(leftover[:needed])

    return chosen[:target_n]

def _strip_dashes(s: str) -> str:
    # normalize hyphen/dash variants (minus, en/em dashes, etc.)
    return s.replace("–", "-").replace("—", "-").replace("−", "-")

def normalize_label(s: str) -> str:
    """Lowercase, remove spaces and punctuation except underscores, then map aliases."""
    if not s:
        return ""
    s = _strip_dashes(s).lower()
    s = s.replace("-", "_").replace(" ", "_")
    s = re.sub(r"[^a-z0-9_]+", "", s)
    return ALIASES.get(s, s)

def canonical_abbr(canon: str) -> str:
    """oa, re, mi, bhe, tm, ch from canonical name."""
    parts = canon.split("_")
    if canon == "beta_hydride_elimination":
        return "bhe"
    if canon == "c_h_activation":
        return "ch"
    return "".join(p[0] for p in parts if p)[:3]  # e.g., oa, re, mi, tm

def pretty_label(canon: str) -> str:
    return canon.replace("_", " ").title().replace("Ch", "C–H").replace("Tm", "Transmetalation")

def load_lines(p: Path) -> List[Dict[str, Any]]:
    with p.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]

def infer_direction(rec: Dict[str, Any]) -> str:
    d = rec.get("direction")
    if not d:
        return "any"
    d = str(d).lower()
    if d.startswith("forw"):
        return "forward"
    if d.startswith("rev"):
        return "reverse"
    return "any"

def keep_by_direction(rec: Dict[str, Any], want: str) -> bool:
    if want == "any":
        return True
    return infer_direction(rec) == want

def minij(o: Any) -> str:
    return json.dumps(o, separators=(",", ":"), ensure_ascii=False)

def is_positive_rxnclass(rec: Dict[str, Any], target_rc: str) -> bool:
    """
    Positive iff deterministic.reaction_class == target_rc (normalized).
    Everything else is negative (incl. not_<rc> or other classes).
    """
    det = rec.get("deterministic") or {}
    rc = normalize_label(det.get("reaction_class", ""))
    tgt = normalize_label(target_rc)
    return rc == tgt

def extract_pairs(rec: Dict[str, Any], pairs_mode: str, plausible: bool) -> Tuple[List, List]:
    if not plausible:
        return [], []
    tgt = rec.get("target") or {}
    rp = list(tgt.get("reactive_pairs") or [])
    atoms = list(tgt.get("reactive_atoms") or [])

    if pairs_mode == "sigma_plus_order":
        boc = list(tgt.get("bond_order_changes") or [])
        if boc:
            seen = set()
            merged = []
            for triple in rp + boc:
                try:
                    key = (str(triple[0]), str(triple[1]), str(triple[2]))
                except Exception:
                    continue
                if key in seen:
                    continue
                seen.add(key)
                merged.append([str(triple[0]), str(triple[1]), str(triple[2])])
            rp = merged
    return rp, atoms

def make_prompt(rec: Dict[str, Any], rxnclass_canon: str, include_product: bool, legend: str | None) -> str:
    reactant = minij((rec.get("input_graphs") or {}).get("reactant") or {})
    product  = minij((rec.get("input_graphs") or {}).get("product") or {})
    parts = []
    parts.append("You are a computational chemist. Predict reactive site pairs based on the reaction class and reactant graph.")
    parts.append(f"### REACTION_CLASS (TARGET): {pretty_label(rxnclass_canon)} ###")
    if legend:
        parts.append(legend)
    parts.append(f"reactant_graph_json: {reactant}")
    if include_product:
        parts.append(f"product_graph_json: {product}")
    return "\n".join(parts)

def make_response(rec: Dict[str, Any], pairs_mode: str, plausible: bool, predict_atoms: bool) -> str:
    rp, atoms = extract_pairs(rec, pairs_mode, plausible)
    det = rec.get("deterministic") or {}
    explanation = det.get("explanation") or ""
    out = {
        "Plausible": True if plausible else False,
        "reactive_pairs": rp,
        #"explanation": explanation,
    }
    if predict_atoms:
        out["reactive_atoms"] = atoms
    return minij(out)

def split_dataset(rows: List[Dict[str, Any]], val_frac: float, test_frac: float):
    n = len(rows)
    n_val  = int(round(n * val_frac))
    n_test = int(round(n * test_frac))
    n_train = n - n_val - n_test
    if n_train < 1:
        raise ValueError("Split too small; adjust val/test fractions.")
    return rows[:n_train], rows[n_train:n_train+n_val], rows[n_train+n_val:]

def parse_ratio(rtxt: str) -> Tuple[int, int]:
    try:
        a, b = rtxt.split(":")
        pa, pb = int(a), int(b)
        if pa <= 0 or pb <= 0:
            raise ValueError
        return pa, pb
    except Exception:
        raise argparse.ArgumentTypeError("Ratio must look like '1:1', '2:1', etc.")

def balance_pos_neg(rows: List[Dict[str, Any]], pos_weight: int, neg_weight: int, seed: int, rxnclass_canon: str) -> List[Dict[str, Any]]:
    pos = [r for r in rows if is_positive_rxnclass(r, rxnclass_canon)]
    neg = [r for r in rows if not is_positive_rxnclass(r, rxnclass_canon)]
    if not pos or not neg:
        return rows

    random.seed(seed)
    random.shuffle(pos)
    random.shuffle(neg)

    k = min(len(pos) / pos_weight, len(neg) / neg_weight)
    k = math.floor(k)
    if k < 1:
        take = min(len(pos), len(neg))
        balanced = pos[:take] + neg[:take]
        random.shuffle(balanced)
        return balanced

    n_pos = pos_weight * k
    n_neg = neg_weight * k
    balanced = pos[:n_pos] + neg[:n_neg]
    random.shuffle(balanced)
    return balanced

# ------------------------------- Main --------------------------------- #

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("jsonl", type=Path, nargs="+", help="One or more input .jsonl files (can mix positives and negatives).")
    ap.add_argument("--rxnclass", required=True, help="Target reaction class (e.g., oa, oxidative_addition, mi, bhe, ch, tm, re).")
    ap.add_argument("--outdir", type=Path, default=Path("data"))
    ap.add_argument("--seed", type=int, default=17)
    ap.add_argument("--val-frac", type=float, default=0.10)
    ap.add_argument("--test-frac", type=float, default=0.10)
    ap.add_argument("--include-product", action="store_true")
    ap.add_argument("--direction", choices=("any", "forward", "reverse"), default="any",
                    help="Filter by rec['direction'] if present (ignored otherwise).")
    ap.add_argument("--max-samples", type=int, default=None)
    ap.add_argument("--no-legend", action="store_true", help="Do not include the legend line.")
    ap.add_argument("--legend-text", type=str, default=None, help="Custom legend text (overrides default).")
    ap.add_argument("--pairs-mode", choices=("sigma_only", "sigma_plus_order"), default="sigma_only",
                    help="Include only sigma-bond changes or merge in bond-order changes.")
    ap.add_argument("--mix", type=parse_ratio, default=(1,1),
                    help="Desired positive:negative mix ratio, e.g., 1:1 (default), 2:1, 3:2.")

    ap.add_argument(
        "--predict-reactive-atoms",
        dest="predict_atoms",
        action="store_true",
        default=True,
        help="If set (default), the model is trained to output reactive_atoms explicitly. "
             "Use --no-reactive-atoms to omit them from targets and prompts; "
             "they’ll be derived from reactive_pairs at eval time."
    )
    ap.add_argument(
        "--no-reactive-atoms",
        dest="predict_atoms",
        action="store_false"
    )

    ap.add_argument("--balance-neg-reasons", dest="bal_neg", action="store_true", default=True,
                    help="Evenly sample negative examples by failure reason buckets (default: on).")
    ap.add_argument("--no-balance-neg-reasons", dest="bal_neg", action="store_false")

    args = ap.parse_args()

    rxnclass_canon = normalize_label(args.rxnclass)
    if rxnclass_canon not in ALIASES.values():
        print(f"[warn] Unrecognized reaction class '{args.rxnclass}'. Using normalized label '{rxnclass_canon}'.", file=sys.stderr)

    # Legend by pairs-mode AND whether we predict atoms directly
    if args.no_legend:
        legend = None
    elif args.legend_text is not None:
        legend = args.legend_text
    else:
        if args.pairs_mode == "sigma_only":
            legend_body = SIGMA_ONLY_TGT if args.predict_atoms else SIGMA_ONLY_TGT_NO_ATOMS
        else:  # sigma_plus_order
            legend_body = SIGMA_PLUS_ORDER_TGT if args.predict_atoms else SIGMA_PLUS_ORDER_TGT_NO_ATOMS
        legend = BASE_LEGEND + " " + legend_body

    # Load all rows
    rows: List[Dict[str, Any]] = []
    for p in args.jsonl:
        rows.extend(load_lines(p))

    # Filter by direction if available
    rows = [r for r in rows if keep_by_direction(r, args.direction)]

    # Optional cap BEFORE balancing
    if args.max_samples is not None:
        rows = rows[: args.max_samples]

    # Balance positives and negatives for this target class
    rows = balance_pos_neg(rows, args.mix[0], args.mix[1], seed=args.seed, rxnclass_canon=rxnclass_canon)

    # -------- Balance positives vs negatives (and balance neg reasons) --------
    # Split
    pos_all = [r for r in rows if is_positive_rxnclass(r, rxnclass_canon)]
    neg_all = [r for r in rows if not is_positive_rxnclass(r, rxnclass_canon)]

    random.seed(args.seed)
    random.shuffle(pos_all)
    random.shuffle(neg_all)

    # Decide counts from requested mix
    P, Q = args.mix
    if not pos_all or not neg_all:
        mixed = pos_all + neg_all
    else:
        k = math.floor(min(len(pos_all)/P, len(neg_all)/Q))
        if k < 1:
            take = min(len(pos_all), len(neg_all))
            mixed = pos_all[:take] + neg_all[:take]
        else:
            n_pos = P * k
            n_neg = Q * k
            pos_take = pos_all[:n_pos]
            if getattr(args, "bal_neg", True):
                neg_take = balance_negatives_by_reason(neg_all, n_neg, seed=args.seed)
            else:
                neg_take = neg_all[:n_neg]
            mixed = pos_take + neg_take

    random.shuffle(mixed)
    rows = mixed

    # Build prompt/response pairs
    sft_rows = []
    dropped = 0
    for r in rows:
        try:
            plausible = is_positive_rxnclass(r, rxnclass_canon)
            prompt = make_prompt(r, rxnclass_canon, include_product=args.include_product, legend=legend)
            response = make_response(r, pairs_mode=args.pairs_mode, plausible=plausible, predict_atoms=args.predict_atoms)
            sft_rows.append({"prompt": prompt, "response": response})
        except Exception:
            dropped += 1
            continue

    if not sft_rows:
        print("No usable rows after filtering/processing.", file=sys.stderr)
        sys.exit(1)

    train, val, test = split_dataset(sft_rows, args.val_frac, args.test_frac)

    args.outdir.mkdir(parents=True, exist_ok=True)
    for name, part in (("train.jsonl", train), ("val.jsonl", val), ("test.jsonl", test)):
        with (args.outdir / name).open("w", encoding="utf-8") as f:
            for ex in part:
                f.write(minij(ex) + "\n")

    # Summary
    npos = sum(1 for r in rows if is_positive_rxnclass(r, rxnclass_canon))
    nneg = len(rows) - npos
    print(f"✓ Wrote {len(train)} train, {len(val)} val, {len(test)} test → {args.outdir}")
    print(f"   Final mix for '{rxnclass_canon}': pos={npos}, neg={nneg} (ratio ~ {npos}:{nneg})")

    if getattr(args, "bal_neg", True) and nneg:
        # show distribution over the actually used negatives
        used_negs = [r for r in rows if not is_positive_rxnclass(r, rxnclass_canon)]
        buckets = _group_negs_by_reason(used_negs)
        counts = {k: len(v) for k, v in sorted(buckets.items())}
        print("   Negative reason balance:", counts)

    if dropped:
        print(f"⚠ Dropped {dropped} records that failed prompt/response construction.", file=sys.stderr)

if __name__ == "__main__":
    main()

