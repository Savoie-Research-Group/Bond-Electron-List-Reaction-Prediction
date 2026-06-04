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

# --- Legend variants that OMIT reactive_atoms and put SIGNALS FIRST ---

# ---- Per-class signal specs (text + schema-like metadata) ----

SIGNALS_SPEC = {
    "c_h_activation": {
        "title": "C–H activation",
        "keys": [
            ("reactant_has_ch_sigma", "bool"),
            ("hc_sigma_broken", "bool"),
            ("hx_sigma_formed_nonmetal", "bool"),
            ("same_hydrogen", "bool"),
            ("h_m_sigma_formed", "bool"),
            ("reverse_cmd", "bool"),
            ("metal_electrons", "object"),
        ],
        "metal_electrons_text": (
            "For metal_electrons: map each metal label (e.g., 'Rh0') to an object "
            '{"before": <number|null>, "after": <number|null>, '
            '"direction": "increase"|"decrease"|"no_change"|"unknown"}. '
            "If there are no metal centers or counts are unknown, use an empty object {} "
            'or set direction="unknown" as appropriate.'
        ),
        # Optional short hint shown only for CH prompts; you can keep this empty for other classes
        "notes": "",
    },

    # Add more classes later without changing the prompt builders:
    # "oxidative_addition": {
    #     "title": "Oxidative addition",
    #     "keys": [
    #         ("broke_nonmetal_nonmetal_sigma", "bool"),
    #         ("has_metal", "bool"),
    #         ("formed_mx_or_my", "bool"),
    #         ("metal_electrons", "object"),
    #     ],
    #     "metal_electrons_text": <same text as above>,
    #     "notes": "",
    # },
}

def render_signals_prompt(rxn_class: str) -> str:
    spec = SIGNALS_SPEC[rxn_class]
    # List the keys in a stable order and types
    keys_lines = ", ".join([f"{k} ({t})" for k, t in spec["keys"]])
    # metal_electrons detail (only if present in keys)
    me_text = ""
    if any(k == "metal_electrons" for k, _ in spec["keys"]):
        me_text = f"\n{spec['metal_electrons_text']}"
    # Optional notes (kept empty for now)
    notes = spec.get("notes") or ""
    return (
        f'The "signals" object MUST be present and contain ONLY the following {spec["title"]} keys:\n'
        f"  {keys_lines}.\n"
        f"{me_text}\n{notes}"
    )

def make_prompt_sigma_only_no_atoms_signals(rxn_class: str) -> str:
    signals_block = render_signals_prompt(rxn_class)
    return (
        "Return strictly valid JSON with keys in this exact order: "
        "signals, Plausible, reactive_pairs. "
        + signals_block +
        "reactive_pairs must include only pairs whose bond crosses the σ threshold: "
        "(before ∈ {NaN,0} and after ∈ {1,2,3}) OR (before ∈ {1,2,3} and after ∈ {NaN,0}). "
        "Tag each reactive pair as [A,B,'BEFORE -> AFTER'] with BEFORE/AFTER ∈ {NaN,0,1,2,3}. "
        "If both BEFORE and AFTER are ≥1 (e.g., 2->1, 1->2, 3->2), do NOT include it in reactive_pairs. "
        "Do NOT include {NaN<->0} alone in reactive_pairs."
    )

def make_prompt_sigma_plus_order_no_atoms_signals(rxn_class: str) -> str:
    signals_block = render_signals_prompt(rxn_class)
    return (
        "Return strictly valid JSON with keys in this exact order: "
        "signals, Plausible, reactive_pairs, bond_order_changes. "
        + signals_block +
        "reactive_pairs include only σ-threshold crossings: "
        "(before ∈ {NaN,0} and after ∈ {1,2,3}) OR (before ∈ {1,2,3} and after ∈ {NaN,0}). "
        "Represent as [A,B,'BEFORE -> AFTER'] with BEFORE/AFTER ∈ {NaN,0,1,2,3}. "
        "Pairs with BEFORE≥1 and AFTER≥1 (e.g., 2->1, 1->2, 3->2) must go to bond_order_changes instead of reactive_pairs. "
        "Do NOT include {NaN<->0} alone in reactive_pairs. "
        "bond_order_changes is an array of [A,B,'BEFORE -> AFTER'] where BEFORE≥1 and AFTER≥1."
    )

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
    target = rec.get("target") or {}
    signals = target.get("signals") or {}
    explanation = det.get("explanation") or ""
    out = {
        "signals": signals,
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
            #legend_body = SIGMA_ONLY_TGT if args.predict_atoms else SIGMA_ONLY_TGT_NO_ATOMS
            legend_body = SIGMA_ONLY_TGT if args.predict_atoms else make_prompt_sigma_only_no_atoms_signals(ALIASES.get(args.rxnclass))
        else:  # sigma_plus_order
            legend_body = SIGMA_PLUS_ORDER_TGT if args.predict_atoms else make_prompt_sigma_plus_order_no_atoms_signals(ALIASES.get(args.rxnclass))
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

    # Shuffle for split
    random.seed(args.seed)
    random.shuffle(rows)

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
    if dropped:
        print(f"⚠ Dropped {dropped} records that failed prompt/response construction.", file=sys.stderr)

if __name__ == "__main__":
    main()

