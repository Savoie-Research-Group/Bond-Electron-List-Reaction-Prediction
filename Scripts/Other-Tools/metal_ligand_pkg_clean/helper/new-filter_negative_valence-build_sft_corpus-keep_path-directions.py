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
- --direction forward|reverse: controls whether to use reactant (forward) or product (reverse) graph,
  and reverses bond changes accordingly (e.g., "NaN -> 1" becomes "1 -> NaN" in reverse mode)
# python ~/metal_ligand_pkg_clean/helper/new-filter_negative_valence-build_sft_corpus.py 100_examples.jsonl --corpus-mode rxnclass --rxnclass transmetalation --reactivity-source target --stratify-by-reaction-name
# python ~/metal_ligand_pkg_clean/helper/new-filter_negative_valence-build_sft_corpus.py 100_examples.jsonl --corpus-mode bond_changes --reactivity-source bond_changes --stratify-by-reaction-name
# python ~/metal_ligand_pkg_clean/helper/new-filter_negative_valence-build_sft_corpus.py 100_examples.jsonl --direction reverse --corpus-mode bond_changes --reactivity-source bond_changes
"""

from __future__ import annotations
import argparse, json, random, sys, math, re
from pathlib import Path
from typing import Dict, Any, List, Tuple, Optional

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
    "metathesis": "metathesis",
    "beta_atom_elimination": "beta_atom_elimination",
}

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

#def load_lines(p: Path) -> List[Dict[str, Any]]:
#    with p.open("r", encoding="utf-8") as f:
#        return [json.loads(line) for line in f if line.strip()]
def load_lines_with_src(p: Path):
    with p.open("r", encoding="utf-8") as f:
        out = []
        for line in f:
            s = line.strip()
            if not s:
                continue
            rec = json.loads(s)
            rec["__src__"] = str(p)  # annotate for later bookkeeping
            out.append(rec)
        return out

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
    Positive iff deterministic[target_rc].classified == 'Yes'
    (new multi-task format), or (fallback) deterministic.reaction_class == target_rc.
    """
    det = rec.get("deterministic") or {}
    tgt = normalize_label(target_rc)

    # --- New: per-class entry like deterministic["transmetalation"]["classified"] ---
    det_entry = None
    # Direct lookup by canonical key
    if tgt in det and isinstance(det[tgt], dict):
        det_entry = det[tgt]
    else:
        # Fallback: scan keys and normalize them
        for k, v in det.items():
            if isinstance(v, dict) and normalize_label(k) == tgt:
                det_entry = v
                break

    if det_entry is not None:
        classified = str(det_entry.get("classified", "")).strip().lower()
        if classified.startswith("y"):  # "Yes" (case-insensitive)
            return True
        if classified.startswith("n"):  # "No"
            return False
        # If it's something else, fall through to old logic.

    # --- Old: deterministic.reaction_class ---
    rc = normalize_label(det.get("reaction_class", ""))
    return rc == tgt


def has_bond_changes(rec: Dict[str, Any]) -> bool:
    """
    Reaction-class-indifferent positivity: True if bond_changes.formed or
    bond_changes.broken is non-empty.
    """
    bc = rec.get("bond_changes") or {}
    formed = bc.get("formed") or []
    broken = bc.get("broken") or []
    return bool(formed or broken)


# ---------------------- Bond Change Reversal Helpers ---------------------- #

def reverse_transition(trans: str) -> str:
    """
    Reverse a bond transition string.
    E.g., "NaN -> 1" becomes "1 -> NaN", "2 -> 1" becomes "1 -> 2".
    
    Handles various arrow formats: ' -> ', '->', ' → ', '→'
    """
    # Normalize the transition string
    trans = trans.strip()
    
    # Try different arrow formats
    for arrow in [' -> ', '->', ' → ', '→']:
        if arrow in trans:
            parts = trans.split(arrow)
            if len(parts) == 2:
                before, after = parts[0].strip(), parts[1].strip()
                # Use the most common format for output
                return f"{after} -> {before}"
    
    # If no arrow found, return as-is (shouldn't happen for valid data)
    return trans


def reverse_reactive_pair(pair: List) -> List:
    """
    Reverse a reactive pair's transition.
    Input: [atom_i, atom_j, "BEFORE -> AFTER"] or [atom_i, atom_j, "BEFORE -> AFTER", optional_flag]
    Output: [atom_i, atom_j, "AFTER -> BEFORE"] or with optional_flag preserved
    """
    if len(pair) < 3:
        return pair
    
    reversed_pair = [pair[0], pair[1], reverse_transition(str(pair[2]))]
    
    # Preserve any additional elements (like required/optional flags)
    if len(pair) > 3:
        reversed_pair.extend(pair[3:])
    
    return reversed_pair


# ---------------------- Pair Extraction with Direction ---------------------- #

def extract_pairs_from_bond_changes(rec: Dict[str, Any], direction: str = "forward") -> Tuple[List, List]:
    """
    Use top-level bond_changes as the ground truth.
    - Merge formed + broken.
    - Drop the 4th 'required'/'optional' flag if present.
    - Keep [i, j, 'BEFORE -> AFTER'].
    - reactive_atoms are unique atom ids appearing in any pair.
    
    If direction == "reverse", the bond transitions are reversed:
    e.g., "NaN -> 1" becomes "1 -> NaN"
    """
    bc = rec.get("bond_changes") or {}
    formed = bc.get("formed") or []
    broken = bc.get("broken") or []
    merged: List[List[str]] = []
    seen = set()

    for entry in list(formed) + list(broken):
        if len(entry) < 3:
            continue
        a, b, trans = entry[0], entry[1], entry[2]
        
        # Reverse transition if in reverse mode
        if direction == "reverse":
            trans = reverse_transition(str(trans))
        
        key = (str(a), str(b), str(trans))
        if key in seen:
            continue
        seen.add(key)
        merged.append([str(a), str(b), str(trans)])

    atoms = sorted({p[0] for p in merged} | {p[1] for p in merged})
    return merged, atoms


def extract_pairs(
    rec: Dict[str, Any],
    pairs_mode: str,
    plausible: bool,
    reactivity_source: str,
    direction: str = "forward",
) -> Tuple[List, List]:
    """
    Ground truth for reactive_pairs/reactive_atoms.

    - If plausible=False: return empty lists.
    - If reactivity_source == 'target':
        Use rec['target'].reactive_pairs (and possibly target.bond_order_changes).
    - If reactivity_source == 'bond_changes':
        Use top-level rec['bond_changes'] (formed+broken, drop required/optional).
    
    If direction == "reverse", bond transitions are reversed.
    """
    if not plausible:
        return [], []

    if reactivity_source == "bond_changes":
        # reaction-class-indifferent or 'use full bond_changes' mode
        return extract_pairs_from_bond_changes(rec, direction=direction)

    # Default: use target[...] (old behavior)
    tgt = rec.get("target") or {}
    rp = list(tgt.get("reactive_pairs") or [])
    atoms = list(tgt.get("reactive_atoms") or [])
    
    # Reverse transitions if in reverse mode
    if direction == "reverse":
        rp = [reverse_reactive_pair(p) for p in rp]

    if pairs_mode == "sigma_plus_order":
        boc = list(tgt.get("bond_order_changes") or [])
        
        # Reverse bond_order_changes if in reverse mode
        if direction == "reverse":
            boc = [reverse_reactive_pair(p) for p in boc]
        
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


def make_prompt(
    rec: Dict[str, Any],
    rxnclass_canon: str,
    include_product: bool,
    legend: str | None,
    corpus_mode: str,
    direction: str = "forward",
    #geom: bool = False,
) -> str:
    """
    Build the prompt for SFT.
    
    If direction == "forward": use reactant graph as the main input.
    If direction == "reverse": use product graph as the main input.
    """
    input_graphs = rec.get("input_graphs") or {}
    
    if direction == "forward":
        # Forward: use reactant as main graph
        main_graph = minij(input_graphs.get("reactant") or {})
        other_graph = minij(input_graphs.get("product") or {})
        main_label = "reactant_graph_json"
        other_label = "product_graph_json"
    else:
        # Reverse: use product as main graph
        main_graph = minij(input_graphs.get("product") or {})
        other_graph = minij(input_graphs.get("reactant") or {})
        main_label = "product_graph_json"
        other_label = "reactant_graph_json"
    
    parts: List[str] = []

    if corpus_mode == "rxnclass":
        if direction == "forward":
            parts.append(
                "You are a computational chemist. "
                "Given the reaction class and reactant graph, decide whether this reaction is a plausible "
                "example of that class and, if so, predict the reactive site pairs."
            )
        else:
            parts.append(
                "You are a computational chemist. "
                "Given the reaction class and product graph, decide whether this reaction is a plausible "
                "example of the reverse of that class and, if so, predict the reactive site pairs."
            )
        parts.append(f"### REACTION_CLASS (TARGET): {pretty_label(rxnclass_canon)} ###")
    else:  # bond_changes (reaction-class-indifferent)
        if direction == "forward":
            parts.append(
                "You are a computational chemist. "
                " independent of reaction class, decide whether any bond changes occur in this reaction and, "
                "if so, predict which atom pairs change bond order."
            )
        else:
            parts.append(
                "You are a computational chemist. "
                " independent of reaction class, decide whether any bond changes occur in this reverse reaction and, "
                "if so, predict which atom pairs change bond order."
            )

    if legend:
        parts.append(legend)

    parts.append(f"{main_label}: {main_graph}")
    if include_product:
        parts.append(f"{other_label}: {other_graph}")
    '''
    if geom:
        label="geom"
        if direction == "forward":
            thing=input_graphs.get("product") or {}"
    '''
    return "\n".join(parts)


def make_response(
    rec: Dict[str, Any],
    pairs_mode: str,
    plausible: bool,
    predict_atoms: bool,
    reactivity_source: str,
    direction: str = "forward",
) -> str:
    rp, atoms = extract_pairs(rec, pairs_mode, plausible, reactivity_source, direction=direction)
    out: Dict[str, Any] = {
        "Plausible": True if plausible else False,
        "reactive_pairs": rp,
    }
    if predict_atoms:
        # If we took reactive_atoms from target, atoms are already provided;
        # if we used bond_changes, they were derived from the pairs.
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

def balance_pos_neg(
    rows: List[Dict[str, Any]],
    pos_weight: int,
    neg_weight: int,
    seed: int,
    is_positive_fn,
    max_total: int | None = None,
) -> List[Dict[str, Any]]:
    pos = [r for r in rows if is_positive_fn(r)]
    neg = [r for r in rows if not is_positive_fn(r)]
    if not pos or not neg:
        return rows

    random.seed(seed)
    random.shuffle(pos)
    random.shuffle(neg)

    k = min(len(pos) / pos_weight, len(neg) / neg_weight)
    # Apply global cap, if requested: k * (pos_weight + neg_weight) ≤ max_total
    if max_total is not None:
        k = min(k, max_total / float(pos_weight + neg_weight))

    k = math.floor(k)
    if k < 1:
        # Not enough data to respect the requested ratio; fall back to 1:1
        take = min(len(pos), len(neg))
        if max_total is not None:
            # Ensure we don't exceed max_total; this path assumes 1:1
            take = min(take, max_total // 2)

        balanced = pos[:take] + neg[:take]
        random.shuffle(balanced)
        return balanced

    n_pos = pos_weight * k
    n_neg = neg_weight * k
    balanced = pos[:n_pos] + neg[:n_neg]
    random.shuffle(balanced)
    return balanced

# ------------------ New: Negative valence-charge filter ---------------- #

NEGATIVE_KEYS = {
    # Any of these keys, if present and < 0, will flag the atom
    "e",                 # your schema's valence electrons
    "valence_electrons",
    "valence",
    "valence_charge",
    "charge",
    "formal_charge",
    "q",
}

def _as_num(v):
    """Try to coerce a value to number. Return (ok, float_value)."""
    if isinstance(v, (int, float)):
        return True, float(v)
    if isinstance(v, str):
        try:
            return True, float(v.strip())
        except Exception:
            return False, 0.0
    return False, 0.0

def _neg_fields_in_atom(atom: dict):
    bad = []
    if not isinstance(atom, dict):
        return bad
    for k in NEGATIVE_KEYS:
        if k in atom:
            ok, num = _as_num(atom[k])
            if ok and num < 0:
                bad.append((k, num))
    return bad

def _neg_valence_in_graph(graph: dict):
    """
    Return list of offending atoms like:
      [{"id": "...", "el": "...", "fields": [("e",-1), ("charge",-1)]}, ...]
    """
    if not graph:
        return []
    atoms = graph.get("atoms") or []
    offenders = []
    for a in atoms:
        bad = _neg_fields_in_atom(a)
        if bad:
            offenders.append({"id": a.get("id"), "el": a.get("el"), "fields": bad})
    return offenders

def has_negative_valence_charge(rec: dict):
    """
    Check reactant and product. If any bad atom exists, return details dict:
      {"reactant": [...], "product": [...]}
    else return None
    """
    graphs = rec.get("input_graphs") or {}
    offenders_r = _neg_valence_in_graph(graphs.get("reactant") or {})
    offenders_p = _neg_valence_in_graph(graphs.get("product") or {})
    if offenders_r or offenders_p:
        return {"reactant": offenders_r, "product": offenders_p}
    return None

def has_nonempty_target_reactive_pairs(rec: Dict[str, Any]) -> bool:
    tgt = rec.get("target") or {}
    rps = tgt.get("reactive_pairs") or []
    return bool(rps)


def has_nonempty_bond_changes(rec: Dict[str, Any]) -> bool:
    bc = rec.get("bond_changes") or {}
    formed = bc.get("formed") or []
    broken = bc.get("broken") or []
    return bool(formed or broken)

def get_reaction_name(rec: Dict[str, Any]) -> Optional[str]:
    """
    Derive a reaction_name from the zip_path by stripping charge/mult suffix.

    Example:
        zip_path = ".../18_1_2.zip"          -> reaction_name = ".../18"
        zip_path = ".../18_1_2-crashed.zip" -> reaction_name = ".../18"

    If parsing fails or yields an empty base, fall back to using the full stem.
    """
    zp = rec.get("zip_path")
    if not zp:
        return None

    p = Path(zp)
    stem = p.stem  # e.g. "18_1_2" or "18_1_2-crashed" or something odd

    # Drop "-crashed" or any suffix after '-'
    core = stem.split("-")[0]

    # Take the part before the first underscore as the reaction ID
    parts = core.split("_")
    base = parts[0] if parts else core

    # Guard against empty base
    if not base:
        # Fallback: use the whole stem; if that's empty, use the filename
        base = stem or p.name

    # We only need a stable group key, not an actual filesystem path
    return f"{p.parent.as_posix()}/{base}"

def stratified_split_rows(
    rows: List[Dict[str, Any]],
    val_frac: float,
    test_frac: float,
    seed: int,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Split records into train/val/test by reaction_name groups.

    All entries sharing the same reaction_name (same underlying reaction but
    different net charges / multiplicities) are assigned to the same split.
    """
    from collections import defaultdict

    groups: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for idx, r in enumerate(rows):
        rn = get_reaction_name(r)
        # If zip_path is missing, treat this entry as its own group
        key = rn if rn is not None else f"__ungrouped__{idx}"
        groups[key].append(r)

    group_items = list(groups.items())
    random.seed(seed)
    random.shuffle(group_items)

    n_groups = len(group_items)
    n_val_groups = int(round(n_groups * val_frac))
    n_test_groups = int(round(n_groups * test_frac))
    n_train_groups = n_groups - n_val_groups - n_test_groups
    if n_train_groups < 1:
        raise ValueError("Split too small; adjust val/test fractions or dataset size.")

    train_rows: List[Dict[str, Any]] = []
    val_rows: List[Dict[str, Any]] = []
    test_rows: List[Dict[str, Any]] = []

    for idx, (gname, grecs) in enumerate(group_items):
        if idx < n_train_groups:
            train_rows.extend(grecs)
        elif idx < n_train_groups + n_val_groups:
            val_rows.extend(grecs)
        else:
            test_rows.extend(grecs)

    return train_rows, val_rows, test_rows

# ------------------------------- Main --------------------------------- #

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("jsonl", type=Path, nargs="+", help="One or more input .jsonl files (can mix positives and negatives).")
    #ap.add_argument("--rxnclass", required=True, help="Target reaction class (e.g., oa, oxidative_addition, mi, bhe, ch, tm, re).")
    ap.add_argument("--rxnclass", required=False, default=None,
    help=("Target reaction class (e.g. transmetalation, beta_atom_elimination, ...). "
            "Required only when --corpus-mode rxnclass."),
    )
    ap.add_argument("--outdir", type=Path, default=Path("data"))
    ap.add_argument("--seed", type=int, default=17)
    ap.add_argument("--val-frac", type=float, default=0.10)
    ap.add_argument("--test-frac", type=float, default=0.10)
    ap.add_argument("--include-product", action="store_true")
    
    # NEW: --direction for forward/reverse graph selection and bond change reversal
    ap.add_argument(
        "--direction",
        choices=("forward", "reverse"),
        default="forward",
        help=(
            "Controls graph selection and bond change direction. "
            "'forward' (default): use reactant graph in prompt, bond changes as-is. "
            "'reverse': use product graph in prompt, reverse bond changes "
            "(e.g., 'NaN -> 1' becomes '1 -> NaN')."
        ),
    )
    
    # Renamed from --direction to --filter-direction to avoid confusion
    ap.add_argument(
        "--filter-direction",
        choices=("any", "forward", "reverse"),
        default="any",
        help="Filter by rec['direction'] field if present in data (ignored otherwise).",
    )
    
    ap.add_argument("--max-samples", type=int, default=None)
    ap.add_argument("--no-legend", action="store_true", help="Do not include the legend line.")
    ap.add_argument("--legend-text", type=str, default=None, help="Custom legend text (overrides default).")
    ap.add_argument("--pairs-mode", choices=("sigma_only", "sigma_plus_order"), default="sigma_only",
                    help="Include only sigma-bond changes or merge in bond-order changes.")
    ap.add_argument("--mix", type=parse_ratio, default=(1,1),
                    help="Desired positive:negative mix ratio, e.g., 1:1 (default), 2:1, 3:2.")

    ap.add_argument("--keep-zip-path", action="store_true", help="If set, include the original zip_path in each output JSONL line (train/val/test).")

    # Alias (what you asked for): drop reactive_atoms from each JSONL line
    ap.add_argument("--drop-reactive-atoms", dest="predict_atoms", action="store_false", help="Alias for --no-reactive-atoms.")

    ap.add_argument(
        "--predict-reactive-atoms",
        dest="predict_atoms",
        action="store_true",
        default=True,
        help="If set (default), the model is trained to output reactive_atoms explicitly. "
             "Use --no-reactive-atoms to omit them from targets and prompts; "
             "they'll be derived from reactive_pairs at eval time."
    )
    ap.add_argument(
        "--no-reactive-atoms",
        dest="predict_atoms",
        action="store_false"
    )

    ap.add_argument(
        "--filter-neg-valence-charge",
        action="store_true",
        help="Drop any record whose reactant/product contains atoms with negative valence/charge-like fields "
             "(e, valence_charge, charge, formal_charge, etc.). Dropped records are written to per-input "
             "*.flagged_negvalence.jsonl files."
    )

    ap.add_argument(
        "--flagged-pos-suffix",
        type=str,
        default=".flagged_pos_negvalence.jsonl",
        help="Per-input file to store flagged POSITIVE entries."
    )
    ap.add_argument(
        "--flagged-neg-suffix",
        type=str,
        default=".flagged_neg_negvalence.jsonl",
        help="Per-input file to store flagged NEGATIVE entries."
    )


    ap.add_argument(
        "--corpus-mode",
        choices=("rxnclass", "bond_changes"),
        default="rxnclass",
        help=(
            "rxnclass: positives = reactions classified 'Yes' for the chosen reaction class; "
            "bond_changes: positives = entries with non-empty top-level bond_changes "
            "and negatives = entries with empty bond_changes."
        ),
    )
    ap.add_argument(
        "--reactivity-source",
        choices=("target", "bond_changes"),
        default="target",
        help=(
            "Where to read ground-truth reactive_pairs from. "
            "'target' uses target.reactive_pairs/target.bond_order_changes; "
            "'bond_changes' uses top-level bond_changes (formed+broken, dropping required/optional)."
        ),
    )

    ap.add_argument(
        "--stratify-by-reaction-name",
        action="store_true",
        help=(
            "If set, group records by reaction_name derived from zip_path so that "
            "all charge/multiplicity variants of the same reaction are kept in the "
            "same split (train/val/test)."
        ),
    )

    args = ap.parse_args()

    # Require --rxnclass only in reaction-class-focused mode
    if args.corpus_mode == "rxnclass":
        if not args.rxnclass:
            ap.error("--rxnclass is required when --corpus-mode rxnclass")
        rxnclass_canon = normalize_label(args.rxnclass)
        if rxnclass_canon not in ALIASES.values():
            print(
                f"[warn] Unrecognized reaction class '{args.rxnclass}'. "
                f"Using normalized label '{rxnclass_canon}'.",
                file=sys.stderr,
            )
    else:
        rxnclass_canon = None


    # If corpus-mode=bond_changes and the user didn't override, default to bond_changes source.
    if args.corpus_mode == "bond_changes" and args.reactivity_source == "target":
        print(
            "[info] corpus-mode=bond_changes but reactivity-source='target'; "
            "switching reactivity-source to 'bond_changes'.",
            file=sys.stderr,
        )
        args.reactivity_source = "bond_changes"

    # Positivity predicate (used everywhere below)
    def is_positive_fn(rec: Dict[str, Any]) -> bool:
        if args.corpus_mode == "rxnclass":
            return is_positive_rxnclass(rec, rxnclass_canon)
        else:
            return has_bond_changes(rec)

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
        rows.extend(load_lines_with_src(p))

    flagged_pos_by_src = {}
    flagged_neg_by_src = {}
    if args.filter_neg_valence_charge:
        kept = []
        for r in rows:
            info = has_negative_valence_charge(r)
            if info:
                r2 = dict(r)
                r2["_neg_valence_flags"] = info
                src = r.get("__src__", "<unknown>")
                if is_positive_fn(r):
                    flagged_pos_by_src.setdefault(src, []).append(r2)
                else:
                    flagged_neg_by_src.setdefault(src, []).append(r2)
            else:
                kept.append(r)
        rows = kept

    # Filter by direction field in data (renamed from --direction to --filter-direction)
    rows = [r for r in rows if keep_by_direction(r, args.filter_direction)]

    # --- Mother-dataset stats (after valence + direction filtering) ---
    total_entries = len(rows)
    if args.corpus_mode == "rxnclass":
        total_pos_rxnclass = sum(
            1 for r in rows if is_positive_rxnclass(r, rxnclass_canon)
        )
    else:
        total_pos_rxnclass = None

    total_with_tgt_pairs = sum(1 for r in rows if has_nonempty_target_reactive_pairs(r))
    total_with_bc = sum(1 for r in rows if has_nonempty_bond_changes(r))
    total_with_empty_bc = total_entries - total_with_bc

    print(f"[stats] Mother dataset after filters: {total_entries} entries.")
    print(f"[stats]   --direction mode: {args.direction}")
    if args.corpus_mode == "rxnclass":
        print(f"[stats]   Reactions classified as '{rxnclass_canon}': {total_pos_rxnclass}")
    print(f"[stats]   Entries with non-empty target.reactive_pairs: {total_with_tgt_pairs}")
    print(f"[stats]   Entries with non-empty bond_changes:         {total_with_bc}")
    print(f"[stats]   Entries with empty  bond_changes:            {total_with_empty_bc}")

    # Balance positives and negatives for this target class
    #rows = balance_pos_neg(rows, args.mix[0], args.mix[1], seed=args.seed, rxnclass_canon=rxnclass_canon)
    rows = balance_pos_neg(
        rows,
        args.mix[0],
        args.mix[1],
        seed=args.seed,
        is_positive_fn=is_positive_fn,
        max_total=args.max_samples,
    )

    # Shuffle for split base ordering
    random.seed(args.seed)
    random.shuffle(rows)

    dropped = 0


    if args.stratify_by_reaction_name:
        # --- Stratified split by reaction_name (derived from zip_path) ---
        train_rows, val_rows, test_rows = stratified_split_rows(
            rows,
            val_frac=args.val_frac,
            test_frac=args.test_frac,
            seed=args.seed,
        )
        # Optional sanity check: reaction_name sets disjoint?
        def _reaction_name_set(part):
            s = set()
            for rec in part:
                rn = get_reaction_name(rec)
                if rn is not None:
                    s.add(rn)
            return s

        train_rn = _reaction_name_set(train_rows)
        val_rn = _reaction_name_set(val_rows)
        test_rn = _reaction_name_set(test_rows)

        overlap_tv = train_rn & val_rn
        overlap_tt = train_rn & test_rn
        overlap_vt = val_rn & test_rn

        if overlap_tv or overlap_tt or overlap_vt:
            print(
                "[warn] Reaction-name leakage between splits detected: "
                f"train∩val={len(overlap_tv)}, "
                f"train∩test={len(overlap_tt)}, "
                f"val∩test={len(overlap_vt)}",
                file=sys.stderr,
            )
        else:
            print(
                "[check] Reaction-name groups are disjoint across train/val/test.",
                file=sys.stderr,
            )

        print(
            f"[stratify] train groups={len(train_rn)}, "
            f"val groups={len(val_rn)}, "
            f"test groups={len(test_rn)}",
            file=sys.stderr,
        )
        # Build SFT rows per split
        train, val, test = [], [], []
        for rec_list, part in ((train_rows, train), (val_rows, val), (test_rows, test)):
            for r in rec_list:
                try:
                    plausible = is_positive_fn(r)
                    prompt = make_prompt(
                        r,
                        rxnclass_canon,
                        include_product=args.include_product,
                        legend=legend,
                        corpus_mode=args.corpus_mode,
                        direction=args.direction,
                    )
                    response = make_response(
                        r,
                        pairs_mode=args.pairs_mode,
                        plausible=plausible,
                        predict_atoms=args.predict_atoms,
                        reactivity_source=args.reactivity_source,
                        direction=args.direction,
                    )
                    #part.append({"prompt": prompt, "response": response})
                    ex = {"prompt": prompt, "response": response}
                    if args.keep_zip_path:
                        ex["zip_path"] = r.get("zip_path", "")
                        ex["direction"] = r.get("direction", "")
                    part.append(ex)
                except Exception:
                    dropped += 1
                    continue

    else:
        # --- Original per-record random split (no grouping) ---
        sft_rows = []
        for r in rows:
            try:
                plausible = is_positive_fn(r)
                prompt = make_prompt(
                    r,
                    rxnclass_canon,
                    include_product=args.include_product,
                    legend=legend,
                    corpus_mode=args.corpus_mode,
                    direction=args.direction,
                )
                response = make_response(
                    r,
                    pairs_mode=args.pairs_mode,
                    plausible=plausible,
                    predict_atoms=args.predict_atoms,
                    reactivity_source=args.reactivity_source,
                    direction=args.direction,
                )
                #sft_rows.append({"prompt": prompt, "response": response})
                ex = {"prompt": prompt, "response": response}
                if args.keep_zip_path:
                    ex["zip_path"] = r.get("zip_path", "")
                    ex["direction"] = r.get("direction", "")
                sft_rows.append(ex)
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

    total_flagged_pos = sum(len(v) for v in flagged_pos_by_src.values()) if args.filter_neg_valence_charge else 0
    total_flagged_neg = sum(len(v) for v in flagged_neg_by_src.values()) if args.filter_neg_valence_charge else 0

    if args.filter_neg_valence_charge:
        # Write flagged POSITIVES
        for src, recs in flagged_pos_by_src.items():
            out_path = Path(src).with_name(Path(src).stem + args.flagged_pos_suffix)
            with out_path.open("w", encoding="utf-8") as f:
                for r in recs:
                    f.write(minij(r) + "\n")

        # Write flagged NEGATIVES
        for src, recs in flagged_neg_by_src.items():
            out_path = Path(src).with_name(Path(src).stem + args.flagged_neg_suffix)
            with out_path.open("w", encoding="utf-8") as f:
                for r in recs:
                    f.write(minij(r) + "\n")

        # Summary line
        print(
            f"⚠ Filtered {total_flagged_pos} positive and {total_flagged_neg} negative record(s) with negative valence/charge-like fields "
            f"(written to per-input *{args.flagged_pos_suffix} / *{args.flagged_neg_suffix}).",
            file=sys.stderr
        )

    # Summary
    npos = sum(1 for r in rows if is_positive_fn(r))
    nneg = len(rows) - npos
    print(f"✓ Wrote {len(train)} train, {len(val)} val, {len(test)} test → {args.outdir}")
    if args.corpus_mode == "rxnclass":
        label = rxnclass_canon
    else:
        label = "bond_changes (reacting vs non-reacting)"
    print(f"   Final mix for '{label}': pos={npos}, neg={nneg} (ratio ~ {npos}:{nneg})")
    print(f"   Direction mode: {args.direction}")
    if dropped:
        print(f"⚠ Dropped {dropped} records that failed prompt/response construction.", file=sys.stderr)

if __name__ == "__main__":
    main()

