#!/usr/bin/env python3
from __future__ import annotations
import argparse
import json
from typing import Dict, List, Tuple, Set, Optional
from pathlib import Path

from rxnclass_helper import (
    elt, is_H, is_C, sigma_val, split_change,
    replace_task_with_deterministic, process_path,
    is_metal,
    pairs_from_reactive, metals_in_record,
    metal_before_after_electrons, electron_direction,
    split_required_optional_pairs_inplace,  # reuse helper for splitting pairs
)

# =============================================================================
# -------------------- CH-activation (CMD) logic (shared) ---------------------
# =============================================================================

def _bucket_ch_pairs_by_H(rec: dict):
    """
    For each H atom, bucket reactive_pairs into:
      HC_broken, HX_broken, HC_formed, HX_formed  (σ semantics)
    Each entry: (a, b, before, after)
    HX_* lists only count X that is a NON-METAL (to exclude β-H elimination).
    """
    rps = (rec.get("target", {}) or {}).get("reactive_pairs", [])
    HC_broken_by_H: Dict[str, List[Tuple[str, str, str, str]]] = {}
    HX_broken_by_H: Dict[str, List[Tuple[str, str, str, str]]] = {}
    HC_formed_by_H: Dict[str, List[Tuple[str, str, str, str]]] = {}
    HX_formed_by_H: Dict[str, List[Tuple[str, str, str, str]]] = {}

    for trip in rps:
        if not isinstance(trip, (list, tuple)) or len(trip) < 3:
            continue
        a, b, change = trip[0], trip[1], str(trip[2])
        before, after = split_change(change)
        bsv, asv = sigma_val(before), sigma_val(after)

        # only consider σ-broken / σ-formed (ignore σ→σ order changes)
        if not (is_H(a) or is_H(b)):
            continue
        H = a if is_H(a) else b
        X = b if H == a else a

        # broken
        if bsv >= 1 and asv < 1:
            if is_C(X):
                HC_broken_by_H.setdefault(H, []).append((a, b, before, after))
            elif not is_metal(X):  # only non-metal acceptors considered for CMD
                HX_broken_by_H.setdefault(H, []).append((a, b, before, after))
            # else: X is a metal → β-H elimination pattern; ignore for CMD

        # formed
        elif bsv < 1 and asv >= 1:
            if is_C(X):
                HC_formed_by_H.setdefault(H, []).append((a, b, before, after))
            elif not is_metal(X):  # only non-metal acceptors considered for CMD
                HX_formed_by_H.setdefault(H, []).append((a, b, before, after))
            # else: X is a metal → H–M formation; exclude from CMD

    return HC_broken_by_H, HX_broken_by_H, HC_formed_by_H, HX_formed_by_H

def _decide_ch_orientation(rec: dict) -> tuple[Optional[str], Optional[str]]:
    """
    Decide CMD orientation on this single record:
      - 'c_h_activation' if (H–C broken) & (H–X formed) exist for same H (X non-metal)
      - 'c_h_activation_reversed' if (H–X broken) & (H–C formed) exist for same H
    Picks the H with the strongest minimal count; tie → forward.
    """
    HC_broken_by_H, HX_broken_by_H, HC_formed_by_H, HX_formed_by_H = _bucket_ch_pairs_by_H(rec)

    f_scores = {H: min(len(HC_broken_by_H[H]), len(HX_formed_by_H[H]))
                for H in set(HC_broken_by_H) & set(HX_formed_by_H)}
    r_scores = {H: min(len(HC_formed_by_H[H]), len(HX_broken_by_H[H]))
                for H in set(HC_formed_by_H) & set(HX_broken_by_H)}

    fmax = max(f_scores.values()) if f_scores else 0
    rmax = max(r_scores.values()) if r_scores else 0
    if fmax == 0 and rmax == 0:
        return None, None
    if fmax >= rmax:
        H = max(f_scores, key=f_scores.get)
        return "c_h_activation", H
    else:
        H = max(r_scores, key=r_scores.get)
        return "c_h_activation_reversed", H


def _rebuild_bond_changes_with_tags(rec: dict, required_pairs: Set[frozenset[str]]) -> None:
    """
    Build/replace top-level rec['bond_changes'] with σ-formed/σ-broken entries only:
      [A, B, "before -> after", "required|optional"]
    """
    formed_out, broken_out = [], []
    for trip in (rec.get("target", {}) or {}).get("reactive_pairs", []):
        if not isinstance(trip, (list, tuple)) or len(trip) < 3:
            continue
        a, b, change = trip[0], trip[1], str(trip[2])
        before, after = split_change(change)
        bsv, asv = sigma_val(before), sigma_val(after)
        tag = "required" if frozenset((a, b)) in required_pairs else "optional"
        if bsv < 1 and asv >= 1:
            formed_out.append([a, b, f"{before} -> {after}", tag])
        elif bsv >= 1 and asv < 1:
            broken_out.append([a, b, f"{before} -> {after}", tag])
    rec["bond_changes"] = {"formed": formed_out, "broken": broken_out}

def _reactant_has_CH_sigma(rec: dict) -> bool:
    side = "reactant"
    atoms = (((rec.get("input_graphs") or {}).get(side) or {}).get("atoms")) or []
    bonds = (((rec.get("input_graphs") or {}).get(side) or {}).get("bonds")) or []
    idx2lab = {i: str(a.get("id", "")) for i, a in enumerate(atoms)}
    for b in bonds:
        try:
            order = int(b.get("order", 0))
        except Exception:
            continue
        if order < 1:
            continue
        i_ep, j_ep = b.get("i"), b.get("j")
        li = idx2lab.get(i_ep) if isinstance(i_ep, int) else str(i_ep)
        lj = idx2lab.get(j_ep) if isinstance(j_ep, int) else str(j_ep)
        if (li and lj) and ((is_H(li) and is_C(lj)) or (is_H(lj) and is_C(li))):
            return True
    return False


def ch_eval_facts(rec: dict):
    """
    Compute CH predicates once; reuse for positive and failed outputs.
    Returns:
      facts: dict for target.signals
      tag_pairs: set(frozenset([a,b])) for tagging bond_changes (union of relevant σ pairs)
      req_pairs_forward: minimal set for forward CMD (one HC broken + one HX formed on same H) else empty
      label: 'c_h_activation' | 'c_h_activation_reversed' | None
    """
    label, Hpicked = _decide_ch_orientation(rec)
    HC_broken_by_H, HX_broken_by_H, HC_formed_by_H, HX_formed_by_H = _bucket_ch_pairs_by_H(rec)

    hc_broken = any(HC_broken_by_H.values())
    hx_formed = any(HX_formed_by_H.values())
    same_H = bool(set(HC_broken_by_H.keys()) & set(HX_formed_by_H.keys())) if (hc_broken and hx_formed) else False

    formed_pairs, _ = pairs_from_reactive(rec)
    hm_formed = any((is_H(a) and is_metal(b)) or (is_H(b) and is_metal(a)) for a, b in formed_pairs)

    # examples (up to 3 each)
    def _collect_examples(dct, kmax=3):
        out = []
        for _, lst in dct.items():
            for a, b, *_ in lst:
                if len(out) < kmax:
                    out.append([a, b])
        return out
    hc_ex = _collect_examples(HC_broken_by_H)
    hx_ex = _collect_examples(HX_formed_by_H)
    hm_ex = [[a, b] for a, b in formed_pairs
             if (is_H(a) and is_metal(b)) or (is_H(b) and is_metal(a))][:3]

    # metal electrons summary + details
    cand_M = metals_in_record(rec)
    elec = {}
    any_dec = any_inc = any_no = any_known = False
    for m in sorted(cand_M):
        before_e, after_e = metal_before_after_electrons(rec, m)
        edir = electron_direction(before_e, after_e)  # None|'decrease'|'increase'|'no_change'
        if edir is not None:
            any_known = True
            any_dec |= (edir == "decrease")
            any_inc |= (edir == "increase")
            any_no  |= (edir == "no_change")
        elec[m] = {
            "before": before_e, "after": after_e,
            "direction": edir if edir is not None else "unknown"
        }
    if any_dec and not (any_inc or any_no):
        e_sum = "decrease"
    elif any_inc and not (any_dec or any_no):
        e_sum = "increase"
    elif any_no and not (any_dec or any_inc):
        e_sum = "no_change"
    elif any_known:
        e_sum = "mixed"
    else:
        e_sum = "unknown"

    orient = "forward" if label == "c_h_activation" else ("reverse" if label == "c_h_activation_reversed" else "none")

    facts = {
        "reactant_has_ch_sigma": _reactant_has_CH_sigma(rec),
        "hc_sigma_broken": hc_broken,
        "hx_sigma_formed_nonmetal": hx_formed,
        "same_hydrogen": same_H,
        "h_m_sigma_formed": hm_formed,
        "orientation": orient,
        "reverse_cmd": orient == "reverse",
        "chosen_hydrogen": Hpicked,
        "metal_electrons_summary": e_sum,
        "metal_electrons": elec,
        "hc_broken_examples": hc_ex,
        "hx_formed_examples": hx_ex,
        "hm_formed_examples": hm_ex,
    }

    # union of relevant σ pairs for tagging
    tag_pairs = set()
    for d in (HC_broken_by_H, HX_formed_by_H, HX_broken_by_H, HC_formed_by_H):
        for lst in d.values():
            for a, b, *_ in lst:
                tag_pairs.add(frozenset((a, b)))

    # minimal required pairs for forward CMD
    req_pairs_forward = set()
    if label == "c_h_activation" and Hpicked in HC_broken_by_H and Hpicked in HX_formed_by_H:
        req_pairs_forward.add(frozenset(HC_broken_by_H[Hpicked][0][0:2]))
        req_pairs_forward.add(frozenset(HX_formed_by_H[Hpicked][0][0:2]))

    return facts, tag_pairs, req_pairs_forward, label

# Keep facts rich internally, but expose only a compact training signal.
def _select_ch_signals(facts: dict) -> dict:
    return {
        "reactant_has_ch_sigma": facts["reactant_has_ch_sigma"],
        "hc_sigma_broken": facts["hc_sigma_broken"],
        "hx_sigma_formed_nonmetal": facts["hx_sigma_formed_nonmetal"],
        "same_hydrogen": facts["same_hydrogen"],
        "h_m_sigma_formed": facts["h_m_sigma_formed"],
        "reverse_cmd": facts["reverse_cmd"],                # keep this; helps model learn the strict rule
        "metal_electrons": facts["metal_electrons"],
        #"metal_electrons_summary": facts["metal_electrons_summary"],
        # intentionally omit: orientation, chosen_hydrogen, examples
    }

# =============================================================================
# --------------------- POSITIVE: forward CMD only ----------------------------
# =============================================================================

def determine_ch_activation_inplace(rec: dict) -> Optional[dict]:
    facts, tag_pairs, req_pairs_forward, label = ch_eval_facts(rec)

    # strict: only forward CMD is positive
    if label != "c_h_activation":
        return None

    # Tag required pairs & split target pairs
    _rebuild_bond_changes_with_tags(rec, req_pairs_forward)  # keep your existing helper
    split_required_optional_pairs_inplace(rec, req_pairs_forward)

    expl = f"Detected CMD (forward): H {facts.get('chosen_hydrogen')} has H–C σ-bond broken and H–X σ-bond formed."
    rec["deterministic"] = {"reaction_class": "c_h_activation", "explanation": expl}
    rec.setdefault("target", {})["signals"] = _select_ch_signals(facts)  # attach structured evidence
    #rec.setdefault("target", {})["signals"] = facts  # attach structured evidence
    replace_task_with_deterministic(rec)
    return rec

# =============================================================================
# --------------------- NEGATIVE: rule-by-rule failure ------------------------
# =============================================================================

def determine_ch_activation_failed_inplace(rec: dict) -> Optional[dict]:
    # Evaluate once; share with positive path
    facts, tag_pairs, req_pairs_forward, label = ch_eval_facts(rec)

    # Guard: if positive, do not emit a failed record
    if label == "c_h_activation":
        return None

    # Collect ALL reasons from facts (no early returns)
    reasons = []
    if not facts["reactant_has_ch_sigma"]:
        reasons.append("No C–H σ bond exists on the reactant side")
    if not facts["hc_sigma_broken"]:
        reasons.append("No H–C σ bond is broken in reactive_pairs")
    if not facts["hx_sigma_formed_nonmetal"]:
        reasons.append("No H–X σ bond (X non-metal, X≠C) is formed in reactive_pairs")
    if facts["hc_sigma_broken"] and facts["hx_sigma_formed_nonmetal"] and not facts["same_hydrogen"]:
        reasons.append("H–C broken and H–X formed occur on different hydrogens (must involve the same H)")
    if facts["h_m_sigma_formed"]:
        reasons.append("H–M σ bond is formed (acceptor is a metal), indicative of β-hydride elimination, not CMD")
    if facts["metal_electrons_summary"] in ("increase", "decrease", "mixed"):
        dets = []
        for m, d in (facts.get("metal_electrons") or {}).items():
            if d.get("direction") in ("increase", "decrease"):
                dets.append(f"{m}: {d.get('before')} → {d.get('after')} ({d.get('direction')})")
        if dets:
            reasons.append("Metal center electron count changes (CMD should not change metal electrons): " + "; ".join(dets))
        else:
            reasons.append("Metal center electron count changes (CMD should not change metal electrons)")
    if facts["orientation"] == "reverse":
        reasons.append(f"Reverse CMD detected on {facts.get('chosen_hydrogen')}; reverse CMD is not C–H activation")

    if not reasons:
        return None  # nothing to report

    # Tag relevant σ pairs for inspection
    _rebuild_bond_changes_with_tags(rec, tag_pairs)
    split_required_optional_pairs_inplace(rec, tag_pairs)

    rec["deterministic"] = {
        "reaction_class": "not_c_h_activation",
        "explanation": "; ".join(reasons),
    }
    rec.setdefault("target", {})["signals"] = _select_ch_signals(facts)  # same evidence used for positives
    #rec.setdefault("target", {})["signals"] = facts  # same evidence used for positives
    replace_task_with_deterministic(rec)
    return rec

# =============================================================================
# --------------------------------- CLI ---------------------------------------
# =============================================================================

def main():
    ap = argparse.ArgumentParser(
        description="C–H activation (CMD) checker with negative outputs. "
                    "Writes CH-*.json for forward CMD and CH_Failed-*.json otherwise."
    )
    ap.add_argument("path", type=str, help="Path to deterministic_*.clean.json OR a directory containing them.")
    args = ap.parse_args()

    # 1) Positive: forward CMD only → CH-*.json
    process_path(Path(args.path), determine_ch_activation_inplace, prefix="CH")

    # 2) Negative: anything not passing forward CMD (including reverse CMD) → CH_Failed-*.json
    process_path(Path(args.path), determine_ch_activation_failed_inplace, prefix="CH_Failed")


if __name__ == "__main__":
    main()

