#!/usr/bin/env python3
# COPIED FROM /groups/bsavoie2/zli43/RxnClass-Json/Oxidative_Addition/Gemma3/HTQwen-Best/Increase_Alpha/Alpha-1024/Qwen2.5/TM/123025-best/ADJ-LIST/2epoch/ResponseFocus/6epoch/eval_pn_format_batched-HF-3.py
"""
eval_pn_format_batched.py

Batched evaluation using HuggingFace + PEFT for faster inference.
Based on eval_pn_format_v2.py with batched generation support.

Usage:
  python eval_pn_format_batched.py --test test.jsonl
  python eval_pn_format_batched.py --test test.jsonl --batch-size 16
  python eval_pn_format_batched.py --test test.jsonl --skip-plausibility --batch-size 32
"""

import os, json, re, argparse
from pathlib import Path
from typing import List, Tuple, Set, Dict, Any, Optional

import torch
import time
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel

# -----------------------------
# Env-configurable knobs
# -----------------------------
BASE_MODEL   = os.environ.get("BASE_MODEL",  "Qwen/Qwen2.5-3B-Instruct")
ADAPTER_DIR  = os.environ.get("ADAPTER_DIR", "runs/final/")
MAX_SEQ_LEN  = int(os.environ.get("MAX_SEQ_LEN", "2048"))

HF_CACHE = os.environ.get("HF_HOME", None)
ENABLE_FLASH_ATTN = os.environ.get("FLASH_ATTN", "1") == "1"

# -----------------------------
# σ-toggle helpers
# -----------------------------
SIGMA = {1, 2, 3}
TRANS_RE = re.compile(r'^\s*(NaN|0|1|2|3)\s*->\s*(NaN|0|1|2|3)\s*$', re.I)

def normalize_transition_label(t: str, collapse_nan_zero: bool = False) -> str:
    m = TRANS_RE.match(t.strip())
    if not m:
        return t.strip()
    before, after = m.group(1), m.group(2)
    if collapse_nan_zero:
        if before.lower() == "nan":
            before = "0"
        if after.lower() == "nan":
            after = "0"
    return f"{before} -> {after}"

def parse_order_token(tok: str):
    t = tok.strip()
    if t.lower() == "nan":
        return None
    return int(t)

def is_sigma_toggle(before_str: str, after_str: str) -> bool:
    b = parse_order_token(before_str)
    a = parse_order_token(after_str)
    b_sigma = (b in SIGMA)
    a_sigma = (a in SIGMA)
    return b_sigma != a_sigma

def transition_kind(before_str: str, after_str: str):
    b = parse_order_token(before_str)
    a = parse_order_token(after_str)
    b_sigma = (b in SIGMA)
    a_sigma = (a in SIGMA)
    if b_sigma and not a_sigma:
        return "break"
    if (not b_sigma) and a_sigma:
        return "form"
    return None

def transition_kind_str(t: str):
    m = TRANS_RE.match(t.strip())
    if not m:
        return None
    return transition_kind(m.group(1), m.group(2))

def filter_sigma_toggles(pairs: List[List[str]]):
    kept = []
    stats = {"missing_label": 0, "bad_label": 0, "non_sigma": 0}
    for p in pairs or []:
        if not isinstance(p, (list, tuple)) or len(p) < 3:
            stats["missing_label"] += 1
            continue
        a, b, t = str(p[0]), str(p[1]), str(p[2])
        m = TRANS_RE.match(t)
        if not m:
            stats["bad_label"] += 1
            continue
        if is_sigma_toggle(m.group(1), m.group(2)):
            kept.append([a, b, f"{m.group(1)} -> {m.group(2)}"])
        else:
            stats["non_sigma"] += 1
    return kept, stats

def pairs_to_endpoints_set(x) -> Set[Tuple[str, str]]:
    out = set()
    for itm in x or []:
        if isinstance(itm, (list, tuple)) and len(itm) >= 2:
            a, b = str(itm[0]), str(itm[1])
            out.add(tuple(sorted((a, b))))
    return out

def pairs_to_transitions_map(pairs: List[List[str]]) -> Dict[Tuple[str, str], str]:
    m = {}
    for p in pairs or []:
        if len(p) >= 3 and TRANS_RE.match(str(p[2])):
            key = tuple(sorted((str(p[0]), str(p[1]))))
            m[key] = str(p[2]).strip()
    return m

def split_kinds(trans_map: Dict[Tuple[str, str], str]):
    forms, breaks = set(), set()
    for k, t in (trans_map or {}).items():
        kind = transition_kind_str(t)
        if kind == "form":
            forms.add(k)
        elif kind == "break":
            breaks.add(k)
    return forms, breaks

def atoms_to_set(x) -> Set[str]:
    return set(map(str, x or []))

# -----------------------------
# P| / N| parsing
# -----------------------------
PN_HEAD_RE = re.compile(r'^\s*([PN])\s*\|\s*(.*)\s*$', re.I)
PAIR_SPLIT_RE = re.compile(r'[;\s]+')
PN_PAIR_RE = re.compile(
    r'^\s*([A-Za-z]+\d+)\s*-\s*([A-Za-z]+\d+)\s*:\s*([nN0-3])\s*>\s*([nN0-3])\s*$'
)

def pn_to_legacy_pairs(txt: str) -> Tuple[bool, List[List[str]]]:
    m = PN_HEAD_RE.match(txt.strip())
    if not m:
        raise ValueError("not pn format")
    head = m.group(1).upper()
    body = (m.group(2) or "").strip()

    if head == "N" or body.upper() == "NONE" or body == "":
        return False, []

    pairs = []
    for part in PAIR_SPLIT_RE.split(body):
        if not part:
            continue
        pm = PN_PAIR_RE.match(part)
        if not pm:
            continue
        a, b, before, after = pm.group(1), pm.group(2), pm.group(3), pm.group(4)
        before = "NaN" if before.lower() == "n" else before
        after  = "NaN" if after.lower() == "n" else after
        pairs.append([a, b, f"{before} -> {after}"])
    plausible = len(pairs) > 0
    return plausible, pairs

# -----------------------------
# pairs-only parsing (no P| / N|)
# -----------------------------
PAIRS_ONLY_HINT_RE = re.compile(r':[nN0-3]\s*>\s*[nN0-3]')
PO_PAIR_RE = re.compile(
    r'^\s*([A-Za-z]+\d+)\s*-\s*([A-Za-z]+\d+)\s*:\s*([nN0-3])\s*>\s*([nN0-3])\s*$'
)

def pairs_only_to_legacy_pairs(txt: str) -> List[List[str]]:
    s = (txt or "").strip()
    if not s or s.upper() == "NONE":
        return []
    pairs = []
    for part in PAIR_SPLIT_RE.split(s):
        if not part:
            continue
        pm = PO_PAIR_RE.match(part)
        if not pm:
            continue
        a, b, before, after = pm.group(1), pm.group(2), pm.group(3), pm.group(4)
        before = "NaN" if before.lower() == "n" else before
        after  = "NaN" if after.lower() == "n" else after
        pairs.append([a, b, f"{before} -> {after}"])
    return pairs

# -----------------------------
# I/O + parsing
# -----------------------------
def read_jsonl(p: Path):
    with p.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)

def parse_model_output(txt: str, skip_plausibility: bool = False):
    """Parse model output. Supports legacy JSON, compact P|/N|, or pairs-only format."""
    s = (txt or "").strip()

    # Try compact P| / N| format first
    if PN_HEAD_RE.match(s):
        plaus, pairs = pn_to_legacy_pairs(s)
        if skip_plausibility:
            plaus = True
        atoms = sorted({a for p in pairs for a in p[:2]})
        return {"plausible": plaus, "reactive_pairs": pairs, "reactive_atoms": atoms}

    # Try pairs-only format (no P|/N|)
    if s.upper() == "NONE" or PAIRS_ONLY_HINT_RE.search(s):
        pairs = pairs_only_to_legacy_pairs(s)
        plaus = (len(pairs) > 0)
        if skip_plausibility:
            plaus = True
        atoms = sorted({a for p in pairs for a in p[:2]})
        return {"plausible": plaus, "reactive_pairs": pairs, "reactive_atoms": atoms}

    # Try JSON
    try:
        j = json.loads(s)
        plausible = True if skip_plausibility else bool(j.get("Plausible", j.get("plausible", True)))
        return {
            "plausible": plausible,
            "reactive_pairs": j.get("reactive_pairs", []),
            "reactive_atoms": j.get("reactive_atoms", []),
        }
    except Exception:
        pass

    # Legacy tolerant regex fallback
    pair_re = re.compile(
        r'\[\s*"([A-Za-z]+\d+)"\s*,\s*"([A-Za-z]+\d+)"\s*(?:,\s*"([^"]*?)")?\s*\]'
    )
    atom_re = re.compile(r'"([A-Za-z]+\d+)"')

    plaus = True
    if (not skip_plausibility):
        m = re.search(r'"Plausible"\s*:\s*(true|false)', s, re.I)
        if m:
            plaus = (m.group(1).lower() == "true")

    trip = pair_re.findall(s)
    pairs = [[a, b, c] if c else [a, b] for a, b, c in trip]
    atoms = sorted({a for p in pairs for a in p[:2]}) if pairs else atom_re.findall(s)
    return {"plausible": (True if skip_plausibility else plaus), "reactive_pairs": pairs, "reactive_atoms": atoms}

def build_prompt(row, tok, use_chat_template: bool):
    user_prompt = row["prompt"].strip()
    if use_chat_template:
        messages = [{"role": "user", "content": user_prompt}]
        return tok.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
    else:
        return user_prompt

def parse_gold(row, skip_plaus: bool):
    """Parse gold labels from row."""
    resp = row.get("response", "")

    # Gold can be P|/N| format
    if isinstance(resp, str) and PN_HEAD_RE.match(resp.strip()):
        plaus, pairs = pn_to_legacy_pairs(resp)
        return plaus, pairs, set(a for uv in pairs_to_endpoints_set(pairs) for a in uv)

    # Gold can be pairs-only format (no P|/N|)
    if isinstance(resp, str):
        s = resp.strip()
        if s.upper() == "NONE" or PAIRS_ONLY_HINT_RE.search(s):
            pairs = pairs_only_to_legacy_pairs(s)
            plaus = (len(pairs) > 0)
            return plaus, pairs, set(a for uv in pairs_to_endpoints_set(pairs) for a in uv)

    # Otherwise assume legacy JSON
    gold = resp if isinstance(resp, dict) else json.loads(resp)
    pairs_raw = gold.get("reactive_pairs", [])
    if skip_plaus:
        plaus = len(pairs_raw) > 0
    else:
        plaus = bool(gold.get("Plausible", gold.get("plausible", True)))
    atoms = atoms_to_set(gold.get("reactive_atoms", []))
    return plaus, pairs_raw, atoms

# -----------------------------
# Batched generation
# -----------------------------
def batch_generate(model, tok, prompts: List[str], gen_cfg: dict) -> Tuple[List[str], int]:
    """Generate responses for a batch of prompts."""
    # Tokenize with padding (left padding for generation)
    enc = tok(
        prompts,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=MAX_SEQ_LEN,
    )
    enc = {k: v.to(model.device) for k, v in enc.items()}
    
    # Get the padded input length
    padded_input_length = enc["input_ids"].shape[1]
    
    with torch.inference_mode():
        outputs = model.generate(
            **enc,
            **gen_cfg,
        )
    
    # Decode each output
    # With left padding, the structure is:
    # Input:  [PAD, PAD, ..., real_input_tokens]
    # Output: [PAD, PAD, ..., real_input_tokens, generated_tokens, EOS, PAD?, ...]
    # 
    # All inputs are padded to same length, so generated tokens start at padded_input_length
    generated_texts = []
    total_new_tokens = 0
    
    for i, out in enumerate(outputs):
        # Get only the newly generated part (after the padded input)
        new_token_ids = out[padded_input_length:]
        
        # Decode with skip_special_tokens to remove EOS/PAD
        text = tok.decode(new_token_ids, skip_special_tokens=True)
        generated_texts.append(text.strip())
        
        # Count non-special tokens for throughput calculation
        # (exclude padding and EOS from count)
        non_special = [t for t in new_token_ids.tolist() 
                       if t != tok.pad_token_id and t != tok.eos_token_id]
        total_new_tokens += len(non_special)
    
    return generated_texts, total_new_tokens

def chunks(lst, n):
    """Yield successive n-sized chunks from lst."""
    for i in range(0, len(lst), n):
        yield lst[i:i + n]

def length_sorted_batches(rows: List[dict], batch_size: int, tok, use_chat: bool):
    """
    Sort rows by prompt length and batch together similar lengths.
    Returns batches with original indices for reordering results.
    """
    # Calculate prompt lengths
    indexed_rows = []
    for i, row in enumerate(rows):
        prompt = build_prompt(row, tok, use_chat_template=use_chat)
        indexed_rows.append((i, row, len(prompt)))
    
    # Sort by length
    indexed_rows.sort(key=lambda x: x[2])
    
    # Create batches
    batches = []
    for chunk in chunks(indexed_rows, batch_size):
        indices = [x[0] for x in chunk]
        batch_rows = [x[1] for x in chunk]
        batches.append((indices, batch_rows))
    
    return batches

# -----------------------------
# Model loading (HF + PEFT)
# -----------------------------
def load_model_and_tok():
    """Load model using HuggingFace + PEFT (same as original eval script)."""
    print(f"Loading tokenizer from {BASE_MODEL}...")
    tok = AutoTokenizer.from_pretrained(BASE_MODEL, use_fast=True, cache_dir=HF_CACHE)
    tok.padding_side = "left"  # Critical for batched generation
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token

    print(f"Loading base model from {BASE_MODEL}...")
    model_kwargs = dict(
        torch_dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True,
    )
    if ENABLE_FLASH_ATTN:
        model_kwargs["attn_implementation"] = "flash_attention_2"

    try:
        base = AutoModelForCausalLM.from_pretrained(BASE_MODEL, cache_dir=HF_CACHE, **model_kwargs)
    except Exception:
        if "attn_implementation" in model_kwargs:
            print(f"[warn] FlashAttention-2 failed; retrying without it.")
            model_kwargs.pop("attn_implementation", None)
            base = AutoModelForCausalLM.from_pretrained(BASE_MODEL, cache_dir=HF_CACHE, **model_kwargs)
        else:
            raise

    adapter_path = Path(ADAPTER_DIR)
    if adapter_path.exists():
        print(f"Loading adapter from: {adapter_path}")
        model = PeftModel.from_pretrained(base, str(adapter_path), local_files_only=True)
    else:
        print(f"Loading adapter from HuggingFace: {ADAPTER_DIR}")
        model = PeftModel.from_pretrained(base, ADAPTER_DIR)

    model.eval()
    return tok, model

# -----------------------------
# Main evaluation
# -----------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", type=Path, required=True, help="Path to test.jsonl")
    ap.add_argument("--max", type=int, default=None, help="Evaluate at most N examples")
    ap.add_argument("--max-new", type=int, default=128, help="Max new tokens to generate")
    ap.add_argument("--batch-size", type=int, default=16, help="Batch size for generation")
    ap.add_argument("--temperature", type=float, default=0.0, help="0.0 = greedy")
    ap.add_argument("--no-chat-template", action="store_true")
    ap.add_argument("--skip-plausibility", action="store_true",
                    help="Skip plausibility evaluation (treat all as plausible)")
    ap.add_argument("--predict-reactive-atoms", dest="predict_atoms", action="store_true", default=True)
    ap.add_argument("--no-reactive-atoms", dest="predict_atoms", action="store_false")
    ap.add_argument("--verbose", "-v", action="store_true", help="Print per-example results")
    ap.add_argument("--debug-first", type=int, default=0, 
                    help="Debug: compare batched vs single generation for first N examples")
    ap.add_argument("--no-length-sort", action="store_true",
                    help="Disable length-based sorting (process in original order)")
    ap.add_argument("--output", "-o", type=Path, default=None,
                    help="Save predictions to CSV file for inspection")

    args = ap.parse_args()

    # Performance settings
    torch.backends.cuda.matmul.allow_tf32 = True
    try:
        torch.set_float32_matmul_precision("high")
    except Exception:
        pass

    tok, model = load_model_and_tok()
    
    gen_cfg = dict(
        max_new_tokens=args.max_new,
        do_sample=(args.temperature > 0),
        temperature=args.temperature if args.temperature > 0 else None,
        top_p=None if args.temperature == 0 else 0.9,
        repetition_penalty=1.0,
        pad_token_id=tok.pad_token_id,
        eos_token_id=tok.eos_token_id,
        use_cache=True,
    )

    # Metrics
    app_tp = app_tn = app_fp = app_fn = 0
    pair_tp = pair_fp = pair_fn = 0
    form_tp = form_fp = form_fn = 0
    break_tp = break_fp = break_fn = 0
    atom_tp = atom_fp = atom_fn = 0
    trans_correct = 0
    trans_correct_relaxed = 0
    examples = 0

    bo_tp = bo_fp = bo_fn = 0
    bo_eq_tp = bo_eq_fp = bo_eq_fn = 0

    pred_missing_label = pred_bad_label = pred_non_sigma = 0

    total_token_time = 0.0
    total_gen_time = 0.0
    total_new_tokens = 0

    use_chat = not args.no_chat_template
    skip_plaus = args.skip_plausibility

    # Load all data
    print(f"Loading test data from {args.test}...")
    all_rows = list(read_jsonl(args.test))
    if args.max is not None:
        all_rows = all_rows[:args.max]
    print(f"Loaded {len(all_rows)} examples")

    # Create batches
    if args.no_length_sort:
        print(f"Creating sequential batches with batch_size={args.batch_size} (no length sorting)...")
        batches = []
        for chunk in chunks(list(enumerate(all_rows)), args.batch_size):
            indices = [x[0] for x in chunk]
            batch_rows = [x[1] for x in chunk]
            batches.append((indices, batch_rows))
    else:
        print(f"Creating length-sorted batches with batch_size={args.batch_size}...")
        batches = length_sorted_batches(all_rows, args.batch_size, tok, use_chat)
    print(f"Created {len(batches)} batches")
    
    # Debug mode: compare batched vs single generation
    if args.debug_first > 0:
        print(f"\n{'='*60}")
        print(f"DEBUG: Comparing batched vs single generation for first {args.debug_first} examples")
        print(f"{'='*60}")
        
        debug_rows = all_rows[:args.debug_first]
        debug_prompts = [build_prompt(row, tok, use_chat_template=use_chat) for row in debug_rows]
        
        # Single generation (ground truth)
        print("\nSingle generation:")
        single_results = []
        for i, prompt in enumerate(debug_prompts):
            enc = tok(prompt, return_tensors="pt")
            enc = {k: v.to(model.device) for k, v in enc.items()}
            with torch.inference_mode():
                out = model.generate(**enc, **gen_cfg)
            gen_text = tok.decode(out[0][enc["input_ids"].shape[1]:], skip_special_tokens=True)
            single_results.append(gen_text.strip())
            print(f"  [{i}] {gen_text.strip()[:80]}...")
        
        # Batched generation
        print(f"\nBatched generation (batch_size={args.batch_size}):")
        batched_results, _ = batch_generate(model, tok, debug_prompts, gen_cfg)
        for i, gen_text in enumerate(batched_results):
            print(f"  [{i}] {gen_text.strip()[:80]}...")
        
        # Compare
        print(f"\nComparison:")
        matches = 0
        for i, (single, batched) in enumerate(zip(single_results, batched_results)):
            match = single.strip() == batched.strip()
            matches += int(match)
            status = "✓ MATCH" if match else "✗ DIFF"
            print(f"  [{i}] {status}")
            if not match:
                print(f"       Single:  {single[:60]}...")
                print(f"       Batched: {batched[:60]}...")
        
        print(f"\nMatched: {matches}/{len(single_results)} ({100*matches/len(single_results):.1f}%)")
        print(f"{'='*60}\n")
        
        if matches < len(single_results):
            print("WARNING: Batched generation differs from single! Results may be degraded.")
            print("This is a known issue with padding in batched generation.\n")
    
    # Store results by original index
    all_results = [None] * len(all_rows)

    # Process in batches
    print(f"Running batched inference...")
    t_total_start = time.perf_counter()
    
    processed = 0
    for batch_idx, (indices, batch_rows) in enumerate(batches):
        # Build prompts
        t_tok0 = time.perf_counter()
        prompts = [build_prompt(row, tok, use_chat_template=use_chat) for row in batch_rows]
        t_tok1 = time.perf_counter()
        total_token_time += (t_tok1 - t_tok0)
        
        # Generate
        t_gen0 = time.perf_counter()
        gen_texts, batch_new_tokens = batch_generate(model, tok, prompts, gen_cfg)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t_gen1 = time.perf_counter()
        total_gen_time += (t_gen1 - t_gen0)
        
        # Count new tokens
        total_new_tokens += batch_new_tokens
        
        # Store results with original indices
        for orig_idx, row, gen_text in zip(indices, batch_rows, gen_texts):
            all_results[orig_idx] = (row, gen_text)
        
        processed += len(batch_rows)
        
        # Progress
        if (batch_idx + 1) % 10 == 0 or batch_idx == len(batches) - 1:
            print(f"  Processed {processed}/{len(all_rows)} examples ({100*processed/len(all_rows):.1f}%)")

    # Collection for CSV output
    output_records = []

    # Now process all results in original order
    for example_idx, (row, gen_text) in enumerate(all_results):
        if row is None:
            continue
            
        # Parse gold
        gold_plaus, gold_pairs_raw, gold_atoms = parse_gold(row, skip_plaus)
        gold_pairs, _ = filter_sigma_toggles(gold_pairs_raw)
        gold_endpoints = pairs_to_endpoints_set(gold_pairs)
        gold_trans = pairs_to_transitions_map(gold_pairs)

        if not args.predict_atoms:
            gold_atoms = {a for uv in gold_endpoints for a in uv}

        # Parse prediction
        pred = parse_model_output(gen_text, skip_plausibility=skip_plaus)
        pred_plaus = (len(pred.get("reactive_pairs", [])) > 0) if skip_plaus else bool(pred.get("plausible", True))
        pred_pairs_raw = pred.get("reactive_pairs", [])
        pred_atoms_raw = pred.get("reactive_atoms", [])

        # Applicability (only if NOT skipping plausibility)
        if not skip_plaus:
            if gold_plaus and pred_plaus: app_tp += 1
            elif (not gold_plaus) and (not pred_plaus): app_tn += 1
            elif (not gold_plaus) and pred_plaus: app_fp += 1
            else: app_fn += 1

        # Process predictions
        if not pred_plaus and not skip_plaus:
            pred_pairs = []
            pred_atoms = set()
        else:
            pred_pairs, stats = filter_sigma_toggles(pred_pairs_raw)
            pred_missing_label += stats["missing_label"]
            pred_bad_label += stats["bad_label"]
            pred_non_sigma += stats["non_sigma"]

            if args.predict_atoms:
                pred_atoms = atoms_to_set(pred_atoms_raw)
            else:
                pred_atoms = {a for uv in pairs_to_endpoints_set(pred_pairs) for a in uv}

        pred_endpoints = pairs_to_endpoints_set(pred_pairs)
        pred_trans = pairs_to_transitions_map(pred_pairs)

        gold_form, gold_break = split_kinds(gold_trans)
        pred_form, pred_break = split_kinds(pred_trans)

        # Collect for CSV output
        if args.output:
            # Format pairs as strings: "A-B:x>y;C-D:x>y"
            def format_pairs(trans_map):
                parts = []
                for (a, b), label in sorted(trans_map.items()):
                    # Convert "X -> Y" to "x>y"
                    m = TRANS_RE.match(label)
                    if m:
                        before = "n" if m.group(1).lower() == "nan" else m.group(1)
                        after = "n" if m.group(2).lower() == "nan" else m.group(2)
                        parts.append(f"{a}-{b}:{before}>{after}")
                    else:
                        parts.append(f"{a}-{b}")
                return ";".join(parts) if parts else "NONE"
            
            # Compute per-example metrics
            tp = len(pred_endpoints & gold_endpoints)
            fp = len(pred_endpoints - gold_endpoints)
            fn = len(gold_endpoints - pred_endpoints)
            prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
            rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
            f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
            
            record = {
                "idx": example_idx,
                "gold_plausible": gold_plaus,
                "pred_plausible": pred_plaus,
                "plaus_correct": gold_plaus == pred_plaus,
                "gold_pairs": format_pairs(gold_trans),
                "pred_pairs": format_pairs(pred_trans),
                "gold_atoms": ";".join(sorted(gold_atoms)) if gold_atoms else "NONE",
                "pred_atoms": ";".join(sorted(pred_atoms)) if pred_atoms else "NONE",
                "pair_tp": tp,
                "pair_fp": fp,
                "pair_fn": fn,
                "pair_prec": round(prec, 4),
                "pair_rec": round(rec, 4),
                "pair_f1": round(f1, 4),
                "raw_output": gen_text.strip(),
            }
            output_records.append(record)

        # Debug prints (only if verbose)
        if args.verbose:
            print(f"\nExample {example_idx + 1}")
            if not skip_plaus:
                print(f"gold_plausible={gold_plaus}  pred_plausible={pred_plaus}")
            print(f"gold_pairs: {gold_endpoints}")
            print(f"pred_pairs: {pred_endpoints}")
            print(f"gold_atoms: {gold_atoms}")
            print(f"pred_atoms: {pred_atoms}")

        # Metrics (only on gold plausible, or all if skip_plausibility)
        if gold_plaus or skip_plaus:
            pair_tp += len(pred_endpoints & gold_endpoints)
            pair_fp += len(pred_endpoints - gold_endpoints)
            pair_fn += len(gold_endpoints - pred_endpoints)

            form_tp += len(pred_form & gold_form)
            form_fp += len(pred_form - gold_form)
            form_fn += len(gold_form - pred_form)

            break_tp += len(pred_break & gold_break)
            break_fp += len(pred_break - gold_break)
            break_fn += len(gold_break - pred_break)

            for k in (pred_endpoints & gold_endpoints):
                p_lab = pred_trans.get(k)
                g_lab = gold_trans.get(k)
                if p_lab == g_lab:
                    trans_correct += 1
                if p_lab is not None and g_lab is not None:
                    if normalize_transition_label(p_lab, collapse_nan_zero=True) == \
                       normalize_transition_label(g_lab, collapse_nan_zero=True):
                        trans_correct_relaxed += 1

            gold_labeled = { (k[0], k[1], gold_trans[k]) for k in gold_trans }
            pred_labeled = { (k[0], k[1], pred_trans[k]) for k in pred_trans }

            gold_labeled_eq = {
                (k[0], k[1], normalize_transition_label(gold_trans[k], collapse_nan_zero=True))
                for k in gold_trans
            }
            pred_labeled_eq = {
                (k[0], k[1], normalize_transition_label(pred_trans[k], collapse_nan_zero=True))
                for k in pred_trans
            }

            bo_tp += len(pred_labeled & gold_labeled)
            bo_fp += len(pred_labeled - gold_labeled)
            bo_fn += len(gold_labeled - pred_labeled)

            bo_eq_tp += len(pred_labeled_eq & gold_labeled_eq)
            bo_eq_fp += len(pred_labeled_eq - gold_labeled_eq)
            bo_eq_fn += len(gold_labeled_eq - pred_labeled_eq)

            atom_tp += len(pred_atoms & gold_atoms)
            atom_fp += len(pred_atoms - gold_atoms)
            atom_fn += len(gold_atoms - pred_atoms)

        examples += 1

    t_total_end = time.perf_counter()

    # Compute metrics
    def prf(tp, fp, fn):
        prec = tp / (tp + fp + 1e-9)
        rec  = tp / (tp + fn + 1e-9)
        f1   = 2*prec*rec / (prec+rec+1e-9)
        return prec, rec, f1

    pP, pR, pF = prf(pair_tp, pair_fp, pair_fn)
    aP, aR, aF = prf(atom_tp, atom_fp, atom_fn)
    fP, fR, fF = prf(form_tp, form_fp, form_fn)
    bP, bR, bF = prf(break_tp, break_fp, break_fn)
    boP, boR, boF = prf(bo_tp, bo_fp, bo_fn)
    boEqP, boEqR, boEqF = prf(bo_eq_tp, bo_eq_fp, bo_eq_fn)

    # Print results
    print("\n" + "="*60)
    print("EVALUATION RESULTS")
    print("="*60)
    print(f"Evaluated examples: {examples}")

    if not skip_plaus:
        app_total = app_tp + app_tn + app_fp + app_fn
        app_acc = (app_tp + app_tn) / max(1, app_total)
        app_sens = app_tp / max(1, app_tp + app_fn)
        app_spec = app_tn / max(1, app_tn + app_fp)

        print("\n--- Applicability ---")
        print(f"TP={app_tp} TN={app_tn} FP={app_fp} FN={app_fn}")
        print(f"Accuracy={app_acc:.3f}  Sensitivity(+)= {app_sens:.3f}  Specificity(-)= {app_spec:.3f}")
    else:
        print("\n--- Applicability: SKIPPED (--skip-plausibility) ---")

    print("\n--- Pair-level ---")
    print(f"TP={pair_tp} FP={pair_fp} FN={pair_fn}")
    print(f"Precision={pP:.3f}  Recall={pR:.3f}  F1={pF:.3f}")

    print("\n--- Atom-level ---")
    print(f"TP={atom_tp} FP={atom_fp} FN={atom_fn}")
    print(f"Precision={aP:.3f}  Recall={aR:.3f}  F1={aF:.3f}")

    print("\n--- Forming-only pair endpoints ---")
    print(f"TP={form_tp} FP={form_fp} FN={form_fn}")
    print(f"Precision={fP:.3f}  Recall={fR:.3f}  F1={fF:.3f}")

    print("\n--- Breaking-only pair endpoints ---")
    print(f"TP={break_tp} FP={break_fp} FN={break_fn}")
    print(f"Precision={bP:.3f}  Recall={bR:.3f}  F1={bF:.3f}")

    print("\n--- Bond-order-labelled pairs (endpoint + 'X -> Y') ---")
    print("Strict (NaN distinct from 0):")
    print(f"  TP={bo_tp} FP={bo_fp} FN={bo_fn}")
    print(f"  Precision={boP:.3f}  Recall={boR:.3f}  F1={boF:.3f}")
    print("Relaxed (NaN treated as 0):")
    print(f"  TP={bo_eq_tp} FP={bo_eq_fp} FN={bo_eq_fn}")
    print(f"  Precision={boEqP:.3f}  Recall={boEqR:.3f}  F1={boEqF:.3f}")

    print("\n--- Transition label correctness (matched endpoints only) ---")
    print(f"Correct labels on matched pairs: {trans_correct}")
    print(f"Relaxed (NaN treated as 0):    {trans_correct_relaxed}")

    print("\n--- σ-toggle adherence (predicted) ---")
    print(f"missing_label={pred_missing_label}  bad_label={pred_bad_label}  non_sigma={pred_non_sigma}")

    print("\n--- Timing ---")
    print(f"Total wall time: {t_total_end - t_total_start:.2f} s ({(t_total_end - t_total_start)/60:.2f} min)")
    print(f"Tokenization time: {total_token_time:.2f} s ({total_token_time/60:.2f} min)")
    print(f"Inference (generate) time: {total_gen_time:.2f} s ({total_gen_time/60:.2f} min)")
    if examples > 0:
        print(f"Avg tokenization time per example: {total_token_time/examples:.4f} s")
        print(f"Avg generation time per example: {total_gen_time/examples:.4f} s")
    if total_new_tokens > 0 and total_gen_time > 0:
        print(f"Throughput: {total_new_tokens/total_gen_time:.2f} generated tokens/s")
    if examples > 0:
        print(f"Examples per second: {examples / total_gen_time:.2f}")

    # Save predictions to CSV if requested
    if args.output and output_records:
        import csv
        
        # Determine columns based on skip_plausibility
        if skip_plaus:
            fieldnames = [
                "idx", "gold_pairs", "pred_pairs", "gold_atoms", "pred_atoms",
                "pair_tp", "pair_fp", "pair_fn", "pair_prec", "pair_rec", "pair_f1",
                "raw_output"
            ]
        else:
            fieldnames = [
                "idx", "gold_plausible", "pred_plausible", "plaus_correct",
                "gold_pairs", "pred_pairs", "gold_atoms", "pred_atoms",
                "pair_tp", "pair_fp", "pair_fn", "pair_prec", "pair_rec", "pair_f1",
                "raw_output"
            ]
        
        with open(args.output, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(output_records)
        
        print(f"\n--- Output ---")
        print(f"Saved {len(output_records)} predictions to: {args.output}")
        
        # Print summary of errors for quick inspection
        errors = [r for r in output_records if r["pair_f1"] < 1.0]
        perfect = [r for r in output_records if r["pair_f1"] == 1.0]
        print(f"Perfect predictions: {len(perfect)}/{len(output_records)} ({100*len(perfect)/len(output_records):.1f}%)")
        print(f"Imperfect predictions: {len(errors)}/{len(output_records)} ({100*len(errors)/len(output_records):.1f}%)")
        
        if not skip_plaus:
            plaus_errors = [r for r in output_records if not r["plaus_correct"]]
            print(f"Plausibility errors: {len(plaus_errors)}/{len(output_records)} ({100*len(plaus_errors)/len(output_records):.1f}%)")

if __name__ == "__main__":
    main()

