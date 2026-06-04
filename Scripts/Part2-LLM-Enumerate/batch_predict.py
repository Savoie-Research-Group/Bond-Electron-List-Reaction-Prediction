#!/usr/bin/env python3
"""
batch_predict.py

Batch-parallel prediction script for reactive bond changes.
Supports multiclass and rxnclass-specific prediction modes.

Usage:
  # Multiclass prediction (default)
  python batch_predict.py --input molecules.jsonl --output predictions.jsonl --mode multiclass

  # Rxnclass-specific prediction
  python batch_predict.py --input molecules.jsonl --output predictions.jsonl --mode rxnclass

  # With custom batch size
  python batch_predict.py -i input.jsonl -o output.jsonl --batch-size 16

  # With custom model/adapter
  BASE_MODEL=Qwen/Qwen2.5-3B-Instruct ADAPTER_DIR=./my_adapter python batch_predict.py -i input.jsonl -o output.jsonl

Environment variables:
  BASE_MODEL   - HuggingFace model name (default: Qwen/Qwen2.5-3B-Instruct)
  ADAPTER_DIR  - Path to PEFT adapter (default: runs/final/)
  MAX_SEQ_LEN  - Maximum sequence length (default: 2048)
  FLASH_ATTN   - Enable Flash Attention (default: 1)
"""

import os
import json
import argparse
import time
from pathlib import Path
from typing import List, Dict, Any, Optional

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel

# -----------------------------
# Configuration (env-configurable)
# -----------------------------
BASE_MODEL  = os.environ.get("BASE_MODEL", "Qwen/Qwen2.5-3B-Instruct")
ADAPTER_DIR = os.environ.get("ADAPTER_DIR", "runs/final/")
MAX_SEQ_LEN = int(os.environ.get("MAX_SEQ_LEN", "2048"))
HF_CACHE    = os.environ.get("HF_HOME", None)
ENABLE_FLASH_ATTN = os.environ.get("FLASH_ATTN", "1") == "1"

# Prompt key mapping
PROMPT_KEYS = {
    "multiclass": "multiclass_prompt",
    "rxnclass": "rxnclass_prompt",
}

# -----------------------------
# I/O
# -----------------------------
def read_jsonl(path: Path):
    """Read JSONL file."""
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def write_jsonl(records: List[dict], path: Path):
    """Write records to JSONL file."""
    with path.open("w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


# -----------------------------
# Model loading
# -----------------------------
def load_model_and_tokenizer():
    """Load model with PEFT adapter."""
    print(f"[info] Loading tokenizer from {BASE_MODEL}...")
    tok = AutoTokenizer.from_pretrained(BASE_MODEL, use_fast=True, cache_dir=HF_CACHE)
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token

    print(f"[info] Loading base model from {BASE_MODEL}...")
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
            print("[warn] FlashAttention-2 failed; retrying without it.")
            model_kwargs.pop("attn_implementation", None)
            base = AutoModelForCausalLM.from_pretrained(BASE_MODEL, cache_dir=HF_CACHE, **model_kwargs)
        else:
            raise

    adapter_path = Path(ADAPTER_DIR)
    if adapter_path.exists():
        print(f"[info] Loading adapter from: {adapter_path}")
        model = PeftModel.from_pretrained(base, str(adapter_path), local_files_only=True)
    else:
        print(f"[info] Loading adapter from HuggingFace: {ADAPTER_DIR}")
        model = PeftModel.from_pretrained(base, ADAPTER_DIR)

    model.eval()
    return tok, model


# -----------------------------
# Prompt building
# -----------------------------
def build_prompt(user_prompt: str, tok, use_chat_template: bool = True) -> str:
    """Build prompt with chat template."""
    if use_chat_template:
        messages = [{"role": "user", "content": user_prompt}]
        return tok.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
    return user_prompt


# -----------------------------
# Batch Generation
# -----------------------------
def generate_batch(model, tok, prompts: List[str], gen_cfg: dict) -> List[str]:
    """Generate responses for a batch of prompts."""
    enc = tok(
        prompts,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=MAX_SEQ_LEN,
    )
    enc = {k: v.to(model.device) for k, v in enc.items()}
    
    padded_input_length = enc["input_ids"].shape[1]
    
    with torch.inference_mode():
        outputs = model.generate(**enc, **gen_cfg)
    
    generated_texts = []
    for out in outputs:
        new_token_ids = out[padded_input_length:]
        text = tok.decode(new_token_ids, skip_special_tokens=True)
        generated_texts.append(text.strip())
    
    return generated_texts


# -----------------------------
# Main
# -----------------------------
def main():
    parser = argparse.ArgumentParser(
        description="Batch prediction for reactive bond changes",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Multiclass prediction
  python batch_predict.py -i molecules.jsonl -o predictions.jsonl --mode multiclass
  
  # Rxnclass-specific prediction with batch size 16
  python batch_predict.py -i molecules.jsonl -o predictions.jsonl --mode rxnclass --batch-size 16
  
Environment variables:
  BASE_MODEL   - HuggingFace model (default: Qwen/Qwen2.5-3B-Instruct)
  ADAPTER_DIR  - PEFT adapter path (default: runs/final/)
        """
    )
    parser.add_argument("-i", "--input", type=Path, required=True, 
                        help="Input JSONL file with multiclass_prompt/rxnclass_prompt")
    parser.add_argument("-o", "--output", type=Path, required=True, 
                        help="Output JSONL file")
    parser.add_argument("--mode", choices=["multiclass", "rxnclass"], default="multiclass",
                        help="Prediction mode: 'multiclass' or 'rxnclass' (default: multiclass)")
    parser.add_argument("--batch-size", type=int, default=8, 
                        help="Batch size for inference (default: 8)")
    parser.add_argument("--max-new", type=int, default=128, 
                        help="Max new tokens to generate (default: 128)")
    parser.add_argument("--temperature", type=float, default=0.0, 
                        help="Sampling temperature, 0.0 = greedy (default: 0.0)")
    parser.add_argument("--no-chat-template", action="store_true", 
                        help="Don't use chat template")
    parser.add_argument("-v", "--verbose", action="store_true", 
                        help="Verbose output")
    parser.add_argument("--start-idx", type=int, default=0,
                        help="Start index for processing (default: 0)")
    parser.add_argument("--end-idx", type=int, default=None,
                        help="End index for processing (default: None = all)")
    
    args = parser.parse_args()
    
    # Determine prompt key
    prompt_key = PROMPT_KEYS[args.mode]
    print(f"[info] Mode: {args.mode}")
    print(f"[info] Using prompt key: {prompt_key}")
    
    # Performance settings
    torch.backends.cuda.matmul.allow_tf32 = True
    try:
        torch.set_float32_matmul_precision("high")
    except Exception:
        pass
    
    # Load model
    tok, model = load_model_and_tokenizer()
    
    # Generation config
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
    
    use_chat = not args.no_chat_template
    
    # Load data
    print(f"[info] Loading data from {args.input}...")
    all_rows = list(read_jsonl(args.input))
    
    # Apply index range
    start_idx = args.start_idx
    end_idx = args.end_idx if args.end_idx is not None else len(all_rows)
    rows = all_rows[start_idx:end_idx]
    
    print(f"[info] Total entries in file: {len(all_rows)}")
    print(f"[info] Processing entries {start_idx} to {end_idx} ({len(rows)} entries)")
    print(f"[info] Batch size: {args.batch_size}")
    
    # Validate that prompt key exists
    if rows and prompt_key not in rows[0]:
        available_keys = list(rows[0].keys())
        print(f"[error] Prompt key '{prompt_key}' not found in input!")
        print(f"[error] Available keys: {available_keys}")
        return
    
    # Generate predictions
    results = []
    t_start = time.perf_counter()
    total_batches = (len(rows) + args.batch_size - 1) // args.batch_size
    
    for batch_idx, batch_start in enumerate(range(0, len(rows), args.batch_size)):
        batch_end = min(batch_start + args.batch_size, len(rows))
        batch_rows = rows[batch_start:batch_end]
        
        # Build prompts
        user_prompts = [row[prompt_key] for row in batch_rows]
        prompts = [build_prompt(p, tok, use_chat) for p in user_prompts]
        
        # Generate
        t_batch_start = time.perf_counter()
        predictions = generate_batch(model, tok, prompts, gen_cfg)
        t_batch_end = time.perf_counter()
        
        # Store results
        for i, (row, pred) in enumerate(zip(batch_rows, predictions)):
            global_idx = start_idx + batch_start + i
            result = {
                "idx": global_idx,
                "parent_path": row.get("parent_path", ""),
                "mode": args.mode,
                "prompt": row[prompt_key],
                "prediction": pred,
            }
            
            # Optionally include other useful fields
            if "reactant_graph" in row:
                result["reactant_graph"] = row["reactant_graph"]
            if "reactant_geom" in row:
                result["reactant_geom"] = row["reactant_geom"]
            
            results.append(result)
            
            if args.verbose:
                print(f"  [{global_idx}] {row.get('parent_path', 'unknown')}")
                print(f"      Prediction: {pred}")
        
        # Progress
        processed = batch_end
        elapsed = time.perf_counter() - t_start
        rate = processed / elapsed if elapsed > 0 else 0
        eta = (len(rows) - processed) / rate if rate > 0 else 0
        
        print(f"\r[{batch_idx+1}/{total_batches}] Processed {processed}/{len(rows)} "
              f"({100*processed/len(rows):.1f}%) | "
              f"{rate:.1f} ex/s | ETA: {eta/60:.1f} min", end="", flush=True)
    
    t_end = time.perf_counter()
    print()
    
    # Save results
    write_jsonl(results, args.output)
    
    # Summary
    print(f"\n{'='*60}")
    print(f"PREDICTION COMPLETE")
    print(f"{'='*60}")
    print(f"Mode:           {args.mode}")
    print(f"Processed:      {len(results)} examples")
    print(f"Batch size:     {args.batch_size}")
    print(f"Total time:     {t_end - t_start:.2f}s ({(t_end - t_start)/60:.2f} min)")
    print(f"Throughput:     {len(results)/(t_end - t_start):.2f} examples/s")
    print(f"Output:         {args.output}")
    print(f"{'='*60}")
    
    # Sample output
    if results and args.verbose:
        print("\nSample predictions (first 3):")
        for r in results[:3]:
            print(f"  [{r['idx']}] {r['parent_path']}")
            print(f"      -> {r['prediction']}")


if __name__ == "__main__":
    main()

