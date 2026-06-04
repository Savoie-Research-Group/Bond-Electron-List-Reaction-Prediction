# scripts/train_unsloth_h200_v2.py
import argparse
from unsloth import FastLanguageModel, is_bfloat16_supported # <--- MOVED TO TOP
import os
import torch
import time
from datasets import load_dataset
from trl import SFTTrainer, SFTConfig

from unsloth.chat_templates import train_on_responses_only

from transformers import EarlyStoppingCallback

# -----------------------------
# Environment knobs
# -----------------------------
BASE_MODEL      = os.environ.get("BASE_MODEL", "Qwen/Qwen2.5-3B-Instruct")
TRAIN_PATH      = os.environ.get("TRAIN_PATH", "train.jsonl") 
VAL_PATH        = os.environ.get("VAL_PATH",   "val.jsonl")
OUTPUT_DIR      = os.environ.get("OUTPUT_DIR", "runs/")

HF_CACHE = os.environ.get("HF_HOME", "/groups/bsavoie2/zli43/HuggingFace-home/")

# Hyperparameters
EPOCHS          = float(os.environ.get("EPOCHS", "5"))
LR              = float(os.environ.get("LR", "3e-5"))
WARMUP_RATIO    = float(os.environ.get("WARMUP_RATIO", "0.03"))
WEIGHT_DECAY    = float(os.environ.get("WEIGHT_DECAY", "0.0"))
LOG_STEPS       = int(os.environ.get("LOG_STEPS", "50"))
EVAL_STEPS      = int(os.environ.get("EVAL_STEPS", "500"))
SAVE_STEPS      = int(os.environ.get("SAVE_STEPS", "2000"))
SAVE_TOTAL      = int(os.environ.get("SAVE_TOTAL", "5"))
SEED            = int(os.environ.get("SEED", "42"))

MAX_SEQ_LEN     = int(os.environ.get("MAX_SEQ_LEN", "2048"))
#MAX_SEQ_LEN     = int(os.environ.get("MAX_SEQ_LEN", "1536"))
PDBS_TRAIN      = int(os.environ.get("PDBS_TRAIN", "64"))
PDBS_EVAL       = int(os.environ.get("PDBS_EVAL", "4"))
GRAD_ACCUM      = int(os.environ.get("GRAD_ACCUM", "1"))
MAX_GRAD_NORM   = float(os.environ.get("MAX_GRAD_NORM", "0.1"))

# LoRA / Unsloth settings
LORA_R          = int(os.environ.get("LORA_R", "128"))
LORA_ALPHA      = int(os.environ.get("LORA_ALPHA", "2048"))
LORA_DROPOUT    = float(os.environ.get("LORA_DROPOUT", "0")) 
USE_DORA        = os.environ.get("USE_DORA", "0") == "1"     
LOAD_IN_4BIT    = os.environ.get("LOAD_IN_4BIT", "0") == "1" 

# -----------------------------
# Helpers
# -----------------------------
def to_text(tok):
    import json
    def _fn(ex):
        resp = ex["response"]
        if not isinstance(resp, str):
            resp = json.dumps(resp, ensure_ascii=False)
        messages = [
            {"role": "user", "content": ex["prompt"].strip()},
            {"role": "assistant", "content": resp.strip() + "\n"},
        ]
        return {
            "text": tok.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=False,
            )
        }
    return _fn

# -----------------------------
# Main
# -----------------------------
def main():
    parser = argparse.ArgumentParser(description="A simple argument parser example.")
    # Find where you parse arguments and add:
    parser.add_argument("--resume", type=str, default=None,
                        help="Path to checkpoint to resume from (e.g., runs/final/checkpoint-500)")
    parser.add_argument("--adapter", type=str, default=None,
                        help="Path to existing adapter to continue training")

    args = parser.parse_args()
    torch.manual_seed(SEED)

    # 1. Load Model & Tokenizer via Unsloth
    print(f"Loading {BASE_MODEL} via Unsloth...")
    # continue or start from scratch
    model_name = args.adapter if args.adapter else BASE_MODEL
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name = model_name,
        max_seq_length = MAX_SEQ_LEN,
        dtype = None, 
        load_in_4bit = LOAD_IN_4BIT,
        trust_remote_code = True,
    )

    # 2. Configure LoRA
    print(f"Applying LoRA (R={LORA_R}, Alpha={LORA_ALPHA}, DoRA={USE_DORA})...")
    model = FastLanguageModel.get_peft_model(
        model,
        r = LORA_R,
        target_modules = ["q_proj", "k_proj", "v_proj", "o_proj",
                          "gate_proj", "up_proj", "down_proj"],
        lora_alpha = LORA_ALPHA,
        lora_dropout = LORA_DROPOUT, 
        bias = "none",
        use_gradient_checkpointing = "unsloth", 
        random_state = SEED,
        use_rslora = False, 
        use_dora = USE_DORA, 
    )

    # 3. Prepare Datasets
    ds_train = load_dataset("json", data_files={"train": TRAIN_PATH})["train"]
    ds_val   = load_dataset("json", data_files={"val":   VAL_PATH})["val"]

    num_proc = max(1, min(8, os.cpu_count() or 1))

    print("Mapping datasets...")
    ds_train = ds_train.map(to_text(tokenizer), remove_columns=ds_train.column_names, num_proc=num_proc)
    ds_val   = ds_val.map(to_text(tokenizer),   remove_columns=ds_val.column_names,   num_proc=num_proc)

    # 4. Trainer Config
    cfg = SFTConfig(
        output_dir = OUTPUT_DIR,
        num_train_epochs = EPOCHS,
        per_device_train_batch_size = PDBS_TRAIN,
        per_device_eval_batch_size = PDBS_EVAL,
        gradient_accumulation_steps = GRAD_ACCUM,
        learning_rate = LR,
        weight_decay = WEIGHT_DECAY,
        lr_scheduler_type = "cosine",
        warmup_ratio = WARMUP_RATIO,
        logging_steps = LOG_STEPS,
        eval_strategy = "steps",
        eval_steps = EVAL_STEPS,
        save_strategy = "steps",
        save_steps = SAVE_STEPS,
        save_total_limit = SAVE_TOTAL,
        bf16 = is_bfloat16_supported(),
        fp16 = not is_bfloat16_supported(),
        max_seq_length = MAX_SEQ_LEN,
        packing = True, 
        optim = "adamw_8bit", 
        max_grad_norm = MAX_GRAD_NORM,
        dataloader_num_workers = num_proc,
        report_to = "tensorboard",
        seed = SEED,
        dataset_text_field = "text",
    )
    cfg.metric_for_best_model = "eval_loss"
    cfg.greater_is_better = False
    cfg.load_best_model_at_end = True
   
    trainer = SFTTrainer(
        model = model,
        processing_class = tokenizer, # <--- FIXED: Renamed from 'tokenizer'
        train_dataset = ds_train,
        eval_dataset = ds_val,
        args = cfg,
        #data_collator=collator,
        #callbacks=[EarlyStoppingCallback(early_stopping_patience=3, early_stopping_threshold=0.003)],
    )
    trainer = train_on_responses_only(
    trainer,
        instruction_part="<|im_start|>user\n",
        response_part="<|im_start|>assistant\n",
    )
    # 5. Train
    print("Starting Unsloth training...")
    train_start = time.perf_counter()
    #trainer_stats = trainer.train()
    trainer.train(resume_from_checkpoint=args.resume)
    
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    train_end = time.perf_counter()

    print(f"[timing] Training took {train_end - train_start:.2f} s ({(train_end - train_start)/3600:.2f} h)")

    # 6. Save
    final_dir = os.path.join(OUTPUT_DIR, "final")
    print(f"Saving model to {final_dir}...")
    model.save_pretrained(final_dir)
    tokenizer.save_pretrained(final_dir)
    print("Done.")

if __name__ == "__main__":
    main()

