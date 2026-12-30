#!/usr/bin/env python3
"""LoRA fine-tune a causal LM on one corpus (all selected languages, both directions).

Prompt format is imported from FineOPUS/evaluation/mt_eval.py (make_prompt with zero
shots) so training matches the evaluation prompt. Loss is on the target tokens only.
Run once per corpus: fineopus_stage6 / nllb / mala.
"""
import argparse
import json
import random
import sys
from pathlib import Path

import torch
from peft import LoraConfig, get_peft_model
from torch.utils.data import Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments

from langs import parse_langs


def load_make_prompt(eval_dir: Path):
    sys.path.insert(0, str(eval_dir))
    from mt_eval import make_prompt  # stdlib-only imports at module level

    return make_prompt


class MTDataset(Dataset):
    def __init__(self, examples, tokenizer, max_len):
        self.items = []
        eos = tokenizer.eos_token or ""
        for prompt, target in examples:
            p = tokenizer(prompt, add_special_tokens=False)["input_ids"]
            t = tokenizer(" " + target + eos, add_special_tokens=False)["input_ids"]
            ids = (p + t)[:max_len]
            labels = ([-100] * len(p) + t)[:max_len]
            self.items.append((ids, labels))

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        ids, labels = self.items[i]
        return {"input_ids": ids, "labels": labels}


def collate(batch, pad_id):
    m = max(len(b["input_ids"]) for b in batch)
    ids = torch.full((len(batch), m), pad_id, dtype=torch.long)
    lab = torch.full((len(batch), m), -100, dtype=torch.long)
    att = torch.zeros((len(batch), m), dtype=torch.long)
    for i, b in enumerate(batch):
        n = len(b["input_ids"])
        ids[i, :n] = torch.tensor(b["input_ids"])
        lab[i, :n] = torch.tensor(b["labels"])
        att[i, :n] = 1
    return {"input_ids": ids, "labels": lab, "attention_mask": att}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--train-root", type=Path, required=True)
    ap.add_argument("--eval-dir", type=Path, required=True, help="FineOPUS/evaluation")
    ap.add_argument("--base-model", required=True)
    ap.add_argument("--langs", default="all")
    ap.add_argument("--rows-per-lang", type=int, default=50000)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--epochs", type=float, default=1)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--max-len", type=int, default=256)
    ap.add_argument("--rank", type=int, default=32)
    ap.add_argument("--seed", type=int, default=1234)
    args = ap.parse_args()

    make_prompt = load_make_prompt(args.eval_dir)
    examples = []
    for lang in parse_langs(args.langs):
        path = args.train_root / args.corpus / f"{lang}.jsonl"
        if not path.is_file():
            print(f"skip {lang}: no data in {args.corpus}")
            continue
        rows = [json.loads(line) for line in path.open(encoding="utf-8")][: args.rows_per_lang]
        for r in rows:
            examples.append((make_prompt("eng_Latn", lang, [], r["eng"]), r["tgt"]))
            examples.append((make_prompt(lang, "eng_Latn", [], r["tgt"]), r["eng"]))
    random.Random(args.seed).shuffle(examples)
    print(f"{args.corpus}: {len(examples)} training examples")

    tok = AutoTokenizer.from_pretrained(args.base_model, trust_remote_code=True)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        args.base_model, torch_dtype=torch.bfloat16, trust_remote_code=True
    )
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    model = get_peft_model(
        model,
        LoraConfig(
            r=args.rank,
            lora_alpha=2 * args.rank,
            lora_dropout=0.05,
            target_modules="all-linear",
            task_type="CAUSAL_LM",
        ),
    )
    model.print_trainable_parameters()

    data = MTDataset(examples, tok, args.max_len)
    trainer = Trainer(
        model=model,
        train_dataset=data,
        data_collator=lambda b: collate(b, tok.pad_token_id),
        args=TrainingArguments(
            output_dir=str(args.output),
            num_train_epochs=args.epochs,
            per_device_train_batch_size=args.batch_size,
            gradient_accumulation_steps=args.grad_accum,
            learning_rate=args.lr,
            lr_scheduler_type="cosine",
            warmup_ratio=0.03,
            bf16=True,
            logging_steps=20,
            save_strategy="steps",
            save_steps=500,
            save_total_limit=1,
            seed=args.seed,
            report_to="none",
            remove_unused_columns=False,
        ),
    )
    resume = args.output.is_dir() and any(args.output.glob("checkpoint-*"))
    trainer.train(resume_from_checkpoint=True if resume else None)
    adapter_dir = args.output / "adapter"
    model.save_pretrained(adapter_dir)
    tok.save_pretrained(adapter_dir)
    # merged copy so FineOPUS mt_eval.py (vLLM) can load it as a plain model dir
    merged = model.merge_and_unload()
    merged.save_pretrained(args.output / "merged")
    tok.save_pretrained(args.output / "merged")
    print("saved", args.output)


if __name__ == "__main__":
    main()
