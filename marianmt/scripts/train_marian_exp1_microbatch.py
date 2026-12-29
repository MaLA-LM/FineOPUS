#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
import os
import random
import shutil
import socket
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))

from exp1.checkpoint import latest_checkpoint, load_checkpoint, save_checkpoint
from exp1.io import atomic_json, manifest_row
from exp1.loss import global_token_mean_cross_entropy
from exp1.manifest import validate_manifest
from exp1.parquet_stream import PairIterableDataset, files_from_manifest


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def status(run_dir: Path, state: str, **details) -> None:
    atomic_json(run_dir / "status.json", {"state": state, "updated_at": now(), **details})


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def collator(tokenizer, max_length: int):
    def collate(examples):
        batch = tokenizer(
            [item["source_text"] for item in examples],
            text_target=[item["target_text"] for item in examples],
            max_length=max_length,
            truncation=True,
            padding=True,
            return_tensors="pt",
        )
        labels = batch["labels"]
        labels[labels == tokenizer.pad_token_id] = -100
        batch["labels"] = labels
        return batch
    return collate


def inverse_sqrt_scheduler(optimizer, warmup_steps: int):
    def factor(step: int) -> float:
        current = max(step + 1, 1)
        if current <= warmup_steps:
            return current / max(warmup_steps, 1)
        return math.sqrt(warmup_steps / current)
    return torch.optim.lr_scheduler.LambdaLR(optimizer, factor)


def read_parallel(source_path: Path, reference_path: Path) -> tuple[list[str], list[str]]:
    if not source_path.is_file():
        raise FileNotFoundError(source_path)
    if not reference_path.is_file():
        raise FileNotFoundError(reference_path)
    sources = source_path.read_text(encoding="utf-8").splitlines()
    references = reference_path.read_text(encoding="utf-8").splitlines()
    if not sources or len(sources) != len(references):
        raise ValueError(
            f"Validation source/reference mismatch: {len(sources)} vs {len(references)}"
        )
    return sources, references


def validate_token_ce(
    model, tokenizer, sources: list[str], references: list[str],
    max_length: int, batch_size: int, rank: int, world_size: int, device: torch.device,
) -> tuple[float, int]:
    """Distributed token-average CE on FLORES dev (no label smoothing)."""
    unwrapped = model.module if hasattr(model, "module") else model
    unwrapped.eval()
    local_sources = sources[rank::world_size]
    local_references = references[rank::world_size]
    loss_sum = torch.zeros((), device=device, dtype=torch.float64)
    token_count = torch.zeros((), device=device, dtype=torch.int64)

    with torch.inference_mode():
        for start in range(0, len(local_sources), batch_size):
            batch = tokenizer(
                local_sources[start:start + batch_size],
                text_target=local_references[start:start + batch_size],
                max_length=max_length,
                truncation=True,
                padding=True,
                return_tensors="pt",
            ).to(device)
            labels = batch["labels"]
            labels[labels == tokenizer.pad_token_id] = -100
            decoder_input_ids = unwrapped.prepare_decoder_input_ids_from_labels(labels=labels)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                outputs = unwrapped(
                    input_ids=batch["input_ids"],
                    attention_mask=batch["attention_mask"],
                    decoder_input_ids=decoder_input_ids,
                    use_cache=False,
                )
                summed = F.cross_entropy(
                    outputs.logits.reshape(-1, outputs.logits.size(-1)),
                    labels.reshape(-1),
                    ignore_index=-100,
                    reduction="sum",
                )
            loss_sum += summed.detach().double()
            token_count += labels.ne(-100).sum(dtype=torch.int64)

    dist.all_reduce(loss_sum, op=dist.ReduceOp.SUM)
    dist.all_reduce(token_count, op=dist.ReduceOp.SUM)
    if token_count.item() <= 0:
        raise RuntimeError("Validation set contains no target tokens")
    value = float((loss_sum / token_count.to(torch.float64)).item())
    unwrapped.train()
    return value, int(token_count.item())


def save_best_model(run_dir: Path, model, tokenizer, rank: int) -> None:
    dist.barrier()
    if rank == 0:
        best_dir = run_dir / "best_model"
        temporary = run_dir / ".best_model.tmp"
        if temporary.exists():
            shutil.rmtree(temporary)
        temporary.mkdir(parents=True)
        unwrapped = model.module if hasattr(model, "module") else model
        unwrapped.save_pretrained(temporary, safe_serialization=True)
        tokenizer.save_pretrained(temporary)
        if best_dir.exists():
            shutil.rmtree(best_dir)
        os.replace(temporary, best_dir)
    dist.barrier()


def append_validation(run_dir: Path, payload: dict, rank: int) -> None:
    if rank != 0:
        return
    path = run_dir / "validation_history.jsonl"
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(payload, sort_keys=True) + "\n")
    atomic_json(run_dir / "validation_state.json", payload)


def checkpoint_extra(
    best_val_loss: float,
    best_step: int,
    bad_validations: int,
    validation_count: int,
) -> dict:
    return {
        "best_val_loss": best_val_loss,
        "best_step": best_step,
        "bad_validations": bad_validations,
        "validation_count": validation_count,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--row-id", type=int, required=True)
    parser.add_argument(
        "--max-steps", type=int, default=None,
        help="Smoke-test override only. Formal runs omit this and stop by validation convergence.",
    )
    args = parser.parse_args()

    rank = int(os.environ["RANK"])
    local_rank = int(os.environ["LOCAL_RANK"])
    world_size = int(os.environ["WORLD_SIZE"])
    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)
    dist.init_process_group(backend="nccl", init_method="env://")

    validate_manifest(args.manifest)
    row = manifest_row(args.manifest, args.row_id)
    run_dir = Path(row["run_dir"])
    run_dir.mkdir(parents=True, exist_ok=True)

    try:
        if world_size != int(row["world_size"]):
            raise ValueError(f"Runtime world_size={world_size}; manifest={row['world_size']}")
        if int(row["gradient_accumulation_steps"]) != 1:
            raise ValueError("Experiment 1 requires gradient_accumulation_steps=1")
        if int(row["controlled_pairs"]) != int(row["requested_pairs"]):
            raise ValueError("Formal v4 requires exact requested training-pair budget")

        per_device_batch = int(row["per_device_batch_size"])
        pairs_per_rank = int(row["pairs_per_rank"])
        batches_per_cycle = int(row["batches_per_cycle"])
        validation_interval = int(row["validation_interval_updates"])
        max_updates = int(row["max_updates"])
        patience = int(row["early_stopping_patience"])
        min_delta = float(row["early_stopping_min_delta"])
        smoke_mode = args.max_steps is not None
        smoke_target = int(args.max_steps) if smoke_mode else None
        if smoke_mode and smoke_target <= 0:
            raise ValueError("--max-steps must be positive")

        if rank == 0:
            atomic_json(run_dir / "resolved_manifest_row.json", row)
            status(
                run_dir,
                "INITIALIZING",
                row_id=args.row_id,
                formal_tag=row["formal_tag"],
                model_family="Transformer-based MarianMT",
                training_regime="from_scratch",
                host=socket.gethostname(),
                world_size=world_size,
                step=0,
                train_pairs=int(row["controlled_pairs"]),
                validation_interval_updates=validation_interval,
                patience=patience,
                max_updates_safety=max_updates,
            )

        from transformers import MarianMTModel, MarianTokenizer

        set_seed(int(row["model_seed"]))
        tokenizer = MarianTokenizer.from_pretrained(row["tokenizer_dir"])
        model = MarianMTModel.from_pretrained(
            row["initial_model_dir"], attn_implementation="eager"
        )
        model.config.use_cache = False
        model.to(device)
        model = DistributedDataParallel(
            model,
            device_ids=[local_rank],
            output_device=local_rank,
            broadcast_buffers=False,
            find_unused_parameters=False,
        )
        set_seed(int(row["model_seed"]) + rank)

        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=float(row["learning_rate"]),
            betas=(0.9, 0.98),
            eps=1e-9,
            weight_decay=0.0,
        )
        scheduler = inverse_sqrt_scheduler(optimizer, int(row["warmup_steps"]))

        global_step = 0
        best_val_loss = float("inf")
        best_step = 0
        bad_validations = 0
        validation_count = 0

        checkpoint = latest_checkpoint(run_dir)
        if checkpoint is not None:
            global_step, extra = load_checkpoint(
                checkpoint, model, optimizer, scheduler, rank
            )
            best_val_loss = float(extra.get("best_val_loss", float("inf")))
            best_step = int(extra.get("best_step", 0))
            bad_validations = int(extra.get("bad_validations", 0))
            validation_count = int(extra.get("validation_count", 0))

        if not smoke_mode and global_step >= max_updates:
            raise RuntimeError(
                f"Safety max_updates={max_updates} reached without convergence; "
                "do not treat this run as completed."
            )

        val_sources: list[str] = []
        val_references: list[str] = []
        if not smoke_mode:
            val_sources, val_references = read_parallel(
                Path(row["validation_source_path"]),
                Path(row["validation_reference_path"]),
            )

        if rank == 0:
            print(
                f"TRAINING_INITIALIZED tag={row['formal_tag']} step={global_step} "
                f"model=Transformer-based-MarianMT-from-scratch "
                f"fixed_train_pairs={int(row['controlled_pairs']):,} "
                f"validate_every={validation_interval:,}-updates "
                f"patience={patience} stopping=validation-convergence",
                flush=True,
            )

        final_training_loss = None
        stop_reason = None
        last_log = time.time()

        # If a requeue occurred after recording the patience-triggering
        # validation but before finalization, finalize directly from best_model.
        if not smoke_mode and bad_validations >= patience:
            stop_reason = "early_stopping"

        while stop_reason is None:
            if smoke_mode and global_step >= smoke_target:
                stop_reason = "smoke_max_steps"
                save_best_model(run_dir, model, tokenizer, rank)
                break
            if not smoke_mode and global_step >= max_updates:
                stop_reason = "max_updates_safety"
                break

            # This cycle is only a streaming implementation detail. It is NOT
            # a training-duration or stopping criterion.
            cycle_index = global_step // batches_per_cycle
            batch_in_cycle = global_step % batches_per_cycle
            local_skip = min(batch_in_cycle * per_device_batch, pairs_per_rank)

            dataset = PairIterableDataset(
                files=files_from_manifest(row),
                source_column=row["source_column"],
                target_column=row["target_column"],
                available_pairs=int(row["available_pairs"]),
                controlled_pairs=int(row["controlled_pairs"]),
                world_size=world_size,
                rank=rank,
                sampling_seed=int(row["sampling_seed"]),
                skip_examples=local_skip,
                cycle=cycle_index,
            )
            loader = DataLoader(
                dataset,
                batch_size=per_device_batch,
                num_workers=0,
                drop_last=False,  # keep the exact 1,000,000-pair budget
                collate_fn=collator(tokenizer, int(row["max_length"])),
                pin_memory=True,
            )

            model.train()
            expected_remaining = batches_per_cycle - batch_in_cycle
            processed = 0

            for batch in loader:
                if smoke_mode and global_step >= smoke_target:
                    stop_reason = "smoke_max_steps"
                    break
                if not smoke_mode and global_step >= max_updates:
                    stop_reason = "max_updates_safety"
                    break

                processed += 1
                global_step += 1
                batch = {
                    key: value.to(device, non_blocking=True)
                    for key, value in batch.items()
                }
                optimizer.zero_grad(set_to_none=True)
                # Logical per-rank batch is split to bound activation memory.
                # Normalize by tokens across the entire logical global batch.
                global_tokens = batch["labels"].ne(-100).sum(dtype=torch.int64)
                dist.all_reduce(global_tokens, op=dist.ReduceOp.SUM)
                micro_size = int(row.get("micro_batch_size", per_device_batch))
                logged_loss = torch.zeros((), device=device)
                for micro_start in range(0, batch["labels"].size(0), micro_size):
                    micro = {k: v[micro_start:micro_start + micro_size] for k, v in batch.items()}
                    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                        decoder_input_ids = model.module.prepare_decoder_input_ids_from_labels(
                            labels=micro["labels"]
                        )
                        outputs = model(
                            input_ids=micro["input_ids"],
                            attention_mask=micro["attention_mask"],
                            decoder_input_ids=decoder_input_ids,
                            use_cache=False,
                        )
                        loss, micro_mean, micro_tokens = global_token_mean_cross_entropy(
                            outputs.logits, micro["labels"], float(row["label_smoothing"])
                        )
                        weight = micro_tokens.float() / global_tokens.float()
                        loss = loss * weight
                    loss.backward()
                    logged_loss += micro_mean.detach() * weight
                    del outputs, loss
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                final_training_loss = float(logged_loss.item())

                if rank == 0 and (global_step == 1 or global_step % 100 == 0):
                    elapsed = max(time.time() - last_log, 1e-6)
                    print(
                        f"STEP={global_step} LOSS={final_training_loss:.6f} "
                        f"LR={scheduler.get_last_lr()[0]:.8g} "
                        f"GLOBAL_TARGET_TOKENS={int(global_tokens.item())} "
                        f"SECONDS_PER_100={elapsed:.2f} "
                        f"VALIDATIONS={validation_count} BAD={bad_validations}/{patience}",
                        flush=True,
                    )
                    last_log = time.time()
                    status(
                        run_dir,
                        "RUNNING",
                        step=global_step,
                        train_pairs=int(row["controlled_pairs"]),
                        pool_cycle=cycle_index,
                        validation_count=validation_count,
                        validation_interval_updates=validation_interval,
                        loss=final_training_loss,
                        learning_rate=scheduler.get_last_lr()[0],
                        global_target_tokens=int(global_tokens.item()),
                        seconds_per_100=elapsed,
                        best_validation_loss=(
                            None if math.isinf(best_val_loss) else best_val_loss
                        ),
                        best_step=best_step,
                        bad_validations=bad_validations,
                        patience=patience,
                        max_updates_safety=max_updates,
                    )

                validation_due = (
                    not smoke_mode and global_step % validation_interval == 0
                )
                save_due = global_step % int(row["save_steps"]) == 0

                if validation_due:
                    val_loss, val_tokens = validate_token_ce(
                        model,
                        tokenizer,
                        val_sources,
                        val_references,
                        int(row["max_length"]),
                        64,
                        rank,
                        world_size,
                        device,
                    )
                    validation_count += 1
                    improved = val_loss < (best_val_loss - min_delta)
                    if improved:
                        best_val_loss = val_loss
                        best_step = global_step
                        bad_validations = 0
                        save_best_model(run_dir, model, tokenizer, rank)
                    else:
                        bad_validations += 1

                    payload = {
                        "validation_index": validation_count,
                        "step": global_step,
                        "validation_metric": row["validation_metric"],
                        "validation_loss": val_loss,
                        "validation_tokens": val_tokens,
                        "improved": improved,
                        "best_validation_loss": best_val_loss,
                        "best_step": best_step,
                        "bad_validations": bad_validations,
                        "patience": patience,
                        "updated_at": now(),
                    }
                    append_validation(run_dir, payload, rank)

                    if rank == 0:
                        print(
                            f"VALIDATION index={validation_count} step={global_step} "
                            f"token_ce={val_loss:.6f} best={best_val_loss:.6f} "
                            f"best_step={best_step} improved={str(improved).lower()} "
                            f"bad={bad_validations}/{patience}",
                            flush=True,
                        )
                        status(
                            run_dir,
                            "VALIDATED",
                            step=global_step,
                            train_pairs=int(row["controlled_pairs"]),
                            validation_count=validation_count,
                            validation_interval_updates=validation_interval,
                            loss=final_training_loss,
                            validation_loss=val_loss,
                            best_validation_loss=best_val_loss,
                            best_step=best_step,
                            bad_validations=bad_validations,
                            patience=patience,
                            learning_rate=scheduler.get_last_lr()[0],
                            max_updates_safety=max_updates,
                        )

                    save_checkpoint(
                        run_dir,
                        global_step,
                        model,
                        optimizer,
                        scheduler,
                        rank,
                        extra_state=checkpoint_extra(
                            best_val_loss,
                            best_step,
                            bad_validations,
                            validation_count,
                        ),
                    )
                    if bad_validations >= patience:
                        stop_reason = "early_stopping"
                        break

                elif save_due:
                    save_checkpoint(
                        run_dir,
                        global_step,
                        model,
                        optimizer,
                        scheduler,
                        rank,
                        extra_state=checkpoint_extra(
                            best_val_loss,
                            best_step,
                            bad_validations,
                            validation_count,
                        ),
                    )
                    if rank == 0:
                        print(
                            f"CHECKPOINT tag={row['formal_tag']} step={global_step}",
                            flush=True,
                        )

                if smoke_mode and global_step >= smoke_target:
                    stop_reason = "smoke_max_steps"
                    save_best_model(run_dir, model, tokenizer, rank)
                    break
                if not smoke_mode and global_step >= max_updates:
                    stop_reason = "max_updates_safety"
                    break

            if stop_reason is not None:
                break

            # A complete pool cycle must consume every selected example for
            # this rank. The last batch may be smaller than 64; it is retained.
            if processed != expected_remaining:
                raise RuntimeError(
                    f"Data iterator ended after {processed} batches; expected "
                    f"{expected_remaining} to complete fixed-pool cycle {cycle_index}."
                )

        if stop_reason == "max_updates_safety":
            if rank == 0:
                status(
                    run_dir,
                    "SAFETY_LIMIT_REACHED",
                    step=global_step,
                    validation_count=validation_count,
                    best_validation_loss=(
                        None if math.isinf(best_val_loss) else best_val_loss
                    ),
                    best_step=best_step,
                    bad_validations=bad_validations,
                    patience=patience,
                    max_updates_safety=max_updates,
                )
            raise RuntimeError(
                f"Reached safety max_updates={max_updates} before validation convergence. "
                "Formal evaluation is intentionally blocked."
            )

        dist.barrier()
        if rank == 0:
            best_dir = run_dir / "best_model"
            final_dir = run_dir / "final_model"
            if not best_dir.is_dir():
                raise RuntimeError("No best model was saved")
            if final_dir.exists():
                shutil.rmtree(final_dir)
            os.replace(best_dir, final_dir)
            metrics = {
                "formal_tag": row["formal_tag"],
                "language": row["language"],
                "condition": row["condition"],
                "model_family": "Transformer-based MarianMT",
                "training_regime": "from_scratch",
                "requested_pairs": int(row["requested_pairs"]),
                "controlled_pairs": int(row["controlled_pairs"]),
                "steps": global_step,
                "validation_count": validation_count,
                "validation_interval_updates": validation_interval,
                "final_training_loss": final_training_loss,
                "best_validation_loss": None if smoke_mode else best_val_loss,
                "best_step": None if smoke_mode else best_step,
                "early_stopping_patience": patience,
                "stop_reason": stop_reason,
                "converged": (stop_reason == "early_stopping") if not smoke_mode else None,
                "completed_at": now(),
            }
            atomic_json(run_dir / "metrics.json", metrics)
            (run_dir / "COMPLETED").touch()
            status(
                run_dir,
                "COMPLETED",
                step=global_step,
                train_pairs=int(row["controlled_pairs"]),
                validation_count=validation_count,
                best_validation_loss=None if smoke_mode else best_val_loss,
                best_step=None if smoke_mode else best_step,
                stop_reason=stop_reason,
            )
            # After successful completion the optimizer/RNG checkpoints are no
            # longer required; retain final_model, metrics and validation log.
            checkpoint_root = run_dir / "checkpoints"
            if checkpoint_root.exists():
                shutil.rmtree(checkpoint_root)
            print(
                f"TRAINING_COMPLETED tag={row['formal_tag']} step={global_step} "
                f"stop_reason={stop_reason} best_step={best_step}",
                flush=True,
            )
        dist.barrier()

    except Exception as exc:
        if rank == 0 and not (run_dir / "status.json").is_file():
            status(
                run_dir,
                "FAILED_RESUMABLE",
                error=f"{type(exc).__name__}: {exc}",
                traceback=traceback.format_exc(),
            )
        elif rank == 0:
            current = {}
            try:
                current = json.loads((run_dir / "status.json").read_text(encoding="utf-8"))
            except Exception:
                pass
            if current.get("state") != "SAFETY_LIMIT_REACHED":
                status(
                    run_dir,
                    "FAILED_RESUMABLE",
                    error=f"{type(exc).__name__}: {exc}",
                    traceback=traceback.format_exc(),
                )
        raise
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
