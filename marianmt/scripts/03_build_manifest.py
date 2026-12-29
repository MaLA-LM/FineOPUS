#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import math
import sys
from collections import defaultdict
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))

from exp1.constants import (
    CONDITIONS, EARLY_STOPPING_MIN_DELTA, EARLY_STOPPING_PATIENCE,
    GRADIENT_ACCUMULATION_STEPS, LABEL_SMOOTHING, LANGUAGES, LEARNING_RATE,
    MAX_LENGTH, MAX_UPDATES, MODEL_SEED, PER_DEVICE_BATCH_SIZE, ROOT_DEFAULT,
    SAMPLING_SEED, SAVE_STEPS, VALIDATION_INTERVAL_UPDATES, VALIDATION_METRIC,
    WARMUP_STEPS,
)
from exp1.io import read_tsv, write_tsv
from exp1.manifest import validate_manifest


def read_table(path: Path, required: set[str]) -> list[dict[str, str]]:
    if not path.is_file():
        raise FileNotFoundError(path)
    with path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle, delimiter="\t"))
    fields = set(rows[0]) if rows else set()
    if not required.issubset(fields):
        raise ValueError(f"{path}: expected columns {sorted(required)}, found {sorted(fields)}")
    return rows


def read_budgets(path: Path) -> dict[str, int]:
    rows = read_table(path, {"language", "train_pairs"})
    result: dict[str, int] = {}
    for row in rows:
        language = row["language"].strip()
        if language in result:
            raise ValueError(f"Duplicate budget for {language}")
        value = int(row["train_pairs"])
        if value <= 0:
            raise ValueError(f"{language}: train_pairs must be positive")
        result[language] = value
    return result


def resolve_under_root(value: str, root: Path) -> Path:
    path = Path(value.strip())
    return path if path.is_absolute() else root / path


def read_validation(path: Path, root: Path) -> dict[str, tuple[Path, Path]]:
    rows = read_table(path, {"language", "source_path", "reference_path"})
    result = {}
    for row in rows:
        language = row["language"].strip()
        if language in result:
            raise ValueError(f"Duplicate validation row for {language}")
        result[language] = (
            resolve_under_root(row["source_path"], root),
            resolve_under_root(row["reference_path"], root),
        )
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--inventory", type=Path, default=PROJECT / "manifests/inventory.tsv")
    parser.add_argument("--budget-config", type=Path, default=PROJECT / "configs/sample_budgets.tsv")
    parser.add_argument("--validation-config", type=Path, default=PROJECT / "configs/validation_sets.tsv")
    parser.add_argument("--output", type=Path, default=PROJECT / "manifests/pairs_fixed_budget_w40.tsv")
    parser.add_argument("--root", type=Path, default=ROOT_DEFAULT)
    parser.add_argument("--languages", nargs="+", default=LANGUAGES)
    parser.add_argument("--world-size", type=int, default=40)
    parser.add_argument("--per-device-batch-size", type=int, default=PER_DEVICE_BATCH_SIZE)
    parser.add_argument("--micro-batch-size", type=int, default=64)
    parser.add_argument("--tag-prefix", default="exp1-fixed-budget-v4")
    args = parser.parse_args()

    if min(args.micro_batch_size, args.world_size, args.per_device_batch_size) <= 0:
        parser.error("World size and batch sizes must be positive")

    inventory = read_tsv(args.inventory)
    budgets = read_budgets(args.budget_config)
    validation = read_validation(args.validation_config, args.root)
    missing = [lang for lang in args.languages if lang not in budgets or lang not in validation]
    if missing:
        raise ValueError(f"Missing budget/validation configuration for: {missing}")

    by_language: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in inventory:
        if row["language"] in args.languages:
            by_language[row["language"]].append(row)

    global_batch = args.world_size * args.per_device_batch_size * GRADIENT_ACCUMULATION_STEPS
    output_rows = []
    row_id = 0
    for language in args.languages:
        rows = by_language.get(language, [])
        present = {row["condition"] for row in rows}
        if present != set(CONDITIONS) or len(rows) != len(CONDITIONS):
            raise ValueError(f"{language}: expected seven unique conditions; found {sorted(present)}")

        requested = budgets[language]
        # Exact-data-budget design: never floor to a global batch.
        if requested % args.world_size != 0:
            raise ValueError(
                f"{language}: train_pairs={requested:,} must be divisible by "
                f"world_size={args.world_size} so every DDP rank receives the same exact quota."
            )
        controlled = requested
        smallest = min(int(row["available_pairs"]) for row in rows)
        if controlled > smallest:
            raise ValueError(
                f"{language}: configured exact budget requires {controlled:,} pairs, "
                f"but the smallest condition has only {smallest:,}. Edit {args.budget_config}."
            )
        pairs_per_rank = controlled // args.world_size
        batches_per_cycle = math.ceil(pairs_per_rank / args.per_device_batch_size)
        val_source, val_reference = validation[language]
        indexed = {row["condition"]: row for row in rows}

        for condition in CONDITIONS:
            source = indexed[condition]
            suffix = f"eng-{language}-{condition}-n{controlled}"
            output_rows.append({
                "row_id": row_id,
                "language": language,
                "condition": condition,
                "direction": f"eng_Latn-{language}",
                "data_path": source["data_path"],
                "data_files_json": source["data_files_json"],
                "source_column": source["source_column"],
                "target_column": source["target_column"],
                "available_pairs": int(source["available_pairs"]),
                "smallest_available_pairs": smallest,
                "requested_pairs": requested,
                "controlled_pairs": controlled,
                "pairs_per_rank": pairs_per_rank,
                "batches_per_cycle": batches_per_cycle,
                "tokenizer_dir": str(args.root / "tokenizers" / language),
                "initial_model_dir": str(args.root / "initial_model" / f"seed{MODEL_SEED}"),
                "run_dir": str(args.root / "runs" / args.tag_prefix / suffix),
                "world_size": args.world_size,
                "micro_batch_size": args.micro_batch_size,
                "per_device_batch_size": args.per_device_batch_size,
                "gradient_accumulation_steps": GRADIENT_ACCUMULATION_STEPS,
                "global_batch_size": global_batch,
                "batching_unit": "sentences",
                "mini_batch_words": 0,
                "cost_type": "ce-mean-words-global",
                "max_length": MAX_LENGTH,
                "max_updates": MAX_UPDATES,
                "learning_rate": LEARNING_RATE,
                "warmup_steps": WARMUP_STEPS,
                "label_smoothing": LABEL_SMOOTHING,
                "save_steps": SAVE_STEPS,
                "validation_interval_updates": VALIDATION_INTERVAL_UPDATES,
                "early_stopping": "true",
                "early_stopping_patience": EARLY_STOPPING_PATIENCE,
                "early_stopping_min_delta": EARLY_STOPPING_MIN_DELTA,
                "validation_metric": VALIDATION_METRIC,
                "validation_source_path": str(val_source),
                "validation_reference_path": str(val_reference),
                "sampling_seed": SAMPLING_SEED,
                "model_seed": MODEL_SEED,
                "formal_tag": f"{args.tag_prefix}-{suffix}",
            })
            row_id += 1

        print(
            f"{language}: train_pairs={controlled:,} EXACT "
            f"pairs/rank={pairs_per_rank:,} batches/cycle={batches_per_cycle:,} "
            f"validate_every={VALIDATION_INTERVAL_UPDATES:,} updates "
            f"patience={EARLY_STOPPING_PATIENCE} min_available={smallest:,}"
        )

    if not output_rows:
        raise ValueError("No manifest rows generated")
    write_tsv(args.output, output_rows, list(output_rows[0]))
    validate_manifest(args.output, expected_languages=args.languages)
    print(f"Wrote and validated {len(output_rows)} rows: {args.output}")


if __name__ == "__main__":
    main()
