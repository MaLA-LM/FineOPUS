from __future__ import annotations

import math
from collections import Counter, defaultdict
from pathlib import Path

from .constants import CONDITIONS, TOKENIZER_CONDITIONS
from .io import read_tsv


REQUIRED_FIELDS = {
    "row_id", "language", "condition", "data_path", "data_files_json",
    "source_column", "target_column", "available_pairs", "requested_pairs",
    "controlled_pairs", "pairs_per_rank", "batches_per_cycle", "tokenizer_dir",
    "initial_model_dir", "run_dir", "world_size", "per_device_batch_size",
    "global_batch_size", "gradient_accumulation_steps", "batching_unit",
    "mini_batch_words", "cost_type", "max_length", "max_updates",
    "learning_rate", "warmup_steps", "label_smoothing", "save_steps",
    "validation_interval_updates", "early_stopping", "early_stopping_patience",
    "early_stopping_min_delta", "validation_metric", "validation_source_path",
    "validation_reference_path", "sampling_seed", "model_seed", "formal_tag",
}


def validate_manifest(path: Path, expected_languages: list[str] | None = None) -> list[dict[str, str]]:
    rows = read_tsv(path)
    if not rows:
        raise ValueError(f"Empty manifest: {path}")
    missing_fields = REQUIRED_FIELDS - set(rows[0])
    if missing_fields:
        raise ValueError(f"Manifest is missing fields: {sorted(missing_fields)}")

    row_ids = [int(row["row_id"]) for row in rows]
    if len(row_ids) != len(set(row_ids)):
        raise ValueError("Duplicate row_id values")

    seen = Counter((row["language"], row["condition"]) for row in rows)
    duplicates = [key for key, value in seen.items() if value != 1]
    if duplicates:
        raise ValueError(f"Duplicate language/condition rows: {duplicates}")

    grouped: dict[str, set[str]] = defaultdict(set)
    for row in rows:
        grouped[row["language"]].add(row["condition"])
        available = int(row["available_pairs"])
        requested = int(row["requested_pairs"])
        controlled = int(row["controlled_pairs"])
        world = int(row["world_size"])
        per_device = int(row["per_device_batch_size"])
        grad_acc = int(row["gradient_accumulation_steps"])
        global_batch = int(row["global_batch_size"])
        pairs_per_rank = int(row["pairs_per_rank"])
        batches_per_cycle = int(row["batches_per_cycle"])

        if requested <= 0:
            raise ValueError(f"Invalid requested budget in row {row['row_id']}")
        # v4 means exact budget: requested == controlled, with no global-batch flooring.
        if controlled != requested or controlled > available:
            raise ValueError(
                f"Exact-budget mismatch in row {row['row_id']}: "
                f"requested={requested}, controlled={controlled}, available={available}"
            )
        if controlled % world != 0:
            raise ValueError(
                f"Exact train_pairs must be divisible by world_size in row {row['row_id']}"
            )
        if pairs_per_rank != controlled // world:
            raise ValueError(f"pairs_per_rank mismatch in row {row['row_id']}")
        if grad_acc != 1:
            raise ValueError("Experiment 1 requires gradient accumulation 1")
        if global_batch != world * per_device * grad_acc:
            raise ValueError(f"Global batch mismatch in row {row['row_id']}")
        expected_batches = math.ceil(pairs_per_rank / per_device)
        if batches_per_cycle != expected_batches:
            raise ValueError(f"batches_per_cycle mismatch in row {row['row_id']}")
        if row["batching_unit"] != "sentences":
            raise ValueError("Experiment 1 must batch by sentences")
        if int(row["mini_batch_words"]) != 0:
            raise ValueError("Experiment 1 must not use word-count batching")
        if row["cost_type"] != "ce-mean-words-global":
            raise ValueError("Experiment 1 must use global target-token-normalized CE")
        if row["early_stopping"].lower() != "true":
            raise ValueError("Fixed-budget v4 requires validation-based early stopping")
        if int(row["early_stopping_patience"]) <= 0:
            raise ValueError("early_stopping_patience must be positive")
        if float(row["early_stopping_min_delta"]) < 0:
            raise ValueError("early_stopping_min_delta cannot be negative")
        if int(row["validation_interval_updates"]) <= 0:
            raise ValueError("validation_interval_updates must be positive")
        if int(row["max_updates"]) <= int(row["validation_interval_updates"]):
            raise ValueError("max_updates safety limit must exceed validation interval")
        if row["validation_metric"] != "token_ce":
            raise ValueError("Fixed-budget v4 uses token_ce for early stopping")
        if not row["validation_source_path"] or not row["validation_reference_path"]:
            raise ValueError(f"Missing validation paths in row {row['row_id']}")

    for language, present in grouped.items():
        allowed = (set(TOKENIZER_CONDITIONS), set(CONDITIONS))
        if present not in allowed:
            raise ValueError(f"{language}: expected legacy conditions with optional stage6, found {sorted(present)}")
        language_rows = [row for row in rows if row["language"] == language]
        for field in (
            "requested_pairs", "controlled_pairs", "global_batch_size",
            "validation_interval_updates", "max_updates",
            "validation_source_path", "validation_reference_path",
        ):
            values = {row[field] for row in language_rows}
            if len(values) != 1:
                raise ValueError(f"{language}: conditions disagree on {field}: {values}")

    expected = expected_languages or list(grouped)
    if set(grouped) != set(expected):
        raise ValueError(
            f"Language mismatch. Expected {sorted(expected)}, found {sorted(grouped)}"
        )
    return rows
