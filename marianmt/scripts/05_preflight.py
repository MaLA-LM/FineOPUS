#!/usr/bin/env python3
from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import pyarrow.parquet as pq

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))

from exp1.manifest import validate_manifest
from exp1.parquet_stream import files_from_manifest
from exp1.sampling import rank_sample_ranges


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--language", default=None)
    args = parser.parse_args()

    rows = validate_manifest(args.manifest)
    selected = rows if args.language is None else [r for r in rows if r["language"] == args.language]
    if not selected:
        raise ValueError("No selected rows")

    from transformers import MarianMTModel, MarianTokenizer

    initial_dirs = {row["initial_model_dir"] for row in selected}
    if len(initial_dirs) != 1:
        raise ValueError("All conditions must use the same initial model")
    initial_dir = Path(initial_dirs.pop())
    if not (initial_dir / "config.json").is_file():
        raise FileNotFoundError(f"Initial model missing: {initial_dir}")
    model = MarianMTModel.from_pretrained(initial_dir, attn_implementation="eager")
    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    if parameter_count != 77_431_296:
        raise ValueError(f"Unexpected Marian parameter count: {parameter_count:,}")
    print(f"Initial Transformer-based MarianMT OK: {parameter_count:,} parameters")
    del model

    tokenizer_cache = {}
    for row in selected:
        requested = int(row["requested_pairs"])
        controlled = int(row["controlled_pairs"])
        world = int(row["world_size"])
        per_device = int(row["per_device_batch_size"])
        pairs_per_rank = int(row["pairs_per_rank"])
        batches_per_cycle = int(row["batches_per_cycle"])
        if controlled != requested:
            raise RuntimeError(f"Exact-budget check failed for {row['formal_tag']}")
        if controlled % world != 0 or pairs_per_rank != controlled // world:
            raise RuntimeError(f"DDP exact-quota check failed for {row['formal_tag']}")
        if batches_per_cycle != math.ceil(pairs_per_rank / per_device):
            raise RuntimeError(f"Batch-cycle check failed for {row['formal_tag']}")

        files = files_from_manifest(row)
        for file in files:
            if not file.is_file():
                raise FileNotFoundError(file)
        parquet = pq.ParquetFile(files[0])
        names = parquet.schema_arrow.names
        if row["source_column"] not in names or row["target_column"] not in names:
            raise ValueError(f"Column mismatch: {row['formal_tag']} {names}")
        table = parquet.read_row_group(
            0, columns=[row["source_column"], row["target_column"]]
        ).slice(0, 2)
        sources = table[row["source_column"]].to_pylist()
        targets = table[row["target_column"]].to_pylist()

        validation_source = Path(row["validation_source_path"])
        validation_reference = Path(row["validation_reference_path"])
        if not validation_source.is_file() or not validation_reference.is_file():
            raise FileNotFoundError(
                f"Validation files missing for {row['language']}: "
                f"{validation_source} / {validation_reference}"
            )
        source_lines = sum(1 for _ in validation_source.open(encoding="utf-8"))
        reference_lines = sum(1 for _ in validation_reference.open(encoding="utf-8"))
        if source_lines == 0 or source_lines != reference_lines:
            raise ValueError(f"Validation line-count mismatch for {row['language']}")

        tokenizer = tokenizer_cache.setdefault(
            row["language"], MarianTokenizer.from_pretrained(row["tokenizer_dir"])
        )
        encoded = tokenizer(
            sources,
            text_target=targets,
            max_length=int(row["max_length"]),
            truncation=True,
            padding=True,
        )
        if len(encoded["input_ids"]) != len(sources):
            raise RuntimeError("Tokenizer preflight failed")

        ranges = rank_sample_ranges(
            int(row["available_pairs"]),
            controlled,
            world,
            0,
            int(row["sampling_seed"]),
        )
        if sum(count for _, count in ranges) != pairs_per_rank:
            raise RuntimeError("Sampling-plan preflight failed")

        last_local_batch = pairs_per_rank % per_device or per_device
        print(
            f"OK row={row['row_id']:>2} {row['language']:10s} {row['condition']:6s} "
            f"train_pairs={controlled:,} EXACT pairs/rank={pairs_per_rank:,} "
            f"batches/cycle={batches_per_cycle:,} last_local_batch={last_local_batch} "
            f"validate_every={int(row['validation_interval_updates']):,}"
        )

    print(f"PREFLIGHT_PASSED rows={len(selected)} exact_budget=true convergence_stopping=true")


if __name__ == "__main__":
    main()
