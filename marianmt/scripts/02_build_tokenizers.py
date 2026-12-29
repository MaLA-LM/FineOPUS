#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Iterator

import sentencepiece as spm

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))

from exp1.constants import TOKENIZER_CONDITIONS, LANGUAGES, ROOT_DEFAULT
from exp1.io import atomic_json, read_tsv
from exp1.parquet_stream import ParquetIndex
from exp1.sampling import rank_sample_ranges


SPM_VOCAB_SIZE = 64_000
HF_VOCAB_SIZE = 64_001
PAD_ID = 64_000


def stable_seed(base_seed: int, language: str, condition: str) -> int:
    payload = f"{base_seed}\t{language}\t{condition}".encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "big")


def sampled_sentences(
    rows: list[dict[str, str]],
    pairs_per_condition: int,
    sampling_seed: int,
) -> Iterator[str]:
    """Yield a balanced joint English/target-language tokenizer corpus."""
    for row in rows:
        files = [Path(item) for item in json.loads(row["data_files_json"])]
        index = ParquetIndex(files)
        available = int(row["available_pairs"])
        if index.total_rows != available:
            raise ValueError(
                f"Parquet metadata changed for {row['language']}/{row['condition']}: "
                f"inventory={available}, actual={index.total_rows}"
            )
        if pairs_per_condition > available:
            raise ValueError(
                f"Requested {pairs_per_condition:,} tokenizer pairs but only "
                f"{available:,} exist for {row['language']}/{row['condition']}"
            )
        ranges = rank_sample_ranges(
            total_rows=available,
            selected_rows=pairs_per_condition,
            world_size=1,
            rank=0,
            seed=stable_seed(sampling_seed, row["language"], row["condition"]),
            strata_per_rank=256,
        )
        yielded = 0
        for start, count in ranges:
            for source, target in index.iter_range(
                start,
                count,
                row["source_column"],
                row["target_column"],
            ):
                if not source.strip() or not target.strip():
                    raise ValueError(
                        f"Empty tokenizer-training pair in "
                        f"{row['language']}/{row['condition']} at row {start}"
                    )
                yield source
                yield target
                yielded += 1
        if yielded != pairs_per_condition:
            raise AssertionError(
                f"Tokenizer sample mismatch for {row['language']}/{row['condition']}: "
                f"{yielded} != {pairs_per_condition}"
            )


def verify_spm(model_path: Path) -> dict[str, int]:
    processor = spm.SentencePieceProcessor(model_file=str(model_path))
    if processor.get_piece_size() != SPM_VOCAB_SIZE:
        raise ValueError(
            f"SentencePiece size={processor.get_piece_size()}, expected {SPM_VOCAB_SIZE}"
        )
    if processor.eos_id() != 0 or processor.unk_id() != 1:
        raise ValueError(
            f"Special IDs changed: eos={processor.eos_id()} unk={processor.unk_id()}"
        )
    vocab = {
        processor.id_to_piece(piece_id): piece_id
        for piece_id in range(processor.get_piece_size())
    }
    for byte_value in range(256):
        piece = f"<0x{byte_value:02X}>"
        expected_id = byte_value + 2
        if vocab.get(piece) != expected_id:
            raise ValueError(
                f"Byte fallback ID mismatch: {piece}={vocab.get(piece)}, "
                f"expected {expected_id}"
            )
    vocab["<pad>"] = PAD_ID
    if len(vocab) != HF_VOCAB_SIZE:
        raise ValueError(f"HF vocabulary size={len(vocab)}, expected {HF_VOCAB_SIZE}")
    return vocab


def build_one(
    language: str,
    rows: list[dict[str, str]],
    root: Path,
    pairs_per_condition: int,
    sampling_seed: int,
    num_threads: int,
    force: bool,
) -> None:
    output = root / "tokenizers" / language
    required = [
        output / "source.spm",
        output / "target.spm",
        output / "vocab.json",
        output / "tokenizer_config.json",
    ]
    if all(path.is_file() for path in required) and not force:
        print(f"SKIP existing tokenizer: {output}")
        return
    if output.exists() and not force:
        raise RuntimeError(
            f"Partial tokenizer directory exists: {output}. Inspect it, then rerun "
            "with --force only if it is safe to replace."
        )
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=f".{language}-", dir=output.parent) as temp_name:
        temporary = Path(temp_name)
        model_prefix = temporary / "joint"
        print(
            f"TRAIN tokenizer language={language} conditions=6 "
            f"pairs_per_condition={pairs_per_condition:,} "
            f"joint_sentences={pairs_per_condition * len(TOKENIZER_CONDITIONS) * 2:,}",
            flush=True,
        )
        spm.SentencePieceTrainer.train(
            sentence_iterator=sampled_sentences(
                rows, pairs_per_condition, sampling_seed
            ),
            model_prefix=str(model_prefix),
            model_type="unigram",
            vocab_size=SPM_VOCAB_SIZE,
            character_coverage=1.0,
            byte_fallback=True,
            eos_id=0,
            unk_id=1,
            bos_id=-1,
            pad_id=-1,
            eos_piece="</s>",
            unk_piece="<unk>",
            normalization_rule_name="nmt_nfkc",
            input_sentence_size=0,
            shuffle_input_sentence=False,
            num_threads=num_threads,
            hard_vocab_limit=True,
            max_sentence_length=4192,
        )
        vocab = verify_spm(temporary / "joint.model")
        complete = temporary / "complete"
        complete.mkdir()
        shutil.copy2(temporary / "joint.model", complete / "source.spm")
        shutil.copy2(temporary / "joint.model", complete / "target.spm")
        shutil.copy2(temporary / "joint.vocab", complete / "sentencepiece.vocab")
        (complete / "vocab.json").write_text(
            json.dumps(vocab, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        atomic_json(
            complete / "tokenizer_config.json",
            {
                "eos_token": "</s>",
                "model_max_length": 256,
                "pad_token": "<pad>",
                "separate_vocabs": False,
                "source_lang": "eng_Latn",
                "target_lang": language,
                "tokenizer_class": "MarianTokenizer",
                "unk_token": "<unk>",
            },
        )
        atomic_json(
            complete / "special_tokens_map.json",
            {"eos_token": "</s>", "pad_token": "<pad>", "unk_token": "<unk>"},
        )
        atomic_json(
            complete / "training_meta.json",
            {
                "conditions": TOKENIZER_CONDITIONS,
                "hf_vocab_size": HF_VOCAB_SIZE,
                "joint_source_target": True,
                "language": language,
                "normalization_rule_name": "nmt_nfkc",
                "pairs_per_condition": pairs_per_condition,
                "sampling_seed": sampling_seed,
                "sentencepiece_vocab_size": SPM_VOCAB_SIZE,
                "total_pairs": pairs_per_condition * len(TOKENIZER_CONDITIONS),
                "total_sentences": pairs_per_condition * len(TOKENIZER_CONDITIONS) * 2,
            },
        )
        if output.exists():
            backup = output.with_name(output.name + ".replaced")
            if backup.exists():
                raise RuntimeError(f"Refusing to overwrite existing backup: {backup}")
            os.replace(output, backup)
        os.replace(complete, output)
    print(f"TOKENIZER_COMPLETED language={language} output={output}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--inventory", type=Path, required=True)
    parser.add_argument("--root", type=Path, default=ROOT_DEFAULT)
    parser.add_argument("--languages", nargs="+", default=LANGUAGES)
    parser.add_argument("--pairs-per-condition", type=int, default=200_000)
    parser.add_argument("--sampling-seed", type=int, default=42)
    parser.add_argument("--num-threads", type=int, default=16)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    if args.pairs_per_condition <= 0:
        raise ValueError("--pairs-per-condition must be positive")
    inventory = read_tsv(args.inventory)
    for language in args.languages:
        selected = [
            row for row in inventory
            if row["language"] == language and row["condition"] in TOKENIZER_CONDITIONS
        ]
        indexed = {row["condition"]: row for row in selected}
        if set(indexed) != set(TOKENIZER_CONDITIONS) or len(selected) != len(TOKENIZER_CONDITIONS):
            raise ValueError(f"{language}: inventory does not contain six unique conditions")
        build_one(
            language=language,
            rows=[indexed[condition] for condition in TOKENIZER_CONDITIONS],
            root=args.root,
            pairs_per_condition=args.pairs_per_condition,
            sampling_seed=args.sampling_seed,
            num_threads=args.num_threads,
            force=args.force,
        )


if __name__ == "__main__":
    main()
