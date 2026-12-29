#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import torch

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))

from exp1.io import atomic_json
from exp1.manifest import validate_manifest


def read_lines(path: Path) -> list[str]:
    return path.read_text(encoding="utf-8").splitlines()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--row-id", type=int, required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--beam-size", type=int, default=5)
    parser.add_argument("--output-dir", type=Path, help="Directory for this test set")
    args = parser.parse_args()

    rows = validate_manifest(args.manifest)
    row = next(row for row in rows if int(row["row_id"]) == args.row_id)
    run_dir = Path(row["run_dir"])
    model_dir = run_dir / "final_model"
    if not (run_dir / "COMPLETED").is_file():
        raise RuntimeError(f"Training is incomplete: {run_dir}")

    from sacrebleu.metrics import BLEU, CHRF
    from transformers import MarianMTModel, MarianTokenizer

    sources = read_lines(args.source)
    references = read_lines(args.reference)
    if len(sources) != len(references):
        raise ValueError("Source/reference line counts differ")
    tokenizer = MarianTokenizer.from_pretrained(model_dir)
    model = MarianMTModel.from_pretrained(model_dir, attn_implementation="eager").cuda().eval()
    hypotheses = []
    output_dir = args.output_dir or run_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    evaluation_status_path = output_dir / "evaluation_status.json"

    atomic_json(
        evaluation_status_path,
        {
            "state": "RUNNING",
            "completed_sentences": 0,
            "total_sentences": len(sources),
            "progress_percent": 0.0,
        },
    )

    for start in range(0, len(sources), args.batch_size):
        batch = tokenizer(
            sources[start : start + args.batch_size],
            max_length=int(row["max_length"]),
            truncation=True,
            padding=True,
            return_tensors="pt",
        ).to("cuda")
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            generated = model.generate(
                **batch,
                num_beams=args.beam_size,
                max_new_tokens=int(row["max_length"]),
            )
        hypotheses.extend(
            tokenizer.batch_decode(
                generated,
                skip_special_tokens=True,
            )
        )

        completed = len(hypotheses)
        progress = 100.0 * completed / len(sources)

        atomic_json(
            evaluation_status_path,
            {
                "state": "RUNNING",
                "completed_sentences": completed,
                "total_sentences": len(sources),
                "progress_percent": progress,
            },
        )

        print(
            f"EVAL_PROGRESS {completed}/{len(sources)} {progress:.2f}%",
            flush=True,
        )
    bleu_tokenizer = "zh" if row["language"] == "zho_Hans" else "13a"
    bleu_metric = BLEU(tokenize=bleu_tokenizer)
    bleu = bleu_metric.corpus_score(hypotheses, [references]).score
    chrf = CHRF(word_order=0).corpus_score(hypotheses, [references]).score
    chrfpp = CHRF(word_order=2).corpus_score(hypotheses, [references]).score
    payload = {
        "language": row["language"],
        "condition": row["condition"],
        "bleu": bleu,
        "chrf": chrf,
        "chrfpp": chrfpp,
        "bleu_signature": str(bleu_metric.get_signature()),
        "beam_size": args.beam_size,
        "sentences": len(sources),
        "source": str(args.source),
        "reference": str(args.reference),
    }
    atomic_json(output_dir / "evaluation.json", payload)

    (output_dir / "hypotheses.txt").write_text(
        "\n".join(hypotheses) + "\n",
        encoding="utf-8",
    )

    atomic_json(
        evaluation_status_path,
        {
            "state": "COMPLETED",
            "completed_sentences": len(sources),
            "total_sentences": len(sources),
            "progress_percent": 100.0,
            "bleu": bleu,
            "chrf": chrf,
            "chrfpp": chrfpp,
        },
    )
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
