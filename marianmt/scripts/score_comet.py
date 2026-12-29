#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import tempfile
from pathlib import Path


def read_lines(path: Path) -> list[str]:
    return path.read_text(encoding="utf-8").splitlines()


def atomic_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        dir=path.parent,
        prefix=path.name + ".",
        suffix=".tmp",
        delete=False,
    ) as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
        tmp = Path(handle.name)
    tmp.replace(path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--hypothesis", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--evaluation-json", type=Path, required=True)
    parser.add_argument("--evaluation-status-json", type=Path, default=None)
    parser.add_argument("--model", default="Unbabel/wmt22-comet-da")
    parser.add_argument("--model-cache", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--gpus", type=int, default=1)
    args = parser.parse_args()

    sources = read_lines(args.source)
    hypotheses = read_lines(args.hypothesis)
    references = read_lines(args.reference)
    if not (len(sources) == len(hypotheses) == len(references)):
        raise ValueError(
            "COMET input line counts differ: "
            f"src={len(sources)} hyp={len(hypotheses)} ref={len(references)}"
        )

    if not args.evaluation_json.is_file():
        raise FileNotFoundError(
            f"Base evaluation JSON does not exist: {args.evaluation_json}"
        )

    status_path = args.evaluation_status_json
    if status_path is not None:
        status_payload = {}
        if status_path.is_file():
            try:
                status_payload = json.loads(status_path.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                status_payload = {}
        status_payload.update({
            "state": "COMET_RUNNING",
            "comet_model": args.model,
        })
        atomic_json(status_path, status_payload)

    from comet import download_model, load_from_checkpoint

    args.model_cache.mkdir(parents=True, exist_ok=True)
    checkpoint = download_model(
        args.model,
        saving_directory=str(args.model_cache),
    )
    model = load_from_checkpoint(checkpoint)

    data = [
        {"src": src, "mt": mt, "ref": ref}
        for src, mt, ref in zip(sources, hypotheses, references)
    ]
    output = model.predict(
        data,
        batch_size=args.batch_size,
        gpus=args.gpus,
    )
    comet_score = float(output.system_score)

    payload = json.loads(args.evaluation_json.read_text(encoding="utf-8"))
    payload["comet"] = comet_score
    payload["comet_model"] = args.model
    payload["comet_sentences"] = len(data)
    atomic_json(args.evaluation_json, payload)

    if status_path is not None:
        status_payload = {}
        if status_path.is_file():
            try:
                status_payload = json.loads(status_path.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                status_payload = {}
        status_payload.update({
            "state": "COMPLETED",
            "comet": comet_score,
            "comet_model": args.model,
        })
        atomic_json(status_path, status_payload)

    print(json.dumps({
        "comet": comet_score,
        "comet_model": args.model,
        "sentences": len(data),
    }, indent=2))


if __name__ == "__main__":
    main()
