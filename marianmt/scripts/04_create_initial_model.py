#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))

from exp1.constants import MODEL_SEED, ROOT_DEFAULT


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=ROOT_DEFAULT)
    parser.add_argument("--config", type=Path, default=PROJECT / "configs/model.json")
    parser.add_argument("--seed", type=int, default=MODEL_SEED)
    parser.add_argument("--expected-parameters", type=int, default=77431296)
    args = parser.parse_args()

    from transformers import MarianConfig, MarianMTModel

    output = args.root / "initial_model" / f"seed{args.seed}"
    if output.exists() and (output / "config.json").is_file() and (output / "model.safetensors").is_file():
        print(f"Initial model already exists: {output}")
        return
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    config = MarianConfig(**json.loads(args.config.read_text(encoding="utf-8")))
    model = MarianMTModel(config)
    parameters = sum(parameter.numel() for parameter in model.parameters())
    if parameters != args.expected_parameters:
        raise ValueError(
            f"Architecture produced {parameters:,} parameters; expected "
            f"{args.expected_parameters:,}. Do not start formal runs with a changed architecture."
        )
    output.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(output, safe_serialization=True)
    (output / "initialization.json").write_text(
        json.dumps({"seed": args.seed, "parameters": parameters}, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"Created identical initialization: {output}; parameters={parameters:,}")


if __name__ == "__main__":
    main()
