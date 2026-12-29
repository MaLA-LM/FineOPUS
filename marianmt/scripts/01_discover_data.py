#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import pyarrow.parquet as pq

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))

from exp1.constants import CONDITION_HINTS, CONDITIONS, DATA_ROOT_DEFAULT, LANGUAGES
from exp1.io import write_tsv


def normalized(value: str) -> str:
    return re.sub(r"[^a-z0-9]", "", value.lower())


def condition_dirs(root: Path, overrides: dict[str, str]) -> dict[str, Path]:
    children = [path for path in root.iterdir() if path.is_dir()]
    resolved: dict[str, Path] = {}
    for condition in CONDITIONS:
        if condition in overrides:
            candidate = Path(overrides[condition])
            if not candidate.is_absolute():
                candidate = root / candidate
            if not candidate.is_dir():
                raise FileNotFoundError(f"{condition}: directory not found: {candidate}")
            resolved[condition] = candidate
            continue

        hints = [normalized(item) for item in CONDITION_HINTS[condition]]
        candidates = [
            path
            for path in children
            if any(hint in normalized(path.name) for hint in hints)
        ]
        if len(candidates) != 1:
            names = [path.name for path in candidates]
            raise RuntimeError(
                f"{condition}: expected one matching directory below {root}, found {names}. "
                f"Use --dir {condition}=DIRECTORY."
            )
        resolved[condition] = candidates[0]
    return resolved


def pair_files(condition_dir: Path, language: str) -> tuple[list[Path], bool]:
    forward = f"eng_Latn-{language}"
    reverse = f"{language}-eng_Latn"

    for pair_name, swap in [(forward, False), (reverse, True)]:
        direct = condition_dir / pair_name
        if direct.is_dir():
            files = sorted(direct.rglob("*.parquet"))
            if files:
                return files, swap
        direct_file = condition_dir / f"{pair_name}.parquet"
        if direct_file.is_file():
            return [direct_file], swap

    matches: list[tuple[Path, bool]] = []
    for path in condition_dir.rglob("*.parquet"):
        rendered = str(path)
        if forward in rendered:
            matches.append((path, False))
        elif reverse in rendered:
            matches.append((path, True))
    if not matches:
        raise FileNotFoundError(f"No parquet data for eng_Latn-{language} in {condition_dir}")
    directions = {swap for _, swap in matches}
    if len(directions) != 1:
        raise RuntimeError(f"Both translation directions found for {language} in {condition_dir}")
    return sorted(path for path, _ in matches), directions.pop()


def infer_columns(schema_names: list[str], swap: bool) -> tuple[str, str]:
    aliases = [
        ("source_text", "target_text"),
        ("source", "target"),
        ("src", "tgt"),
        ("text_src", "text_tgt"),
    ]
    for source, target in aliases:
        if source in schema_names and target in schema_names:
            return (target, source) if swap else (source, target)
    raise ValueError(
        f"Could not infer source/target columns from schema {schema_names}. "
        "The rebuild intentionally refuses to guess nested translation schemas."
    )


def parse_overrides(values: list[str]) -> dict[str, str]:
    result = {}
    for value in values:
        condition, sep, directory = value.partition("=")
        if not sep or condition not in CONDITIONS:
            raise ValueError(f"Invalid --dir value: {value}")
        result[condition] = directory
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, default=DATA_ROOT_DEFAULT)
    parser.add_argument("--output", type=Path, default=PROJECT / "manifests/inventory.tsv")
    parser.add_argument("--languages", nargs="+", default=LANGUAGES)
    parser.add_argument("--dir", action="append", default=[], metavar="COND=PATH")
    args = parser.parse_args()

    if not args.data_root.is_dir():
        raise FileNotFoundError(args.data_root)
    directories = condition_dirs(args.data_root, parse_overrides(args.dir))
    print("Resolved condition directories:")
    for condition in CONDITIONS:
        print(f"  {condition}: {directories[condition]}")

    rows = []
    for language in args.languages:
        for condition in CONDITIONS:
            files, swap = pair_files(directories[condition], language)
            total = 0
            schema_names = None
            for path in files:
                parquet = pq.ParquetFile(path)
                total += parquet.metadata.num_rows
                current_names = parquet.schema_arrow.names
                if schema_names is None:
                    schema_names = current_names
                elif current_names != schema_names:
                    raise ValueError(f"Schema mismatch across shards for {language}/{condition}")
            source_col, target_col = infer_columns(schema_names or [], swap)
            rows.append(
                {
                    "language": language,
                    "condition": condition,
                    "condition_dir": str(directories[condition]),
                    "data_path": str(files[0]) if len(files) == 1 else str(files[0].parent),
                    "data_files_json": json.dumps([str(path) for path in files]),
                    "available_pairs": total,
                    "num_files": len(files),
                    "source_column": source_col,
                    "target_column": target_col,
                    "swap_columns": str(swap).lower(),
                }
            )
            print(f"{language:10s} {condition:6s} {total:12,d} rows {len(files):3d} file(s)")

    fields = [
        "language",
        "condition",
        "condition_dir",
        "data_path",
        "data_files_json",
        "available_pairs",
        "num_files",
        "source_column",
        "target_column",
        "swap_columns",
    ]
    write_tsv(args.output, rows, fields)
    print(f"Wrote {len(rows)} inventory rows to {args.output}")


if __name__ == "__main__":
    main()
