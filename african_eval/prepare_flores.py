#!/usr/bin/env python3
"""Build the benchmark layout expected by FineOPUS/evaluation/mt_eval.py:

    <data_root>/FLORES-200/<code>/dev.parquet   (FLORES dev, used for few-shot demos)
    <data_root>/FLORES-200/<code>/test.parquet  (FLORES devtest, scored)

Source: facebook/flores, data/language/<code>/{dev,devtest}-*.parquet.
English (eng_Latn) is always included.
"""
import argparse
import shutil
from pathlib import Path

from huggingface_hub import hf_hub_download, list_repo_files

from langs import parse_langs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--langs", default="all")
    ap.add_argument("--data-root", type=Path, required=True)
    args = ap.parse_args()

    codes = sorted({"eng_Latn", *parse_langs(args.langs).values()})
    files = list_repo_files("facebook/flores", repo_type="dataset")
    for code in codes:
        out = args.data_root / "FLORES-200" / code
        out.mkdir(parents=True, exist_ok=True)
        for split, name in (("dev", "dev"), ("devtest", "test")):
            match = [f for f in files if f.startswith(f"data/language/{code}/{split}-")]
            if len(match) != 1:
                raise SystemExit(f"{code}/{split}: expected 1 file, found {match}")
            cached = hf_hub_download("facebook/flores", match[0], repo_type="dataset")
            shutil.copyfile(cached, out / f"{name}.parquet")
        print("ok", code)


if __name__ == "__main__":
    main()
