#!/usr/bin/env python3
"""Sample up to N unique eng<->X pairs per language from the full corpora.

Output: <out>/<corpus>/<lang>.jsonl ({"eng","tgt"}) plus <out>/stats.json.

Sampling is uniform over unique pairs: every pair gets a seeded hash and the N
smallest are kept, so the result does not depend on file or row order and exact
duplicates collapse onto one key. Exact matches of any FLORES-200 dev/devtest
sentence are excluded for every corpus. Each language is capped to the smallest
count available across the three corpora, so all models train on equal amounts.

There is no full NLLB repo under MaLA-LM: NLLB is taken from the rows tagged
corpus == "NLLB" (OPUS-NLLB v1) in FineOPUS-Original. `ref_found` in stats.json
is the share of an optional earlier sample (--reference) found again in the full pool.
"""
import argparse
import hashlib
import json
import heapq
from multiprocessing import Pool
from pathlib import Path

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from huggingface_hub import HfApi, hf_hub_download

from langs import parse_langs

SOURCES = {  # corpus -> (repo, value of the "corpus" column to keep, or None)
    "fineopus_stage6": ("MaLA-LM/FineOPUS-Filtered-Stage6", None),
    "nllb": ("MaLA-LM/FineOPUS-Original", "NLLB"),
    "mala": ("MaLA-LM/mala-bilingual-translation-corpus", None),
}
COLS = (("source_text", "target_text"), ("src_text", "tgt_text"))


def flores_sentences(root: Path) -> set[str]:
    out = set()
    for f in root.glob("*/*.parquet"):
        out.update(t.strip() for t in pq.read_table(f, columns=["sentence"])["sentence"].to_pylist())
    if not out:
        raise SystemExit(f"No FLORES sentences under {root}")
    return out


def pair_key(eng: str, tgt: str, seed: int) -> int:
    h = hashlib.blake2b(f"{seed}\0{eng}\0{tgt}".encode("utf-8", "surrogatepass"), digest_size=8)
    return int.from_bytes(h.digest(), "big")


def sample_one(job):
    corpus, lang, files, a = job
    repo, only = SOURCES[corpus]
    blocked = flores_sentences(a["flores"])
    ref = set()
    ref_path = a["reference"] / corpus / f"{lang}.jsonl" if a["reference"] else None
    if ref_path is not None and ref_path.is_file():
        for line in ref_path.open(encoding="utf-8"):
            r = json.loads(line)
            ref.add(pair_key(r["eng"], r["tgt"], a["seed"]))
    n = a["max_rows"]
    keep: dict[int, tuple[str, str]] = {}
    limit = 1 << 64
    found, raw, leaked = set(), 0, 0
    dl = a["tmp"] / f"{corpus}-{lang}"
    for name in files:
        path = Path(hf_hub_download(repo, name, repo_type="dataset", revision=a["revisions"][corpus], local_dir=dl))
        eng_first = name.split("/")[0].startswith("eng_Latn-")
        pf = pq.ParquetFile(path)
        cols = next((list(c) for c in COLS if set(c) <= set(pf.schema_arrow.names)), None)
        if cols is None:
            raise ValueError(f"{name}: no known text columns in {pf.schema_arrow.names}")
        for batch in pf.iter_batches(batch_size=50000, columns=cols + (["corpus"] if only else [])):
            table = pa.Table.from_batches([batch])
            if only:
                table = table.filter(pc.equal(table["corpus"], only))
            for s, t in zip(table[cols[0]].to_pylist(), table[cols[1]].to_pylist()):
                s, t = (s or "").strip(), (t or "").strip()
                if not (s and t):
                    continue
                eng, tgt = (s, t) if eng_first else (t, s)
                raw += 1
                key = pair_key(eng, tgt, a["seed"])
                if key in ref:
                    found.add(key)
                if eng in blocked or tgt in blocked:
                    leaked += 1
                    continue
                if key < limit:
                    keep[key] = (eng, tgt)
                    if len(keep) >= 2 * n:
                        keys = heapq.nsmallest(n, keep)
                        keep = {k: keep[k] for k in keys}
                        limit = keys[-1]
        path.unlink()
    rows = [keep[k] for k in heapq.nsmallest(n, keep)]
    stats = {"files": files, "raw_rows": raw, "unique_kept": len(rows), "flores_matches_removed": leaked,
             "ref_found": round(len(found) / len(ref), 4) if ref else None}
    print(f"[{corpus}] {lang}: raw={raw} unique={len(rows)} flores_removed={leaked} ref_found={stats['ref_found']}", flush=True)
    return corpus, lang, rows, stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--langs", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--flores", type=Path, required=True)
    ap.add_argument("--reference", type=Path, default=None, help="optional earlier sample, only used for the ref_found check")
    ap.add_argument("--tmp", type=Path, required=True)
    ap.add_argument("--max-rows", type=int, default=50000)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    langs = parse_langs(args.langs)
    api = HfApi()
    revisions, listing = {}, {}
    for corpus, (repo, _) in SOURCES.items():
        revisions[corpus] = api.dataset_info(repo).sha
        listing[corpus] = api.list_repo_files(repo, repo_type="dataset", revision=revisions[corpus])
    shared = {"flores": args.flores, "reference": args.reference, "tmp": args.tmp,
              "max_rows": args.max_rows, "seed": args.seed, "revisions": revisions}
    jobs = []
    for lang in langs:
        for corpus in SOURCES:
            folders = (f"eng_Latn-{lang}", f"{lang}-eng_Latn")
            files = sorted(f for f in listing[corpus] if f.split("/")[0] in folders and f.endswith(".parquet"))
            if not files:
                raise SystemExit(f"{corpus}: no files for {lang}")
            jobs.append((corpus, lang, files, shared))

    results = {}
    with Pool(args.workers, maxtasksperchild=1) as pool:
        for corpus, lang, rows, stats in pool.imap_unordered(sample_one, jobs):
            results[corpus, lang] = (rows, stats)

    summary = {"seed": args.seed, "max_rows": args.max_rows, "revisions": revisions, "languages": {}}
    for lang in langs:
        cap = min(len(results[c, lang][0]) for c in SOURCES)
        summary["languages"][lang] = {"rows_used": cap, **{c: results[c, lang][1] for c in SOURCES}}
        for corpus in SOURCES:
            d = args.out / corpus
            d.mkdir(parents=True, exist_ok=True)
            with (d / f"{lang}.jsonl").open("w", encoding="utf-8") as f:
                for eng, tgt in results[corpus, lang][0][:cap]:
                    f.write(json.dumps({"eng": eng, "tgt": tgt}, ensure_ascii=False) + "\n")
        print(f"{lang}: rows_used={cap}")
    (args.out / "stats.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
