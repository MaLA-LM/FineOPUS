#!/usr/bin/env python3
"""Replace one model in a combined FT aggregate, preserving the previous snapshot."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import shutil
import tempfile
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

MODEL = 'FT-FineOPUS-Filtered-Stage6-sample5k'
KEY = ('model', 'checkpoint', 'dataset', 'source', 'target', 'language')
SETTINGS = ('num_examples', 'few_shot', 'limit', 'bleu_tokenizer', 'bleu_signature', 'chrf_word_order', 'comet_model')


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def identity(row):
    return tuple(row[k] for k in KEY)


def refresh(combined: Path, replacement: Path, model: str) -> Path:
    before = json.loads(combined.read_text())
    fresh = json.loads(replacement.read_text())
    if not fresh or {r['model'] for r in fresh} != {model}:
        raise ValueError('Replacement must contain only the selected model')
    old = {identity(r): r for r in before if r['model'] == model}
    new = {identity(r): r for r in fresh}
    if len(new) != len(fresh) or len({identity(r) for r in before}) != len(before):
        raise ValueError('Duplicate evaluation identities')
    if not old or old.keys() != new.keys():
        raise ValueError('Old and new model coverage must match exactly')
    for key, row in new.items():
        if row.get('status') != 'complete':
            raise ValueError(f'Incomplete replacement: {key}')
        if any(not isinstance(row.get(k), (float, int)) or not math.isfinite(row[k]) for k in ('bleu', 'chrf', 'comet')):
            raise ValueError(f'Missing or invalid metric: {key}')
        if row.get('comet_num_examples') != row.get('num_examples'):
            raise ValueError(f'Incomplete COMET scoring: {key}')
        if any(row.get(k) != old[key].get(k) for k in SETTINGS):
            raise ValueError(f'Evaluation settings differ: {key}')
    merged = [new[identity(row)] if row['model'] == model else row for row in before]
    archive = combined.parent / 'archive' / datetime.now(timezone.utc).strftime('before_stage6_refresh_%Y%m%dT%H%M%SZ')
    archive.mkdir(parents=True, exist_ok=False)
    for path in [combined, combined.with_suffix('.tsv'), *combined.parent.glob('*.xlsx')]:
        if path.is_file():
            shutil.copy2(path, archive / path.name)
    old_sha = sha256(combined)
    with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', dir=combined.parent, delete=False) as handle:
        json.dump(merged, handle, ensure_ascii=False, indent=2)
        handle.write('\n')
        temporary = Path(handle.name)
    temporary.replace(combined)
    # Keep the existing table's column order and retain all source fields.
    tsv = combined.with_suffix('.tsv')
    with (archive / tsv.name).open(newline='', encoding='utf-8') as handle:
        fields = next(csv.reader(handle, delimiter='\t'))
    fields += sorted({k for row in merged for k in row} - set(fields))
    with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', newline='', dir=combined.parent, delete=False) as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, delimiter='\t', lineterminator='\n')
        writer.writeheader()
        writer.writerows(merged)
        temporary = Path(handle.name)
    temporary.replace(tsv)
    report = {
        'updated_utc': datetime.now(timezone.utc).isoformat(timespec='seconds'),
        'combined': str(combined), 'previous_combined_sha256': old_sha,
        'combined_sha256': sha256(combined), 'replacement': str(replacement),
        'replacement_sha256': sha256(replacement), 'replaced_model': model,
        'replaced_directions': len(new),
        'changed_metric_rows': sum(any(old[k][m] != new[k][m] for m in ('bleu', 'chrf', 'comet')) for k in new),
        'unchanged_other_model_rows': sum(row['model'] != model for row in before),
        'models': dict(Counter(row['model'] for row in merged)), 'archive': str(archive),
    }
    (combined.parent / 'stage6_refresh.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2), flush=True)
    return archive


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--combined', type=Path, required=True)
    parser.add_argument('--replacement', type=Path, required=True)
    parser.add_argument('--model', default=MODEL)
    args = parser.parse_args()
    refresh(args.combined.resolve(), args.replacement.resolve(), args.model)


if __name__ == '__main__':
    main()
