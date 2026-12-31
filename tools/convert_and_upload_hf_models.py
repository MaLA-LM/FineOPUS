#!/usr/bin/env python3
"""Export the latest Megatron checkpoints into two HF model repositories."""

from __future__ import annotations

import argparse
from collections import Counter
from contextlib import contextmanager
from dataclasses import dataclass
import fnmatch
import hashlib
import json
import logging
import os
from pathlib import Path
import re
import shutil
import socket
import subprocess
import tempfile

from finalize_hf_tokenizer import TOKENIZER_FILES, finalize

ROOT = Path(__file__).absolute().parent.parent
DEFAULT_MODELS = Path('/scratch/project_462001509/members/zihao/FineOPUS/slm_from_scratch/output')
MODEL_RE = re.compile(
    r'^(?P<size>\d+(?:\.\d+)?B)_Pretrain_'
    r'(?P<scope>multilingual|eng_Latn-[a-z]{3}_[A-Za-z]+)_'
    r'(?P<corpus>FineOPUS-Stage[1-9]\d*(?:-(?:High|xHigh))?|MaLA_Bi(?:_NLLB)?|NLLB)$'
)
LOG = logging.getLogger(__name__)
UPLOAD_MARKER = 'upload_complete.json'
EXPORT_FORMAT_VERSION = 1  # Includes exact tokenizer files and corrected generation IDs.


@dataclass(frozen=True)
class Task:
    model: Path
    checkpoint: Path
    group: str
    template: str
    repo: str
    subfolder: str


def latest_checkpoint(model: Path) -> Path:
    """Use Megatron's completed-save marker; fall back to numeric iteration order."""
    root = model / 'checkpoints'
    candidates = {
        int(p.name[5:]): p for p in root.glob('iter_*')
        if p.is_dir() and re.fullmatch(r'iter_\d+', p.name)
    }
    marker = root / 'latest_checkpointed_iteration.txt'
    if marker.is_file():
        iteration = int(marker.read_text().strip())
        if iteration not in candidates:
            raise FileNotFoundError(f'{marker} points to missing iteration {iteration}')
        checkpoint = candidates[iteration]
    elif candidates:
        checkpoint = candidates[max(candidates)]
        LOG.warning('No latest marker for %s; using %s', model.name, checkpoint.name)
    else:
        raise FileNotFoundError(f'No iter_* checkpoints in {root}')
    if not (checkpoint / '.metadata').is_file():
        raise FileNotFoundError(f'Incomplete torch_dist checkpoint: {checkpoint}/.metadata missing')
    return checkpoint


def discover(args: argparse.Namespace) -> list[Task]:
    tasks = []
    targets = set()
    for model in sorted(args.models_root.iterdir()):
        if not model.is_dir() or not any(fnmatch.fnmatchcase(model.name, p) for p in args.model_glob):
            continue
        match = MODEL_RE.fullmatch(model.name)
        if not match:
            raise ValueError(f'Unrecognized model directory (use --model-glob to filter): {model}')
        size, scope, corpus = match.group('size', 'scope', 'corpus')
        group = 'Multilingual' if scope == 'multilingual' else 'Bilingual'
        corpus = corpus.replace('FineOPUS-Stage', 'stage').replace('MaLA_Bi_NLLB', 'mala_nllb')
        corpus = corpus.replace('MaLA_Bi', 'mala').replace('NLLB', 'nllb')
        subfolder = f'{corpus}/{size}'
        if group == 'Bilingual':
            subfolder += '/' + scope.replace('eng_Latn-', 'eng-', 1)
        repo = args.multilingual_repo if group == 'Multilingual' else args.bilingual_repo
        target = (repo, subfolder)
        if target in targets:
            raise ValueError(f'Duplicate upload target: {target}')
        targets.add(target)
        tasks.append(Task(model, latest_checkpoint(model), group,
                          f'openeurollm/Qwen3-{size}-ne', repo, subfolder))
    if not tasks:
        raise ValueError('No matching model directories')
    return tasks


def identity(task: Task, tokenizer: Path) -> dict:
    # A rewritten checkpoint/tokenizer invalidates an earlier successful export.
    def stamp(path: Path) -> list:
        info = path.stat()
        return [str(path.resolve()), info.st_size, info.st_mtime_ns]
    return {
        'checkpoint': stamp(task.checkpoint / '.metadata'),
        'template': task.template,
        'tokenizer': [stamp(p) for p in sorted(tokenizer.rglob('*')) if p.is_file()],
    }


def canonical_identity(value: dict) -> dict:
    """Keep old cache records usable across /scratch and /pfs path aliases."""
    result = dict(value)
    for key in ('checkpoint', 'tokenizer'):
        stamps = [value[key]] if key == 'checkpoint' else value[key]
        normalized = [[str(Path(stamp[0]).resolve()), *stamp[1:]] for stamp in stamps]
        result[key] = normalized[0] if key == 'checkpoint' else normalized
    return result


def validate_export(folder: Path) -> None:
    for name in ('config.json', 'tokenizer.json', 'tokenizer_config.json'):
        with (folder / name).open() as handle:
            json.load(handle)
    weights = list(folder.glob('*.safetensors'))
    if not weights or any(p.stat().st_size == 0 for p in weights):
        raise ValueError(f'No complete safetensors weights in {folder}')
    index = folder / 'model.safetensors.index.json'
    if index.exists():
        shards = set(json.loads(index.read_text())['weight_map'].values())
        if not shards or any(not (folder / shard).is_file() for shard in shards):
            raise ValueError(f'Missing weight shards in {folder}')


def upload_identity(task: Task, args: argparse.Namespace) -> dict:
    fingerprint = hashlib.sha256(json.dumps(
        identity(task, args.tokenizer), sort_keys=True, separators=(',', ':'),
    ).encode()).hexdigest()
    return {
        'format_version': EXPORT_FORMAT_VERSION,
        'model_name': task.model.name,
        'checkpoint': task.checkpoint.name,
        'hf_template': task.template,
        'source_fingerprint': fingerprint,
    }


def hub_snapshot(api, task: Task, revision: str) -> tuple[str, dict]:
    from huggingface_hub.errors import EntryNotFoundError
    head = api.model_info(task.repo, revision=revision).sha
    try:
        entries = list(api.list_repo_tree(
            task.repo, path_in_repo=task.subfolder, recursive=True,
            repo_type='model', revision=head,
        ))
    except EntryNotFoundError:
        entries = []
    prefix = task.subfolder + '/'
    return head, {
        item.path[len(prefix):]: item for item in entries if hasattr(item, 'blob_id')
    }


def file_inventory(entries: dict) -> dict:
    return {
        name: {'size': item.size, 'blob_id': item.blob_id}
        for name, item in entries.items() if name != UPLOAD_MARKER
    }


def publish_upload_marker(api, task: Task, args: argparse.Namespace, head: str, entries: dict) -> None:
    record = {**upload_identity(task, args), 'files': file_inventory(entries)}
    api.upload_file(
        repo_id=task.repo, repo_type='model', revision=args.revision,
        parent_commit=head, path_in_repo=f'{task.subfolder}/{UPLOAD_MARKER}',
        path_or_fileobj=(json.dumps(record, indent=2, sort_keys=True) + '\n').encode(),
        commit_message=f'Mark {task.model.name} {task.checkpoint.name} upload complete',
    )


def legacy_upload_matches(task: Task, args: argparse.Namespace, entries: dict) -> bool:
    """Adopt older uploads only when all cached export bytes match the Hub."""
    work = args.work_dir / task.model.name / task.checkpoint.name
    marker = work / 'conversion_complete.json'
    folder = work / 'hf_model'
    if (not marker.is_file()
            or canonical_identity(json.loads(marker.read_text())) != identity(task, args.tokenizer)):
        return False
    if not folder.is_dir():
        return False
    validate_export(folder)
    finalize(folder, args.tokenizer)
    local = {p.relative_to(folder).as_posix(): p for p in folder.rglob('*') if p.is_file()}
    if set(local) != set(entries):
        return False
    for name, path in local.items():
        remote = entries[name]
        size = path.stat().st_size
        if size != remote.size:
            return False
        # LFS/Xet files expose their content SHA256. Ordinary Git files use a
        # blob ID, which includes the file length prefix in the SHA1 digest.
        lfs_hash = getattr(getattr(remote, 'lfs', None), 'sha256', None)
        digest = hashlib.sha256() if lfs_hash else hashlib.sha1()
        if not lfs_hash:
            digest.update(f'blob {size}\0'.encode())
        with path.open('rb') as handle:
            for block in iter(lambda: handle.read(8 * 1024 * 1024), b''):
                digest.update(block)
        if digest.hexdigest() != (lfs_hash or remote.blob_id):
            return False
    return True


def already_uploaded(api, task: Task, args: argparse.Namespace) -> bool:
    from huggingface_hub import hf_hub_download
    head, entries = hub_snapshot(api, task, args.revision)
    if UPLOAD_MARKER in entries:
        path = hf_hub_download(
            task.repo, filename=f'{task.subfolder}/{UPLOAD_MARKER}',
            repo_type='model', revision=head, token=api.token, endpoint=api.endpoint,
        )
        try:
            record = json.loads(Path(path).read_text())
        except (ValueError, OSError):
            LOG.warning('Invalid upload marker: %s/%s', task.repo, task.subfolder)
            return False
        expected = upload_identity(task, args)
        return (isinstance(record, dict)
                and all(record.get(key) == value for key, value in expected.items())
                and bool(record.get('files'))
                and record['files'] == file_inventory(entries))
    if entries and legacy_upload_matches(task, args, entries):
        publish_upload_marker(api, task, args, head, entries)
        LOG.info('Verified older upload and added completion record: %s/%s', task.repo, task.subfolder)
        return True
    return False


def export(task: Task, args: argparse.Namespace) -> Path:
    work = args.work_dir / task.model.name / task.checkpoint.name
    folder = work / 'hf_model'
    marker = work / 'conversion_complete.json'
    expected = identity(task, args.tokenizer)
    if marker.is_file() and canonical_identity(json.loads(marker.read_text())) == expected:
        validate_export(folder)
        finalize(folder, args.tokenizer)
        LOG.info('Reusing completed export: %s', folder)
        return folder
    if args.upload_only:
        raise ValueError(f'No matching completed export in {work}; run conversion first')
    if folder.exists():
        raise ValueError(f'Unverified export exists: {folder}; move it aside before retrying')
    work.mkdir(parents=True, exist_ok=True)
    # The converter requires a nonexistent output directory. Failed exports never
    # get promoted to hf_model or receive a completion marker.
    with tempfile.TemporaryDirectory(prefix='export.', dir=work) as temporary:
        staging = Path(temporary) / 'hf_model'
        env = os.environ.copy()
        # /scratch/project_* are symlinks to separate Lustre mounts. Also expose
        # custom output/tokenizer mounts, beyond the converter's checkpoint bind.
        extra_binds = [str(work.resolve()), str(args.tokenizer.resolve())]
        env['SINGULARITY_BINDPATH'] = ','.join(filter(None, [
            env.get('SINGULARITY_BINDPATH', ''), *extra_binds,
        ]))
        env['MASTER_ADDR'] = '127.0.0.1'
        with socket.socket() as sock:
            sock.bind(('127.0.0.1', 0))
            env['MASTER_PORT'] = str(sock.getsockname()[1])
        subprocess.run([
            'bash', str(args.converter), str(task.checkpoint), str(staging),
            task.template, str(args.tokenizer),
        ], check=True, env=env)
        validate_export(staging)
        finalize(staging, args.tokenizer)
        (staging / 'checkpoint_info.json').write_text(json.dumps({
            'model_name': task.model.name,
            'checkpoint': task.checkpoint.name,
            'hf_template': task.template,
        }, indent=2) + '\n')
        staging.rename(folder)
    marker.write_text(json.dumps(expected, indent=2) + '\n')
    return folder


def model_card(task: Task) -> bytes:
    return f'''---
library_name: transformers
pipeline_tag: text-generation
tags:
- fineopus
- qwen3
- machine-translation
---

# FineOPUS {task.group}

This repository groups Hugging Face exports of the latest saved Megatron
checkpoints for FineOPUS {task.group.lower()} models trained from scratch.
Only the selected final checkpoint of each training run is exported.

Models are organized by training corpus and parameter size. Bilingual models
have an additional language-pair directory. Corpus names follow
[FineOPUS-MarianMT](https://huggingface.co/MaLA-LM/FineOPUS-MarianMT):
`stageN` denotes FineOPUS filtering stage N, `mala` denotes MaLA-Bi,
and `nllb` denotes NLLB. Each model folder includes its training tokenizer,
weights, configuration, and `checkpoint_info.json` with the original model
name and checkpoint iteration. These are Qwen3 causal language models.

```python
from transformers import AutoModelForCausalLM, AutoTokenizer

repo = "{task.repo}"
folder = "{task.subfolder}"
tokenizer = AutoTokenizer.from_pretrained(repo, subfolder=folder)
model = AutoModelForCausalLM.from_pretrained(repo, subfolder=folder)
```

See the [FineOPUS project](https://github.com/MaLA-LM/FineOPUS) for training
and translation evaluation code.
'''.encode()


@contextmanager
def work_lock(work_dir: Path):
    import fcntl
    work_dir.mkdir(parents=True, exist_ok=True)
    with (work_dir / '.convert_upload.lock').open('a') as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError(f'Another process is using {work_dir}') from None
        yield


def run(args: argparse.Namespace, tasks: list[Task]) -> int:
    api = None
    if not args.convert_only:
        from huggingface_hub import HfApi
        api = HfApi()  # HF_TOKEN or the locally saved login; never log tokens.
        api.whoami()  # Fail before costly conversion if authentication is missing.
        for repo in sorted({task.repo for task in tasks}):
            api.create_repo(repo_id=repo, repo_type='model', private=args.private, exist_ok=True)
            if args.revision != 'main':
                api.create_branch(repo_id=repo, repo_type='model', branch=args.revision, exist_ok=True)
    failed = []
    skipped = 0
    for number, task in enumerate(tasks, 1):
        LOG.info('[%d/%d] %s / %s -> %s/%s', number, len(tasks), task.model.name,
                 task.checkpoint.name, task.repo, task.subfolder)
        try:
            if api is not None and not args.force_upload and already_uploaded(api, task, args):
                skipped += 1
                LOG.info('Already uploaded, skipping conversion and upload: %s/%s', task.repo, task.subfolder)
                continue
            folder = export(task, args)
            if api is not None:
                # Commit one complete model atomically. The Hub compares content,
                # so retrying does not skip changed weights just because names match.
                api.upload_folder(
                    repo_id=task.repo, repo_type='model', revision=args.revision,
                    folder_path=str(folder), path_in_repo=task.subfolder,
                    delete_patterns=[UPLOAD_MARKER, *(
                        name for name in TOKENIZER_FILES if not (folder / name).is_file()
                    )],
                    commit_message=f'Export {task.model.name} {task.checkpoint.name}',
                )
                if not api.file_exists(task.repo, 'README.md', repo_type='model', revision=args.revision):
                    api.upload_file(
                        repo_id=task.repo, repo_type='model', revision=args.revision,
                        path_or_fileobj=model_card(task), path_in_repo='README.md',
                        commit_message=f'Add FineOPUS {task.group} model card',
                    )
                head, entries = hub_snapshot(api, task, args.revision)
                publish_upload_marker(api, task, args, head, entries)
                if args.remove_after_upload:
                    shutil.rmtree(folder)
                    (folder.parent / 'conversion_complete.json').unlink()
        except Exception:
            failed.append(task.model.name)
            LOG.exception('Failed: %s', task.model.name)
    if failed:
        LOG.error('%d/%d models failed: %s', len(failed), len(tasks), ', '.join(failed))
        return 1
    LOG.info('Completed %d models (%d already uploaded and skipped)', len(tasks), skipped)
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--models-root', type=Path, default=DEFAULT_MODELS)
    parser.add_argument('--work-dir', type=Path, default=ROOT / 'evaluation/tmp/hf_upload')
    parser.add_argument('--tokenizer', type=Path, default=ROOT / 'slm_from_scratch/tokenizer/qwen3_5')
    parser.add_argument('--converter', type=Path, default=ROOT / 'evaluation/megatron-to-hf-lumi.sh')
    parser.add_argument('--bilingual-repo', default='MaLA-LM/FineOPUS-Bilingual')
    parser.add_argument('--multilingual-repo', default='MaLA-LM/FineOPUS-Multilingual')
    parser.add_argument('--revision', default='main')
    parser.add_argument('--model-glob', action='append', help='Repeatable basename filter')
    parser.add_argument('--private', action='store_true', help='Create new repositories as private')
    parser.add_argument('--force-upload', action='store_true', help='Upload again even when a matching completed upload exists')
    parser.add_argument('--remove-after-upload', action='store_true', help='Delete local weights after successful upload')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--convert-only', action='store_true', help='Export locally without contacting the Hub')
    mode.add_argument('--upload-only', action='store_true', help='Upload previously completed local exports')
    parser.add_argument('--dry-run', action='store_true', help='Print plan; no writes, conversion, jobs, or Hub calls')
    args = parser.parse_args()
    args.model_glob = args.model_glob or ['*']
    for name in ('models_root', 'work_dir', 'tokenizer', 'converter'):
        setattr(args, name, getattr(args, name).absolute())
    if args.bilingual_repo == args.multilingual_repo:
        parser.error('Bilingual and Multilingual repositories must be different')
    if args.convert_only and args.remove_after_upload:
        parser.error('--remove-after-upload requires uploading')
    tasks = discover(args)
    for task in tasks:
        print(f'{task.group}\t{task.model.name}\t{task.checkpoint.name}\t'
              f'{task.repo}\t{task.subfolder}', flush=True)
    LOG.info('Plan: %s', dict(Counter(task.group for task in tasks)))
    if args.dry_run:
        return 0
    if not args.tokenizer.is_dir() or not args.converter.is_file():
        parser.error('Tokenizer directory or converter script is missing')
    if not args.upload_only and not os.environ.get('SLURM_JOB_ID'):
        parser.error('Conversion requires a Slurm allocation; use convert_and_upload_hf_models.sh')
    if (not args.upload_only
            and args.converter.resolve() == (ROOT / 'evaluation/megatron-to-hf-lumi.sh').resolve()
            and shutil.which('singularity') is None):
        parser.error('singularity is unavailable. Run the driver on the host using '
                     'convert_and_upload_hf_models.sh, not the pytorch module Python wrapper')
    with work_lock(args.work_dir):
        return run(args, tasks)


if __name__ == '__main__':
    logging.basicConfig(level=logging.INFO, format='%(asctime)s [%(levelname)s] %(message)s')
    raise SystemExit(main())
