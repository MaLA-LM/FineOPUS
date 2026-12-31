#!/usr/bin/env python3
"""Install the exact training tokenizer and synchronize HF special-token IDs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil

TOKENIZER_FILES = (
    'tokenizer.json', 'tokenizer_config.json', 'tokenizer.model', 'spiece.model',
    'special_tokens_map.json', 'added_tokens.json', 'vocab.json', 'vocab.txt',
    'merges.txt', 'chat_template.jinja',
)


def finalize(hf_path: Path, tokenizer_path: Path) -> dict:
    if hf_path.resolve() == tokenizer_path.resolve():
        raise ValueError('Export and source tokenizer directories must differ')
    backend = json.loads((tokenizer_path / 'tokenizer.json').read_text())
    settings = json.loads((tokenizer_path / 'tokenizer_config.json').read_text())
    vocab = backend['model']['vocab']
    if not isinstance(vocab, dict):
        vocab = {item[0]: index for index, item in enumerate(vocab)}
    tokens = dict(vocab)
    tokens.update({item['content']: item['id'] for item in backend.get('added_tokens', [])})
    ids = {}
    for role in ('bos', 'eos', 'pad'):
        key = f'{role}_token'
        if key not in settings:
            raise ValueError(f'Training tokenizer must explicitly define {key}')
        token = settings[key]
        if isinstance(token, dict):
            token = token['content']
        # None is significant: the Qwen training tokenizer has no BOS token.
        ids[f'{role}_token_id'] = tokens[token] if token is not None else None
    config = json.loads((hf_path / 'config.json').read_text())
    generation_file = hf_path / 'generation_config.json'
    generation = json.loads(generation_file.read_text()) if generation_file.exists() else {}
    config.update(vocab_size=len(tokens), **ids)
    generation.update(ids)

    # Drop every known placeholder artifact, including files save_pretrained()
    # leaves behind when the new tokenizer uses a different serialization.
    for name in TOKENIZER_FILES:
        source = tokenizer_path / name
        target = hf_path / name
        if source.is_file():
            shutil.copyfile(source, target)
        elif target.is_file():
            target.unlink()
    for target, content in ((hf_path / 'config.json', config), (generation_file, generation)):
        temporary = target.with_suffix(target.suffix + '.tmp')
        temporary.write_text(json.dumps(content, indent=2, ensure_ascii=False) + '\n')
        temporary.replace(target)
    return {'vocab_size': len(tokens), **ids}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--hf-path', type=Path, required=True)
    parser.add_argument('--tokenizer-path', type=Path, required=True)
    args = parser.parse_args()
    result = finalize(args.hf_path, args.tokenizer_path)
    print(f'Training tokenizer installed from {args.tokenizer_path}: {result}')


if __name__ == '__main__':
    main()
