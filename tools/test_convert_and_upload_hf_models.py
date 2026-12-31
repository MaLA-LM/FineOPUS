"""Regression tests for upload completion, retries, and older uploads."""

import argparse
import fnmatch
import hashlib
import json
from pathlib import Path
import shutil
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch

from huggingface_hub.errors import EntryNotFoundError

import convert_and_upload_hf_models as models
from finalize_hf_tokenizer import finalize


class FakeHub:
    token = None
    endpoint = 'https://example.invalid'

    def __init__(self):
        self.files = {}
        self.uploads = 0
        self.fail_upload = False

    def whoami(self):
        return {'name': 'test'}

    def create_repo(self, **kwargs):
        assert kwargs['repo_type'] == 'model'

    def model_info(self, repo, revision):
        return SimpleNamespace(sha='test-head')

    def list_repo_tree(self, repo, path_in_repo, **kwargs):
        entries = []
        for path, data in self.files.items():
            if not path.startswith(path_in_repo + '/'):
                continue
            oid = hashlib.sha1(f'blob {len(data)}\0'.encode() + data).hexdigest()
            lfs = None
            if path.endswith('.safetensors'):
                lfs = SimpleNamespace(sha256=hashlib.sha256(data).hexdigest())
            entries.append(SimpleNamespace(path=path, size=len(data), blob_id=oid, lfs=lfs))
        if not entries:
            raise EntryNotFoundError('missing folder')
        return entries

    def upload_folder(self, **kwargs):
        self.uploads += 1
        if self.fail_upload:
            raise OSError('simulated interrupted upload')
        prefix = kwargs['path_in_repo'] + '/'
        for path in list(self.files):
            if path.startswith(prefix) and any(
                fnmatch.fnmatchcase(path[len(prefix):], pattern)
                for pattern in kwargs['delete_patterns']
            ):
                del self.files[path]
        for path in Path(kwargs['folder_path']).rglob('*'):
            if path.is_file():
                name = path.relative_to(kwargs['folder_path']).as_posix()
                self.files[prefix + name] = path.read_bytes()

    def file_exists(self, repo, name, **kwargs):
        return name in self.files

    def upload_file(self, **kwargs):
        self.files[kwargs['path_in_repo']] = kwargs['path_or_fileobj']


class UploadCompletionTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.source = self.root / 'tokenizer'
        self.source.mkdir()
        (self.source / 'tokenizer.json').write_text(json.dumps({
            'model': {'vocab': {'hello': 0, '<eos>': 1, '<pad>': 2}},
        }))
        (self.source / 'tokenizer_config.json').write_text(json.dumps({
            'bos_token': None, 'eos_token': '<eos>', 'pad_token': '<pad>',
        }))
        model = self.root / 'models/0.4B_Pretrain_eng_Latn-ara_Arab_FineOPUS-Stage6'
        checkpoint = model / 'checkpoints/iter_0000010'
        checkpoint.mkdir(parents=True)
        (checkpoint / '.metadata').write_text('checkpoint metadata')
        self.task = models.Task(model, checkpoint, 'Bilingual', 'template',
                                'test/Bilingual', 'stage6/0.4B/eng-ara_Arab')
        self.args = argparse.Namespace(
            tokenizer=self.source, work_dir=self.root / 'exports', revision='main',
            private=False, convert_only=False, upload_only=False,
            force_upload=False, remove_after_upload=False,
        )
        self.folder = self.args.work_dir / model.name / checkpoint.name / 'hf_model'
        self.folder.mkdir(parents=True)
        (self.folder / 'model.safetensors').write_bytes(b'test weights')
        (self.folder / 'config.json').write_text('{}')
        (self.folder / 'checkpoint_info.json').write_text(json.dumps({
            'model_name': model.name, 'checkpoint': checkpoint.name, 'hf_template': 'template',
        }))
        finalize(self.folder, self.source)
        (self.folder.parent / 'conversion_complete.json').write_text(json.dumps(
            models.identity(self.task, self.source),
        ))
        self.api = FakeHub()
        self.record = self.root / 'download.json'
        hub = patch('huggingface_hub.HfApi', return_value=self.api)
        hub.start()
        self.addCleanup(hub.stop)
        download = patch('huggingface_hub.hf_hub_download', side_effect=self.download)
        download.start()
        self.addCleanup(download.stop)

    @property
    def remote_marker(self):
        return f'{self.task.subfolder}/{models.UPLOAD_MARKER}'

    def download(self, repo, filename, **kwargs):
        self.record.write_bytes(self.api.files[filename])
        return self.record

    def upload(self):
        with patch.object(models, 'export', return_value=self.folder):
            self.assertEqual(models.run(self.args, [self.task]), 0)

    def test_completed_upload_skips_even_after_local_weights_removed(self):
        self.upload()
        self.assertIn(self.remote_marker, self.api.files)
        shutil.rmtree(self.args.work_dir)
        with patch.object(models, 'export', side_effect=AssertionError('must skip')):
            self.assertEqual(models.run(self.args, [self.task]), 0)
        self.assertEqual(self.api.uploads, 1)

    def test_changed_source_not_skipped(self):
        self.upload()
        (self.task.checkpoint / '.metadata').write_text('new checkpoint metadata')
        self.assertFalse(models.already_uploaded(self.api, self.task, self.args))

    def test_changed_tokenizer_not_skipped(self):
        self.upload()
        with (self.source / 'tokenizer_config.json').open('a') as handle:
            handle.write('\n')
        self.assertFalse(models.already_uploaded(self.api, self.task, self.args))

    def test_missing_modified_or_extra_remote_file_not_skipped(self):
        self.upload()
        original = dict(self.api.files)
        path = f'{self.task.subfolder}/model.safetensors'
        for change in ('missing', 'modified', 'extra'):
            with self.subTest(change=change):
                self.api.files = dict(original)
                if change == 'missing':
                    del self.api.files[path]
                elif change == 'modified':
                    self.api.files[path] = b'changed data'
                else:
                    self.api.files[f'{self.task.subfolder}/unexpected.txt'] = b'new file'
                self.assertFalse(models.already_uploaded(self.api, self.task, self.args))

    def test_failed_upload_has_no_success_record_and_can_retry(self):
        self.api.fail_upload = True
        with patch.object(models, 'export', return_value=self.folder), self.assertLogs(models.LOG, 'ERROR'):
            self.assertEqual(models.run(self.args, [self.task]), 1)
        self.assertNotIn(self.remote_marker, self.api.files)
        self.api.fail_upload = False
        self.upload()
        self.assertTrue(models.already_uploaded(self.api, self.task, self.args))

    def test_exact_legacy_upload_adopted_without_export_or_weights_upload(self):
        self.upload()
        del self.api.files[self.remote_marker]
        with patch.object(models, 'export', side_effect=AssertionError('must skip')):
            self.assertEqual(models.run(self.args, [self.task]), 0)
        self.assertIn(self.remote_marker, self.api.files)
        self.assertEqual(self.api.uploads, 1)

    def test_legacy_with_different_weights_not_adopted(self):
        self.upload()
        del self.api.files[self.remote_marker]
        self.api.files[f'{self.task.subfolder}/model.safetensors'] = b'wrong weight'
        self.assertFalse(models.already_uploaded(self.api, self.task, self.args))
        self.assertNotIn(self.remote_marker, self.api.files)

    def test_force_upload_bypasses_success_record(self):
        self.upload()
        self.args.force_upload = True
        self.upload()
        self.assertEqual(self.api.uploads, 2)

    def test_old_cache_paths_and_symlink_aliases_are_equivalent(self):
        alias = self.root / 'tokenizer-alias'
        alias.symlink_to(self.source, target_is_directory=True)
        expected = models.identity(self.task, self.source)
        self.args.tokenizer = alias
        self.assertEqual(models.identity(self.task, alias), expected)
        old = json.loads(json.dumps(expected))
        for stamp in old['tokenizer']:
            stamp[0] = str(alias / Path(stamp[0]).name)
        self.assertEqual(models.canonical_identity(old), expected)

    def test_invalid_or_old_completion_record_not_skipped(self):
        self.upload()
        record = self.api.files[self.remote_marker]
        self.api.files[self.remote_marker] = b'broken json'
        with self.assertLogs(models.LOG, 'WARNING'):
            self.assertFalse(models.already_uploaded(self.api, self.task, self.args))
        old = json.loads(record)
        old['format_version'] -= 1
        self.api.files[self.remote_marker] = json.dumps(old).encode()
        self.assertFalse(models.already_uploaded(self.api, self.task, self.args))

    def test_cleanup_keeps_remote_success_record(self):
        self.args.remove_after_upload = True
        self.upload()
        self.assertFalse(self.folder.exists())
        self.assertTrue(models.already_uploaded(self.api, self.task, self.args))


if __name__ == '__main__':
    unittest.main()
