"""Public hygiene negatives, deterministic regression sensitivity, and diff routing."""
import copy
import json
from pathlib import Path

import pytest
import torch

from lmhub.checks.public import check_public_repo, scan_text
from lmhub.checks.golden import golden_snapshot, check_golden
from lmhub.checks.changes import classify_paths


@pytest.mark.parametrize('leak,rule', [
    ('AKIA' + 'A' * 16, 'access_token'), ('ghp_' + 'a' * 36, 'access_token'),
    ('sk-ant-' + 'x' * 32, 'access_token'), ('sk-proj-' + 'z' * 32, 'access_token'),
    ('-----BEGIN OPENSSH PRIVATE KEY-----', 'private_key'),
    ('/' + 'Users/private/run', 'local_path'), ('/' + 'home/private/run', 'local_path'),
    ('C:\\' + 'Users\\private\\run', 'local_path'), ('person@private-domain.net', 'personal_email'),
    ('10.' + '23.42.1', 'private_ip'), ('192.' + '168.1.4', 'private_ip'), ('172.' + '31.0.3', 'private_ip'),
    ('F' + 'LA', 'internal_term'), ('flash-' + 'linear-attention', 'internal_term'),
    ('We' + 'Chat', 'internal_term'), ('微' + '信', 'internal_term'), ('群' + '聊', 'internal_term'),
    ('日' + '报', 'internal_term'), ('修内' + '科', 'internal_term'), ('Su' + 'Sun', 'internal_term'),
    ('modules_' + 'meta', 'internal_term'), ('DS-' + 'V4', 'internal_term'),
])
def test_sanitizer_catches_synthetic_leaks_without_echo(tmp_path, leak, rule):
    (tmp_path / 'readme.md').write_text('public\n' + leak)
    report = check_public_repo(tmp_path)
    assert not report['passed']
    assert {'file': 'readme.md', 'rule': rule, 'line': 2} in report['findings']
    assert leak not in json.dumps(report)


def test_public_repository_is_clean():
    report = check_public_repo(Path(__file__).resolve().parents[1])
    assert report['passed'], report['findings']
    assert report['scanned_files'] > 100


def test_public_scanner_boundaries_and_dependency_exclusion(tmp_path):
    assert not scan_text('127.0.0.1 172.15.0.1 172.32.0.1 user@example.com self.' + 'local site.' + 'local.json')
    (tmp_path / 'node_modules').mkdir()
    (tmp_path / 'node_modules' / 'fixture.md').write_text('/' + 'Users/private/run')
    (tmp_path / 'public.md').write_text('No personal data')
    assert check_public_repo(tmp_path)['passed']


def test_golden_is_reproducible_and_detects_tensor_change():
    state, threads = torch.random.get_rng_state(), torch.get_num_threads()
    snapshot = golden_snapshot(['dense_gqa', 'loop_prc'])
    assert torch.equal(torch.random.get_rng_state(), state)
    assert torch.get_num_threads() == threads
    assert check_golden(snapshot)['passed']
    changed = copy.deepcopy(snapshot)
    changed['presets']['dense_gqa']['gradients_sha256'] = '0' * 64
    verdict = check_golden(changed)
    assert not verdict['passed'] and verdict['mismatches'] == ['dense_gqa']
    assert golden_snapshot(['dense_gqa'], seed=7)['presets']['dense_gqa'] != snapshot['presets']['dense_gqa']
    with pytest.raises(ValueError):
        check_golden({'schema': 'lmhub-golden-v1', 'presets': {}})


def test_change_classifier_preserves_all_unique_paths():
    paths = ['tests/test_one.py', 'website/src/App.tsx', 'docs/guide.md', 'README.md',
             'lmhub/train.py', 'configs/scaling/t3.json', 'results/runs/one.json', 'evidence/audits/one.json']
    groups = classify_paths(paths + paths)
    assert groups['tests'] == ['tests/test_one.py']
    assert groups['website'] == ['website/src/App.tsx']
    assert groups['docs'] == ['README.md', 'docs/guide.md']
    assert groups['contract'] == ['configs/scaling/t3.json', 'lmhub/train.py']
    assert len(groups['results']) == 2
    assert sorted(sum(groups.values(), [])) == sorted(paths)
    with pytest.raises(ValueError):
        classify_paths(['../outside.py'])
