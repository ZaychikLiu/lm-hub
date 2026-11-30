"""Trainer contracts: exact restart replay, real BPB and schedule boundaries."""
import argparse
import json

import pytest
import torch

from lmhub.models.config import LMConfig
from lmhub.runtime.checkpoint import resolve_checkpoint
from lmhub.train import add_train_arguments, learning_rate, train


def _arguments(tmp_path, name, extra=(), vocab_size=16):
    config = tmp_path / 'model.json'
    config.write_text(json.dumps(LMConfig(vocab_size=vocab_size, seq_len=8, d_model=8,
        n_layers=1, n_heads=2, n_kv_heads=2, head_dim=4, d_ff=16, dropout=.1).to_dict()))
    site = tmp_path / 'site.json'
    site.write_text(json.dumps({'runtime_dir': str(tmp_path / 'runtime'),
                               'hf_cache_dir': str(tmp_path / 'cache')}))
    parser = argparse.ArgumentParser()
    add_train_arguments(parser)
    return parser.parse_args(['--config', str(config), '--site-config', str(site),
        '--output', str(tmp_path / name), '--backend', 'cpu', '--steps', '3',
        '--batch-size', '2', '--grad-accum', '2', '--eval-every', '1',
        '--save-every', '3', '--warmup-steps', '1', *extra])


def test_exact_checkpoint_resume(tmp_path, monkeypatch):
    # Source traversal is tested separately; this test isolates execution replay.
    monkeypatch.setattr('lmhub.protocol.fingerprint.method_source_fingerprint', lambda config: 'test-source')
    uninterrupted = train(_arguments(tmp_path, 'full'))
    interrupted = train(_arguments(tmp_path, 'resumed', ['--max-wall-hours', '0.000000001']))
    assert interrupted == {'status': 'paused', 'step': 1, 'exit_code': 3}
    resumed = train(_arguments(tmp_path, 'resumed'))
    assert resumed['step'] == uninterrupted['step'] == 3
    assert resumed['cumulative_flops'] == uninterrupted['cumulative_flops'] > 0
    states = [torch.load(resolve_checkpoint(tmp_path / name) / 'model.pt', weights_only=True)
              for name in ('full', 'resumed')]
    assert states[0].keys() == states[1].keys()
    assert all(torch.equal(states[0][key], states[1][key]) for key in states[0])
    logs = [[json.loads(line) for line in (tmp_path / name / 'metrics.jsonl').read_text().splitlines()]
            for name in ('full', 'resumed')]
    assert logs[0] == logs[1]
    assert logs[0][-1]['validation']['num_bytes'] == 16
    assert logs[0][-1]['validation']['val_bpb'] > 0
    assert json.loads((tmp_path / 'resumed' / 'run_status.json').read_text())['status'] == 'complete'


def test_schedule_boundaries():
    assert learning_rate(1, 10, 1., warmup=2) == .5
    assert learning_rate(2, 10, 1., warmup=2) == 1.
    assert learning_rate(10, 10, 1., warmup=2) == pytest.approx(.1)
    assert learning_rate(5, 10, 1., warmup=2, schedule='wsd') == 1.
    assert learning_rate(10, 10, 1., warmup=2, schedule='wsd') == pytest.approx(.1)
    assert learning_rate(10, 10, 1., warmup=2, schedule='constant') == 1.


def _shard_data(tmp_path):
    root = tmp_path / 'data'
    texts = {'train': 'Training documents use uneven lengths.\nSecond sample.\n',
             'dev': 'Validation sample.\nShort test.\n',
             'heldout_val': 'Independent heldout sample.\n'}
    for split, text in texts.items():
        directory = root / split
        directory.mkdir(parents=True)
        (directory / 'part.txt').write_text(text)
    return root


def test_shard_training_exact_resume(tmp_path, monkeypatch):
    monkeypatch.setattr('lmhub.protocol.fingerprint.method_source_fingerprint', lambda config: 'test-source')
    root = _shard_data(tmp_path)
    common = ['--dataset', 'shards', '--data-dir', str(root)]
    full = train(_arguments(tmp_path, 'shard-full', common, vocab_size=258))
    paused = train(_arguments(tmp_path, 'shard-resumed',
        [*common, '--max-wall-hours', '0.000000001'], vocab_size=258))
    assert paused['status'] == 'paused' and paused['step'] == 1
    saved = torch.load(resolve_checkpoint(tmp_path / 'shard-resumed') / 'data_stream.pt', weights_only=False)
    assert saved['buffer'] and saved['dataset']['cursor'] > 0
    resumed = train(_arguments(tmp_path, 'shard-resumed', common, vocab_size=258))
    assert resumed['tokens'] == full['tokens'] == 96
    full_state = torch.load(resolve_checkpoint(tmp_path / 'shard-full') / 'model.pt', weights_only=True)
    resumed_state = torch.load(resolve_checkpoint(tmp_path / 'shard-resumed') / 'model.pt', weights_only=True)
    assert all(torch.equal(value, resumed_state[key]) for key, value in full_state.items())
    logs = [[json.loads(line) for line in (tmp_path / name / 'metrics.jsonl').read_text().splitlines()]
            for name in ('shard-full', 'shard-resumed')]
    assert logs[0] == logs[1]
    assert logs[0][-1]['validation']['num_bytes'] == 16
    assert logs[0][-1]['validation']['num_tokens'] == 16


def test_empty_shard_records_fail_without_spinning(tmp_path):
    from lmhub.train import TrainingStream
    root = _shard_data(tmp_path)
    (root / 'train' / 'part.txt').unlink()
    (root / 'train' / 'part.jsonl').write_text('{"input_ids": []}\n{"text": ""}\n')
    args = _arguments(tmp_path, 'empty', ['--dataset', 'shards', '--data-dir', str(root)], vocab_size=258)
    stream = TrainingStream(LMConfig.from_dict(json.loads(args.config.read_text())), args)
    underlying = stream.dataset
    class BoundedDataset:
        count = 0
        def __iter__(self):
            for record in underlying:
                self.count += 1
                assert self.count <= 12, 'Empty shard iteration failed to terminate'
                yield record
    stream.dataset = BoundedDataset()
    stream.iterator = iter(stream.dataset)
    with pytest.raises(ValueError, match='no usable shard records'):
        stream.batch()
    assert stream.dataset.count == 4


def test_empty_records_before_usable_tokens(tmp_path):
    from lmhub.train import TrainingStream
    root = _shard_data(tmp_path)
    (root / 'train' / 'part.txt').unlink()
    records = [{'input_ids': []}, {'input_ids': list(range(30))}, {'text': ''}]
    (root / 'train' / 'part.jsonl').write_text(''.join(json.dumps(record) + '\n' for record in records))
    args = _arguments(tmp_path, 'mixed', ['--dataset', 'shards', '--data-dir', str(root)], vocab_size=258)
    stream = TrainingStream(LMConfig.from_dict(json.loads(args.config.read_text())), args)
    x, y = stream.batch()
    expected = torch.arange(18).reshape(2, 9)
    assert torch.equal(x, expected[:, :-1])
    assert torch.equal(y, expected[:, 1:])
    assert stream.buffer == list(range(18, 30))
