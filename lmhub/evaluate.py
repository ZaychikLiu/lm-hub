"""Verified checkpoint evaluation and seeded reference generation."""
from __future__ import annotations

import json
import math
from pathlib import Path

import torch


def checkpoint_model(path):
    from lmhub.runtime.checkpoint import verify_checkpoint, load_checkpoint
    from lmhub.models.config import LMConfig
    from lmhub.models.registry import build_model
    path = Path(path)
    verify_checkpoint(path)
    state = json.loads((path / 'trainer_state.json').read_text())
    config = LMConfig.from_dict(state['config'])
    if config.fingerprint != state['model_hash']:
        raise ValueError('Checkpoint configuration fingerprint mismatch')
    model = build_model(config)
    load_checkpoint(path, model, model_hash=config.fingerprint,
                    protocol_hash=state['protocol_hash'], mode=state['mode'], restore_rng=False)
    return model.eval(), config


def evaluate(args):
    from lmhub.data.eval import evaluate_bpb_and_cdf, evaluate_ruler_micro
    from lmhub.train import _validation_batches
    model, config = checkpoint_model(args.checkpoint)
    if args.dataset == "shards" and args.data_dir is None:
        raise ValueError("Shard evaluation requires --data-dir")
    batches = _validation_batches(config, args)
    result = {'metrics': evaluate_bpb_and_cdf(model, batches),
              'scope': 'synthetic diagnostic' if args.dataset == 'synthetic' else 'development shards',
              'model_hash': config.fingerprint}
    if args.probes:
        result['probes'] = evaluate_ruler_micro(model, config.vocab_size, config.seq_len, seed=args.seed)
    if args.output:
        from lmhub.runtime.tracking import atomic_json
        atomic_json(args.output, result)
    return result


def generate(args):
    if not math.isfinite(args.temperature) or args.temperature < 0:
        raise ValueError("temperature must be finite and nonnegative")
    from lmhub.models.registry import build_model, get_preset
    from lmhub.inference.decoding import sample_deterministic_fp64
    torch.manual_seed(args.seed)
    if args.checkpoint:
        model, config = checkpoint_model(args.checkpoint)
    else:
        config = get_preset(args.preset)
        model = build_model(config).eval()
    if args.tokens:
        ids = [int(value) for value in args.tokens.split(',')]
    else:
        ids = list(args.prompt.encode('utf-8')) or [0]
    if min(ids) < 0 or max(ids) >= config.vocab_size:
        raise ValueError('Prompt tokens exceed model vocabulary; supply --tokens for non-byte vocabularies')
    tokens = torch.tensor([ids], dtype=torch.long)
    generator = torch.Generator().manual_seed(args.seed)
    with torch.inference_mode():
        for _ in range(args.max_new_tokens):
            logits = model(tokens[:, -config.seq_len:])['logits'][:, -1]
            token = sample_deterministic_fp64(logits, temperature=args.temperature, generator=generator)
            tokens = torch.cat((tokens, token[:, None]), dim=1)
    result = {'tokens': tokens[0].tolist(), 'initialized_from': 'checkpoint' if args.checkpoint else 'random_preset'}
    return result
