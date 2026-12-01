"""Verified checkpoint evaluation, mechanistic diagnostics, and seeded generation."""
from __future__ import annotations

import json
import math
from pathlib import Path

import torch

from lmhub.data.core_eval import evaluate_core22, evaluate_long_context
from lmhub.data.diagnostics import MDS6_AXES, run_mds6_diagnostics
from lmhub.data.eval import (
    compare_against_noise_floor,
    evaluate_bpb_and_cdf,
    evaluate_long_ppl_slope,
    evaluate_phonebook,
    evaluate_ruler_micro,
    evaluate_state_tracking_nc1,
    min_k_percent_pp,
    paired_clustered_bootstrap,
)
from lmhub.data.tokenizer import ByteTokenizer, audit_tokenizer

__all__ = [
    "MDS6_AXES",
    "audit_tokenizer",
    "checkpoint_model",
    "compare_against_noise_floor",
    "evaluate",
    "evaluate_bpb_and_cdf",
    "evaluate_core22",
    "evaluate_diagnostics",
    "evaluate_long_context",
    "evaluate_long_ppl_slope",
    "evaluate_phonebook",
    "evaluate_ruler_micro",
    "evaluate_state_tracking_nc1",
    "generate",
    "min_k_percent_pp",
    "paired_clustered_bootstrap",
    "run_mds6_diagnostics",
]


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
    if hasattr(model, "set_step") and "step" in state:
        model.set_step(int(state["step"]))
    return model.eval(), config


def evaluate_diagnostics(model, *, tokenizer=None, eval_seed: int = 42, **kwargs) -> dict:
    """Run the MDS-6 (lmhub-diag-v1) mechanistic diagnostic suite on a model."""
    return run_mds6_diagnostics(model, tokenizer=tokenizer, eval_seed=eval_seed, **kwargs)


def evaluate(args):
    from lmhub.train import _validation_batches
    model, config = checkpoint_model(args.checkpoint)
    if args.dataset == "shards" and args.data_dir is None:
        raise ValueError("Shard evaluation requires --data-dir")
    batches = _validation_batches(config, args)
    result = {'metrics': evaluate_bpb_and_cdf(model, batches),
              'scope': 'synthetic diagnostic' if args.dataset == 'synthetic' else 'development shards',
              'model_hash': config.fingerprint}
    if getattr(args, "probes", False):
        result['probes'] = evaluate_ruler_micro(model, config.vocab_size, config.seq_len, seed=args.seed)
        max_pairs = min(config.seq_len // 2 - 1, (config.vocab_size + 2) // 2 - 2)
        pair_counts = tuple(p for p in (2, 4, 8) if p <= max_pairs)
        if pair_counts:
            result['phonebook'] = evaluate_phonebook(model, config.vocab_size, config.seq_len, n_pairs_list=pair_counts, seed=args.seed)
        depth = min(8, config.seq_len - 2)
        if depth >= 1:
            result['state_tracking'] = evaluate_state_tracking_nc1(model, config.vocab_size, config.seq_len, depth=depth, seed=args.seed)
        slope_edges = (
            tuple(sorted({max(2, config.seq_len // 4), max(4, config.seq_len // 2)} - {config.seq_len}))
            if config.seq_len <= 16
            else (16, 32, 64, 128)
        )
        result['long_ppl_slope'] = evaluate_long_ppl_slope(model, batches, bucket_edges=slope_edges or (2,))
        tok = ByteTokenizer() if config.vocab_size == 259 else None
        result['mds6'] = run_mds6_diagnostics(model, tokenizer=tok, eval_seed=args.seed)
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
