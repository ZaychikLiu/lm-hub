"""Resumable training entry point with audited compute and explicit runtime selection."""
from __future__ import annotations

import argparse
from contextlib import nullcontext
import hashlib
import json
import math
import os
from pathlib import Path
import random
import time

import torch


def add_train_arguments(parser):
    source = parser.add_mutually_exclusive_group()
    source.add_argument('--config', type=Path)
    source.add_argument('--preset', default='dense_gqa')
    parser.add_argument('--site-config', type=Path)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--backend', choices=('auto', 'cpu', 'ddp', 'fsdp2', 'tpu_xla'))
    parser.add_argument('--mode', choices=('research', 'formal'), default='research')
    parser.add_argument('--resume', default='auto')
    parser.add_argument('--dataset', choices=('synthetic', 'shards'), default='synthetic')
    parser.add_argument('--data-dir', type=Path)
    for name, default in [('steps', 60), ('batch-size', 8), ('grad-accum', 1),
                          ('seq-len', None), ('width', None), ('warmup-steps', 5),
                          ('eval-every', 10), ('save-every', 10), ('seed', 42)]:
        parser.add_argument('--' + name, type=int, default=default)
    for name, default in [('lr', 1e-3), ('weight-decay', .01), ('grad-clip', 1.), ('max-wall-hours', None)]:
        parser.add_argument('--' + name, type=float, default=default)
    parser.add_argument('--lr-schedule', choices=('cosine', 'wsd', 'constant'), default='cosine')
    parser.add_argument('--bf16', action='store_true')


def learning_rate(step, steps, peak, warmup=0, schedule='cosine'):
    if warmup and step <= warmup:
        return peak * step / warmup
    progress = min(1., max(0., (step - warmup) / max(1, steps - warmup)))
    if schedule == 'constant':
        return peak
    if schedule == 'wsd':
        progress = max(0., (progress - .8) / .2)
    return peak * (.1 + .9 * .5 * (1 + math.cos(math.pi * progress)))


class TrainingStream:
    """Persist both document cursor and unconsumed tokens for exact replay."""
    def __init__(self, config, args, rank=0, world_size=1):
        self.config, self.args = config, args
        self.buffer = []
        self.dataset = None
        self.generator = torch.Generator().manual_seed(args.seed + rank)
        if args.dataset == 'shards':
            from lmhub.data.pipeline import ShardDataset, SplitManager
            root = Path(args.data_dir)
            manifests = {name: [p for p in (root / name).glob('*') if p.suffix in ('.txt', '.bin', '.jsonl', '.parquet')]
                         for name in SplitManager.names}
            self.splits = SplitManager(manifests)
            self.dataset = ShardDataset(self.splits['train'], rank=rank, world_size=world_size)
            self.iterator = iter(self.dataset)

    def batch(self):
        b, length = self.args.batch_size, self.config.seq_len
        if self.dataset is None:
            tokens = torch.randint(self.config.vocab_size, (b, length + 1), generator=self.generator)
        else:
            needed = b * (length + 1)
            empty = 0
            while len(self.buffer) < needed:
                try:
                    record = next(self.iterator)
                except StopIteration:
                    self.iterator = iter(self.dataset)
                    empty += 1
                    if empty > 1:
                        raise ValueError('Training rank has no usable shard records')
                    continue
                if record:
                    empty = 0
                self.buffer.extend(record)
            tokens = torch.tensor(self.buffer[:needed]).reshape(b, length + 1)
            del self.buffer[:needed]
            if tokens.min() < 0 or tokens.max() >= self.config.vocab_size:
                raise ValueError('Shard token ID exceeds model vocabulary')
        return tokens[:, :-1], tokens[:, 1:]

    def state_dict(self):
        return {'buffer': self.buffer, 'generator': self.generator.get_state(),
                'dataset': self.dataset.state_dict() if self.dataset is not None else None}

    def load_state_dict(self, state):
        self.buffer = list(state['buffer'])
        self.generator.set_state(state['generator'])
        if self.dataset is not None:
            self.dataset.load_state_dict(state['dataset'])
            self.iterator = iter(self.dataset)


def _validation_batches(config, args):
    if args.dataset == 'synthetic':
        generator = torch.Generator().manual_seed(args.seed + 10000)
        # Synthetic symbols represent one byte each, explicitly for this diagnostic.
        return [{'input_ids': torch.randint(config.vocab_size, (args.batch_size, config.seq_len + 1), generator=generator),
                 'num_bytes': args.batch_size * config.seq_len}]
    from lmhub.data.pipeline import ShardDataset
    from lmhub.data.tokenizer import ByteTokenizer
    import itertools
    paths = [p for p in (Path(args.data_dir) / 'dev').glob('*') if p.suffix in ('.txt', '.bin', '.jsonl', '.parquet')]
    return [{'input_ids': torch.tensor(doc[:config.seq_len + 1]), 'tokenizer': ByteTokenizer()} for doc in
            itertools.islice(ShardDataset(paths), 32) if len(doc) > 1]


class _CheckpointState:
    """Materialize portable state; FSDP collectives execute on every rank."""
    def __init__(self, model, optimizer=None, *, fsdp=False):
        self.model, self.optimizer, self.fsdp = model, optimizer, fsdp

    def state_dict(self):
        if self.fsdp:
            from torch.distributed.checkpoint.state_dict import (
                get_model_state_dict, get_optimizer_state_dict, StateDictOptions)
            options = StateDictOptions(full_state_dict=True, cpu_offload=False)
            state = (get_model_state_dict(self.model, options=options) if self.optimizer is None
                     else get_optimizer_state_dict(self.model, self.optimizer, options=options))
        else:
            state = (self.optimizer or self.model).state_dict()
        return _cpu_state(state)

    def load_state_dict(self, state):
        if self.fsdp:
            from torch.distributed.checkpoint.state_dict import (
                set_model_state_dict, set_optimizer_state_dict, StateDictOptions)
            options = StateDictOptions(full_state_dict=True, cpu_offload=False)
            if self.optimizer is None:
                set_model_state_dict(self.model, state, options=options)
            else:
                set_optimizer_state_dict(self.model, self.optimizer, state, options=options)
        else:
            if self.optimizer is not None and len(state["param_groups"]) == 1 and len(self.optimizer.param_groups) > 1:
                # Older checkpoints stored model-order parameters in one AdamW group.
                old_group = state["param_groups"][0]
                parameters = list(self.model.parameters())
                if len(old_group["params"]) != len(parameters):
                    raise ValueError("Legacy optimizer parameter count mismatch")
                old_ids = {id(p): key for p, key in zip(parameters, old_group["params"])}
                current = self.optimizer.state_dict()
                migrated = {"state": {}, "param_groups": []}
                for live, saved in zip(self.optimizer.param_groups, current["param_groups"]):
                    group = {**old_group, **saved}
                    for key in ("lr", "betas", "eps", "amsgrad"):
                        if key in old_group:
                            group[key] = old_group[key]
                    migrated["param_groups"].append(group)
                    for p, key in zip(live["params"], saved["params"]):
                        if old_ids[id(p)] in state["state"]:
                            migrated["state"][key] = state["state"][old_ids[id(p)]]
                state = migrated
            (self.optimizer or self.model).load_state_dict(state)


def _cpu_state(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu()
    if isinstance(value, dict):
        return {key: _cpu_state(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_cpu_state(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_cpu_state(item) for item in value)
    return value


def train(args):
    """Run training and restore the caller's deterministic algorithm setting."""
    was_deterministic = torch.are_deterministic_algorithms_enabled()
    was_warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    try:
        return _train(args)
    finally:
        torch.use_deterministic_algorithms(was_deterministic, warn_only=was_warn_only)


def _train(args):
    from lmhub.models.config import LMConfig
    from lmhub.models.registry import get_preset, build_model
    from lmhub.protocol.compute import audit_model_cost
    from lmhub.runtime.site import load_site_config, configure_environment
    from lmhub.runtime.checkpoint import save_checkpoint, load_checkpoint, resolve_checkpoint
    from lmhub.runtime.tracking import MetricsLogger, atomic_json, write_provenance, write_run_status
    from lmhub.data.eval import evaluate_bpb_and_cdf
    from lmhub.protocol.fingerprint import method_source_fingerprint

    for field in ('steps', 'batch_size', 'grad_accum', 'eval_every', 'save_every'):
        if getattr(args, field) < 1:
            raise ValueError(field + ' must be positive')
    if args.warmup_steps < 0 or not math.isfinite(args.lr) or args.lr <= 0 or not math.isfinite(args.grad_clip) or args.grad_clip <= 0:
        raise ValueError('Invalid learning rate, warmup or gradient clipping')
    if not math.isfinite(args.weight_decay) or args.weight_decay < 0:
        raise ValueError('weight-decay must be finite and nonnegative')
    if args.max_wall_hours is not None and (not math.isfinite(args.max_wall_hours) or args.max_wall_hours <= 0):
        raise ValueError('max-wall-hours must be finite and positive')
    site = load_site_config(args.site_config, cli={'output_dir': args.output, 'data_dir': args.data_dir, 'backend': args.backend})
    configure_environment(site)
    args.data_dir = site['data_dir']
    output = Path(site['output_dir'])
    backend = site['backend']
    rank, world, local = (int(os.environ.get(k, d)) for k, d in [('RANK', '0'), ('WORLD_SIZE', '1'), ('LOCAL_RANK', '0')])
    if backend == 'auto':
        backend = 'ddp' if world > 1 or torch.cuda.is_available() else 'cpu'
    if backend == 'cpu' and world > 1:
        raise ValueError('Use --backend ddp for multi-process CPU training')
    random.seed(args.seed)
    import numpy as np
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if backend == 'cpu':
        torch.use_deterministic_algorithms(True)
    config = LMConfig.from_dict(json.loads(args.config.read_text())) if args.config else get_preset(args.preset)
    updates = {}
    if args.seq_len is not None:
        updates['seq_len'] = args.seq_len
    if args.width is not None:
        if args.width < 8 or args.width % config.n_heads:
            raise ValueError('width must be >= 8 and divisible by n_heads')
        updates.update(d_model=args.width, head_dim=args.width // config.n_heads, d_ff=round(2.75 * args.width))
    config = config.with_updates(**updates)
    from lmhub.experiments.export_data import _sanitize
    if _sanitize(config.to_dict()) != config.to_dict():
        raise ValueError('Model configuration contains nonportable identity or path metadata')
    config.validate()
    tpu = None
    if backend == 'tpu_xla':
        from lmhub.backends.tpu_xla import initialize_tpu, TPUPlan
        import torch_xla.runtime as xr
        xr.use_spmd()
        devices = xr.global_runtime_device_count()
        if world != 1:
            raise ValueError('TPU SPMD training requires one controller process')
        tpu = initialize_tpu(TPUPlan(num_devices=devices, fsdp_parallel=devices,
                                    global_batch_size=args.batch_size, seq_len=config.seq_len,
                                    gradient_accumulation_steps=args.grad_accum, precision='bf16' if args.bf16 else 'fp32'))
        device = tpu['device']
        tpu['xla_model'].set_rng_state(args.seed, device=device)
    else:
        device = torch.device('cuda', local) if backend != 'cpu' and torch.cuda.is_available() else torch.device('cpu')
    if backend == 'fsdp2' and device.type != 'cuda':
        raise ValueError('fsdp2 requires CUDA')
    distributed = backend in ('ddp', 'fsdp2') and world > 1
    if device.type == 'cuda':
        torch.cuda.set_device(local)
    if distributed:
        torch.distributed.init_process_group('nccl' if device.type == 'cuda' else 'gloo')
    tokens_per_step = args.batch_size * config.seq_len * args.grad_accum * world
    audit = audit_model_cost(config, optimizer_step_tokens=tokens_per_step)
    per_step = audit['flops_per_token_by_optimizer']['adamw'] * tokens_per_step
    protocol = {key: getattr(args, key) for key in ('steps', 'batch_size', 'grad_accum', 'seed', 'lr', 'lr_schedule', 'warmup_steps', 'weight_decay', 'grad_clip', 'bf16', 'dataset')}
    protocol.update(world_size=world, model_hash=config.fingerprint)
    protocol_hash = hashlib.sha256(json.dumps(protocol, sort_keys=True).encode()).hexdigest()
    compatibility = dict(model_hash=config.fingerprint, protocol_hash=protocol_hash, mode=args.mode)
    model = build_model(config).to(device)
    parity = None
    from lmhub.protocol.compute import LINEAR_MIXERS
    if LINEAR_MIXERS.intersection(config.resolved_layer_mixers()):
        from lmhub.optim.parity import check_chunk_vs_recurrent_parity
        ids = torch.arange(2 * config.seq_len, device=device).reshape(2, config.seq_len) % config.vocab_size
        parity = check_chunk_vs_recurrent_parity(model, ids)
        if not parity['finite'] or parity['max_abs_diff'] >= 1e-4:
            raise ValueError('Chunk/recurrent preflight failed')
    if tpu:
        from lmhub.backends.tpu_xla import shard_tensor
        for parameter in model.parameters():
            shard_tensor(parameter, tpu)
    if backend == 'fsdp2':
        from lmhub.backends.gpu_distributed import apply_fsdp2, FSDP2Plan
        model = apply_fsdp2(model, FSDP2Plan(world_size=world, local_rank=local, seq_len=config.seq_len,
                            micro_batch_size=args.batch_size, gradient_accumulation_steps=args.grad_accum,
                            precision='bf16' if args.bf16 else 'fp32'))
    elif distributed:
        model = torch.nn.parallel.DistributedDataParallel(model, device_ids=[local] if device.type == 'cuda' else None)
    base = model.module if hasattr(model, 'module') else model
    from lmhub.optim.optimizers import build_optimizer
    optimizer = build_optimizer(base, name="adamw", lr=args.lr, weight_decay=args.weight_decay)
    checkpoint_model = _CheckpointState(base, fsdp=backend == 'fsdp2')
    checkpoint_optimizer = _CheckpointState(base, optimizer, fsdp=backend == 'fsdp2')
    stream = TrainingStream(config, args, rank, world)
    # Each rank owns its RNG and data cursor, including sharded optimizer state.
    rank_output = output / f'rank-{rank}' if world > 1 else output
    checkpoint = resolve_checkpoint(rank_output, args.resume)
    if checkpoint is None and (rank_output / 'metrics.jsonl').exists():
        if args.resume == 'never':
            raise ValueError('Existing run requires resume or a new output directory')
        previous = json.loads((rank_output / 'provenance.json').read_text())
        if any(previous.get(key) != value for key, value in compatibility.items()):
            raise ValueError('Existing run compatibility mismatch')
    state = {'step': 0, 'cumulative_flops': 0., 'tokens': 0}
    if checkpoint:
        state = load_checkpoint(checkpoint, checkpoint_model, checkpoint_optimizer, data_stream=stream, map_location='cpu', **compatibility)
        if tpu:
            if 'xla_rng_state' not in state:
                raise ValueError('Checkpoint lacks XLA RNG state')
            tpu['xla_model'].set_rng_state(state['xla_rng_state'], device=device)
    logger = MetricsLogger(rank_output)
    logger.rewind_events(state['step'])
    public_config = config.to_dict()
    metadata = {**compatibility, 'config': public_config, 'protocol': protocol,
                'source_fingerprint': method_source_fingerprint(config), 'backend': backend,
                'world_size': world, 'parity': parity, 'cost_audit': audit, 'tier': 'T0' if args.dataset == 'synthetic' else 'unclassified'}
    write_provenance(rank_output, metadata)
    validation = _validation_batches(config, args)
    started = time.monotonic()
    write_run_status(rank_output, {'status': 'running', 'step': state['step']})
    def checkpoint_now():
        if tpu:
            state['xla_rng_state'] = int(tpu['xla_model'].get_rng_state(device=device))
        save_checkpoint(rank_output / 'checkpoints' / f"step-{state['step']}", checkpoint_model, checkpoint_optimizer,
                        {**state, 'config': public_config}, data_stream=stream, **compatibility)
    try:
        for step in range(state['step'] + 1, args.steps + 1):
            model.train()
            base.set_step(step)
            optimizer.zero_grad(set_to_none=True)
            lr = learning_rate(step, args.steps, args.lr, args.warmup_steps, args.lr_schedule)
            for group in optimizer.param_groups:
                group['lr'] = lr
            loss_value = ce_value = aux_value = 0.
            for micro in range(args.grad_accum):
                x, y = stream.batch()
                if tpu:
                    x, y = shard_tensor(x, tpu, is_batch=True), shard_tensor(y, tpu, is_batch=True)
                else:
                    x, y = x.to(device), y.to(device)
                sync = model.no_sync() if distributed and backend == 'ddp' and micro + 1 < args.grad_accum else nullcontext()
                if backend == 'fsdp2':
                    model.set_requires_gradient_sync(micro + 1 == args.grad_accum)
                with sync:
                    with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=args.bf16):
                        outputs = model(x, y)
                        loss = outputs['loss'] / args.grad_accum
                    if not torch.isfinite(loss):
                        raise FloatingPointError('Non-finite training loss')
                    loss.backward()
                loss_value += float(loss.detach())
                ce_value += float(outputs["ce_loss"].detach()) / args.grad_accum
                aux_value += float(outputs["aux_loss"].detach()) / args.grad_accum
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip, error_if_nonfinite=True)
            if tpu:
                from lmhub.backends.tpu_xla import optimizer_step
                optimizer_step(optimizer, tpu)
            else:
                optimizer.step()
            base.update_moe_biases()
            state.update(step=step, cumulative_flops=state['cumulative_flops'] + per_step,
                         tokens=state['tokens'] + tokens_per_step)
            event = {'step': step, 'train_loss': loss_value, 'ce_loss': ce_value, 'aux_loss': aux_value, 'lr': lr, 'grad_norm': float(grad_norm),
                     'cumulative_flops': state['cumulative_flops']}
            if step % args.eval_every == 0 or step == args.steps:
                metrics = evaluate_bpb_and_cdf(model, validation)
                if distributed:
                    # Every rank evaluates the same fixed corpus. Reduce sufficient
                    # statistics, keeping quantiles from that identical corpus.
                    totals = torch.tensor([metrics['val_loss'] * metrics['num_tokens'],
                                           metrics['num_tokens'], metrics['num_bytes']],
                                          dtype=torch.float64, device=device)
                    torch.distributed.all_reduce(totals)
                    nll, count, byte_count = totals.tolist()
                    metrics.update(val_loss=nll / count, val_bpb=nll / (byte_count * math.log(2)),
                                   num_tokens=int(count), num_bytes=byte_count)
                event['validation'] = metrics
            logger.log(event)
            atomic_json(rank_output / 'budget.json', {**state, 'audited_flops_per_step': per_step, 'optimizer': 'adamw'})
            timed_out = args.max_wall_hours is not None and time.monotonic() - started >= args.max_wall_hours * 3600
            if distributed:
                flag = torch.tensor(int(timed_out), device=device)
                torch.distributed.all_reduce(flag, op=torch.distributed.ReduceOp.MAX)
                timed_out = bool(flag.item())
            if step % args.save_every == 0 or step == args.steps or timed_out:
                checkpoint_now()
            if timed_out:
                write_run_status(rank_output, {'status': 'paused', 'step': step, 'reason': 'wall_budget'})
                return {'status': 'paused', 'step': step, 'exit_code': 3}
        atomic_json(rank_output / 'bpb_final.json', json.loads((rank_output / 'metrics.jsonl').read_text().splitlines()[-1])['validation'])
        write_run_status(rank_output, {'status': 'complete', **state})
        return {'status': 'complete', **state}
    except Exception as exc:
        write_run_status(rank_output, {'status': 'failed', 'step': state['step'], 'error_type': type(exc).__name__})
        raise
    finally:
        if backend in ('ddp', 'fsdp2') and torch.distributed.is_initialized():
            torch.distributed.destroy_process_group()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    add_train_arguments(parser)
    result = train(parser.parse_args(argv))
    print(json.dumps(result, allow_nan=False))
    return result.get('exit_code', 0)


if __name__ == '__main__':
    raise SystemExit(main())
