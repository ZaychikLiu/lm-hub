"""Resumable training entry point with audited compute and explicit runtime selection."""
from __future__ import annotations

import argparse
from contextlib import nullcontext
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
import random
import shutil
import sys
import time

import torch


def add_train_arguments(parser):
    from lmhub.optim.optimizers import SUPPORTED_OPTIMIZERS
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
    parser.add_argument('--data-mix', type=Path, default=None)
    parser.add_argument('--init-from', type=Path, default=None)
    for name, default in [('steps', 60), ('batch-size', 8), ('grad-accum', 1),
                          ('seq-len', None), ('width', None), ('warmup-steps', 5),
                          ('decay-steps', None), ('eval-every', 10), ('save-every', 10),
                          ('telemetry-every', 0), ('eos-id', 0), ('wsm-merge-window', 0),
                          ('seed', 42)]:
        parser.add_argument('--' + name, type=int, default=default)
    for name, default in [('lr', 1e-3), ('min-lr-ratio', None), ('weight-decay', .01),
                          ('grad-clip', 1.), ('max-wall-hours', None),
                          ('z-loss-coef', 0.0), ('qk-clip-tau', 0.0), ('doc-mask-ratio', 0.0),
                          ('rope-base', None), ('yarn-scale', None)]:
        parser.add_argument('--' + name, type=float, default=default)
    parser.add_argument('--lr-schedule', choices=('cosine', 'wsd', 'wsd_cosine', 'wsd_linear', 'wsd_1sqrt', 'constant'), default='cosine')
    parser.add_argument('--optimizer', choices=SUPPORTED_OPTIMIZERS, default='adamw')
    parser.add_argument('--pack-mode', choices=('concat', 'varlen'), default='concat')
    parser.add_argument('--speedups', choices=('none', 'exact', 'fast'), default='none')
    parser.add_argument('--bf16', action='store_true')


def learning_rate(step, steps, peak, warmup=0, schedule='cosine', decay_steps=None, min_lr_ratio=None):
    valid_schedules = ('cosine', 'wsd', 'wsd_cosine', 'wsd_linear', 'wsd_1sqrt', 'constant')
    if schedule not in valid_schedules:
        raise ValueError(f'Unknown lr_schedule {schedule!r}; expected one of {valid_schedules}')
    if decay_steps is not None and (isinstance(decay_steps, bool) or not isinstance(decay_steps, int) or decay_steps < 0):
        raise ValueError('decay_steps must be a nonnegative integer')
    default_min = 0.0 if schedule == 'wsd_linear' else 0.1
    min_ratio = default_min if min_lr_ratio is None else float(min_lr_ratio)
    if not math.isfinite(min_ratio) or not 0.0 <= min_ratio <= 1.0:
        raise ValueError('min_lr_ratio must lie in [0, 1]')
    if warmup and step <= warmup:
        return peak * step / warmup
    if schedule == 'constant':
        return peak
    progress = min(1., max(0., (step - warmup) / max(1, steps - warmup)))
    if schedule == 'cosine':
        return peak * (min_ratio + (1.0 - min_ratio) * 0.5 * (1.0 + math.cos(math.pi * progress)))
    if decay_steps is None:
        decay_progress = min(1.0, max(0.0, (progress - 0.8) / 0.2))
    elif decay_steps == 0:
        decay_progress = 0.0
    else:
        decay_start = max(warmup, steps - decay_steps)
        decay_progress = 0.0 if step <= decay_start else min(1.0, max(0.0, (step - decay_start) / max(1, steps - decay_start)))
    if schedule in ('wsd', 'wsd_cosine'):
        factor = min_ratio + (1.0 - min_ratio) * 0.5 * (1.0 + math.cos(math.pi * decay_progress))
    elif schedule == 'wsd_linear':
        factor = min_ratio + (1.0 - min_ratio) * (1.0 - decay_progress)
    else:  # wsd_1sqrt
        factor = min_ratio + (1.0 - min_ratio) * (1.0 - math.sqrt(decay_progress))
    return peak * factor


def _resolve_data_mix(mix_path: Path, data_dir: Path | None, seq_len: int, seed: int, rank: int, world_size: int):
    from lmhub.data.pipeline import ShardDataset, WeightedMixtureDataset
    mix_path = Path(mix_path)
    raw = json.loads(mix_path.read_text(encoding='utf-8'))
    if not isinstance(raw, dict) or not raw:
        raise ValueError('data-mix JSON must be a nonempty mapping')
    suffixes = ('.txt', '.bin', '.jsonl', '.parquet')

    def _collect_shards(spec_item, domain_name):
        if isinstance(spec_item, (str, Path)):
            candidates = [Path(spec_item)]
        elif isinstance(spec_item, list):
            candidates = [Path(p) for p in spec_item]
        else:
            raise ValueError(f'Invalid shard specification for domain {domain_name!r}')
        resolved = []
        for cand in candidates:
            if not cand.is_absolute():
                near_mix = mix_path.parent / cand
                near_data = (Path(data_dir) / cand) if data_dir is not None else near_mix
                cand = near_mix if near_mix.exists() else near_data
            if cand.is_dir():
                resolved.extend(sorted(p for p in cand.glob('*') if p.suffix.lower() in suffixes))
            else:
                resolved.append(cand)
        if not resolved:
            raise ValueError(f'Domain {domain_name!r} resolved to zero shard files')
        return resolved

    domains = {}
    for domain, entry in raw.items():
        if isinstance(entry, (int, float)) and not isinstance(entry, bool):
            weight = float(entry)
            if data_dir is None:
                cand = mix_path.parent / domain
            else:
                train_sub = Path(data_dir) / 'train' / domain
                cand = train_sub if train_sub.exists() else Path(data_dir) / domain
            shards = _collect_shards(cand, domain)
        elif isinstance(entry, dict):
            if 'weight' not in entry:
                raise ValueError(f'Domain {domain!r} entry requires weight')
            weight = float(entry['weight'])
            source = entry.get('shards', entry.get('paths', entry.get('files', entry.get('path', entry.get('dir')))))
            if source is None:
                raise ValueError(f'Domain {domain!r} entry requires shards/paths')
            shards = _collect_shards(source, domain)
        else:
            raise ValueError(f'Invalid entry for domain {domain!r} in data-mix')
        domains[domain] = (ShardDataset(shards, rank=rank, world_size=world_size), weight)
    return WeightedMixtureDataset(domains, seq_len=seq_len, seed=seed)


class TrainingStream:
    """Persist both document cursor and unconsumed tokens for exact replay."""
    def __init__(self, config, args, rank=0, world_size=1):
        self.config, self.args = config, args
        self.buffer = []
        self.doc_buffer = []
        self.dataset = None
        self.generator = torch.Generator().manual_seed(args.seed + rank)
        data_mix = getattr(args, 'data_mix', None)
        if data_mix is not None:
            self.dataset = _resolve_data_mix(data_mix, getattr(args, 'data_dir', None),
                                             config.seq_len, args.seed + rank, rank, world_size)
            self.iterator = iter(self.dataset)
        elif args.dataset == 'shards':
            from lmhub.data.pipeline import ShardDataset, SplitManager
            root = Path(args.data_dir)
            manifests = {name: [p for p in (root / name).glob('*') if p.suffix in ('.txt', '.bin', '.jsonl', '.parquet')]
                         for name in SplitManager.names}
            self.splits = SplitManager(manifests)
            self.dataset = ShardDataset(self.splits['train'], rank=rank, world_size=world_size)
            self.iterator = iter(self.dataset)

    def _next_nonempty_doc(self) -> list[int]:
        if self.dataset is None:
            length = self.config.seq_len
            low = min(length, max(2, length // 2))
            doc_len = int(torch.randint(low, length + 2, (1,), generator=self.generator).item())
            return torch.randint(self.config.vocab_size, (doc_len,), generator=self.generator).tolist()
        if self.doc_buffer:
            return self.doc_buffer.pop(0)
        empty = 0
        while True:
            try:
                record = next(self.iterator)
            except StopIteration:
                self.iterator = iter(self.dataset)
                empty += 1
                if empty > 1:
                    raise ValueError('Training rank has no usable shard records')
                continue
            if record:
                if min(record) < 0 or max(record) >= self.config.vocab_size:
                    raise ValueError('Shard token ID exceeds model vocabulary')
                return list(record)

    def batch(self):
        b, length = self.args.batch_size, self.config.seq_len
        pack_mode = getattr(self.args, 'pack_mode', 'concat')
        if pack_mode == 'varlen':
            from lmhub.data.pipeline import pack_sequences_varlen
            eos_id = getattr(self.args, 'eos_id', 0)
            doc_mask_ratio = getattr(self.args, 'doc_mask_ratio', 0.0)
            cap = max(1, b * length)
            docs: list[list[int]] = []
            total_pairs = 0
            while total_pairs < cap:
                doc = self._next_nonempty_doc()
                pairs = len(doc) - 1 if doc[-1] == eos_id else len(doc)
                if pairs <= 0:
                    continue
                if total_pairs + pairs <= cap:
                    docs.append(doc)
                    total_pairs += pairs
                elif not docs:
                    take = cap + 1 if (len(doc) > cap and doc[cap] == eos_id) else cap
                    docs.append(doc[:take])
                    remainder = doc[take:]
                    if remainder:
                        self.doc_buffer.insert(0, remainder)
                    total_pairs += cap
                else:
                    self.doc_buffer.insert(0, doc)
                    break
            packed = pack_sequences_varlen(docs, length, eos_id, doc_mask_ratio=doc_mask_ratio)
            if packed['input_ids'].numel() == 0:
                raise ValueError('Training rank has no usable varlen transitions')
            return packed['input_ids'].unsqueeze(0), packed['targets'].unsqueeze(0), packed['cu_seqlens']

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
        return {'buffer': self.buffer, 'doc_buffer': self.doc_buffer,
                'generator': self.generator.get_state(),
                'dataset': self.dataset.state_dict() if self.dataset is not None else None}

    def load_state_dict(self, state):
        self.buffer = list(state['buffer'])
        self.doc_buffer = [list(d) for d in state.get('doc_buffer', ())]
        self.generator.set_state(state['generator'])
        if self.dataset is not None:
            self.dataset.load_state_dict(state['dataset'])
            self.iterator = iter(self.dataset)


class _Utf8ByteAdapter:
    """Encode text shards to UTF-8 bytes without requiring a 259-token vocabulary."""

    def encode(self, text: str) -> list[int]:
        return list(text.encode('utf-8'))


def _validation_batches(config, args):
    data_dir = getattr(args, 'data_dir', None)
    has_dev_shards = data_dir is not None and (Path(data_dir) / 'dev').is_dir()
    if args.dataset == 'synthetic' and not (getattr(args, 'data_mix', None) is not None and has_dev_shards):
        generator = torch.Generator().manual_seed(args.seed + 10000)
        # Synthetic symbols represent one byte each, explicitly for this diagnostic.
        return [{'input_ids': torch.randint(config.vocab_size, (args.batch_size, config.seq_len + 1), generator=generator),
                 'num_bytes': args.batch_size * config.seq_len}]
    from lmhub.data.pipeline import ShardDataset
    paths = sorted(p for p in (Path(data_dir) / 'dev').glob('*') if p.suffix in ('.txt', '.bin', '.jsonl', '.parquet'))
    if config.vocab_size == 259:
        from lmhub.data.tokenizer import ByteTokenizer
        tokenizer = ByteTokenizer()
        return [{'input_ids': torch.tensor(doc[:config.seq_len + 1], dtype=torch.long), 'tokenizer': tokenizer}
                for doc in itertools.islice(ShardDataset(paths, tokenizer=tokenizer), 32) if len(doc) > 1]
    batches = []
    adapter = _Utf8ByteAdapter()
    for doc in itertools.islice(ShardDataset(paths, tokenizer=adapter), 32):
        if len(doc) > 1:
            seq = [int(t) % config.vocab_size for t in doc[:config.seq_len + 1]]
            batches.append({'input_ids': torch.tensor(seq, dtype=torch.long), 'num_bytes': len(seq) - 1})
    return batches


def _validate_fsdp2_optimizer(optimizer) -> None:
    """Fail fast when an optimizer uses proxy parameters or non-parameter-shaped state."""
    from lmhub.optim.optimizers import (
        GaLoreOptimizer, HybridOptimizer, MuonR, PSGDKron, Pion, SOAP,
        Shampoo, StreamingMuon, _GroupedMatrixOptimizer,
    )
    children = optimizer.optimizers if isinstance(optimizer, HybridOptimizer) else [optimizer]
    unsupported = (_GroupedMatrixOptimizer, PSGDKron, Shampoo, SOAP, StreamingMuon, GaLoreOptimizer, Pion, MuonR)
    for child in children:
        if isinstance(child, unsupported):
            raise NotImplementedError(
                f"FSDP2 checkpointing does not support {type(child).__name__} "
                "(grouped proxy or non-parameter-shaped Kronecker/subspace state)"
            )


def _capture_fp32_state_fields(model, sub, sub_state) -> list[tuple[torch.Tensor, dict[str, torch.Tensor]]]:
    """Extract floating-point state tensors from an optimizer checkpoint before DCP loading."""
    if not isinstance(sub_state, dict) or "state" not in sub_state:
        return []
    raw_state = sub_state.get("state", {})
    if not isinstance(raw_state, dict):
        return []
    fqn_to_param = {name: p for name, p in model.named_parameters()}
    captured: dict[int, tuple[torch.Tensor, dict[str, torch.Tensor]]] = {}

    def _record(p: torch.Tensor, entry: Any) -> None:
        if not isinstance(entry, dict):
            return
        fields = {
            str(k): v.detach().clone()
            for k, v in entry.items()
            if isinstance(v, torch.Tensor) and v.is_floating_point()
        }
        if fields:
            captured[id(p)] = (p, fields)

    for key, entry in raw_state.items():
        if isinstance(key, str) and key in fqn_to_param:
            _record(fqn_to_param[key], entry)
    for live_group, saved_group in zip(sub.param_groups, sub_state.get("param_groups", ())):
        for p, pid in zip(live_group.get("params", ()), saved_group.get("params", ())):
            if pid in raw_state:
                _record(p, raw_state[pid])
    return list(captured.values())


def _restore_fp32_state_fields(sub, captured: list[tuple[torch.Tensor, dict[str, torch.Tensor]]]) -> None:
    """Restore FP32 state tensor dtypes if set_optimizer_state_dict downcast them."""
    for p, fields in captured:
        live_entry = sub.state.get(p)
        if not isinstance(live_entry, dict):
            continue
        for key, saved_val in fields.items():
            if key not in live_entry or not isinstance(live_entry[key], torch.Tensor):
                continue
            live_val = live_entry[key]
            target_dtype = torch.float32 if saved_val.dtype in (torch.float16, torch.bfloat16) else saved_val.dtype
            if live_val.dtype != target_dtype:
                if hasattr(live_val, "device_mesh"):
                    from torch.distributed.tensor import distribute_tensor
                    local = saved_val.to(device=live_val.device, dtype=target_dtype)
                    live_entry[key] = distribute_tensor(local, live_val.device_mesh, live_val.placements)
                else:
                    target_device = p.device if key == "radius" else live_val.device
                    live_entry[key] = saved_val.to(device=target_device, dtype=target_dtype)


class _CheckpointState:
    """Materialize portable state; FSDP collectives execute on every rank."""
    def __init__(self, model, optimizer=None, *, fsdp=False):
        self.model, self.optimizer, self.fsdp = model, optimizer, fsdp

    def state_dict(self):
        if self.fsdp:
            from torch.distributed.checkpoint.state_dict import (
                get_model_state_dict, get_optimizer_state_dict, StateDictOptions)
            from lmhub.optim.optimizers import HybridOptimizer, MuonClip
            options = StateDictOptions(full_state_dict=True, cpu_offload=False)
            if self.optimizer is None:
                state = get_model_state_dict(self.model, options=options)
            else:
                _validate_fsdp2_optimizer(self.optimizer)
                if isinstance(self.optimizer, HybridOptimizer):
                    state = {
                        "version": 1,
                        "optimizers": [
                            get_optimizer_state_dict(self.model, sub, options=options)
                            for sub in self.optimizer.optimizers
                        ],
                        "types": [type(sub).__name__ for sub in self.optimizer.optimizers],
                    }
                    if isinstance(self.optimizer, MuonClip):
                        state["qk_clip_tau"] = self.optimizer.tau
                else:
                    state = get_optimizer_state_dict(self.model, self.optimizer, options=options)
        else:
            state = (self.optimizer or self.model).state_dict()
        return _cpu_state(state)

    def load_state_dict(self, state):
        if self.fsdp:
            from torch.distributed.checkpoint.state_dict import (
                set_model_state_dict, set_optimizer_state_dict, StateDictOptions)
            from lmhub.optim.optimizers import HybridOptimizer, MuonClip
            options = StateDictOptions(full_state_dict=True, cpu_offload=False)
            if self.optimizer is None:
                set_model_state_dict(self.model, state, options=options)
            else:
                _validate_fsdp2_optimizer(self.optimizer)
                if isinstance(self.optimizer, HybridOptimizer):
                    states = state["optimizers"]
                    expected_types = [type(sub).__name__ for sub in self.optimizer.optimizers]
                    if len(states) != len(self.optimizer.optimizers) or state.get("types") != expected_types:
                        raise ValueError("Hybrid optimizer checkpoint layout mismatch")
                    tau = None
                    if isinstance(self.optimizer, MuonClip):
                        tau = state.get("qk_clip_tau", self.optimizer.tau)
                        if not math.isfinite(tau) or tau <= 0:
                            raise ValueError("Invalid clipping threshold in checkpoint")
                    for sub, sub_state in zip(self.optimizer.optimizers, states):
                        self._load_fsdp_sub_optimizer(sub, sub_state, set_optimizer_state_dict, options)
                    if isinstance(self.optimizer, MuonClip) and tau is not None:
                        self.optimizer.tau = float(tau)
                        self.optimizer._bounds.clear()
                else:
                    self._load_fsdp_sub_optimizer(self.optimizer, state, set_optimizer_state_dict, options)
        else:
            if (self.optimizer is not None and isinstance(state, dict)
                    and "param_groups" in state and len(state["param_groups"]) == 1
                    and len(self.optimizer.param_groups) > 1):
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

    def _load_fsdp_sub_optimizer(self, sub, sub_state, set_optimizer_state_dict, options) -> None:
        captured = _capture_fp32_state_fields(self.model, sub, sub_state)
        has_dtensor = any(
            hasattr(p, "device_mesh")
            for group in sub.param_groups
            for p in group.get("params", ())
        )
        # Optimizers that pre-populate only "radius" at __init__ would otherwise short-circuit
        # PyTorch DCP's _init_optim_state before DTensor state shards are materialized.
        if has_dtensor and sub.state and not any(
            k in entry
            for entry in sub.state.values()
            if isinstance(entry, dict)
            for k in ("step", "momentum_buffer", "exp_avg", "exp_avg_sq")
        ):
            sub.state.clear()
        set_optimizer_state_dict(self.model, sub, sub_state, options=options)
        _restore_fp32_state_fields(sub, captured)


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


def _json_safe(value):
    if isinstance(value, torch.Tensor):
        return _json_safe(value.detach().cpu().tolist())
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _extract_max_logits_by_layer(model, outputs) -> dict[int, float]:
    peaks: dict[int, float] = {}
    for idx, block in enumerate(getattr(model, 'blocks', ())):
        tele = getattr(getattr(block, 'mixer', None), 'last_telemetry', None)
        if isinstance(tele, dict):
            val = tele.get('max_attn_logit', tele.get('max_logit'))
            if isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(val):
                peaks[idx] = max(peaks.get(idx, float('-inf')), float(val))
    raw_tele = outputs.get('telemetry') if isinstance(outputs, dict) else None
    if isinstance(raw_tele, dict):
        for key, item in raw_tele.items():
            if not isinstance(item, dict) or 'layer_' not in key:
                continue
            val = item.get('max_attn_logit', item.get('max_logit'))
            if not isinstance(val, (int, float)) or isinstance(val, bool) or not math.isfinite(val):
                continue
            for part in key.split('/'):
                if part.startswith('layer_'):
                    try:
                        layer_idx = int(part[6:])
                        peaks[layer_idx] = max(peaks.get(layer_idx, float('-inf')), float(val))
                    except ValueError:
                        pass
    return peaks


def _unwrap_model(module):
    """Iteratively unwrap DDP/FSDP (.module) and torch.compile (._orig_mod) wrappers."""
    cur = module
    while True:
        if hasattr(cur, 'module'):
            cur = cur.module
        elif hasattr(cur, '_orig_mod'):
            cur = cur._orig_mod
        else:
            return cur


def _resolve_distributed_checkpoint(
    rank_output: Path,
    resume: str,
    *,
    distributed: bool,
    world: int,
    save_every: int,
    verify_fn,
    resolve_fn,
) -> Path | None:
    """Resolve checkpoint across ranks, rolling back to highest verified common step if unaligned."""
    if not distributed:
        return resolve_fn(rank_output, resume)
    if resume == 'never':
        return None
    if resume != 'auto':
        local_path = None
        local_step = None
        local_err = None
        try:
            local_path = resolve_fn(rank_output, resume)
            if local_path is not None:
                local_step = int(json.loads((local_path / 'trainer_state.json').read_text(encoding='utf-8'))['step'])
        except Exception as exc:
            local_err = f"{type(exc).__name__}: {exc}"
        gathered: list[Any] = [None] * world
        torch.distributed.all_gather_object(gathered, (local_step, local_err))
        if any(err is not None for _, err in gathered):
            raise ValueError(f"Distributed explicit resume failed: {[err for _, err in gathered if err is not None][0]}")
        steps_found = [step for step, _ in gathered]
        if len(set(steps_found)) != 1:
            raise ValueError(f"Unaligned multi-rank resume steps: {steps_found}")
        return local_path

    local_steps: dict[int, Path] = {}
    ckpt_root = rank_output / 'checkpoints'
    if ckpt_root.is_dir():
        for entry in sorted(ckpt_root.iterdir()):
            if not entry.is_dir() or not (entry / 'complete.json').exists():
                continue
            try:
                verify_fn(entry)
                st = json.loads((entry / 'trainer_state.json').read_text(encoding='utf-8'))
                local_steps[int(st['step'])] = entry
            except Exception:
                continue
    try:
        latest_path = resolve_fn(rank_output, 'auto')
        if latest_path is not None:
            st = json.loads((latest_path / 'trainer_state.json').read_text(encoding='utf-8'))
            local_steps.setdefault(int(st['step']), latest_path)
    except Exception:
        pass

    gathered_steps: list[Any] = [None] * world
    torch.distributed.all_gather_object(gathered_steps, sorted(local_steps.keys()))
    if all(not s for s in gathered_steps):
        return None
    common = set.intersection(*(set(s) for s in gathered_steps))
    if common:
        target_step = max(common)
        # Rewind any local checkpoints ahead of the common distributed step so re-execution can save cleanly.
        for s_val, entry in list(local_steps.items()):
            if s_val > target_step and entry.exists():
                shutil.rmtree(entry, ignore_errors=True)
        if max(local_steps.keys()) > target_step and ckpt_root.is_dir():
            latest_file = ckpt_root / 'latest.json'
            target_dir = local_steps[target_step]
            if (target_dir / 'complete.json').exists():
                from lmhub.runtime.checkpoint import _signature
                from lmhub.runtime.tracking import atomic_json
                atomic_json(latest_file, {
                    'checkpoint': target_dir.name,
                    'complete': _signature(target_dir / 'complete.json'),
                })
        return local_steps[target_step]
    # No common verified checkpoint across all ranks.
    if any(not s for s in gathered_steps) and all((max(s) <= save_every if s else True) for s in gathered_steps):
        for entry in local_steps.values():
            if entry.exists():
                shutil.rmtree(entry, ignore_errors=True)
        latest_file = ckpt_root / 'latest.json'
        if latest_file.exists():
            latest_file.unlink()
        return None
    raise ValueError(f"Unaligned multi-rank checkpoints share no common verified step: {gathered_steps}")


def _rewind_future_checkpoints(
    rank_output: Path,
    target_step: int,
    *,
    checkpoint_path: Path | None = None,
) -> None:
    """Remove checkpoints ahead of target_step and refresh latest.json so resume can overwrite cleanly."""
    ckpt_root = rank_output / 'checkpoints'
    if not ckpt_root.is_dir():
        return
    removed_any = False
    best_step = -1
    best_dir: Path | None = None
    for entry in sorted(ckpt_root.iterdir()):
        if not entry.is_dir():
            continue
        entry_step: int | None = None
        state_file = entry / 'trainer_state.json'
        if state_file.exists():
            try:
                entry_step = int(json.loads(state_file.read_text(encoding='utf-8'))['step'])
            except Exception:
                entry_step = None
        if entry_step is None and entry.name.startswith('step-'):
            try:
                entry_step = int(entry.name[5:])
            except ValueError:
                entry_step = None
        if entry_step is not None and entry_step > target_step:
            shutil.rmtree(entry, ignore_errors=True)
            removed_any = True
            continue
        if entry_step is not None and (entry / 'complete.json').exists() and entry_step > best_step:
            best_step = entry_step
            best_dir = entry
    latest_file = ckpt_root / 'latest.json'
    stale_latest = False
    if latest_file.exists():
        try:
            pointer = json.loads(latest_file.read_text(encoding='utf-8'))
            pointed = ckpt_root / str(pointer.get('checkpoint', ''))
            if not pointed.exists():
                stale_latest = True
        except Exception:
            stale_latest = True
    if removed_any or stale_latest:
        from lmhub.runtime.checkpoint import _signature
        from lmhub.runtime.tracking import atomic_json
        target_dir: Path | None = None
        if (checkpoint_path is not None
                and checkpoint_path.parent.resolve() == ckpt_root.resolve()
                and (checkpoint_path / 'complete.json').exists()):
            target_dir = checkpoint_path
        elif best_dir is not None:
            target_dir = best_dir
        if target_dir is not None:
            atomic_json(latest_file, {
                'checkpoint': target_dir.name,
                'complete': _signature(target_dir / 'complete.json'),
            })
        elif latest_file.exists():
            latest_file.unlink()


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
    from lmhub.optim.optimizers import (
        MuonH, SUPPORTED_OPTIMIZERS, WSMCheckpointMerger,
        _collect_qk_clip_bounds, _ensure_qk_clip_monitor, apply_qk_clip, build_optimizer,
    )
    from lmhub.optim.precision import precision_sim_context
    from lmhub.optim.telemetry import InternalHealthMonitor, SpikeForensicsTracker, accumulate_varlen_token_loss
    from lmhub.protocol.compute import LINEAR_MIXERS, OPTIMIZER_COST_KEYS, audit_model_cost
    from lmhub.protocol.fingerprint import method_source_fingerprint
    from lmhub.runtime.site import load_site_config, configure_environment
    from lmhub.runtime.checkpoint import (
        _save_tensor, _signature, load_checkpoint, load_weights_for_transfer,
        resolve_checkpoint, save_checkpoint, verify_checkpoint,
    )
    from lmhub.runtime.tracking import MetricsLogger, atomic_json, write_provenance, write_run_status
    from lmhub.data.eval import evaluate_bpb_and_cdf

    from lmhub.backends.speedups import AsyncBatchPrefetcher, apply_speedups, parse_speedup_mode

    optimizer_name = getattr(args, 'optimizer', 'adamw')
    decay_steps = getattr(args, 'decay_steps', None)
    min_lr_ratio = getattr(args, 'min_lr_ratio', None)
    z_loss_coef = float(getattr(args, 'z_loss_coef', 0.0))
    qk_clip_tau = float(getattr(args, 'qk_clip_tau', 0.0))
    telemetry_every = int(getattr(args, 'telemetry_every', 0))
    pack_mode = getattr(args, 'pack_mode', 'concat')
    eos_id = int(getattr(args, 'eos_id', 0))
    doc_mask_ratio = float(getattr(args, 'doc_mask_ratio', 0.0))
    wsm_merge_window = int(getattr(args, 'wsm_merge_window', 0))
    data_mix = getattr(args, 'data_mix', None)
    init_from = getattr(args, 'init_from', None)
    rope_base = getattr(args, 'rope_base', None)
    yarn_scale = getattr(args, 'yarn_scale', None)
    speedups_mode = getattr(args, 'speedups', 'none')
    speedup_spec = parse_speedup_mode(speedups_mode, formal=(args.mode == 'formal'))

    for field in ('steps', 'batch_size', 'grad_accum', 'eval_every', 'save_every'):
        if getattr(args, field) < 1:
            raise ValueError(field + ' must be positive')
    if args.warmup_steps < 0 or not math.isfinite(args.lr) or args.lr <= 0 or not math.isfinite(args.grad_clip) or args.grad_clip <= 0:
        raise ValueError('Invalid learning rate, warmup or gradient clipping')
    if not math.isfinite(args.weight_decay) or args.weight_decay < 0:
        raise ValueError('weight-decay must be finite and nonnegative')
    if args.max_wall_hours is not None and (not math.isfinite(args.max_wall_hours) or args.max_wall_hours <= 0):
        raise ValueError('max-wall-hours must be finite and positive')
    if optimizer_name not in SUPPORTED_OPTIMIZERS and optimizer_name not in OPTIMIZER_COST_KEYS:
        raise ValueError(f'Unknown optimizer: {optimizer_name!r}')
    if decay_steps is not None and decay_steps < 0:
        raise ValueError('decay-steps must be nonnegative')
    if min_lr_ratio is not None and (not math.isfinite(min_lr_ratio) or not 0.0 <= min_lr_ratio <= 1.0):
        raise ValueError('min-lr-ratio must lie in [0, 1]')
    if not math.isfinite(z_loss_coef) or z_loss_coef < 0:
        raise ValueError('z-loss-coef must be finite and nonnegative')
    if not math.isfinite(qk_clip_tau) or qk_clip_tau < 0:
        raise ValueError('qk-clip-tau must be finite and nonnegative')
    if telemetry_every < 0 or wsm_merge_window < 0:
        raise ValueError('telemetry-every and wsm-merge-window must be nonnegative')
    if not math.isfinite(doc_mask_ratio) or not 0.0 <= doc_mask_ratio <= 1.0:
        raise ValueError('doc-mask-ratio must lie in [0, 1]')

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
    if rope_base is not None:
        updates['rope_base'] = float(rope_base)
    if yarn_scale is not None:
        updates['yarn_scale'] = float(yarn_scale)
    if z_loss_coef > 0 and hasattr(config, 'lm_z_loss_coef'):
        updates['lm_z_loss_coef'] = z_loss_coef
    config = config.with_updates(**updates)
    from lmhub.experiments.export_data import _sanitize
    if _sanitize(config.to_dict()) != config.to_dict():
        raise ValueError('Model configuration contains nonportable identity or path metadata')
    config.validate()
    if not 0 <= eos_id < config.vocab_size:
        raise ValueError('eos-id must lie in [0, vocab_size)')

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
    if device.type == 'cpu' and backend != 'tpu_xla':
        torch.use_deterministic_algorithms(True)
    if backend == 'fsdp2' and device.type != 'cuda':
        raise ValueError('fsdp2 requires CUDA')
    distributed = backend in ('ddp', 'fsdp2') and world > 1
    if device.type == 'cuda':
        torch.cuda.set_device(local)
    if distributed:
        torch.distributed.init_process_group('nccl' if device.type == 'cuda' else 'gloo')

    tokens_per_step = args.batch_size * config.seq_len * args.grad_accum * world
    audit = audit_model_cost(config, optimizer_step_tokens=tokens_per_step)
    cost_key = OPTIMIZER_COST_KEYS.get(
        optimizer_name,
        'hyperball_hybrid' if optimizer_name == 'muonh' else optimizer_name,
    )
    per_step = audit['flops_per_token_by_optimizer'][cost_key] * tokens_per_step

    parent_sha256 = None
    if init_from is not None:
        init_path = Path(init_from)
        verify_checkpoint(init_path)
        parent_sha256 = _signature(init_path / 'complete.json')['sha256']

    protocol = {key: getattr(args, key) for key in ('steps', 'batch_size', 'grad_accum', 'seed', 'lr', 'lr_schedule', 'warmup_steps', 'weight_decay', 'grad_clip', 'bf16', 'dataset')}
    if optimizer_name != 'adamw':
        protocol['optimizer'] = optimizer_name
    if decay_steps is not None:
        protocol['decay_steps'] = decay_steps
    if min_lr_ratio is not None:
        protocol['min_lr_ratio'] = min_lr_ratio
    if z_loss_coef > 0:
        protocol['z_loss_coef'] = z_loss_coef
    if qk_clip_tau > 0:
        protocol['qk_clip_tau'] = qk_clip_tau
    if pack_mode != 'concat':
        protocol['pack_mode'] = pack_mode
        protocol['eos_id'] = eos_id
        protocol['doc_mask_ratio'] = doc_mask_ratio
    if data_mix is not None:
        protocol['data_mix'] = Path(data_mix).name
    if parent_sha256 is not None:
        protocol['parent_checkpoint_sha256'] = parent_sha256
    if speedups_mode != 'none':
        protocol['speedups'] = speedups_mode
    protocol.update(world_size=world, model_hash=config.fingerprint)
    protocol_hash = hashlib.sha256(json.dumps(protocol, sort_keys=True).encode()).hexdigest()
    compatibility = dict(model_hash=config.fingerprint, protocol_hash=protocol_hash, mode=args.mode)

    model = build_model(config).to(device)
    parity = None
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
    # Apply torch.compile/TF32 speedups AFTER FSDP2/DDP/XLA sharding so block-level FSDP hooks stay intact.
    model, speedup_report = apply_speedups(model, speedups_mode, device=device, formal=(args.mode == 'formal'))
    dist_wrapper = getattr(model, '_orig_mod', model)
    base = _unwrap_model(model)
    checkpoint_model = _CheckpointState(base, fsdp=backend == 'fsdp2')
    stream = TrainingStream(config, args, rank, world)
    prefetcher = AsyncBatchPrefetcher(stream, depth=2, pin_memory=speedup_spec['pin_memory'], device=device) if speedup_spec['prefetch_data'] else None
    # Each rank owns its RNG and data cursor, including sharded optimizer state.
    rank_output = output / f'rank-{rank}' if world > 1 else output
    checkpoint = _resolve_distributed_checkpoint(
        rank_output, args.resume, distributed=distributed, world=world,
        save_every=args.save_every, verify_fn=verify_checkpoint, resolve_fn=resolve_checkpoint,
    )
    if checkpoint is None and (rank_output / 'metrics.jsonl').exists():
        if args.resume == 'never':
            raise ValueError('Existing run requires resume or a new output directory')
        previous = json.loads((rank_output / 'provenance.json').read_text())
        if any(previous.get(key) != value for key, value in compatibility.items()):
            raise ValueError('Existing run compatibility mismatch')
    state = {'step': 0, 'cumulative_flops': 0., 'tokens': 0}
    transfer_info = None
    if checkpoint is None and init_from is not None:
        transfer_info = load_weights_for_transfer(init_from, checkpoint_model, map_location='cpu', target_config=config)
    opt_kwargs: dict[str, object] = {}
    if optimizer_name == 'muon_clip' and qk_clip_tau > 0:
        opt_kwargs['tau'] = qk_clip_tau
    elif optimizer_name == 'schedule_free':
        opt_kwargs['warmup_steps'] = args.warmup_steps
    elif optimizer_name == 'contra_soft_muon':
        opt_kwargs['total_steps'] = args.steps
    optimizer = build_optimizer(base, name=optimizer_name, lr=args.lr, weight_decay=args.weight_decay, **opt_kwargs)
    if backend == 'fsdp2':
        _validate_fsdp2_optimizer(optimizer)
    checkpoint_optimizer = _CheckpointState(base, optimizer, fsdp=backend == 'fsdp2')
    if checkpoint:
        state = load_checkpoint(checkpoint, checkpoint_model, checkpoint_optimizer, data_stream=stream, map_location='cpu', **compatibility)
        base.set_step(int(state['step']))
        _rewind_future_checkpoints(rank_output, int(state['step']), checkpoint_path=checkpoint)
        if tpu:
            if 'xla_rng_state' not in state:
                raise ValueError('Checkpoint lacks XLA RNG state')
            from lmhub.backends.tpu_kernels import restore_tpu_checkpoint_state
            restore_tpu_checkpoint_state(base, optimizer, tpu)
            tpu['xla_model'].set_rng_state(state['xla_rng_state'], device=device)
    elif init_from is not None and tpu:
        from lmhub.backends.tpu_kernels import restore_tpu_checkpoint_state
        restore_tpu_checkpoint_state(base, optimizer, tpu)
    if distributed:
        synced_steps: list[Any] = [None] * world
        torch.distributed.all_gather_object(synced_steps, int(state['step']))
        if len(set(synced_steps)) != 1:
            raise ValueError(f'Multi-rank resume step mismatch after load: {synced_steps}')
    wsm_checkpoints = list(state.get('wsm_checkpoints', ()))
    saved_forensics = state.pop('spike_forensics', None)
    saved_health_monitor = state.pop('health_monitor', None)
    logger = MetricsLogger(rank_output)
    logger.rewind_events(state['step'])
    public_config = config.to_dict()
    metadata = {**compatibility, 'config': public_config, 'protocol': protocol,
                'source_fingerprint': method_source_fingerprint(config), 'backend': backend,
                'world_size': world, 'parity': parity, 'cost_audit': audit,
                'tier': 'T0' if (args.dataset == 'synthetic' and data_mix is None) else 'unclassified'}
    if parent_sha256 is not None:
        metadata['parent_checkpoint_sha256'] = parent_sha256
    if transfer_info is not None:
        metadata['transfer'] = transfer_info
    if speedups_mode != 'none':
        metadata['speedups'] = speedup_report
    write_provenance(rank_output, metadata)
    validation = _validation_batches(config, args)
    monitor = InternalHealthMonitor() if telemetry_every > 0 else None
    if monitor is not None:
        if isinstance(saved_health_monitor, dict) and hasattr(monitor, 'load_state_dict'):
            monitor.load_state_dict(saved_health_monitor)
        else:
            monitor.record_initial_anchors(base)
        if getattr(monitor, '_init_role_norms', None) is None:
            monitor.record_initial_anchors(base)
    forensics = SpikeForensicsTracker() if telemetry_every > 0 else None
    if forensics is not None and isinstance(saved_forensics, dict):
        forensics.load_state_dict(saved_forensics)
    qk_clip_bounds = _ensure_qk_clip_monitor(base) if (qk_clip_tau > 0 and optimizer_name != 'muon_clip') else None
    sim_ctx = (lambda: precision_sim_context(base, config.precision_sim, stochastic_rounding=config.stochastic_rounding)) if getattr(config, 'precision_sim', 'fp32') != 'fp32' else nullcontext
    started = time.monotonic()
    write_run_status(rank_output, {'status': 'running', 'step': state['step']})

    def _opt_eval_ctx():
        if hasattr(optimizer, 'eval_mode'):
            return optimizer.eval_mode()
        return nullcontext()

    def checkpoint_now():
        ctx = _opt_eval_ctx()
        used_fallback = not hasattr(optimizer, 'eval_mode')
        with ctx:
            if used_fallback and hasattr(optimizer, 'eval'):
                optimizer.eval()
            try:
                if wsm_merge_window > 0:
                    name = f"step-{state['step']}"
                    if not wsm_checkpoints or wsm_checkpoints[-1] != name:
                        wsm_checkpoints.append(name)
                    del wsm_checkpoints[:-wsm_merge_window]
                    state['wsm_checkpoints'] = list(wsm_checkpoints)
                if tpu:
                    tpu['xla_model'].mark_step()
                    state['xla_rng_state'] = int(tpu['xla_model'].get_rng_state(device=device))
                ckpt_state = {**state, 'config': public_config}
                if monitor is not None and hasattr(monitor, 'state_dict'):
                    ckpt_state['health_monitor'] = _json_safe(monitor.state_dict())
                if forensics is not None:
                    ckpt_state['spike_forensics'] = _json_safe(forensics.state_dict())
                save_checkpoint(rank_output / 'checkpoints' / f"step-{state['step']}", checkpoint_model, checkpoint_optimizer,
                                ckpt_state, data_stream=stream, **compatibility)
            finally:
                if used_fallback and hasattr(optimizer, 'train'):
                    optimizer.train()

    def _step_output_z_loss(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        logits_f = logits.float()
        per_tok = logits_f.logsumexp(-1).square()
        if pack_mode == 'varlen':
            valid_mask = targets.ne(-100)
            return (per_tok * valid_mask).sum() / valid_mask.sum().clamp_min(1)
        return per_tok.mean()

    try:
        for step in range(state['step'] + 1, args.steps + 1):
            model.train()
            if hasattr(optimizer, 'train'):
                optimizer.train()
            base.set_step(step)
            optimizer.zero_grad(set_to_none=True)
            lr = learning_rate(step, args.steps, args.lr, args.warmup_steps, args.lr_schedule,
                               decay_steps=decay_steps, min_lr_ratio=min_lr_ratio)
            for group in optimizer.param_groups:
                group['lr'] = lr
            collect_tele = monitor is not None and step % telemetry_every == 0
            loss_value = ce_value = aux_value = 0.
            last_outputs = None
            last_targets = None
            step_max_logits: dict[int, float] = {}
            if qk_clip_bounds is not None:
                qk_clip_bounds.clear()

            non_blocking = device.type == 'cuda' and speedup_spec['pin_memory']
            if pack_mode == 'varlen':
                microbatches = (prefetcher.prefetch_step(args.grad_accum) if prefetcher is not None
                                else [stream.batch() for _ in range(args.grad_accum)])
                valid_counts = [int(mb[1].ne(-100).sum().item()) for mb in microbatches]
                local_valid = sum(valid_counts)
                if distributed:
                    v_tensor = torch.tensor([local_valid], dtype=torch.float64, device=device)
                    torch.distributed.all_reduce(v_tensor)
                    global_valid = float(v_tensor.item())
                    if global_valid <= 0:
                        raise ValueError('At least one valid token is required')
                    loss_denom = global_valid / world
                else:
                    if local_valid <= 0:
                        raise ValueError('At least one valid token is required')
                    global_valid = float(local_valid)
                    loss_denom = float(local_valid)
                micro_losses, micro_ces, micro_auxs = [], [], []
                for micro, ((x, y, cu_seqlens), valid_cnt) in enumerate(zip(microbatches, valid_counts)):
                    if tpu:
                        from lmhub.backends.tpu_kernels import prepare_tpu_varlen_batch
                        x, y, cu_seqlens, _ = prepare_tpu_varlen_batch(x, y, cu_seqlens, tpu, pad_token_id=eos_id)
                    else:
                        x = x.to(device, non_blocking=non_blocking)
                        y = y.to(device, non_blocking=non_blocking)
                        cu_seqlens = cu_seqlens.to(device, non_blocking=non_blocking)
                    sync = dist_wrapper.no_sync() if distributed and backend == 'ddp' and micro + 1 < args.grad_accum else nullcontext()
                    if backend == 'fsdp2':
                        dist_wrapper.set_requires_gradient_sync(micro + 1 == args.grad_accum)
                    with sync:
                        with sim_ctx(), torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=args.bf16):
                            outputs = model(x, y, cu_seqlens=cu_seqlens, collect_telemetry=collect_tele)
                            raw_loss = outputs['loss']
                            if z_loss_coef > 0 and not hasattr(config, 'lm_z_loss_coef'):
                                raw_loss = raw_loss + z_loss_coef * _step_output_z_loss(outputs['logits'], y)
                            scaled_loss = raw_loss * (valid_cnt / loss_denom)
                        if not torch.isfinite(scaled_loss):
                            raise FloatingPointError('Non-finite training loss')
                        scaled_loss.backward()
                    last_outputs = outputs
                    last_targets = y
                    micro_losses.append(raw_loss.detach())
                    micro_ces.append(outputs['ce_loss'].detach())
                    micro_auxs.append(outputs['aux_loss'].detach())
                    if qk_clip_tau > 0 and optimizer_name != 'muon_clip':
                        for k, v in _extract_max_logits_by_layer(base, outputs).items():
                            step_max_logits[k] = max(step_max_logits.get(k, float('-inf')), v)
                if distributed:
                    w_loss = sum(float(l) * c for l, c in zip(micro_losses, valid_counts) if c > 0)
                    w_ce = sum(float(l) * c for l, c in zip(micro_ces, valid_counts) if c > 0)
                    w_aux = sum(float(l) * c for l, c in zip(micro_auxs, valid_counts) if c > 0)
                    sums = torch.tensor([w_loss, w_ce, w_aux], dtype=torch.float64, device=device)
                    torch.distributed.all_reduce(sums)
                    loss_value, ce_value, aux_value = (val / global_valid for val in sums.tolist())
                else:
                    loss_value = float(accumulate_varlen_token_loss(micro_losses, valid_counts))
                    ce_value = float(accumulate_varlen_token_loss(micro_ces, valid_counts))
                    aux_value = float(accumulate_varlen_token_loss(micro_auxs, valid_counts))
            else:
                microbatches = (prefetcher.prefetch_step(args.grad_accum) if prefetcher is not None
                                else [stream.batch() for _ in range(args.grad_accum)])
                for micro, (x, y) in enumerate(microbatches):
                    if tpu:
                        x, y = shard_tensor(x, tpu, is_batch=True), shard_tensor(y, tpu, is_batch=True)
                    else:
                        x = x.to(device, non_blocking=non_blocking)
                        y = y.to(device, non_blocking=non_blocking)
                    sync = dist_wrapper.no_sync() if distributed and backend == 'ddp' and micro + 1 < args.grad_accum else nullcontext()
                    if backend == 'fsdp2':
                        dist_wrapper.set_requires_gradient_sync(micro + 1 == args.grad_accum)
                    with sync:
                        with sim_ctx(), torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=args.bf16):
                            outputs = model(x, y, collect_telemetry=collect_tele)
                            raw_loss = outputs['loss']
                            if z_loss_coef > 0 and not hasattr(config, 'lm_z_loss_coef'):
                                raw_loss = raw_loss + z_loss_coef * _step_output_z_loss(outputs['logits'], y)
                            loss = raw_loss / args.grad_accum
                        if not torch.isfinite(loss):
                            raise FloatingPointError('Non-finite training loss')
                        loss.backward()
                    last_outputs = outputs
                    last_targets = y
                    loss_value += float(loss.detach())
                    ce_value += float(outputs["ce_loss"].detach()) / args.grad_accum
                    aux_value += float(outputs["aux_loss"].detach()) / args.grad_accum
                    if qk_clip_tau > 0 and optimizer_name != 'muon_clip':
                        for k, v in _extract_max_logits_by_layer(base, outputs).items():
                            step_max_logits[k] = max(step_max_logits.get(k, float('-inf')), v)

            if monitor is not None and collect_tele:
                monitor.snapshot_weights(base)
            opt_children = getattr(optimizer, 'optimizers', [optimizer])
            if any(isinstance(c, MuonH) for c in opt_children):
                grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), float('inf'), error_if_nonfinite=True)
                non_hb = [
                    p for c in opt_children
                    for p in (c.non_hyperball_parameters() if isinstance(c, MuonH)
                              else [param for g in c.param_groups for param in g['params']])
                    if p.grad is not None
                ]
                if non_hb:
                    torch.nn.utils.clip_grad_norm_(non_hb, args.grad_clip, error_if_nonfinite=True)
            else:
                grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip, error_if_nonfinite=True)
            grad_norm_val = float(grad_norm.full_tensor() if hasattr(grad_norm, 'full_tensor') else grad_norm)
            tele_outputs = None
            if collect_tele and last_outputs is not None:
                tele_outputs = dict(last_outputs)
                if last_targets is not None and 'logits' in tele_outputs and isinstance(tele_outputs['logits'], torch.Tensor):
                    valid_nll = last_targets.ne(-100)
                    if bool(valid_nll.any()):
                        logits_f = tele_outputs['logits'].detach().float()
                        per_tok_nll = torch.nn.functional.cross_entropy(
                            logits_f.reshape(-1, logits_f.shape[-1]),
                            last_targets.reshape(-1),
                            reduction='none',
                            ignore_index=-100,
                        ).reshape_as(last_targets)
                        tele_outputs['nll'] = per_tok_nll[valid_nll]
            forensics_report = None
            if forensics is not None:
                forensics_report = forensics.observe_step(
                    base, step, loss_value,
                    outputs=tele_outputs if collect_tele else None,
                    lr=lr, max_lr=args.lr,
                )
            if tpu:
                from lmhub.backends.tpu_xla import optimizer_step
                optimizer_step(optimizer, tpu)
            else:
                optimizer.step()
            base.update_moe_biases()
            if qk_clip_tau > 0 and optimizer_name != 'muon_clip':
                if qk_clip_bounds is not None:
                    for layer_idx, bound in _collect_qk_clip_bounds(qk_clip_bounds).items():
                        step_max_logits.setdefault(layer_idx, bound)
                    qk_clip_bounds.clear()
                apply_qk_clip(base, step_max_logits, tau=qk_clip_tau)
            state.update(step=step, cumulative_flops=state['cumulative_flops'] + per_step,
                         tokens=state['tokens'] + tokens_per_step)
            event = {'step': step, 'train_loss': loss_value, 'ce_loss': ce_value, 'aux_loss': aux_value, 'lr': lr, 'grad_norm': grad_norm_val,
                     'cumulative_flops': state['cumulative_flops']}
            if monitor is not None and collect_tele and tele_outputs is not None:
                tele_dict = monitor.collect_step(base, tele_outputs, step)
                if forensics_report is not None:
                    tele_dict['spike_forensics'] = forensics_report
                event['telemetry'] = _json_safe(tele_dict)
            if step % args.eval_every == 0 or step == args.steps:
                eval_ctx = _opt_eval_ctx()
                used_fallback = not hasattr(optimizer, 'eval_mode')
                with eval_ctx:
                    if used_fallback and hasattr(optimizer, 'eval'):
                        optimizer.eval()
                    try:
                        with sim_ctx():
                            metrics = evaluate_bpb_and_cdf(model, validation)
                    finally:
                        if used_fallback and hasattr(optimizer, 'train'):
                            optimizer.train()
                if distributed:
                    # Every rank evaluates the same fixed corpus. Average NLL/counts
                    # across ranks instead of summing world_size copies.
                    totals = torch.tensor([metrics['val_loss'] * metrics['num_tokens'],
                                           metrics['num_tokens'], metrics['num_bytes']],
                                          dtype=torch.float64, device=device)
                    torch.distributed.all_reduce(totals)
                    nll, count, byte_count = (val / world for val in totals.tolist())
                    metrics.update(val_loss=nll / count, val_bpb=nll / (byte_count * math.log(2)),
                                   num_tokens=int(round(count)), num_bytes=byte_count)
                event['validation'] = metrics
            logger.log(event)
            atomic_json(rank_output / 'budget.json', {**state, 'audited_flops_per_step': per_step, 'optimizer': optimizer_name})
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

        wsm_summary = None
        if wsm_merge_window > 0 and wsm_checkpoints:
            merger = WSMCheckpointMerger()
            for ckpt_name in wsm_checkpoints[-wsm_merge_window:]:
                ckpt_dir = rank_output / 'checkpoints' / ckpt_name
                verify_checkpoint(ckpt_dir)
                merger.update(torch.load(ckpt_dir / 'model.pt', map_location='cpu', weights_only=True))
            _save_tensor(rank_output / 'wsm_merged.pt', merger.merge())
            wsm_summary = {
                'window': wsm_merge_window,
                'num_checkpoints': merger.num_checkpoints,
                'checkpoints': wsm_checkpoints[-wsm_merge_window:],
                'artifact': 'wsm_merged.pt',
            }

        atomic_json(rank_output / 'bpb_final.json', json.loads((rank_output / 'metrics.jsonl').read_text().splitlines()[-1])['validation'])
        final_status = {'status': 'complete', **state}
        if parent_sha256 is not None:
            final_status['parent_checkpoint_sha256'] = parent_sha256
        if wsm_summary is not None:
            final_status['wsm_merged'] = wsm_summary
        write_run_status(rank_output, final_status)
        return final_status
    except Exception as exc:
        is_nonfinite = isinstance(exc, FloatingPointError) or (
            isinstance(exc, RuntimeError) and 'non-finite' in str(exc).lower()
        )
        write_run_status(
            rank_output,
            {'status': 'failed', 'step': state['step'], 'error_type': type(exc).__name__, 'nonfinite': is_nonfinite},
        )
        raise
    finally:
        if backend in ('ddp', 'fsdp2') and torch.distributed.is_initialized():
            torch.distributed.destroy_process_group()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    add_train_arguments(parser)
    try:
        result = train(parser.parse_args(argv))
    except FloatingPointError as exc:
        print(f'FloatingPointError: {exc}', file=sys.stderr)
        return 4
    print(json.dumps(result, allow_nan=False))
    return result.get('exit_code', 0)


if __name__ == '__main__':
    raise SystemExit(main())
