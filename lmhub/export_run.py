"""Immutable portable evidence records and cross-artifact verification."""
from __future__ import annotations

import json
import math
import re
from pathlib import Path

from .audit_run import AUDIT_SCHEMAS, audit_run, digest, normalize_audit_record, read_json, stable_cost


def sealed(payload):
    return {**payload, 'record_fingerprint': digest(payload)}


def write_record(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    encoded = json.dumps(sealed(payload), indent=2, sort_keys=True, allow_nan=False) + '\n'
    with path.open('x', encoding='utf-8') as stream:
        stream.write(encoded)


def record(run_dir, *, run_id, title, method_id, audit_path, out_dir='results/runs', tier=None):
    """Freeze a verified run; T0 explicitly permits diagnostic/incomplete evidence."""
    if not re.fullmatch(r'[a-z0-9][a-z0-9_-]{0,95}', run_id):
        raise ValueError('Invalid run identifier')
    root = Path(run_dir)
    report = audit_run(root)
    supplied = read_json(audit_path)
    if normalize_audit_record(report) != normalize_audit_record(supplied):
        raise ValueError('Audit does not match current artifacts')
    provenance = read_json(root / 'provenance.json')
    status = read_json(root / 'run_status.json')
    if tier != 'T0' and (not report['passed'] or status['status'] != 'complete' or provenance['mode'] != 'formal'):
        raise ValueError('Only explicit T0 records may contain diagnostic or incomplete runs')
    payload = dict(schema='lmhub-run-ledger-v1', id=run_id, title=title, method_id=method_id,
                   tier=tier or provenance['tier'], status=status['status'], mode=provenance['mode'],
                   config=provenance['config'], config_fingerprint=provenance['model_hash'],
                   protocol=provenance['protocol'], protocol_kind='trainer', protocol_fingerprint=provenance['protocol_hash'],
                   source_fingerprint=provenance['source_fingerprint'], audit=report,
                   cost_proof=stable_cost(provenance['cost_audit']))
    for name, filename in (('budget', 'budget.json'), ('metrics', 'bpb_final.json')):
        if (root / filename).exists():
            payload[name] = read_json(root / filename)
    snapshot_files = ('provenance.json', 'run_status.json', 'budget.json', 'bpb_final.json')
    if all((root / name).exists() for name in snapshot_files) and (root / 'metrics.jsonl').exists():
        def _reject(value):
            raise ValueError('Non-finite JSON number')
        payload['artifact_snapshot'] = [read_json(root / name) for name in snapshot_files] + [
            [json.loads(line, parse_constant=_reject) for line in (root / 'metrics.jsonl').read_text(encoding='utf-8').splitlines() if line.strip()]
        ]
    _portable(payload)
    write_record(Path(out_dir) / (run_id + '.json'), payload)
    return sealed(payload)


def _portable(value):
    from lmhub.checks.public import scan_text
    encoded = json.dumps(value, allow_nan=False)
    findings = scan_text(encoded)
    if findings:
        raise ValueError('Non-public content')
    # Identity fields are never part of public evidence contracts.
    def walk(item):
        if isinstance(item, dict):
            if set(item) & {'hostname', 'username', 'host', 'machine', 'cwd', 'absolute_path'}:
                raise ValueError('Private identity field')
            for child in item.values():
                walk(child)
        elif isinstance(item, list):
            for child in item:
                walk(child)
    walk(value)


_ERROR_CODE_BY_MESSAGE = {
    'Record changed': 'record_changed',
    'Unknown or incomplete schema': 'schema_invalid',
    'Empty methods': 'schema_invalid',
    'Config mismatch': 'config_mismatch',
    'Cost proof mismatch': 'cost_proof_mismatch',
    'Anchor mismatch': 'cost_proof_mismatch',
    'Source mismatch': 'source_mismatch',
    'Protocol mismatch': 'protocol_mismatch',
    'Benchmark mismatch': 'benchmark_mismatch',
    'Metric mismatch': 'benchmark_mismatch',
    'Unsafe reference': 'audit_mismatch',
    'Audit link mismatch': 'audit_mismatch',
    'Incomplete audit requires diagnostic disclosure': 'audit_mismatch',
    'Embedded audit mismatch': 'audit_mismatch',
    'Audit decision mismatch': 'audit_mismatch',
    'Diagnostic admission mismatch': 'audit_mismatch',
    'Snapshot mismatch': 'audit_mismatch',
    'Snapshot provenance mismatch': 'audit_mismatch',
    'Snapshot outcome mismatch': 'audit_mismatch',
    'Run totals mismatch': 'audit_mismatch',
    'Arena fingerprint mismatch': 'arena_mismatch',
    'Arena disclosure mismatch': 'arena_mismatch',
    'Scaling protocol mismatch': 'scaling_mismatch',
    'Invalid throughput assumption': 'scaling_mismatch',
    'Scaling budget mismatch': 'scaling_mismatch',
    'Throughput ordering mismatch': 'scaling_mismatch',
    'Cell budget mismatch': 'scaling_mismatch',
    'Scaling cells mismatch': 'scaling_mismatch',
    'Scaling contract mismatch': 'scaling_mismatch',
}

_COST_PROOF_INVARIANT_KEYS = (
    'config_fingerprint', 'seq_len', 'batch_size', 'optimizer_step_tokens',
    'params_total', 'params_active', 'params_dense_equiv', 'weight_bytes',
    'kv_or_state_bytes_per_token', 'fixed_state_bytes', 'plugin_stages',
    'matrix_flops', 'optimizer', 'optimizer_flops', 'optimizer_flops_by_name',
    'zero_real_weight_allocation',
)


def _is_finite_real(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _cost_proof_matches(proof: dict, actual: dict) -> bool:
    """Compare portable architectural and FLOPs invariants across PyTorch releases."""
    if not isinstance(proof, dict) or not isinstance(actual, dict):
        return False
    if proof.get('zero_real_weight_allocation') is not True:
        return False
    if any(k not in proof or k not in actual or proof[k] != actual[k] for k in _COST_PROOF_INVARIANT_KEYS):
        return False
    for phase in ('forward', 'backward'):
        p_sub, a_sub = proof.get(phase), actual.get(phase)
        if not isinstance(p_sub, dict) or not isinstance(a_sub, dict):
            return False
        if p_sub.get('matrix_flops') != a_sub.get('matrix_flops'):
            return False
    if proof.get('unknown_ops') != {} or actual.get('unknown_ops') != {}:
        return False
    for candidate in (proof, actual):
        act_bytes = candidate.get('activation_bytes')
        if not isinstance(act_bytes, int) or isinstance(act_bytes, bool) or act_bytes <= 0:
            return False
    for metric in ('theory_flops', 'forward_flops', 'backward_flops', 'flops_per_token'):
        pv, av = proof.get(metric), actual.get(metric)
        if not (_is_finite_real(pv) and _is_finite_real(av) and math.isclose(pv, av, rel_tol=2e-2, abs_tol=0.0)):
            return False
    p_by_opt, a_by_opt = proof.get('flops_per_token_by_optimizer'), actual.get('flops_per_token_by_optimizer')
    if not isinstance(p_by_opt, dict) or not isinstance(a_by_opt, dict) or set(p_by_opt) != set(a_by_opt):
        return False
    return all(
        _is_finite_real(pv) and _is_finite_real(a_by_opt[name])
        and math.isclose(pv, a_by_opt[name], rel_tol=2e-2, abs_tol=0.0)
        for name, pv in p_by_opt.items()
    )


def _verify_method_entry_worker(task: tuple[dict, int, int, int, bool]):
    """Compute cost proof first, then source fingerprint, in an isolated worker."""
    import os
    import torch
    from lmhub.models.config import LMConfig
    from lmhub.protocol.compute import audit_model_cost
    from lmhub.protocol.fingerprint import method_source_fingerprint

    torch.set_num_threads(1)
    cfg_dict, p_seq, p_batch, p_opt, need_source = task
    cfg = LMConfig.from_dict(cfg_dict)
    actual = stable_cost(
        audit_model_cost(cfg, seq_len=p_seq, batch_size=p_batch, optimizer_step_tokens=p_opt)
    )
    src = method_source_fingerprint(cfg) if need_source else None
    return (
        (cfg.fingerprint, p_seq, p_batch, p_opt),
        actual,
        (cfg.fingerprint, min(cfg.seq_len, 2)),
        src,
    )


def check(root='.'):
    """Validate every public ledger, including seals, live source and cost proofs."""
    import hashlib
    import multiprocessing
    import os
    from concurrent.futures import ProcessPoolExecutor
    from lmhub.models.config import LMConfig
    from lmhub.protocol.compute import OPTIMIZER_COST_KEYS, audit_model_cost
    from lmhub.protocol.fingerprint import method_source_fingerprint
    from lmhub.protocol.spec import Protocol
    root = Path(root)
    errors, checked, error_codes = [], [], {}
    shared_json, source_fingerprints, cost_audits = {}, {}, {}
    shared_paths = {root / 'website/src/data/benchmark_data.json', root / 'results/methods/index.json'}

    def read_shared(path):
        if path not in shared_json:
            shared_json[path] = read_json(path)
        return shared_json[path]

    paths = sorted({path for pattern in ('results/runs/*.json', 'results/methods/*.json',
        'results/arena/*.json', 'evidence/audits/*.json', 'evidence/costs/*.json', 'configs/scaling/t3.json')
        for path in root.glob(pattern)})
    required = ('results/runs', 'results/methods', 'results/arena', 'evidence/audits', 'evidence/costs')
    if not (root / 'configs/scaling/t3.json').is_file() or any(not list((root / directory).glob('*.json')) for directory in required):
        errors.append('missing_public_artifacts')
    for path in paths:
        label = path.relative_to(root).as_posix()
        try:
            # Keep the cached index sealed for subsequent cross-artifact lookups.
            item = dict(read_shared(path)) if path in shared_paths else read_json(path)
            _portable(item)
            seal = item.pop('record_fingerprint')
            if seal != digest(item):
                raise ValueError('Record changed')
            required_fields = {
                'lmhub-run-ledger-v1': ('id', 'tier', 'status', 'config', 'cost_proof'),
                'lmhub-method-index-v1': ('methods',),
                'lmhub-arena-card-v1': ('id', 'modelHash', 'protocolHash', 'humanInvolvement', 'artifacts'),
                'lmhub-arena-card-v2': ('id', 'modelHash', 'protocolHash', 'humanInvolvement', 'artifacts'),
                'lmhub-benchmark-audit-v1': ('id', 'passed', 'checks', 'config', 'metrics'),
                'lmhub-run-audit-v1': ('passed', 'errors', 'checks', 'config_fingerprint', 'artifact_fingerprint'),
                'lmhub-audit-v1': ('config', 'config_fingerprint', 'protocol', 'protocol_fingerprint'),
                'lmhub-cost-proof-v1': ('config', 'cost_proof', 'anchor_flops_per_token'),
                'lmhub-t3-scaling-v1': ('cells', 'training_flops', 'throughput_assumptions'),
            }
            schema_name = item.get('schema')
            if schema_name == 'lmhub-audit-v1' and ('checks' in item or 'artifact_fingerprint' in item):
                req_keys = required_fields['lmhub-run-audit-v1']
            elif schema_name in required_fields:
                req_keys = required_fields[schema_name]
            else:
                raise ValueError('Unknown or incomplete schema')
            if schema_name == 'lmhub-audit-v1' and 'checks' not in item and 'cost_audit' not in item and 'cost_proof' not in item:
                raise ValueError('Unknown or incomplete schema')
            if any(k not in item for k in req_keys):
                raise ValueError('Unknown or incomplete schema')
            entries = item.get('methods', [item])
            if not entries:
                raise ValueError('Empty methods')
            if len(entries) >= 8:
                pending = {}
                for entry in entries:
                    if 'config' not in entry:
                        continue
                    cfg_obj = LMConfig.from_dict(entry['config'])
                    if cfg_obj.fingerprint != entry.get('config_fingerprint'):
                        continue
                    proof = entry['cost_audit'] if schema_name == 'lmhub-audit-v1' and 'cost_proof' not in entry else entry.get('cost_proof')
                    if not isinstance(proof, dict):
                        continue
                    p_seq, p_batch, p_opt = proof.get('seq_len'), proof.get('batch_size'), proof.get('optimizer_step_tokens')
                    if any(type(v) is not int or v < 1 for v in (p_seq, p_batch, p_opt)):
                        continue
                    cost_key = (cfg_obj.fingerprint, p_seq, p_batch, p_opt)
                    source_key = (cfg_obj.fingerprint, min(cfg_obj.seq_len, 2))
                    need_source = ('source_fingerprint' in entry) and (source_key not in source_fingerprints)
                    if (cost_key not in cost_audits or need_source) and cost_key not in pending:
                        pending[cost_key] = (entry['config'], p_seq, p_batch, p_opt, 'source_fingerprint' in entry)
                n_workers = min(8, os.cpu_count() or 1, len(pending))
                if len(pending) >= 8 and n_workers > 1:
                    with ProcessPoolExecutor(
                        max_workers=n_workers,
                        mp_context=multiprocessing.get_context('spawn'),
                    ) as pool:
                        for c_key, actual, s_key, src in pool.map(_verify_method_entry_worker, pending.values()):
                            cost_audits.setdefault(c_key, actual)
                            if src is not None:
                                source_fingerprints.setdefault(s_key, src)
            for entry in entries:
                if 'config' in entry:
                    config = LMConfig.from_dict(entry['config'])
                    if config.fingerprint != entry['config_fingerprint']:
                        raise ValueError('Config mismatch')
                    proof = entry['cost_audit'] if schema_name == 'lmhub-audit-v1' and 'cost_proof' not in entry else entry['cost_proof']
                    if not isinstance(proof, dict):
                        raise ValueError('Cost proof mismatch')
                    p_seq = proof['seq_len']
                    p_batch = proof['batch_size']
                    p_opt = proof['optimizer_step_tokens']
                    if any(type(v) is not int or v < 1 for v in (p_seq, p_batch, p_opt)):
                        raise ValueError('Cost proof mismatch')
                    cost_key = (config.fingerprint, p_seq, p_batch, p_opt)
                    if cost_key not in cost_audits:
                        cost_audits[cost_key] = stable_cost(
                            audit_model_cost(config, seq_len=p_seq, batch_size=p_batch, optimizer_step_tokens=p_opt)
                        )
                    actual = cost_audits[cost_key]
                    if not _cost_proof_matches(proof, actual):
                        raise ValueError('Cost proof mismatch')
                    # Trace costs first so lazy model imports cannot enter the source trace.
                    if 'source_fingerprint' in entry:
                        source_key = (config.fingerprint, min(config.seq_len, 2))
                        if source_key not in source_fingerprints:
                            source_fingerprints[source_key] = method_source_fingerprint(config)
                        if entry['source_fingerprint'] != source_fingerprints[source_key]:
                            raise ValueError('Source mismatch')
                    elif schema_name != 'lmhub-audit-v1':
                        raise ValueError('Source mismatch')
                if isinstance(entry.get('protocol'), dict):
                    protocol_hash = (hashlib.sha256(json.dumps(entry['protocol'], sort_keys=True).encode()).hexdigest()
                        if entry.get('protocol_kind') == 'trainer' else Protocol(**entry['protocol']).fingerprint)
                    if protocol_hash != entry['protocol_fingerprint']:
                        raise ValueError('Protocol mismatch')
                if entry.get('benchmark_section'):
                    benchmark = read_shared(root / 'website/src/data/benchmark_data.json')
                    row = next(row for row in benchmark[entry['benchmark_section']]['results'] if row['preset'] == entry['method_id'])
                    if entry['benchmark_row_fingerprint'] != digest(row):
                        raise ValueError('Benchmark mismatch')
                    if any(row[key] != value for key, value in entry['metrics'].items()):
                        raise ValueError('Metric mismatch')
            if 'audit_artifact' in item:
                reference = Path(item['audit_artifact'])
                if reference.is_absolute() or '..' in reference.parts:
                    raise ValueError('Unsafe reference')
                audit = read_json(root / reference)
                audit.pop('record_fingerprint')
                if digest(audit) != item['audit_fingerprint'] or any(audit[k] != item[k] for k in ('config_fingerprint', 'protocol_fingerprint', 'source_fingerprint', 'cost_proof', 'metrics')):
                    raise ValueError('Audit link mismatch')
            if 'audit' in item:
                audit = item['audit']
                if 'artifact_fingerprint' not in audit:
                    if item['tier'] != 'T0' or audit['passed'] or not audit['errors']:
                        raise ValueError('Incomplete audit requires diagnostic disclosure')
                else:
                    if any(audit[key] != item[key] for key in ('config_fingerprint', 'protocol_fingerprint', 'source_fingerprint')) or audit['cost_proof_fingerprint'] != digest(item['cost_proof']):
                        raise ValueError('Embedded audit mismatch')
                    if audit['passed'] != (not audit['errors']) or audit['passed'] != all(audit['checks'].values()):
                        raise ValueError('Audit decision mismatch')
                    if item['tier'] != 'T0' and (not audit['passed'] or item['status'] != 'complete' or item['mode'] != 'formal'):
                        raise ValueError('Diagnostic admission mismatch')
                    snapshot = item['artifact_snapshot']
                    if digest(snapshot) != audit['artifact_fingerprint']:
                        raise ValueError('Snapshot mismatch')
                    provenance, status, budget, metrics, events = snapshot
                    if provenance['config'] != item['config'] or provenance['protocol'] != item['protocol'] or provenance['source_fingerprint'] != item['source_fingerprint'] or stable_cost(provenance['cost_audit']) != item['cost_proof']:
                        raise ValueError('Snapshot provenance mismatch')
                    if status['status'] != item['status'] or provenance['mode'] != item['mode'] or budget != item['budget'] or metrics != item['metrics']:
                        raise ValueError('Snapshot outcome mismatch')
                    if audit['passed']:
                        opt_name = budget.get('optimizer', 'adamw')
                        if 'optimizer' not in budget or not isinstance(opt_name, str) or opt_name not in OPTIMIZER_COST_KEYS:
                            raise ValueError('Run totals mismatch')
                        opt_cost_key = OPTIMIZER_COST_KEYS[opt_name]
                        expected_tokens = budget['step'] * item['cost_proof']['optimizer_step_tokens']
                        expected_flops = expected_tokens * item['cost_proof']['flops_per_token_by_optimizer'][opt_cost_key]
                        if budget['tokens'] != expected_tokens or abs(budget['cumulative_flops']/expected_flops-1) > .02 or metrics != events[-1]['validation']:
                            raise ValueError('Run totals mismatch')
            if item['schema'] in (*AUDIT_SCHEMAS, 'lmhub-benchmark-audit-v1') and 'checks' in item:
                if not isinstance(item['passed'], bool) or item['passed'] != all(item['checks'].values()) or not item['checks'] or ('errors' in item and item['passed'] != (not item['errors'])):
                    raise ValueError('Audit decision mismatch')
            if item['schema'] == 'lmhub-cost-proof-v1' and item['anchor_flops_per_token'] != item['cost_proof']['flops_per_token']:
                raise ValueError('Anchor mismatch')
            if item['schema'] in ('lmhub-arena-card-v1', 'lmhub-arena-card-v2'):
                import math as _math
                method = next(m for m in read_shared(root / 'results/methods/index.json')['methods'] if m['id'] == item['methodId'])
                if item['modelHash'] != method['config_fingerprint'] or item['protocolHash'] != method['protocol_fingerprint']:
                    raise ValueError('Arena fingerprint mismatch')
                if item['schema'] == 'lmhub-arena-card-v1':
                    expected_metrics = {'flops_per_token': method['cost_proof']['flops_per_token'], 'params_total': method['cost_proof']['params_total'], 'dev_bpb': None}
                    if item['verification'] != 'cost-only' or item['verificationMetrics'] != expected_metrics or item['runIds'] or item['candidatesTrained'] != 0 or item['formalAttempts'] != 0 or item['humanInvolvement'] not in ('L0', 'L1', 'L2', 'L3'):
                        raise ValueError('Arena disclosure mismatch')
                else:
                    vm = item['verificationMetrics']
                    if (item['verification'] != 't0-measured'
                            or vm.get('flops_per_token') != method['cost_proof']['flops_per_token']
                            or vm.get('params_total') != method['cost_proof']['params_total']
                            or not isinstance(vm.get('dev_bpb'), (int, float)) or not _math.isfinite(vm['dev_bpb'])
                            or not item.get('runIds')
                            or item.get('candidatesTrained', 0) < 1
                            or item.get('formalAttempts', 0) < 1
                            or item.get('humanInvolvement') not in ('L0', 'L1', 'L2', 'L3')):
                        raise ValueError('Arena disclosure mismatch')
            if item['schema'] == 'lmhub-t3-scaling-v1':
                import math
                from lmhub.protocol.spec import PROTOCOLS
                if item['protocol'] != 'nextt-scale-2k-v1' or item['protocol_fingerprint'] != PROTOCOLS[item['protocol']].fingerprint or item['training_flops'] != 10**20:
                    raise ValueError('Scaling protocol mismatch')
                for hardware in ('a100_80gb', 'h200_sxm'):
                    for level in ('lower', 'central', 'higher'):
                        budget = item['throughput_assumptions'][hardware][level]
                        if any(not isinstance(v, (int, float)) or v <= 0 or not math.isfinite(v) for v in budget.values()):
                            raise ValueError('Invalid throughput assumption')
                        hours = 10**20 / (budget['effective_tflops_per_gpu'] * 1e12 * 3600)
                        if not math.isclose(hours, budget['gpu_hours'], rel_tol=1e-12) or not math.isclose(hours/192, budget['eight_gpu_days'], rel_tol=1e-12):
                            raise ValueError('Scaling budget mismatch')
                    rates = [item['throughput_assumptions'][hardware][level]['effective_tflops_per_gpu'] for level in ('lower', 'central', 'higher')]
                    if rates != sorted(rates):
                        raise ValueError('Throughput ordering mismatch')
                cells = item['cells']
                if any(c['planned_budgets'] != item['throughput_assumptions'] or c['training_flops'] != 10**20 for c in cells):
                    raise ValueError('Cell budget mismatch')
                if len(cells) != 16 or {(c['family'], c['depth']) for c in cells} != {(f, d) for f in ('dense', 'moe', 'kda-dsa', 'looped') for d in (16, 20, 28, 32)}:
                    raise ValueError('Scaling cells mismatch')
                if any(c['status'] != 'open' or c['width'] != 64*c['depth'] or c['seq_len'] != 2048 or c['head_dim'] != 128 for c in cells):
                    raise ValueError('Scaling contract mismatch')
            checked.append(label)
        except (OSError, ValueError, KeyError, TypeError, StopIteration, RuntimeError, AttributeError, IndexError, ZeroDivisionError, OverflowError) as exc:
            errors.append(label + ': invalid evidence')
            error_codes[label] = _ERROR_CODE_BY_MESSAGE.get(str(exc), 'invalid_evidence')
    result = {'schema': 'lmhub-evidence-check-v1', 'passed': not errors, 'checked': checked, 'errors': errors}
    if error_codes:
        result['error_codes'] = error_codes
    return result
