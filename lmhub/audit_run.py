"""Read-only reconciliation of trainer artifacts against independently traced costs."""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path


AUDIT_SCHEMAS = frozenset({'lmhub-run-audit-v1', 'lmhub-audit-v1'})


def normalize_audit_record(record: dict) -> dict:
    """Normalize run-audit schema aliases ('lmhub-audit-v1' <-> 'lmhub-run-audit-v1')."""
    if not isinstance(record, dict):
        return record
    out = dict(record)
    schema = out.get('schema') or out.get('schema_version')
    if schema in AUDIT_SCHEMAS and 'checks' in out and 'artifact_fingerprint' in out:
        out['schema'] = 'lmhub-run-audit-v1'
        out.pop('schema_version', None)
    return out


def read_json(path):
    def reject(value):
        raise ValueError('Non-finite JSON number')
    value = json.loads(Path(path).read_text(encoding='utf-8'), parse_constant=reject)
    json.dumps(value, allow_nan=False)
    return value


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def stable_cost(cost):
    return {key: value for key, value in cost.items() if key != 'elapsed_seconds'}


def audit_run(run_dir):
    """Return a portable report; failures use fixed codes, never input text or paths."""
    from lmhub.models.config import LMConfig
    from lmhub.protocol.compute import OPTIMIZER_COST_KEYS, audit_model_cost
    from lmhub.protocol.fingerprint import method_source_fingerprint
    root = Path(run_dir)
    report = {'schema': 'lmhub-run-audit-v1', 'passed': False, 'errors': [], 'checks': {}}
    errors, checks = report['errors'], report['checks']
    def test(name, value):
        checks[name] = bool(value)
        if not value:
            errors.append(name)
    try:
        p, status, budget, final = [read_json(root / name) for name in
            ('provenance.json', 'run_status.json', 'budget.json', 'bpb_final.json')]
        events = [json.loads(line, parse_constant=lambda _: (_ for _ in ()).throw(ValueError()))
                  for line in (root / 'metrics.jsonl').read_text(encoding='utf-8').splitlines() if line.strip()]
        json.dumps(events, allow_nan=False)
        config = LMConfig.from_dict(p['config'])
        protocol = p['protocol']
        tokens_per_step = protocol['batch_size'] * protocol['grad_accum'] * protocol['world_size'] * config.seq_len
        proof = stable_cost(audit_model_cost(config, optimizer_step_tokens=tokens_per_step))
        opt_name = budget.get('optimizer', 'adamw')
        if not isinstance(opt_name, str) or opt_name not in OPTIMIZER_COST_KEYS:
            raise ValueError('Unknown optimizer')
        cost_key = OPTIMIZER_COST_KEYS[opt_name]
        expected_step_cost = proof['flops_per_token_by_optimizer'][cost_key] * tokens_per_step
        step = budget['step']
        test('complete', status['status'] == 'complete' and step == protocol['steps'])
        test('steps', type(step) is int and step > 0 and [e['step'] for e in events] == list(range(1, step + 1)))
        test('tokens', budget['tokens'] == step * tokens_per_step and status.get('tokens') == budget['tokens'] and all(e.get('tokens', e['step'] * tokens_per_step) == e['step'] * tokens_per_step for e in events))
        test('config_fingerprint', p['model_hash'] == config.fingerprint == protocol['model_hash'])
        test('protocol_fingerprint', p['protocol_hash'] == hashlib.sha256(json.dumps(protocol, sort_keys=True).encode()).hexdigest())
        source_hash = method_source_fingerprint(config)
        protocol_hash = hashlib.sha256(json.dumps(protocol, sort_keys=True).encode()).hexdigest()
        test('source_fingerprint', p['source_fingerprint'] == source_hash)
        protocol_opt = protocol.get('optimizer')
        opt_valid = ('optimizer' in budget and isinstance(budget['optimizer'], str)
                     and budget['optimizer'] in OPTIMIZER_COST_KEYS
                     and (protocol_opt is None or protocol_opt == opt_name))
        test('preflight_proof', stable_cost(p['cost_audit']) == proof and opt_valid)
        test('per_step_cost', math.isclose(budget['audited_flops_per_step'], expected_step_cost, rel_tol=1e-12))
        test('cumulative_flops', all(abs(e['cumulative_flops'] / (e['step'] * expected_step_cost) - 1) <= .02 for e in events)
             and abs(budget['cumulative_flops'] / (step * expected_step_cost) - 1) <= .02
             and status.get('cumulative_flops') == budget['cumulative_flops'] and status['step'] == step)
        test('final_metrics', bool(events) and final == events[-1].get('validation')
             and final['num_bytes'] > 0 and final['num_tokens'] > 0 and final['val_bpb'] >= 0)
        report.update(config_fingerprint=config.fingerprint, protocol_fingerprint=protocol_hash,
                      source_fingerprint=source_hash, artifact_fingerprint=digest([p, status, budget, final, events]),
                      cost_proof_fingerprint=digest(proof), steps=step if type(step) is int else None, tokens=budget['tokens'] if type(budget['tokens']) is int else None)
    except (OSError, ValueError, KeyError, TypeError, ZeroDivisionError, RuntimeError, AttributeError, IndexError, OverflowError):
        errors.append('invalid_or_missing_artifacts')
    report['passed'] = not errors
    return report
