"""Public ledger seals, cost reconciliation, and resumed training audit contracts."""
import argparse
import json
from pathlib import Path

import pytest
import torch

from lmhub.audit_run import audit_run
from lmhub.export_run import _cost_proof_matches, check, record, sealed
from lmhub.models.config import LMConfig
from lmhub.train import add_train_arguments, train


@pytest.fixture
def completed(tmp_path):
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    config = tmp_path / 'config.json'
    config.write_text(json.dumps(LMConfig(vocab_size=16, seq_len=8, d_model=8,
        n_layers=1, n_heads=2, n_kv_heads=2, head_dim=4, d_ff=16).to_dict()))
    site = tmp_path / 'site.json'
    site.write_text(json.dumps({'runtime_dir':str(tmp_path/'runtime'), 'hf_cache_dir':str(tmp_path/'cache')}))
    parser = argparse.ArgumentParser()
    add_train_arguments(parser)
    base = ['--config',str(config),'--site-config',str(site),'--output',str(tmp_path/'run'),
            '--backend','cpu','--steps','3','--batch-size','1','--eval-every','1','--save-every','1']
    try:
        assert train(parser.parse_args([*base,'--max-wall-hours','0.000000001']))['status']=='paused'
        assert train(parser.parse_args(base))['status']=='complete'
        yield tmp_path/'run'
    finally:
        torch.set_num_threads(previous)


def test_resumed_train_and_immutable_export(completed, tmp_path):
    before = {p.name:p.read_bytes() for p in completed.glob('*.json*')}
    report = audit_run(completed)
    assert report['passed'], report
    assert before == {p.name:p.read_bytes() for p in completed.glob('*.json*')}
    audit = tmp_path/'audit.json'
    audit.write_text(json.dumps(report))
    kwargs = dict(run_id='example', title='Diagnostic', method_id='dense_gqa',audit_path=audit,out_dir=tmp_path/'ledgers')
    with pytest.raises(ValueError, match='explicit T0'):
        record(completed, **kwargs)
    result=record(completed,tier='T0',**kwargs)
    assert result['audit']['passed'] and result['budget']['tokens']==24
    with pytest.raises(FileExistsError):
        record(completed,tier='T0',**kwargs)
    path=completed/'budget.json'
    budget=json.loads(path.read_text()); budget['cumulative_flops'] *= 1.03
    path.write_text(json.dumps(budget))
    assert 'cumulative_flops' in audit_run(completed)['errors']
    with pytest.raises(ValueError, match='Audit does not match'):
        record(completed,tier='T0',**kwargs)


@pytest.mark.parametrize('artifact,field,value,check_name', [
    ('budget.json','tokens',99,'tokens'),
    ('provenance.json','source_fingerprint','0'*64,'source_fingerprint'),
    ('provenance.json','protocol_hash','0'*64,'protocol_fingerprint'),
    ('provenance.json','model_hash','0'*16,'config_fingerprint'),
    ('bpb_final.json','val_bpb',99,'final_metrics'),
])
def test_audit_detects_tampering(completed, artifact, field, value, check_name):
    path=completed/artifact
    data=json.loads(path.read_text());data[field]=value;path.write_text(json.dumps(data))
    assert check_name in audit_run(completed)['errors']


def test_missing_and_nonfinite_artifacts(tmp_path):
    assert not audit_run(tmp_path)['passed']
    (tmp_path/'provenance.json').write_text('{"value":NaN}')
    assert not audit_run(tmp_path)['passed']
    assert not check(tmp_path)['passed']


def test_committed_evidence_and_t3():
    root=Path(__file__).resolve().parents[1]
    result=check(root)
    assert result['passed'],result
    manifest=json.loads((root/'configs/scaling/t3.json').read_text())
    assert len(manifest['cells'])==16
    assert all(c['status']=='open' for c in manifest['cells'])
    bindings={'dense':'dense_gqa', 'moe':'t3_moe_relu2',
              'kda-dsa':'t3_hybrid_kda_dsa_moe', 'looped':'t3_looped_moe'}
    for cell in manifest['cells']:
        assert cell['arch_binding']['preset'] == bindings[cell['family']]
        assert cell['arch_binding']['stored_layers'] == cell['depth']
        assert cell['arch_binding']['calibration_status'] == 'pending_preflight'
    sparse=json.loads((root/'results/runs/t0_loop_prc_moe.json').read_text())
    assert sparse['metrics']['cost_basis'] == 'algorithmic_top_k'
    assert sparse['metrics']['flops_per_token'] == sparse['cost_proof']['algorithmic_flops_per_token']


def test_even_resealed_empty_schema_rejected(tmp_path):
    path=tmp_path/'results/runs/empty.json';path.parent.mkdir(parents=True)
    path.write_text(json.dumps(sealed({'schema':'lmhub-run-ledger-v1'})))
    assert 'results/runs/empty.json: invalid evidence' in check(tmp_path)['errors']


@pytest.mark.parametrize('relative,mutation', [
    ('results/arena/loop_urm.json', lambda x: x['verificationMetrics'].update(dev_bpb=1.2)),
    ('results/arena/loop_urm.json', lambda x: x.update(candidatesTrained=10)),
    ('configs/scaling/t3.json', lambda x: x.update(training_flops=1e19)),
    ('configs/scaling/t3.json', lambda x: x['throughput_assumptions']['a100_80gb']['lower'].update(gpu_hours=-1)),
])
def test_resealed_false_claims_fail(tmp_path, relative, mutation):
    root=Path(__file__).resolve().parents[1]
    item=json.loads((root/relative).read_text());item.pop('record_fingerprint')
    mutation(item)
    path=tmp_path/relative;path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(sealed(item)))
    methods=tmp_path/'results/methods/index.json';methods.parent.mkdir(parents=True,exist_ok=True)
    # The arena lookup needs the actual corresponding method proof.
    if relative.startswith('results/arena'):
        catalog = json.loads((root/'results/methods/index.json').read_text())
        catalog.pop('record_fingerprint', None)
        catalog['methods'] = [entry for entry in catalog['methods'] if entry['id'] == 'loop_urm']
        assert len(catalog['methods']) == 1
        methods.write_text(json.dumps(sealed(catalog)))
    assert relative+': invalid evidence' in check(tmp_path)['errors']


def test_explicit_incomplete_t0_is_exportable(completed, tmp_path):
    (completed/'bpb_final.json').unlink()
    report=audit_run(completed)
    audit=tmp_path/'partial-audit.json';audit.write_text(json.dumps(report))
    result=record(completed,run_id='partial',title='Incomplete diagnostic',method_id='dense_gqa',
                  audit_path=audit,out_dir=tmp_path/'results/runs',tier='T0')
    assert not result['audit']['passed']
    assert 'results/runs/partial.json: invalid evidence' not in check(tmp_path)['errors']


def test_source_fingerprint_cold_and_warm_agree():
    import os
    import subprocess
    import sys
    code = '''
from lmhub.models.registry import get_preset
from lmhub.protocol.fingerprint import method_source_fingerprint
from lmhub.protocol.compute import audit_model_cost
config = get_preset('dense_gqa')
cold = method_source_fingerprint(config)
audit_model_cost(config)
assert cold == method_source_fingerprint(config)
'''
    subprocess.run([str(Path(sys.executable).resolve()), '-c', code], check=True,
                   env={**os.environ, 'OMP_NUM_THREADS':'1'}, close_fds=False, capture_output=True, text=True)


def test_source_fingerprint_ignores_unrelated_loaded_plugins():
    import os
    import subprocess
    import sys
    code = '''
from lmhub.models.registry import get_preset
from lmhub.models.plugins import discover_plugins, load_plugin
from lmhub.protocol.fingerprint import method_source_fingerprint
config = get_preset('simplehc')
before = method_source_fingerprint(config)
for name in discover_plugins():
    load_plugin(name)
assert before == method_source_fingerprint(config)
'''
    subprocess.run([str(Path(sys.executable).resolve()), '-c', code], check=True,
                   env={**os.environ, 'OMP_NUM_THREADS': '1'}, close_fds=False, capture_output=True, text=True)


def test_cost_proof_matches_is_portable_across_aten_decompositions():
    root = Path(__file__).resolve().parents[1]
    ledger = json.loads((root / 'evidence/costs/t0_isoflop_anchor.json').read_text())
    proof = ledger['cost_proof']
    variant = json.loads(json.dumps(proof))
    variant['op_counts']['_unsafe_view'] = variant['op_counts'].get('_unsafe_view', 0) + 12
    variant['activation_bytes'] += 4096
    variant['forward']['op_counts']['_softmax'] = variant['forward']['op_counts'].get('_softmax', 0) + 1
    assert _cost_proof_matches(proof, variant) is True

    for key, val in (
        ('matrix_flops', proof['matrix_flops'] + 1),
        ('params_total', proof['params_total'] + 1),
        ('optimizer_flops', proof['optimizer_flops'] + 1),
        ('unknown_ops', {'custom_op': 1}),
        ('flops_per_token', proof['flops_per_token'] * 1.05),
    ):
        tampered = json.loads(json.dumps(proof))
        tampered[key] = val
        assert _cost_proof_matches(proof, tampered) is False
