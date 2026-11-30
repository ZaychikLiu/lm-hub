"""Refresh sealed T0 evidence from measured benchmark rows and live cost proofs.

This explicit rebuild replaces generated snapshots; ordinary run exports remain
append-only. A previous snapshot must have a valid seal before replacement.
"""
import json
import re
import sys
from pathlib import Path
from dataclasses import asdict, replace

# Direct script execution must resolve the adjacent package without installation.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lmhub.audit_run import digest, stable_cost
from lmhub.export_run import sealed
from lmhub.experiments.runner import DEFAULT_PRESETS, _config
from lmhub.models.plugins import discover_plugins
from lmhub.models.registry import get_preset
from lmhub.protocol.compute import audit_model_cost
from lmhub.protocol.fingerprint import method_source_fingerprint
from lmhub.protocol.spec import Protocol, PROTOCOLS

def write(path, item):
 p=Path(path); p.parent.mkdir(parents=True,exist_ok=True)
 encoded=json.dumps(sealed(item),indent=2,sort_keys=True,allow_nan=False)+'\n'
 if p.exists() and p.read_text()==encoded:
  return
 if p.exists():
  previous=json.loads(p.read_text())
  fingerprint=previous.pop('record_fingerprint')
  if fingerprint != digest(previous):
   raise ValueError('Refusing to refresh an invalid evidence seal')
 temporary=p.with_suffix(p.suffix+'.tmp')
 temporary.write_text(encoded, encoding='utf-8')
 temporary.replace(p)

x=json.load(open('website/src/data/benchmark_data.json'))
rows={r['preset']:r for r in x['isoflop']['results']}
if set(rows) != set(DEFAULT_PRESETS) or not all(row['admitted'] and row['rel_flops_err'] <= .01 and row['cumulative_flops_err'] <= .02 for row in rows.values()):
 raise ValueError('Evidence refresh requires the complete admitted shootout')
methods=[]
for name in dict.fromkeys((*DEFAULT_PRESETS,*discover_plugins(),'attnres_canon_abcd','loop_urm')):
 row=rows.get(name)
 c=replace(_config(name,vocab_size=32),**row['config_summary']) if row else get_preset(name)
 if row:
  c=replace(c, **{row['calibration']['adjusted_field']:row['calibration']['calibrated_width']})
 proof=stable_cost(audit_model_cost(c,optimizer_step_tokens=768 if row else c.seq_len))
 protocol=Protocol('synthetic-training-run-probe-weight-4','1',c.seq_len,c.vocab_size,768,46080,optimizer='muon_hybrid',seed=42,lr=.003,lr_schedule='cosine',weight_decay=.01,betas=(.9,.95),eval_metrics=('val_loss','val_bpb','mqar_acc','induction_acc')) if row else PROTOCOLS['local-micro-v1']
 m=dict(id=name, config=c.to_dict(),config_fingerprint=c.fingerprint,source_fingerprint=method_source_fingerprint(c),cost_proof=proof,protocol=asdict(protocol),protocol_fingerprint=protocol.fingerprint,status='cost-audited',tier='T0')
 if row:
  assert row['config_fingerprint']==c.fingerprint
  assert row['protocol_fingerprint']==protocol.fingerprint
  basis='algorithmic_flops_per_token' if row['cost_basis']=='algorithmic_top_k' else 'flops_per_token'
  assert row['flops_per_token']==proof[basis]
  m.update(method_id=name,benchmark_section='isoflop',benchmark_row_fingerprint=digest(row),metrics={k:row[k] for k in ('val_loss','val_bpb','mqar_acc','induction_acc','steps','tokens_seen','flops_per_token','training_seconds','algorithmic_flops_per_token','executed_reference_flops_per_token','cost_basis','comparison_basis','params_dense_equiv','params_effective','effective_depth')})
 methods.append(m)
 if name in ('dense_gqa','loop_prc','loop_prc_moe'):
  rid='t0_'+name
  audit=dict(schema='lmhub-benchmark-audit-v1',**m,passed=True,scope='Existing exported T0 synthetic experiment; current source cost re-audit. Original runtime directory and checkpoint were not retained in this public record.',checks={'config':True,'protocol':True,'cost':True,'benchmark_metrics':True})
  audit['id']=rid
  write('evidence/audits/'+rid+'.json',audit)
  run=dict(schema='lmhub-run-ledger-v1',**{**m, 'status':'complete'},mode='research',title=name.replace('_',' ').title(),audit_fingerprint=digest(audit),audit_artifact='evidence/audits/'+rid+'.json',caveat=audit['scope'])
  run['id']=rid
  write('results/runs/'+rid+'.json',run)
  if name=='dense_gqa':
   write('evidence/costs/t0_isoflop_anchor.json',dict(schema='lmhub-cost-proof-v1',**m,anchor_flops_per_token=proof['flops_per_token'],cost_scope=x['isoflop']['cost_scope']))
write('results/methods/index.json',dict(schema='lmhub-method-index-v1',methods=methods))
for name in ('attnres_canon_abcd','loop_urm'):
 m=next(m for m in methods if m['id']==name)
 card=dict(schema='lmhub-arena-card-v1',id=name,title=name.replace('_',' ').title(),tier='T0',status='cost-audited',verification='cost-only',methodId=name,runIds=[],modelHash=m['config_fingerprint'],protocolHash=m['protocol_fingerprint'],humanInvolvement='L3',researchers=[],llms=[],frameworks=['LM Hub'],candidatesTrained=0,formalAttempts=0,gpuHours=None,cpuHours=None,selectionSignal='none',internetUsed=False,noveltySummary='Native executable mechanism with independently traced forward/backward and optimizer cost.',designCaveat='Cost verification only. No training run or development score is claimed for this configuration. Human involvement is conservatively disclosed as L3; historical authorship and resource time are unrecorded.',artifacts={'config':'results/methods/index.json','audit':'results/methods/index.json','result':None,'code':('lmhub/methods/'+name+'/' if name in discover_plugins() else 'lmhub/models/lm.py')},verificationMetrics={'flops_per_token':m['cost_proof']['flops_per_token'],'params_total':m['cost_proof']['params_total'],'dev_bpb':None},humanInvolvementLevels={'L0':'No intervention','L1':'Task specification','L2':'Guided iteration','L3':'Direct implementation or unrecorded historical involvement'})
 write('results/arena/'+('attnres_canon' if name == 'attnres_canon_abcd' else name)+'.json',card)
throughput={}
for hw, values in {'a100_80gb':(70,110,150),'h200_sxm':(180,300,420)}.items():
 throughput[hw]={}
 for level,t in zip(('lower','central','higher'),values):
  hours=1e20/(t*1e12*3600)
  throughput[hw][level]={'effective_tflops_per_gpu':t,'gpu_hours':hours,'eight_gpu_days':hours/(8*24)}
bindings={
 'dense': 'dense_gqa',
 'moe': 't3_moe_relu2',
 'kda-dsa': 't3_hybrid_kda_dsa_moe',
 'looped': 't3_looped_moe',
}
def arch_binding(family, depth):
 preset=bindings[family]
 config=get_preset(preset)
 return dict(preset=preset, mixer=config.mixer, ffn=config.ffn,
             loop_mode=config.loop_mode, loop_repeats=config.loop_repeats,
             stored_layers=depth, width=64*depth, head_dim=128,
             n_heads=(64*depth)//128,
             n_kv_heads=(64*depth)//128 if config.mixer=="mha" else config.n_kv_heads,
             planned_effective_depth=2+(depth-2)*config.loop_repeats if config.loop_mode=="prc" else depth,
             hybrid_global_every=config.hybrid_global_every,
             hybrid_global_mixer=config.hybrid_global_mixer,
             moe_num_experts=config.moe_num_experts, moe_top_k=config.moe_top_k,
             cost_basis='algorithmic_top_k' if config.ffn in ('moe','latent_moe') else 'executed_reference',
             calibration_status='pending_preflight',
             note='Architecture binding only; widths and expert capacity require cost-only preflight before execution.')
write('configs/scaling/t3.json',dict(schema='lmhub-t3-scaling-v1',tier='T3',training_flops=10**20,protocol='nextt-scale-2k-v1',protocol_fingerprint=PROTOCOLS['nextt-scale-2k-v1'].fingerprint,seq_len=2048,head_dim=128,budget_scope='Per cell training compute; throughput assumptions are planning estimates, not measured performance. Excludes evaluation, retries, and idle time.',throughput_assumptions=throughput,cells=[dict(id=f'{f}_L{d}',family=f,depth=d,depth_label=f'L{d}',width=64*d,head_dim=128,seq_len=2048,training_flops=10**20,status='open',arch_binding=arch_binding(f,d),planned_budgets=throughput) for f in ('dense','moe','kda-dsa','looped') for d in (16,20,28,32)]))

# Synchronize sealed planning/card bundles without rerunning measured benchmarks.
from lmhub.experiments.export_data import _sanitize
site=Path('website/src/data')
bundles = [
 ('t3_scaling.json', json.loads(Path('configs/scaling/t3.json').read_text(encoding='utf-8'))),
 ('arena_cards.json', [json.loads(path.read_text(encoding='utf-8')) for path in sorted(Path('results/arena').glob('*.json'))]),
]
t2_path = Path('configs/scaling/t2_50b.json')
if t2_path.is_file():
 bundles.append(('t2_50b.json', json.loads(t2_path.read_text(encoding='utf-8'))))
for filename, payload in bundles:
 encoded = json.dumps(_sanitize(payload),ensure_ascii=False,separators=(',',':'),allow_nan=False)+'\n'
 if re.search(r'/(?:Users|home)/', encoded):
  raise ValueError(f'Local user path in {filename} export')
 (site/filename).write_text(encoded,encoding='utf-8')
