"""Build initial public evidence from committed benchmark rows and live cost proofs."""
import json
from pathlib import Path
from dataclasses import asdict, replace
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
 with p.open('x', encoding='utf-8') as stream:
  stream.write(encoded)

x=json.load(open('website/src/data/benchmark_data.json'))
rows={r['preset']:r for r in x['isoflop']['results']}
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
  assert row['flops_per_token']==proof['flops_per_token']
  m.update(method_id=name,benchmark_section='isoflop',benchmark_row_fingerprint=digest(row),metrics={k:row[k] for k in ('val_loss','val_bpb','mqar_acc','induction_acc','steps','tokens_seen','flops_per_token','training_seconds')})
 methods.append(m)
 if name in ('dense_gqa','loop_prc'):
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
write('configs/scaling/t3.json',dict(schema='lmhub-t3-scaling-v1',tier='T3',training_flops=10**20,protocol='nextt-scale-2k-v1',protocol_fingerprint=PROTOCOLS['nextt-scale-2k-v1'].fingerprint,seq_len=2048,head_dim=128,budget_scope='Per cell training compute; throughput assumptions are planning estimates, not measured performance. Excludes evaluation, retries, and idle time.',throughput_assumptions=throughput,cells=[dict(id=f'{f}_L{d}',family=f,depth=d,depth_label=f'L{d}',width=64*d,head_dim=128,seq_len=2048,training_flops=10**20,status='open',planned_budgets=throughput) for f in ('dense','moe','kda-dsa','looped') for d in (16,20,28,32)]))
