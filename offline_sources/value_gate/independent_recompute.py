#!/usr/bin/env python3
"""Independent raw-CSV reconciliation for the measurement-value-gate recovery run."""
import csv,gzip,json,math
from pathlib import Path
import numpy as np
from scipy import stats

RUN=Path(__file__).resolve().parent
def ci(v):
 a=np.asarray(v,dtype=float);n=len(a);m=float(a.mean());sd=float(a.std(ddof=1));h=float(stats.t.ppf(.975,n-1)*sd/math.sqrt(n))
 return {'n_models':n,'mean':m,'sd':sd,'ci95_low':m-h,'ci95_high':m+h,'df':n-1}

with (RUN/'formal_episodes.csv').open(newline='',encoding='utf-8') as f:episodes=list(csv.DictReader(f))
with gzip.open(RUN/'formal_steps.csv.gz','rt',newline='',encoding='utf-8') as f:steps=list(csv.DictReader(f))
methods=('Dynamic_R','Value_gate','Value_gate_no_action')
key=lambda x:(int(x['repeat']),int(x['episode']),x['method'])
epmap={key(x):x for x in episodes}
totals={};counts={};measures={};by_step={}
for x in steps:
 k=key(x);t=int(x['step']);totals[k]=totals.get(k,0.)+float(x['reward_raw']);counts[k]=counts.get(k,0)+1
 measures[k]=measures.get(k,0)+int(str(x['measurement_taken']).lower()=='true')
 by_step.setdefault(k,{})[t]=x
fail=[]
if len(episodes)!=750:fail.append(f'episode_count={len(episodes)}')
if len(epmap)!=750:fail.append(f'duplicate_episode_keys={750-len(epmap)}')
if len(steps)!=sum(counts.values()):fail.append('step_count_internal')
for k,e in epmap.items():
 if abs(totals.get(k,float('nan'))-float(e['return_raw']))>1e-7:fail.append(f'return_reconcile:{k}')
 if counts.get(k)!=int(e['steps']):fail.append(f'length_reconcile:{k}')
 if measures.get(k)!=int(e['measurements']):fail.append(f'measurement_reconcile:{k}')
for r in range(5):
 for ep in range(50):
  group=[epmap[(r,ep,m)] for m in methods]
  if len({x['env_seed'] for x in group})!=1:fail.append(f'env_seed_not_paired:{r}:{ep}')
  for m in methods[1:]:
   a=by_step[(r,ep,'Dynamic_R')];b=by_step[(r,ep,m)]
   for t in set(a)&set(b):
    if a[t]['diag_true_C']!=b[t]['diag_true_C'] or abs(float(a[t]['diag_P'])-float(b[t]['diag_P']))>1e-12:
     fail.append(f'exogenous_pair_mismatch:{r}:{ep}:{m}:{t}')
model=[]
for r in range(5):
 diffs={'Value_gate_minus_Dynamic_R':[],'Value_gate_minus_no_action':[]}
 for e in range(50):
  a=epmap[(r,e,'Dynamic_R')];v=epmap[(r,e,'Value_gate')];n=epmap[(r,e,'Value_gate_no_action')]
  diffs['Value_gate_minus_Dynamic_R'].append(float(v['return_raw'])-float(a['return_raw']))
  diffs['Value_gate_minus_no_action'].append(float(v['return_raw'])-float(n['return_raw']))
 model.append({'repeat':r,'value_minus_R':float(np.mean(diffs['Value_gate_minus_Dynamic_R'])),
  'value_minus_no_action':float(np.mean(diffs['Value_gate_minus_no_action'])),
  'value_measurement_delta_vs_R':float(np.mean([int(epmap[(r,e,'Value_gate')]['measurements'])-int(epmap[(r,e,'Dynamic_R')]['measurements']) for e in range(50)])),
  'value_measurement_delta_vs_no_action':float(np.mean([int(epmap[(r,e,'Value_gate')]['measurements'])-int(epmap[(r,e,'Value_gate_no_action')]['measurements']) for e in range(50)]))})
method_summary={}
for m in methods:
 z=[x for x in episodes if x['method']==m]
 method_summary[m]={'episodes':len(z),'mean_return':float(np.mean([float(x['return_raw']) for x in z])),
  'measurements_per_episode':float(np.mean([int(x['measurements']) for x in z])),
  'messages_per_episode':float(np.mean([int(x['messages']) for x in z])),
  'messages_per_100_decisions':float(np.mean([float(x['messages_per_100_actual_decisions']) for x in z])),
  'mean_steps':float(np.mean([int(x['steps']) for x in z])),
  'strict_early_exit_rate':float(np.mean([str(x['strict_early_exit']).lower()=='true' for x in z]))}
out={'status':'passed' if not fail else 'failed','source':'formal_episodes.csv + formal_steps.csv.gz, independently grouped by repeat/episode/method',
 'formal_episode_count':len(episodes),'formal_step_count':len(steps),'per_model':model,
 'primary_value_minus_dynamic_R':ci([x['value_minus_R'] for x in model]),
 'secondary_value_minus_no_action':ci([x['value_minus_no_action'] for x in model]),
 'methods':method_summary,'failures':fail}
(RUN/'independent_recompute.json').write_text(json.dumps(out,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
if fail:raise SystemExit(json.dumps(out))
print(json.dumps(out,ensure_ascii=False))
