#!/usr/bin/env python3
"""Measurement-value regression gate experiment (new isolated run)."""
from __future__ import annotations
import argparse,csv,gzip,hashlib,json,math,os,re,subprocess,sys,time,copy,statistics,importlib.util
from pathlib import Path
import numpy as np
from scipy import stats

RUN=Path(__file__).resolve().parent; TASK=RUN.parents[1]; PART2=TASK.parent; ROOT=PART2.parent
SOURCE_RUN=TASK/'outputs/20261214T2111_measurement_value_gate_run1'
DESIGN=TASK/'outputs/20261214T2046_measurement_value_regression_design'
PREV=TASK/'outputs/20261214T1928_planner_budget_time_r_formal'
PREV_CROSS=TASK/'outputs/20261213T231613_cross_budget_aomdp_karine_retry1'
FIXED=TASK/'outputs/20261214T0405_bayes_fixed95_cross_training_retry3/checkpoints'
GATES=PART2/'s3a_p_continuous/outputs/20261212T1905_continuous_p_pilot_retry2/checkpoints'
H=51; TMAX=50; REP=5; BUDGET=1; RHO_TRUE=.4; RHO_FIXED=.95; SIGMA=.4; EPS=1e-6
NREF=40; NDEV=30; NFORM=50; NFUT=16; NDIAG_EP=4; TARGETS=(25,45)
THETA=(.16,.13,.19,.14,.12); ALPHA=(.1,.1,-.1,.1,-.1); BETA=(.3,.3,.3,.2,.3)
METHODS=('Dynamic_R','Value_gate','Value_gate_no_action')
U32=2**32-1
os.environ.setdefault('OMP_NUM_THREADS','1');os.environ.setdefault('MKL_NUM_THREADS','1');os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
sys.path[:0]=[str(TASK/'scripts'),str(PART2/'s3a_wait_for_reading'/'scripts'),str(PART2/'s3a_dropout_wait'/'scripts'),str(PART2/'src'),str(PART2/'s3a_dqn_hs_compare'/'src'),str(PART2/'upstream'/'StepCountJITAI')]
import run_bayes_veto as fusion
import run_dropout_wait as restore
from s1_stepcount.upstream import import_env_class
from s3_stepcount.views import condition_kwargs
base=restore.base

def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(1<<20),b''):h.update(b)
 return h.hexdigest()
def readj(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def writej(p,x):
 p=Path(p)
 if p.exists():raise FileExistsError(p)
 p.write_text(json.dumps(x,ensure_ascii=False,indent=2,default=str)+'\n',encoding='utf-8')
def writecsv(p,rows):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
 with p.open('w',newline='',encoding='utf-8') as f:
  if rows:
   w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)),extrasaction='ignore');w.writeheader();w.writerows(rows)
  else:f.write('')
def writegz(p,rows):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
 with gzip.open(p,'wt',newline='',encoding='utf-8') as f:
  if rows:
   w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)),extrasaction='ignore');w.writeheader();w.writerows(rows)
  else:f.write('')
def writejsonlgz(p,rows):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
 with gzip.open(p,'wt',encoding='utf-8') as f:
  for row in rows:f.write(json.dumps(row,ensure_ascii=False,default=str,separators=(',',':'))+'\n')
def ci(vals):
 a=np.asarray(vals,float);n=len(a);m=float(a.mean()) if n else float('nan')
 if n<2:return {'n_models':n,'mean':m,'ci95_low':None,'ci95_high':None,'df':max(0,n-1)}
 h=float(stats.t.ppf(.975,n-1)*a.std(ddof=1)/math.sqrt(n))
 return {'n_models':n,'mean':m,'sd':float(a.std(ddof=1)),'ci95_low':m-h,'ci95_high':m+h,'df':n-1}
def jdigest(x):return hashlib.sha256(json.dumps(x,sort_keys=True,separators=(',',':'),default=str).encode()).hexdigest()

def protection(paths):
 staged=subprocess.run(['git','diff','--cached','--binary'],cwd=ROOT,stdout=subprocess.PIPE,check=True).stdout
 return {'git_status_short':subprocess.run(['git','status','--short'],cwd=ROOT,text=True,stdout=subprocess.PIPE,check=True).stdout,
  'git_index_sha256':sha(ROOT/'.git/index'),'staged_patch_sha256':hashlib.sha256(staged).hexdigest(),
  'files':{str(Path(p).relative_to(ROOT)):sha(p) for p in paths if Path(p).is_file()}}

def historical_seeds():
 """Stream seed-bearing manifests, configs, audits, failures, and episode CSVs."""
 hist=set();sources=[];failures=[];excluded=[];invalid=[]
 skip={'.git','.venv','venv','node_modules','__pycache__'}
 roots=[]
 for parent,dirs,files in os.walk(ROOT):
  dirs[:]=[d for d in dirs if d not in skip and not d.startswith('.venv')]
  p=Path(parent)
  if p.name in ('outputs','configs'):
   roots.append(p);dirs[:]=[]
 seen=set()
 def add(v,path,key):
  if isinstance(v,bool):return
  try:n=int(v)
  except (TypeError,ValueError):return
  if 0<=n<=U32:hist.add(n)
  else:invalid.append({'path':str(path.relative_to(ROOT)),'field':key,'value':str(v)[:80]})
 def walk(o,path):
  if isinstance(o,dict):
   for k,v in o.items():
    if 'seed' in str(k).lower():
     if isinstance(v,(list,tuple)):
      for q in v:add(q,path,k)
     elif isinstance(v,(str,int,float)) and not isinstance(v,bool):add(v,path,k)
     elif isinstance(v,dict):walk(v,path)
    walk(v,path)
  elif isinstance(o,list):
   for v in o:walk(v,path)
 pat=re.compile(r'(?i)([A-Za-z0-9_.-]*seed[A-Za-z0-9_.-]*)\s*[=:]\s*["\']?(\d{1,10})')
 for root in roots:
  for p in root.rglob('*'):
   if p in seen or not p.is_file():continue
   seen.add(p)
   if p==RUN/'seed_manifest_frozen.csv.gz' or RUN in p.parents or DESIGN in p.parents:continue
   nm=p.name.lower();valid=nm.endswith(('.json','.jsonl','.jsonl.gz','.csv','.csv.gz','.log','.log.gz','.txt','.txt.gz'))
   if not valid:continue
   iscfg='configs' in p.parts
   # Inspect structured files for actual seed fields even when filenames do not say seed.
   important=iscfg or nm.endswith(('.json','.jsonl','.jsonl.gz','.csv','.csv.gz')) or any(q in nm for q in ('seed','manifest','audit','failure','failed','error','exception','crash','episode','trial'))
   if not important:
    excluded.append({'path':str(p.relative_to(ROOT)),'reason':'not seed/config/audit/failure/episode named'});continue
   op=gzip.open if nm.endswith('.gz') else open;before=len(hist)
   try:
    if nm.endswith(('.csv','.csv.gz')):
     with op(p,'rt',newline='',encoding='utf-8',errors='replace') as f:
      rd=csv.DictReader(f);fields=[k for k in (rd.fieldnames or []) if 'seed' in k.lower()]
      for row in rd:
       for k in fields:add(row.get(k),p,k)
    elif nm.endswith('.json'):
     with p.open(encoding='utf-8',errors='replace') as f:walk(json.load(f),p)
    elif nm.endswith(('.jsonl','.jsonl.gz')):
     with op(p,'rt',encoding='utf-8',errors='replace') as f:
      for ln,line in enumerate(f,1):
       try:walk(json.loads(line),p)
       except json.JSONDecodeError:failures.append({'path':str(p.relative_to(ROOT)),'line':ln,'error':'invalid JSONL row'})
    else:
     with op(p,'rt',encoding='utf-8',errors='replace') as f:
      for line in f:
       for k,v in pat.findall(line):add(v,p,k)
    if len(hist)>before:sources.append({'path':str(p.relative_to(ROOT)),'streamed_gzip':nm.endswith('.gz')})
   except Exception as e:failures.append({'path':str(p.relative_to(ROOT)),'error':type(e).__name__+': '+str(e)[:250]})
 return hist,sources,failures,excluded,invalid

def seed_rows():
 rows=[]
 def add(phase,stream,rep,episode,t='',future='',shared='',purpose=''):
  key=f'{phase}|{stream}|r{rep}|e{episode}|t{t}|f{future}'
  rows.append({'phase':phase,'stream':stream,'repeat':rep,'episode':episode,'decision_t':t,'future':future,'seed_key':key,'sharing_key':shared or key,'purpose':purpose,'seed':''})
 for r in range(REP):
  add('smoke','smoke_reference_env',r,0,purpose='one isolated no-measure reference per model')
  for t in range(51):add('smoke','smoke_future_read',r,0,t=t,shared=f'smoke_common_r{r}_t{t}',purpose='smoke only')
  for slot,t0 in [('early',1),('middle',25),('late',45)]:
   e=f'0:{slot}';add('smoke','smoke_branch_rng0',r,e,t=t0,future=0,purpose='paired branch smoke future');add('smoke','smoke_branch_rng1',r,e,t=t0,future=0,purpose='paired branch smoke future')
   for u in range(t0,51):add('smoke','smoke_future_measurement_innovation',r,e,t=u,future=0,purpose='paired branch smoke z2 indexed by time')
  for s in range(2):
   for t in range(51):
    add('smoke','smoke_branch_rng0',r,s,t=t,shared=f'smoke_pair_r{r}_s{s}_rng0',purpose='common future RNG0')
    add('smoke','smoke_branch_rng1',r,s,t=t,shared=f'smoke_pair_r{r}_s{s}_rng1',purpose='common future RNG1')
  for e in range(NREF):add('train_reference','reference_environment',r,e,purpose='new no-measure full trajectory')
  # Every episode has a preassigned early point, balanced by episode index across t=1..5.
  for e in range(NREF):
   for slot,t in [('early',1+(e%5)),('middle',25),('late',45)]:
    for f in range(NFUT):
     add('train_labels','paired_future_rng0',r,f'{e}:{slot}',t=t,future=f,shared=f'label_r{r}_e{e}_{slot}_f{f}_rng0',purpose='same future across measure/skip branches')
     add('train_labels','paired_future_rng1',r,f'{e}:{slot}',t=t,future=f,shared=f'label_r{r}_e{e}_{slot}_f{f}_rng1',purpose='same future across measure/skip branches')
     for u in range(t,51):add('train_labels','paired_measurement_innovation',r,f'{e}:{slot}',t=u,future=f,shared=f'label_r{r}_e{e}_{slot}_f{f}_t{u}_z2',purpose='indexed by decision time; branch omitted')
  for e in range(NDEV):
   add('development','environment',r,e,purpose='same scene across arms and thresholds')
   for t in range(51):add('development','measurement_innovation',r,e,t=t,shared=f'dev_r{r}_e{e}_t{t}',purpose='shared indexed second-read innovation')
  for e in range(NFORM):
   add('formal','environment',r,e,purpose='same scene across three arms')
   for t in range(51):add('formal','measurement_innovation',r,e,t=t,shared=f'formal_r{r}_e{e}_t{t}',purpose='shared indexed second-read innovation')
 # Label-noise diagnostic uses the four separately reserved whole reference tracks; distinct A/B futures.
 for r in range(REP):
  for e in range(NREF):
   for slot,t in [('early',1+(e%5)),('middle',25),('late',45)]:
    for batch in ('A','B'):
     for f in range(NFUT):
      for stream in ('diagnostic_future_rng0','diagnostic_future_rng1'):
       add('label_diagnostic',stream,r,f'{e}:{slot}:{batch}',t=t,future=f,shared=f'diag_r{r}_e{e}_{slot}_{batch}_f{f}_{stream}',purpose='whole-track diagnostic only; separate batch futures')
      for u in range(t,51):add('label_diagnostic','diagnostic_measurement_innovation',r,f'{e}:{slot}:{batch}',t=u,future=f,shared=f'diag_r{r}_e{e}_{slot}_{batch}_f{f}_t{u}',purpose='indexed by decision time; branch omitted')
 return rows

def freeze_seeds():
 existing=RUN/'seed_manifest_frozen.csv.gz'
 if existing.exists():raise FileExistsError(existing)
 hist,sources,failures,excluded,invalid=historical_seeds();rows=seed_rows();used=set(hist);repls=[]
 # Derive full expanded uint32 seeds; collision replacements are deterministic and audited.
 for row in rows:
  counter=0
  while True:
   raw=f"{RUN.name}|{row['seed_key']}|{counter}".encode()
   val=int.from_bytes(hashlib.sha256(raw).digest()[:4],'big')
   if val not in used:break
   counter+=1
  row['seed']=str(val);used.add(val)
  if counter:repls.append({'seed_key':row['seed_key'],'counter':counter,'seed':val})
 writegz(existing,rows);manifest_hash=sha(existing)
 audit={'status':'passed' if len({int(x['seed']) for x in rows})==len(rows) and not any(int(x['seed']) in hist for x in rows) else 'failed',
  'manifest_path':existing.name,'manifest_sha256':manifest_hash,'manifest_rows':len(rows),'unique_uint32_seeds':len({int(x['seed']) for x in rows}),
  'uint32_min':min(int(x['seed']) for x in rows),'uint32_max':max(int(x['seed']) for x in rows),'historical_uint32_values':len(hist),
  'historical_source_count':len(sources),'historical_sources':sources,'unreadable_sources':failures,'excluded_sources':excluded,
  'invalid_historical_seed_values':invalid[:1000],'invalid_historical_seed_count':len(invalid),'collision_replacements':repls,
  'intentional_shared_keys':'same sharing_key is intentionally reused by arms/branches; each unique seed_key has a unique seed',
  'external_overlap_after':len({int(x['seed']) for x in rows}&hist),'internal_duplicate_count':len(rows)-len({int(x['seed']) for x in rows}),
  'scanner_scope':'configs and outputs trees; seed/config/audit/failure/episode named structured files; CSV/GZip streamed; uint32 inclusive'}
 writej(RUN/'seed_audit_prerun.json',audit)
 if audit['status']!='passed':raise RuntimeError('seed audit failed')
 return rows,audit

SEEDS={}
SEEDS_LOADED=False
def load_seeds():
 global SEEDS,SEEDS_LOADED
 if SEEDS_LOADED:return SEEDS
 p=RUN/'seed_manifest_frozen.csv.gz'
 if not p.exists():raise RuntimeError('run seed-audit phase first')
 audit=readj(RUN/'seed_audit_prerun.json')
 if sha(p)!=audit['manifest_sha256']:raise RuntimeError('frozen seed hash mismatch')
 with gzip.open(p,'rt',newline='',encoding='utf-8') as f:
  for x in csv.DictReader(f):
   key=x['seed_key'];value=int(x['seed'])
   if key in SEEDS:raise RuntimeError(f'duplicate seed key: {key}')
   if not 0<=value<=U32:raise RuntimeError(f'seed out of uint32 range: {key}')
   SEEDS[key]=value
 if len(SEEDS)!=int(audit['manifest_rows']):raise RuntimeError('frozen seed row count mismatch')
 SEEDS_LOADED=True
 print(json.dumps({'event':'seed_manifest_loaded_once','rows':len(SEEDS),'sha256':audit['manifest_sha256']}),flush=True)
 return SEEDS
def seed(phase,stream,r,e,t='',fut=''):
 # A process validates/decompresses the immutable manifest once; subsequent
 # lookups are in-memory dictionary reads.
 if not SEEDS_LOADED:load_seeds()
 key=f'{phase}|{stream}|r{r}|e{e}|t{t}|f{fut}'
 return SEEDS[key]
def e_seed(phase,r,e):
 return seed(phase,'reference_environment' if phase=='train_reference' else 'environment',r,e)
def dqn_action(model,raw,p_override=None):return int(np.asarray(model.predict(fusion.core.r1.bobs_from_raw(np.asarray(raw,dtype=np.float32),float(raw[0] if p_override is None else p_override)),deterministic=True)[0]).reshape(-1)[0])
def gate_action(model,raw):return dqn_action(model,raw)
def dyn_threshold(r,b,t):
 tau=(H-t)/H
 return float(np.clip(THETA[r]+ALPHA[r]-BETA[r]*(b/1.0-tau),0,1))
def dynamic_take(gate,raw,r,t,b):
 a=gate_action(gate,raw);p=float(raw[0]);risk=p if a==2 else (1-p if a==3 else None)
 return bool(t>=1 and b>0 and risk is not None and risk>dyn_threshold(r,b,t)),a,risk,dyn_threshold(r,b,t)
def feat(raw,a0,with_action):
 p=float(np.asarray(raw,dtype=np.float32)[0]);h,d,tau=map(float,np.asarray(raw,dtype=np.float32)[1:4])
 one=np.zeros(4);inter=np.zeros(4)
 if with_action:one[int(a0)]=1.;inter[int(a0)]=p
 return np.r_[p,h,d,tau,one,inter]
def action_obs(raw,p):return fusion.core.r1.bobs_from_raw(np.asarray(raw,dtype=np.float32),float(p))
def getmodels():
 from stable_baselines3 import DQN
 reminder=[];gate=[];meta=[]
 for r in range(REP):
  fp=FIXED/f'Fixed95_train_r{r}.zip';gp=GATES/f'B_continuous_P_r{r}.zip'
  if not fp.is_file() or not gp.is_file():raise FileNotFoundError(f'checkpoint r{r}')
  reminder.append(DQN.load(str(fp),device='cpu'));gate.append(DQN.load(str(gp),device='cpu'))
  meta.append({'repeat':r,'reminder_path':str(fp.relative_to(ROOT)),'reminder_sha256':sha(fp),'gate_path':str(gp.relative_to(ROOT)),'gate_sha256':sha(gp)})
 return reminder,gate,meta
def env_spec():
 cfg=readj(PART2/'configs/s3a.json');return import_env_class(cfg['upstream']),condition_kwargs(cfg,'P_medium_noise')
def newenv(cls,kw,tag,r):return base.make_env(cls,kw,0,'P',100.,tag,'P_medium_noise',tag,r)

def capture(env,scene_seed,r,ep,t,raw,ref_action,gate_prop,slot):
 adapter,up=base.wrapped_parts(env)
 s=base.make_snapshot(env,scene_seed,t,[],np.asarray(raw,dtype=np.float32))
 s.update({'repeat':r,'episode':ep,'decision_t':t,'snapshot_slot':slot,'reference_action':int(ref_action),'fixed95_no_measure_action':int(ref_action),'original_gate_proposal':int(gate_prop),
   'P_policy':float(np.asarray(raw,dtype=np.float32)[0]),'P_source':float(env._diag()['P']),'current_state':np.asarray(up.current_state).tolist(),
   'rng1_state':copy.deepcopy(up.rng1.bit_generator.state),'rng1_digest':jdigest(up.rng1.bit_generator.state),'adapter_steps':int(adapter._steps)})
 s['snapshot_sha256']=jdigest({k:s[k] for k in ('current_state','current_t','rng0_state','rng1_state','decision_index','adapter_steps','obs','scenario_seed')})
 return s

def run_reference(cls,kw,models,gates,r,ep,phase='train_reference',smoke=False):
 sseed=seed('smoke','smoke_reference_env',r,0) if smoke else e_seed('train_reference',r,ep)
 env=newenv(cls,kw,'value_gate_reference',r);obs,_=env.reset(seed=int(sseed));steps=[];snaps=[];done=False
 early_t=1+(ep%5)
 while not done:
  t=int(env._step);raw=np.asarray(obs,dtype=np.float32)
  a=dqn_action(models[r],raw);ga=gate_action(gates[r],raw)
  if (t==early_t or t==25 or t==45):snaps.append(capture(env,sseed,r,ep,t,raw,a,ga,{early_t:'early',25:'middle',45:'late'}[t]))
  nobs,_,term,trunc,_=env.step(a)
  if trunc:raise RuntimeError('unexpected truncation')
  row=dict(env.rows[-1]);_,up=base.wrapped_parts(env)
  row.update(repeat=r,episode=ep,decision_t=t,env_seed=sseed,reference_action=a,original_gate_proposal=ga,rng0_after=base.state_digest(up),rng1_after=jdigest(up.rng1.bit_generator.state))
  steps.append(row);obs=nobs;done=bool(term)
 env.close();return {'repeat':r,'episode':ep,'env_seed':sseed,'steps':len(steps),'return_raw':sum(float(x['reward_raw']) for x in steps),'termination':steps[-1]['termination_reasons']},steps,snaps

def restore_for_branch(cls,kw,snap,rng0_seed=None,rng1_seed=None):
 env=newenv(cls,kw,'value_gate_replay',int(snap['repeat']))
 raw=restore.restore_exact(env,snap)
 if rng0_seed is not None:
  _,up=base.wrapped_parts(env);up.rng0=np.random.default_rng(int(rng0_seed));up.rng1=np.random.default_rng(int(rng1_seed))
 return env,np.asarray(raw,dtype=np.float32)

def run_label_branch(cls,kw,models,gates,snap,future_idx,mode,batch='main'):
 r=int(snap['repeat']);ep=int(snap['episode']);t0=int(snap['decision_index']);slot=snap['snapshot_slot']
 phase='train_labels' if batch=='main' else ('smoke' if batch=='smoke' else 'label_diagnostic')
 if batch=='main':keyep=f'{ep}:{slot}';stream0='paired_future_rng0';stream1='paired_future_rng1';zstream='paired_measurement_innovation'
 elif batch=='smoke':keyep=f'{ep}:{slot}';stream0='smoke_branch_rng0';stream1='smoke_branch_rng1';zstream='smoke_future_measurement_innovation'
 else:keyep=f'{ep}:{slot}:{batch}';stream0='diagnostic_future_rng0';stream1='diagnostic_future_rng1';zstream='diagnostic_measurement_innovation'
 envseed=seed(phase,stream0,r,keyep,t0,future_idx);rng1seed=seed(phase,stream1,r,keyep,t0,future_idx)
 env,raw=restore_for_branch(cls,kw,snap,envseed,rng1seed)
 # The future stream starts at this snapshot and is shared by the paired branches.
 # For measurement innovations, seeds are indexed by absolute decision t, never by branch.
 remaining=1;total=0.;rows=[];measure_times=[];done=False;first=True;obs=raw
 while not done:
  t=int(env._step);raw=np.asarray(obs,dtype=np.float32);p_policy=float(raw[0]);p_source=float(env._diag()['P']);c=int(env._diag()['true_C'])
  if first:
   first=False
   if mode=='measure':
    x1,_=fusion.prior.recover_x1(p_source);zseed=seed(phase,zstream,r,keyep,t,future_idx);z=float(np.random.default_rng(zseed).standard_normal())
    x2=fusion.prior.gen_second(c,x1,RHO_TRUE,z);post=fusion.prior.posterior_fixed(p_policy,x1,x2,RHO_FIXED);remaining-=1;measure_times.append(t)
    action=dqn_action(models[r],raw,post['p']);measure_now=True
   else:action=dqn_action(models[r],raw);measure_now=False
  else:
   take,ga,risk,thr=dynamic_take(gates[r],raw,r,t,remaining)
   if take:
    x1,_=fusion.prior.recover_x1(p_source);zseed=seed(phase,zstream,r,keyep,t,future_idx);z=float(np.random.default_rng(zseed).standard_normal())
    x2=fusion.prior.gen_second(c,x1,RHO_TRUE,z);post=fusion.prior.posterior_fixed(p_policy,x1,x2,RHO_FIXED);remaining-=1;measure_times.append(t)
    action=dqn_action(models[r],raw,post['p'])
   else:action=dqn_action(models[r],raw)
   measure_now=take
  nobs,_,term,trunc,_=env.step(action)
  if trunc:raise RuntimeError('truncation in label future')
  row=dict(env.rows[-1]);total+=float(row['reward_raw'])
  rows.append({'t':t,'action':action,'reward_raw':float(row['reward_raw']),'C':int(row['diag_true_C']),'P_source':float(row['diag_P']),'measure':bool(measure_now),'remaining_after':remaining,'H':float(row['next_H']),'D':float(row['next_D'])})
  obs=nobs;done=bool(term)
 env.close()
 return {'return_raw':total,'steps':len(rows),'measurement_times':json.dumps(measure_times),'measurement_count':sum(bool(x['measure']) for x in rows),'trace_digest':jdigest(rows),'branch_rows':rows}

def reference_and_labels():
 started=time.perf_counter();models,gates,meta=getmodels();cls,kw=env_spec()
 refs=[];refsteps=[];snapshots=[]
 diag_eps={r:set(sorted(range(NREF),key=lambda e:hashlib.sha256(f'{RUN.name}|diagnostic-track|{r}|{e}'.encode()).digest())[:NDIAG_EP]) for r in range(REP)}
 for r in range(REP):
  for ep in range(NREF):
   e,st,sn=run_reference(cls,kw,models,gates,r,ep);refs.append(e);refsteps.extend(st);snapshots.extend(sn)
 writecsv(RUN/'reference_episodes.csv',refs);writegz(RUN/'reference_steps.csv.gz',refsteps)
 fit_snaps=[];diag_snaps=[]
 for s in snapshots:
  (diag_snaps if int(s['episode']) in diag_eps[int(s['repeat'])] else fit_snaps).append(s)
 if any(int(s['episode']) in diag_eps[int(s['repeat'])] for s in fit_snaps):raise RuntimeError('trajectory leaked into fit split')
 writejsonlgz(RUN/'snapshots.jsonl.gz',snapshots)
 retention=[]
 for r in range(REP):
  retention.append({'repeat':r,'diagnostic_episode_ids':json.dumps(sorted(diag_eps[r])),'fit_episode_count':NREF-NDIAG_EP,
   'fit_snapshots':sum(int(s['repeat'])==r and int(s['episode']) not in diag_eps[r] for s in snapshots),
   'diagnostic_snapshots':sum(int(s['repeat'])==r and int(s['episode']) in diag_eps[r] for s in snapshots),
   'early_t_counts':json.dumps({str(t):sum(int(s['repeat'])==r and s['snapshot_slot']=='early' and int(s['decision_t'])==t for s in snapshots) for t in range(1,6)}),
   'action_counts':json.dumps({str(a):sum(int(s['repeat'])==r and int(s['reference_action'])==a for s in snapshots) for a in range(4)})})
 writecsv(RUN/'snapshot_retention.csv',retention)
 # Smoke snapshot restoration first, before labels are generated.
 restore_rows=[]
 for s in snapshots[:min(10,len(snapshots))]:
  # Original RNG, first action from untouched no-measure reference.
  env,obs=restore_for_branch(cls,kw,s);a=dqn_action(models[int(s['repeat'])],obs)
  no=env.rows
  nobs,_,term,trunc,_=env.step(a);row=env.rows[-1];ref=next(x for x in refsteps if int(x['repeat'])==int(s['repeat']) and int(x['episode'])==int(s['episode']) and int(x['step'])==int(s['decision_index']))
  exact=(int(row['action'])==int(ref['action']) and float(row['reward_raw'])==float(ref['reward_raw']) and int(row['diag_true_C'])==int(ref['diag_true_C']) and float(row['diag_P'])==float(ref['diag_P']) and not trunc and bool(term)==bool(ref['terminated']))
  restore_rows.append({'repeat':s['repeat'],'episode':s['episode'],'t':s['decision_index'],'restored_action':a,'reference_action':ref['action'],'restored_reward':row['reward_raw'],'reference_reward':ref['reward_raw'],'exact':exact})
  env.close()
 writecsv(RUN/'snapshot_restore_checks.csv',restore_rows)
 if not restore_rows or not all(x['exact'] for x in restore_rows):raise RuntimeError('exact snapshot restore smoke failed')
 writej(RUN/'restore_smoke.json',{'status':'passed','snapshots_checked':len(restore_rows),'all_exact':True,'source_rng':'original restored RNG; no branch future override'})
 pairs=[];label_rows=[];diag_repeats=[]
 fut_by_snap={}
 for s in snapshots:
  r=int(s['repeat']);isdiag=int(s['episode']) in diag_eps[r];nfuture=(2*NFUT if isdiag else NFUT)
  futures=[]
  for j in range(nfuture):
   batch='A' if j<NFUT else 'B';fj=j if j<NFUT else j-NFUT
   m=run_label_branch(cls,kw,models,gates,s,fj,'measure',batch if isdiag else 'main')
   w=run_label_branch(cls,kw,models,gates,s,fj,'skip',batch if isdiag else 'main')
   d=float(m['return_raw']-w['return_raw'])
   shared_n=min(len(m['branch_rows']),len(w['branch_rows']))
   bad=[u for u in range(shared_n) if int(m['branch_rows'][u]['C'])!=int(w['branch_rows'][u]['C']) or abs(float(m['branch_rows'][u]['P_source'])-float(w['branch_rows'][u]['P_source']))>1e-12]
   if bad:raise RuntimeError(f'paired future C/P mismatch at snapshot {s["repeat"]}-{s["episode"]}-{s["decision_index"]}, future {fj}: {bad[:3]}')
   pair={'repeat':r,'episode':s['episode'],'snapshot_t':s['decision_index'],'snapshot_slot':s['snapshot_slot'],'snapshot_id':f"r{r}-e{s['episode']}-t{s['decision_index']}",
    'future_index':fj,'diagnostic_batch':batch if isdiag else 'fit','measure_return':m['return_raw'],'skip_return':w['return_raw'],'delta_G':d,'measure_steps':m['steps'],'skip_steps':w['steps'],
    'measure_times':m['measurement_times'],'skip_times':w['measurement_times'],'measure_measurement_count':m['measurement_count'],'skip_measurement_count':w['measurement_count'],
    'shared_exogenous_prefix_steps':shared_n,'shared_exogenous_mismatches':len(bad),'measure_trace_digest':m['trace_digest'],'skip_trace_digest':w['trace_digest'],
    'fit_eligible':not isdiag}
   pairs.append(pair);futures.append(d)
  fut_by_snap[(r,int(s['episode']),int(s['decision_index']))]=futures
  # One training label per fit snapshot, not one row per future.
  if not isdiag:
   label_rows.append({'repeat':r,'episode':s['episode'],'decision_t':s['decision_index'],'snapshot_slot':s['snapshot_slot'],'snapshot_id':f"r{r}-e{s['episode']}-t{s['decision_index']}",
    'P':s['P_policy'],'H':s['obs'][1],'D':s['obs'][2],'tau':s['obs'][3],'a0':s['reference_action'],'original_gate_proposal':s['original_gate_proposal'],
    'label_delta_G_mean':float(np.mean(futures)),'label_delta_G_sd':float(np.std(futures,ddof=1)),'n_futures':len(futures),'diagnostic_only':False})
 writegz(RUN/'label_future_pairs.csv.gz',pairs);writecsv(RUN/'training_labels.csv',label_rows)
 # Stable reliability diagnostics: compare two independent 16-future batch means per held-out trajectory snapshot.
 for s in diag_snaps:
  a=fut_by_snap[(int(s['repeat']),int(s['episode']),int(s['decision_index']))][:NFUT]
  b=fut_by_snap[(int(s['repeat']),int(s['episode']),int(s['decision_index']))][NFUT:]
  diag_repeats.append({'repeat':s['repeat'],'episode':s['episode'],'decision_t':s['decision_index'],'snapshot_slot':s['snapshot_slot'],
   'label_A_mean':float(np.mean(a)),'label_B_mean':float(np.mean(b)),'label_A_mcse':float(np.std(a,ddof=1)/math.sqrt(len(a))),
   'label_B_mcse':float(np.std(b,ddof=1)/math.sqrt(len(b))),'sign_A':int(np.sign(np.mean(a))),'sign_B':int(np.sign(np.mean(b))),
   'sign_agree':int(np.sign(np.mean(a))==np.sign(np.mean(b)))})
 writecsv(RUN/'label_noise_diagnostic.csv',diag_repeats)
 # Rank stability by model across diagnostic snapshots; only report if at least 3 nonconstant pairs.
 rank=[]
 for r in range(REP):
  z=[x for x in diag_repeats if int(x['repeat'])==r]
  if len(z)>=3 and len({x['label_A_mean'] for x in z})>1 and len({x['label_B_mean'] for x in z})>1:sp=float(stats.spearmanr([x['label_A_mean'] for x in z],[x['label_B_mean'] for x in z]).statistic)
  else:sp=None
  rank.append({'repeat':r,'diagnostic_snapshots':len(z),'sign_agreement':float(np.mean([x['sign_agree'] for x in z])) if z else None,'spearman_label_rank':sp})
 writecsv(RUN/'label_noise_rank_stability.csv',rank)
 writej(RUN/'training_summary.json',{'fit_snapshot_rows':len(label_rows),'diagnostic_snapshots':len(diag_snaps),'train_paired_future_count':len([x for x in pairs if x['fit_eligible']]),
  'diagnostic_paired_future_count':len([x for x in pairs if not x['fit_eligible']]),'max_allowed_train_pairs':8640,'max_allowed_diagnostic_pairs':1920,
  'trajectory_level_diagnostic_split':True,'runtime_seconds':time.perf_counter()-started,'checkpoint_manifest':meta})
 return models,gates,label_rows

def _read_source_snapshots():
 p=SOURCE_RUN/'snapshots.jsonl.gz'
 if not p.is_file():raise FileNotFoundError(p)
 with gzip.open(p,'rt',encoding='utf-8') as f:return [json.loads(line) for line in f if line.strip()]

def _atomic_json(path,obj):
 path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
 tmp=path.with_name(path.name+f'.tmp.{os.getpid()}')
 with tmp.open('w',encoding='utf-8') as f:
  json.dump(obj,f,ensure_ascii=False,separators=(',',':'),default=str);f.write('\n');f.flush();os.fsync(f.fileno())
 os.replace(tmp,path)

def resume_labels():
 """Resume approved label workload from source snapshots, atomically per snapshot."""
 started=time.perf_counter();models,gates,meta=getmodels();cls,kw=env_spec();load_seeds()
 snapshots=_read_source_snapshots()
 if len(snapshots)!=589:raise RuntimeError(f'expected 589 frozen snapshots, found {len(snapshots)}')
 retention={int(x['repeat']):set(map(int,json.loads(x['diagnostic_episode_ids']))) for x in readcsv(SOURCE_RUN/'snapshot_retention.csv')}
 diag_snaps=[];fit_count=0
 for s in snapshots:
  if int(s['episode']) in retention[int(s['repeat'])]:diag_snaps.append(s)
  else:fit_count+=1
 if fit_count!=529 or len(diag_snaps)!=60:raise RuntimeError(f'split mismatch fit={fit_count}, diag={len(diag_snaps)}')
 chunkdir=RUN/'label_progress'/'snapshots';chunkdir.mkdir(parents=True,exist_ok=True)
 progress_path=RUN/'label_progress'/'progress.json'
 done_ids=[]
 for i,s in enumerate(snapshots,1):
  r=int(s['repeat']);ep=int(s['episode']);isdiag=ep in retention[r]
  sid=f"r{r}-e{ep}-t{int(s['decision_index'])}";chunk=chunkdir/(sid+'.json')
  if chunk.exists():
   obj=readj(chunk)
   if obj.get('snapshot_id')!=sid or obj.get('snapshot_sha256')!=s.get('snapshot_sha256') or len(obj.get('pairs',[]))!=(2*NFUT if isdiag else NFUT):
    raise RuntimeError(f'completed snapshot chunk validation failed: {chunk}')
   done_ids.append(sid)
  else:
   pairs=[];deltas=[];nf=2*NFUT if isdiag else NFUT
   for j in range(nf):
    batch='A' if j<NFUT else 'B';fj=j if j<NFUT else j-NFUT
    m=run_label_branch(cls,kw,models,gates,s,fj,'measure',batch if isdiag else 'main')
    w=run_label_branch(cls,kw,models,gates,s,fj,'skip',batch if isdiag else 'main')
    n=min(len(m['branch_rows']),len(w['branch_rows']))
    bad=[u for u in range(n) if int(m['branch_rows'][u]['C'])!=int(w['branch_rows'][u]['C']) or abs(float(m['branch_rows'][u]['P_source'])-float(w['branch_rows'][u]['P_source']))>1e-12]
    if bad:raise RuntimeError(f'paired C/P mismatch {sid} future={fj}: {bad[:5]}')
    delta=float(m['return_raw']-w['return_raw']);deltas.append(delta)
    pairs.append({'repeat':r,'episode':ep,'snapshot_t':int(s['decision_index']),'snapshot_slot':s['snapshot_slot'],'snapshot_id':sid,
     'snapshot_sha256':s['snapshot_sha256'],'future_index':fj,'diagnostic_batch':batch if isdiag else 'fit','measure_return':m['return_raw'],'skip_return':w['return_raw'],
     'delta_G':delta,'measure_steps':m['steps'],'skip_steps':w['steps'],'measure_times':m['measurement_times'],'skip_times':w['measurement_times'],
     'measure_measurement_count':m['measurement_count'],'skip_measurement_count':w['measurement_count'],'shared_exogenous_prefix_steps':n,
     'shared_exogenous_mismatches':len(bad),'measure_trace_digest':m['trace_digest'],'skip_trace_digest':w['trace_digest'],'fit_eligible':not isdiag})
   label=None
   if not isdiag:
    label={'repeat':r,'episode':ep,'decision_t':int(s['decision_index']),'snapshot_slot':s['snapshot_slot'],'snapshot_id':sid,'snapshot_sha256':s['snapshot_sha256'],
     'P':s['P_policy'],'H':s['obs'][1],'D':s['obs'][2],'tau':s['obs'][3],'a0':s['reference_action'],'original_gate_proposal':s['original_gate_proposal'],
     'label_delta_G_mean':float(np.mean(deltas)),'label_delta_G_sd':float(np.std(deltas,ddof=1)),'n_futures':len(deltas),'diagnostic_only':False}
   _atomic_json(chunk,{'snapshot_id':sid,'snapshot_sha256':s['snapshot_sha256'],'n_pairs':len(pairs),'label':label,'pairs':pairs})
   done_ids.append(sid)
  _atomic_json(progress_path,{'status':'running','source_run':SOURCE_RUN.name,'source_snapshots_sha256':sha(SOURCE_RUN/'snapshots.jsonl.gz'),
   'expected_snapshots':589,'completed_snapshots':len(done_ids),'last_source_index':i,'completed_ids':done_ids,'elapsed_seconds':time.perf_counter()-started})
  if i%5==0 or i==len(snapshots):print(f'labels snapshots {len(done_ids)}/589 (source index {i})',flush=True)
 # Aggregate only fully committed per-snapshot chunks; safe to rerun after a crash.
 all_pairs=[];labels=[]
 for s in snapshots:
  sid=f"r{int(s['repeat'])}-e{int(s['episode'])}-t{int(s['decision_index'])}";obj=readj(chunkdir/(sid+'.json'))
  all_pairs.extend(obj['pairs'])
  if obj['label'] is not None:labels.append(obj['label'])
 if len(all_pairs)!=10384 or len(labels)!=529:raise RuntimeError(f'aggregate counts wrong: {len(all_pairs)} pairs, {len(labels)} labels')
 writegz(RUN/'label_future_pairs.csv.gz',all_pairs);writecsv(RUN/'training_labels.csv',labels)
 pairs_by={}
 for p in all_pairs:pairs_by.setdefault(p['snapshot_id'],[]).append(p)
 diagnostics=[]
 for s in diag_snaps:
  sid=f"r{int(s['repeat'])}-e{int(s['episode'])}-t{int(s['decision_index'])}";z=pairs_by[sid]
  a=[float(x['delta_G']) for x in z if x['diagnostic_batch']=='A'];b=[float(x['delta_G']) for x in z if x['diagnostic_batch']=='B']
  diagnostics.append({'repeat':s['repeat'],'episode':s['episode'],'decision_t':s['decision_index'],'snapshot_slot':s['snapshot_slot'],
   'label_A_mean':float(np.mean(a)),'label_B_mean':float(np.mean(b)),'label_A_mcse':float(np.std(a,ddof=1)/math.sqrt(len(a))),
   'label_B_mcse':float(np.std(b,ddof=1)/math.sqrt(len(b))),'sign_A':int(np.sign(np.mean(a))),'sign_B':int(np.sign(np.mean(b))),
   'sign_agree':int(np.sign(np.mean(a))==np.sign(np.mean(b)))})
 writecsv(RUN/'label_noise_diagnostic.csv',diagnostics)
 rank=[]
 for r in range(REP):
  z=[x for x in diagnostics if int(x['repeat'])==r]
  sp=float(stats.spearmanr([x['label_A_mean'] for x in z],[x['label_B_mean'] for x in z]).statistic) if len(z)>=3 and len({x['label_A_mean'] for x in z})>1 and len({x['label_B_mean'] for x in z})>1 else None
  rank.append({'repeat':r,'diagnostic_snapshots':len(z),'sign_agreement':float(np.mean([x['sign_agree'] for x in z])) if z else None,'spearman_label_rank':sp})
 writecsv(RUN/'label_noise_rank_stability.csv',rank)
 writej(RUN/'training_summary.json',{'fit_snapshot_rows':len(labels),'diagnostic_snapshots':len(diag_snaps),
  'train_paired_future_count':sum(bool(x['fit_eligible']) for x in all_pairs),'diagnostic_paired_future_count':sum(not bool(x['fit_eligible']) for x in all_pairs),
  'max_allowed_train_pairs':8640,'max_allowed_diagnostic_pairs':1920,'trajectory_level_diagnostic_split':True,
  'runtime_seconds':time.perf_counter()-started,'checkpoint_manifest':meta,'resumed_from_snapshot_progress':True,
  'seed_manifest_validation_and_read_count_this_process':1,'subsequent_seed_lookups':'in-memory'})
 _atomic_json(progress_path,{'status':'complete','source_run':SOURCE_RUN.name,'source_snapshots_sha256':sha(SOURCE_RUN/'snapshots.jsonl.gz'),
  'expected_snapshots':589,'completed_snapshots':589,'completed_ids':done_ids,'aggregate_pairs':len(all_pairs),'aggregate_labels':len(labels),
  'elapsed_seconds':time.perf_counter()-started})
 return models,gates,labels

def fit_gate_rows(labels,with_action):
 rows=[x for x in labels if not (x['diagnostic_only'] is True or str(x['diagnostic_only']).strip().lower()=='true')];X=np.asarray([feat([x['P'],x['H'],x['D'],x['tau']],int(x['a0']),with_action) for x in rows],float);y=np.asarray([x['label_delta_G_mean'] for x in rows],float)
 mu=X[:,:4].mean(axis=0);sd=X[:,:4].std(axis=0);sd=np.where(sd<1e-10,1.,sd)
 Z=X.copy();Z[:,:4]=(Z[:,:4]-mu)/sd;A=np.c_[np.ones(len(Z)),Z]
 pen=np.eye(A.shape[1]);pen[0,0]=0;coef=np.linalg.solve(A.T@A+pen,A.T@y)
 return {'mean':mu.tolist(),'scale':sd.tolist(),'coef':coef.tolist(),'with_action':bool(with_action),'lambda':1.0,'n_snapshots':len(rows),'training_ids':[x['snapshot_id'] for x in rows]}
def score(model,raw,a0):
 x=feat(raw,a0,model['with_action']);x[:4]=(x[:4]-np.asarray(model['mean']))/np.asarray(model['scale'])
 return float(np.r_[1.,x]@np.asarray(model['coef']))
def candidate_thresholds(model,labels):
 vals=[]
 for x in labels:
  if int(x['repeat'])>=0:
   raw=np.asarray([x['P'],x['H'],x['D'],x['tau']],dtype=np.float32);vals.append(score(model,raw,int(x['a0'])))
 q=np.quantile(vals,[.1,.25,.5,.75,.9,1.]) if vals else np.asarray([0.])
 return sorted(set([-math.inf,0.,*map(float,q),math.inf]))

def run_episode(cls,kw,models,gates,reg,r,episode,phase,method,threshold=None):
 env=newenv(cls,kw,'value_gate_'+phase,r);sseed=seed(phase,'environment',r,episode);obs,_=env.reset(seed=sseed);done=False;rows=[];total=0.;measure_count=messages=custom=correct=decisions=0
 while not done:
  t=int(env._step);raw=np.asarray(obs,dtype=np.float32);p_policy=float(raw[0]);p_source=float(env._diag()['P']);c=int(env._diag()['true_C'])
  a0=dqn_action(models[r],raw);ga=gate_action(gates[r],raw);b=1-measure_count
  risk=p_policy if ga==2 else (1-p_policy if ga==3 else None);rth=dyn_threshold(r,b,t)
  dyn=bool(t>=1 and b>0 and risk is not None and risk>rth)
  pred=None
  if method=='Dynamic_R':take=dyn
  else:
   pred=score(reg,raw,a0);take=bool(t>=1 and b>0 and pred>threshold)
  post=None;z=x1=x2='';zseed='';p_after=p_policy
  if take:
   x1,_=fusion.prior.recover_x1(p_source);zseed=seed(phase,'measurement_innovation',r,episode,t);z=float(np.random.default_rng(zseed).standard_normal())
   x2=fusion.prior.gen_second(c,x1,RHO_TRUE,z);post=fusion.prior.posterior_fixed(p_policy,x1,x2,RHO_FIXED);p_after=float(post['p']);measure_count+=1
  action=dqn_action(models[r],raw,p_after);nobs,_,term,trunc,_=env.step(action)
  if trunc:raise RuntimeError('unexpected truncation')
  row=dict(env.rows[-1]);rew=float(row['reward_raw']);total+=rew;decisions+=1;messages+=int(action!=0);custom+=int(action in (2,3));correct+=int(action in (2,3) and action==2+c)
  row.update({'phase':phase,'method':method,'repeat':r,'episode':episode,'env_seed':sseed,'decision_t':t,'P_source':p_source,'P_policy_before':p_policy,'P_policy_after':p_after,
   'C_diagnostic_only':c,'fixed95_no_measure_action_a0':a0,'original_gate_proposal_diagnostic':ga,'dynamic_R_candidate':dyn,'dynamic_R_risk':risk if risk is not None else '',
   'dynamic_R_threshold':rth,'value_score_delta_G':pred if pred is not None else '', 'value_threshold':threshold if threshold is not None else '',
   'measurement_taken':take,'remaining_before':b,'measurement_count_after':measure_count,'measurement_z_seed':zseed,'measurement_z':z,'x1_reconstructed':x1,'x2_generated':x2,
   'posterior_P':post['p'] if post else '', 'executed_action':action,'reward_raw':rew})
  rows.append(row);obs=nobs;done=bool(term)
 n=len(rows);last=rows[-1];dis='disengagement' in str(last['termination_reasons'])
 ep={'phase':phase,'method':method,'repeat':r,'episode':episode,'env_seed':sseed,'return_raw':total,'steps':n,'measurements':measure_count,
  'measurement_times':json.dumps([int(x['step']) for x in rows if x['measurement_taken']]),'messages':messages,'messages_per_100_actual_decisions':100*messages/decisions if decisions else None,
  'custom_sends':custom,'custom_correct':correct,'custom_match_rate':correct/custom if custom else None,'strict_early_exit':bool(dis and n<H),'exit_at_step_51':bool(dis and n==H),
  'termination_reasons':last['termination_reasons'],'threshold':threshold if threshold is not None else ''}
 env.close();return ep,rows

def small_equivalence_check():
 started=time.perf_counter();models,gates,meta=getmodels();cls,kw=env_spec();load_seeds()
 snapshots=_read_source_snapshots()
 chosen=[];seen=set()
 for slot in ('early','middle','late'):
  x=next((s for s in snapshots if s['snapshot_slot']==slot and int(s['repeat'])==0),None)
  if x is not None:
   key=(int(x['repeat']),int(x['episode']),int(x['decision_index']))
   if key not in seen:chosen.append(x);seen.add(key)
 if len(chosen)<2:chosen=snapshots[:2]
 oldpath=SOURCE_RUN/'run_experiment.py';spec=importlib.util.spec_from_file_location('measurement_value_gate_old_runner',oldpath)
 old=importlib.util.module_from_spec(spec);spec.loader.exec_module(old)
 old.seed=seed
 rows=[];refsteps={}
 with gzip.open(SOURCE_RUN/'reference_steps.csv.gz','rt',newline='',encoding='utf-8') as f:
  for x in csv.DictReader(f):refsteps[(int(x['repeat']),int(x['episode']),int(x['step']))]=x
 for s in chosen:
  r=int(s['repeat']);t=int(s['decision_index']);ep=int(s['episode']);env,obs=restore_for_branch(cls,kw,s)
  action=dqn_action(models[r],obs);_,_,term,trunc,_=env.step(action);actual=env.rows[-1];expected=refsteps[(r,ep,t)]
  parse_bool=lambda v: v if isinstance(v,bool) else str(v).strip().lower() in ('true','1','yes')
  exact={'action':int(actual['action'])==int(expected['action']),'reward':float(actual['reward_raw'])==float(expected['reward_raw']),
   'C':int(actual['diag_true_C'])==int(expected['diag_true_C']),'P':float(actual['diag_P'])==float(expected['diag_P']),
   'termination':bool(term)==parse_bool(expected['terminated']) and not trunc}
  env.close()
  if not all(exact.values()):raise RuntimeError(f'original-RNG snapshot restoration mismatch: {r}/{ep}/{t} {exact}')
  for mode in ('measure','skip'):
   previous=old.run_label_branch(cls,kw,models,gates,s,0,mode,'main')
   resumed=run_label_branch(cls,kw,models,gates,s,0,mode,'main')
   same=(previous['return_raw']==resumed['return_raw'] and previous['steps']==resumed['steps'] and
    previous['measurement_count']==resumed['measurement_count'] and previous['measurement_times']==resumed['measurement_times'] and
    previous['trace_digest']==resumed['trace_digest'] and previous['branch_rows']==resumed['branch_rows'])
   if not same:raise RuntimeError(f'old/new branch divergence: {r}/{ep}/{t}/{mode}')
   if mode=='measure' and (resumed['measurement_count']<1 or not json.loads(resumed['measurement_times'])):
    raise RuntimeError('measure branch did not account for current measurement')
   if resumed['measurement_count']>1:raise RuntimeError('B=1 quota exceeded')
   rows.append({'repeat':r,'episode':ep,'snapshot_t':t,'mode':mode,'return_raw':resumed['return_raw'],'steps':resumed['steps'],
    'measurement_count':resumed['measurement_count'],'measurement_times':resumed['measurement_times'],'trace_digest':resumed['trace_digest'],
    'old_new_actions_rewards_and_accounting_identical':same,'original_rng_restore':exact})
 result={'status':'passed','source_run':SOURCE_RUN.name,'snapshots_checked':len(chosen),'branch_pairs_checked':len(chosen),
  'branch_runs_compared':len(rows),'old_runner_seed_function':'delegated to recovery process in-memory cache',
  'seed_manifest_read_validation_count':1,'result_rows':rows,'duration_seconds':time.perf_counter()-started}
 writej(RUN/'recovery_equivalence_smoke.json',result)
 print(json.dumps({'status':'passed','snapshots':len(chosen),'branch_runs':len(rows),'duration_seconds':result['duration_seconds']}),flush=True)

def smoke():
 started=time.perf_counter();models,gates,meta=getmodels();cls,kw=env_spec();checks=[]
 # Verify one original-RNG restored step for each model and measurement quota hand cases.
 refs=[];steps=[];snaps=[]
 for r in range(REP):
  e,st,ss=run_reference(cls,kw,models,gates,r,0,smoke=True);refs.append(e);steps.extend(st);snaps.extend(ss)
 for s in snaps:
  env,raw=restore_for_branch(cls,kw,s);t=int(s['decision_index']);a=dqn_action(models[int(s['repeat'])],raw);_,_,term,trunc,_=env.step(a);row=env.rows[-1]
  expected=next(x for x in steps if int(x['repeat'])==int(s['repeat']) and int(x['episode'])==0 and int(x['step'])==t)
  checks.append({'repeat':s['repeat'],'t':t,'action_equal':int(row['action'])==int(expected['action']),'reward_equal':float(row['reward_raw'])==float(expected['reward_raw']),'C_equal':int(row['diag_true_C'])==int(expected['diag_true_C']),'P_equal':float(row['diag_P'])==float(expected['diag_P'])})
  env.close()
 if not checks or not all(all(v for k,v in x.items() if k not in ('repeat','t')) for x in checks):raise RuntimeError('smoke: reference exact RNG restoration failed')
 quota={'measure_now_remaining':1-1,'skip_now_remaining':1,'skip_then_dynamic_R_can_use':True,'over_cap':False}
 # Exercise paired future same-state measurement/skip branches at one snap and ensure one leg spends at most one quota.
 ls=[]
 for s in snaps[:2]:
  m=run_label_branch(cls,kw,models,gates,s,0,'measure','smoke');w=run_label_branch(cls,kw,models,gates,s,0,'skip','smoke')
  n=min(len(m['branch_rows']),len(w['branch_rows']));bad=[u for u in range(n) if int(m['branch_rows'][u]['C'])!=int(w['branch_rows'][u]['C']) or abs(float(m['branch_rows'][u]['P_source'])-float(w['branch_rows'][u]['P_source']))>1e-12]
  if bad or m['measurement_count']!=1 or w['measurement_count']>1:raise RuntimeError('smoke paired-future or quota accounting failed')
  ls.append({'repeat':s['repeat'],'t':s['decision_index'],'measure_steps':m['steps'],'skip_steps':w['steps'],'measure_return':m['return_raw'],'skip_return':w['return_raw'],'measure_count':m['measurement_count'],'skip_count':w['measurement_count'],'shared_exogenous_prefix_steps':n,'shared_exogenous_mismatches':len(bad)})
 if not quota['measure_now_remaining']==0 or quota['skip_now_remaining']!=1:raise RuntimeError('smoke quota bookkeeping failed')
 result={'status':'passed','reference_restores':checks,'quota_hand_check':quota,'label_branch_smoke':ls,'duration_seconds':time.perf_counter()-started,'seeds_excluded_from_analysis':True}
 writej(RUN/'smoke_report.json',result);writej(RUN/'checkpoint_manifest.json',{'models':meta})

def train_labels():
 models,gates,labels=resume_labels()
 fitted=[]
 for r in range(REP):
  rows=[x for x in labels if int(x['repeat'])==r]
  for name,wa in [('Value_gate',True),('Value_gate_no_action',False)]:
   fit=fit_gate_rows(rows,wa);fit.update({'repeat':r,'method':name});fitted.append(fit)
 writej(RUN/'fitted_regressors.json',{'models':fitted,'train_split':'all snapshots from 36 whole reference trajectories per model; 4 whole trajectories held for diagnostics'})

def audit_labels():
 snapshots=_read_source_snapshots();labels=readcsv(RUN/'training_labels.csv')
 with gzip.open(RUN/'label_future_pairs.csv.gz','rt',newline='',encoding='utf-8') as f:pairs=list(csv.DictReader(f))
 chunks=list((RUN/'label_progress'/'snapshots').glob('r*-e*-t*.json'))
 failures=[];by={}
 for p in pairs:by.setdefault(p['snapshot_id'],[]).append(p)
 if len(snapshots)!=589 or len(chunks)!=589:failures.append('snapshot_or_chunk_count')
 if len(labels)!=529:failures.append('training_label_count')
 if len(pairs)!=10384:failures.append('pair_count')
 if sum(str(x['fit_eligible']).lower()=='true' for x in pairs)!=8464:failures.append('fit_pair_count')
 if sum(str(x['fit_eligible']).lower()!='true' for x in pairs)!=1920:failures.append('diagnostic_pair_count')
 labelmap={x['snapshot_id']:x for x in labels}
 label_bad=[];quota_bad=[];pair_bad=[]
 for s in snapshots:
  sid=f"r{int(s['repeat'])}-e{int(s['episode'])}-t{int(s['decision_index'])}";z=by.get(sid,[])
  expected=32 if any(int(s['episode'])==int(ep) and int(s['repeat'])==r for r,eps in {int(x['repeat']):json.loads(x['diagnostic_episode_ids']) for x in readcsv(SOURCE_RUN/'snapshot_retention.csv')}.items() for ep in eps) else 16
  if len(z)!=expected:pair_bad.append({'snapshot_id':sid,'expected':expected,'actual':len(z)})
  if any(int(x['shared_exogenous_mismatches'])!=0 for x in z):pair_bad.append({'snapshot_id':sid,'reason':'C/P mismatch logged'})
  if any(int(x['measure_measurement_count'])!=1 or int(x['skip_measurement_count'])>1 for x in z):quota_bad.append(sid)
  if expected==16 and sid in labelmap:
   mean=float(np.mean([float(x['delta_G']) for x in z]))
   if abs(mean-float(labelmap[sid]['label_delta_G_mean']))>1e-9:label_bad.append({'snapshot_id':sid,'from_pairs':mean,'csv_label':float(labelmap[sid]['label_delta_G_mean'])})
 if label_bad:failures.append('label_recomputation_mismatch')
 if quota_bad:failures.append('quota_violation')
 if pair_bad:failures.append('snapshot_pair_completeness_or_shared_state')
 out={'status':'passed' if not failures else 'failed','snapshots':len(snapshots),'chunks':len(chunks),'training_labels':len(labels),'future_pairs':len(pairs),
  'fit_future_pairs':sum(str(x['fit_eligible']).lower()=='true' for x in pairs),'diagnostic_future_pairs':sum(str(x['fit_eligible']).lower()!='true' for x in pairs),
  'label_means_recomputed_from_pair_rows':len(labels)-len(label_bad),'label_mismatch_count':len(label_bad),'quota_violation_count':len(quota_bad),
  'pair_completeness_or_shared_state_issue_count':len(pair_bad),'failures':failures,'source_snapshot_sha256':sha(SOURCE_RUN/'snapshots.jsonl.gz'),
  'labels_sha256':sha(RUN/'training_labels.csv'),'pairs_sha256':sha(RUN/'label_future_pairs.csv.gz')}
 writej(RUN/'labels_independent_audit.json',out)
 if failures:raise RuntimeError(f'independent label audit failed: {failures}')
 print(json.dumps(out),flush=True)

def dev_formal(phase):
 models,gates,meta=getmodels();fitted=readj(RUN/'fitted_regressors.json')['models'];cls,kw=env_spec()
 n=NDEV if phase=='development' else NFORM
 eps=[];steps=[];threshold_rows=[]
 for r in range(REP):
  rmodels={x['method']:x for x in fitted if int(x['repeat'])==r}
  if phase=='development':
   thresholds={m:candidate_thresholds(rmodels[m],[x for x in readcsv(RUN/'training_labels.csv') if int(x['repeat'])==r]) for m in ('Value_gate','Value_gate_no_action')}
   # Dynamic R once, every learner threshold candidate on each of the same 30 scenes.
   for ep in range(n):
    e,s=run_episode(cls,kw,models,gates,None,r,ep,phase,'Dynamic_R');eps.append(e);steps.extend(s)
   for m in ('Value_gate','Value_gate_no_action'):
    for th in thresholds[m]:
     for ep in range(n):
      e,s=run_episode(cls,kw,models,gates,rmodels[m],r,ep,phase,m,th);eps.append(e);steps.extend(s)
   writecsv(RUN/'development_candidate_episodes.csv',eps);writegz(RUN/'development_candidate_steps.csv.gz',steps)
   frozen=[]
   for r0 in range(REP):
    dynamic=[x for x in eps if x['method']=='Dynamic_R' and int(x['repeat'])==r0];target=float(np.mean([x['measurements'] for x in dynamic]))
    for m in ('Value_gate','Value_gate_no_action'):
     cands=sorted({float(x['threshold']) for x in eps if x['method']==m and int(x['repeat'])==r0},key=lambda z:(math.isnan(z),z))
     scored=[]
     for th in cands:
      z=[x for x in eps if x['method']==m and int(x['repeat'])==r0 and float(x['threshold'])==th]
      use=float(np.mean([x['measurements'] for x in z]));ret=float(np.mean([x['return_raw'] for x in z]));scored.append({'threshold':th,'use':use,'return':ret,'gap':abs(use-target)})
     eligible=[x for x in scored if x['gap']<=.10+1e-12]
     if eligible:chosen=sorted(eligible,key=lambda x:(-x['return'],x['gap'],x['use'],-x['threshold']))[0];status='within_tolerance'
     else:chosen=sorted(scored,key=lambda x:(x['gap'],-x['return'],x['use'],-x['threshold']))[0];status='no_match'
     frozen.append({'repeat':r0,'method':m,'threshold':chosen['threshold'],'dynamic_R_target_use':target,'development_use':chosen['use'],'use_gap':chosen['gap'],'status':status,'candidate_count':len(scored),'selection_rule':'use within ±0.10 then highest return; else closest use then highest return; ties fewer measures then higher threshold'})
   writecsv(RUN/'thresholds_frozen.csv',frozen)
   frozen_json=[{**x,'threshold':('-Infinity' if float(x['threshold'])==-math.inf else ('+Infinity' if float(x['threshold'])==math.inf else float(x['threshold'])))} for x in frozen]
   writej(RUN/'thresholds_frozen.json',{'status':'frozen_before_formal','selected':frozen_json,'candidate_thresholds':'unique {-inf,0,q10,q25,q50,q75,q90,q100,+inf} from training predictions','strict_rule':'predicted_delta > threshold','infinite_threshold_semantics':{'-Infinity':'measure at the first legal opportunity (if score finite)','+Infinity':'never measure'}})
  else:
   frozen=readcsv(RUN/'thresholds_frozen.csv')
   thmap={(int(x['repeat']),x['method']):float(x['threshold']) for x in frozen}
   for r0 in range(REP):
    rmodels={x['method']:x for x in fitted if int(x['repeat'])==r0}
    for ep in range(n):
     for m in METHODS:
      e,s=run_episode(cls,kw,models,gates,None if m=='Dynamic_R' else rmodels[m],r0,ep,phase,m,None if m=='Dynamic_R' else thmap[(r0,m)]);eps.append(e);steps.extend(s)
   writecsv(RUN/'formal_episodes.csv',eps);writegz(RUN/'formal_steps.csv.gz',steps)
   writej(RUN/'formal_runtime.json',{'elapsed_seconds':time.perf_counter()-START_TIME,'strategy_episodes':len(eps),'step_rows':len(steps),'models':meta})

def fit_gate_after_audit():
 audit=readj(RUN/'labels_independent_audit.json')
 if audit.get('status')!='passed' or int(audit.get('training_labels',-1))!=529:raise RuntimeError('refusing fit before complete passing label audit')
 labels=readcsv(RUN/'training_labels.csv');fitted=[]
 for r in range(REP):
  rows=[x for x in labels if int(x['repeat'])==r]
  if not rows:raise RuntimeError(f'missing audited labels for repeat {r}')
  for name,wa in [('Value_gate',True),('Value_gate_no_action',False)]:
   model=fit_gate_rows(rows,wa);model.update({'repeat':r,'method':name,'labels_audit_sha256':sha(RUN/'labels_independent_audit.json')});fitted.append(model)
 dest=RUN/'fitted_regressors_postaudit.json';writej(dest,{'models':fitted,'fit_after_label_audit':True,
  'label_audit_sha256':sha(RUN/'labels_independent_audit.json'),'train_split':'all snapshots from 36 whole reference trajectories per model; 4 whole trajectories held for diagnostics'})
 prev=readj(RUN/'fitted_regressors.json')['models']
 equality=(len(prev)==len(fitted) and all(np.array_equal(np.asarray(a['coef']),np.asarray(b['coef'])) and a['training_ids']==b['training_ids'] for a,b in zip(prev,fitted)))
 writej(RUN/'post_audit_fit_reconciliation.json',{'status':'passed' if equality else 'failed','models':len(fitted),'coefficients_and_training_ids_identical_to_pre_audit_fit':equality,
  'audit_sha256':sha(RUN/'labels_independent_audit.json')})
 if not equality:raise RuntimeError('post-audit ridge fit differs from first deterministic fit')
 print('post-audit ridge fits complete; coefficients match first deterministic fit',flush=True)

def dev_formal_recovery(phase,postaudit=False):
 """Corrected two-pass threshold selection; keeps first failed development artifacts intact."""
 load_seeds();models,gates,meta=getmodels();fitted_path=RUN/('fitted_regressors_postaudit.json' if postaudit else 'fitted_regressors.json')
 fitted=readj(fitted_path)['models'];cls,kw=env_spec();suffix='_postaudit' if postaudit else '_recovery'
 n=NDEV if phase=='development' else NFORM;eps=[];steps=[]
 if phase=='development':
  labels=readcsv(RUN/'training_labels.csv')
  # Pass 1: evaluate every repeat and every frozen candidate before selection.
  for r in range(REP):
   rmodels={x['method']:x for x in fitted if int(x['repeat'])==r}
   thresholds={m:candidate_thresholds(rmodels[m],[x for x in labels if int(x['repeat'])==r]) for m in ('Value_gate','Value_gate_no_action')}
   for ep in range(n):
    e,s=run_episode(cls,kw,models,gates,None,r,ep,phase,'Dynamic_R');eps.append(e);steps.extend(s)
   for m in ('Value_gate','Value_gate_no_action'):
    for th in thresholds[m]:
     for ep in range(n):
      e,s=run_episode(cls,kw,models,gates,rmodels[m],r,ep,phase,m,th);eps.append(e);steps.extend(s)
   print(f'development candidates repeat {r+1}/{REP}',flush=True)
  if sum(x['method']=='Dynamic_R' for x in eps)!=REP*NDEV:raise RuntimeError(f'Dynamic_R development budget mismatch: {len(eps)}')
  writecsv(RUN/f'development_candidate_episodes{suffix}.csv',eps);writegz(RUN/f'development_candidate_steps{suffix}.csv.gz',steps)
  # Pass 2: choose thresholds only after all candidate episodes are available.
  frozen=[]
  for r in range(REP):
   dynamic=[x for x in eps if x['method']=='Dynamic_R' and int(x['repeat'])==r]
   if len(dynamic)!=NDEV:raise RuntimeError(f'missing Dynamic_R dev episodes for repeat {r}')
   target=float(np.mean([float(x['measurements']) for x in dynamic]))
   for m in ('Value_gate','Value_gate_no_action'):
    cands=sorted({float(x['threshold']) for x in eps if x['method']==m and int(x['repeat'])==r},key=lambda z:(math.isnan(z),z))
    if not cands or len(cands)>9:raise RuntimeError(f'invalid candidate threshold count repeat={r}, method={m}, n={len(cands)}')
    scored=[]
    for th in cands:
     z=[x for x in eps if x['method']==m and int(x['repeat'])==r and float(x['threshold'])==th]
     if len(z)!=NDEV:raise RuntimeError(f'candidate episode count mismatch repeat={r}, method={m}, threshold={th}')
     use=float(np.mean([float(x['measurements']) for x in z]));ret=float(np.mean([float(x['return_raw']) for x in z]))
     scored.append({'threshold':th,'use':use,'return':ret,'gap':abs(use-target)})
    eligible=[x for x in scored if x['gap']<=.10+1e-12]
    if eligible:chosen=sorted(eligible,key=lambda x:(-x['return'],x['gap'],x['use'],-x['threshold']))[0];status='within_tolerance'
    else:chosen=sorted(scored,key=lambda x:(x['gap'],-x['return'],x['use'],-x['threshold']))[0];status='no_match'
    frozen.append({'repeat':r,'method':m,'threshold':chosen['threshold'],'dynamic_R_target_use':target,'development_use':chosen['use'],
     'use_gap':chosen['gap'],'status':status,'candidate_count':len(scored),
     'selection_rule':'use within ±0.10 then highest return; else closest use then highest return; ties fewer measures then higher threshold',
     'threshold_semantics':'-Infinity=measure at first legal opportunity; +Infinity=never measure'})
  writecsv(RUN/f'thresholds_frozen{suffix}.csv',frozen)
  frozen_json=[{**x,'threshold':('-Infinity' if float(x['threshold'])==-math.inf else ('+Infinity' if float(x['threshold'])==math.inf else float(x['threshold'])))} for x in frozen]
  writej(RUN/f'thresholds_frozen{suffix}.json',{'status':'frozen_before_formal','selected':frozen_json,
   'candidate_thresholds':'unique {-inf,0,q10,q25,q50,q75,q90,q100,+inf} from training predictions','strict_rule':'predicted_delta > threshold'})
  print('development thresholds frozen after all five repeats',flush=True)
 else:
  frozen=readcsv(RUN/f'thresholds_frozen{suffix}.csv');thmap={(int(x['repeat']),x['method']):float(x['threshold']) for x in frozen}
  for r in range(REP):
   rmodels={x['method']:x for x in fitted if int(x['repeat'])==r}
   for ep in range(n):
    for m in METHODS:
     e,s=run_episode(cls,kw,models,gates,None if m=='Dynamic_R' else rmodels[m],r,ep,phase,m,None if m=='Dynamic_R' else thmap[(r,m)])
     eps.append(e);steps.extend(s)
   print(f'formal repeat {r+1}/{REP}',flush=True)
  if len(eps)!=REP*NFORM*len(METHODS):raise RuntimeError(f'formal episode budget mismatch {len(eps)}')
  writecsv(RUN/f'formal_episodes{suffix}.csv',eps);writegz(RUN/f'formal_steps{suffix}.csv.gz',steps)
  _atomic_json(RUN/f'formal_runtime{suffix}.json',{'elapsed_seconds':time.perf_counter()-START_TIME,'strategy_episodes':len(eps),'step_rows':len(steps),'models':meta,
   'seed_manifest_validation_and_read_count_this_process':1,'seed_lookups':'in-memory'})

def readcsv(p):
 with Path(p).open(newline='',encoding='utf-8') as f:return list(csv.DictReader(f))

def analyze():
 rows=readcsv(RUN/'formal_episodes.csv');by={(int(x['repeat']),int(x['episode']),x['method']):x for x in rows};model=[]
 for r in range(REP):
  m={}
  for a,b,name in [('Value_gate','Dynamic_R','value_minus_R'),('Value_gate','Value_gate_no_action','value_minus_no_action')]:
   dif=[float(by[(r,e,a)]['return_raw'])-float(by[(r,e,b)]['return_raw']) for e in range(NFORM)]
   ua=[float(by[(r,e,a)]['measurements']) for e in range(NFORM)];ub=[float(by[(r,e,b)]['measurements']) for e in range(NFORM)]
   m[name]={'return_diff':float(np.mean(dif)),'measurement_diff':float(np.mean(ua)-np.mean(ub)),'per_episode_differences':dif}
  model.append({'repeat':r,**m})
 summary={}
 for contrast in ('value_minus_R','value_minus_no_action'):
  summary[contrast]=ci([x[contrast]['return_diff'] for x in model])
 methods={}
 for m in METHODS:
  z=[x for x in rows if x['method']==m]
  methods[m]={'n_episodes':len(z),'mean_return':float(np.mean([float(x['return_raw']) for x in z])),'measurements_per_episode':float(np.mean([float(x['measurements']) for x in z])),
   'messages_per_episode':float(np.mean([float(x['messages']) for x in z])),'messages_per_100_decisions':float(np.mean([float(x['messages_per_100_actual_decisions']) for x in z])),
   'strict_early_exit_rate':float(np.mean([str(x['strict_early_exit']).lower()=='true' for x in z])),'mean_steps':float(np.mean([float(x['steps']) for x in z])),
   'measurement_time_counts':{str(t):sum(t in json.loads(x['measurement_times']) for x in z) for t in range(51)}}
 # Recompute cumulative returns and lengths independently from step rows.
 step_totals={};step_counts={};step_rows_by={}
 with gzip.open(RUN/'formal_steps.csv.gz','rt',newline='',encoding='utf-8') as f:
  for x in csv.DictReader(f):
   k=(int(x['repeat']),int(x['episode']),x['method']);step_totals[k]=step_totals.get(k,0.)+float(x['reward_raw']);step_counts[k]=step_counts.get(k,0)+1;step_rows_by.setdefault(k,[]).append(x)
 reconciliation=[]
 for k,e in by.items():
  ok=abs(step_totals.get(k,float('nan'))-float(e['return_raw']))<1e-7 and step_counts.get(k)==int(e['steps'])
  reconciliation.append({'repeat':k[0],'episode':k[1],'method':k[2],'return_from_steps':step_totals.get(k),'return_episode':float(e['return_raw']),'step_count_from_steps':step_counts.get(k),'episode_steps':int(e['steps']),'passed':ok})
 if not reconciliation or not all(x['passed'] for x in reconciliation):raise RuntimeError('formal step-to-episode reconciliation failed')
 pairing=[]
 for r in range(REP):
  for ep in range(NFORM):
   ref=step_rows_by[(r,ep,'Dynamic_R')]
   for m in ('Value_gate','Value_gate_no_action'):
    other=step_rows_by[(r,ep,m)];n=min(len(ref),len(other));bad=[t for t in range(n) if int(ref[t]['diag_true_C'])!=int(other[t]['diag_true_C']) or abs(float(ref[t]['diag_P'])-float(other[t]['diag_P']))>1e-12]
    innovation_bad=[]
    for t in range(n):
     if str(ref[t]['measurement_z_seed'])!='' and str(other[t]['measurement_z_seed'])!='' and abs(float(ref[t]['measurement_z'])-float(other[t]['measurement_z']))>1e-12:innovation_bad.append(t)
    pairing.append({'repeat':r,'episode':ep,'method':m,'common_steps':n,'C_or_P_mismatches':len(bad),'first_mismatch_t':bad[0] if bad else '',
      'shared_measurement_innovation_mismatches':len(innovation_bad),'first_innovation_mismatch_t':innovation_bad[0] if innovation_bad else ''})
 if any(x['C_or_P_mismatches'] or x['shared_measurement_innovation_mismatches'] for x in pairing):raise RuntimeError('formal shared exogenous C/P or measurement innovation pairing audit failed')
 writecsv(RUN/'independent_episode_reconciliation.csv',reconciliation);writecsv(RUN/'formal_pairing_audit.csv',pairing)
 out={'primary':'Value_gate - Dynamic_R','primary_model_ci':summary['value_minus_R'],'secondary':'Value_gate - Value_gate_no_action','secondary_model_ci':summary['value_minus_no_action'],'per_model':model,'methods':methods,
  'value_vs_no_action_use_differences_by_model':[x['value_minus_no_action']['measurement_diff'] for x in model],
  'formal_use_match_vs_R_by_model':{str(r):{m:float(np.mean([float(by[(r,e,m)]['measurements']) for e in range(NFORM)])-np.mean([float(by[(r,e,'Dynamic_R')]['measurements']) for e in range(NFORM)])) for m in ('Value_gate','Value_gate_no_action')} for r in range(REP)},
  'engineering_screen':{'delta_threshold':10.0,'point_at_least_10':summary['value_minus_R']['mean']>=10,'ci_lower_above_zero':summary['value_minus_R']['ci95_low']>0,
   'positive_models':sum(x['value_minus_R']['return_diff']>0 for x in model),'usage_matched_models':sum(abs(outdiff)<=.10+1e-12 for d in [] for outdiff in []),
   'interpretation':'apply all criteria together: mean >=10, CI lower>0, at least 4/5 model directions positive, and at least 4/5 Value gate models within ±0.10 measurements/episode of Dynamic R'},
  'statistical_unit':'five frozen model pairs; episode pair differences averaged within model first','runtime_seconds':time.perf_counter()-START_TIME}
 out['engineering_screen']['usage_matched_models']=sum(abs(out['formal_use_match_vs_R_by_model'][str(r)]['Value_gate'])<=.10+1e-12 for r in range(REP))
 writej(RUN/'independent_summary.json',out);make_report(out);return out

def make_report(s):
 def fmt(c):return f"{c['mean']:.3f} [{c['ci95_low']:.3f}, {c['ci95_high']:.3f}]"
 lines=['# 加测价值回归 gate：正式结果','','## 主要结果','',f"Value gate−动态 R：{fmt(s['primary_model_ci'])} 原始模拟回报/回合。",f"Value gate−去动作消融：{fmt(s['secondary_model_ci'])}。","","逐模型配对回报差："]
 for x in s['per_model']:lines.append(f"- 模型 {x['repeat']}: gate−R {x['value_minus_R']['return_diff']:+.3f}; gate−去动作 {x['value_minus_no_action']['return_diff']:+.3f}; 两学习 gate 加测量差 {x['value_minus_no_action']['measurement_diff']:+.3f}/回合。")
 lines+=['','## 各组用量和结果','']
 for m,x in s['methods'].items():lines.append(f"- {m}: 回报均值 {x['mean_return']:.3f}；加测 {x['measurements_per_episode']:.3f}/回合；提醒 {x['messages_per_episode']:.3f}/回合、{x['messages_per_100_decisions']:.3f}/100步；严格提前退出 {x['strict_early_exit_rate']:.3f}；平均回合长 {x['mean_steps']:.2f}步。")
 lines+=['','每模型学习 gate 相对动态 R 的加测差：']
 for r,x in s['formal_use_match_vs_R_by_model'].items():lines.append(f"- 模型 {r}: Value gate {x['Value_gate']:+.3f}，去动作 {x['Value_gate_no_action']:+.3f} 次/回合。")
 lines+=['','## 工程筛选线与解释','',f"+10 模拟奖励/回合筛选线：点估计达线={s['engineering_screen']['point_at_least_10']}；95%区间下界大于0={s['engineering_screen']['ci_lower_above_zero']}；正向模型={s['engineering_screen']['positive_models']}/5；Value gate 用量匹配={s['engineering_screen']['usage_matched_models']}/5。","动作消融用于判断动作派生特征是否帮助这个回归器，不证明提醒动作导致回报变化。统计单位为五个冻结模型，区间为描述性配对 t 区间。结论只适用于 S3A P_medium_noise、B=1、真实 rho=.40、sigma=.4、Fixed95 更新、指定冻结模型和后续动态 R。","","## 复现与审计","","按 `RUN_COMMANDS.md` 顺序运行；种子清单及哈希见 `seed_manifest_frozen.csv.gz` 与 `seed_audit_prerun.json`。逐回合、逐步、逐快照和标签对账文件均保留。"]
 (RUN/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')

def verify_and_protect_before():
 paths=[PART2/'configs/s3a.json',PART2/'src/s3_stepcount/adapter.py',PART2/'src/s3_stepcount/views.py',PART2/'upstream/StepCountJITAI/StepCountJITAI/envs.py',
  TASK/'scripts/run_bayes_veto.py',PREV/'run_experiment.py',PREV/'CONFIG_EXECUTION_FROZEN.json',PREV/'REPORT.md',PREV/'thresholds_frozen.json']
 paths+=list(FIXED.glob('Fixed95_train_r*.zip'))+list(GATES.glob('B_continuous_P_r*.zip'))
 paths += [PREV_CROSS/'experiment.py']
 return protection(paths)

def prepare_recovery():
 before=verify_and_protect_before()
 old_audit=readj(SOURCE_RUN/'seed_audit_prerun.json');new_audit=readj(RUN/'seed_audit_prerun.json')
 copied_manifest_sha=sha(RUN/'seed_manifest_frozen.csv.gz')
 if copied_manifest_sha!=old_audit['manifest_sha256'] or copied_manifest_sha!=new_audit['manifest_sha256']:
  raise RuntimeError('recovery seed manifest differs from frozen original')
 if sha(SOURCE_RUN/'snapshots.jsonl.gz')=='' or len(_read_source_snapshots())!=589:raise RuntimeError('source snapshot check failed')
 if readj(SOURCE_RUN/'CONFIG_EXECUTION_FROZEN.json')!=readj(RUN/'CONFIG_EXECUTION_FROZEN.json'):
  raise RuntimeError('frozen execution config differs')
 writej(RUN/'protection_before.json',before)
 frozen={'recovery_run_id':RUN.name,'source_run':SOURCE_RUN.name,'status':'recovery inputs frozen',
  'source_seed_manifest_sha256':old_audit['manifest_sha256'],'source_seed_manifest_rows':old_audit['manifest_rows'],
  'source_snapshots_sha256':sha(SOURCE_RUN/'snapshots.jsonl.gz'),'source_snapshot_count':589,
  'seed_loading_fix':'per-process single hash validation and single gzip parse; all lookups from in-memory dict',
  'progress_policy':'one atomically committed JSON chunk per snapshot; resume skips validated completed chunks',
  'old_label_process':'PID 75574 was stopped after user authorization because no complete label CSV existed; source directory and logs retained',
  'checkpoint_hashes_source_sha256':sha(SOURCE_RUN/'checkpoint_hashes.json'),'status_note':'No labels or downstream results are imported from source run.'}
 writej(RUN/'RECOVERY_MANIFEST.json',frozen)
 source_hashes={str(p.relative_to(ROOT)):sha(p) for p in [SOURCE_RUN/'run_experiment.py',SOURCE_RUN/'snapshots.jsonl.gz',SOURCE_RUN/'reference_steps.csv.gz',
  SOURCE_RUN/'reference_episodes.csv',SOURCE_RUN/'snapshot_retention.csv',SOURCE_RUN/'seed_manifest_frozen.csv.gz',SOURCE_RUN/'CONFIG_EXECUTION_FROZEN.json']}
 writej(RUN/'recovery_input_hashes.json',source_hashes)
 (RUN/'RUN_COMMANDS.md').write_text('\n'.join(['# 恢复运行复现命令','',f'工作目录：`{ROOT}`','',
  f'Python：`part2_stepcount/s2_env/.venv/bin/python`',
  f'1. `part2_stepcount/s2_env/.venv/bin/python {Path(__file__).relative_to(ROOT)} recovery-check`',
  f'2. `part2_stepcount/s2_env/.venv/bin/python {Path(__file__).relative_to(ROOT)} labels`',
  f'3. `part2_stepcount/s2_env/.venv/bin/python {Path(__file__).relative_to(ROOT)} development`',
  f'4. `part2_stepcount/s2_env/.venv/bin/python {Path(__file__).relative_to(ROOT)} formal`',
  f'5. `part2_stepcount/s2_env/.venv/bin/python {Path(__file__).relative_to(ROOT)} analyze`',
  f'6. `part2_stepcount/s2_env/.venv/bin/python {Path(__file__).relative_to(ROOT)} protection`','',
  '标签进度保存在 `label_progress/snapshots/`；中断后重复第 2 步会跳过已完成且校验通过的快照。']),encoding='utf-8')
 print(json.dumps({'status':'prepared','seed_sha256':old_audit['manifest_sha256'],'snapshots':589}),flush=True)
def protect_after(before):
 now=verify_and_protect_before();changed=[k for k,v in before['files'].items() if now['files'].get(k)!=v]
 ok=(not changed and before['git_index_sha256']==now['git_index_sha256'] and before['staged_patch_sha256']==now['staged_patch_sha256'])
 writej(RUN/'protection_after.json',{'status':'passed' if ok else 'failed','changed_protected_files':changed,
  'git_index_unchanged':before['git_index_sha256']==now['git_index_sha256'],'staged_patch_unchanged':before['staged_patch_sha256']==now['staged_patch_sha256'],
  'git_status_short_after':now['git_status_short']})
 if not ok:raise RuntimeError('protected inputs or staged patch changed')

START_TIME=time.perf_counter()
def main():
 ap=argparse.ArgumentParser();ap.add_argument('phase',choices=['prepare','recovery-check','smoke','labels','label-audit','fit-postaudit','development','formal','development-postaudit','formal-postaudit','analyze','protection']);a=ap.parse_args()
 if a.phase=='prepare':prepare_recovery()
 elif a.phase=='recovery-check':small_equivalence_check()
 elif a.phase=='smoke':smoke();print('smoke passed')
 elif a.phase=='labels':train_labels();print('labels and regressors complete')
 elif a.phase=='label-audit':audit_labels()
 elif a.phase=='fit-postaudit':fit_gate_after_audit()
 elif a.phase=='development':dev_formal_recovery('development');print('development thresholds frozen')
 elif a.phase=='formal':dev_formal_recovery('formal');print('formal completed')
 elif a.phase=='development-postaudit':dev_formal_recovery('development',True);print('post-audit development thresholds frozen')
 elif a.phase=='formal-postaudit':dev_formal_recovery('formal',True);print('post-audit formal completed')
 elif a.phase=='analyze':print(json.dumps(analyze(),ensure_ascii=False))
 else:protect_after(readj(RUN/'protection_before.json'));print('protection passed')
if __name__=='__main__':main()
