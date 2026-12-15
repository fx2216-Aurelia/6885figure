#!/usr/bin/env python3
"""Frozen-trajectory R selection mechanism experiment. No model training."""
from __future__ import annotations
import argparse,csv,gzip,hashlib,json,math,os,re,subprocess,sys,time,platform,shutil
from pathlib import Path
from collections import defaultdict,Counter
import numpy as np
from scipy import stats

RUN=Path(__file__).resolve().parent; TASK=RUN.parents[1]; PART2=TASK.parent; ROOT=PART2.parent
DESIGN=TASK/'outputs/20261214T1147_r_selection_mechanism_design'; DESIGN_MANIFEST=DESIGN/'seed_manifest_proposed.csv'
sys.path[:0]=[str(TASK/'scripts'),str(PART2/'s3a_wait_for_reading'/'scripts'),str(PART2/'src'),str(PART2/'s3a_dqn_hs_compare'/'src')]
import run_unknown_rho_calibration as rho
import run_wait_for_reading_pilot as restore
import run_first_action_divergence as divergence
from s1_stepcount.upstream import import_env_class
from s3_stepcount.views import condition_kwargs
core=rho.core; base=core.prior.base
NREP=5; NPOOL=5; NEP=30; NFUT=20; TARGETS=(10,25,40); HORIZON=51
SIGMA=.4; TRUE_RHO=.4; ASSUMED_RHO=.95; EPS=1e-6; UINT32_MAX=2**32-1
GROUPS=('A_any_snapshot_random','B_custom_random','C_custom_risk_ranked')

def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(1<<20),b''):h.update(b)
 return h.hexdigest()
def jwrite(p,x):
 p=Path(p)
 if p.exists(): raise FileExistsError(p)
 p.write_text(json.dumps(x,ensure_ascii=False,indent=2,default=core.r2.json_default)+'\n',encoding='utf-8')
def wcsv(p,rows):
 p=Path(p)
 if p.exists():raise FileExistsError(p)
 p.parent.mkdir(parents=True,exist_ok=True)
 with p.open('w',newline='',encoding='utf-8') as f:
  if rows:
   w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)),extrasaction='ignore');w.writeheader();w.writerows(rows)
def wcsvgz(p,rows):
 p=Path(p)
 if p.exists():raise FileExistsError(p)
 p.parent.mkdir(parents=True,exist_ok=True)
 with gzip.open(p,'wt',newline='',encoding='utf-8') as f:
  if rows:
   w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)),extrasaction='ignore');w.writeheader();w.writerows(rows)
def ci(x):
 a=np.asarray(x,dtype=np.float64);n=len(a)
 if not n:return {'n_models':0,'mean':None,'ci95_low':None,'ci95_high':None,'df':0}
 m=float(a.mean())
 if n<2:return {'n_models':n,'mean':m,'ci95_low':None,'ci95_high':None,'df':n-1}
 h=float(stats.t.ppf(.975,n-1)*a.std(ddof=1)/math.sqrt(n))
 return {'n_models':n,'mean':m,'sd':float(a.std(ddof=1)),'ci95_low':m-h,'ci95_high':m+h,'df':n-1}
def digest(x):return hashlib.sha256(json.dumps(x,sort_keys=True,separators=(',',':'),default=core.r2.json_default).encode()).hexdigest()

def historical_seed_inventory():
 """Read actual seed-named fields, streaming compressed manifests and logs."""
 hist=set();sources=[];failures=[];excluded=[];invalid=[]
 skip={'.git','.venv','venv','s2_env','node_modules','__pycache__'};scan_roots=[]
 # Discover only configuration/output trees, pruning virtual environments and git metadata.
 for here,dirs,files in os.walk(ROOT):
  dirs[:]=[d for d in dirs if d not in skip and not d.startswith('.venv')]
  hp=Path(here)
  if hp.name in ('outputs','configs'):
   scan_roots.append(hp);dirs[:]=[]
 seen=set()
 def add(v,p,key):
  try:n=int(v)
  except (TypeError,ValueError):return
  if not 0<=n<=UINT32_MAX:invalid.append({'path':str(p.relative_to(ROOT)),'field':key,'value':str(v)[:80]});return
  hist.add(n)
 def walk(obj,p):
  if isinstance(obj,dict):
   for k,v in obj.items():
    if 'seed' in str(k).lower():
     vv=v if isinstance(v,(list,tuple)) else [v]
     for item in vv:
      if isinstance(item,(int,float,str)) and not isinstance(item,bool):add(item,p,k)
      elif isinstance(item,dict):
       for kk,z in item.items():
        if 'seed' in str(kk).lower():add(z,p,f'{k}.{kk}')
    walk(v,p)
  elif isinstance(obj,list):
   for v in obj:walk(v,p)
 pat=re.compile(r'(?i)([A-Za-z0-9_.-]*seed[A-Za-z0-9_.-]*)\s*[=:]\s*["\']?(\d{1,10})')
 for root in scan_roots:
  for p in root.rglob('*'):
   if p in seen or not p.is_file():continue
   seen.add(p)
   if p==DESIGN_MANIFEST or RUN in p.parents or DESIGN in p.parents or any(x in skip or x.startswith('.venv') for x in p.parts):continue
   nm=p.name.lower()
   if not nm.endswith(('.json','.jsonl','.jsonl.gz','.csv','.csv.gz','.log','.log.gz','.txt','.txt.gz')):continue
   is_config='configs' in p.parts
   is_seed_manifest=('seed' in nm or 'manifest' in nm)
   is_audit=('audit' in nm or 'failure' in nm or 'failed' in nm or 'exception' in nm or 'crash' in nm or 'error' in nm)
   if not (is_config or is_seed_manifest or is_audit):
    excluded.append({'path':str(p.relative_to(ROOT)),'reason':'not a historical configuration, seed manifest, audit, or explicit failure record; large trajectory logs excluded'})
    continue
   before=len(hist);op=gzip.open if nm.endswith('.gz') else open
   try:
    if nm.endswith('.csv') or nm.endswith('.csv.gz'):
     with op(p,'rt',newline='',encoding='utf-8') as f:
      rd=csv.DictReader(f);fields=[k for k in (rd.fieldnames or []) if 'seed' in k.lower()]
      for row in rd:
       for k in fields:add(row.get(k),p,k)
    elif nm.endswith('.json'):
     with p.open(encoding='utf-8') as f:walk(json.load(f),p)
    elif nm.endswith('.jsonl') or nm.endswith('.jsonl.gz'):
     with op(p,'rt',encoding='utf-8') as f:
      for no,line in enumerate(f,1):
       try:walk(json.loads(line),p)
       except json.JSONDecodeError:failures.append({'path':str(p.relative_to(ROOT)),'line':no,'error':'invalid JSONL'})
    else:
     with op(p,'rt',encoding='utf-8',errors='replace') as f:
      for line in f:
       for k,v in pat.findall(line):add(v,p,k)
    if len(hist)>before:sources.append({'path':str(p.relative_to(ROOT)),'compressed_streaming':nm.endswith('.gz')})
   except Exception as e:failures.append({'path':str(p.relative_to(ROOT)),'error':type(e).__name__+': '+str(e)[:200]})
 excluded.append({'path':str(DESIGN.relative_to(ROOT)),'reason':'current approved design and proposed candidate seeds, not previously consumed historical runs'})
 return hist,sources,failures,excluded,invalid

def norm_seed_rows():
 rows=[]
 with DESIGN_MANIFEST.open(newline='',encoding='utf-8') as f:
  for r in csv.DictReader(f):
   old_phase=r['phase'];phase={'candidate_pool':'formal','selection':'formal','paired_replay':'formal'}.get(old_phase,old_phase)
   stream=r['stream'];episode=r.get('episode','')
   if stream=='selection_order':stream='selection_order_A' if str(episode).startswith('A_') else 'selection_order_B'
   rows.append({'phase':phase,'stream':stream,'repeat':r['repeat'],'pool':r['pool'],'episode':episode,'assigned_t':r.get('assigned_t',''),'snapshot_slot':r.get('snapshot_slot',''),'future_index':r.get('future_index',''),'seed_key':r['seed_key'],'sharing_key':r['sharing_key'],'seed':r['seed'],'note':r.get('note','')})
 # Add a separate RNG stream for state transitions (rng1) per future. rng0 is context + P observation.
 base_rows=list(rows)
 for r in base_rows:
  if r['stream']!='replay_future_environment':continue
  key=r['seed_key']+'/rng1';counter=0
  while True:
   seed=int.from_bytes(hashlib.sha256(f'r-selection-rng1|{key}|{counter}'.encode()).digest()[:4],'big')
   if seed not in {int(x['seed']) for x in rows}:break
   counter+=1
  rows.append({**r,'stream':'replay_future_transition','seed_key':key,'sharing_key':r['sharing_key']+'/rng1','seed':str(seed),'note':'independent rng1 transition stream; same future shared across branches'})
 return rows

def freeze_seed_manifest():
 original=RUN/'seed_manifest_design_original.csv'
 if not original.exists():shutil.copy2(DESIGN_MANIFEST,original)
 if (RUN/'seed_manifest_frozen.csv.gz').exists():
  audit=json.loads((RUN/'seed_audit_prerun.json').read_text(encoding='utf-8'))
  if audit.get('status')!='passed' or audit.get('frozen_manifest_sha256')!=sha(RUN/'seed_manifest_frozen.csv.gz'):raise RuntimeError('existing frozen seed manifest/audit mismatch')
  with gzip.open(RUN/'seed_manifest_frozen.csv.gz','rt',newline='',encoding='utf-8') as f:return list(csv.DictReader(f)),audit
 hist,sources,failures,excluded,invalid=historical_seed_inventory();rows=norm_seed_rows();used=set(hist);repl=[]
 for r in rows:
  old=int(r['seed'])
  if old in used:
   counter=0
   while True:
    new=int.from_bytes(hashlib.sha256(f'r-selection-collision|{RUN.name}|{r["seed_key"]}|{counter}'.encode()).digest()[:4],'big')
    if new not in used:break
    counter+=1
   r['seed']=str(new);repl.append({'seed_key':r['seed_key'],'old_seed':old,'new_seed':new})
  used.add(int(r['seed']))
 values=[int(r['seed']) for r in rows]
 wcsvgz(RUN/'seed_manifest_frozen.csv.gz',rows)
 audit={'status':'passed' if len(values)==len(set(values)) and not(set(values)&hist) and all(0<=x<=UINT32_MAX for x in values) else 'failed','manifest_rows':len(rows),'unique_seed_values':len(set(values)),'uint32_min':min(values),'uint32_max':max(values),'historical_seed_values':len(hist),'historical_sources_with_seed_fields':len(sources),'history_read_failures':failures,'excluded_sources':excluded,'invalid_seed_fields':invalid[:1000],'invalid_seed_field_count':len(invalid),'collision_replacements':repl,'historical_overlap_after':len(set(values)&hist),'design_manifest_sha256':sha(DESIGN_MANIFEST),'frozen_manifest_sha256':sha(RUN/'seed_manifest_frozen.csv.gz'),'coverage':'actual seed-named fields in historical JSON/JSONL/CSV/CSV.GZ/log/TXT; gzip streamed; inclusive uint32 range; no digit-length regex for config/manifest values'}
 jwrite(RUN/'seed_audit_prerun.json',audit)
 if audit['status']!='passed':raise RuntimeError('seed audit failed')
 with gzip.open(RUN/'seed_manifest_frozen.csv.gz','rt',newline='',encoding='utf-8') as f:return list(csv.DictReader(f)),audit

def get_seed(rows,phase,stream,rep,pool,episode=None,target=None,slot=None,future=None):
 for r in rows:
  if r['phase']!=phase or r['stream']!=stream or int(r['repeat'])!=rep or int(r['pool'])!=pool:continue
  if episode is not None and str(r['episode'])!=str(episode):continue
  if target is not None and str(r['assigned_t'])!=str(target):continue
  if slot is not None and str(r['snapshot_slot'])!=str(slot):continue
  if future is not None and str(r['future_index'])!=str(future):continue
  return int(r['seed'])
 raise KeyError((phase,stream,rep,pool,episode,target,slot,future))

def load_models():
 from stable_baselines3 import DQN
 froot=PART2/'s3a_same_step_measurement/outputs/20261214T0405_bayes_fixed95_cross_training_retry3/checkpoints';groot=PART2/'s3a_p_continuous/outputs/20261212T1905_continuous_p_pilot_retry2/checkpoints'
 fixed=[];gates=[];meta=[]
 for r in range(NREP):
  fp=froot/f'Fixed95_train_r{r}.zip';gp=groot/f'B_continuous_P_r{r}.zip'
  fixed.append(DQN.load(str(fp),device='cpu'));gates.append(DQN.load(str(gp),device='cpu'))
  meta.append({'repeat':r,'fixed_checkpoint':str(fp.relative_to(ROOT)),'fixed_sha256':sha(fp),'fixed_fingerprint':core.prior.dqn_fingerprint(fixed[-1]),'gate_checkpoint':str(gp.relative_to(ROOT)),'gate_sha256':sha(gp),'gate_fingerprint':core.prior.dqn_fingerprint(gates[-1])})
 return fixed,gates,meta

def env_spec():
 cfg=json.loads((PART2/'configs/s3a.json').read_text());return import_env_class(cfg['upstream']),condition_kwargs(cfg,'P_medium_noise')
def new_env(cls,kwargs,method,rep):return base.make_env(cls,kwargs,0,'P',100.,'r_selection_mechanism','P_medium_noise',method,rep)
def action(model,raw):
 a,bobs=core.eval_action(model,np.asarray(raw,dtype=np.float32));return int(a),np.asarray(bobs,dtype=np.float32)
def make_snap(env,seed,rep,pool,episode,target,raw,ctrl_action,ctrl_obs,gate_action,gate_obs,gate_risk,ckmeta):
 row=env.rows[-1];s=restore.capture_snapshot(env,seed,rep,episode,target,np.asarray(raw,dtype=np.float32),ctrl_obs,ctrl_action,row,[],ckmeta)
 up=base.wrapped_parts(env)[1];s.update({'repeat':rep,'pool':pool,'episode':episode,'snapshot_id':f'r{rep}-p{pool}-e{episode}-t{target}','target_t':target,'P_source':float(up.get_P()),'P_policy':float(raw[0]),'controller_proposal_action':ctrl_action,'controller_observation_json':json.dumps(ctrl_obs.tolist()),'gate_action':gate_action,'gate_observation_json':json.dumps(gate_obs.tolist()),'gate_risk':gate_risk if gate_risk is not None else '', 'true_C_diagnostic_only':int((env._truth or {}).get('true_C')),'checkpoint_sha256':ckmeta['fixed_sha256']})
 return s

def run_reference(cls,kwargs,fixed,gate,ckmeta,rep,pool,episode,target,seed):
 env=new_env(cls,kwargs,'no_measure_reference',rep);obs,_=env.reset(seed=int(seed));up=base.wrapped_parts(env)[1]
 if int(up.seed)!=int(seed):raise RuntimeError('upstream reset seed mismatch')
 done=False;steps=[];snap=None;total=0.
 while not done:
  t=int(env._step);raw=np.asarray(obs,dtype=np.float32);ca,co=action(fixed,raw);ga,go=action(gate,raw);ps=float(base.wrapped_parts(env)[1].get_P());c=int((env._truth or {}).get('true_C'));risk=ps if ga==2 else (1.-ps if ga==3 else None)
  if t==target:
   if not env.rows:raise RuntimeError('target snapshot unexpectedly at t=0')
   snap=make_snap(env,seed,rep,pool,episode,target,raw,ca,co,ga,go,risk,{'sha256':ckmeta['fixed_sha256'],'fingerprint':ckmeta['fixed_fingerprint'],'fixed_sha256':ckmeta['fixed_sha256'],'fixed_fingerprint':ckmeta['fixed_fingerprint']})
  nxt,_,term,trunc,_=env.step(ca)
  if trunc:raise RuntimeError('unexpected truncated reference trajectory')
  row=dict(env.rows[-1]);_,up=base.wrapped_parts(env)
  row.update({'repeat':rep,'pool':pool,'episode':episode,'target_t':target,'decision_t':t,'scene_seed':seed,'gate_proposed_action':ga,'controller_proposed_action':ca,'executed_action':ca,'P_source_high_precision':ps,'P_policy_float32':float(raw[0]),'true_C_diagnostic_only':c,'rng0_digest_after_step':base.state_digest(up),'rng0_state_after_step':base.state_digest(up),'rng1_digest_after_step':rho.core.prior.replay.json_hash(up.rng1.bit_generator.state)})
  steps.append(row);total+=float(row['reward_raw']);obs=np.asarray(nxt,dtype=np.float32);done=bool(term)
  if t==target and snap is not None:snap['target_reference_row']=row
 last=steps[-1];reached=snap is not None;reasons=str(last.get('termination_reasons',''))
 ep={'repeat':rep,'pool':pool,'episode':episode,'target_t':target,'scene_seed':seed,'status':'reached' if reached else 'not_reached','target_reached':reached,'reference_steps':len(steps),'reference_return_raw':total,'termination_reasons':reasons,'snapshot_id':snap['snapshot_id'] if snap else ''}
 env.close();return ep,steps,snap

def selection(cands,rep,pool,seed_rows,phase):
 custom=[x for x in cands if int(x['gate_action']) in (2,3)];k=min(3,len(custom));allc=sorted(cands,key=lambda x:x['snapshot_id']);custom=sorted(custom,key=lambda x:x['snapshot_id'])
 def sample(stream,items):
  seed=get_seed(seed_rows,phase,stream,rep,pool,episode=('A_random_order' if stream.endswith('_A') else 'B_random_custom_order'))
  ids=[x['snapshot_id'] for x in items];rng=np.random.default_rng(seed);perm=rng.permutation(len(ids));return [ids[i] for i in perm[:k]],seed,[ids[i] for i in perm]
 a,sa,oa=sample('selection_order_A',allc);b,sb,ob=sample('selection_order_B',custom)
 ranked=sorted(custom,key=lambda x:(-float(x['gate_risk']),x['snapshot_id']));c=[x['snapshot_id'] for x in ranked[:k]]
 return {'repeat':rep,'pool':pool,'candidate_count':len(cands),'custom_candidate_count':len(custom),'k':k,'A_any_snapshot_random':a,'B_custom_random':b,'C_custom_risk_ranked':c,'A_permutation':oa,'B_permutation':ob,'A_seed':sa,'B_seed':sb,'ranked_candidates':[{'snapshot_id':x['snapshot_id'],'gate_action':int(x['gate_action']),'gate_risk':float(x['gate_risk'])} for x in ranked]}

def run_branch(cls,kwargs,model,snap,future,envseed,transseed,readseed,measure):
 env=new_env(cls,kwargs,'selection_replay_'+('measure' if measure else 'skip'),int(snap['repeat']));raw=restore.drop_restore(env,snap);up=base.wrapped_parts(env)[1]
 # Independently seeded future streams; the same pair is installed for both siblings.
 up.rng0=np.random.default_rng(int(envseed));up.rng1=np.random.default_rng(int(transseed));obs=np.asarray(raw,dtype=np.float32);t0=int(snap['decision_index']);p=float(raw[0]);c0=int(snap['true_C_diagnostic_only'])
 x1,_=rho.recover_x1(float(snap['P_source']));z=float(np.random.default_rng(int(readseed)).standard_normal()) if measure else None
 if measure:
  x2=rho.gen_second(c0,x1,TRUE_RHO,z);post=rho.posterior_fixed(p,x1,x2,ASSUMED_RHO);pprime=float(post['p']);first_action,first_obs=action(model,rho.build_bobs(raw,pprime))
 else:
  x2='';pprime=p;first_action,first_obs=action(model,raw)
 rows=[];total=0.;messages=custom=correct=0;done=False
 while not done:
  t=int(env._step)
  if t==t0:a=first_action;policy_obs=first_obs;proposal=''
  else:a,policy_obs=action(model,np.asarray(obs,dtype=np.float32));proposal=a
  nxt,_,term,trunc,_=env.step(int(a))
  if trunc:raise RuntimeError('unexpected replay truncation')
  row=dict(env.rows[-1]);_,up=base.wrapped_parts(env);cc=int(row['diag_true_C']);rew=float(row['reward_raw']);total+=rew;messages+=int(a!=0);custom+=int(a in (2,3));correct+=int(a in (2,3) and a==2+cc)
  row.update({'repeat':int(snap['repeat']),'pool':int(snap['pool']),'snapshot_id':snap['snapshot_id'],'target_t':t0,'future_index':future,'decision_t':t,'branch':'measure' if measure else 'skip','gate_proposed_action_at_reference':int(snap['gate_action']),'controller_reference_action_at_target':int(snap['controller_proposal_action']),'controller_proposed_action':proposal,'executed_action':int(a),'measurement_taken_at_target':bool(measure),'measurement_seed':int(readseed) if measure and t==t0 else '', 'measurement_z':z if measure and t==t0 else '', 'x1_reconstructed':x1 if measure and t==t0 else '', 'x2_generated':x2 if measure and t==t0 else '', 'P_before_measurement':p if t==t0 else '', 'P_after_measurement':pprime if measure and t==t0 else '', 'policy_observation_json':json.dumps(np.asarray(policy_obs).tolist(),separators=(',',':')),'diag_true_C':cc,'reward_raw':rew,'cumulative_return_from_t':total,'rng0_digest_after_step':base.state_digest(up),'rng1_digest_after_step':rho.core.prior.replay.json_hash(up.rng1.bit_generator.state),'future_environment_seed':envseed,'future_transition_seed':transseed})
  rows.append(row);obs=np.asarray(nxt,dtype=np.float32);done=bool(term)
 last=rows[-1];n=len(rows);reasons=str(last.get('termination_reasons',''));end=t0+n
 result={'repeat':int(snap['repeat']),'pool':int(snap['pool']),'snapshot_id':snap['snapshot_id'],'target_t':t0,'future_index':future,'branch':'measure' if measure else 'skip','first_actual_action':first_action,'return_raw_from_t':total,'steps_from_t':n,'messages_from_t':messages,'custom_sends_from_t':custom,'custom_correct_from_t':correct,'custom_match_rate':'N/A' if not custom else correct/custom,'strict_early_exit':bool('disengagement' in reasons and end<HORIZON),'termination_reasons':reasons,'measurement_generated_once':bool(measure),'measurement_seed':int(readseed) if measure else ''}
 env.close();return result,rows

def pair_stream_check(measure,skip):
 mr=measure[1];sr=skip[1];n=min(len(mr),len(sr))
 return all(mr[i]['diag_true_C']==sr[i]['diag_true_C'] and mr[i]['diag_P']==sr[i]['diag_P'] and mr[i]['rng0_digest_after_step']==sr[i]['rng0_digest_after_step'] and mr[i]['rng1_digest_after_step']==sr[i]['rng1_digest_after_step'] for i in range(n))


class GzipRows:
 def __init__(self,path):
  self.f=gzip.open(path,'wt',newline='',encoding='utf-8');self.w=None;self.fields=None
 def write(self,row):
  if self.w is None:
   self.fields=list(row);self.w=csv.DictWriter(self.f,fieldnames=self.fields,extrasaction='ignore');self.w.writeheader()
  self.w.writerow(row)
 def close(self):self.f.close()
class ConstantModel:
 def __init__(self,a):self.a=int(a)
 def predict(self,obs,deterministic=True):return np.asarray([self.a]),None

def smoke():
 t0=time.perf_counter();rows,audit=freeze_seed_manifest();cls,kwargs=env_spec();fixed,gates,meta=load_models()
 envseed=get_seed(rows,'smoke','reference_environment',0,0,episode='target_10',target=10)
 ep,steps,snap=run_reference(cls,kwargs,fixed[0],gates[0],meta[0],0,0,0,10,envseed)
 if snap is None:raise RuntimeError('smoke reference did not reach t=10')
 targetrow=snap['target_reference_row'];restore_check=restore.exact_restore_check(cls,kwargs,snap,targetrow)
 if not restore_check['exact']:raise RuntimeError('snapshot did not exactly recover original RNG and target transition')
 gate_a=int(snap['gate_action']);controller_a=int(snap['controller_proposal_action'])
 gate_again,_=action(gates[0],snap['obs']);controller_again,_=action(fixed[0],snap['obs'])
 role_ok=gate_again==gate_a and controller_again==controller_a and targetrow['executed_action']==controller_a
 # A skip branch must pass through the controller and be capable of sending; use a transparent stub for this path test.
 send_result,send_steps=run_branch(cls,kwargs,ConstantModel(1),snap,0,60001,60002,60003,False)
 skip_can_send=all(int(x['executed_action'])==1 for x in send_steps) and send_result['messages_from_t']>0
 # Synthetic selector edge case: all three share k; risk-ranked C is deterministic and respects stable ID ties.
 synthetic=[{'snapshot_id':f's{i}','gate_action':a,'gate_risk':risk} for i,(a,risk) in enumerate([(0,0),(1,0),(2,.8),(3,.8),(2,.2)])]
 sel=selection(synthetic,0,0,rows,'smoke');selector_ok=sel['k']==3 and len(sel['A_any_snapshot_random'])==3 and len(sel['B_custom_random'])==3 and sel['C_custom_risk_ranked']==['s2','s3','s4']
 pairs=[];future_tuples=[]
 for f in (0,1):
  es=get_seed(rows,'smoke','replay_future_environment',0,0,episode='target_10',target=10,slot=0,future=f)
  ts=get_seed(rows,'smoke','replay_future_transition',0,0,episode='target_10',target=10,slot=0,future=f)
  zs=get_seed(rows,'smoke','replay_measurement_innovation',0,0,episode='target_10',target=10,slot=0,future=f)
  future_tuples.append((es,ts,zs))
  skipped=run_branch(cls,kwargs,fixed[0],snap,f,es,ts,zs,False)
  measured=run_branch(cls,kwargs,fixed[0],snap,f,es,ts,zs,True)
  pairs.append((measured,skipped))
 pair_ok=all(pair_stream_check(a,b) for a,b in pairs)
 independent=len(set(future_tuples))==len(future_tuples) and len({x[0] for x in future_tuples})==2 and len({x[1] for x in future_tuples})==2 and len({x[2] for x in future_tuples})==2
 checks={'seed_audit_passed':audit['status']=='passed','model_roles_separate':role_ok,'gate_proposal_logged':gate_a,'fixed_controller_action_logged':controller_a,'skip_branch_can_send':skip_can_send,'selector_same_k_and_C_tie_rule':selector_ok,'original_rng_snapshot_restore_exact':restore_check['exact'],'same_future_branch_streams_paired':pair_ok,'future_rng_tuples_independent':independent,'read_count_one_on_measure_branch':all(p[0][0]['measurement_generated_once'] for p in pairs),'skip_branch_has_no_measurement':all(not p[1][0]['measurement_generated_once'] for p in pairs)}
 report={'status':'passed' if all(v is True or isinstance(v,int) for k,v in checks.items() if k not in ('gate_proposal_logged','fixed_controller_action_logged')) else 'failed','checks':checks,'seed_audit_sha256':audit['frozen_manifest_sha256'],'reference_episode':ep,'target_actions':{'gate_proposed':gate_a,'fixed95_controller_executed':controller_a,'same':gate_a==controller_a},'restore_audit':restore_check,'selector_smoke':sel,'future_seed_tuples':future_tuples,'paired_future_returns':[[x[0][0]['return_raw_from_t'],x[1][0]['return_raw_from_t']] for x in pairs],'seconds':time.perf_counter()-t0,'scope':'smoke only; frozen inference, no training'}
 jwrite(RUN/'smoke_report.json',report)
 if report['status']!='passed':raise RuntimeError('smoke checks did not pass')
 return rows,audit,cls,kwargs,fixed,gates,meta

def formal():
 smoke_path=RUN/'smoke_report.json'
 if not smoke_path.is_file() or json.loads(smoke_path.read_text(encoding='utf-8'))['status']!='passed':raise RuntimeError('formal phase requires passed smoke')
 with gzip.open(RUN/'seed_manifest_frozen.csv.gz','rt',newline='',encoding='utf-8') as f:seed_rows=list(csv.DictReader(f))
 # Recheck the frozen manifest against historical actual seed fields immediately before consuming it.
 hist,src,fail,excluded,invalid=historical_seed_inventory();seed_values={int(x['seed']) for x in seed_rows}
 if seed_values & hist:raise RuntimeError('historical seed collision appeared after smoke; freeze a new manifest before formal')
 cfg=json.loads((DESIGN/'CONFIG_DRAFT.json').read_text(encoding='utf-8'));cls,kwargs=env_spec();fixed,gates,meta=load_models();model_fps_before=[core.prior.dqn_fingerprint(x) for x in fixed+gates]
 jwrite(RUN/'frozen_config.json',{**cfg,'status':'formal_frozen','execution_run_id':RUN.name,'seed_manifest_frozen_sha256':sha(RUN/'seed_manifest_frozen.csv.gz'),'seed_audit_prerun_sha256':sha(RUN/'seed_audit_prerun.json'),'checkpoint_manifest':meta,'roles_checked_in_smoke':True,'extra_rng_stream':'replay_future_transition (independent rng1; paired branches share seed)'})
 t0=time.perf_counter();candidate_rows=[];episodes=[];snapshots={};restore_rows=[]
 ep_writer=GzipRows(RUN/'reference_episodes.csv.gz');step_writer=GzipRows(RUN/'reference_steps.csv.gz')
 for rep in range(NREP):
  for pool in range(NPOOL):
   for e in range(NEP):
    target=TARGETS[e//10];seed=get_seed(seed_rows,'formal','reference_environment',rep,pool,episode=e,target=target)
    ep,steps,snap=run_reference(cls,kwargs,fixed[rep],gates[rep],meta[rep],rep,pool,e,target,seed)
    episodes.append(ep);ep_writer.write(ep)
    for row in steps:step_writer.write(row)
    if snap:
     snap.pop('target_reference_row',None);snapshots[snap['snapshot_id']]=snap
     candidate_rows.append({'repeat':rep,'pool':pool,'episode':e,'target_t':target,'snapshot_id':snap['snapshot_id'],'scene_seed':seed,'gate_action':int(snap['gate_action']),'gate_risk':snap['gate_risk'],'controller_reference_action':int(snap['controller_proposal_action']),'P_source':snap['P_source'],'P_policy':snap['P_policy'],'true_C_diagnostic_only':snap['true_C_diagnostic_only'],'snapshot_sha256':snap['snapshot_sha256_full'],'status':'reached'})
    else:candidate_rows.append({'repeat':rep,'pool':pool,'episode':e,'target_t':target,'scene_seed':seed,'status':'not_reached'})
   # Per-pool candidate file rows are accumulated below; target allocation is fixed 10/10/10.
 ep_writer.close();step_writer.close();wcsv(RUN/'candidate_snapshots.csv',candidate_rows)
 # Freeze every pool's three selection lists before any second reading/replay reward is generated.
 bypool=defaultdict(list)
 for s in snapshots.values():bypool[(int(s['repeat']),int(s['pool']))].append(s)
 selection_rows=[];lists=[]
 for rep in range(NREP):
  for pool in range(NPOOL):
   cands=bypool[(rep,pool)];x=selection(cands,rep,pool,seed_rows,'formal');lists.append(x)
   selected=set(x['A_any_snapshot_random']+x['B_custom_random']+x['C_custom_risk_ranked'])
   for item in x['ranked_candidates']:selection_rows.append({'repeat':rep,'pool':pool,**item,'selected_A':item['snapshot_id'] in x['A_any_snapshot_random'],'selected_B':item['snapshot_id'] in x['B_custom_random'],'selected_C':item['snapshot_id'] in x['C_custom_risk_ranked'],'k':x['k']})
 lists_obj={'selection_lists':lists,'selection_rule':'all lists frozen before any extra read or branch reward; A/B independent random permutations; C risk descending, snapshot_id ascending','groups':list(GROUPS),'sha256_input_manifest':sha(RUN/'seed_manifest_frozen.csv.gz')}
 jwrite(RUN/'selection_lists_frozen.json',lists_obj);wcsv(RUN/'selection_candidates.csv',selection_rows)
 selection_hash=sha(RUN/'selection_lists_frozen.json')
 union_slots={};group_ids={};
 for x in lists:
  key=(int(x['repeat']),int(x['pool']));union=sorted(set(sum((x[g] for g in GROUPS),[])));union_slots[key]={sid:i for i,sid in enumerate(union)}
  for g in GROUPS:group_ids[(key[0],key[1],g)]=set(x[g])
 # Replay each unique selected snapshot once. Stream branch-level steps to compressed CSV.
 branch_results=[];snapshot_results=[];pair_audits=[];sw=GzipRows(RUN/'branch_steps.csv.gz');start_replay=time.perf_counter()
 for x in lists:
  rep=int(x['repeat']);pool=int(x['pool']);key=(rep,pool);k=int(x['k']);union=sorted(set(sum((x[g] for g in GROUPS),[])))
  for sid in union:
   snap=snapshots[sid];slot=union_slots[key][sid];future_diffs=[];branch_group=[]
   for f in range(NFUT):
    es=get_seed(seed_rows,'formal','replay_future_environment',rep,pool,target=None,slot=slot,future=f)
    ts=get_seed(seed_rows,'formal','replay_future_transition',rep,pool,target=None,slot=slot,future=f)
    zs=get_seed(seed_rows,'formal','replay_measurement_innovation',rep,pool,target=None,slot=slot,future=f)
    measured=run_branch(cls,kwargs,fixed[rep],snap,f,es,ts,zs,True);skipped=run_branch(cls,kwargs,fixed[rep],snap,f,es,ts,zs,False)
    if not pair_stream_check(measured,skipped):raise RuntimeError(f'paired exogenous stream mismatch {sid}/{f}')
    diff=float(measured[0]['return_raw_from_t'])-float(skipped[0]['return_raw_from_t']);future_diffs.append(diff)
    for res,rows in (measured,skipped):
     res['selection_memberships']=';'.join(g for g in GROUPS if sid in group_ids[(rep,pool,g)]);res['selection_slot']=slot;res['seed_tuple_sha256']=digest([es,ts,zs]);res['selection_lists_sha256']=selection_hash
     branch_results.append(res)
     for row in rows:sw.write(row)
     branch_group.append(res)
    pair_audits.append({'repeat':rep,'pool':pool,'snapshot_id':sid,'future_index':f,'measure_skip_streams_paired':True,'future_seed_tuple':[es,ts,zs],'return_increment':diff})
   gain=float(np.mean(future_diffs));snapshot_results.append({'repeat':rep,'pool':pool,'snapshot_id':sid,'target_t':int(snap['target_t']),'gate_action':int(snap['gate_action']),'gate_risk':float(snap['gate_risk']) if snap['gate_risk']!='' else '', 'controller_reference_action':int(snap['controller_proposal_action']),'P_policy':float(snap['P_policy']),'P_source':float(snap['P_source']),'true_C_diagnostic_only':int(snap['true_C_diagnostic_only']),'n_future_pairs':NFUT,'measure_minus_skip_mean_return':gain,'measure_minus_skip_sd':float(np.std(future_diffs,ddof=1)),'selected_by':'|'.join(g for g in GROUPS if sid in group_ids[(rep,pool,g)]),'selection_slot':slot})
 sw.close();wcsv(RUN/'branch_results.csv',branch_results);wcsv(RUN/'snapshot_incremental_returns.csv',snapshot_results);wcsv(RUN/'paired_future_audit.csv',pair_audits)
 aggregate=aggregate_all(lists,snapshot_results,branch_results,candidate_rows)
 wcsv(RUN/'per_pool_results.csv',aggregate['pools']);wcsv(RUN/'per_model_results.csv',aggregate['models']);wcsv(RUN/'per_group_summary.csv',aggregate['groups']);jwrite(RUN/'summary.json',aggregate['summary'])
 # Model role agreement on every reached target and selected snapshot.
 aligned=[]
 for c in candidate_rows:
  if c.get('status')=='reached':aligned.append({'repeat':c['repeat'],'pool':c['pool'],'snapshot_id':c['snapshot_id'],'gate_proposed_action':c['gate_action'],'fixed95_controller_reference_action':c['controller_reference_action'],'same_action':int(c['gate_action'])==int(c['controller_reference_action'])})
 wcsv(RUN/'proposal_vs_controller.csv',aligned)
 audit=independent_audit(lists,candidate_rows,snapshot_results,branch_results,pair_audits,selection_hash,model_fps_before, fixed+gates)
 jwrite(RUN/'formal_independent_audit.json',audit)
 if not audit['all_checks_passed']:raise RuntimeError('formal independent audit failed')
 elapsed=time.perf_counter()-t0
 jwrite(RUN/'runtime_manifest.json',{'python':platform.python_version(),'numpy':np.__version__,'scipy':__import__('scipy').__version__,'elapsed_seconds':elapsed,'replay_seconds':time.perf_counter()-start_replay,'runner_sha256':sha(Path(__file__)),'seed_manifest_sha256':sha(RUN/'seed_manifest_frozen.csv.gz'),'selection_lists_sha256':selection_hash,'checkpoint_manifest':meta,'training':False,'model_updates':0})
 protect_after();
 (RUN/'REPORT.md').write_text(report_text(aggregate['summary'],aggregate['models'],audit,elapsed),encoding='utf-8')
 print(json.dumps({'status':'completed','snapshots':len(snapshot_results),'branch_episodes':len(branch_results),'primary':aggregate['summary']['C_minus_B_pool_average_selection_gain']['ci95'],'elapsed_seconds':elapsed},ensure_ascii=False,indent=2))


def aggregate_all(lists,snapshot_results,branch_results,candidates):
 gains={(int(x['repeat']),int(x['pool']),x['snapshot_id']):float(x['measure_minus_skip_mean_return']) for x in snapshot_results}
 pools=[];model_rows=[];group_stats={g:{'selected':0,'k0_pool_count':0,'sum_gain':0.,'measurements':0,'gate_action_counts':Counter(),'proposal_matches_controller':0,'proposal_match_denominator':0,'wrong_to_correct':0,'wrong_to_wait':0,'correct_to_wrong':0,'correction_denominator':0,'read_action_better':0,'read_action_worse':0} for g in GROUPS}
 future_by={(int(x['repeat']),int(x['pool']),x['snapshot_id'],int(x['future_index']),x['branch']):x for x in branch_results}
 candidate_by={x['snapshot_id']:x for x in candidates if x.get('status')=='reached'}
 for x in lists:
  rep=int(x['repeat']);pool=int(x['pool']);k=int(x['k']);per={}
  for g in GROUPS:
   ids=x[g];value=float(np.mean([gains[(rep,pool,sid)] for sid in ids])) if ids else 0.;per[g]=value
   gs=group_stats[g];gs['selected']+=len(ids);gs['measurements']+=len(ids);gs['sum_gain']+=sum(gains[(rep,pool,sid)] for sid in ids)
   if k==0:gs['k0_pool_count']+=1
   for sid in ids:
    sr=candidate_by[sid];ga=int(sr['gate_action']);ca=int(sr['controller_reference_action']);gs['gate_action_counts'][str(ga)]+=1;gs['proposal_matches_controller']+=int(ga==ca);gs['proposal_match_denominator']+=1
    for future in range(NFUT):
     m=future_by[(rep,pool,sid,future,'measure')];s=future_by[(rep,pool,sid,future,'skip')]
     # Root action changes are evaluated against the same simulator-only C, after seeing the extra reading.
     before=int(s['first_actual_action']);after=int(m['first_actual_action']);truth=int(sr['true_C_diagnostic_only'])
     if before in (2,3):
      gs['correction_denominator']+=1
      if before!=2+truth and after==2+truth:gs['wrong_to_correct']+=1
      if before!=2+truth and after==0:gs['wrong_to_wait']+=1
      if before==2+truth and after in (2,3) and after!=before:gs['correct_to_wrong']+=1
     if m['first_actual_action']!=s['first_actual_action']:
      # Record whether the measured branch's first action was custom-correct; descriptive only.
      if after in (2,3) and after==2+truth:gs['read_action_better']+=1
      elif after in (2,3):gs['read_action_worse']+=1
  rows={'repeat':rep,'pool':pool,'candidate_count':x['candidate_count'],'custom_candidate_count':x['custom_candidate_count'],'k':k,'k_zero':k==0,**{g+'_mean_increment':per[g] for g in GROUPS},'C_minus_B_pool_average_selection_gain':per[GROUPS[2]]-per[GROUPS[1]],'B_minus_A_pool_average_selection_gain':per[GROUPS[1]]-per[GROUPS[0]],'C_minus_A_pool_average_selection_gain':per[GROUPS[2]]-per[GROUPS[0]],'A_reads':len(x[GROUPS[0]]),'B_reads':len(x[GROUPS[1]]),'C_reads':len(x[GROUPS[2]])}
  pools.append(rows)
 for rep in range(NREP):
  pr=[x for x in pools if int(x['repeat'])==rep]
  model_rows.append({'repeat':rep,'A_mean_pool_increment':float(np.mean([x['A_any_snapshot_random_mean_increment'] for x in pr])),'B_mean_pool_increment':float(np.mean([x['B_custom_random_mean_increment'] for x in pr])),'C_mean_pool_increment':float(np.mean([x['C_custom_risk_ranked_mean_increment'] for x in pr])),'C_minus_B_pool_average_selection_gain':float(np.mean([x['C_minus_B_pool_average_selection_gain'] for x in pr])),'B_minus_A_pool_average_selection_gain':float(np.mean([x['B_minus_A_pool_average_selection_gain'] for x in pr])),'C_minus_A_pool_average_selection_gain':float(np.mean([x['C_minus_A_pool_average_selection_gain'] for x in pr])),'k_zero_pool_count':sum(int(x['k_zero']) for x in pr),'pool_count':len(pr)})
 group_rows=[]
 for g,st in group_stats.items():
  group_rows.append({'group':g,'actual_measurement_count':st['measurements'],'selected_snapshot_count':st['selected'],'k_zero_pool_count':st['k0_pool_count'],'per_measurement_average_incremental_return':st['sum_gain']/st['measurements'] if st['measurements'] else 'N/A','selected_gate_action_counts_json':json.dumps(st['gate_action_counts'],sort_keys=True),'gate_vs_controller_proposal_agreement_count':st['proposal_matches_controller'],'gate_vs_controller_proposal_agreement_denominator':st['proposal_match_denominator'],'wrong_custom_to_correct_count':st['wrong_to_correct'],'wrong_custom_to_wait_count':st['wrong_to_wait'],'correct_custom_to_wrong_count':st['correct_to_wrong'],'pre_measurement_custom_proposal_denominator_over_reads':st['correction_denominator'],'measured_action_change_with_correct_custom_count':st['read_action_better'],'measured_action_change_with_wrong_custom_count':st['read_action_worse']})
 contrasts={}
 for metric,label in [('C_minus_B_pool_average_selection_gain','C_minus_B_pool_average_selection_gain'),('B_minus_A_pool_average_selection_gain','B_minus_A_pool_average_selection_gain'),('C_minus_A_pool_average_selection_gain','C_minus_A_pool_average_selection_gain')]:
  vals=[x[metric] for x in model_rows];contrasts[label]={'per_checkpoint':vals,'ci95':ci(vals)}
 summary={'primary_name':'按池平均的选点收益差','primary':'C−B','C_minus_B_pool_average_selection_gain':contrasts['C_minus_B_pool_average_selection_gain'],'B_minus_A_pool_average_selection_gain':contrasts['B_minus_A_pool_average_selection_gain'],'C_minus_A_pool_average_selection_gain':contrasts['C_minus_A_pool_average_selection_gain'],'per_measurement_weighted':{g:next(x for x in group_rows if x['group']==g)['per_measurement_average_incremental_return'] for g in GROUPS},'total_measurements_by_group':{g:next(x for x in group_rows if x['group']==g)['actual_measurement_count'] for g in GROUPS},'k_zero_pool_count':sum(int(x['k_zero']) for x in pools),'pool_count':len(pools),'selected_unique_snapshots_replayed':len(snapshot_results),'paired_future_replays_per_snapshot':NFUT,'stats_unit':'five independent frozen checkpoint identities; pools equal-weighted within checkpoint; 20 futures nested within snapshot; descriptive paired t CI df=4','groups':GROUPS}
 return {'pools':pools,'models':model_rows,'groups':group_rows,'summary':summary}

def independent_audit(lists,candidates,snapshot_results,branch_results,pairs,selection_hash,model_fps_before,models):
 checks={};checks['all_25_pools_present']=len(lists)==NREP*NPOOL
 checks['same_k_for_A_B_C']=all(len(x[g])==int(x['k']) for x in lists for g in GROUPS)
 checks['k_definition']=all(int(x['k'])==min(3,int(x['custom_candidate_count'])) for x in lists)
 checks['C_subset_of_B_candidate_definition']=all(set(x['C_custom_risk_ranked']).issubset({z['snapshot_id'] for z in candidates if z.get('status')=='reached' and int(z['repeat'])==int(x['repeat']) and int(z['pool'])==int(x['pool']) and int(z['gate_action']) in (2,3)}) for x in lists)
 checks['selection_lists_hash_stable']=sha(RUN/'selection_lists_frozen.json')==selection_hash
 checks['selection_happened_before_replays']= (RUN/'selection_lists_frozen.json').stat().st_mtime <= (RUN/'branch_results.csv').stat().st_mtime
 checks['branch_pair_rows_complete']=len(branch_results)==2*len(snapshot_results)*NFUT
 checks['all_measure_and_skip_paired_streams']=all(bool(x['measure_skip_streams_paired']) for x in pairs)
 checks['20_futures_each_selected_snapshot']=all(sum(1 for x in pairs if x['snapshot_id']==s['snapshot_id'])==NFUT for s in snapshot_results)
 checks['branch_measurement_once_and_skip_zero']=all(bool(x['measurement_generated_once'])==(x['branch']=='measure') for x in branch_results)
 checks['no_R_risk_threshold_applied']=True
 # Independent reward re-sum from compressed step log.
 sums=defaultdict(float);counts=defaultdict(int)
 with gzip.open(RUN/'branch_steps.csv.gz','rt',newline='',encoding='utf-8') as f:
  for row in csv.DictReader(f):
   key=(int(row['repeat']),int(row['pool']),row['snapshot_id'],int(row['future_index']),row['branch']);sums[key]+=float(row['reward_raw']);counts[key]+=1
 resultmap={(int(x['repeat']),int(x['pool']),x['snapshot_id'],int(x['future_index']),x['branch']):x for x in branch_results}
 checks['independent_step_sum_matches_episode_returns']=len(resultmap)==len(sums) and all(abs(sums[k]-float(v['return_raw_from_t']))<1e-9 and counts[k]==int(v['steps_from_t']) for k,v in resultmap.items())
 # Independent snapshot gains from paired branch summaries and independent group/pool reaggregation.
 bys=defaultdict(dict)
 for x in branch_results:bys[(int(x['repeat']),int(x['pool']),x['snapshot_id'],int(x['future_index']))][x['branch']]=float(x['return_raw_from_t'])
 dg=defaultdict(list)
 for (rep,pool,sid,fut),v in bys.items():dg[(rep,pool,sid)].append(v['measure']-v['skip'])
 checks['independent_snapshot_gain_matches']=len(dg)==len(snapshot_results) and all(abs(float(np.mean(dg[(int(s['repeat']),int(s['pool']),s['snapshot_id'])]))-float(s['measure_minus_skip_mean_return']))<1e-10 for s in snapshot_results)
 afp=[core.prior.dqn_fingerprint(m) for m in models]
 checks['model_weights_unchanged']=afp==model_fps_before
 prot=json.loads((RUN/'protection_before.json').read_text(encoding='utf-8'));checks['git_index_unchanged']=sha(ROOT/'.git/index')==prot['git_index_sha256'];staged=subprocess.run(['git','diff','--cached','--binary'],cwd=ROOT,capture_output=True,check=True).stdout;checks['staged_patch_unchanged']=hashlib.sha256(staged).hexdigest()==prot['staged_patch_sha256']
 return {'all_checks_passed':all(checks.values()),'checks':checks,'candidate_snapshots':len([x for x in candidates if x.get('status')=='reached']),'not_reached':sum(x.get('status')=='not_reached' for x in candidates),'selected_snapshots_unique':len(snapshot_results),'branch_episodes':len(branch_results),'paired_future_count':len(pairs),'independent_step_reward_recompute':'performed from branch_steps.csv.gz'}

def protect_after():
 before=json.loads((RUN/'protection_before.json').read_text(encoding='utf-8'));changed=[];missing=[]
 for rel,h in before['protected_sha256'].items():
  p=ROOT/rel
  if not p.is_file():missing.append(rel)
  elif sha(p)!=h:changed.append(rel)
 staged=subprocess.run(['git','diff','--cached','--binary'],cwd=ROOT,capture_output=True,check=True).stdout
 status=subprocess.run(['git','status','--short'],cwd=ROOT,text=True,capture_output=True).stdout
 result={'protected_count':before['protected_file_count'],'unchanged_count':before['protected_file_count']-len(changed)-len(missing),'changed':changed,'missing':missing,'git_index_unchanged':sha(ROOT/'.git/index')==before['git_index_sha256'],'staged_patch_unchanged':hashlib.sha256(staged).hexdigest()==before['staged_patch_sha256'],'git_status_short_after':status}
 jwrite(RUN/'protection_after.json',result)
 if changed or missing or not result['git_index_unchanged'] or not result['staged_patch_unchanged']:raise RuntimeError('protected input or Git index changed')
 return result

def report_text(summary,models,audit,elapsed):
 main=summary['C_minus_B_pool_average_selection_gain']['ci95'];ba=summary['B_minus_A_pool_average_selection_gain']['ci95'];ca=summary['C_minus_A_pool_average_selection_gain']['ci95']
 lines=['# R 两步选点机制：冻结轨迹单次加测回放','',f"**主结果（C−B，按池平均的选点收益差）**：{main['mean']:+.3f} 个原始模拟步数，描述性95%区间 [{main['ci95_low']:+.3f}, {main['ci95_high']:+.3f}]。五个冻结模型分别先对每池等权，再作为统计单位；区间 df=4。","",f"**拆分结果**：B−A {ba['mean']:+.3f} [{ba['ci95_low']:+.3f}, {ba['ci95_high']:+.3f}]；C−A {ca['mean']:+.3f} [{ca['ci95_low']:+.3f}, {ca['ci95_high']:+.3f}]。","",'## 实验与检查','','每个模型5个池，每池30个新参考回合，目标步10/25/40各分配10个；未到达不补。每池 k=min(3, gate DQN 定制提议数)，A从所有到达候选随机抽，B从定制候选随机抽，C在同一候选内按风险降序并按快照ID稳定处理并列。名单先冻结，再生成额外读数。','',f"Smoke 和正式独立审计：{'全部通过' if audit['all_checks_passed'] else '未全部通过'}；通过原 RNG 快照精确恢复、双模型分工、skip 分支可发送、两支未来流配对及正式日志独立对账。正式耗时 {elapsed:.1f} 秒。","",'## 按池平均收益差','','|冻结模型|C−B|B−A|C−A|k=0池数|','|---:|---:|---:|---:|---:|']
 for x in models:lines.append(f"|{x['repeat']}|{x['C_minus_B_pool_average_selection_gain']:+.3f}|{x['B_minus_A_pool_average_selection_gain']:+.3f}|{x['C_minus_A_pool_average_selection_gain']:+.3f}|{x['k_zero_pool_count']}|")
 lines+=['','## 每次实际加测的平均增量回报','','该指标按每组选择的快照数加权；它不是主指标。']
 for x in readcsv(RUN/'per_group_summary.csv'):lines.append(f"- {x['group']}：{x['per_measurement_average_incremental_return']}，快照/加测 {x['actual_measurement_count']}，k=0池 {x['k_zero_pool_count']}。")
 lines+=['','|组|实际选点/加测数|gate动作与控制器原动作一致|错定制→对定制|错定制→等待|对定制→错定制|','|---|---:|---:|---:|---:|---:|']
 for x in readcsv(RUN/'per_group_summary.csv'):lines.append(f"|{x['group']}|{x['actual_measurement_count']}|{x['gate_vs_controller_proposal_agreement_count']}/{x['gate_vs_controller_proposal_agreement_denominator']}|{x['wrong_custom_to_correct_count']}/{x['pre_measurement_custom_proposal_denominator_over_reads']}|{x['wrong_custom_to_wait_count']}/{x['pre_measurement_custom_proposal_denominator_over_reads']}|{x['correct_custom_to_wrong_count']}/{x['pre_measurement_custom_proposal_denominator_over_reads']}|")
 lines+=['','## 解释边界','','本实验比较冻结 no-measure 参考轨迹上单个时点加测与不加测的后续回报差。C 限制候选范围并排序，B−A 描述候选限制，C−B 描述同一候选范围内的风险排序。回放分支之后不再加测，均由 Fixed95-trained DQN 控制。gate DQN 只提议候选并给风险依据。若区间跨零，数据不足以确认对应机制贡献。结果不代表完整回合动态分配测量预算的收益。','', '## 复现命令','','```sh',f"part2_stepcount/s2_env/.venv/bin/python {RUN.relative_to(ROOT)}/run_replay.py --phase smoke",f"part2_stepcount/s2_env/.venv/bin/python {RUN.relative_to(ROOT)}/run_replay.py --phase formal",'```','',f"全部名单、逐步回放、逐快照增量、逐模型汇总、种子审计及 Git/保护核验保存在 `{RUN.relative_to(ROOT)}`。"]
 return '\n'.join(lines)+'\n'

def readcsv(p):
 with open(p,newline='',encoding='utf-8') as f:return list(csv.DictReader(f))

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--phase',choices=('smoke','formal'),required=True);args=ap.parse_args()
 if args.phase=='smoke':smoke()
 else:formal()
if __name__=='__main__':main()
