#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Paired full-episode study of unlabeled calibration for unknown read correlation.

Run phases in order with one unique --run-id: smoke, development, formal.
No model is trained or updated.
"""
from __future__ import annotations
import argparse,csv,gzip,hashlib,json,math,platform,re,subprocess,sys,time,copy
from pathlib import Path
from collections import defaultdict
import numpy as np
from scipy import stats

HERE=Path(__file__).resolve(); TASK=HERE.parents[1]; PART2=TASK.parent; ROOT=PART2.parent
sys.path[:0]=[str(PART2/'s3a_wait_for_reading'/'scripts'),str(TASK/'scripts'),str(PART2/'src'),str(PART2/'s3a_dqn_hs_compare'/'src')]
import run_nfuv_full_episode as core
from s1_stepcount.upstream import import_env_class,verify_upstream

DESIGN=TASK/'outputs/20261213T1915_unknown_rho_calibration_design'
SEED_PROPOSAL=DESIGN/'seed_manifest_proposed.csv'
SEED_RETRY=DESIGN/'seed_manifest_retry1.csv'
SEED_RETRY2=DESIGN/'seed_manifest_retry2.csv'
SEED_RETRY3=DESIGN/'seed_manifest_retry3.csv'
THRESHOLD=TASK/'outputs/20261213T1015_vr_full_episode/R_thresholds_frozen.json'
MODEL_RUN=PART2/'s3a_p_continuous/outputs/20261212T1905_continuous_p_pilot_retry2'
PREVIOUS_MANIFEST=TASK/'outputs/20261214T1030_rn_quality_formal_retry1/checkpoint_manifest.json'
DEFAULT_RUN='20261213T2125_unknown_rho_calibration_retry3'
RHO_TRUE=(0.20,0.55,0.85); RHO_GRID=np.round(np.arange(0,.951,.01),8); RHO_CANDIDATES=np.round(np.arange(0,.951,.05),8)
METHODS=('N_no_measurement','fixed_rho_global','rho_zero_diagnostic','posterior_mean_rho_plugin','bayesian_marginal_likelihood','max_q_regret','expected_q_regret','known_true_rho_oracle')
PROB_METHODS=('fixed_rho_global','rho_zero_diagnostic','posterior_mean_rho_plugin','bayesian_marginal_likelihood','known_true_rho_oracle')
THRESHOLDS=(.16,.13,.19,.14,.12); SIGMA=.4; EPS=1e-6; CAP=5; HORIZON=51; TIE=1e-12
SMOKE_REP=5; SMOKE_RHO=3; SMOKE_EP=2; DEV_EP_PER_RHO=20; FORMAL_BATCHES=10; FORMAL_EP_PER_BATCH=10

def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
 return h.hexdigest()
def readj(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def writej(p,x):Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2,default=core.r2.json_default)+'\n',encoding='utf-8')
def writecsv(p,rows):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
 if not rows:p.write_text('',encoding='utf-8');return
 with p.open('w',newline='',encoding='utf-8') as f:
  w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)),extrasaction='ignore');w.writeheader();w.writerows(rows)
def writegz(p,rows):
 with gzip.open(p,'wt',newline='',encoding='utf-8') as f:
  if rows:
   w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)),extrasaction='ignore');w.writeheader();w.writerows(rows)
def ci(a):
 x=np.asarray(a,dtype=np.float64);n=len(x);m=float(x.mean()) if n else None
 if n<2:return {'n':n,'mean':m,'ci95_low':None,'ci95_high':None,'df':max(0,n-1)}
 h=float(stats.t.ppf(.975,n-1)*x.std(ddof=1)/math.sqrt(n))
 return {'n':n,'mean':m,'sd':float(x.std(ddof=1)),'ci95_low':m-h,'ci95_high':m+h,'df':n-1}
def logit(p):
 p=float(p);return math.log(p)-math.log1p(-p)
def sigmoid(x):
 if x>=0:return 1/(1+math.exp(-x)) if x<746 else 1.
 e=math.exp(x) if x>-746 else 0.;return e/(1+e)
def logsumexp(x):
 a=np.asarray(x,dtype=np.float64);m=float(np.max(a));return m+math.log(float(np.exp(a-m).sum()))
def posterior_rho(d):
 d=np.asarray(d,dtype=np.float64);v=2*SIGMA*SIGMA*(1-RHO_GRID)
 ll=-.5*len(d)*np.log(v)-np.square(d).sum()/(2*v)
 z=ll-logsumexp(ll);w=np.exp(z);w=w/w.sum()
 return {'grid':RHO_GRID.copy(),'weights':w,'mean':float(w@RHO_GRID),'q05':float(RHO_GRID[np.searchsorted(np.cumsum(w),.05,side='left')]),'q95':float(RHO_GRID[min(len(w)-1,np.searchsorted(np.cumsum(w),.95,side='left'))]),'log_likelihood':ll}
def recover_x1(p_source):
 p=min(1-EPS,max(EPS,float(p_source)));return .5+SIGMA*SIGMA*logit(p),p!=float(p_source)
def normal_logpdf(x,mu,var):return -.5*(math.log(2*math.pi*var)+(x-mu)*(x-mu)/var)
def conditional_means(x1,c,rho):return float(c+rho*(x1-c)),SIGMA*SIGMA*(1-rho*rho)
def gen_second(c,x1,rho,z):return float(c+SIGMA*(rho*(x1-c)/SIGMA+math.sqrt(1-rho*rho)*z))
def posterior_fixed(p_policy,x1,x2,rho):
 p=min(1-EPS,max(EPS,float(p_policy)));m0,v=conditional_means(x1,0,rho);m1,_=conditional_means(x1,1,rho)
 llr=normal_logpdf(x2,m1,v)-normal_logpdf(x2,m0,v);raw=sigmoid(logit(p)+llr);post=min(1-EPS,max(EPS,raw))
 return {'p':float(np.float32(post)),'raw':raw,'clipped':post!=raw,'prior_clipped':p!=float(p_policy),'llr':llr}
def posterior_bayes(p_policy,x1,x2,rp):
 p=min(1-EPS,max(EPS,float(p_policy)));lw=np.log(np.maximum(rp['weights'],1e-300));lm=[]
 for c in (0,1):
  mus=np.asarray([conditional_means(x1,c,float(r))[0] for r in rp['grid']]);vs=SIGMA*SIGMA*(1-rp['grid']**2)
  lm.append(logsumexp(lw+np.asarray([normal_logpdf(x2,float(mu),float(v)) for mu,v in zip(mus,vs)])))
 raw=sigmoid(logit(p)+lm[1]-lm[0]);post=min(1-EPS,max(EPS,raw))
 return {'p':float(np.float32(post)),'raw':raw,'clipped':post!=raw,'prior_clipped':p!=float(p_policy),'llr':lm[1]-lm[0]}
def posterior_for_method(name,p_policy,x1,x2,rp,fixed_rho):
 # No C or true rho enters this non-oracle interface.
 if name=='fixed_rho_global':return posterior_fixed(p_policy,x1,x2,float(fixed_rho))
 if name=='rho_zero_diagnostic':return posterior_fixed(p_policy,x1,x2,0.)
 if name=='posterior_mean_rho_plugin':return posterior_fixed(p_policy,x1,x2,rp['mean'])
 if name=='bayesian_marginal_likelihood':return posterior_bayes(p_policy,x1,x2,rp)
 raise ValueError(f'{name} returns an action directly')
def build_bobs(raw,p):return core.r1.bobs_from_raw(np.asarray(raw,dtype=np.float32),float(p))
def qvector(model,obs):return core.r2.torch_q(model,np.asarray(obs,dtype=np.float32))
def regret_bundle(model,raw,p_policy,x1,x2,rp):
 lo,hi=rp['q05'],rp['q95'];points=np.linspace(lo,hi,11,dtype=np.float64)
 mass=np.where((rp['grid']>=lo-1e-12)&(rp['grid']<=hi+1e-12),rp['weights'],0.)
 weights=np.zeros(11,dtype=np.float64)
 for rho,w in zip(rp['grid'],mass):
  if w:weights[int(np.argmin(np.abs(points-rho)))]+=float(w)
 if weights.sum()<=0:raise RuntimeError('zero posterior mass in regret interval')
 weights/=weights.sum();qs=[];ps=[]
 for rho in points:
  po=posterior_fixed(p_policy,x1,x2,float(rho));ps.append(po['p']);qs.append(qvector(model,build_bobs(raw,po['p'])))
 qmat=np.asarray(qs,dtype=np.float64);reg=qmat.max(axis=1,keepdims=True)-qmat
 worst=reg.max(axis=0);expected=weights@reg
 amax=int(np.flatnonzero(worst<=worst.min()+TIE)[0]);aexp=int(np.flatnonzero(expected<=expected.min()+TIE)[0])
 payload={'rho_points':points.tolist(),'weights':weights.tolist(),'p_prime_grid':ps,'q_matrix':qmat.tolist(),'worst_regret':worst.tolist(),'expected_regret':expected.tolist(),'action_max':amax,'action_expected':aexp}
 payload['digest']=hashlib.sha256(json.dumps(payload,sort_keys=True,separators=(',',':')).encode()).hexdigest()
 return payload
def measure_gate(a,p,t,n,threshold):
 if t<1 or n>=CAP:return False,'step_or_episode_cap',None
 if a==2:risk=float(p);label='action2_P'
 elif a==3:risk=1-float(p);label='action3_1_minus_P'
 else:return False,'raw_action_wait' if a==0 else 'raw_action_generic',None
 return risk>threshold,(label+('_above' if risk>threshold else '_not_above')),risk
def patch_sample_trace(cls):
 original=cls.sample_context
 def traced(self,chosen_rng,input_sigma,class_balance=.5):
  twin=copy.deepcopy(chosen_rng);result=original(self,chosen_rng,input_sigma,class_balance)
  c=int(twin.choice(2,p=np.array([class_balance,1-class_balance])));x=float(np.array([0.,1.])[c]+input_sigma*twin.standard_normal())
  self._quality_trace={'C':c,'x1':x};return result
 cls.sample_context=traced;return original

class SeedBook:
 def __init__(self,path):
  with Path(path).open(newline='',encoding='utf-8') as f:self.rows={(r['stream'],int(r['index'])):int(r['seed']) for r in csv.DictReader(f)}
 def get(self,stream,index):return self.rows[(stream,int(index))]
def hist_seed_audit(out,seed_path):
 pat=re.compile(rb'(?<!\d)\d{9,10}(?!\d)');skip={'.git','.venv','venv','__pycache__','.pytest_cache','node_modules','.next','dist','build','s2_env'};hist=set();sources=[];unread=[]
 for p in ROOT.rglob('*'):
  if not p.is_file() or TASK in p.parents or out in p.parents or any(s in skip or s.startswith('.venv') for s in p.parts):continue
  if p.suffix.lower() not in {'.json','.csv','.jsonl','.md','.py','.yaml','.yml','.txt'}:continue
  try:
   if p.stat().st_size>5_000_000:continue
   vals={int(x) for x in pat.findall(p.read_bytes())}
   if vals:hist.update(vals);sources.append(str(p.relative_to(ROOT)))
  except Exception as e:unread.append({'path':str(p.relative_to(ROOT)),'error':type(e).__name__})
 # Parse historic task seed manifests, excluding only the approved reservation used by this run.
 for p in TASK.rglob('*seed*.csv'):
  if not p.is_file() or p.resolve() in (SEED_PROPOSAL.resolve(),SEED_RETRY.resolve(),SEED_RETRY2.resolve(),SEED_RETRY3.resolve()) or out in p.parents:continue
  try:
   with p.open(newline='',encoding='utf-8') as f:
    for r in csv.DictReader(f):
     try:hist.add(int(r['seed']))
     except (KeyError,ValueError):pass
  except Exception as e:unread.append({'path':str(p.relative_to(ROOT)),'error':type(e).__name__})
 with Path(seed_path).open(newline='',encoding='utf-8') as f:proposed=[int(r['seed']) for r in csv.DictReader(f)]
 overlap=sorted(set(proposed)&hist);ok=len(proposed)==97800 and len(set(proposed))==97800 and not overlap and not unread
 result={'status':'passed' if ok else 'failed','proposed_count':len(proposed),'unique_count':len(set(proposed)),'historical_distinct_values':len(hist),'historical_source_files':len(set(sources)),'overlap':overlap,'unreadable_sources':unread,'method':'fresh 9–10 digit text scan outside task plus prior task seed CSV parse; only approved current seed reservation excluded'}
 audit_path=out/'seed_history_audit_prerun.json'
 if audit_path.exists():
  if readj(audit_path)!=result:raise RuntimeError('refusing to replace a different prior seed audit')
 else:writej(audit_path,result)
 if not ok:raise RuntimeError('seed audit failed: '+json.dumps(result))
 rows=[{'stream':r['stream'],'index':int(r['index']),'seed':int(r['seed'])} for r in csv.DictReader(Path(seed_path).open(newline='',encoding='utf-8'))]
 verified=out/'seed_manifest_verified.csv'
 if verified.exists():
  with verified.open(newline='',encoding='utf-8') as f:old=list(csv.DictReader(f))
  if old!=[{'stream':x['stream'],'index':str(x['index']),'seed':str(x['seed'])} for x in rows]:raise RuntimeError('refusing to replace a different verified seed manifest')
 else:writecsv(verified,rows)
 return result
def protected_baseline(out):
 baseline=readj(DESIGN/'protected_sha256_at_design.json');changed=[]
 for rel,x in baseline.items():
  p=ROOT/rel
  if not p.is_file() or sha(p)!=x['sha256']:changed.append(rel)
 if changed:raise RuntimeError(f'protected design baseline changed: {changed}')
 add=[HERE,DESIGN/'PLAN.md',DESIGN/'CONFIG_DRAFT.json',DESIGN/'seed_manifest_proposed.csv',DESIGN/'seed_overlap_audit_proposed.json']
 protected=dict(baseline)
 for p in add:protected[str(p.relative_to(ROOT))]={'sha256':sha(p),'size_bytes':p.stat().st_size}
 staged=subprocess.run(['git','diff','--cached','--binary'],cwd=ROOT,capture_output=True,check=True).stdout
 writej(out/'protection_before.json',{'protected_file_count':len(protected),'protected_sha256':{k:(v['sha256'] if isinstance(v,dict) else v) for k,v in protected.items()},'git_index_sha256':sha(ROOT/'.git/index'),'staged_patch_sha256':hashlib.sha256(staged).hexdigest(),'git_status_short':subprocess.run(['git','status','--short'],cwd=ROOT,text=True,capture_output=True,check=True).stdout})
def verify_protection(out,manifest_name='protection_before.json'):
 b=readj(out/manifest_name);changed=[];missing=[]
 for rel,h in b['protected_sha256'].items():
  p=ROOT/rel
  if not p.is_file():missing.append(rel)
  elif sha(p)!=h:changed.append(rel)
 staged=subprocess.run(['git','diff','--cached','--binary'],cwd=ROOT,capture_output=True,check=True).stdout
 result={'protected_file_count':len(b['protected_sha256']),'changed':changed,'missing':missing,'git_index_unchanged':sha(ROOT/'.git/index')==b['git_index_sha256'],'staged_patch_unchanged':hashlib.sha256(staged).hexdigest()==b['staged_patch_sha256'],'git_status_short_after':subprocess.run(['git','status','--short'],cwd=ROOT,text=True,capture_output=True,check=True).stdout}
 writej(out/'protection_after.json',result)
 if changed or missing or not result['git_index_unchanged'] or not result['staged_patch_unchanged']:raise RuntimeError(f'protection audit failed: {result}')
 return result
def capture_formal_protection(out):
 path=out/'protection_before_formal.json'
 if path.exists():raise FileExistsError('formal protection snapshot already exists')
 base=readj(DESIGN/'protected_sha256_at_design.json');protected={k:v['sha256'] for k,v in base.items()}
 extras=[HERE,DESIGN/'PLAN.md',DESIGN/'CONFIG_DRAFT.json',DESIGN/'seed_manifest_retry3.csv',DESIGN/'seed_overlap_audit_retry3.json',out/'seed_manifest_verified.csv',out/'frozen_config_formal.json',out/'fixed_rho_selected.json',out/'fixed_rho_development_episodes.csv',out/'fixed_rho_candidate_summary.csv',out/'checkpoint_manifest.json']
 for p in extras:
  if not p.is_file():raise FileNotFoundError(p)
  protected[str(p.relative_to(ROOT))]=sha(p)
 staged=subprocess.run(['git','diff','--cached','--binary'],cwd=ROOT,capture_output=True,check=True).stdout
 writej(path,{'protected_file_count':len(protected),'protected_sha256':protected,'git_index_sha256':sha(ROOT/'.git/index'),'staged_patch_sha256':hashlib.sha256(staged).hexdigest(),'git_status_short':subprocess.run(['git','status','--short'],cwd=ROOT,text=True,capture_output=True,check=True).stdout})
def setup_models():
 s3=readj(core.S3);kwargs=core.condition_kwargs(s3,'P_medium_noise')
 if float(kwargs.get('sigma',-1))!=SIGMA or int(kwargs.get('n_version',-1))!=0:raise RuntimeError('S3A P_medium_noise mismatch')
 upstream=verify_upstream(s3['upstream'])
 if not all(upstream.get(k) for k in ('commit_matches','worktree_clean','sha256_matches')):raise RuntimeError(f'upstream verification failed: {upstream}')
 cls=import_env_class(s3['upstream']);ckmeta,models=core.prior.checkpoint_manifest()
 prior=readj(PREVIOUS_MANIFEST)['checkpoints']
 if len(models)!=5 or len(ckmeta)!=5:raise RuntimeError('expected five B continuous-P checkpoints')
 for i in range(5):
  if ckmeta[i]['sha256']!=prior[i]['sha256'] or core.prior.dqn_fingerprint(models[i])!=ckmeta[i]['fingerprint']:raise RuntimeError(f'checkpoint mismatch at repeat {i}')
 tr=readj(THRESHOLD)['thresholds_by_checkpoint'];thresholds=[float(tr[str(i)]['R_threshold']) for i in range(5)]
 if thresholds!=list(THRESHOLDS):raise RuntimeError(f'frozen R threshold mismatch: {thresholds}')
 return cls,kwargs,models,ckmeta,upstream
def sample_calibration(rho,rep,rhoi,batch,book,stream):
 rows=[];d=[]
 idxbase=(rep*3+rhoi)*16 if stream=='smoke_calibration_pairs' else ((rep*3+rhoi)*10+batch)*16
 for i in range(16):
  seed=book.get(stream,idxbase+i);rng=np.random.default_rng(seed);c=int(rng.integers(0,2));z1=float(rng.standard_normal());z2=float(rng.standard_normal())
  x1=c+SIGMA*z1;x2=c+SIGMA*(rho*z1+math.sqrt(1-rho*rho)*z2);delta=x2-x1;d.append(delta)
  # Deliberately omit C and rho labels from the calibration table.
  rows.append({'repeat':rep,'batch':batch,'pair_index':i,'x1':x1,'x2':x2,'difference_d':delta,'seed':seed})
 rp=posterior_rho(d)
 return rows,rp
def posterior_record(rep,rho,rhoi,batch,rp):
 return {'repeat':rep,'rho_true_diagnostic':rho,'rho_scenario_index':rhoi,'batch':batch,'n_pairs':16,'posterior_mean_rho':rp['mean'],'posterior_q05':rp['q05'],'posterior_q95':rp['q95'],'posterior_weights_json':json.dumps(rp['weights'].tolist(),separators=(',',':')),'rho_grid_json':json.dumps(rp['grid'].tolist(),separators=(',',':'))}
def one_episode(cls,kwargs,model,rep,scenario,episode_seed,zstream,book,method,true_rho,rho_post,fixed_rho,calibration_batch,phase):
 env=core.prior.base.make_env(cls,kwargs,0,'P',100.0,'unknown_rho_episode','P_medium_noise',method,rep)
 obs,_=env.reset(seed=int(episode_seed));done=False;steps=[];total=0.;measurements=messages=custom=correct=0;clips={'x1':0,'prior':0,'posterior':0}
 while not done:
  t=int(env._step);raw=np.asarray(obs,dtype=np.float32);p_policy=float(raw[0]);a0,bobs=core.eval_action(model,raw)
  _,up=core.prior.base.wrapped_parts(env);p_source=float(up.get_P());c=int((env._truth or {}).get('true_C'))
  if not math.isfinite(p_source) or not 0<=p_source<=1:raise RuntimeError('invalid action-time P_source')
  trace=getattr(up,'_quality_trace',None);trace_error=''
  if trace is not None:
   if int(trace['C'])!=c:raise RuntimeError('smoke trace C differs from action-time environment context')
   trace_x1,_=recover_x1(p_source);trace_error=abs(trace_x1-float(trace['x1']))
  eligible=method!='N_no_measurement' and t>=1 and measurements<CAP;take,reason,risk=measure_gate(a0,p_policy,t,measurements,THRESHOLDS[rep]) if method!='N_no_measurement' else (False,'never',None)
  executed=a0;updated=bobs;actual={};bundle={};z='';x1='';x2='';rho_assumed='';pprime=''
  if take:
   seed=book.get(zstream,scenario*HORIZON+t);z=float(np.random.default_rng(seed).standard_normal());x1,x1clip=recover_x1(p_source);actual['x1_probability_clipped']=x1clip
   x2=gen_second(c,x1,float(true_rho),z);measurements+=1
   if method in ('max_q_regret','expected_q_regret'):
    bundle=regret_bundle(model,raw,p_policy,x1,x2,rho_post);executed=bundle['action_max'] if method=='max_q_regret' else bundle['action_expected'];clips['x1']+=int(x1clip)
    updated=bobs
   else:
    if method=='bayesian_marginal_likelihood':rho_assumed='marginalized';po=posterior_for_method(method,p_policy,x1,x2,rho_post,fixed_rho)
    else:
     rho_use=float(true_rho) if method=='known_true_rho_oracle' else (0. if method=='rho_zero_diagnostic' else (rho_post['mean'] if method=='posterior_mean_rho_plugin' else (fixed_rho if method=='fixed_rho_global' else None)))
     if rho_use is None:raise RuntimeError(f'no rho mapping for {method}')
     rho_assumed=rho_use
     po=posterior_fixed(p_policy,x1,x2,rho_use) if method=='known_true_rho_oracle' else posterior_for_method(method,p_policy,x1,x2,rho_post,fixed_rho)
    pprime=po['p'];actual.update(po);actual['x1_probability_clipped']=x1clip;actual['rho_assumed']=rho_assumed
    clips['x1']+=int(x1clip);clips['prior']+=int(po.get('prior_clipped',False));clips['posterior']+=int(po['clipped'])
    updated=build_bobs(raw,pprime);executed,_=core.eval_action_from_bobs(model,updated)
  next_obs,_r,term,trunc,_=env.step(int(executed))
  if trunc:raise RuntimeError('unexpected truncation')
  row=dict(env.rows[-1]);reward=float(row['reward_raw']);total+=reward;messages+=int(executed!=0);custom+=int(executed in (2,3));correct+=int(executed in (2,3) and executed==2+c)
  row.update(phase=phase,method=method,repeat=rep,scenario_index=scenario,episode=scenario,env_seed=episode_seed,calibration_batch=calibration_batch,decision_t=t,
   P_source_before_action=p_source,P_policy=float(raw[0]),C_diagnostic=c,rho_true_diagnostic=true_rho,
   raw_dqn_action=a0,executed_action=int(executed),raw_b_observation=json.dumps(np.asarray(bobs).tolist(),separators=(',',':')),
   executed_b_observation=json.dumps(np.asarray(updated).tolist(),separators=(',',':')),measurement_eligible=bool(eligible),measurement_taken=bool(take),measurement_reason=reason,R_risk=risk if risk is not None else '',
   measurement_z=z if take else '',x1_reconstructed=x1 if take else '',x2=x2 if take else '',rho_assumed=rho_assumed,
   P_prime=pprime if pprime!='' else '',P_prime_unclipped=actual.get('raw',''),
   x1_probability_clipped=actual.get('x1_probability_clipped',False),prior_probability_clipped=actual.get('prior_clipped',False),posterior_probability_clipped=actual.get('clipped',False),
   posterior_mean_rho=(rho_post['mean'] if rho_post else ''),posterior_q05=(rho_post['q05'] if rho_post else ''),posterior_q95=(rho_post['q95'] if rho_post else ''),
   regret_rho_points_json=json.dumps(bundle.get('rho_points',[]),separators=(',',':')),regret_weights_json=json.dumps(bundle.get('weights',[]),separators=(',',':')),
   regret_q_matrix_json=json.dumps(bundle.get('q_matrix',[]),separators=(',',':')),regret_digest=bundle.get('digest',''),
   max_regret_action=bundle.get('action_max',''),expected_regret_action=bundle.get('action_expected',''),reward_raw=reward,
   termination_reasons=row.get('termination_reasons',''),rng_state_digest=core.prior.base.state_digest(up),x1_trace_abs_error=trace_error)
  steps.append(row);obs=np.asarray(next_obs,dtype=np.float32);done=bool(term)
 last=steps[-1];n=len(steps);dis='disengagement' in str(last.get('termination_reasons',''))
 ep={'phase':phase,'method':method,'repeat':rep,'scenario_index':scenario,'episode':scenario,'env_seed':int(episode_seed),'true_rho_diagnostic':true_rho,'calibration_batch':calibration_batch,
  'return_raw':total,'steps':n,'measurements':measurements,'messages':messages,'customized':custom,'customized_correct':correct,'customized_match_rate':correct/custom if custom else 'N/A',
  'strict_early_exit':bool(dis and n<HORIZON),'disengaged_at_step_51':bool(dis and n==HORIZON),'termination_reasons':last.get('termination_reasons',''),
  'x1_reconstruction_clips':clips['x1'],'prior_probability_clips':clips['prior'],'posterior_probability_clips':clips['posterior']}
 env.close();return ep,steps
def run_scenario(cls,kwargs,model,rep,scenario,envseed,zstream,book,true_rho,rho_post,fixed_rho,calbatch,methods,phase):
 eps=[];allsteps={};
 for method in methods:
  ep,steps=one_episode(cls,kwargs,model,rep,scenario,envseed,zstream,book,method,true_rho,rho_post,fixed_rho,calbatch,phase);eps.append(ep);allsteps[method]=steps
 audits=[];ref=allsteps['N_no_measurement']
 for method in methods:
  if method=='N_no_measurement':continue
  cur=allsteps[method];common=min(len(ref),len(cur));bad=[]
  for t in range(common):
   a,b=ref[t],cur[t]
   if int(a['C_diagnostic'])!=int(b['C_diagnostic']) or float(a['P_source_before_action'])!=float(b['P_source_before_action']) or a['rng_state_digest']!=b['rng_state_digest']:bad.append(t)
  if bad:raise RuntimeError(f'paired environment prefix mismatch {method} scene={scenario} t={bad[:3]}')
  audits.append({'repeat':rep,'scenario_index':scenario,'method':method,'common_steps':common,'mismatches':0})
 # Confirm regret choices share their exact Q bundle whenever the policy-visible state matches.
 mx={int(x['decision_t']):x for x in allsteps.get('max_q_regret',[])};ex={int(x['decision_t']):x for x in allsteps.get('expected_q_regret',[])}
 for t in set(mx)&set(ex):
  a,b=mx[t],ex[t]
  if a['measurement_taken'] and b['measurement_taken'] and a['raw_b_observation']==b['raw_b_observation'] and a['x2']==b['x2']:
   if a['regret_digest']!=b['regret_digest']:raise RuntimeError('max/expected regret did not reuse the same rho grid/Q/weights')
 pairs={'repeat':rep,'scenario_index':scenario,'env_seed':envseed,'true_rho_diagnostic':true_rho,'calibration_batch':calbatch}
 for ep in eps:pairs[ep['method']+'_return_raw']=ep['return_raw'];pairs[ep['method']+'_measurements']=ep['measurements'];pairs[ep['method']+'_messages']=ep['messages'];pairs[ep['method']+'_steps']=ep['steps'];pairs[ep['method']+'_strict_exit']=ep['strict_early_exit']
 return eps,[s for m in methods for s in allsteps[m]],pairs,audits,allsteps.get('known_true_rho_oracle',[])

def calibration_bundle(book,formal=True):
 raw=[];records=[];bundles={};stream='formal_calibration_pairs' if formal else 'smoke_calibration_pairs'
 n_batch=10 if formal else 1
 for r in range(5):
  for rhoi,rho in enumerate(RHO_TRUE):
   for b in range(n_batch):
    rows,rp=sample_calibration(rho,r,rhoi,b,book,stream);raw.extend(rows);records.append(posterior_record(r,rho,rhoi,b,rp));bundles[(r,rhoi,b)]=rp
 return raw,records,bundles
def scenario_indices(phase):
 if phase=='smoke':
  for r in range(5):
   for ri,rho in enumerate(RHO_TRUE):
    for e in range(2):yield r,ri,0,e,r*6+ri*2+e
 elif phase=='formal':
  for r in range(5):
   for ri,rho in enumerate(RHO_TRUE):
    for b in range(10):
     for e in range(10):yield r,ri,b,e,r*300+ri*100+b*10+e
def development_scenarios():
 for r in range(5):
  for ri,rho in enumerate(RHO_TRUE):
   for e in range(DEV_EP_PER_RHO):yield r,ri,e,r*60+ri*20+e
def seed_for_scenario(book,phase,scenario,t=None):
 if phase=='smoke':return book.get('smoke_environment',scenario) if t is None else book.get('smoke_read_innovation',scenario*HORIZON+t)
 if phase=='development':return book.get('development_environment',scenario) if t is None else book.get('development_read_innovation',scenario*HORIZON+t)
 return book.get('formal_environment',scenario) if t is None else book.get('formal_read_innovation',scenario*HORIZON+t)
def batch_seed_index(rep,rhoi,batch,pair):return (rep*3+rhoi)*16+pair if batch is None else ((rep*3+rhoi)*10+batch)*16+pair
def small_summary(episodes):
 out={}
 for rho in RHO_TRUE:
  for method in METHODS:
   es=[x for x in episodes if abs(float(x['true_rho_diagnostic'])-rho)<1e-12 and x['method']==method]
   out[f'{rho:.2f}|{method}']={'n':len(es),'mean_return_raw':float(np.mean([float(x['return_raw']) for x in es])) if es else None,'measurements':sum(int(x['measurements']) for x in es)}
 return out
def posterior_diagnostics(oracle_steps,rp,fixed_rho):
 out=[]
 for s in oracle_steps:
  if not s['measurement_taken']:continue
  for method in PROB_METHODS:
   po=posterior_fixed(float(s['P_policy']),float(s['x1_reconstructed']),float(s['x2']),float(s['rho_true_diagnostic'])) if method=='known_true_rho_oracle' else posterior_for_method(method,float(s['P_policy']),float(s['x1_reconstructed']),float(s['x2']),rp,fixed_rho)
   p=po['p'];c=int(s['C_diagnostic'])
   out.append({'repeat':s['repeat'],'scenario_index':s['scenario_index'],'decision_t':s['decision_t'],'calibration_batch':s['calibration_batch'],'rho_true_diagnostic':s['rho_true_diagnostic'],'event_source':'known_true_rho_oracle_actual_measurement','diagnostic_method':method,'P_prime':p,'C_label_offline_only':c,'brier':(p-c)**2,'high_confidence_wrong':bool((p>=.90 and c==0) or (p<=.10 and c==1)),'P_gt_0_5':bool(p>.5)})
 return out
def regret_action_changes(steps):
 by={(int(s['repeat']),int(s['scenario_index']),int(s['decision_t']),s['method']):s for s in steps};rows=[]
 for (r,scene,t,m),s in by.items():
  if m not in ('max_q_regret','expected_q_regret'):continue
  b=by.get((r,scene,t,'bayesian_marginal_likelihood'))
  if not b or not (s['measurement_taken'] and b['measurement_taken']):continue
  if s['raw_b_observation']!=b['raw_b_observation'] or s['x2']!=b['x2']:continue
  rows.append({'repeat':r,'scenario_index':scene,'decision_t':t,'rho_true_diagnostic':s['rho_true_diagnostic'],'method':m,'bayes_action':int(b['executed_action']),'regret_action':int(s['executed_action']),'changed':bool(int(b['executed_action'])!=int(s['executed_action'])),'raw_observation':s['raw_b_observation'],'shared_x2':s['x2'],'max_regret_action':s['max_regret_action'],'expected_regret_action':s['expected_regret_action']})
 return rows
def regret_action_changes_stream(path):
 result=[];current_key=None;bucket=[]
 def flush(items):
  wanted={(int(s['decision_t']),s['method']):s for s in items if s['method'] in ('bayesian_marginal_likelihood','max_q_regret','expected_q_regret')}
  for (t,m),s in list(wanted.items()):
   if m not in ('max_q_regret','expected_q_regret'):continue
   b=wanted.get((t,'bayesian_marginal_likelihood'))
   if not b or s['measurement_taken'].lower()!='true' or b['measurement_taken'].lower()!='true':continue
   if s['raw_b_observation']!=b['raw_b_observation'] or s['x2']!=b['x2']:continue
   result.append({'repeat':int(s['repeat']),'scenario_index':int(s['scenario_index']),'decision_t':t,'rho_true_diagnostic':float(s['rho_true_diagnostic']),'method':m,'bayes_action':int(b['executed_action']),'regret_action':int(s['executed_action']),'changed':int(b['executed_action'])!=int(s['executed_action']),'raw_observation':s['raw_b_observation'],'shared_x2':s['x2']})
 with gzip.open(path,'rt',newline='',encoding='utf-8') as f:
  for row in csv.DictReader(f):
   key=(row['repeat'],row['scenario_index'])
   if current_key is not None and key!=current_key:flush(bucket);bucket=[]
   current_key=key
   if row['method'] in ('bayesian_marginal_likelihood','max_q_regret','expected_q_regret'):bucket.append(row)
 if bucket:flush(bucket)
 return result
def summarize(episodes,pairs,diagnostics,cal_records,steps=None,precomputed_changes=None):
 groups={};modelmeans={};contrasts={}
 for rho in RHO_TRUE:
  for m in METHODS:
   es=[e for e in episodes if e['method']==m and abs(float(e['true_rho_diagnostic'])-rho)<1e-12]
   groups[f'{rho:.2f}|{m}']={'episodes':len(es),'mean_return_raw':float(np.mean([float(x['return_raw']) for x in es])) if es else None,'mean_measurements':float(np.mean([int(x['measurements']) for x in es])) if es else None,'mean_messages':float(np.mean([int(x['messages']) for x in es])) if es else None,'mean_steps':float(np.mean([int(x['steps']) for x in es])) if es else None,'strict_early_exit_rate':float(np.mean([bool(x['strict_early_exit']) for x in es])) if es else None,'customized_match_rate':(sum(int(x['customized_correct']) for x in es)/sum(int(x['customized']) for x in es)) if es and sum(int(x['customized']) for x in es) else None,'measurement_count_distribution':{str(i):sum(int(x['measurements'])==i for x in es) for i in range(6)},'x1_clips':sum(int(x['x1_reconstruction_clips']) for x in es),'prior_clips':sum(int(x['prior_probability_clips']) for x in es),'posterior_clips':sum(int(x['posterior_probability_clips']) for x in es)}
 for rho in RHO_TRUE:
  rho_pairs=[p for p in pairs if abs(float(p['true_rho_diagnostic'])-rho)<1e-12]
  names=[('max_q_regret','bayesian_marginal_likelihood','max_regret_minus_bayesian'),('max_q_regret','expected_q_regret','max_regret_minus_expected')]
  names += [(m,'N_no_measurement',m+'_minus_N') for m in METHODS if m!='N_no_measurement']
  names += [('max_q_regret','posterior_mean_rho_plugin','max_minus_point'),('max_q_regret','fixed_rho_global','max_minus_fixed')]
  for a,b,label in names:
   mv=[]
   for r in range(5):
    batches=[]
    for batch in range(10):
     rows=[p for p in rho_pairs if int(p['repeat'])==r and int(p['calibration_batch'])==batch]
     if rows:batches.append(float(np.mean([float(x[a+'_return_raw'])-float(x[b+'_return_raw']) for x in rows])))
    if batches:mv.append(float(np.mean(batches)))
   contrasts[f'{rho:.2f}|{label}']={'per_model_mean_paired_difference':mv,'ci95_descriptive_across_models':ci(mv),'models':5,'batches_averaged_within_model':10}
 diag_summary={}
 for rho in RHO_TRUE:
  for m in PROB_METHODS:
   ds=[d for d in diagnostics if d['diagnostic_method']==m and abs(float(d['rho_true_diagnostic'])-rho)<1e-12]
   per=[]
   for r in range(5):
    rr=[d for d in ds if int(d['repeat'])==r]
    if rr:per.append({'repeat':r,'n':len(rr),'brier':float(np.mean([float(x['brier']) for x in rr])),'high_confidence_wrong_n':sum(bool(x['high_confidence_wrong']) for x in rr),'high_confidence_wrong_rate':float(np.mean([bool(x['high_confidence_wrong']) for x in rr]))})
   diag_summary[f'{rho:.2f}|{m}']={'event_source':'known_true_rho_oracle_actual_measurement','n':len(ds),'brier':float(np.mean([float(x['brier']) for x in ds])) if ds else None,'high_confidence_wrong_n':sum(bool(x['high_confidence_wrong']) for x in ds),'high_confidence_wrong_rate':float(np.mean([bool(x['high_confidence_wrong']) for x in ds])) if ds else None,'per_model':per}
 changes=precomputed_changes if precomputed_changes is not None else regret_action_changes(steps or []);change_summary={}
 for rho in RHO_TRUE:
  for m in ('max_q_regret','expected_q_regret'):
   rr=[x for x in changes if x['method']==m and abs(float(x['rho_true_diagnostic'])-rho)<1e-12]
   change_summary[f'{rho:.2f}|{m}']={'shared_same_state_measurements':len(rr),'changed_vs_bayesian_n':sum(bool(x['changed']) for x in rr),'changed_vs_bayesian_rate':float(np.mean([bool(x['changed']) for x in rr])) if rr else None,'action_pairs':{f"{a}->{b}":sum(int(x['bayes_action'])==a and int(x['regret_action'])==b for x in rr) for a in range(4) for b in range(4) if a!=b}}
 return {'primary':'rho=.85 max_q_regret minus bayesian_marginal_likelihood raw full-episode reward','secondary':'max_q_regret minus expected_q_regret','statistical_unit':'5 frozen checkpoints; within each checkpoint average paired differences by calibration batch, then average batches; descriptive paired t interval df=4','groups':groups,'contrasts':contrasts,'probability_diagnostics':diag_summary,'regret_action_changes_vs_bayesian_on_shared_states':change_summary,'calibration_batches':len(cal_records),'formal_episode_rows':len(episodes),'paired_scenarios':len(pairs)}
def recheck_summary_from_csv(path):
 with Path(path).open(newline='',encoding='utf-8') as f:eps=list(csv.DictReader(f))
 return small_summary(eps)
def report_markdown(summary,phase):
 names={'N_no_measurement':'N 无加测','fixed_rho_global':'开发集选固定 rho','rho_zero_diagnostic':'rho=0 诊断','posterior_mean_rho_plugin':'后验均值点估计','bayesian_marginal_likelihood':'贝叶斯边缘融合','max_q_regret':'最大 Q 遗憾','expected_q_regret':'期望 Q 遗憾','known_true_rho_oracle':'已知 rho 参照'}
 lines=[f'# 未知读数相关性校准实验：{phase}','',f"主要比较：ρ=.85 最大遗憾−贝叶斯融合；次要比较：最大遗憾−期望遗憾。运行阶段：{phase}。","","## 各 rho 与策略回报/行为","","|ρ|策略|episode|模拟回报|加测/回合|提醒/回合|步数|提前退出率|","|---:|---|---:|---:|---:|---:|---:|---:|"]
 for rho in RHO_TRUE:
  for m in METHODS:
   x=summary['groups'].get(f'{rho:.2f}|{m}',{});lines.append(f"|{rho:.2f}|{names[m]}|{x.get('episodes')}|{x.get('mean_return_raw')}|{x.get('mean_measurements')}|{x.get('mean_messages')}|{x.get('mean_steps')}|{x.get('strict_early_exit_rate')}|")
 lines+=['','## 冻结模型层配对差','','|ρ|比较|五模型差值|均值|描述性95%区间|','|---:|---|---|---:|---:|']
 for key,val in summary['contrasts'].items():
  ci0=val['ci95_descriptive_across_models'];rho,label=key.split('|',1);lines.append(f"|{rho}|{label}|{', '.join(f'{v:+.4f}' for v in val['per_model_mean_paired_difference'])}|{ci0['mean']:.4f}|[{ci0['ci95_low']:.4f}, {ci0['ci95_high']:.4f}]|")
 if summary.get('regret_action_changes_vs_bayesian_on_shared_states'):
  lines+=['','## 遗憾策略与贝叶斯融合的动作变化（同状态、同读数子集）','','|ρ|方法|共同决策点|动作变化次数|变化率|','|---:|---|---:|---:|---:|']
  for key,v in summary['regret_action_changes_vs_bayesian_on_shared_states'].items():lines.append(f"|{key.split('|')[0]}|{key.split('|')[1]}|{v['shared_same_state_measurements']}|{v['changed_vs_bayesian_n']}|{v['changed_vs_bayesian_rate']}|")
 if phase=='formal':
  lines+=['','## 单概率输出诊断','','事件来源统一为 known_true_rho_oracle 的实际加测事件。此诊断离线重算，不表示其他策略实际读到了该事件。','', '|ρ|方法|事件数|Brier|高置信错数/分母|错误率|','|---:|---|---:|---:|---:|---:|']
  for key,v in summary['probability_diagnostics'].items():lines.append(f"|{key.split('|')[0]}|{names[key.split('|')[1]]}|{v['n']}|{v['brier']}|{v['high_confidence_wrong_n']}/{v['n']}|{v['high_confidence_wrong_rate']}|")
 lines+=['','本结果仅适用于 S3A P_medium_noise、已知 σ=.4 的高斯两读数模型、当前冻结 DQN 与模拟奖励，不代表真实用户提醒效果。']
 return '\n'.join(lines)+'\n'

def prepare_run(out,phase,seed_path):
 if phase=='smoke':
  if out.exists():raise FileExistsError(f'refuse existing run-id: {out}')
  out.mkdir(parents=True,exist_ok=False)
 else:
  if not out.is_dir():raise FileNotFoundError('phase requires existing run-id smoke directory')
  if phase=='development' and (out/'development_complete.json').exists():raise FileExistsError('development already complete; use a new run-id')
  if phase=='formal' and not (out/'development_complete.json').exists():raise RuntimeError('formal requires completed development/frozen rho')
  if phase=='development' and any((out/n).exists() for n in ('fixed_rho_development_episodes.csv','fixed_rho_candidate_summary.csv')):raise FileExistsError('partial development output exists; preserve it and use a new run-id')
  if phase=='formal' and any((out/n).exists() for n in ('formal_started.json','formal_episodes.csv','formal_episodes.partial.csv','completion.json')):raise FileExistsError('formal has already started or completed; preserve it and use a new run-id')
 seed_audit=hist_seed_audit(out,seed_path)
 if phase=='smoke':protected_baseline(out)
 return seed_audit,SeedBook(out/'seed_manifest_verified.csv')

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--phase',choices=('smoke','development','formal'),required=True);ap.add_argument('--run-id',default=DEFAULT_RUN);ap.add_argument('--seed-manifest',type=Path,default=SEED_RETRY3);a=ap.parse_args()
 out=TASK/'outputs'/a.run_id;started=time.perf_counter();seed_audit,book=prepare_run(out,a.phase,a.seed_manifest)
 try:
  cls,kwargs,models,ckmeta,upstream=setup_models();ckdoc={'checkpoints':ckmeta,'weights_frozen':True,'model_updates':0,'upstream':upstream}
  if (out/'checkpoint_manifest.json').exists():
   if readj(out/'checkpoint_manifest.json')!=json.loads(json.dumps(ckdoc,default=core.r2.json_default)):raise RuntimeError('refusing to replace a different checkpoint manifest')
  else:writej(out/'checkpoint_manifest.json',ckdoc)
  if a.phase=='smoke':
   # Isolated calibration toy checks plus 30 paired scenarios x eight methods.
   calrows,calrecs,cals=calibration_bundle(book,formal=False);checks={}
   # Seed streams are disjoint; formal and calibration sets cannot alias.
   with (out/'seed_manifest_verified.csv').open(newline='',encoding='utf-8') as f:manifest=list(csv.DictReader(f))
   streams=defaultdict(set)
   for r in manifest:streams[r['stream']].add(int(r['seed']))
   checks['seed_streams_disjoint']=all(not streams[x]&streams[y] for i,x in enumerate(streams) for y in list(streams)[i+1:])
   checks['calibration_formal_split_disjoint']=not bool(streams['smoke_calibration_pairs']&streams['formal_calibration_pairs'] or streams['smoke_environment']&streams['formal_environment'] or streams['smoke_read_innovation']&streams['formal_read_innovation'])
   checks['calibration_pairs_unlabeled']=all('C' not in r and 'rho_true' not in r for r in calrows)
   # Numerical variance check uses an isolated smoke innovation seed and never enters policy inputs.
   rng=np.random.default_rng(book.get('smoke_read_innovation',0));n=50000;corr_checks=[]
   for rho in RHO_TRUE:
    z1=rng.standard_normal(n);z2=rng.standard_normal(n);d=SIGMA*((rho-1)*z1+math.sqrt(1-rho*rho)*z2);target=2*SIGMA*SIGMA*(1-rho);emp=float(np.var(d,ddof=1));corr_checks.append({'rho':rho,'empirical_d_variance':emp,'analytic_variance':target,'abs_error':abs(emp-target)})
   checks['difference_variance_formula']=all(x['abs_error']<.01 for x in corr_checks)
   # Explicit capability boundary: non-oracle update helper receives no true context/rho.
   checks['non_oracle_update_does_not_accept_C_or_true_rho']=not ({'c','true_rho','rho_true'}&set(posterior_for_method.__code__.co_varnames[:posterior_for_method.__code__.co_argcount]))
   # Assert maximum- and expected-regret consume one shared grid, Q matrix and weights bundle.
   probe_seed=book.get('smoke_environment',0);env=core.prior.base.make_env(cls,kwargs,0,'P',100.0,'unknown_rho_smoke_probe','P_medium_noise','probe',0);raw,_=env.reset(seed=probe_seed);m=models[0]
   a0,bo=core.eval_action(m,np.asarray(raw,dtype=np.float32));_,up=core.prior.base.wrapped_parts(env);ps=float(up.get_P());c=int((env._truth or {}).get('true_C'));x1,_=recover_x1(ps);z=float(np.random.default_rng(book.get('smoke_read_innovation',0)).standard_normal());x2=gen_second(c,x1,.55,z);rp=cals[(0,1,0)]
   bundle=regret_bundle(m,np.asarray(raw,dtype=np.float32),float(bo[0]),x1,x2,rp);bundle2=regret_bundle(m,np.asarray(raw,dtype=np.float32),float(bo[0]),x1,x2,rp)
   checks['regret_pair_shares_11_point_grid_Q_values_and_weights']=len(bundle['rho_points'])==11 and len(bundle['q_matrix'])==11 and len(bundle['weights'])==11 and all(len(q)==4 for q in bundle['q_matrix']) and abs(sum(bundle['weights'])-1)<1e-12 and bundle['action_max'] in range(4) and bundle['action_expected'] in range(4) and bundle['rho_points']==bundle2['rho_points'] and bundle['q_matrix']==bundle2['q_matrix'] and bundle['weights']==bundle2['weights']
   env.close()
   # Source trace makes sure x1 inversion still reflects the current S3A read.
   original=patch_sample_trace(cls);eps=[];steps=[];pairs=[];audits=[];diagnostics=[]
   for r,ri,b,e,scenario in scenario_indices('smoke'):
    rho=RHO_TRUE[ri];rp=cals[(r,ri,0)];envseed=seed_for_scenario(book,'smoke',scenario);zstream='smoke_read_innovation'
    ee,ss,pp,aa,oracle=run_scenario(cls,kwargs,models[r],r,scenario,envseed,zstream,book,rho,rp,.4,0,METHODS,'smoke');eps.extend(ee);steps.extend(ss);pairs.append(pp);audits.extend(aa);diagnostics.extend(posterior_diagnostics(oracle,rp,.4))
   cls.sample_context=original
   checks['all_methods_receive_same_calibration_batch_by_scenario']=all(p['calibration_batch']==0 for p in pairs)
   checks['paired_C_P_and_environment_rng_prefix_matches']=all(int(x['mismatches'])==0 for x in audits)
   trace_errors=[float(x['x1_trace_abs_error']) for x in steps if x.get('x1_trace_abs_error') not in ('',None)]
   checks['high_precision_P_reconstructs_upstream_x1']=bool(trace_errors) and max(trace_errors)<=1e-10
   checks['oracle_measurement_events_are_diagnostic_source']=all(d['event_source']=='known_true_rho_oracle_actual_measurement' for d in diagnostics)
   writecsv(out/'smoke_calibration_pairs_unlabeled.csv',calrows);writecsv(out/'smoke_calibration_posteriors.csv',calrecs);writecsv(out/'smoke_episodes.csv',eps);writegz(out/'smoke_steps.csv.gz',steps);writecsv(out/'smoke_pairs.csv',pairs);writecsv(out/'smoke_environment_audit.csv',audits);writecsv(out/'smoke_probability_diagnostic.csv',diagnostics)
   recomputed=recheck_summary_from_csv(out/'smoke_episodes.csv');expected=small_summary(eps);checks['small_sample_summary_recomputes_from_episode_rows']=recomputed==expected
   checks['all_smoke_methods_frozen_no_training']=all(core.prior.dqn_fingerprint(models[i])==ckmeta[i]['fingerprint'] for i in range(5))
   summary={'phase':'smoke','seed_audit':seed_audit,'variance_checks':corr_checks,'summary_recomputed':expected,'episode_rows':len(eps),'paired_scenarios':len(pairs),'diagnostic_source':'known_true_rho_oracle actual measurements'}
   writej(out/'smoke_summary.json',summary);result={'status':'passed' if all(checks.values()) else 'failed','checks':checks,'episode_rows':len(eps),'paired_scenarios':len(pairs),'diagnostic_rows':len(diagnostics),'elapsed_seconds':time.perf_counter()-started}
   writej(out/'smoke_checks.json',result);(out/'smoke_report.md').write_text(report_markdown({'groups':expected,'contrasts':{},'probability_diagnostics':{}},'smoke'),encoding='utf-8')
   if not all(checks.values()):raise RuntimeError('smoke checks failed')
   writej(out/'smoke_complete.json',{'status':'passed','checks':checks,'completed_at':time.time()});verify_protection(out)
   print(json.dumps({'phase':'smoke','status':'passed','run_dir':str(out),'checks':checks,'elapsed_s':time.perf_counter()-started},ensure_ascii=False));return
  if a.phase=='development':
   if not (out/'smoke_complete.json').exists() or readj(out/'smoke_complete.json').get('status')!='passed':raise RuntimeError('development requires passing smoke')
   dev=[];candidate_rows=[]
   for ci0,cand in enumerate(RHO_CANDIDATES):
    cvals=[]
    for r,ri,e,scenario in development_scenarios():
     rho=RHO_TRUE[ri];envseed=seed_for_scenario(book,'development',scenario);ep,steps=one_episode(cls,kwargs,models[r],r,scenario,envseed,'development_read_innovation',book,'fixed_rho_global',rho,None,float(cand),0,'development');ep.update(candidate_rho=float(cand),rho_scenario_index=ri);dev.append(ep);cvals.append(ep['return_raw'])
    candidate_rows.append({'candidate_rho':float(cand),'n_scenarios':len(cvals),'mean_return_raw':float(np.mean(cvals))})
    writecsv(out/'fixed_rho_development_episodes.csv',dev);writecsv(out/'fixed_rho_candidate_summary.csv',candidate_rows)
    print(json.dumps({'phase':'development','candidate':float(cand),'n':len(cvals),'mean_return':float(np.mean(cvals))}),flush=True)
   best=max(x['mean_return_raw'] for x in candidate_rows);chosen=min((x for x in candidate_rows if best-x['mean_return_raw']<=TIE),key=lambda x:x['candidate_rho'])
   selected={'rho_selected':chosen['candidate_rho'],'selection_metric':'pooled raw return on balanced, independent development scenarios','tie_tolerance':TIE,'tie_rule':'smallest rho','candidate_results':candidate_rows,'selection_does_not_receive_true_rho_labels':True,'development_episode_count':len(dev)}
   writej(out/'fixed_rho_selected.json',selected)
   cfg=readj(DESIGN/'CONFIG_DRAFT.json');cfg['status']='frozen_after_development_before_formal';cfg['run_id']=a.run_id;cfg['fixed_rho_selected']=selected;cfg['seed_manifest_verified_sha256']=sha(out/'seed_manifest_verified.csv');cfg['seed_history_audit']=readj(out/'seed_history_audit_prerun.json');cfg['seeds']['manifest']='seed_manifest_verified.csv';cfg['seeds']['seed_family']='retry3; +6,000,000 offset from original design proposal after two preserved smoke failures';cfg['seeds']['master_seed_min']=min(book.rows.values());cfg['seeds']['master_seed_max']=max(book.rows.values());cfg['scope']={'implement':True,'smoke_passed':True,'development_completed':True,'formal_run_authorized':True,'training':False,'model_updates':0};cfg['diagnostics']['Brier_sample']='known_true_rho_oracle actual-measurement event set; offline only; no extra read revealed or counted';cfg['execution_correction']={'offline_probability_diagnostic_event_source':'known_true_rho_oracle actual measurement events'}
   writej(out/'frozen_config.json',cfg);writej(out/'frozen_config_formal.json',cfg);writej(out/'development_complete.json',{'status':'completed','fixed_rho_selected':chosen['candidate_rho'],'episodes':len(dev),'checkpoint_fingerprints_unchanged':all(core.prior.dqn_fingerprint(models[i])==ckmeta[i]['fingerprint'] for i in range(5)),'elapsed_seconds':time.perf_counter()-started})
   print(json.dumps({'phase':'development','selected_rho':chosen['candidate_rho'],'episodes':len(dev),'elapsed_s':time.perf_counter()-started},ensure_ascii=False));return
  if not (out/'smoke_complete.json').exists() or readj(out/'smoke_complete.json').get('status')!='passed':raise RuntimeError('formal requires passing smoke')
  if not (out/'development_complete.json').exists():raise RuntimeError('formal requires completed development')
  config_path=out/'frozen_config_formal.json'
  if not config_path.is_file():raise FileNotFoundError('formal frozen config missing')
  cfg=readj(config_path);fixed_rho=float(cfg['fixed_rho_selected']['rho_selected'])
  capture_formal_protection(out)
  writej(out/'formal_started.json',{'status':'started','started_at':time.time(),'fixed_rho':fixed_rho,'formal_episode_plan':1500,'methods':list(METHODS),'calibration_batches':150,'calibration_pairs':2400,'frozen_config_sha256':sha(config_path)})
  calrows,calrecs,cals=calibration_bundle(book,formal=True);writecsv(out/'formal_calibration_pairs_unlabeled.csv',calrows);writecsv(out/'formal_calibration_posteriors.csv',calrecs)
  episodes=[];pairs=[];audits=[];diagnostics=[];steps_path=out/'formal_steps.csv.gz';fields=None
  with gzip.open(steps_path,'wt',newline='',encoding='utf-8') as gz:
   writer=None
   for r,ri,b,e,scenario in scenario_indices('formal'):
    rho=RHO_TRUE[ri];rp=cals[(r,ri,b)];envseed=seed_for_scenario(book,'formal',scenario);ee,ss,pp,aa,oracle=run_scenario(cls,kwargs,models[r],r,scenario,envseed,'formal_read_innovation',book,rho,rp,fixed_rho,b,METHODS,'formal')
    episodes.extend(ee);pairs.append(pp);audits.extend(aa);diagnostics.extend(posterior_diagnostics(oracle,rp,fixed_rho))
    if writer is None:
     fields=list(dict.fromkeys(k for row in ss for k in row));writer=csv.DictWriter(gz,fieldnames=fields,extrasaction='ignore');writer.writeheader()
    writer.writerows(ss)
    if len(pairs)%100==0:
     writecsv(out/'formal_episodes.partial.csv',episodes);writecsv(out/'formal_pairs.partial.csv',pairs)
     print(json.dumps({'phase':'formal','completed_scenarios':len(pairs),'total_scenarios':1500,'episodes':len(episodes)}),flush=True)
  writecsv(out/'formal_episodes.csv',episodes);writecsv(out/'formal_pairs.csv',pairs);writecsv(out/'paired_environment_audit.csv',audits);writecsv(out/'probability_diagnostic_known_oracle_events.csv',diagnostics)
  changes=regret_action_changes_stream(steps_path)
  summary=summarize(episodes,pairs,diagnostics,calrecs,precomputed_changes=changes);writej(out/'summary.json',summary);writecsv(out/'regret_action_changes.csv',changes);writecsv(out/'checkpoint_group_summary.csv',[{'rho':rho,'method':m,'repeat':r,**{k:v for k,v in summary['groups'][f'{rho:.2f}|{m}'].items() if k!='measurement_count_distribution'}} for rho in RHO_TRUE for m in METHODS for r in range(5)])
  writej(out/'runtime_manifest.json',{'elapsed_seconds':time.perf_counter()-started,'python':platform.python_version(),'numpy':np.__version__,'torch':core.r2.torch.__version__,'runner_sha256':sha(HERE),'seed_manifest_sha256':sha(out/'seed_manifest_verified.csv'),'checkpoints':ckmeta,'thresholds':list(THRESHOLDS),'training_steps':0,'model_updates':0,'upstream':upstream})
  (out/'REPORT.md').write_text(report_markdown(summary,'formal'),encoding='utf-8')
  verify_protection(out,'protection_before_formal.json');writej(out/'completion.json',{'status':'completed','episodes':len(episodes),'paired_scenarios':len(pairs),'methods':len(METHODS),'calibration_pairs':len(calrows),'diagnostic_rows':len(diagnostics),'fixed_rho':fixed_rho,'elapsed_seconds':time.perf_counter()-started,'training':False})
  print(json.dumps({'phase':'formal','run_dir':str(out),'primary':summary['contrasts']['0.85|max_regret_minus_bayesian'],'secondary':summary['contrasts']['0.85|max_regret_minus_expected'],'episodes':len(episodes),'elapsed_s':time.perf_counter()-started},ensure_ascii=False))
 except Exception as e:
  target=out/'failure.json';attempt=1
  while target.exists():target=out/f'failure_{a.phase}_attempt_{attempt:02d}.json';attempt+=1
  writej(target,{'phase':a.phase,'status':'failed_preserved','error_type':type(e).__name__,'error':str(e),'formal_started':(out/'formal_episodes.partial.csv').exists(),'elapsed_seconds':time.perf_counter()-started});raise
if __name__=='__main__':main()
