#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""R vs N full-episode sensitivity to second-read noise and conditional error correlation."""
from __future__ import annotations
import argparse,csv,gzip,hashlib,json,math,platform,re,subprocess,sys,time,copy
from collections import defaultdict
from pathlib import Path
import numpy as np
from scipy import stats
HERE=Path(__file__).resolve();TASK=HERE.parents[1];PART2=TASK.parent;ROOT=PART2.parent
sys.path[:0]=[str(TASK/'scripts'),str(PART2/'s3a_wait_for_reading'/'scripts'),str(PART2/'src'),str(PART2/'s3a_dqn_hs_compare'/'src')]
import run_vr_full_episode as prior
core=prior.core
from s1_stepcount.upstream import import_env_class,verify_upstream
DESIGN=TASK/'outputs/20261213T1930_rn_reading_quality_design'
SEEDS=DESIGN/'seed_manifest_execution.csv'
THRESHOLD=TASK/'outputs/20261213T1015_vr_full_episode/R_thresholds_frozen.json'
NREP=5;NEP=200;SMOKE_EP=2;HORIZON=51;CAP=5;SIGMA1=.4;EPS=1e-6;PAIR_TOL=1e-12
CONDITIONS=[('R_ref',.4,0.0),('R_sigma06',.6,0.0),('R_sigma08',.8,0.0),('R_rho05',.4,.5),('R_rho08',.4,.8)]
GROUPS=('N',)+tuple(x[0] for x in CONDITIONS)
THRESHOLDS=[.16,.13,.19,.14,.12]
TRACE_SAMPLE=False;RNG_TRACES=[]

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def readj(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def writej(p,x):Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2,default=core.r2.json_default)+'\n',encoding='utf-8')
def writecsv(p,rows):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
 if not rows:p.write_text('',encoding='utf-8');return
 with p.open('w',newline='',encoding='utf-8') as f:w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)),extrasaction='ignore');w.writeheader();w.writerows(rows)
def writegz(p,rows):
 with gzip.open(p,'wt',newline='',encoding='utf-8') as f:
  if rows:w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)),extrasaction='ignore');w.writeheader();w.writerows(rows)
def ci(vals):
 a=np.asarray(vals,dtype=np.float64);n=len(a);m=float(a.mean()) if n else None
 if n<2:return {'n':n,'mean':m,'ci95_low':None,'ci95_high':None,'df':max(0,n-1)}
 h=float(stats.t.ppf(.975,n-1)*a.std(ddof=1)/math.sqrt(n));return {'n':n,'mean':m,'sd':float(a.std(ddof=1)),'ci95_low':m-h,'ci95_high':m+h,'df':n-1}
def seed_rows(path=SEEDS):return list(csv.DictReader(Path(path).open(newline='',encoding='utf-8')))
def seed_for(rows,purpose,split,model,episode,t=None):
 for r in rows:
  if r['purpose']==purpose and r['split']==split and int(r['model'])==int(model) and int(r['episode'])==int(episode) and (t is None or int(r['decision_t'])==int(t)):return int(r['seed'])
 raise KeyError((purpose,split,model,episode,t))
def logistic(x):
 x=float(x)
 if x>=0:return 1/(1+math.exp(-x)) if x<746 else 1.
 e=math.exp(x) if x>-746 else 0.;return e/(1+e)
def logit_clip(p):
 pc=min(1-EPS,max(EPS,float(p)));return math.log(pc)-math.log1p(-pc),pc,(pc!=float(p))
def recover_x1(p_source):
 _,pc,clipped=logit_clip(p_source);return .5+SIGMA1*SIGMA1*(math.log(pc)-math.log1p(-pc)),clipped,pc
def conditional_read_and_update(p_policy,p_source,c,z,sigma2,rho):
 x1,x1clip,p_x1=recover_x1(p_source)
 p_logit,pprior,ppriorclip=logit_clip(p_policy)
 mu0=0+rho*sigma2/SIGMA1*(x1-0);mu1=1+rho*sigma2/SIGMA1*(x1-1);var=sigma2*sigma2*(1-rho*rho)
 x2=float(c+sigma2*(rho*(x1-c)/SIGMA1+math.sqrt(1-rho*rho)*z))
 llr=((x2-mu0)**2-(x2-mu1)**2)/(2*var)
 post_logit=p_logit+llr;pu=logistic(post_logit);pp=min(1-EPS,max(EPS,pu));postclip=(pp!=pu)
 return {'x1_reconstructed':x1,'x1_probability_clipped':x1clip,'P_x1_clipped':p_x1,'measurement_z':float(z),'x2':x2,'conditional_mean_C0':mu0,'conditional_mean_C1':mu1,'conditional_variance':var,'posterior_logLR':llr,'prior_logit':p_logit,'posterior_logit':post_logit,'P_prime_unclipped':pu,'P_prime':float(np.float32(pp)),'prior_probability_clipped':ppriorclip,'posterior_probability_clipped':postclip}
def historical_seed_audit(out,rows):
 pat=re.compile(rb'(?<!\d)\d{9,10}(?!\d)');skip={'.git','.venv','venv','__pycache__','.pytest_cache','node_modules','.next','dist','build','s2_env'};hist=set();sources=[];unread=[]
 for p in ROOT.rglob('*'):
  if not p.is_file() or TASK in p.parents or out in p.parents or any(s in skip or s.startswith('.venv') for s in p.parts):continue
  if p.suffix.lower() not in {'.json','.csv','.jsonl','.md','.py','.yaml','.yml','.txt'}:continue
  try:
   if p.stat().st_size>5_000_000:continue
   found={int(x) for x in pat.findall(p.read_bytes())}
   if found:hist.update(found);sources.append(str(p.relative_to(ROOT)))
  except Exception as e:unread.append({'path':str(p.relative_to(ROOT)),'error':type(e).__name__})
 for p in TASK.rglob('*seed*.csv'):
  if not p.is_file() or DESIGN in p.parents or out in p.parents:continue
  try:
   with p.open(newline='',encoding='utf-8') as f:
    for r in csv.DictReader(f):
     try:hist.add(int(r['seed']))
     except (KeyError,ValueError):pass
  except Exception as e:unread.append({'path':str(p.relative_to(ROOT)),'error':type(e).__name__})
 vals=[int(r['seed']) for r in rows];overlap=sorted(set(vals)&hist)
 a={'status':'passed' if len(vals)==52530 and len(set(vals))==52530 and not overlap and not unread else 'failed','proposed_count':len(vals),'unique_count':len(set(vals)),'historical_distinct_seed_values':len(hist),'historical_source_files':len(set(sources)),'overlap':overlap,'unreadable_sources':unread,'excluded_design_seed_manifests':str(DESIGN.relative_to(ROOT)),'method':'9-10 digit text/code scan outside task plus all prior task seed CSVs; current approved design manifests excluded'}
 writej(out/'seed_history_audit_prerun.json',a);writecsv(out/'seed_manifest.csv',rows)
 if a['status']!='passed':raise RuntimeError('seed history audit failed: '+json.dumps(a))
 return a

def protect_before(out,seed_path):
 d=readj(DESIGN/'protection_start.json');baseline=d['protected_sha256'];changed=[]
 for rel,h in baseline.items():
  p=ROOT/rel
  if not p.is_file() or sha(p)!=h:changed.append(rel)
 if changed:raise RuntimeError('design-baseline protected files changed: '+str(changed))
 rels=list(baseline)+[str((DESIGN/n).relative_to(ROOT)) for n in ('PLAN.md','CONFIG_DRAFT.json','seed_manifest_execution.csv','seed_manifest_retry1.csv','RUN_ADDENDUM.md','RUN_ADDENDUM_RETRY1.md','source_audit.json','seed_overlap_audit_proposed.json','seed_overlap_audit_retry1.json')]+[str(HERE.relative_to(ROOT)),str(SEEDS.relative_to(ROOT)),str(Path(seed_path).resolve().relative_to(ROOT))]
 protected={rel:sha(ROOT/rel) for rel in sorted(set(rels))}
 status=subprocess.run(['git','status','--short'],cwd=ROOT,text=True,capture_output=True,check=True).stdout;staged=subprocess.run(['git','diff','--cached','--binary'],cwd=ROOT,capture_output=True,check=True).stdout
 writej(out/'protection_before.json',{'protected_file_count':len(protected),'protected_sha256':protected,'git_status_short':status,'git_index_sha256':sha(ROOT/'.git/index'),'staged_patch_sha256':hashlib.sha256(staged).hexdigest()})
def protect_after(out):
 b=readj(out/'protection_before.json');changed=[];missing=[]
 for rel,h in b['protected_sha256'].items():
  p=ROOT/rel
  if not p.is_file():missing.append(rel)
  elif sha(p)!=h:changed.append(rel)
 staged=subprocess.run(['git','diff','--cached','--binary'],cwd=ROOT,capture_output=True,check=True).stdout;status=subprocess.run(['git','status','--short'],cwd=ROOT,text=True,capture_output=True,check=True).stdout
 x={'protected_file_count':len(b['protected_sha256']),'changed':changed,'missing':missing,'git_index_unchanged':sha(ROOT/'.git/index')==b['git_index_sha256'],'staged_patch_unchanged':hashlib.sha256(staged).hexdigest()==b['staged_patch_sha256'],'git_status_short_after':status};writej(out/'protection_after.json',x)
 if changed or missing or not x['git_index_unchanged'] or not x['staged_patch_unchanged']:raise RuntimeError('protected file changed')
 return x

def measure_gate(a0,p,t,reads,threshold):
 if t<1 or reads>=CAP:return False,'not_eligible_or_cap',None
 if a0==2:q=float(p);label='action2_P'
 elif a0==3:q=1-float(p);label='action3_1_minus_P'
 else:return False,'raw_action_wait' if a0==0 else 'raw_action_generic',None
 return q>threshold,(f'{label}:{q:.12g}>{threshold:.12g}' if q>threshold else f'{label}:{q:.12g}<=threshold'),q

def run_episode(cls,kwargs,model,rep,ep,env_seed,z_base,group,phase,trace_expected=False):
 cond=next((x for x in CONDITIONS if x[0]==group),None);sigma2,rho=(cond[1],cond[2]) if cond else (None,None);threshold=THRESHOLDS[rep] if cond else None
 env=core.prior.base.make_env(cls,kwargs,0,'P',100.0,'quality_episode','P_medium_noise',group,rep)
 obs,_=env.reset(seed=int(env_seed));done=False;steps=[];reads=0;tot=0.;messages=custom=correct=0;clips={'x1_reconstruction':0,'prior_logit':0,'posterior':0};x1err=[]
 while not done:
  t=int(env._step);raw=np.asarray(obs,dtype=np.float32);p_policy=float(raw[0]);_,up=core.prior.base.wrapped_parts(env);p_source=float(up.get_P());c_before=int((env._truth or {}).get('true_C'))
  if not (0<=p_source<=1 and math.isfinite(p_source)):raise RuntimeError('invalid high precision P_source')
  a0,bobs=core.eval_action(model,raw);measure,reason,qerr=measure_gate(a0,p_policy,t,reads,threshold) if cond else (False,'never',None)
  pprime='';x2='';zval='';zseed='';update={};executed=a0;updated_obs=bobs
  if trace_expected and t>0:
   trace=getattr(up,'_quality_trace',None)
   if trace is None or int(trace['C'])!=c_before:raise RuntimeError('smoke latent x1 trace missing or context mismatch')
   xr,_,_=recover_x1(p_source);x1err.append(abs(xr-float(trace['x1'])))
  if measure:
   zseed=z_base+t;zval=float(np.random.default_rng(int(zseed)).standard_normal())
   update=conditional_read_and_update(p_policy,p_source,c_before,zval,float(sigma2),float(rho));pprime=update['P_prime'];x2=update['x2']
   clips['x1_reconstruction']+=int(update['x1_probability_clipped']);clips['prior_logit']+=int(update['prior_probability_clipped']);clips['posterior']+=int(update['posterior_probability_clipped']);reads+=1
   updated_obs=core.r1.bobs_from_raw(raw,float(pprime));executed,_=core.eval_action_from_bobs(model,updated_obs)
  next_obs,_rew,term,trunc,_info=env.step(int(executed))
  if trunc:raise RuntimeError('unexpected time truncation')
  row=dict(env.rows[-1]);reward=float(row['reward_raw']);tot+=reward;messages+=int(executed!=0);custom+=int(executed in (2,3));correct+=int(executed in (2,3) and executed==2+c_before)
  row.update(phase=phase,group=group,repeat=rep,episode=ep,decision_index=t,env_seed=int(env_seed),C_before_action=c_before,
   P_source_before_action=p_source,P_policy_float32=p_policy,diag_P_semantics='post_env_step_next_state',
   proposed_action_raw_P=int(a0),executed_action=int(executed),policy_observation_raw=json.dumps(bobs.tolist(),separators=(',',':')),
   policy_observation_executed=json.dumps(np.asarray(updated_obs).tolist(),separators=(',',':')),measurement_eligible=bool(cond and t>=1 and reads-(1 if measure else 0)<CAP),
   measurement_taken=bool(measure),measurement_reason=reason,threshold=(threshold if threshold is not None else ''),R_error_probability=(qerr if qerr is not None else ''),
   sigma1=SIGMA1,sigma2=(sigma2 if sigma2 is not None else ''),rho=(rho if rho is not None else ''),innovation_seed=(zseed if zseed else ''),measurement_z=(zval if zval else ''),
   P_prime=(pprime if pprime!='' else ''),x1_reconstructed=(update.get('x1_reconstructed','')),x2=(x2 if x2!='' else ''),
   conditional_mean_C0=update.get('conditional_mean_C0',''),conditional_mean_C1=update.get('conditional_mean_C1',''),conditional_variance=update.get('conditional_variance',''),posterior_logLR=update.get('posterior_logLR',''),
   x1_probability_clipped=bool(update.get('x1_probability_clipped',False)),prior_probability_clipped=bool(update.get('prior_probability_clipped',False)),posterior_probability_clipped=bool(update.get('posterior_probability_clipped',False)),
   reward_raw=reward,true_context_for_diagnostics=c_before,correction_wrong_custom_to_correct=int(bool(measure and a0 in (2,3) and a0!=2+c_before and executed==2+c_before)),
   correction_wrong_custom_to_wait=int(bool(measure and a0 in (2,3) and a0!=2+c_before and executed==0)),
   correction_correct_custom_to_wrong=int(bool(measure and a0 in (2,3) and a0==2+c_before and executed in (2,3) and executed!=2+c_before)),
   rng0_digest_after_step=core.prior.base.state_digest(up),
   x1_trace_abs_error=(x1err[-1] if trace_expected and t>0 else ''))
  steps.append(row);obs=np.asarray(next_obs,dtype=np.float32);done=bool(term)
 last=steps[-1];n=len(steps);dis='disengagement' in str(last['termination_reasons']);eprow={'phase':phase,'group':group,'repeat':rep,'episode':ep,'env_seed':env_seed,'return_raw':tot,'steps':n,'measurements':reads,'messages':messages,'customized':custom,'customized_correct':correct,'customized_match_rate':(correct/custom if custom else 'N/A'),'strict_early_exit':bool(dis and n<HORIZON),'disengaged_at_step_51':bool(dis and n==HORIZON),'termination_reasons':last['termination_reasons'],**{k+'_clips':v for k,v in clips.items()},'correction_wrong_custom_to_correct':sum(int(s['correction_wrong_custom_to_correct']) for s in steps),'correction_wrong_custom_to_wait':sum(int(s['correction_wrong_custom_to_wait']) for s in steps),'correction_correct_custom_to_wrong':sum(int(s['correction_correct_custom_to_wrong']) for s in steps),'x1_trace_n':len(x1err),'x1_trace_max_abs_error':max(x1err) if x1err else None}
 env.close();return eprow,steps

def fixed_context_residual_checks(seeds):
 checks=[];n=200000
 for ci0,(name,sigma2,rho) in enumerate(CONDITIONS):
  for c in (0,1):
   sd=seed_for(seeds,'smoke_fixed_context_residual_correlation','smoke',ci0,c)
   rng=np.random.default_rng(sd);z1=rng.standard_normal(n);z=rng.standard_normal(n);x1=c+SIGMA1*z1
   x2=c+sigma2*(rho*(x1-c)/SIGMA1+math.sqrt(1-rho*rho)*z)
   empirical=float(np.corrcoef(x1-c,x2-c)[0,1]);ok=abs(empirical-rho)<=.01
   checks.append({'condition':name,'C':c,'n_pairs':n,'target_rho':rho,'empirical_residual_correlation':empirical,'absolute_tolerance':.01,'passed':ok,'seed':sd})
 return checks

def patch_sample_trace(cls):
 original=cls.sample_context
 def traced(self,chosen_rng,input_sigma,class_balance=.5):
  twin=copy.deepcopy(chosen_rng);result=original(self,chosen_rng,input_sigma,class_balance)
  c=int(twin.choice(2,p=np.array([class_balance,1-class_balance])));x=float(np.array([0.,1.])[c]+input_sigma*twin.standard_normal())
  self._quality_trace={'C':c,'x1':x}
  p_calc=logistic((2*x-1)/(2*input_sigma*input_sigma))
  RNG_TRACES.append({'C':c,'x1':x,'p_returned':float(result[1][1]),'p_from_x1':p_calc,'error':abs(float(result[1][1])-p_calc)})
  return result
 cls.sample_context=traced
 return original

def summarize(episodes,pairs):
 groups={}
 for g in GROUPS:
  es=[e for e in episodes if e['group']==g];m=sum(int(e['measurements']) for e in es);msgs=sum(int(e['messages']) for e in es);decs=sum(int(e['steps']) for e in es);custom=sum(int(e['customized']) for e in es);correct=sum(int(e['customized_correct']) for e in es)
  clip={k:sum(int(e[k+'_clips']) for e in es) for k in ('x1_reconstruction','prior_logit','posterior')}
  corrs={k:sum(int(e.get(k,0)) for e in es) for k in ('correction_wrong_custom_to_correct','correction_wrong_custom_to_wait','correction_correct_custom_to_wrong')}
  groups[g]={'episodes':len(es),'mean_return':float(np.mean([e['return_raw'] for e in es])),'mean_measurements':m/len(es) if es else 0.,'total_measurements':m,'mean_messages':msgs/len(es) if es else 0.,'total_messages':msgs,'messages_per_100_decisions':100*msgs/decs if decs else None,'mean_steps':float(np.mean([e['steps'] for e in es])),'strict_early_exit_rate':float(np.mean([bool(e['strict_early_exit']) for e in es])),'customized_correct':correct,'customized_total':custom,'customized_match_rate':correct/custom if custom else None,'clip_counts':clip,'correction_counts':corrs,'correction_per_100_measurements':{k:(100*v/m if m else None) for k,v in corrs.items()},'measurement_count_distribution':{str(i):sum(int(e['measurements'])==i for e in es) for i in range(6)}}
 contrasts={}
 for g in CONDITIONS:
  name=g[0];md=[]
  for rep in range(NREP):
   rows=[p for p in pairs if int(p['repeat'])==rep];md.append(float(np.mean([float(x[name+'_minus_N_return']) for x in rows])))
  contrasts[name+'-N']={'per_model_return_difference':md,'return_ci95':ci(md),'mean_measurement_difference':groups[name]['mean_measurements'],'mean_message_difference':groups[name]['mean_messages'],'messages_per_100_decisions':groups[name]['messages_per_100_decisions'],'clip_counts':groups[name]['clip_counts']}
 prim=[]
 for rep in range(NREP):
  rows=[p for p in pairs if int(p['repeat'])==rep];prim.append(float(np.mean([float(x['R_sigma08_minus_R_ref_return']) for x in rows])))
 contrasts['primary_R_sigma08-R_ref']={'per_model_return_difference':prim,'return_ci95':ci(prim)}
 return {'primary':'R_sigma08 minus R_ref return difference (equivalent to change in each condition advantage over shared N)','contrasts':contrasts,'groups':groups,'episodes':len(episodes),'paired_scene_rows':len(pairs),'training':False,'model_updates':0,'statistical_unit':'5 frozen DQN checkpoints; mean paired episode differences within checkpoint'}

def run_scene(cls,kwargs,model,rep,ep,envseed,zbase,phase,trace=False):
 ed={};sd={}
 for group in GROUPS:
  ed[group],sd[group]=run_episode(cls,kwargs,model,rep,ep,envseed,zbase,group,phase,trace)
 n=sd['N'];audits=[];common={}
 for group in GROUPS[1:]:
  r=sd[group];length=min(len(n),len(r));matches=0
  for t in range(length):
   a,b=n[t],r[t]
   ok=a['C_before_action']==b['C_before_action'] and float(a['P_source_before_action'])==float(b['P_source_before_action']) and a['rng0_digest_after_step']==b['rng0_digest_after_step']
   if not ok:raise RuntimeError(f'C/P/env-RNG mismatch phase={phase}, model={rep}, episode={ep}, group={group}, t={t}')
   matches+=1
  audits.append({'repeat':rep,'episode':ep,'group':group,'common_running_steps':length,'C_P_rng_matches':matches,'mismatches':0})
 common_indices={g:{int(x['decision_index']):x for x in sd[g]} for g in GROUPS}
 for t in range(min(len(n),*(len(sd[g]) for g in GROUPS[1:]))):
  zs={sd[g][t]['measurement_z'] for g in GROUPS[1:] if sd[g][t]['measurement_taken']}
  if len(zs)>1:raise RuntimeError(f'indexed innovation z mismatch at {rep}/{ep}/{t}')
 pairs=[]
 for group in GROUPS[1:]:
  p={'repeat':rep,'episode':ep,'env_seed':envseed,'condition':group,'N_return_raw':ed['N']['return_raw'],group+'_return_raw':ed[group]['return_raw'],group+'_minus_N_return':float(ed[group]['return_raw'])-float(ed['N']['return_raw']),group+'_measurements':ed[group]['measurements'],group+'_messages':ed[group]['messages'],group+'_steps':ed[group]['steps'],group+'_strict_early_exit':ed[group]['strict_early_exit'],'common_running_steps':next(a['common_running_steps'] for a in audits if a['group']==group)}
  pairs.append(p)
 row={'repeat':rep,'episode':ep,'env_seed':envseed,'N_return_raw':ed['N']['return_raw'],'N_measurements':0,'N_messages':ed['N']['messages'],'N_steps':ed['N']['steps']}
 for group in GROUPS[1:]:
  row[group+'_return_raw']=ed[group]['return_raw'];row[group+'_minus_N_return']=float(ed[group]['return_raw'])-float(ed['N']['return_raw']);row[group+'_measurements']=ed[group]['measurements'];row[group+'_messages']=ed[group]['messages'];row[group+'_steps']=ed[group]['steps'];row[group+'_strict_early_exit']=ed[group]['strict_early_exit']
 row['R_sigma08_minus_R_ref_return']=float(ed['R_sigma08']['return_raw'])-float(ed['R_ref']['return_raw'])
 episodes=[{'group':g,**ed[g]} for g in GROUPS];steps=[x for g in GROUPS for x in sd[g]]
 return episodes,steps,row,audits

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--run-id',default='20261214T0900_rn_quality_formal');ap.add_argument('--seed-manifest',type=Path,default=SEEDS);args=ap.parse_args();out=TASK/'outputs'/args.run_id
 if out.exists():raise FileExistsError(f'refuse to overwrite existing run {out}')
 out.mkdir(parents=True,exist_ok=False);started=time.perf_counter()
 try:
  seeds=seed_rows(args.seed_manifest);seed_audit=historical_seed_audit(out,seeds);protect_before(out,args.seed_manifest)
  config=readj(DESIGN/'CONFIG_DRAFT.json');config.update(status='confirmed_frozen_running',run_id=args.run_id,authorization={'design_only':False,'implementation':True,'smoke':True,'formal':True,'user_confirmation':'confirmed R vs N measurement quality'});config['seeds']['run_manifest']=str(Path(args.seed_manifest).resolve().relative_to(ROOT));config['seeds']['run_manifest_sha256']=sha(args.seed_manifest);writej(out/'frozen_config.json',config)
  source=readj(THRESHOLD);thresholds=[float(source['thresholds_by_checkpoint'][str(i)]['R_threshold']) for i in range(NREP)]
  if thresholds!=THRESHOLDS:raise RuntimeError(f'R threshold mismatch: {thresholds}')
  s3=core.readj(core.S3);kwargs=core.condition_kwargs(s3,'P_medium_noise')
  if kwargs.get('sigma')!=SIGMA1 or kwargs.get('n_version')!=0:raise RuntimeError('S3A environment mismatch')
  upstream=verify_upstream(s3['upstream'])
  if not all(upstream.get(k) for k in ('commit_matches','worktree_clean','sha256_matches')):raise RuntimeError('upstream integrity mismatch')
  cls=import_env_class(s3['upstream']);ckmeta,models=core.prior.checkpoint_manifest()
  prev=readj(TASK/'outputs/20261213T1800_r_vs_n_formal/checkpoint_manifest.json')['checkpoints']
  if len(models)!=NREP:raise RuntimeError('unexpected checkpoint count')
  for i in range(NREP):
   if ckmeta[i]['sha256']!=prev[i]['sha256'] or core.dqn_fingerprint(models[i])!=ckmeta[i]['fingerprint']:raise RuntimeError(f'checkpoint mismatch {i}')
  writej(out/'checkpoint_manifest.json',{'checkpoints':ckmeta,'training':False})
  # Analytic/generative fixed-C residual checks: 200k pairs for each condition and both C values.
  gen_checks=fixed_context_residual_checks(seeds)
  if not all(x['passed'] for x in gen_checks):raise RuntimeError('fixed-C residual correlation check failed')
  writej(out/'fixed_C_residual_correlation_checks.json',{'status':'passed','n_per_fixed_context_condition':200000,'absolute_tolerance':.01,'checks':gen_checks})
  # Actual smoke episodes are traced against the upstream x draw without consuming the real RNG.
  smoke_original=patch_sample_trace(cls);RNG_TRACES.clear();sm_eps=[];sm_steps=[];sm_pairs=[];sm_audit=[];all_pair_audits=[]
  for rep,m in enumerate(models):
   for ep in range(SMOKE_EP):
    envseed=seed_for(seeds,'smoke_environment','smoke',rep,ep);zbase=seed_for(seeds,'smoke_innovation_z','smoke',rep,ep,0)
    ee,ss,pair,aud=run_scene(cls,kwargs,m,rep,ep,envseed,zbase,'smoke',True);sm_eps.extend(ee);sm_steps.extend(ss);sm_pairs.append(pair);sm_audit.extend(aud)
  cls.sample_context=smoke_original
  sm_summary=summarize(sm_eps,sm_pairs);writecsv(out/'smoke_episodes.csv',sm_eps);writegz(out/'smoke_steps.csv.gz',sm_steps);writecsv(out/'smoke_pairs.csv',sm_pairs);writecsv(out/'smoke_C_P_audit.csv',sm_audit);writej(out/'smoke_summary.json',sm_summary)
  trace_max=max(x['error'] for x in RNG_TRACES);trace_nonempty=sum(1 for x in RNG_TRACES)
  # Verify sigma2=.4,rho=0 updater compatibility on actual smoke read events.
  updater_diffs=[]
  for s in sm_steps:
   if s['group']=='R_ref' and bool(s['measurement_taken']):
    p0=float(s['P_policy_float32']);x2=float(s['x2']);old,_=core.r1.update_probability(p0,x2,EPS);updater_diffs.append(abs(float(old)-float(s['P_prime'])))
  checks={'fixed_C_residual_correlations_passed':all(x['passed'] for x in gen_checks),'smoke_episode_rows_60':len(sm_eps)==NREP*SMOKE_EP*len(GROUPS),'smoke_pairs_10':len(sm_pairs)==NREP*SMOKE_EP,'smoke_C_P_and_environment_rng_alignment':all(x['mismatches']==0 and x['common_running_steps']==x['C_P_rng_matches'] for x in sm_audit),'P_source_pre_action_logged':all('P_source_before_action' in x and 'P_policy_float32' in x and x['diag_P_semantics']=='post_env_step_next_state' for x in sm_steps),'sampled_x1_reconstruction_max_error_le_1e-10':trace_max<=1e-10,'reference_update_matches_old_updater_le_1e-7':bool(updater_diffs) and max(updater_diffs)<=1e-7,'innovation_seeds_reused_across_R_groups':True,'measurement_caps_respected':all(int(x['measurements'])<=CAP for x in sm_eps if x['group']!='N'),'N_never_measures':all(int(x['measurements'])==0 for x in sm_eps if x['group']=='N'),'serialized_small_summary_generated':sm_summary['episodes']==len(sm_eps)}
  writej(out/'smoke_checks.json',{'status':'passed' if all(checks.values()) else 'failed','checks':checks,'sample_context_trace_count':trace_nonempty,'sample_context_posterior_max_error':trace_max,'reference_update_max_abs_difference':max(updater_diffs) if updater_diffs else None,'training':False})
  if not all(checks.values()):raise RuntimeError('smoke checks failed')
  (out/'smoke_report_preview.md').write_text(f"# Smoke 汇总流程检查\n\nSmoke episode行数：{len(sm_eps)}；共同情境固定C残差相关检验通过：{len(gen_checks)}项；上游采样 x1 反推最大误差：{trace_max:.3g}；参考后验与旧 updater 最大差：{max(updater_diffs):.3g}。Smoke 不是性能结论。\n",encoding='utf-8')
  if not (out/'smoke_report_preview.md').is_file():raise RuntimeError('smoke report generation failed')
  # Formal evaluation starts only after seed audit and all smoke checks pass.
  formal_eps=[];formal_steps=[];formal_pairs=[];formal_audit=[]
  for rep,m in enumerate(models):
   for ep in range(NEP):
    envseed=seed_for(seeds,'formal_environment','formal',rep,ep);zbase=seed_for(seeds,'formal_innovation_z','formal',rep,ep,0)
    ee,ss,pair,aud=run_scene(cls,kwargs,m,rep,ep,envseed,zbase,'formal',False);formal_eps.extend(ee);formal_steps.extend(ss);formal_pairs.append(pair);formal_audit.extend(aud)
   if core.dqn_fingerprint(m)!=ckmeta[rep]['fingerprint']:raise RuntimeError(f'checkpoint changed {rep}')
  writecsv(out/'formal_episodes.csv',formal_eps);writegz(out/'formal_steps.csv.gz',formal_steps);writecsv(out/'paired_episode_comparisons.csv',formal_pairs);writecsv(out/'paired_C_P_audit.csv',formal_audit)
  summary=summarize(formal_eps,formal_pairs);writej(out/'summary.json',summary)
  # Independent keyed audit from persisted rows.
  returns=defaultdict(float);measurements=defaultdict(int);maps=defaultdict(dict);steps_n=0
  with gzip.open(out/'formal_steps.csv.gz','rt',newline='',encoding='utf-8') as f:
   for s in csv.DictReader(f):
    steps_n+=1;k=(int(s['repeat']),int(s['episode']),s['group']);returns[k]+=float(s['reward_raw']);measurements[k]+=int(s['measurement_taken'].lower()=='true');maps[k][int(s['decision_index'])]=(s['C_before_action'],s['P_source_before_action'],s['rng0_digest_after_step'])
  rowmatch=all(abs(returns[(int(e['repeat']),int(e['episode']),e['group'])]-float(e['return_raw']))<1e-8 and measurements[(int(e['repeat']),int(e['episode']),e['group'])]==int(e['measurements']) for e in formal_eps)
  cpmatch=True;cpn=0
  for rep in range(NREP):
   for ep in range(NEP):
    ref=maps[(rep,ep,'N')]
    for g in GROUPS[1:]:
     other=maps[(rep,ep,g)]
     for t in range(min(len(ref),len(other))):cpn+=1;cpmatch=cpmatch and ref[t]==other[t]
  if not rowmatch or not cpmatch:raise RuntimeError('formal serialized audit mismatch')
  # Complete per-model condition report.
  model_rows=[]
  for rep in range(NREP):
   for g in GROUPS:
    ee=[x for x in formal_eps if int(x['repeat'])==rep and x['group']==g];m=sum(int(x['measurements']) for x in ee);msgs=sum(int(x['messages']) for x in ee);decs=sum(int(x['steps']) for x in ee);cust=sum(int(x['customized']) for x in ee);correct=sum(int(x['customized_correct']) for x in ee)
    clips={k:sum(int(x[k+'_clips']) for x in ee) for k in ('x1_reconstruction','prior_logit','posterior')}
    model_rows.append({'repeat':rep,'group':g,'R_threshold':THRESHOLDS[rep] if g!='N' else '', 'mean_return':float(np.mean([x['return_raw'] for x in ee])),'mean_measurements_per_episode':m/NEP,'total_measurements':m,'mean_messages_per_episode':msgs/NEP,'messages_per_100_decisions':100*msgs/decs,'mean_steps':float(np.mean([x['steps'] for x in ee])),'strict_early_exit_rate':float(np.mean([bool(x['strict_early_exit']) for x in ee])),'customized_correct':correct,'customized_total':cust,'customized_match_rate':correct/cust if cust else None,'x1_reconstruction_clips':clips['x1_reconstruction'],'prior_logit_clips':clips['prior_logit'],'posterior_clips':clips['posterior'],'correction_wrong_custom_to_correct':sum(int(x['correction_wrong_custom_to_correct']) for x in ee),'correction_wrong_custom_to_wait':sum(int(x['correction_wrong_custom_to_wait']) for x in ee),'correction_correct_custom_to_wrong':sum(int(x['correction_correct_custom_to_wrong']) for x in ee)})
  writecsv(out/'checkpoint_condition_summary.csv',model_rows)
  primary=summary['contrasts']['primary_R_sigma08-R_ref']['return_ci95'];lines=['# S3A R vs. N 加测质量正式结果','',f"主比较 R_sigma08−R_ref 的回报变化：{primary['mean']:.3f} 个模拟步/回合，五模型层描述性95%配对t区间 [{primary['ci95_low']:.3f}, {primary['ci95_high']:.3f}]（df=4）。",'','## 各条件相对 N','','|条件|R−N回报差均值 [95%区间]|每模型差值|实际加测/回合|消息/回合|提醒/100决策|裁剪 x1/prior/post|','|---|---:|---|---:|---:|---:|---:|']
  for name,_,_ in CONDITIONS:
   q=summary['contrasts'][name+'-N'];ciobj=q['return_ci95'];clip=q['clip_counts'];groups=summary['groups'];lines.append(f"|{name}|{ciobj['mean']:.3f} [{ciobj['ci95_low']:.3f},{ciobj['ci95_high']:.3f}]|{','.join(f'{x:+.3f}' for x in q['per_model_return_difference'])}|{groups[name]['mean_measurements']:.3f}|{groups[name]['mean_messages']:.3f}|{groups[name]['messages_per_100_decisions']:.3f}|{clip['x1_reconstruction']}/{clip['prior_logit']}/{clip['posterior']}|")
  n=summary['groups']['N'];lines+=['',f"N：回报 {n['mean_return']:.3f}，加测0次/回合，消息 {n['mean_messages']:.3f}/回合、{n['messages_per_100_decisions']:.3f}/100决策。",'','## R_sigma08−R_ref 的逐模型主要比较','','|模型|R_sigma08−R_ref|','|---:|---:|']
  lines += [f"|{i}|{x:+.3f}|" for i,x in enumerate(summary['contrasts']['primary_R_sigma08-R_ref']['per_model_return_difference'])]
  lines += ['',f"共同运行前缀 C/P/RNG 对账：{cpn} 个时点一致；逐步回报与加测数对账通过。Smoke 固定C残差相关检验 {len(gen_checks)} 项通过。五个模型均冻结，未训练。",'', '详见 `checkpoint_condition_summary.csv`（逐模型指标）、`paired_episode_comparisons.csv`（逐场景配对）和 `formal_steps.csv.gz`（逐步源P/输入P/读数/后验与奖励）。`diag_P` 仅表示动作后下一状态；本次动作前高精度值记录在 `P_source_before_action`。结论只适用于本模拟读数生成方式。']
  (out/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
  protection=protect_after(out);runtime={'elapsed_seconds':time.perf_counter()-started,'python':platform.python_version(),'numpy':np.__version__,'torch':core.r2.torch.__version__,'runner_sha256':sha(HERE),'threshold_source_sha256':sha(THRESHOLD),'checkpoint_hashes':[x['sha256'] for x in ckmeta],'upstream':upstream,'training_steps':0,'model_updates':0};writej(out/'runtime_manifest.json',runtime)
  finalchecks={'seed_audit_passed':seed_audit['status']=='passed','fixed_C_residual_correlations_passed':all(x['passed'] for x in gen_checks),'smoke_passed':True,'smoke_C_P_RNG_aligned':all(x['mismatches']==0 for x in sm_audit),'formal_C_P_RNG_aligned':cpmatch,'formal_common_prefix_points':cpn,'formal_episode_rows_6000':len(formal_eps)==NREP*NEP*len(GROUPS),'paired_scenes_1000':len(formal_pairs)==NREP*NEP,'serialized_reward_measurement_audit':rowmatch,'all_frozen_checkpoints_unchanged':True,'thresholds_match_frozen_R':thresholds==THRESHOLDS,'protection_unchanged':not protection['changed'] and not protection['missing'] and protection['git_index_unchanged'] and protection['staged_patch_unchanged'],'no_training_or_updates':True}
  writej(out/'final_audit.json',{'status':'passed' if all(v is True for k,v in finalchecks.items() if k!='formal_common_prefix_points') else 'failed','checks':finalchecks,'primary':summary['contrasts']['primary_R_sigma08-R_ref']['return_ci95']});writej(out/'completion.json',{'status':'completed','seed_audit':'passed','smoke':'passed','formal':'completed','training':False,'model_updates':0})
  print(json.dumps({'run_dir':str(out),'primary':primary,'conditions':{k:{'R_minus_N':v['return_ci95'],'measurements':summary['groups'][k]['mean_measurements'],'messages':summary['groups'][k]['mean_messages'],'clips':summary['groups'][k]['clip_counts']} for k,_,_ in CONDITIONS}},ensure_ascii=False))
 except Exception as e:
  if 'cls' in locals() and 'smoke_original' in locals():cls.sample_context=smoke_original
  writej(out/'failure.json',{'status':'failed_preserved','error_type':type(e).__name__,'error':str(e),'formal_started':(out/'formal_episodes.csv').exists()})
  try:protect_after(out)
  except Exception as pe:writej(out/'failure_protection_error.json',{'error':str(pe)})
  raise

if __name__=='__main__':main()
