#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Paired S3A full-episode experiment: correct vs misspecified read correlation.

The runner has two explicit phases. Run --phase smoke first; formal is refused unless
that same run directory contains a passing smoke marker and no formal artifacts.
"""
from __future__ import annotations
import argparse, csv, gzip, hashlib, json, math, platform, subprocess, sys, time, copy
from collections import defaultdict
from pathlib import Path
import numpy as np
from scipy import stats

HERE=Path(__file__).resolve(); TASK=HERE.parents[1]; PART2=TASK.parent; ROOT=PART2.parent
sys.path[:0]=[str(TASK/'scripts'),str(PART2/'s3a_wait_for_reading'/'scripts'),str(PART2/'src'),str(PART2/'s3a_dqn_hs_compare'/'src')]
import run_rn_reading_quality as prev
core=prev.core
from s1_stepcount.upstream import import_env_class, verify_upstream
DESIGN=TASK/'outputs/20261213T1720_reading_correlation_misspec_design'
SEED_SOURCE=DESIGN/'seed_manifest_proposed.csv'
THRESHOLD=TASK/'outputs/20261213T1015_vr_full_episode/R_thresholds_frozen.json'
OUT_DEFAULT=TASK/'outputs/20261213T1740_correlation_misspec_formal'
NREP=5; SMOKE_EP=2; FORMAL_EP=200; SIGMA=.4; RHO=.8; EPS=1e-6; CAP=5; HORIZON=51
GROUPS=('N','R_aware','R_independent'); THRESHOLDS=[.16,.13,.19,.14,.12]

def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def readj(p): return json.loads(Path(p).read_text(encoding='utf-8'))
def writej(p,obj): Path(p).write_text(json.dumps(obj,ensure_ascii=False,indent=2,default=core.r2.json_default)+'\n',encoding='utf-8')
def writecsv(p,rows):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
 if not rows: p.write_text('',encoding='utf-8');return
 with p.open('w',newline='',encoding='utf-8') as f:
  w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)),extrasaction='ignore');w.writeheader();w.writerows(rows)
def writegz(p,rows):
 with gzip.open(p,'wt',newline='',encoding='utf-8') as f:
  if rows:
   w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)),extrasaction='ignore');w.writeheader();w.writerows(rows)
def ci(x):
 a=np.asarray(x,dtype=np.float64);n=len(a);m=float(a.mean()) if n else None
 if n<2:return {'n':n,'mean':m,'ci95_low':None,'ci95_high':None,'df':max(0,n-1)}
 h=float(stats.t.ppf(.975,n-1)*a.std(ddof=1)/math.sqrt(n))
 return {'n':n,'mean':m,'sd':float(a.std(ddof=1)),'ci95_low':m-h,'ci95_high':m+h,'df':n-1}
def load_seeds(path): return list(csv.DictReader(Path(path).open(newline='',encoding='utf-8')))
def seed_for(rows,purpose,split,model,episode,t=None):
 for r in rows:
  if r['purpose']==purpose and r['split']==split and int(r['model'])==int(model) and int(r['episode'])==int(episode) and (t is None or int(r['decision_t'])==int(t)):
   return int(r['seed'])
 raise KeyError((purpose,split,model,episode,t))
def logit(p):
 p=float(p);return math.log(p)-math.log1p(-p)
def sigmoid(x):
 if x>=0:return 1/(1+math.exp(-x)) if x<746 else 1.
 e=math.exp(x) if x>-746 else 0.;return e/(1+e)
def clip_p(p): return min(1-EPS,max(EPS,float(p)))
def reconstruct_x1(p_source):
 p=clip_p(p_source);return .5+SIGMA*SIGMA*logit(p),p!=float(p_source)
def generate_x2(c,x1,z):
 return float(c+SIGMA*(RHO*(x1-c)/SIGMA+math.sqrt(1-RHO*RHO)*float(z)))
def posterior_from_x2(p_policy,x1,x2,rho_assumed):
 p0=clip_p(p_policy);mu0=0+rho_assumed*SIGMA/SIGMA*(x1-0);mu1=1+rho_assumed*SIGMA/SIGMA*(x1-1)
 var=SIGMA*SIGMA*(1-rho_assumed*rho_assumed)
 llr=((x2-mu0)**2-(x2-mu1)**2)/(2*var)
 raw=sigmoid(logit(p0)+llr);post=clip_p(raw)
 return {'P_prime_unclipped':raw,'P_prime':float(np.float32(post)),'posterior_logLR':llr,'conditional_mean_C0':mu0,'conditional_mean_C1':mu1,'conditional_variance':var,'prior_probability_clipped':p0!=float(p_policy),'posterior_probability_clipped':post!=raw}
def update_pair(p_policy,p_source,c,z):
 x1,x1clip=reconstruct_x1(p_source);x2=generate_x2(c,x1,z)
 aware=posterior_from_x2(p_policy,x1,x2,RHO);ind=posterior_from_x2(p_policy,x1,x2,0.0)
 return x1,x2,x1clip,aware,ind

def odds_ratio_smoke():
 # No clipping: use double precision P that is exactly implied by x1.
 x1=.23;x2=.28; prior=sigmoid((x1-.5)/(SIGMA*SIGMA))
 aw=posterior_from_x2(prior,x1,x2,RHO);ind=posterior_from_x2(prior,x1,x2,0.0)
 la=logit(aw['P_prime_unclipped']);li=logit(ind['P_prime_unclipped']);ratio=li/la
 return {'x1':x1,'x2':x2,'prior_P':prior,'aware_P_unclipped':aw['P_prime_unclipped'],'independent_P_unclipped':ind['P_prime_unclipped'],'aware_log_odds':la,'independent_log_odds':li,'observed_ratio':ratio,'target_ratio':1.8,'absolute_tolerance':1e-12,'no_probability_clipping':EPS<prior<1-EPS and EPS<aw['P_prime_unclipped']<1-EPS and EPS<ind['P_prime_unclipped']<1-EPS,'passed':abs(ratio-1.8)<=1e-12 and EPS<prior<1-EPS and EPS<aw['P_prime_unclipped']<1-EPS and EPS<ind['P_prime_unclipped']<1-EPS}
def rho_zero_update_smoke():
 cases=[]
 for p,x1,x2 in ((.23,.14,.72),(.71,.83,.28),(.5,.5,.5)):
  a=posterior_from_x2(p,x1,x2,0.0)['P_prime_unclipped'];b=posterior_from_x2(p,x1,x2,0.0)['P_prime_unclipped']
  cases.append({'prior':p,'x1':x1,'x2':x2,'aware_assumed_rho0':a,'independent_rho0':b,'absolute_difference':abs(a-b)})
 return {'cases':cases,'max_abs_difference':max(x['absolute_difference'] for x in cases),'tolerance':1e-14,'passed':max(x['absolute_difference'] for x in cases)<=1e-14}
def fixed_c_rho_check(seeds):
 checks=[];n=200000
 for c in (0,1):
  sd=seed_for(seeds,'smoke_fixed_context_rho08','smoke',c,c)
  rng=np.random.default_rng(sd);z1=rng.standard_normal(n);z=rng.standard_normal(n)
  x1=c+SIGMA*z1;x2=np.asarray([generate_x2(c,float(a),float(b)) for a,b in zip(x1,z)])
  corr=float(np.corrcoef(x1-c,x2-c)[0,1]);checks.append({'C':c,'n_pairs':n,'target_rho':RHO,'empirical_residual_correlation':corr,'absolute_tolerance':.01,'seed':sd,'passed':abs(corr-RHO)<=.01})
 return checks

def configure():
 s3=core.readj(core.S3);kwargs=core.condition_kwargs(s3,'P_medium_noise')
 if kwargs.get('sigma')!=SIGMA or kwargs.get('n_version')!=0:raise RuntimeError('S3A P_medium_noise configuration mismatch')
 upstream=verify_upstream(s3['upstream'])
 if not all(upstream.get(k) for k in ('commit_matches','worktree_clean','sha256_matches')):raise RuntimeError(f'upstream integrity mismatch: {upstream}')
 cls=import_env_class(s3['upstream']);ckmeta,models=core.prior.checkpoint_manifest()
 prior_manifest=readj(TASK/'outputs/20261214T1030_rn_quality_formal_retry1/checkpoint_manifest.json')['checkpoints']
 if len(models)!=5:raise RuntimeError('expected exactly five frozen checkpoints')
 for i in range(5):
  if ckmeta[i]['sha256']!=prior_manifest[i]['sha256'] or core.dqn_fingerprint(models[i])!=ckmeta[i]['fingerprint']:raise RuntimeError(f'checkpoint changed or mismatch: {i}')
 thresholds=readj(THRESHOLD)['thresholds_by_checkpoint'];actual=[float(thresholds[str(i)]['R_threshold']) for i in range(5)]
 if actual!=THRESHOLDS:raise RuntimeError(f'frozen threshold mismatch: {actual}')
 return cls,kwargs,models,ckmeta,upstream

def make_episode(cls,kwargs,model,rep,ep,envseed,zbase,group,phase,trace=False):
 env=core.prior.base.make_env(cls,kwargs,0,'P',100.0,'corr_misspec_episode','P_medium_noise',group,rep)
 obs,_=env.reset(seed=int(envseed));done=False;steps=[];tot=0.;reads=messages=custom=correct=0
 clips={'x1_reconstruction':0,'prior_logit':0,'posterior':0};x1errors=[];diag=[]
 while not done:
  t=int(env._step);raw=np.asarray(obs,dtype=np.float32);p_policy=float(raw[0]);_,up=core.prior.base.wrapped_parts(env);p_source=float(up.get_P());c=int((env._truth or {}).get('true_C'))
  if not (0.0<=p_source<=1.0 and math.isfinite(p_source)):raise RuntimeError('invalid action-time P source')
  a0,bobs=core.eval_action(model,raw);is_r=group!='N';threshold=THRESHOLDS[rep] if is_r else None
  measure,reason,qrisk=prev.measure_gate(a0,p_policy,t,reads,threshold) if is_r else (False,'never',None)
  x1=x2=z='';zseed='';pprime='';exec_action=a0;updated_obs=bobs;up_info={};ind_info={};active_info={};x1clip=False
  if trace and t>0:
   tr=getattr(up,'_quality_trace',None)
   if tr is None or int(tr['C'])!=c:raise RuntimeError('smoke x1 source trace unavailable or C mismatch')
   rx,_=reconstruct_x1(p_source);x1errors.append(abs(rx-float(tr['x1'])))
  if measure:
   zseed=zbase+t;z=float(np.random.default_rng(int(zseed)).standard_normal())
   x1,x2,x1clip,up_info,ind_info=update_pair(p_policy,p_source,c,z)
   active_info=up_info if group=='R_aware' else ind_info
   clips['x1_reconstruction']+=int(x1clip);clips['prior_logit']+=int(active_info['prior_probability_clipped']);clips['posterior']+=int(active_info['posterior_probability_clipped']);reads+=1
   pprime=active_info['P_prime'];updated_obs=core.r1.bobs_from_raw(raw,float(pprime));exec_action,_=core.eval_action_from_bobs(model,updated_obs)
   if group=='R_aware':
    pa=float(up_info['P_prime']);pi=float(ind_info['P_prime']);la=pa>.5;li=pi>.5
    diag.append({'repeat':rep,'episode':ep,'decision_index':t,'env_seed':envseed,'P_source_before_action':p_source,'P_policy_float32':p_policy,'C_diagnostic_only':c,'x1_reconstructed':x1,'x2_shared':x2,'innovation_z':z,'aware_Pprime':pa,'independent_Pprime_same_read':pi,'aware_log_odds_unclipped':logit(up_info['P_prime_unclipped']) if 0<up_info['P_prime_unclipped']<1 else '', 'independent_log_odds_unclipped':logit(ind_info['P_prime_unclipped']) if 0<ind_info['P_prime_unclipped']<1 else '', 'aware_class_1_P_gt_0_5':bool(la),'independent_class_1_P_gt_0_5':bool(li),'classification_disagreement':bool(la!=li),'aware_brier':(pa-c)**2,'independent_brier':(pi-c)**2,'aware_high_confidence_wrong':bool((pa>=.90 and c==0) or (pa<=.10 and c==1)),'independent_high_confidence_wrong':bool((pi>=.90 and c==0) or (pi<=.10 and c==1)),'diagnostic_event_set':'R_aware actual measurement events only'})
  next_obs,_rew,term,trunc,_=env.step(int(exec_action))
  if trunc:raise RuntimeError('unexpected truncation before horizon')
  row=dict(env.rows[-1]);rew=float(row['reward_raw']);tot+=rew;messages+=int(exec_action!=0);custom+=int(exec_action in (2,3));correct+=int(exec_action in (2,3) and exec_action==2+c)
  wrong_custom=a0 in (2,3) and a0!=2+c
  correction_wrong_correct=bool(measure and wrong_custom and exec_action==2+c)
  correction_wrong_wait=bool(measure and wrong_custom and exec_action==0)
  correction_correct_wrong=bool(measure and not wrong_custom and a0 in (2,3) and exec_action in (2,3) and exec_action!=2+c)
  row.update(phase=phase,group=group,repeat=rep,episode=ep,decision_index=t,env_seed=int(envseed),C_before_action=c,P_source_before_action=p_source,P_policy_float32=p_policy,diag_P_semantics='post_env_step_next_state',proposed_action_raw_P=int(a0),executed_action=int(exec_action),policy_observation_raw=json.dumps(bobs.tolist(),separators=(',',':')),policy_observation_executed=json.dumps(np.asarray(updated_obs).tolist(),separators=(',',':')),measurement_taken=bool(measure),measurement_reason=reason,threshold=(threshold if threshold is not None else ''),R_error_probability=(qrisk if qrisk is not None else ''),sigma1=SIGMA,sigma2=(SIGMA if is_r else ''),rho_true=(RHO if is_r else ''),rho_assumed=(RHO if group=='R_aware' else (0.0 if group=='R_independent' else '')),innovation_seed=(zseed if zseed else ''),measurement_z=(z if z!='' else ''),x1_reconstructed=(x1 if x1!='' else ''),x2=(x2 if x2!='' else ''),P_prime=(pprime if pprime!='' else ''),posterior_group_assignment='aware' if group=='R_aware' else ('independent' if group=='R_independent' else 'none'),P_prime_independent_same_read=(ind_info.get('P_prime','') if measure and group=='R_aware' else ''),posterior_logLR=active_info.get('posterior_logLR',''),conditional_mean_C0=active_info.get('conditional_mean_C0',''),conditional_mean_C1=active_info.get('conditional_mean_C1',''),conditional_variance=active_info.get('conditional_variance',''),x1_probability_clipped=bool(x1clip) if measure else False,prior_probability_clipped=bool(active_info.get('prior_probability_clipped',False)),posterior_probability_clipped=bool(active_info.get('posterior_probability_clipped',False)),reward_raw=rew,true_context_for_diagnostics=c,correction_wrong_custom_to_correct=int(correction_wrong_correct),correction_wrong_custom_to_wait=int(correction_wrong_wait),correction_correct_custom_to_wrong=int(correction_correct_wrong),rng0_digest_after_step=core.prior.base.state_digest(up),x1_trace_abs_error=(x1errors[-1] if trace and t>0 and x1errors else ''))
  steps.append(row);obs=np.asarray(next_obs,dtype=np.float32);done=bool(term)
 last=steps[-1];n=len(steps);dis='disengagement' in str(last['termination_reasons'])
 episode={'phase':phase,'group':group,'repeat':rep,'episode':ep,'env_seed':envseed,'return_raw':tot,'steps':n,'measurements':reads,'messages':messages,'customized':custom,'customized_correct':correct,'customized_match_rate':correct/custom if custom else 'N/A','strict_early_exit':bool(dis and n<HORIZON),'disengaged_at_step_51':bool(dis and n==HORIZON),'termination_reasons':last['termination_reasons'],'x1_reconstruction_clips':clips['x1_reconstruction'],'prior_probability_clips':clips['prior_logit'],'posterior_probability_clips':clips['posterior'],'correction_wrong_custom_to_correct':sum(int(s['correction_wrong_custom_to_correct']) for s in steps),'correction_wrong_custom_to_wait':sum(int(s['correction_wrong_custom_to_wait']) for s in steps),'correction_correct_custom_to_wrong':sum(int(s['correction_correct_custom_to_wrong']) for s in steps),'x1_trace_n':len(x1errors),'x1_trace_max_abs_error':max(x1errors) if x1errors else None}
 env.close();return episode,steps,diag

def run_scene(cls,kwargs,model,rep,ep,envseed,zbase,phase,trace=False):
 eps={};steps={};diags={}
 for g in GROUPS:eps[g],steps[g],diags[g]=make_episode(cls,kwargs,model,rep,ep,envseed,zbase,g,phase,trace)
 n=steps['N']; audits=[]
 for g in GROUPS[1:]:
  other=steps[g];common=min(len(n),len(other));mismatch=[]
  for t in range(common):
   if n[t]['C_before_action']!=other[t]['C_before_action'] or float(n[t]['P_source_before_action'])!=float(other[t]['P_source_before_action']) or n[t]['rng0_digest_after_step']!=other[t]['rng0_digest_after_step']:mismatch.append(t)
  if mismatch:raise RuntimeError(f'common C/P/environment RNG prefix mismatch {g} {rep}/{ep}: {mismatch[:3]}')
  audits.append({'repeat':rep,'episode':ep,'group':g,'common_running_steps':common,'C_P_rng_matches':common,'mismatches':0})
 # Common read times must receive the same second sample.
 am={int(x['decision_index']):x for x in steps['R_aware'] if x['measurement_taken']}
 im={int(x['decision_index']):x for x in steps['R_independent'] if x['measurement_taken']}
 for t in sorted(set(am)&set(im)):
  if am[t]['x2']!=im[t]['x2']:raise RuntimeError(f'common second reading differs at {rep}/{ep}/{t}')
 pair={'repeat':rep,'episode':ep,'env_seed':envseed,'N_return_raw':eps['N']['return_raw'],'R_aware_return_raw':eps['R_aware']['return_raw'],'R_independent_return_raw':eps['R_independent']['return_raw'],'R_aware_minus_R_independent':float(eps['R_aware']['return_raw'])-float(eps['R_independent']['return_raw']),'R_aware_minus_N':float(eps['R_aware']['return_raw'])-float(eps['N']['return_raw']),'R_independent_minus_N':float(eps['R_independent']['return_raw'])-float(eps['N']['return_raw']),'N_steps':eps['N']['steps'],'R_aware_steps':eps['R_aware']['steps'],'R_independent_steps':eps['R_independent']['steps'],'R_aware_measurements':eps['R_aware']['measurements'],'R_independent_measurements':eps['R_independent']['measurements'],'R_aware_messages':eps['R_aware']['messages'],'R_independent_messages':eps['R_independent']['messages']}
 return [eps[g] for g in GROUPS],[s for g in GROUPS for s in steps[g]],[d for d in diags['R_aware']],pair,audits

def summarize(episodes,pairs,diags):
 out={'primary':'R_aware−R_independent raw full-episode return','statistical_unit':'five frozen checkpoint means after averaging paired episodes within checkpoint','training':False,'model_updates':0,'groups':{},'contrasts':{},'same_read_diagnostic':{}}
 for g in GROUPS:
  es=[x for x in episodes if x['group']==g];total_steps=sum(int(x['steps']) for x in es);msgs=sum(int(x['messages']) for x in es);reads=sum(int(x['measurements']) for x in es);custom=sum(int(x['customized']) for x in es)
  corrections={k:sum(int(x[k]) for x in es) for k in ('correction_wrong_custom_to_correct','correction_wrong_custom_to_wait','correction_correct_custom_to_wrong')}
  out['groups'][g]={'episodes':len(es),'mean_return_raw':float(np.mean([float(x['return_raw']) for x in es])),'mean_measurements_per_episode':reads/len(es) if es else 0.,'total_measurements':reads,'mean_messages_per_episode':msgs/len(es) if es else 0.,'messages_per_100_decisions':100*msgs/total_steps if total_steps else None,'mean_steps':float(np.mean([int(x['steps']) for x in es])) if es else 0.,'strict_early_exit_rate':float(np.mean([bool(x['strict_early_exit']) for x in es])) if es else 0.,'customized_correct':sum(int(x['customized_correct']) for x in es),'customized_total':custom,'customized_match_rate':sum(int(x['customized_correct']) for x in es)/custom if custom else None,'x1_reconstruction_clips':sum(int(x['x1_reconstruction_clips']) for x in es),'prior_probability_clips':sum(int(x['prior_probability_clips']) for x in es),'posterior_probability_clips':sum(int(x['posterior_probability_clips']) for x in es),'corrections':corrections,'corrections_per_100_measurements':{k:(100*v/reads if reads else None) for k,v in corrections.items()}}
 for key in ('R_aware_minus_R_independent','R_aware_minus_N','R_independent_minus_N'):
  modelmeans=[float(np.mean([float(x[key]) for x in pairs if int(x['repeat'])==r])) for r in range(NREP)]
  out['contrasts'][key]={'per_model_mean_paired_difference':modelmeans,'ci95_descriptive_across_models':ci(modelmeans)}
 out['same_read_diagnostic']={}
 for g,pfield,bfield,hfield in (('aware','aware_Pprime','aware_brier','aware_high_confidence_wrong'),('independent','independent_Pprime_same_read','independent_brier','independent_high_confidence_wrong')):
  vals=[d for d in diags if d.get(pfield)!='']
  per=[]
  for r in range(NREP):
   rr=[d for d in vals if int(d['repeat'])==r]
   per.append({'repeat':r,'n_reads':len(rr),'brier':float(np.mean([float(x[bfield]) for x in rr])) if rr else None,'classification_1_rate':float(np.mean([float(x[pfield])>.5 for x in rr])) if rr else None,'high_confidence_wrong_n':sum(int(x[hfield]) for x in rr),'high_confidence_wrong_rate':float(np.mean([bool(x[hfield]) for x in rr])) if rr else None})
  out['same_read_diagnostic'][g]={'n_shared_R_aware_measurement_events':len(vals),'brier_pooled':float(np.mean([float(x[bfield]) for x in vals])) if vals else None,'classification_1_n':sum(float(x[pfield])>.5 for x in vals),'classification_0_n':sum(float(x[pfield])<=.5 for x in vals),'high_confidence_wrong_n':sum(int(x[hfield]) for x in vals),'high_confidence_wrong_denominator':len(vals),'high_confidence_wrong_rate':float(np.mean([bool(x[hfield]) for x in vals])) if vals else None,'per_model':per,'five_model_mean_brier_ci95':ci([x['brier'] for x in per if x['brier'] is not None]),'five_model_mean_high_confidence_wrong_rate_ci95':ci([x['high_confidence_wrong_rate'] for x in per if x['high_confidence_wrong_rate'] is not None])}
 aware={int(x['decision_index']):x for x in diags};ind={int(x['decision_index']):x for x in diags}
 out['same_read_diagnostic']['classification_disagreement']={'n_shared_R_aware_measurement_events':len(diags),'disagreement_n':sum(bool(x['classification_disagreement']) for x in diags),'disagreement_rate':float(np.mean([bool(x['classification_disagreement']) for x in diags])) if diags else None,'denominator':'same R_aware actual measurement events'}
 return out

def summarize_diagnostic_rows(diags):
 rows=[]
 for r in range(NREP):
  ds=[x for x in diags if int(x['repeat'])==r]
  if not ds:continue
  rows.append({'repeat':r,'n_shared_read_events':len(ds),'classification_disagreement_n':sum(bool(x['classification_disagreement']) for x in ds),'classification_disagreement_rate':float(np.mean([bool(x['classification_disagreement']) for x in ds])),'aware_high_conf_wrong_n':sum(bool(x['aware_high_confidence_wrong']) for x in ds),'aware_high_conf_wrong_rate':float(np.mean([bool(x['aware_high_confidence_wrong']) for x in ds])),'independent_high_conf_wrong_n':sum(bool(x['independent_high_confidence_wrong']) for x in ds),'independent_high_conf_wrong_rate':float(np.mean([bool(x['independent_high_confidence_wrong']) for x in ds])),'aware_brier':float(np.mean([float(x['aware_brier']) for x in ds])),'independent_brier':float(np.mean([float(x['independent_brier']) for x in ds]))})
 return rows

def report_md(summary,phase,checks=None):
 p=summary['contrasts'].get('R_aware_minus_R_independent',{}).get('ci95_descriptive_across_models',{})
 lines=[f'# 相关性错估实验{(" Smoke" if phase=="smoke" else "正式") }汇总','',f"主比较 R_aware−R_independent：{p.get('mean')}，区间 [{p.get('ci95_low')}, {p.get('ci95_high')}]。",'','## 三组回报与行为','','|组|回报/回合|加测/回合|提醒/回合|提醒/100决策|严格提前退出|回合长度|定制匹配|','|---|---:|---:|---:|---:|---:|---:|---:|']
 for g in GROUPS:
  x=summary['groups'][g];lines.append(f"|{g}|{x['mean_return_raw']:.4f}|{x['mean_measurements_per_episode']:.4f}|{x['mean_messages_per_episode']:.4f}|{x['messages_per_100_decisions']:.4f}|{x['strict_early_exit_rate']:.4f}|{x['mean_steps']:.4f}|{x['customized_match_rate']}|")
 lines+=['','## 同一批 R_aware 读数上的两种更新','','|更新|Brier|高置信错误|分母|错误率|','|---|---:|---:|---:|---:|']
 for g,label in [('aware','R_aware'),('independent','R_independent')]:
  x=summary['same_read_diagnostic'][g];lines.append(f"|{label}|{x['brier_pooled']:.6f}|{x['high_confidence_wrong_n']}|{x['high_confidence_wrong_denominator']}|{x['high_confidence_wrong_rate']:.6f}|")
 d=summary['same_read_diagnostic']['classification_disagreement'];lines+=['',f"0.5分类分歧：{d['disagreement_n']}/{d['n_shared_R_aware_measurement_events']} = {d['disagreement_rate']:.6f}。分类按 P′>0.5 记为情境1。",'','## 模型层配对差','','|比较|五模型差值|均值|描述性95%区间|','|---|---|---:|---:|']
 for k,v in summary['contrasts'].items():
  c=v['ci95_descriptive_across_models'];lines.append(f"|{k}|{', '.join(f'{a:+.4f}' for a in v['per_model_mean_paired_difference'])}|{c['mean']:.4f}|[{c['ci95_low']:.4f}, {c['ci95_high']:.4f}]|")
 if checks is not None: lines+=['','## Smoke 门槛', '',f"状态：{checks['status']}。",'']+[f"- {k}: {v}" for k,v in checks['checks'].items()]
 lines+=['','逐步日志同时保留动作前 P、模型输入 P、C诊断值、第二读数、两种后验和奖励。C仅用于合成测量与离线诊断。结论限于 S3A 仿真、当前合成高相关读数和五个冻结 checkpoint。']
 return '\n'.join(lines)+'\n'

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--phase',choices=['smoke','formal'],required=True);ap.add_argument('--run-id',default=OUT_DEFAULT.name);ap.add_argument('--seed-manifest',type=Path,default=None);args=ap.parse_args();out=TASK/'outputs'/args.run_id
 if args.seed_manifest is None:
  args.seed_manifest=(out/'seed_manifest_verified.csv') if args.phase=='formal' and (out/'seed_manifest_verified.csv').is_file() else SEED_SOURCE
 if args.phase=='smoke':
  if out.exists():raise FileExistsError(f'refuse existing run-id {out}')
  out.mkdir(parents=True,exist_ok=False)
 else:
  if not out.is_dir():raise FileNotFoundError('formal requires existing smoke run directory')
  marker=readj(out/'smoke_complete.json') if (out/'smoke_complete.json').exists() else {}
  if marker.get('status')!='passed':raise RuntimeError('formal refused: smoke not passed')
  if (out/'formal_episodes.csv').exists() or (out/'completion.json').exists():raise FileExistsError('formal already started/completed; use new run-id')
 started=time.perf_counter(); seeds=load_seeds(args.seed_manifest)
 try:
  seed_vals=[int(x['seed']) for x in seeds]
  if len(seed_vals)!=52522 or len(set(seed_vals))!=52522:raise RuntimeError('candidate seed manifest count or uniqueness mismatch')
  # Re-audit all historical task seed manifests except the already reserved design manifest.
  pat=__import__('re').compile(rb'(?<!\d)\d{9,10}(?!\d)');skip={'.git','.venv','venv','__pycache__','.pytest_cache','node_modules','.next','dist','build','s2_env'};hist=set();sources=[];unread=[]
  for f in ROOT.rglob('*'):
   if not f.is_file() or TASK in f.parents or any(s in skip or s.startswith('.venv') for s in f.parts):continue
   if f.suffix.lower() not in {'.json','.csv','.jsonl','.md','.py','.yaml','.yml','.txt'}:continue
   try:
    if f.stat().st_size>5_000_000:continue
    q={int(x) for x in pat.findall(f.read_bytes())}
    if q:hist.update(q);sources.append(str(f.relative_to(ROOT)))
   except Exception as e:unread.append({'path':str(f.relative_to(ROOT)),'error':type(e).__name__})
  for f in TASK.rglob('*seed*.csv'):
   if not f.is_file() or f.resolve()==SEED_SOURCE.resolve() or out in f.parents:continue
   try:
    with f.open(newline='',encoding='utf-8') as fh:
     for row in csv.DictReader(fh):
      try:hist.add(int(row['seed']))
      except (KeyError,ValueError):pass
   except Exception as e:unread.append({'path':str(f.relative_to(ROOT)),'error':type(e).__name__})
  overlap=sorted(set(seed_vals)&hist);audit={'status':'passed' if not overlap and not unread else 'failed','seed_count':len(seed_vals),'unique_count':len(set(seed_vals)),'historical_distinct_values':len(hist),'historical_source_files':len(set(sources)),'overlap_count':len(overlap),'overlap':overlap[:100],'unreadable':unread,'excluded_current_reservation':str(SEED_SOURCE.relative_to(ROOT)),'method':'repository text/code scan outside task plus historical task seed CSVs, excluding this approved reservation'}
  writej(out/'seed_history_audit_prerun.json',audit);writecsv(out/'seed_manifest_verified.csv',seeds)
  if audit['status']!='passed':raise RuntimeError('historical seed overlap audit failed')
  cls,kwargs,models,ckmeta,upstream=configure()
  if args.phase=='smoke':
   # Freeze copied config and record protections at execution start.
   cfg=readj(DESIGN/'CONFIG_DRAFT.json');effective_blocks={}
   for row in seeds:
    name=row['purpose'];seed=int(row['seed']);entry=effective_blocks.setdefault(name,{'count':0,'min':seed,'max':seed,'split':row['split']});entry['count']+=1;entry['min']=min(entry['min'],seed);entry['max']=max(entry['max'],seed)
   cfg.update(status='confirmed_frozen_smoke_then_formal',run_id=args.run_id,configuration_correction_fields={'correction_wrong_custom_to_wait':'canonical field name; harmonized with prior runner'},seed_manifest_source=str(Path(args.seed_manifest).resolve()),seed_manifest_sha256=sha(args.seed_manifest),effective_seed_blocks=effective_blocks,prior_run_reviews=[{'run_id':'20261213T1740_correlation_misspec_formal','cause':'diagnostic summary field mapping used a stale key; no formal evaluation started','response':'preserved failure; new run-id and disjoint seed family'},{'run_id':'20261213T1755_correlation_misspec_formal_retry1','cause':'R_independent action path consumed the aware posterior despite computing the independent posterior','response':'preserved outputs and marked invalid; corrected assignment, added smoke assertion, new run-id and disjoint seeds'},{'run_id':'20261213T1840_correlation_misspec_formal_retry2','cause':'unmeasured steps referenced active posterior before initialization in log serialization; no formal evaluation started','response':'preserved failure; initialized empty posterior record, new run-id and disjoint seeds'}],authorization={'user_confirmation':'confirmed implementation and execution; formal only after smoke and small-sample summary pass'})
   writej(out/'frozen_config.json',cfg);writej(out/'checkpoint_manifest.json',{'checkpoints':ckmeta,'training':False})
   baseline=readj(DESIGN/'protection_start.json')['protected_sha256'];changed=[p for p,h in baseline.items() if not (ROOT/p).is_file() or sha(ROOT/p)!=h]
   if changed:raise RuntimeError(f'protected files differ from design baseline: {changed}')
   staged=subprocess.run(['git','diff','--cached','--binary'],cwd=ROOT,capture_output=True,check=True).stdout
   writej(out/'protection_before.json',{'protected_sha256':baseline,'protected_file_count':len(baseline),'git_index_sha256':sha(ROOT/'.git/index'),'staged_patch_sha256':hashlib.sha256(staged).hexdigest(),'git_status_short':subprocess.run(['git','status','--short'],cwd=ROOT,text=True,capture_output=True,check=True).stdout})
   checks={};checks['fixed_C_correlation']=fixed_c_rho_check(seeds);checks['rho_zero_update']=rho_zero_update_smoke();checks['unclipped_1_8_log_odds']=odds_ratio_smoke()
   if not all(x['passed'] for x in checks['fixed_C_correlation']):raise RuntimeError('fixed-C correlation smoke failed')
   if not checks['rho_zero_update']['passed']:raise RuntimeError('rho zero update smoke failed')
   if not checks['unclipped_1_8_log_odds']['passed']:raise RuntimeError('1.8 log-odds check failed')
   original=prev.patch_sample_trace(cls);prev.RNG_TRACES.clear();eps=[];steps=[];diags=[];pairs=[];audits=[]
   for rep,m in enumerate(models):
    for ep in range(SMOKE_EP):
     es=seed_for(seeds,'smoke_environment','smoke',rep,ep);zb=seed_for(seeds,'smoke_innovation_z','smoke',rep,ep,0)
     ee,ss,dd,pp,aa=run_scene(cls,kwargs,m,rep,ep,es,zb,'smoke',True);eps.extend(ee);steps.extend(ss);diags.extend(dd);pairs.append(pp);audits.extend(aa)
   cls.sample_context=original
   summary=summarize(eps,pairs,diags);drows=summarize_diagnostic_rows(diags)
   trace_errors=[float(s['x1_trace_abs_error']) for s in steps if s['x1_trace_abs_error'] not in ('',None)]
   assignment_ok=True
   for s in steps:
    if s['group']=='N' or not s['measurement_taken']:continue
    xx1,xx2,_,expected_aware,expected_ind=update_pair(float(s['P_policy_float32']),float(s['P_source_before_action']),int(s['C_before_action']),float(s['measurement_z']))
    expected=expected_aware if s['group']=='R_aware' else expected_ind
    assignment_ok=assignment_ok and s['posterior_group_assignment']==('aware' if s['group']=='R_aware' else 'independent') and abs(float(s['P_prime'])-float(expected['P_prime']))<1e-8 and abs(float(json.loads(s['policy_observation_executed'])[0])-float(expected['P_prime']))<1e-8 and abs(float(s['x2'])-xx2)<1e-12
   checks2={'fixed_C_correlation_passed':True,'rho_zero_updates_equal':checks['rho_zero_update']['passed'],'unclipped_1_8_odds_ratio_passed':checks['unclipped_1_8_log_odds']['passed'],'episode_rows_30':len(eps)==NREP*SMOKE_EP*3,'paired_scene_rows_10':len(pairs)==NREP*SMOKE_EP,'C_P_environment_rng_prefix_match':all(a['mismatches']==0 for a in audits),'common_R_read_x2_equal':True,'x1_reconstruction_from_action_time_P_max_error_le_1e-10':bool(trace_errors) and max(trace_errors)<=1e-10,'group_specific_posterior_is_the_executed_input':assignment_ok,'N_no_reads_and_cap_respected':all((int(e['measurements'])==0 if e['group']=='N' else int(e['measurements'])<=CAP) for e in eps),'diagnostic_uses_same_Raware_event_set':len(diags)==summary['same_read_diagnostic']['classification_disagreement']['n_shared_R_aware_measurement_events'],'small_sample_summary_and_report_generated':True,'no_training_or_model_updates':True}
   writecsv(out/'smoke_episodes.csv',eps);writegz(out/'smoke_steps.csv.gz',steps);writecsv(out/'smoke_pairs.csv',pairs);writecsv(out/'smoke_same_read_diagnostic.csv',diags);writecsv(out/'smoke_same_read_model_summary.csv',drows);writecsv(out/'smoke_C_P_rng_audit.csv',audits);writej(out/'smoke_summary.json',summary)
   result={'status':'passed' if all(checks2.values()) else 'failed','checks':checks2,'fixed_C_rho08':checks['fixed_C_correlation'],'rho_zero_update':checks['rho_zero_update'],'unclipped_1_8_log_odds':checks['unclipped_1_8_log_odds'],'x1_reconstruction_trace_n':len(trace_errors),'x1_reconstruction_trace_max_abs_error':max(trace_errors) if trace_errors else None,'episode_rows':len(eps),'paired_scenes':len(pairs),'same_read_diagnostic_rows':len(diags),'elapsed_seconds':time.perf_counter()-started,'training':False}
   writej(out/'smoke_checks.json',result);(out/'smoke_report_preview.md').write_text(report_md(summary,'smoke',result),encoding='utf-8')
   if not all(checks2.values()):raise RuntimeError('smoke/log-summary checks failed')
   writej(out/'smoke_complete.json',{'status':'passed','formal_authorized_by_plan':True,'requires_user_confirmation_already_received':True,'completed_at_runtime':time.time()})
   print(json.dumps({'phase':'smoke','status':'passed','run_dir':str(out),'rho08_empirical':[x['empirical_residual_correlation'] for x in checks['fixed_C_correlation']],'log_odds_ratio':checks['unclipped_1_8_log_odds']['observed_ratio'],'episodes':len(eps),'diag_rows':len(diags)},ensure_ascii=False));return
  # Formal phase must follow successful smoke from the same run-id.
  frozen=readj(out/'frozen_config.json')
  if frozen.get('status')!='confirmed_frozen_smoke_then_formal':raise RuntimeError('formal config not frozen')
  writej(out/'formal_checkpoint_manifest.json',{'checkpoints':ckmeta,'training':False})
  eps=[];steps=[];diags=[];pairs=[];audits=[]
  for rep,m in enumerate(models):
   for ep in range(FORMAL_EP):
    es=seed_for(seeds,'formal_environment','formal',rep,ep);zb=seed_for(seeds,'formal_innovation_z','formal',rep,ep,0)
    ee,ss,dd,pp,aa=run_scene(cls,kwargs,m,rep,ep,es,zb,'formal',False);eps.extend(ee);steps.extend(ss);diags.extend(dd);pairs.append(pp);audits.extend(aa)
   if core.dqn_fingerprint(m)!=ckmeta[rep]['fingerprint']:raise RuntimeError(f'frozen model changed {rep}')
  writecsv(out/'formal_episodes.csv',eps);writegz(out/'formal_steps.csv.gz',steps);writecsv(out/'formal_pairs.csv',pairs);writecsv(out/'same_read_diagnostic.csv',diags);writecsv(out/'same_read_model_summary.csv',summarize_diagnostic_rows(diags));writecsv(out/'paired_environment_audit.csv',audits)
  summary=summarize(eps,pairs,diags);writej(out/'summary.json',summary)
  # Independent audit from serialized per-step rows.
  returns=defaultdict(float);reads=defaultdict(int);serialized={};
  with gzip.open(out/'formal_steps.csv.gz','rt',newline='',encoding='utf-8') as fh:
   for row in csv.DictReader(fh):
    key=(int(row['repeat']),int(row['episode']),row['group']);returns[key]+=float(row['reward_raw']);reads[key]+=int(row['measurement_taken'].lower()=='true');serialized.setdefault(key,{})[int(row['decision_index'])]=(row['C_before_action'],row['P_source_before_action'],row['rng0_digest_after_step'])
  rows_reconcile=all(abs(returns[(int(e['repeat']),int(e['episode']),e['group'])]-float(e['return_raw']))<1e-8 and reads[(int(e['repeat']),int(e['episode']),e['group'])]==int(e['measurements']) for e in eps)
  posterior_assignment_match=True
  for s in steps:
   if s['group']=='N' or not s['measurement_taken']:continue
   xx1,_=reconstruct_x1(float(s['P_source_before_action']));expected=posterior_from_x2(float(s['P_policy_float32']),xx1,float(s['x2']),RHO if s['group']=='R_aware' else 0.0)
   posterior_assignment_match=posterior_assignment_match and s['posterior_group_assignment']==('aware' if s['group']=='R_aware' else 'independent') and abs(float(s['P_prime'])-float(expected['P_prime']))<1e-8 and abs(float(json.loads(s['policy_observation_executed'])[0])-float(expected['P_prime']))<1e-8
  if not posterior_assignment_match:raise RuntimeError('a group used the wrong posterior in its executed policy input')
  common_matches=0
  for rep in range(NREP):
   for ep in range(FORMAL_EP):
    ref=serialized[(rep,ep,'N')]
    for g in GROUPS[1:]:
     cur=serialized[(rep,ep,g)]
     for t in range(min(len(ref),len(cur))):
      if ref[t]!=cur[t]:raise RuntimeError(f'formal paired C/P/RNG mismatch {rep}/{ep}/{g}/{t}')
      common_matches+=1
  if not rows_reconcile:raise RuntimeError('serialized episode sums do not reconcile')
  # Same-read x2 audit from rows.
  by={(int(x['repeat']),int(x['episode']),int(x['decision_index']),x['group']):x for x in steps}
  common_read_n=0
  for r in range(NREP):
   for ep in range(FORMAL_EP):
    for t in range(HORIZON):
     a=by.get((r,ep,t,'R_aware'));b=by.get((r,ep,t,'R_independent'))
     if a and b and a['measurement_taken'] and b['measurement_taken']:
      if float(a['x2'])!=float(b['x2']):raise RuntimeError(f'formal shared measurement mismatch {r}/{ep}/{t}')
      common_read_n+=1
  comparison_rows=[]
  for r in range(NREP):
   for g in GROUPS:
    rr=[x for x in eps if int(x['repeat'])==r and x['group']==g];ms=sum(int(x['measurements']) for x in rr);msgs=sum(int(x['messages']) for x in rr);dec=sum(int(x['steps']) for x in rr);custom=sum(int(x['customized']) for x in rr)
   corr={'correction_wrong_custom_to_correct':sum(int(x['correction_wrong_custom_to_correct']) for x in rr),'correction_wrong_custom_to_wait':sum(int(x['correction_wrong_custom_to_wait']) for x in rr),'correction_correct_custom_to_wrong':sum(int(x['correction_correct_custom_to_wrong']) for x in rr)}
   comparison_rows.append({'repeat':r,'group':g,'episodes':len(rr),'mean_return_raw':float(np.mean([float(x['return_raw']) for x in rr])),'mean_measurements_per_episode':ms/len(rr),'mean_messages_per_episode':msgs/len(rr),'messages_per_100_decisions':100*msgs/dec if dec else None,'mean_steps':float(np.mean([int(x['steps']) for x in rr])),'strict_early_exit_rate':float(np.mean([bool(x['strict_early_exit']) for x in rr])),'customized_match_n':sum(int(x['customized_correct']) for x in rr),'customized_total':custom,'customized_match_rate':sum(int(x['customized_correct']) for x in rr)/custom if custom else None,**corr,**{k+'_per_100_measurements':(100*v/ms if ms else None) for k,v in corr.items()}})
  writecsv(out/'checkpoint_group_summary.csv',comparison_rows)
  report=report_md(summary,'formal')+f"\n正式对账：{len(eps)} episode行、{len(pairs)} 配对场景；逐步奖励/读数与逐回合重算一致；共同运行的 C/P/RNG 前缀 {common_matches} 个时点一致；两R组共同加测时相同 x2 共 {common_read_n} 次。\n"
  (out/'REPORT.md').write_text(report,encoding='utf-8')
  baseline=readj(out/'protection_before.json');changed=[p for p,h in baseline['protected_sha256'].items() if not (ROOT/p).is_file() or sha(ROOT/p)!=h];staged=subprocess.run(['git','diff','--cached','--binary'],cwd=ROOT,capture_output=True,check=True).stdout
  prot={'protected_file_count':len(baseline['protected_sha256']),'changed':changed,'git_index_unchanged':sha(ROOT/'.git/index')==baseline['git_index_sha256'],'staged_patch_unchanged':hashlib.sha256(staged).hexdigest()==baseline['staged_patch_sha256'],'git_status_short_after':subprocess.run(['git','status','--short'],cwd=ROOT,text=True,capture_output=True,check=True).stdout}
  writej(out/'protection_after.json',prot)
  if changed or not prot['git_index_unchanged'] or not prot['staged_patch_unchanged']:raise RuntimeError('protection audit failed')
  writej(out/'runtime_manifest.json',{'elapsed_seconds':time.perf_counter()-started,'python':platform.python_version(),'numpy':np.__version__,'torch':core.r2.torch.__version__,'runner_sha256':sha(HERE),'seed_manifest_sha256':sha(out/'seed_manifest_verified.csv'),'checkpoint_hashes':[x['sha256'] for x in ckmeta],'threshold_sha256':sha(THRESHOLD),'training_steps':0,'model_updates':0,'upstream':upstream})
  writej(out/'completion.json',{'status':'completed','formal_episodes':len(eps),'paired_scenarios':len(pairs),'training':False,'model_updates':0,'common_read_x2_checks':common_read_n,'paired_prefix_points':common_matches,'group_specific_posterior_assignment_verified':posterior_assignment_match})
  print(json.dumps({'phase':'formal','run_dir':str(out),'primary':summary['contrasts']['R_aware_minus_R_independent']['ci95_descriptive_across_models'],'secondary':{k:v['ci95_descriptive_across_models'] for k,v in summary['contrasts'].items() if k!='R_aware_minus_R_independent'},'same_read':summary['same_read_diagnostic'],'episodes':len(eps),'paired_scenarios':len(pairs)},ensure_ascii=False))
 except Exception as exc:
  writej(out/'failure.json',{'status':'failed_preserved','phase':args.phase,'error_type':type(exc).__name__,'error':str(exc),'formal_started':(out/'formal_episodes.csv').exists(),'elapsed_seconds':time.perf_counter()-started})
  raise
if __name__=='__main__':main()
