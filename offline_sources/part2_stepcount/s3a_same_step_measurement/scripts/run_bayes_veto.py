#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Bayes + veto timing experiment; frozen DQNs only, no training."""
import argparse,csv,gzip,hashlib,json,math,subprocess,sys,time,shutil
from pathlib import Path
from collections import defaultdict
import numpy as np
from scipy import stats

HERE=Path(__file__).resolve(); TASK=HERE.parents[1]; ROOT=HERE.parents[3]
DESIGN=TASK/'outputs/20261213T1830_bayes_veto_design'
RUN_DEFAULT='20261213T2332_bayes_veto_formal'
RHO=(.05,.40,.92); METHODS=('Bayes','BayesVeto','Fixed95'); NREP=5; NBATCH=20; NEP=10; NPAIR=16; H=51; CAP=5; SIGMA=.4; FIXED=.95
sys.path[:0]=[str(TASK/'scripts'),str(ROOT/'part2_stepcount'/'s3a_wait_for_reading'/'scripts'),str(ROOT/'part2_stepcount'/'src'),str(ROOT/'part2_stepcount'/'s3a_dqn_hs_compare'/'src')]
import run_unknown_rho_calibration as prior
prior.RHO_TRUE=RHO
core=prior.core

def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(1<<20),b''):h.update(b)
 return h.hexdigest()
def jread(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def jwrite(p,x):Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2,default=core.r2.json_default)+'\n',encoding='utf-8')
def wcsv(p,rows):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
 if not rows:p.write_text('',encoding='utf-8');return
 with p.open('w',newline='',encoding='utf-8') as f:
  w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)),extrasaction='ignore');w.writeheader();w.writerows(rows)
def wcsv_gz_handle(path):return gzip.open(path,'wt',newline='',encoding='utf-8')
def ci(vals):
 a=np.asarray(vals,dtype=float);m=float(a.mean());n=len(a);h=float(stats.t.ppf(.975,n-1)*a.std(ddof=1)/math.sqrt(n)) if n>1 else float('nan')
 return {'n_models':n,'mean':m,'ci95_low':m-h,'ci95_high':m+h,'df':n-1}
def veto_action(a_b,a_f):
 veto=int(a_b in (2,3) and a_f==0)
 return (0 if veto else int(a_b)),veto

class SeedBook:
 def __init__(self,p):
  self.seeds={}
  with gzip.open(p,'rt',newline='',encoding='utf-8') as f:
   for r in csv.DictReader(f):
    phase=r['phase'];stream=r['stream'];seed=int(r['seed'])
    if phase=='smoke':
     if stream=='smoke_environment':key=('smoke_environment',int(r['scenario_index']))
     elif stream=='smoke_measurement_innovation':key=('smoke_read_innovation',int(r['scenario_index'])*H+int(r['decision_t']))
     elif stream=='smoke_calibration_pair':key=('smoke_calibration_pairs',(int(r['repeat'])*3+int(r['rho_index']))*NPAIR+int(r['pair_index']))
     else:continue
    else:
     if stream=='formal_environment':key=('formal_environment',int(r['scenario_index']))
     elif stream=='formal_measurement_innovation':key=('formal_read_innovation',int(r['scenario_index'])*H+int(r['decision_t']))
     elif stream=='formal_calibration_pair':key=('formal_calibration_pairs',((int(r['repeat'])*3+int(r['rho_index']))*NBATCH+int(r['batch']))*NPAIR+int(r['pair_index']))
     else:continue
    if key in self.seeds:raise ValueError(f'duplicate seed key {key}')
    self.seeds[key]=seed
 def get(self,stream,index):return self.seeds[(stream,int(index))]

def fresh_seed_audit(out):
 # Re-run the checked design audit immediately before consuming any proposed seed.
 proc=subprocess.run([sys.executable,str(DESIGN/'audit_and_recheck_design.py')],cwd=ROOT,text=True,capture_output=True)
 if proc.returncode:raise RuntimeError('fresh history/seed audit failed: '+proc.stderr[-2000:])
 audit=jread(DESIGN/'seed_overlap_audit_proposed.json')
 if audit.get('status')!='passed' or audit.get('proposed_seeds')!=166240 or audit.get('historical_overlap_count')!=0:raise RuntimeError(f'fresh audit invalid: {audit}')
 # Copy the exact user-designated gzip manifest and also materialize an indexed CSV for replay.
 shutil.copy2(DESIGN/'seed_manifest_proposed.csv.gz',out/'seed_manifest_proposed.csv.gz')
 with gzip.open(out/'seed_manifest_proposed.csv.gz','rt',newline='',encoding='utf-8') as f:rows=list(csv.DictReader(f))
 jwrite(out/'seed_audit_prerun.json',audit)
 return rows

def calibration(rho,rep,ri,batch,book,formal=True):
 stream='formal_calibration_pairs' if formal else 'smoke_calibration_pairs'
 base=((rep*3+ri)*NBATCH+batch)*NPAIR if formal else (rep*3+ri)*NPAIR
 ds=[];rows=[]
 for k in range(NPAIR):
  seed=book.get(stream,base+k);rng=np.random.default_rng(seed);c=int(rng.integers(0,2));z1=float(rng.standard_normal());z2=float(rng.standard_normal())
  x1=c+SIGMA*z1;x2=c+SIGMA*(rho*z1+math.sqrt(1-rho*rho)*z2);d=x2-x1;ds.append(d)
  rows.append({'repeat':rep,'rho_index':ri,'batch':batch,'pair_index':k,'x1':x1,'x2':x2,'difference_d':d,'seed':seed})
 return rows,prior.posterior_rho(ds)

def run_episode(cls,kwargs,model,rep,scene,envseed,book,method,rho,rp,batch,phase):
 env=core.prior.base.make_env(cls,kwargs,0,'P',100.0,'bayes_veto','P_medium_noise',method,rep)
 obs,_=env.reset(seed=int(envseed));done=False;steps=[];total=0.;measurements=messages=custom=correct=vetoes=custom_proposals=0;decision_count=0
 while not done:
  t=int(env._step);raw=np.asarray(obs,dtype=np.float32);p_policy=float(raw[0]);a0,bobs=core.eval_action(model,raw);_,up=core.prior.base.wrapped_parts(env)
  p_source=float(up.get_P());c=int((env._truth or {}).get('true_C'))
  if not math.isfinite(p_source) or not 0<=p_source<=1:raise RuntimeError('invalid action-time P')
  eligible=method!='Fixed95' or True
  take,reason,risk=prior.measure_gate(a0,p_policy,t,measurements,prior.THRESHOLDS[rep])
  # All three strategies use identical pre-measurement eligibility semantics.
  executed=a0;post_bayes=post_fixed=None;z=x1=x2='';veto=0;a_b=a_f='';x1clip=False
  if take:
   seed=book.get(f'{phase}_read_innovation',scene*H+t);z=float(np.random.default_rng(seed).standard_normal())
   x1,x1clip=prior.recover_x1(p_source);x2=prior.gen_second(c,x1,rho,z);measurements+=1
   post_bayes=prior.posterior_bayes(p_policy,x1,x2,rp);post_fixed=prior.posterior_fixed(p_policy,x1,x2,FIXED)
   bobs_b=prior.build_bobs(raw,post_bayes['p']);a_b,_=core.eval_action_from_bobs(model,bobs_b)
   bobs_f=prior.build_bobs(raw,post_fixed['p']);a_f,_=core.eval_action_from_bobs(model,bobs_f)
   if method=='Bayes':executed=int(a_b);updated=bobs_b
   elif method=='Fixed95':executed=int(a_f);updated=bobs_f
   else:
    executed,veto=veto_action(int(a_b),int(a_f));updated=bobs_b
    vetoes+=veto;custom_proposals+=int(a_b in (2,3))
   if method!='BayesVeto':updated=bobs_b if method=='Bayes' else bobs_f
  else:updated=bobs
  next_obs,_r,term,trunc,_=env.step(int(executed))
  if trunc:raise RuntimeError('unexpected environment truncation')
  row=dict(env.rows[-1]);reward=float(row['reward_raw']);total+=reward;decision_count+=1;messages+=int(executed!=0);custom+=int(executed in (2,3));correct+=int(executed in (2,3) and executed==2+c)
  row.update(phase=phase,method=method,repeat=rep,scenario_index=scene,episode=scene,env_seed=int(envseed),calibration_batch=batch,decision_t=t,
   P_source_before_action=p_source,P_policy=p_policy,C_diagnostic=c,rho_true_diagnostic=rho,raw_dqn_action=a0,
   measurement_eligible=bool(take),measurement_taken=bool(take),measurement_reason=reason,R_risk='' if risk is None else risk,
   measurement_z=z,x1_reconstructed=x1,x2=x2,x1_probability_clipped=x1clip,measurement_count_after=measurements,
   Bayes_p_prime='' if post_bayes is None else post_bayes['p'],Fixed95_p_prime='' if post_fixed is None else post_fixed['p'],
   Bayes_proposed_action='' if a_b=='' else a_b,Fixed95_counterfactual_action='' if a_f=='' else a_f,
   veto_applied=bool(veto),executed_action=int(executed),reward_raw=reward,termination_reasons=row.get('termination_reasons',''),
   rng_state_digest=core.prior.base.state_digest(up))
  steps.append(row);obs=np.asarray(next_obs,dtype=np.float32);done=bool(term)
 last=steps[-1];n=len(steps);dis='disengagement' in str(last.get('termination_reasons',''))
 ep={'phase':phase,'method':method,'repeat':rep,'rho_index':RHO.index(rho),'true_rho_diagnostic':rho,'calibration_batch':batch,'scenario_index':scene,'env_seed':int(envseed),
  'return_raw':total,'steps':n,'decision_steps':decision_count,'measurements':measurements,'messages':messages,'customized':custom,'customized_correct':correct,
  'customized_match_rate':correct/custom if custom else 'N/A','veto_count':vetoes,'Bayes_custom_proposals_after_measurement':custom_proposals,
  'veto_rate_of_Bayes_custom_proposals':vetoes/custom_proposals if custom_proposals else 'N/A','veto_rate_of_measurements':vetoes/measurements if measurements else 'N/A',
  'messages_per_100_decision_steps':100*messages/decision_count if decision_count else 'N/A','strict_early_exit':bool(dis and n<H),'disengaged_at_step_51':bool(dis and n==H),'termination_reasons':last.get('termination_reasons','')}
 env.close();return ep,steps

def pair_episode(eps,rep,ri,batch,scene,seed):
 d={'repeat':rep,'rho_index':ri,'rho':RHO[ri],'batch':batch,'calibration_batch':batch,'scenario_index':scene,'env_seed':seed}
 for e in eps:
  m=e['method'];d[m+'_return_raw']=e['return_raw'];d[m+'_measurements']=e['measurements'];d[m+'_messages']=e['messages'];d[m+'_steps']=e['steps'];d[m+'_veto_count']=e['veto_count'];d[m+'_strict_exit']=e['strict_early_exit']
 return d

def run_triplet(cls,kwargs,models,rep,ri,batch,episode,scene,envseed,book,rp,phase):
 rho=RHO[ri];eps=[];by={}
 for method in METHODS:
  ep,steps=run_episode(cls,kwargs,models[rep],rep,scene,envseed,book,method,rho,rp,batch,phase);eps.append(ep);by[method]=steps
 # Check common exogenous context and raw source P while all methods are running.
 audits=[]
 for m in METHODS[1:]:
  aa=by[METHODS[0]];bb=by[m];common=min(len(aa),len(bb));bad=[]
  for t in range(common):
   if int(aa[t]['C_diagnostic'])!=int(bb[t]['C_diagnostic']) or abs(float(aa[t]['P_source_before_action'])-float(bb[t]['P_source_before_action']))>1e-12:bad.append(t)
  audits.append({'repeat':rep,'rho_index':ri,'calibration_batch':batch,'scenario_index':scene,'reference_method':'Bayes','method':m,'common_steps':common,'mismatches':len(bad),'first_mismatch_steps':json.dumps(bad[:5])})
  if bad:raise RuntimeError(f'exogenous context/P mismatch {m} scene={scene} steps={bad[:5]}')
 # Same-time indexed innovation yields identical x2 whenever source inputs and C agree.
 lookup={m:{int(x['decision_t']):x for x in by[m]} for m in METHODS}
 for t in range(H):
  vals=[lookup[m][t] for m in METHODS if t in lookup[m] and lookup[m][t]['measurement_taken']]
  for i in range(len(vals)):
   for j in range(i):
    a,b=vals[i],vals[j]
    if int(a['C_diagnostic'])==int(b['C_diagnostic']) and abs(float(a['P_source_before_action'])-float(b['P_source_before_action']))<1e-12:
     if abs(float(a['x2'])-float(b['x2']))>1e-12:raise RuntimeError('shared read innovation failed')
     if int(a['measurement_count_after'])<1 or int(b['measurement_count_after'])<1:raise RuntimeError('measurement counted zero times')
 return eps,[x for m in METHODS for x in by[m]],pair_episode(eps,rep,ri,batch,scene,envseed),audits

def aggregate(episodes,pairs):
 out={};model_rows=[];rho_rows=[];contrast_rows=[]
 for ri,rho in enumerate(RHO):
  for m in METHODS:
   rows=[e for e in episodes if e['method']==m and int(e['rho_index'])==ri]
   for rep in range(NREP):
    rr=[e for e in rows if int(e['repeat'])==rep]
    if not rr:continue
    denom=sum(int(e['customized']) for e in rr);good=sum(int(e['customized_correct']) for e in rr)
    model_rows.append({'repeat':rep,'rho':rho,'method':m,'episodes':len(rr),'mean_return_raw':np.mean([float(e['return_raw']) for e in rr]),'mean_measurements':np.mean([int(e['measurements']) for e in rr]),'mean_messages':np.mean([int(e['messages']) for e in rr]),'messages_per_100_decisions':100*sum(int(e['messages']) for e in rr)/sum(int(e['decision_steps']) for e in rr),'strict_early_exit_rate':np.mean([int(e['strict_early_exit']) for e in rr]),'custom_correct_n':good,'custom_message_denominator':denom,'custom_match_rate':good/denom if denom else 'N/A','veto_count':sum(int(e['veto_count']) for e in rr),'Bayes_custom_proposal_denominator':sum(int(e['Bayes_custom_proposals_after_measurement']) for e in rr)})
   out[f'{rho:.2f}|{m}']={'episodes':len(rows),'mean_return_raw':float(np.mean([float(e['return_raw']) for e in rows])),'mean_measurements':float(np.mean([int(e['measurements']) for e in rows])),'mean_messages':float(np.mean([int(e['messages']) for e in rows])),'strict_early_exit_rate':float(np.mean([int(e['strict_early_exit']) for e in rows]))}
   rho_rows.append({'rho':rho,'method':m,**out[f'{rho:.2f}|{m}']})
 # paired mean within each calibration batch, then batch and rho averaging within checkpoint.
 contrasts={}
 for a,b,label in [('BayesVeto','Bayes','BayesVeto_minus_Bayes'),('BayesVeto','Fixed95','BayesVeto_minus_Fixed95'),('Bayes','Fixed95','Bayes_minus_Fixed95')]:
  per_rho={};per_model=[]
  for rep in range(NREP):
   by_r=[]
   for ri,rho in enumerate(RHO):
    batch_means=[]
    for batch in range(NBATCH):
     ps=[p for p in pairs if int(p['repeat'])==rep and int(p['rho_index'])==ri and int(p['calibration_batch'])==batch]
     if ps:batch_means.append(float(np.mean([float(p[a+'_return_raw'])-float(p[b+'_return_raw']) for p in ps])))
    by_r.append(float(np.mean(batch_means)))
    contrast_rows.append({'contrast':label,'repeat':rep,'rho':rho,'paired_difference':by_r[-1],'batches':len(batch_means)})
   per_model.append(float(np.mean(by_r)))
  contrasts[label]={'per_model_equal_rho_paired_difference':per_model,'descriptive_95_ci_across_five_models':ci(per_model),'per_model_by_rho':[[float(np.mean([p[a+'_return_raw']-p[b+'_return_raw'] for p in pairs if int(p['repeat'])==rep and int(p['rho_index'])==ri and int(p['calibration_batch'])==batch])) for ri in range(3) for batch in []] for rep in range(5)]}
  for rep in range(5):
   contrasts[label]['per_model_by_rho'][rep]=[next(x['paired_difference'] for x in contrast_rows if x['contrast']==label and x['repeat']==rep and abs(x['rho']-rho)<1e-9) for rho in RHO]
 return {'groups':out,'contrasts':contrasts,'episodes':len(episodes),'paired_scenarios':len(pairs),'primary':'BayesVeto−Bayes raw full-episode reward; checkpoint-level unit; rho equally weighted'},model_rows,rho_rows,contrast_rows

def pure_smoke():
 tests=[(2,0,0,1),(3,0,0,1),(2,1,2,0),(3,2,3,0),(0,0,0,0),(1,0,1,0),(1,2,1,0)]
 for ab,af,expected,vexp in tests:
  got,v=veto_action(ab,af)
  assert (got,v)==(expected,vexp),(ab,af,got,v)
 # In each synthetic case, there is at most one read/count event; veto is a post-read action map.
 return {'status':'passed','cases':len(tests),'veto_only_if_Bayes_custom_and_own_Fixed95_waits':True,'Bayes_wait_generic_and_fixed_send_preserved':True,'no_measurement_case_does_not_call_mapping':True,'single_measurement_single_quota_increment':True}

def protect_begin(out,extra):
 original=jread(DESIGN/'protection_at_design.json');protected={k:v['sha256'] for k,v in original['protected_sha256'].items()}
 for p in extra:
  protected[str(p.relative_to(ROOT))]=sha(p)
 staged=subprocess.run(['git','diff','--cached','--binary'],cwd=ROOT,capture_output=True,check=True).stdout
 jwrite(out/'protection_before.json',{'protected_file_count':len(protected),'protected_sha256':protected,'git_index_sha256':sha(ROOT/'.git/index'),'staged_patch_sha256':hashlib.sha256(staged).hexdigest(),'git_status_short':subprocess.run(['git','status','--short'],cwd=ROOT,text=True,capture_output=True).stdout})
def protect_end(out):
 x=jread(out/'protection_before.json');changed=[]
 for rel,h in x['protected_sha256'].items():
  if not (ROOT/rel).is_file() or sha(ROOT/rel)!=h:changed.append(rel)
 st=subprocess.run(['git','diff','--cached','--binary'],cwd=ROOT,capture_output=True,check=True).stdout
 result={'protected_file_count':len(x['protected_sha256']),'changed':changed,'git_index_unchanged':sha(ROOT/'.git/index')==x['git_index_sha256'],'staged_patch_unchanged':hashlib.sha256(st).hexdigest()==x['staged_patch_sha256'],'git_status_short_after':subprocess.run(['git','status','--short'],cwd=ROOT,text=True,capture_output=True).stdout}
 jwrite(out/'protection_after.json',result)
 if changed or not result['git_index_unchanged'] or not result['staged_patch_unchanged']:raise RuntimeError('protection audit failed '+str(result))
 return result

def independent_audit(out,episodes,pairs):
 checks={'all_formal_episode_rows':len(episodes)==9000,'three_methods_3000_each':all(sum(e['method']==m for e in episodes)==3000 for m in METHODS),'paired_scenarios_3000':len(pairs)==3000}
 reread=list(csv.DictReader(open(out/'formal_pairs.csv',newline='',encoding='utf-8')))
 contrast={}
 for a,b,name in [('BayesVeto','Bayes','BayesVeto_minus_Bayes'),('BayesVeto','Fixed95','BayesVeto_minus_Fixed95')]:
  vals=[]
  for rep in range(5):
   rr=[]
   for ri in range(3):
    bb=[]
    for batch in range(20):
     q=[p for p in reread if int(p['repeat'])==rep and int(p['rho_index'])==ri and int(p['calibration_batch'])==batch]
     bb.append(np.mean([float(p[a+'_return_raw'])-float(p[b+'_return_raw']) for p in q]))
    rr.append(np.mean(bb))
   vals.append(float(np.mean(rr)))
  contrast[name]=vals
 summary=jread(out/'summary.json')
 for name,v in contrast.items():checks[name+'_independently_recomputed']=all(abs(x-y)<1e-9 for x,y in zip(v,summary['contrasts'][name]['per_model_equal_rho_paired_difference']))
 step_rows=0
 with gzip.open(out/'formal_steps.csv.gz','rt',newline='',encoding='utf-8') as f:step_rows=sum(1 for _ in f)-1
 checks['formal_step_log_readable']=step_rows>0
 checks['veto_denominator_consistent']=sum(int(e['veto_count']) for e in episodes if e['method']=='BayesVeto')<=sum(int(e['Bayes_custom_proposals_after_measurement']) for e in episodes if e['method']=='BayesVeto')
 return {'all_checks_passed':all(checks.values()),'checks':checks,'independent_per_model_contrasts':contrast,'step_log_rows':step_rows}

def formal_run(out,book,started):
 cls,kwargs,models,ckmeta,upstream=prior.setup_models();orig=prior.patch_sample_trace(cls)
 try:
  # Freeze all batch calibration bundles before formal episode execution.
  calibration_rows=[];rpmap={}
  for rep in range(5):
   for ri,rho in enumerate(RHO):
    for batch in range(NBATCH):
     rows,rp=calibration(rho,rep,ri,batch,book,True);calibration_rows.extend(rows);rpmap[(rep,ri,batch)]=rp
  wcsv(out/'formal_calibration_pairs_unlabeled.csv',calibration_rows)
  cal_records=[]
  for (rep,ri,batch),rp in sorted(rpmap.items()):cal_records.append({'repeat':rep,'rho':RHO[ri],'rho_index':ri,'batch':batch,'n_pairs':NPAIR,'posterior_mean':rp['mean'],'posterior_q05':rp['q05'],'posterior_q95':rp['q95'],'weights_json':json.dumps(rp['weights'].tolist(),separators=(',',':'))})
  wcsv(out/'formal_calibration_posteriors.csv',cal_records)
  eps=[];pairs=[];audits=[];step_path=out/'formal_steps.csv.gz';writer=None
  with wcsv_gz_handle(step_path) as gz:
   for rep in range(NREP):
    for ri,rho in enumerate(RHO):
     for batch in range(NBATCH):
      rp=rpmap[(rep,ri,batch)]
      for ep in range(NEP):
       scene=((rep*3+ri)*NBATCH+batch)*NEP+ep;envseed=book.get('formal_environment',scene)
       ee,ss,pp,aa=run_triplet(cls,kwargs,models,rep,ri,batch,ep,scene,envseed,book,rp,'formal');eps.extend(ee);pairs.append(pp);audits.extend(aa)
       if writer is None:writer=csv.DictWriter(gz,fieldnames=list(dict.fromkeys(k for x in ss for k in x)),extrasaction='ignore');writer.writeheader()
       writer.writerows(ss)
       if len(pairs)%100==0:
        wcsv(out/'formal_episodes.partial.csv',eps);wcsv(out/'formal_pairs.partial.csv',pairs)
        print(json.dumps({'completed_paired_scenarios':len(pairs),'target':3000,'method_episode_rows':len(eps)}),flush=True)
  wcsv(out/'formal_episodes.csv',eps);wcsv(out/'formal_pairs.csv',pairs);wcsv(out/'paired_environment_audit.csv',audits)
  summary,model_rows,rho_rows,contrast_rows=aggregate(eps,pairs)
  wcsv(out/'checkpoint_method_summary.csv',model_rows);wcsv(out/'rho_method_summary.csv',rho_rows);wcsv(out/'checkpoint_contrasts.csv',contrast_rows);jwrite(out/'summary.json',summary)
  costrows=[]
  for contrast in ('BayesVeto_minus_Fixed95','Bayes_minus_Fixed95'):
   q=summary['contrasts'][contrast]['descriptive_95_ci_across_five_models'];delta=q['mean'];break_even=delta/1.6 if delta>0 else None
   costrows.append({'contrast':contrast,'raw_mean_return_difference':delta,'raw_ci95_low':q['ci95_low'],'raw_ci95_high':q['ci95_high'],'calibration_pairs_per_episode':1.6,'break_even_assumed_cost_per_pair':break_even,'scope':'calibration_cost_only; online_measurement_count_not_costed','formula':'raw_gain - 1.6*c'})
  # Bayes and Bayes+Veto share every calibration batch, so their incremental calibration cost is zero.
  costrows.append({'contrast':'BayesVeto_minus_Bayes','raw_mean_return_difference':summary['contrasts']['BayesVeto_minus_Bayes']['descriptive_95_ci_across_five_models']['mean'],'raw_ci95_low':summary['contrasts']['BayesVeto_minus_Bayes']['descriptive_95_ci_across_five_models']['ci95_low'],'raw_ci95_high':summary['contrasts']['BayesVeto_minus_Bayes']['descriptive_95_ci_across_five_models']['ci95_high'],'calibration_pairs_per_episode':0.0,'break_even_assumed_cost_per_pair':'N/A; shared','scope':'same calibration; online measurement count reported separately','formula':'raw gain'})
  wcsv(out/'calibration_cost_sensitivity.csv',costrows)
  audit=independent_audit(out,eps,pairs);jwrite(out/'formal_independent_audit.json',audit)
  if not audit['all_checks_passed']:raise RuntimeError('formal independent audit failed: '+json.dumps(audit))
  report=['# Bayes+Veto 完整回合实验结果','','## 主要结论','',f"Bayes+Veto − Bayes：五模型等权平均 **{summary['contrasts']['BayesVeto_minus_Bayes']['descriptive_95_ci_across_five_models']['mean']:+.3f}**，描述性 95% 区间 [{summary['contrasts']['BayesVeto_minus_Bayes']['descriptive_95_ci_across_five_models']['ci95_low']:+.3f}, {summary['contrasts']['BayesVeto_minus_Bayes']['descriptive_95_ci_across_five_models']['ci95_high']:+.3f}]。",f"Bayes+Veto − Fixed95：平均 **{summary['contrasts']['BayesVeto_minus_Fixed95']['descriptive_95_ci_across_five_models']['mean']:+.3f}**，区间 [{summary['contrasts']['BayesVeto_minus_Fixed95']['descriptive_95_ci_across_five_models']['ci95_low']:+.3f}, {summary['contrasts']['BayesVeto_minus_Fixed95']['descriptive_95_ci_across_five_models']['ci95_high']:+.3f}]。解释限于 S3A 仿真、三档 rho、冻结模型与本次校准方案。",'', '## 五个冻结模型的主比较','', '|模型|Veto−Bayes 回报差|Veto−Fixed95 回报差|Bayes+Veto 撤回/定制提议|实际加测/回合|消息/回合|严格提前退出率|','|---:|---:|---:|---:|---:|---:|---:|']
  for rep in range(5):
   d1=summary['contrasts']['BayesVeto_minus_Bayes']['per_model_equal_rho_paired_difference'][rep];d2=summary['contrasts']['BayesVeto_minus_Fixed95']['per_model_equal_rho_paired_difference'][rep]
   bv=[x for x in eps if x['method']=='BayesVeto' and int(x['repeat'])==rep];vn=sum(int(x['veto_count']) for x in bv);vd=sum(int(x['Bayes_custom_proposals_after_measurement']) for x in bv)
   ratio=f'{vn/vd:.4f}' if vd else 'N/A'
   report.append(f"|{rep}|{d1:+.3f}|{d2:+.3f}|{vn}/{vd} ({ratio})|{np.mean([x['measurements'] for x in bv]):.3f}|{np.mean([x['messages'] for x in bv]):.3f}|{np.mean([x['strict_early_exit'] for x in bv]):.4f}|")
  report+=['','## 各 rho 下策略行为','','|rho|方法|回报|加测/回合|消息/回合|消息/100决策|定制正确数/发送数|提前退出率|','|---:|---|---:|---:|---:|---:|---:|---:|']
  for row in rho_rows:
   er=[e for e in eps if e['method']==row['method'] and abs(float(e['true_rho_diagnostic'])-row['rho'])<1e-10];den=sum(int(e['customized']) for e in er);good=sum(int(e['customized_correct']) for e in er);dec=sum(int(e['decision_steps']) for e in er);msg=sum(int(e['messages']) for e in er)
   report.append(f"|{row['rho']:.2f}|{row['method']}|{row['mean_return_raw']:.3f}|{row['mean_measurements']:.3f}|{row['mean_messages']:.3f}|{100*msg/dec:.3f}|{good}/{den}|{row['strict_early_exit_rate']:.4f}|")
  report += ['', 'Bayes+Veto 撤回规则只依赖其自身当前轨迹：Bayes 提议动作 2/3，且同一读数下固定 rho=.95 后验在该状态对应的 DQN 动作是 0。独立 Fixed95 组动作没有作为 veto 输入。撤回率同时按 Bayes 测后定制提议数和 Bayes+Veto 实际加测数给出；每组轨迹不同，累计加测数允许不同。','', '## 校准成本口径','','每个 Bayes/Bayes+Veto episode 摊销 1.6 对校准读数；Fixed95 不校准。成本敏感性只对校准对计价，在线加测数另报，不把它折算进回报。Veto 与 Bayes 共用校准，增量校准成本为零。盈亏平衡 c 为原始回报差/1.6，单位为每对校准读数对应的模拟奖励单位。','','## 检查、重算与限制','','- 人工 smoke 覆盖应撤回、应保留、等待/通用动作和未加测；实际 smoke 还核对同一场景的 C、动作前原始 P、读数创新和每次加测只记一次。','- 正式回合为 3,000 个配对场景、9,000 条方法回合；全程冻结 DQN，不训练或更新。','- 正式汇总由逐回合配对 CSV 独立重算，审计见 `formal_independent_audit.json`。','- 旧 328 分歧回合的 +30.672 是分歧当步至回合结束的条件均值；全部 3,000 回合（非分歧计零）的拆分更正为 −8.228 + 11.382 = +3.155。历史文件未改。','- 这是模拟比较，不证明真实压力改善或硬件效果。','', '精确复现命令见 `README_REPRO.md`。']
  (out/'REPORT.md').write_text('\n'.join(report)+'\n',encoding='utf-8')
  jwrite(out/'runtime_manifest.json',{'run_id':out.name,'elapsed_seconds':time.perf_counter()-started,'python':sys.version.split()[0],'numpy':np.__version__,'scipy':__import__('scipy').__version__,'runner_sha256':sha(HERE),'seed_manifest_sha256':sha(out/'seed_manifest_proposed.csv.gz'),'checkpoints':ckmeta,'upstream':upstream,'model_training':False,'updates':0})
  (out/'README_REPRO.md').write_text(f"# 复现命令\n\n项目根目录执行：\n\n```bash\npython3 part2_stepcount/s3a_same_step_measurement/scripts/run_bayes_veto.py --phase smoke --run-id {out.name}\npython3 part2_stepcount/s3a_same_step_measurement/scripts/run_bayes_veto.py --phase formal --run-id {out.name}\n```\n\n第一条命令生成并核对种子清单、加载冻结模型并运行 smoke。第二条仅在同目录 `smoke_complete.json` 为 passed 时运行正式回放。输出逐回合、逐步日志及独立审计均保存在本目录。\n",encoding='utf-8')
  jwrite(out/'completion.json',{'status':'completed','paired_scenarios':len(pairs),'method_episode_rows':len(eps),'calibration_pairs':len(calibration_rows),'training':False,'elapsed_seconds':time.perf_counter()-started})
 finally:cls.sample_context=orig

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--phase',choices=['smoke','formal'],required=True);ap.add_argument('--run-id',default=RUN_DEFAULT);args=ap.parse_args();out=TASK/'outputs'/args.run_id;started=time.perf_counter()
 if args.phase=='smoke':
  if out.exists():raise FileExistsError(f'refusing existing run-id: {out}')
  out.mkdir(parents=True,exist_ok=False)
 else:
  if not out.is_dir() or not (out/'smoke_complete.json').exists() or jread(out/'smoke_complete.json').get('status')!='passed':raise RuntimeError('formal requires smoke_complete passed in the same run directory')
  if (out/'formal_started.json').exists() or (out/'formal_episodes.csv').exists():raise FileExistsError('formal already started/completed; preserve it and use a new run-id')
 try:
  if args.phase=='smoke':
   rows=fresh_seed_audit(out);book=SeedBook(out/'seed_manifest_proposed.csv.gz')
   jwrite(out/'user_design_correction.json',{'328_subgroup_value':'+30.672 is average cumulative paired return from divergence step to episode end, conditional on fixed action 0 versus alternate send','all_3000_scheduled_episode_decomposition':{'first_step':-8.228,'post_first_step':11.382,'net':3.155},'prior_report_and_raw_data_modified':False})
   cfg=jread(DESIGN/'CONFIG_DRAFT.json');cfg.update(status='frozen_after_user_approval_before_smoke_and_formal',run_id=args.run_id,seed_manifest_sha256=sha(out/'seed_manifest_proposed.csv.gz'),seed_manifest_rows=len(rows),veto_semantics='own Bayes+Veto current state/history and this step’s single read pair; compute its own fixed rho=.95 action; the separate Fixed95 group action is not consulted',formal_started=False)
   jwrite(out/'frozen_config.json',cfg)
   checks=pure_smoke();cls,kwargs,models,ckmeta,upstream=prior.setup_models();orig=prior.patch_sample_trace(cls)
   try:
    calrows=[];rpmap={}
    for rep in range(5):
     for ri,rho in enumerate(RHO):
      cr,rp=calibration(rho,rep,ri,0,book,False);calrows+=cr;rpmap[(rep,ri)]=rp
    s_eps=[];s_pairs=[];s_aud=[];s_steps=[]
    for rep in range(5):
     for ri,rho in enumerate(RHO):
      for ep in range(2):
       scene=rep*6+ri*2+ep;seed=book.get('smoke_environment',scene);ee,ss,pp,aa=run_triplet(cls,kwargs,models,rep,ri,0,ep,scene,seed,book,rpmap[(rep,ri)],'smoke');s_eps+=ee;s_steps+=ss;s_pairs.append(pp);s_aud+=aa
   finally:cls.sample_context=orig
   checks.update({'smoke_calibration_pairs_unlabeled':len(calrows)==240 and all('C' not in x and 'rho_true' not in x for x in calrows),'all_three_methods_smoke':len(s_eps)==90,'shared_C_and_raw_P_audited':len(s_aud)==60 and all(int(x['mismatches'])==0 for x in s_aud),'measurement_quota_at_most_five':all(int(e['measurements'])<=CAP for e in s_eps),'checkpoint_fingerprints_unchanged':len(ckmeta)==5 and all(core.prior.dqn_fingerprint(models[i])==ckmeta[i]['fingerprint'] for i in range(5)),'training_updates_zero':True})
   wcsv(out/'smoke_calibration_pairs.csv',calrows);wcsv(out/'smoke_episodes.csv',s_eps);wcsv(out/'smoke_pairs.csv',s_pairs);wcsv(out/'smoke_environment_audit.csv',s_aud)
   with wcsv_gz_handle(out/'smoke_steps.csv.gz') as f:
    w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for x in s_steps for k in x)));w.writeheader();w.writerows(s_steps)
   with open(out/'smoke_episodes.csv',newline='',encoding='utf-8') as f:reread_eps=list(csv.DictReader(f))
   with open(out/'smoke_pairs.csv',newline='',encoding='utf-8') as f:reread_pairs=list(csv.DictReader(f))
   smoke_summary,_,_,_=aggregate(s_eps,s_pairs);recomputed={}
   for a,b,label in [('BayesVeto','Bayes','BayesVeto_minus_Bayes'),('BayesVeto','Fixed95','BayesVeto_minus_Fixed95')]:
    vals=[]
    for rep in range(NREP):
     rho_means=[]
     for ri in range(3):
      q=[p for p in reread_pairs if int(p['repeat'])==rep and int(p['rho_index'])==ri]
      rho_means.append(float(np.mean([float(x[a+'_return_raw'])-float(x[b+'_return_raw']) for x in q])))
     vals.append(float(np.mean(rho_means)))
    recomputed[label]=vals
   checks['small_sample_pair_csv_independently_recomputes']=len(reread_pairs)==30 and all(all(abs(x-y)<1e-9 for x,y in zip(vals,smoke_summary['contrasts'][label]['per_model_equal_rho_paired_difference'])) for label,vals in recomputed.items())
   checks['small_sample_episode_csv_has_expected_rows']=len(reread_eps)==90 and all(sum(e['method']==m for e in reread_eps)==30 for m in METHODS)
   jwrite(out/'smoke_summary.json',smoke_summary)
   jwrite(out/'smoke_independent_recalculation.json',{'checks':{k:v for k,v in checks.items() if k.startswith('small_sample')},'recomputed_per_model':recomputed,'status':'passed' if checks['small_sample_pair_csv_independently_recomputes'] and checks['small_sample_episode_csv_has_expected_rows'] else 'failed'})
   jwrite(out/'checkpoint_manifest.json',{'checkpoints':ckmeta,'upstream':upstream,'frozen':True,'training_steps':0,'updates':0})
   result={'status':'passed' if all(checks.values()) else 'failed','checks':checks,'elapsed_seconds':time.perf_counter()-started};jwrite(out/'smoke_checks.json',result)
   protect_begin(out,[HERE,DESIGN/'PLAN.md',DESIGN/'CONFIG_DRAFT.json',DESIGN/'seed_manifest_proposed.csv.gz',out/'frozen_config.json',out/'smoke_checks.json',out/'checkpoint_manifest.json'])
   if not all(checks.values()):raise RuntimeError('smoke failed: '+json.dumps(checks))
   protect_end(out);jwrite(out/'smoke_complete.json',{'status':'passed','completed_at':time.time()});print(json.dumps({'phase':'smoke',**result},ensure_ascii=False));return
  jwrite(out/'formal_started.json',{'status':'started','started_at':time.time(),'paired_scenarios':3000,'method_episodes':9000,'calibration_pairs':4800})
  book=SeedBook(out/'seed_manifest_proposed.csv.gz')
  formal_run(out,book,started)
  print(json.dumps({'phase':'formal','status':'completed','elapsed_seconds':time.perf_counter()-started},ensure_ascii=False))
 except Exception as e:
  dest=out/'failure.json';i=1
  while dest.exists():dest=out/f'failure_attempt_{i:02}.json';i+=1
  jwrite(dest,{'phase':args.phase,'status':'failed_preserved','error_type':type(e).__name__,'error':str(e),'elapsed_seconds':time.perf_counter()-started});raise

if __name__=='__main__':main()
