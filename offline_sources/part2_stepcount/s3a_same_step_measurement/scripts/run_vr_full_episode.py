#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Full-episode paired comparison of frozen score(o) V and action-aware R."""
from __future__ import annotations
import argparse,csv,gzip,hashlib,json,math,platform,re,subprocess,sys,time
from pathlib import Path
import numpy as np
from scipy import stats

HERE=Path(__file__).resolve();TASK=HERE.parents[1];PART2=TASK.parent;ROOT=PART2.parent
sys.path[:0]=[str(PART2/'s3a_wait_for_reading'/'scripts'),str(TASK/'scripts'),str(PART2/'src'),str(PART2/'s3a_dqn_hs_compare'/'src')]
import run_nfuv_full_episode as core
from s1_stepcount.upstream import import_env_class,verify_upstream

DESIGN=TASK/'outputs/20261213T0920_vr_full_episode_design'
PREVIOUS=TASK/'outputs/20261213T0855_nfuv_matched_use_retry2'
SEED_SOURCE=DESIGN/'seed_manifest_proposed.csv'
NREP=5;DEV_EP=100;TEST_EP=200;SIGMA=.4;EPS=1e-6;CAP=5;HORIZON=51;TIE=1e-12;MATCH_TOL=.25
R_COARSE=[round(x*.05,8) for x in range(21)];R_FINE=.01;R_LOCAL=.05
GROUPS=('V','R')

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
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
def ci(values):
 x=np.asarray(values,dtype=np.float64);n=len(x);m=float(x.mean()) if n else None
 if n<2:return {'n':n,'mean':m,'ci95_low':None,'ci95_high':None,'df':max(0,n-1)}
 h=float(stats.t.ppf(.975,n-1)*x.std(ddof=1)/math.sqrt(n))
 return {'n':n,'mean':m,'sd':float(x.std(ddof=1)),'ci95_low':m-h,'ci95_high':m+h,'df':n-1}

def seed_rows():return list(csv.DictReader(SEED_SOURCE.open(newline='',encoding='utf-8')))
def seed_for(rows,split,purpose,rep,episode,t=None):
 for x in rows:
  dt=x.get('decision_t');dt=None if dt in (None,'') else int(dt)
  if x.get('split')==split and x.get('purpose')==purpose and int(x.get('model') or -1)==rep and int(x.get('episode') or -1)==episode and (t is None or dt==t):return int(x['seed'])
 raise KeyError((split,purpose,rep,episode,t))

def audit_seeds(out,rows):
 vals=[int(x['seed']) for x in rows];pat=re.compile(rb'(?<!\d)\d{9,10}(?!\d)')
 skip={'.git','.venv','venv','__pycache__','.pytest_cache','node_modules','.next','dist','build','s2_env'}
 hist=set();sources=[];unread=[]
 for p in ROOT.rglob('*'):
  if not p.is_file() or TASK in p.parents or any(s in skip or s.startswith('.venv') for s in p.parts):continue
  if p.suffix.lower() not in {'.json','.csv','.jsonl','.md','.py','.yaml','.yml','.txt'}:continue
  try:
   if p.stat().st_size>5_000_000:continue
   hits={int(x) for x in pat.findall(p.read_bytes())}
   if hits:hist.update(hits);sources.append(str(p.relative_to(ROOT)))
  except Exception as e:unread.append({'path':str(p.relative_to(ROOT)),'error':type(e).__name__})
 # Count historical task manifests, including older proposals; only the approved
 # current design manifest is a reservation for this run and is excluded.
 for p in TASK.rglob('*seed*.csv'):
  if not p.is_file() or DESIGN in p.parents or out in p.parents:continue
  try:
   with p.open(newline='',encoding='utf-8') as f:
    for row in csv.DictReader(f):
     try:hist.add(int(row['seed']))
     except (KeyError,ValueError):pass
  except Exception as e:unread.append({'path':str(p.relative_to(ROOT)),'error':type(e).__name__})
 overlap=sorted(set(vals)&hist)
 result={'status':'passed' if len(vals)==154604 and len(set(vals))==154604 and not overlap and not unread else 'failed',
  'proposed_count':len(vals),'unique_count':len(set(vals)),'historical_distinct_values':len(hist),'historical_source_files':len(set(sources)),
  'overlap':overlap,'unreadable_sources':unread,'excluded_reservation_only_manifest':str(SEED_SOURCE.relative_to(ROOT)),
  'exclusion_reason':'approved design-stage seed reservation; all earlier task seed manifests and outside-task text/code scans included'}
 writej(out/'seed_history_audit_prerun.json',result)
 if result['status']!='passed':raise RuntimeError(f'seed audit failed: {result}')
 return result

def protection_paths():
 start=readj(DESIGN/'protection_start.json')['protected_sha256']
 extra=[str(HERE.relative_to(ROOT)),str(SEED_SOURCE.relative_to(ROOT)),str((DESIGN/'PLAN.md').relative_to(ROOT)),str((DESIGN/'CONFIG_DRAFT.json').relative_to(ROOT)),str((DESIGN/'source_audit.json').relative_to(ROOT)),str((DESIGN/'seed_overlap_audit_proposed.json').relative_to(ROOT))]
 return dict(start),sorted(set(list(start)+extra))
def capture_protection(out):
 base,paths=protection_paths();protected={}
 for rel in paths:
  p=ROOT/rel
  if not p.is_file():raise FileNotFoundError(rel)
  h=sha(p)
  if rel in base and h!=base[rel]:raise RuntimeError(f'protected source differs from design baseline: {rel}')
  protected[rel]=h
 status=subprocess.run(['git','status','--short'],cwd=ROOT,text=True,capture_output=True,check=True).stdout
 staged=subprocess.run(['git','diff','--cached','--binary'],cwd=ROOT,capture_output=True,check=True).stdout
 writej(out/'protection_before.json',{'protected_file_count':len(protected),'protected_sha256':protected,'git_status_short':status,
  'git_index_sha256':sha(ROOT/'.git/index'),'staged_patch_sha256':hashlib.sha256(staged).hexdigest()})
def verify_protection(out):
 b=readj(out/'protection_before.json');changed=[];missing=[]
 for rel,h in b['protected_sha256'].items():
  p=ROOT/rel
  if not p.is_file():missing.append(rel)
  elif sha(p)!=h:changed.append(rel)
 staged=subprocess.run(['git','diff','--cached','--binary'],cwd=ROOT,capture_output=True,check=True).stdout
 status=subprocess.run(['git','status','--short'],cwd=ROOT,text=True,capture_output=True,check=True).stdout
 result={'protected_file_count':len(b['protected_sha256']),'changed':changed,'missing':missing,
  'git_index_unchanged':sha(ROOT/'.git/index')==b['git_index_sha256'],
  'staged_patch_unchanged':hashlib.sha256(staged).hexdigest()==b['staged_patch_sha256'],'git_status_short_after':status}
 writej(out/'protection_after.json',result)
 if changed or missing or not result['git_index_unchanged'] or not result['staged_patch_unchanged']:raise RuntimeError(f'protection audit failed: {result}')
 return result

# The core logger and environment adapter are reused unchanged. A small scoped
# adapter supplies R's rule, using the raw deterministic DQN action that the core
# just computed before calling policy_measure.
def install_R_adapter():
 original_eval=core.eval_action;original_policy=core.policy_measure;state={'a0':None}
 def eval_capture(model,raw):
  a,obs=original_eval(model,raw);state['a0']=a;return a,obs
 def policy(group,t,p,score,threshold,reads):
  if group!='R':return original_policy(group,t,p,score,threshold,reads)
  return r_measure_decision(state['a0'],t,p,threshold,reads)
 core.eval_action=eval_capture;core.policy_measure=policy
 return original_eval,original_policy
def restore_R_adapter(old):core.eval_action,core.policy_measure=old
def r_measure_decision(a0,t,p,threshold,reads):
 if reads>=CAP or t<1:return False,'not_eligible_or_cap'
 if a0==2:qerr=float(p);label='action2_error_probability_P'
 elif a0==3:qerr=1.0-float(p);label='action3_error_probability_1_minus_P'
 else:return False,('raw_action_wait' if a0==0 else 'raw_action_generic')
 return (qerr>float(threshold)),(f'{label}:{qerr:.12g}>{float(threshold):.12g}' if qerr>float(threshold) else f'{label}:{qerr:.12g}<=threshold')

def run_episode(cls,kwargs,model,rep,episode,envseed,readbase,hypbase,group,threshold):
 ep,steps=core.run_episode(cls,kwargs,model,rep,episode,envseed,readbase,hypbase,group,threshold=threshold)
 for x in steps:
  a=int(x['proposed_action_raw_P']);p=float(x['P_before_measure'])
  qerr=p if a==2 else (1-p if a==3 else None)
  x['R_raw_action_error_probability']=qerr if group=='R' else ''
  x['pre_measurement_raw_action']=a
 return ep,steps

def r_error_probability(action,p):
 return float(p) if int(action)==2 else (1.0-float(p) if int(action)==3 else None)

def crossing_intervals(grid,use_by_threshold,target):
 result=[]
 for a,b in zip(grid[:-1],grid[1:]):
  x=float(use_by_threshold[round(a,8)]);y=float(use_by_threshold[round(b,8)])
  if x!=y and min(x,y)-TIE<=target<=max(x,y)+TIE:result.append((a,b,x,y))
 return result
def r_refinement_grid(coarse,use_by_threshold,target):
 crossings=crossing_intervals(coarse,use_by_threshold,target);values=set(round(x,8) for x in coarse);sources=[]
 if crossings:
  for lo,hi,ul,uh in crossings:
   k=0
   while lo+k*R_FINE<hi-TIE:values.add(round(lo+k*R_FINE,8));k+=1
   values.add(round(hi,8));sources.append({'type':'full_crossing_interval','left':lo,'right':hi,'left_use':ul,'right_use':uh,'target_V_use':target,'step':R_FINE})
 else:
  nearest=min(coarse,key=lambda x:(abs(use_by_threshold[round(x,8)]-target),-x))
  lo=max(0.,nearest-R_LOCAL);hi=min(1.,nearest+R_LOCAL);k=0
  while lo+k*R_FINE<hi-TIE:values.add(round(lo+k*R_FINE,8));k+=1
  values.add(round(hi,8));sources=[{'type':'local_no_crossing','center':nearest,'center_use':use_by_threshold[round(nearest,8)],'target_V_use':target,'left':lo,'right':hi,'step':R_FINE}]
 return sorted(values),sources,crossings
def choose_r(candidates,target):
 # Counts only. Higher threshold wins exact ties to prefer fewer read opportunities.
 return min(candidates,key=lambda x:(abs(float(x['mean_measurements'])-target),-float(x['threshold']),float(x['mean_measurements']),float(x['threshold'])))

def smoke(cls,kwargs,models,ckmeta,seeds,out):
 original=install_R_adapter();model=models[0]
 def smoke_seed(purpose,t=None):
  for x in seeds:
   dt=x.get('decision_t');dt=None if dt in (None,'') else int(dt)
   if x.get('split')=='smoke' and x.get('purpose')==purpose and (t is None or dt==t):return int(x['seed'])
  raise KeyError((purpose,t))
 env=smoke_seed('smoke_environment');read=smoke_seed('smoke_actual_read_noise',0);hyp=smoke_seed('smoke_V_hypothetical_read_stream',0)
 checks=[]
 # Explicit formula and strict-threshold tests at exact equality.
 checks.append({'name':'R_error_probability_action_mapping','passed':r_error_probability(2,.37)==.37 and abs(r_error_probability(3,.37)-.63)<1e-12 and r_error_probability(0,.37) is None and r_error_probability(1,.37) is None})
 # Exercise the patched gate and equality boundary without stepping the environment.
 exact2=r_measure_decision(2,1,.4,.4,0);exact3=r_measure_decision(3,1,.6,.4,0)
 wait=r_measure_decision(0,1,.4,0.,0);generic=r_measure_decision(1,1,.6,0.,0)
 checks.append({'name':'R_strict_greater_than_boundary_and_noncustom_actions','passed':bool(not exact2[0] and not exact3[0] and wait[0] is False and generic[0] is False)})
 v,vs=run_episode(cls,kwargs,model,0,0,env,read,hyp,'V',-1e9)
 v2,vs2=run_episode(cls,kwargs,model,0,0,env,read,hyp,'V',-1e9)
 r,rs=run_episode(cls,kwargs,model,0,0,env,read,hyp,'R',-1.0)
 def row(rows,t):return next(x for x in rows if int(x['decision_index'])==t)
 checks.append({'name':'t0_no_read_t1_eligible_and_caps','passed':not bool(row(vs,0)['measurement_taken']) and not bool(row(rs,0)['measurement_taken']) and bool(row(vs,1)['measurement_eligible']) and bool(row(rs,1)['measurement_eligible']) and v['measurements']<=5 and r['measurements']<=5 and all(sum(bool(x['measurement_taken']) for x in rr if int(x['decision_index'])==t)<=1 for rr in (vs,rs) for t in range(51))})
 replay= v['return_raw']==v2['return_raw'] and len(vs)==len(vs2) and all(vs[i]['rng0_digest_after_step']==vs2[i]['rng0_digest_after_step'] and vs[i]['reward_raw']==vs2[i]['reward_raw'] for i in range(len(vs)))
 checks.append({'name':'same_seed_deterministic_replay','passed':bool(replay)})
 common=min(len(vs),len(rs));aligned=all(vs[t]['diag_true_C']==rs[t]['diag_true_C'] and vs[t]['diag_P']==rs[t]['diag_P'] and vs[t]['rng0_digest_after_step']==rs[t]['rng0_digest_after_step'] for t in range(common))
 shared_y=all(vs[t]['measurement_read_y2']==rs[t]['measurement_read_y2'] for t in range(common) if vs[t]['measurement_taken'] and rs[t]['measurement_taken'])
 checks.append({'name':'paired_environment_prefix_and_shared_actual_read_if_both_measure','passed':bool(aligned and shared_y),'common_steps':common,'shared_y_check':shared_y})
 score_calls=sum(int(float(x.get('hypothetical_draws') or 0)>0) for x in vs)
 checks.append({'name':'V_score_calls_have_32_hypotheticals_and_independent_stream','passed':all(int(x['hypothetical_draws'])==32 for x in vs if float(x.get('hypothetical_draws') or 0)>0) and score_calls>0 and read!=hyp})
 checks.append({'name':'five_frozen_checkpoints_and_fingerprints_unchanged','passed':len(models)==5 and all(tuple(x['observation_shape'])==(5,) and x['action_count']==4 for x in ckmeta) and all(core.dqn_fingerprint(m)==ckmeta[i]['fingerprint'] for i,m in enumerate(models))})
 restore_R_adapter(original)
 result={'status':'passed' if all(x['passed'] for x in checks) else 'failed','checks':checks,'seed_roles':{'environment':env,'actual_read_base':read,'V_hypothetical_base':hyp},'training':False}
 writej(out/'smoke_checks.json',result)
 if result['status']!='passed':raise RuntimeError(f'smoke failed: {result}')
 writegz(out/'smoke_steps.csv.gz',[*vs,*rs]);writecsv(out/'smoke_episodes.csv',[v,r])
 return result

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--run-id',default='20261213T1015_vr_full_episode');args=ap.parse_args()
 out=TASK/'outputs'/args.run_id
 if out.exists():raise FileExistsError(f'refuse to overwrite {out}')
 out.mkdir(parents=True,exist_ok=False);started=time.perf_counter();adapter=None
 try:
  proposed=seed_rows();audit=audit_seeds(out,proposed);writecsv(out/'seed_manifest.csv',proposed);capture_protection(out)
  cfg=readj(DESIGN/'CONFIG_DRAFT.json');cfg['run_id']=args.run_id;cfg['status']='confirmed_frozen_running';cfg['authorization']={'design_only':False,'implementation':True,'smoke':True,'development':True,'formal':True,'user_confirmation':'confirmed V vs R; V thresholds reused; R counts-only matching; seed audit then smoke then freeze then formal'}
  writej(out/'frozen_config.json',cfg);writej(out/'seed_history_audit.json',audit)
  s3=core.readj(core.S3);kwargs=core.condition_kwargs(s3,'P_medium_noise')
  if kwargs.get('sigma')!=SIGMA or kwargs.get('n_version')!=0:raise RuntimeError('P_medium_noise configuration mismatch')
  upstream=verify_upstream(s3['upstream'])
  if not (upstream.get('commit_matches') and upstream.get('worktree_clean') and upstream.get('sha256_matches')):raise RuntimeError(f'upstream mismatch: {upstream}')
  cls=import_env_class(s3['upstream']);ckmeta,models=core.prior.checkpoint_manifest()
  if len(models)!=NREP or any(tuple(x['observation_shape'])!=(5,) or x['action_count']!=4 for x in ckmeta):raise RuntimeError('checkpoint metadata mismatch')
  expected=readj(PREVIOUS/'checkpoint_manifest.json')['checkpoints']
  for i in range(NREP):
   if ckmeta[i]['sha256']!=expected[i]['sha256'] or core.dqn_fingerprint(models[i])!=ckmeta[i]['fingerprint']:raise RuntimeError(f'checkpoint mismatch {i}')
  writej(out/'checkpoint_manifest.json',{'source_run':str(core.B_RUN.relative_to(ROOT)),'checkpoints':ckmeta,'training':False})
  smoke(cls,kwargs,models,ckmeta,proposed,out)
  writej(out/'smoke_complete.json',{'passed':True,'development_starts_after_smoke':True})
  original=install_R_adapter();v_thresholds={str(i):float(readj(PREVIOUS/'thresholds_frozen.json')['thresholds_by_checkpoint'][str(i)]['V_threshold']) for i in range(NREP)}
  dev_v={};v_dev_steps=[];v_dev_episodes=[];dev_r_episodes=[];candidate_summary={};refine_audit=[];frozen={}
  # Establish each checkpoint's V usage target on the same new development episodes.
  for rep,model in enumerate(models):
   for e in range(DEV_EP):
    envseed=seed_for(proposed,'development','environment_episode',rep,e);read=seed_for(proposed,'development','actual_extra_read_noise',rep,e,0);hyp=seed_for(proposed,'development','V_hypothetical_read_stream',rep,e,0)
    ep,rows=run_episode(cls,kwargs,model,rep,e,envseed,read,hyp,'V',v_thresholds[str(rep)]);ep['threshold']=v_thresholds[str(rep)];dev_v.setdefault(rep,[]).append(ep);v_dev_episodes.append(ep);v_dev_steps.extend(rows)
  for rep,model in enumerate(models):
   target=float(np.mean([x['measurements'] for x in dev_v[rep]]));coarse_rows=[];uses={}
   for threshold in R_COARSE:
    ep_rows=[]
    for e in range(DEV_EP):
     envseed=seed_for(proposed,'development','environment_episode',rep,e);read=seed_for(proposed,'development','actual_extra_read_noise',rep,e,0);hyp=seed_for(proposed,'development','V_hypothetical_read_stream',rep,e,0)
     ep,rr=run_episode(cls,kwargs,model,rep,e,envseed,read,hyp,'R',threshold);ep['threshold']=threshold;ep_rows.append(ep)
     dev_r_episodes.append({'repeat':rep,'stage':'coarse','threshold':threshold,'episode':e,'env_seed':envseed,'measurements':ep['measurements'],'return_raw_diagnostic':ep['return_raw']})
    cand={'repeat':rep,'threshold':threshold,'stage':'coarse','mean_measurements':float(np.mean([x['measurements'] for x in ep_rows])),'episodes':DEV_EP}
    coarse_rows.append(cand);uses[round(threshold,8)]=cand['mean_measurements'];candidate_summary[(rep,round(threshold,8))]=cand
   grid=[x['threshold'] for x in coarse_rows];fine,sources,crossings=r_refinement_grid(grid,uses,target)
   refine_audit.append({'repeat':rep,'V_dev_mean_measurements_target':target,'coarse_crossings':[{'left':a,'right':b,'left_use':c,'right_use':d} for a,b,c,d in crossings],'fine_search_sources':sources,'candidate_thresholds':len(fine)})
   for threshold in fine:
    key=(rep,round(threshold,8))
    if key in candidate_summary:continue
    ep_rows=[]
    for e in range(DEV_EP):
     envseed=seed_for(proposed,'development','environment_episode',rep,e);read=seed_for(proposed,'development','actual_extra_read_noise',rep,e,0);hyp=seed_for(proposed,'development','V_hypothetical_read_stream',rep,e,0)
     ep,rr=run_episode(cls,kwargs,model,rep,e,envseed,read,hyp,'R',threshold);ep['threshold']=threshold;ep_rows.append(ep)
     dev_r_episodes.append({'repeat':rep,'stage':'fine','threshold':threshold,'episode':e,'env_seed':envseed,'measurements':ep['measurements'],'return_raw_diagnostic':ep['return_raw']})
    candidate_summary[key]={'repeat':rep,'threshold':threshold,'stage':'fine','mean_measurements':float(np.mean([x['measurements'] for x in ep_rows])),'episodes':DEV_EP}
   candidates=sorted([x for (r,_),x in candidate_summary.items() if r==rep],key=lambda x:x['threshold']);selected=choose_r(candidates,target)
   frozen[str(rep)]={'repeat':rep,'V_threshold':v_thresholds[str(rep)],'V_dev_mean_measurements':target,'R_threshold':selected['threshold'],'R_dev_mean_measurements':selected['mean_measurements'],'development_use_gap_R_minus_V':selected['mean_measurements']-target,'candidate_count':len(candidates),'selection':'min absolute development measurement-use gap; ties higher R threshold, then lower use'}
  restore_R_adapter(original)
  writecsv(out/'development_V_episodes.csv',v_dev_episodes);writegz(out/'development_V_steps.csv.gz',v_dev_steps)
  writecsv(out/'R_threshold_candidate_measurements.csv',list(candidate_summary.values()));writecsv(out/'R_threshold_candidate_episodes.csv',dev_r_episodes);writej(out/'R_refinement_intervals.json',{'rule':'search all adjacent coarse intervals bracketing/hitting the model-specific V measurement-use target; otherwise local refinement','details':refine_audit})
  frozen_obj={'status':'frozen_before_formal_test','thresholds_by_checkpoint':frozen,'selection_input':'development mean actual measurements only; no rewards or outcome metrics used','formal_data_used':False,'candidate_summary_sha256':sha(out/'R_threshold_candidate_measurements.csv'),'candidate_episode_counts_sha256':sha(out/'R_threshold_candidate_episodes.csv')}
  writej(out/'R_thresholds_frozen.json',frozen_obj);freeze_hash=sha(out/'R_thresholds_frozen.json');(out/'R_thresholds_frozen.sha256').write_text(freeze_hash+'  R_thresholds_frozen.json\n')
  # Formal test: thresholds remain frozen, all episodes retained.
  original=install_R_adapter();episodes=[];steps=[];paired=[];permodel=[]
  for rep,model in enumerate(models):
   group_eps={g:[] for g in GROUPS};group_steps={g:[] for g in GROUPS}
   for e in range(TEST_EP):
    envseed=seed_for(proposed,'formal_test','environment_episode',rep,e);read=seed_for(proposed,'formal_test','actual_extra_read_noise',rep,e,0);hyp=seed_for(proposed,'formal_test','V_hypothetical_read_stream',rep,e,0)
    for g in GROUPS:
     threshold=v_thresholds[str(rep)] if g=='V' else float(frozen[str(rep)]['R_threshold'])
     ep,rr=run_episode(cls,kwargs,model,rep,e,envseed,read,hyp,g,threshold);ep['threshold']=threshold;group_eps[g].append(ep);group_steps[g].extend(rr);episodes.append(ep);steps.extend(rr)
    maps={g:{int(x['decision_index']):x for x in group_steps[g] if int(x['episode'])==e} for g in GROUPS};common=min(len(maps[g]) for g in GROUPS)
    for t in range(common):
     if (maps['V'][t]['diag_true_C'],maps['V'][t]['diag_P'])!=(maps['R'][t]['diag_true_C'],maps['R'][t]['diag_P']):raise RuntimeError(f'paired C/P mismatch rep={rep}, episode={e}, t={t}')
     if maps['V'][t]['measurement_taken'] and maps['R'][t]['measurement_taken'] and maps['V'][t]['measurement_read_y2']!=maps['R'][t]['measurement_read_y2']:raise RuntimeError(f'shared actual read mismatch rep={rep}, episode={e}, t={t}')
    v=group_eps['V'][-1];r=group_eps['R'][-1];pr={'repeat':rep,'episode':e,'env_seed':envseed}
    for g,d in [('V',v),('R',r)]:
     for k in ('return_raw','measurements','messages','steps','strict_early_exit','disengaged_at_step_51','customized_match_rate'):pr[f'{g}_{k}']=d[k]
    for k in ('return_raw','measurements','messages','steps'):pr[f'V_minus_R_{k}']=float(v[k])-float(r[k])
    paired.append(pr)
   if core.dqn_fingerprint(model)!=ckmeta[rep]['fingerprint']:raise RuntimeError(f'frozen checkpoint changed during formal repeat {rep}')
   gs={}
   for g in GROUPS:
    rr=group_eps[g];count=sum(int(x['measurements']) for x in rr);custom=sum(int(x['customized']) for x in rr);correct=sum(int(x['customized_correct']) for x in rr)
    corr={k:sum(int(x[k]) for x in rr) for k in ('correction_wrong_custom_to_correct','correction_wrong_custom_to_wait','correction_correct_custom_to_wrong')}
    action_dist={str(a):sum(1 for row in group_steps[g] if bool(row['measurement_taken']) and int(row['pre_measurement_raw_action'])==a) for a in range(4)}
    v_calls=sum(1 for row in group_steps[g] if int(row.get('hypothetical_draws') or 0)==32)
    gs[g]={'mean_return':float(np.mean([x['return_raw'] for x in rr])),'mean_measurements':float(np.mean([x['measurements'] for x in rr])),'mean_messages':float(np.mean([x['messages'] for x in rr])),'mean_steps':float(np.mean([x['steps'] for x in rr])),'strict_early_exit_rate':float(np.mean([x['strict_early_exit'] for x in rr])),'disengaged_at_step_51_rate':float(np.mean([x['disengaged_at_step_51'] for x in rr])),
      'customized_correct':correct,'customized_total':custom,'customized_match_rate':correct/custom if custom else None,'measurement_count_distribution':{str(i):sum(int(x['measurements'])==i for x in rr) for i in range(6)},
      'pre_measurement_raw_action_distribution_at_actual_measurement':action_dist,'q_score_calls':v_calls,'correction_counts':corr,'correction_per_100_actual_measurements':{k:(100*v/count if count else None) for k,v in corr.items()},'actual_measurement_total':count}
   diff=gs['V']['mean_measurements']-gs['R']['mean_measurements'];permodel.append({'repeat':rep,'checkpoint_sha256':ckmeta[rep]['sha256'],'groups':gs,'V_minus_R_return':gs['V']['mean_return']-gs['R']['mean_return'],'V_minus_R_measurements_per_episode':diff,'usage_match_within_0_25':abs(diff)<=MATCH_TOL,'V_threshold':v_thresholds[str(rep)],'R_threshold':frozen[str(rep)]['R_threshold']})
  restore_R_adapter(original)
  if sha(out/'R_thresholds_frozen.json')!=freeze_hash:raise RuntimeError('R threshold freeze file changed after formal start')
  writecsv(out/'formal_episodes.csv',episodes);writegz(out/'formal_steps.csv.gz',steps);writecsv(out/'paired_episode_comparisons.csv',paired)
  contrasts={};model_diffs=[]
  for rep in range(NREP):
   rr=[x for x in paired if int(x['repeat'])==rep];model_diffs.append(float(np.mean([x['V_minus_R_return_raw'] for x in rr])))
  contrasts['V-R']={'per_model_return_difference':model_diffs,'return_ci95':ci(model_diffs),'mean_measurement_difference':float(np.mean([x['groups']['V']['mean_measurements']-x['groups']['R']['mean_measurements'] for x in permodel])),'mean_message_difference':float(np.mean([x['groups']['V']['mean_messages']-x['groups']['R']['mean_messages'] for x in permodel]))}
  summary={'primary':'V-R paired full-episode raw cumulative simulated step reward','contrasts':contrasts,'checkpoint_results':permodel,'usage_match_threshold_per_checkpoint':MATCH_TOL,'models_within_usage_threshold':sum(int(x['usage_match_within_0_25']) for x in permodel),'formal_episode_rows':len(episodes),'formal_step_rows':len(steps),'training':False,'model_updates':0,'statistical_unit':'5 frozen DQN checkpoints; average 200 paired episodes within each checkpoint'}
  writej(out/'summary.json',summary)
  summary_rows=[]
  for x in permodel:
   for g in GROUPS:
    z=x['groups'][g];d={'repeat':x['repeat'],'group':g,'checkpoint_sha256':x['checkpoint_sha256'],'threshold':x['V_threshold'] if g=='V' else x['R_threshold'],'V_minus_R_measurements_per_episode':x['V_minus_R_measurements_per_episode'],'usage_match_within_0_25':x['usage_match_within_0_25']}
    for k in ('mean_return','mean_measurements','mean_messages','mean_steps','strict_early_exit_rate','disengaged_at_step_51_rate','customized_correct','customized_total','customized_match_rate','actual_measurement_total','q_score_calls'):
     d[k]=z[k]
    d['measurement_action_distribution_0_wait']=z['pre_measurement_raw_action_distribution_at_actual_measurement']['0'];d['measurement_action_distribution_1_generic']=z['pre_measurement_raw_action_distribution_at_actual_measurement']['1'];d['measurement_action_distribution_2_custom0']=z['pre_measurement_raw_action_distribution_at_actual_measurement']['2'];d['measurement_action_distribution_3_custom1']=z['pre_measurement_raw_action_distribution_at_actual_measurement']['3']
    for k,v in z['correction_counts'].items():d[k+'_count']=v;d[k+'_per_100_measurements']=z['correction_per_100_actual_measurements'][k]
    for i,n in z['measurement_count_distribution'].items():d['episodes_with_'+i+'_measurements']=n
    summary_rows.append(d)
  writecsv(out/'checkpoint_summary.csv',summary_rows)
  protection=verify_protection(out);elapsed=time.perf_counter()-started
  runtime={'elapsed_seconds':elapsed,'python':platform.python_version(),'numpy':np.__version__,'torch':core.r2.torch.__version__,'runner_sha256':sha(HERE),'core_runner_sha256':sha(core.HERE),'checkpoint_hashes':[x['sha256'] for x in ckmeta],'upstream':upstream,'R_threshold_freeze_sha256':freeze_hash,'training_steps':0,'model_updates':0}
  writej(out/'runtime_manifest.json',runtime)
  ciobj=summary['contrasts']['V-R']['return_ci95'];lines=['# S3A 完整回合 V vs. R 正式结果','',f"主指标 V−R：{ciobj['mean']:.3f}，五个冻结模型层面的描述性95%配对t区间 [{ciobj['ci95_low']:.3f}, {ciobj['ci95_high']:.3f}]（df=4）。",f"逐模型加测量标准达标：{summary['models_within_usage_threshold']}/5；保留全部模型与回合。",'', '## 逐模型结果','','|模型|策略|阈值|累计回报|加测/回合|消息/回合|提前退出率|加测前原动作分布(0/1/2/3)|错定制→正确/100次|错定制→等待/100次|正定制→错/100次|V−R用量差|达标|','|---:|---|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---|']
  for x in permodel:
   for g in GROUPS:
    z=x['groups'][g];dist=z['pre_measurement_raw_action_distribution_at_actual_measurement'];corr=z['correction_per_100_actual_measurements'];gap=x['V_minus_R_measurements_per_episode']
    corr_txt=[]
    for key in ('correction_wrong_custom_to_correct','correction_wrong_custom_to_wait','correction_correct_custom_to_wrong'):
     rate=corr[key];num=z['correction_counts'][key];den=z['actual_measurement_total'];corr_txt.append('N/A' if rate is None else f'{rate:.2f} ({num}/{den})')
    th=x['V_threshold'] if g=='V' else x['R_threshold']
    lines.append(f"|{x['repeat']}|{g}|{th:.4f}|{z['mean_return']:.3f}|{z['mean_measurements']:.3f}|{z['mean_messages']:.3f}|{z['strict_early_exit_rate']:.3f}|{dist['0']}/{dist['1']}/{dist['2']}/{dist['3']}|{corr_txt[0]}|{corr_txt[1]}|{corr_txt[2]}|{gap:+.3f}|{x['usage_match_within_0_25']}|")
  lines+=['','## 配对汇总','','|比较|回报差均值 [95%区间]|加测差/回合|消息差/回合|','|---|---:|---:|---:|',f"|V−R|{ciobj['mean']:.3f} [{ciobj['ci95_low']:.3f}, {ciobj['ci95_high']:.3f}]|{contrasts['V-R']['mean_measurement_difference']:+.3f}|{contrasts['V-R']['mean_message_difference']:+.3f}|",'', '## 阈值、检查与限制','',f"种子 {audit['proposed_count']} 唯一且历史零重叠；smoke通过。R阈值只按开发集实际加测次数匹配V，并在正式测试前冻结。保护文件 {protection['protected_file_count']} 个，变化0；Git index与暂存区未变。运行耗时 {elapsed:.1f} 秒。结果仅适用于本S3A仿真和五个冻结模型。",'', '逐回合见 `formal_episodes.csv`，逐步见 `formal_steps.csv.gz`，阈值候选和开发选择依据见 `R_threshold_candidate_measurements.csv`、`R_threshold_candidate_episodes.csv`，冻结阈值见 `R_thresholds_frozen.json`。','']
  (out/'REPORT.md').write_text('\n'.join(lines),encoding='utf-8')
  checks={'seed_audit_passed':audit['status']=='passed','smoke_passed':readj(out/'smoke_checks.json')['status']=='passed','R_thresholds_frozen_before_formal':frozen_obj['formal_data_used'] is False,'formal_rows_complete':len(episodes)==NREP*TEST_EP*2 and len(paired)==NREP*TEST_EP,'steps_within_horizon':all(0<int(x['steps'])<=HORIZON for x in episodes),'use_match_reported_all_models':len(permodel)==NREP,'protected_unchanged':not protection['changed'] and not protection['missing'] and protection['git_index_unchanged'] and protection['staged_patch_unchanged'],'no_training_or_updates':True}
  writej(out/'final_audit.json',{'status':'passed' if all(checks.values()) else 'failed','checks':checks,'primary':ciobj,'per_model_use_gap':[x['V_minus_R_measurements_per_episode'] for x in permodel],'models_within_0_25':summary['models_within_usage_threshold']})
  writej(out/'completion.json',{'status':'completed','design':'V vs R','seed_audit':'passed','smoke':'passed','R_thresholds_frozen_before_formal':True,'formal':'completed','training':False})
  print(json.dumps({'run_dir':str(out),'primary_V_minus_R':ciobj,'models_within_0_25':summary['models_within_usage_threshold'],'use_gap_by_model':[x['V_minus_R_measurements_per_episode'] for x in permodel],'elapsed_seconds':elapsed},ensure_ascii=False))
 except Exception as e:
  try:restore_R_adapter(adapter) if adapter is not None else None
  except Exception:pass
  writej(out/'failure.json',{'status':'failed_preserved','error_type':type(e).__name__,'error':str(e),'formal_started':(out/'formal_episodes.csv').exists()})
  try:verify_protection(out)
  except Exception as pe:writej(out/'failure_protection_error.json',{'error':str(pe)})
  raise
if __name__=='__main__':main()
