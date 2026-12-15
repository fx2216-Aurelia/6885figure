#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Paired full-episode R vs N evaluation using frozen S3A B DQNs; no training."""
from __future__ import annotations
import argparse, csv, gzip, hashlib, json, math, platform, re, subprocess, sys, time
from collections import defaultdict
from pathlib import Path
import numpy as np
from scipy import stats

HERE=Path(__file__).resolve(); TASK=HERE.parents[1]; PART2=TASK.parent; ROOT=PART2.parent
sys.path[:0]=[str(TASK/'scripts'),str(PART2/'s3a_wait_for_reading'/'scripts'),str(PART2/'src'),str(PART2/'s3a_dqn_hs_compare'/'src')]
import run_vr_full_episode as prior
core=prior.core
from s1_stepcount.upstream import import_env_class,verify_upstream

DESIGN=TASK/'outputs/20261213T1640_r_vs_n_design'
SEED_SOURCE=DESIGN/'seed_manifest_proposed.csv'
THRESHOLD_SOURCE=TASK/'outputs/20261213T1015_vr_full_episode/R_thresholds_frozen.json'
NREP=5; EPISODES=200; SMOKE_EPISODES=2; HORIZON=51; READ_CAP=5; TOL=1e-8
GROUPS=('N','R'); R_THRESHOLDS=[.16,.13,.19,.14,.12]

def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def readj(p): return json.loads(Path(p).read_text(encoding='utf-8'))
def writej(p,obj): Path(p).write_text(json.dumps(obj,ensure_ascii=False,indent=2,default=core.r2.json_default)+'\n',encoding='utf-8')
def writecsv(p,rows):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
 if not rows: p.write_text('',encoding='utf-8');return
 with p.open('w',newline='',encoding='utf-8') as f:
  w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for row in rows for k in row)),extrasaction='ignore');w.writeheader();w.writerows(rows)
def writegz(p,rows):
 with gzip.open(p,'wt',newline='',encoding='utf-8') as f:
  if rows:
   w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for row in rows for k in row)),extrasaction='ignore');w.writeheader();w.writerows(rows)
def ci(x):
 a=np.asarray(x,dtype=np.float64);n=len(a);m=float(a.mean()) if n else None
 if n<2:return {'n':n,'mean':m,'ci95_low':None,'ci95_high':None,'df':max(0,n-1)}
 h=float(stats.t.ppf(.975,n-1)*a.std(ddof=1)/math.sqrt(n))
 return {'n':n,'mean':m,'sd':float(a.std(ddof=1)),'ci95_low':m-h,'ci95_high':m+h,'df':n-1}
def seed_rows(): return list(csv.DictReader(SEED_SOURCE.open(newline='',encoding='utf-8')))
def seed_for(rows,split,purpose,rep,ep,t=None):
 for r in rows:
  if r['split']==split and r['purpose']==purpose and int(r['model'])==rep and int(r['episode'])==ep and (t is None or int(r['decision_t'])==t):return int(r['seed'])
 raise KeyError((split,purpose,rep,ep,t))

def audit_seeds(out,rows):
 pat=re.compile(rb'(?<!\d)\d{9,10}(?!\d)');skip={'.git','.venv','venv','__pycache__','.pytest_cache','node_modules','.next','dist','build','s2_env'}
 hist=set();sources=[];unread=[]
 for p in ROOT.rglob('*'):
  if not p.is_file() or TASK in p.parents or out in p.parents or any(x in skip or x.startswith('.venv') for x in p.parts):continue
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
 vals=[int(r['seed']) for r in rows]; overlap=sorted(set(vals)&hist)
 result={'status':'passed' if len(vals)==52520 and len(set(vals))==52520 and not overlap and not unread else 'failed','proposed_count':len(vals),'unique_count':len(set(vals)),'historical_distinct_seed_values':len(hist),'historical_source_files':len(set(sources)),'overlap':overlap,'unreadable_sources':unread,'excluded_current_design_manifest':str(SEED_SOURCE.relative_to(ROOT)),'note':'re-audited after approval against current repository history; no experiment executed before this audit'}
 writej(out/'seed_history_audit_prerun.json',result);writecsv(out/'seed_manifest.csv',rows)
 if result['status']!='passed':raise RuntimeError(f'seed audit failed: {result}')
 return result

def protect_paths():
 base=readj(DESIGN/'protection_start.json')['protected_sha256']
 extras=[str(HERE.relative_to(ROOT)),str(SEED_SOURCE.relative_to(ROOT)),str((DESIGN/'PLAN.md').relative_to(ROOT)),str((DESIGN/'CONFIG_DRAFT.json').relative_to(ROOT)),str((DESIGN/'source_audit.json').relative_to(ROOT)),str((DESIGN/'seed_overlap_audit_proposed.json').relative_to(ROOT)),str(THRESHOLD_SOURCE.relative_to(ROOT))]
 return dict(base),sorted(set(list(base)+extras))
def capture_protection(out):
 base,paths=protect_paths();vals={}
 for rel in paths:
  p=ROOT/rel
  if not p.is_file():raise FileNotFoundError(rel)
  h=sha(p)
  if rel in base and h!=base[rel]:raise RuntimeError(f'protected baseline changed: {rel}')
  vals[rel]=h
 status=subprocess.run(['git','status','--short'],cwd=ROOT,text=True,capture_output=True,check=True).stdout
 staged=subprocess.run(['git','diff','--cached','--binary'],cwd=ROOT,capture_output=True,check=True).stdout
 writej(out/'protection_before.json',{'protected_file_count':len(vals),'protected_sha256':vals,'git_status_short':status,'git_index_sha256':sha(ROOT/'.git/index'),'staged_patch_sha256':hashlib.sha256(staged).hexdigest()})
def verify_protection(out):
 b=readj(out/'protection_before.json');changed=[];missing=[]
 for rel,h in b['protected_sha256'].items():
  p=ROOT/rel
  if not p.is_file():missing.append(rel)
  elif sha(p)!=h:changed.append(rel)
 staged=subprocess.run(['git','diff','--cached','--binary'],cwd=ROOT,capture_output=True,check=True).stdout
 status=subprocess.run(['git','status','--short'],cwd=ROOT,text=True,capture_output=True,check=True).stdout
 res={'protected_file_count':len(b['protected_sha256']),'changed':changed,'missing':missing,'git_index_unchanged':sha(ROOT/'.git/index')==b['git_index_sha256'],'staged_patch_unchanged':hashlib.sha256(staged).hexdigest()==b['staged_patch_sha256'],'git_status_short_after':status}
 writej(out/'protection_after.json',res)
 if changed or missing or not res['git_index_unchanged'] or not res['staged_patch_unchanged']:raise RuntimeError(f'protection check failed: {res}')
 return res

def run_pair(cls,kwargs,model,rep,ep,envseed,readbase,phase):
 all_steps={};all_eps={};old=prior.install_R_adapter()
 try:
  for g in GROUPS:
   th=(R_THRESHOLDS[rep] if g=='R' else 0.0)
   e,steps=prior.run_episode(cls,kwargs,model,rep,ep,envseed,readbase,0,g,th)
   e.update(group=g,phase=phase,threshold=(th if g=='R' else ''))
   all_eps[g]=e;all_steps[g]=steps
 finally:prior.restore_R_adapter(old)
 common=min(len(all_steps[g]) for g in GROUPS);checks=[]
 for t in range(common):
  n,r=(all_steps[g][t] for g in GROUPS)
  checks.append(n['diag_true_C']==r['diag_true_C'] and n['diag_P']==r['diag_P'])
  if not checks[-1]:raise RuntimeError(f'paired C/P mismatch phase={phase} model={rep} ep={ep} t={t}')
 return all_eps,all_steps,{'common_running_steps':common,'C_P_matches':sum(checks),'C_P_mismatches':len(checks)-sum(checks),'all_common_C_P_match':all(checks)}

def summarize(episodes,steps,paired):
 groups={}
 for g in GROUPS:
  es=[e for e in episodes if e['group']==g];ss=[s for s in steps if s['group']==g]
  measurements=sum(int(e['measurements']) for e in es);messages=sum(int(e['messages']) for e in es);decisions=sum(int(e['steps']) for e in es)
  custom=sum(int(e['customized']) for e in es);correct=sum(int(e['customized_correct']) for e in es)
  groups[g]={'episodes':len(es),'mean_return':float(np.mean([e['return_raw'] for e in es])),'mean_measurements':float(np.mean([e['measurements'] for e in es])),'mean_messages':float(np.mean([e['messages'] for e in es])),'messages_per_100_decisions':100*messages/decisions if decisions else None,'mean_steps':float(np.mean([e['steps'] for e in es])),'strict_early_exit_rate':float(np.mean([bool(e['strict_early_exit']) for e in es])),'customized_correct':correct,'customized_total':custom,'customized_match_rate':correct/custom if custom else None,'total_decisions':decisions,'measurement_count_distribution':{str(i):sum(int(e['measurements'])==i for e in es) for i in range(6)}}
  groups[g]['correction_counts']={k:sum(int(s.get(k,0)) for s in ss) for k in ('correction_wrong_custom_to_correct','correction_wrong_custom_to_wait','correction_correct_custom_to_wrong')}
  groups[g]['correction_per_100_actual_measurements']={k:(100*v/measurements if measurements else None) for k,v in groups[g]['correction_counts'].items()}
 diffs=[]
 for rep in range(NREP):
  p=[r for r in paired if int(r['repeat'])==rep]
  diffs.append(float(np.mean([float(x['R_minus_N_return_raw']) for x in p])))
 return {'primary':'R-N paired full-episode raw cumulative simulated reward','contrasts':{'R-N':{'per_model_return_difference':diffs,'return_ci95':ci(diffs),'mean_measurement_difference':groups['R']['mean_measurements']-groups['N']['mean_measurements'],'mean_message_difference':groups['R']['mean_messages']-groups['N']['mean_messages'],'mean_messages_per_100_decisions_difference':groups['R']['messages_per_100_decisions']-groups['N']['messages_per_100_decisions']}},'groups':groups,'models':NREP,'paired_episode_count':len(paired),'episode_rows':len(episodes),'step_rows':len(steps),'training':False,'model_updates':0,'statistical_unit':'5 frozen checkpoints; average paired episodes within each model'}

def episode_rows(epdict,rep,ep,envseed):
 out=[]
 for g,e in epdict.items():
  out.append({'group':g,'repeat':rep,'episode':ep,'env_seed':envseed,**e})
 return out
def make_pairs(epdict,rep,ep,envseed):
 n=epdict['N'];r=epdict['R']
 return {'repeat':rep,'episode':ep,'env_seed':envseed,'N_return_raw':n['return_raw'],'R_return_raw':r['return_raw'],'N_steps':n['steps'],'R_steps':r['steps'],'N_measurements':n['measurements'],'R_measurements':r['measurements'],'N_messages':n['messages'],'R_messages':r['messages'],'N_strict_early_exit':n['strict_early_exit'],'R_strict_early_exit':r['strict_early_exit'],'N_customized_match_rate':n['customized_match_rate'],'R_customized_match_rate':r['customized_match_rate'],'R_minus_N_return_raw':float(r['return_raw'])-float(n['return_raw']),'R_minus_N_measurements':int(r['measurements'])-int(n['measurements']),'R_minus_N_messages':int(r['messages'])-int(n['messages'])}

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--run-id',default='20261213T1800_r_vs_n_formal');args=ap.parse_args()
 out=TASK/'outputs'/args.run_id
 if out.exists():raise FileExistsError(f'refuse to overwrite {out}')
 out.mkdir(parents=True,exist_ok=False);start=time.perf_counter()
 try:
  seeds=seed_rows();audit=audit_seeds(out,seeds);capture_protection(out)
  cfg=readj(DESIGN/'CONFIG_DRAFT.json');cfg.update(status='confirmed_frozen_running',run_id=args.run_id,authorization={'design_only':False,'implementation':True,'smoke':True,'formal':True,'confirmation':'user confirmed R vs N'});writej(out/'frozen_config.json',cfg)
  thresholds=readj(THRESHOLD_SOURCE)['thresholds_by_checkpoint']
  actual=[float(thresholds[str(i)]['R_threshold']) for i in range(NREP)]
  if actual!=R_THRESHOLDS:raise RuntimeError(f'R thresholds differ: {actual}')
  s3=core.readj(core.S3);kwargs=core.condition_kwargs(s3,'P_medium_noise')
  if kwargs.get('sigma')!=.4 or kwargs.get('n_version')!=0:raise RuntimeError('S3A condition mismatch')
  upstream=verify_upstream(s3['upstream'])
  if not all(upstream.get(k) for k in ('commit_matches','worktree_clean','sha256_matches')):raise RuntimeError('upstream integrity check failed')
  cls=import_env_class(s3['upstream']);ckmeta,models=core.prior.checkpoint_manifest()
  if len(models)!=NREP or any(tuple(m['observation_shape'])!=(5,) or m['action_count']!=4 for m in ckmeta):raise RuntimeError('checkpoint dimensions/action count mismatch')
  prior_ckpt=readj(TASK/'outputs/20261213T1315_vcustom_r_v_formal/checkpoint_manifest.json')['checkpoints']
  for i in range(NREP):
   if ckmeta[i]['sha256']!=prior_ckpt[i]['sha256'] or core.dqn_fingerprint(models[i])!=ckmeta[i]['fingerprint']:raise RuntimeError(f'checkpoint mismatch {i}')
  writej(out/'checkpoint_manifest.json',{'source':'part2_stepcount/s3a_p_continuous/outputs/20261212T1905_continuous_p_pilot_retry2/checkpoints','checkpoints':ckmeta,'training':False})
  # Smoke: 5 checkpoints x 2 paired scenes. It writes and re-summarizes the same schema as formal.
  smoke_eps=[];smoke_steps=[];smoke_pairs=[];smoke_pair_checks=[]
  for rep,model in enumerate(models):
   for ep in range(SMOKE_EPISODES):
    envseed=seed_for(seeds,'smoke','smoke_environment',rep,ep);read=2870100000+(rep*SMOKE_EPISODES+ep)*51
    ed,sd,chk=run_pair(cls,kwargs,model,rep,ep,envseed,read,'smoke');smoke_pair_checks.append(chk);smoke_eps.extend(episode_rows(ed,rep,ep,envseed))
    for g in GROUPS:smoke_steps.extend(sd[g])
    smoke_pairs.append(make_pairs(ed,rep,ep,envseed))
  smoke_sum=summarize(smoke_eps,smoke_steps,smoke_pairs)
  # Independent keyed reconciliation before allowing formal work.
  def reconcile(ee,ss):
   acc=defaultdict(float); meas=defaultdict(int)
   for x in ss:
    k=(int(x['repeat']),int(x['episode']),x['group']);acc[k]+=float(x['reward_raw']);meas[k]+=int(bool(x['measurement_taken']))
   return all(abs(acc[(int(e['repeat']),int(e['episode']),e['group'])]-float(e['return_raw']))<TOL and meas[(int(e['repeat']),int(e['episode']),e['group'])]==int(e['measurements']) for e in ee)
  checks={'all_5_models_retained':len({int(x['repeat']) for x in smoke_eps})==5,'smoke_episode_count_20':len(smoke_eps)==20,'paired_keys_10':len(smoke_pairs)==10,'paired_running_C_and_raw_P_match':all(x['all_common_C_P_match'] for x in smoke_pair_checks),'C_P_comparisons':sum(x['C_P_matches'] for x in smoke_pair_checks),'step_to_episode_reward_and_measurement_reconcile':reconcile(smoke_eps,smoke_steps),'N_measurements_always_zero':all(int(x['measurements'])==0 for x in smoke_eps if x['group']=='N'),'R_caps_respected':all(0<=int(x['measurements'])<=READ_CAP for x in smoke_eps if x['group']=='R'),'small_sample_summary_generated':smoke_sum['paired_episode_count']==10}
  if not all(checks.values()):raise RuntimeError(f'smoke failed: {checks}')
  writecsv(out/'smoke_episodes.csv',smoke_eps);writegz(out/'smoke_steps.csv.gz',smoke_steps);writecsv(out/'smoke_pairs.csv',smoke_pairs);writej(out/'smoke_pair_C_P_audit.json',smoke_pair_checks);writej(out/'smoke_summary.json',smoke_sum);writej(out/'smoke_checks.json',{'status':'passed','checks':checks,'training':False})
  writej(out/'smoke_report_preview.json',{'title':'R vs N smoke summary pipeline','primary':smoke_sum['contrasts']['R-N']['return_ci95'],'groups':smoke_sum['groups'],'purpose':'schema and report generation check only; not a performance result'})
  # Formal evaluation begins only after all smoke checks and report path succeed.
  formal_eps=[];formal_steps=[];formal_pairs=[];pair_audits=[]
  for rep,model in enumerate(models):
   for ep in range(EPISODES):
    envseed=seed_for(seeds,'formal','formal_environment',rep,ep);read=2872000000+(rep*EPISODES+ep)*51
    ed,sd,chk=run_pair(cls,kwargs,model,rep,ep,envseed,read,'formal');pair_audits.append({'repeat':rep,'episode':ep,**chk});formal_eps.extend(episode_rows(ed,rep,ep,envseed))
    for g in GROUPS:formal_steps.extend(sd[g])
    formal_pairs.append(make_pairs(ed,rep,ep,envseed))
   if core.dqn_fingerprint(model)!=ckmeta[rep]['fingerprint']:raise RuntimeError(f'checkpoint changed during formal repeat {rep}')
  # C/P alignment audit and aggregates from the persisted records, not in-memory objects.
  writecsv(out/'formal_episodes.csv',formal_eps);writegz(out/'formal_steps.csv.gz',formal_steps);writecsv(out/'paired_episode_comparisons.csv',formal_pairs);writecsv(out/'paired_C_P_audit.csv',pair_audits)
  summary=summarize(formal_eps,formal_steps,formal_pairs);writej(out/'summary.json',summary)
  # Re-read serialized logs and reconcile exactly once using stable (model, episode, group, step) keys.
  stored_eps=list(csv.DictReader((out/'formal_episodes.csv').open(newline='',encoding='utf-8')));rew=defaultdict(float);mcount=defaultdict(int);ckeys={}
  with gzip.open(out/'formal_steps.csv.gz','rt',newline='',encoding='utf-8') as f:
   for s in csv.DictReader(f):
    k=(int(s['repeat']),int(s['episode']),s['group']);rew[k]+=float(s['reward_raw']);mcount[k]+=int(s['measurement_taken'].lower()=='true')
    ckeys.setdefault(k,[]).append((s['diag_true_C'],s['diag_P']))
  rowmatch=all(abs(rew[(int(e['repeat']),int(e['episode']),e['group'])]-float(e['return_raw']))<TOL and mcount[(int(e['repeat']),int(e['episode']),e['group'])]==int(e['measurements']) for e in stored_eps)
  # Recompute paired C/P from persisted step logs over the shared running prefix.
  cpmatch=True;cpn=0
  maps=defaultdict(dict)
  with gzip.open(out/'formal_steps.csv.gz','rt',newline='',encoding='utf-8') as f:
   for s in csv.DictReader(f):maps[(int(s['repeat']),int(s['episode']),s['group'])][int(s['decision_index'])]=(s['diag_true_C'],s['diag_P'])
  for rep in range(NREP):
   for ep in range(EPISODES):
    a=maps[(rep,ep,'N')];b=maps[(rep,ep,'R')]
    for t in range(min(len(a),len(b))):cpn+=1;cpmatch=cpmatch and a[t]==b[t]
  if not rowmatch or not cpmatch:raise RuntimeError('serialized formal audit failed')
  # Model-level paired differences, summaries and human-readable report.
  model_diffs=[];model_rows=[]
  for rep in range(NREP):
   ps=[p for p in formal_pairs if int(p['repeat'])==rep];model_diffs.append(float(np.mean([float(p['R_minus_N_return_raw']) for p in ps])))
   pairdiff=lambda k:float(np.mean([float(p[k]) for p in ps]))
   for g in GROUPS:
    es=[e for e in formal_eps if int(e['repeat'])==rep and e['group']==g];ms=sum(int(e['measurements']) for e in es);msgs=sum(int(e['messages']) for e in es);decs=sum(int(e['steps']) for e in es);custom=sum(int(e['customized']) for e in es);correct=sum(int(e['customized_correct']) for e in es)
    model_rows.append({'repeat':rep,'group':g,'threshold':R_THRESHOLDS[rep] if g=='R' else '', 'mean_return':float(np.mean([float(e['return_raw']) for e in es])),'mean_measurements':float(np.mean([int(e['measurements']) for e in es])),'mean_messages':float(np.mean([int(e['messages']) for e in es])),'messages_per_100_decisions':100*msgs/decs if decs else None,'mean_steps':float(np.mean([int(e['steps']) for e in es])),'strict_early_exit_rate':float(np.mean([str(e['strict_early_exit']).lower()=='true' for e in es])),'customized_correct':correct,'customized_total':custom,'customized_match_rate':correct/custom if custom else None,'correction_wrong_custom_to_correct':sum(int(e['correction_wrong_custom_to_correct']) for e in es),'correction_wrong_custom_to_wait':sum(int(e['correction_wrong_custom_to_wait']) for e in es),'correction_correct_custom_to_wrong':sum(int(e['correction_correct_custom_to_wrong']) for e in es),'actual_measurement_total':ms,'measurement_count_distribution':json.dumps({str(i):sum(int(e['measurements'])==i for e in es) for i in range(6)},sort_keys=True)})
  writecsv(out/'checkpoint_summary.csv',model_rows)
  primary=ci(model_diffs);summary['contrasts']={'R-N':{'per_model_return_difference':model_diffs,'return_ci95':primary,'mean_measurement_difference':summary['groups']['R']['mean_measurements'],'mean_message_difference':summary['groups']['R']['mean_messages'],'mean_messages_per_100_decisions_difference':summary['groups']['R']['messages_per_100_decisions']-summary['groups']['N']['messages_per_100_decisions']}}
  summary['models_within_0_25_measurement_match']=None;writej(out/'summary.json',summary)
  n=summary['groups']['N'];r=summary['groups']['R'];lines=['# S3A 完整回合 R vs. N 正式结果','',f"主比较 R−N：{primary['mean']:.3f} 个模拟步/回合，五个冻结模型层面的描述性95%配对t区间 [{primary['ci95_low']:.3f}, {primary['ci95_high']:.3f}]（df=4）。",f"R 平均加测 {r['mean_measurements']:.3f} 次/回合，N 为0。提醒总量：R {r['mean_messages']:.3f} 条/回合，N {n['mean_messages']:.3f} 条/回合；每100个实际决策步分别为 {r['messages_per_100_decisions']:.3f} 与 {n['messages_per_100_decisions']:.3f}。",'','## 五个模型逐项结果','','|模型|R−N回报差|R加测/回合|N提醒/回合|R提醒/回合|N提醒/100决策|R提醒/100决策|N回合长度|R回合长度|N定制匹配|R定制匹配|','|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
  for rep in range(NREP):
   rr=[p for p in formal_pairs if int(p['repeat'])==rep];nd=[e for e in formal_eps if int(e['repeat'])==rep and e['group']=='N'];rd=[e for e in formal_eps if int(e['repeat'])==rep and e['group']=='R'];Nmsg=sum(int(e['messages']) for e in nd);Rmsg=sum(int(e['messages']) for e in rd);Ndec=sum(int(e['steps']) for e in nd);Rdec=sum(int(e['steps']) for e in rd);Nc=sum(int(e['customized']) for e in nd);Ncc=sum(int(e['customized_correct']) for e in nd);Rc=sum(int(e['customized']) for e in rd);Rcc=sum(int(e['customized_correct']) for e in rd)
   lines.append(f"|{rep}|{np.mean([float(p['R_minus_N_return_raw']) for p in rr]):+.3f}|{np.mean([int(e['measurements']) for e in rd]):.3f}|{Nmsg/EPISODES:.3f}|{Rmsg/EPISODES:.3f}|{100*Nmsg/Ndec:.3f}|{100*Rmsg/Rdec:.3f}|{np.mean([int(e['steps']) for e in nd]):.3f}|{np.mean([int(e['steps']) for e in rd]):.3f}|{Ncc}/{Nc}|{Rcc}/{Rc}|")
  lines+=['','## R 纠错统计','','|类型|次数|实际加测分母|每100次加测|','|---|---:|---:|---:|']
  den=sum(int(e['measurements']) for e in formal_eps if e['group']=='R')
  for key,label in [('correction_wrong_custom_to_correct','错误定制→正确'),('correction_wrong_custom_to_wait','错误定制→等待'),('correction_correct_custom_to_wrong','正确定制→错误')]:
   num=sum(int(e[key]) for e in formal_eps if e['group']=='R');lines.append(f'|{label}|{num}|{den}|{100*num/den:.3f}|')
  lines+=['','## 评估审计','',f"正式共 {len(formal_pairs)} 个配对回合、{len(formal_steps)} 条逐步记录。Smokes 使用5模型×2场景=10对。Smoke 与正式日志共同运行前缀分别核对了 {sum(x['C_P_matches'] for x in smoke_pair_checks)}、{cpn} 个 C/P 点，均一致；逐步奖励和加测数与逐回合表独立对账通过。正式种子审计零重叠，五个 checkpoint 未更新。",'','本结果仅适用于 S3A P_medium_noise 与当前五个冻结 DQN，是模拟比较，不表示真实活动、步数或用户提醒效果。']
  (out/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
  prot=verify_protection(out);elapsed=time.perf_counter()-start
  writej(out/'runtime_manifest.json',{'elapsed_seconds':elapsed,'python':platform.python_version(),'numpy':np.__version__,'torch':core.r2.torch.__version__,'runner_sha256':sha(HERE),'R_threshold_source_sha256':sha(THRESHOLD_SOURCE),'checkpoint_hashes':[x['sha256'] for x in ckmeta],'upstream':upstream,'training_steps':0,'model_updates':0,'formal_episodes_per_model':EPISODES})
  finalchecks={'seed_audit_passed':audit['status']=='passed','smoke_passed':True,'smoke_C_P_passed':all(x['all_common_C_P_match'] for x in smoke_pair_checks),'formal_C_P_passed':cpmatch,'formal_C_P_comparisons':cpn,'formal_episode_rows_2000':len(formal_eps)==NREP*EPISODES*2,'paired_episode_rows_1000':len(formal_pairs)==NREP*EPISODES,'step_reward_and_measurements_reconcile':rowmatch,'all_five_checkpoints_retained':len(models)==5,'thresholds_match_frozen_source':actual==R_THRESHOLDS,'protected_files_unchanged':not prot['changed'] and not prot['missing'] and prot['git_index_unchanged'] and prot['staged_patch_unchanged'],'no_training_or_updates':True}
  writej(out/'final_audit.json',{'status':'passed' if all(v is True for k,v in finalchecks.items() if k!='formal_C_P_comparisons') else 'failed','checks':finalchecks,'primary_R_minus_N':primary,'per_model_R_minus_N':model_diffs})
  writej(out/'completion.json',{'status':'completed','seed_audit':'passed','smoke':'passed','small_summary_report':'passed','formal':'completed','training':False,'model_updates':0})
  print(json.dumps({'run_dir':str(out),'primary_R_minus_N':primary,'per_model_differences':model_diffs,'mean_R_measurements':r['mean_measurements'],'mean_messages_N_R':[n['mean_messages'],r['mean_messages']]},ensure_ascii=False))
 except Exception as e:
  writej(out/'failure.json',{'status':'failed_preserved','error_type':type(e).__name__,'error':str(e),'formal_started':(out/'formal_episodes.csv').exists()})
  try:verify_protection(out)
  except Exception as pe:writej(out/'failure_protection_error.json',{'error':str(pe)})
  raise

if __name__=='__main__':main()
