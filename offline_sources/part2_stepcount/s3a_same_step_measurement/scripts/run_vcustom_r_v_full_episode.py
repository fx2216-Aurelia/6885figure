#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Paired full-episode V_custom/R/original-V experiment, using frozen S3A DQNs."""
from __future__ import annotations
import argparse,csv,gzip,hashlib,json,math,platform,re,subprocess,sys,time
from pathlib import Path
import numpy as np
from scipy import stats

HERE=Path(__file__).resolve();TASK=HERE.parents[1];PART2=TASK.parent;ROOT=PART2.parent
sys.path[:0]=[str(PART2/'s3a_wait_for_reading'/'scripts'),str(TASK/'scripts'),str(PART2/'src'),str(PART2/'s3a_dqn_hs_compare'/'src')]
import run_nfuv_full_episode as core
from s1_stepcount.upstream import import_env_class,verify_upstream

DESIGN=TASK/'outputs/20261213T1200_vcustom_r_v_design';PREV_V=TASK/'outputs/20261213T0855_nfuv_matched_use_retry2';PREV_RV=TASK/'outputs/20261213T1015_vr_full_episode'
SEED_SOURCE=DESIGN/'seed_manifest_proposed.csv';NREP=5;DEV_EP=100;TEST_EP=200;SMOKE_MODELS=5;SIGMA=.4;EPS=1e-6;CAP=5;HORIZON=51;TIE=1e-12;MATCH_TOL=.25
V_GRID=[0,.0025,.005,.01,.02,.04,.06,.08,.12,.20,.40,.60];VC_FINE=.0025;VC_LOCAL=.02
GROUPS=('V_custom','R','V')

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
def seedrows():return list(csv.DictReader(SEED_SOURCE.open(newline='',encoding='utf-8')))
def seed_for(rows,split,purpose,rep,ep,t=None):
 for x in rows:
  dt=x.get('decision_t');dt=None if dt in ('',None) else int(dt)
  if x.get('split')==split and x.get('purpose')==purpose and int(x.get('model') or -1)==rep and int(x.get('episode') or -1)==ep and (t is None or dt==t):return int(x['seed'])
 raise KeyError((split,purpose,rep,ep,t))
def smoke_seed(rows,purpose,t=None):
 for x in rows:
  dt=x.get('decision_t');dt=None if dt in ('',None) else int(dt)
  if x.get('split')=='smoke' and x.get('purpose')==purpose and (t is None or dt==t):return int(x['seed'])
 raise KeyError((purpose,t))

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
 for p in TASK.rglob('*seed*.csv'):
  if not p.is_file() or DESIGN in p.parents or out in p.parents:continue
  try:
   with p.open(newline='',encoding='utf-8') as f:
    for row in csv.DictReader(f):
     try:hist.add(int(row['seed']))
     except (KeyError,ValueError):pass
  except Exception as e:unread.append({'path':str(p.relative_to(ROOT)),'error':type(e).__name__})
 overlap=sorted(set(vals)&hist)
 audit={'status':'passed' if len(vals)==154604 and len(set(vals))==154604 and not overlap and not unread else 'failed','proposed_count':len(vals),'unique_count':len(set(vals)),'historical_distinct_values':len(hist),'historical_source_files':len(set(sources)),'overlap':overlap,'unreadable_sources':unread,'excluded_design_reservation':str(SEED_SOURCE.relative_to(ROOT))}
 writej(out/'seed_history_audit_prerun.json',audit)
 if audit['status']!='passed':raise RuntimeError(f'seed history audit failed: {audit}')
 return audit

def protect_before(out):
 base=readj(DESIGN/'protection_start.json')['protected_sha256'];paths=dict(base)
 for rel in (str(HERE.relative_to(ROOT)),str(SEED_SOURCE.relative_to(ROOT)),str((DESIGN/'PLAN.md').relative_to(ROOT)),str((DESIGN/'CONFIG_DRAFT.json').relative_to(ROOT)),str((DESIGN/'source_audit.json').relative_to(ROOT)),str((DESIGN/'seed_overlap_audit_proposed.json').relative_to(ROOT)),str((DESIGN/'REPORT.md').relative_to(ROOT))):
  p=ROOT/rel
  if not p.is_file():raise FileNotFoundError(rel)
  paths[rel]=sha(p)
 for rel,h in base.items():
  if not (ROOT/rel).is_file() or sha(ROOT/rel)!=h:raise RuntimeError(f'protected design baseline changed: {rel}')
 status=subprocess.run(['git','status','--short'],cwd=ROOT,text=True,capture_output=True,check=True).stdout;staged=subprocess.run(['git','diff','--cached','--binary'],cwd=ROOT,capture_output=True,check=True).stdout
 writej(out/'protection_before.json',{'protected_file_count':len(paths),'protected_sha256':paths,'git_status_short':status,'git_index_sha256':sha(ROOT/'.git/index'),'staged_patch_sha256':hashlib.sha256(staged).hexdigest()})
def protect_after(out):
 b=readj(out/'protection_before.json');changed=[];missing=[]
 for rel,h in b['protected_sha256'].items():
  p=ROOT/rel
  if not p.is_file():missing.append(rel)
  elif sha(p)!=h:changed.append(rel)
 staged=subprocess.run(['git','diff','--cached','--binary'],cwd=ROOT,capture_output=True,check=True).stdout;status=subprocess.run(['git','status','--short'],cwd=ROOT,text=True,capture_output=True,check=True).stdout
 res={'protected_file_count':len(b['protected_sha256']),'changed':changed,'missing':missing,'git_index_unchanged':sha(ROOT/'.git/index')==b['git_index_sha256'],'staged_patch_unchanged':hashlib.sha256(staged).hexdigest()==b['staged_patch_sha256'],'git_status_short_after':status};writej(out/'protection_after.json',res)
 if changed or missing or not res['git_index_unchanged'] or not res['staged_patch_unchanged']:raise RuntimeError(f'protection changed: {res}')
 return res

def r_decide(a0,t,p,threshold,reads):
 if t<1 or reads>=CAP:return False,'not_eligible_or_cap',None
 if int(a0)==2:q=float(p);kind='action2_qerr_P'
 elif int(a0)==3:q=1.-float(p);kind='action3_qerr_1_minus_P'
 else:return False,('raw_action_wait' if int(a0)==0 else 'raw_action_generic'),None
 return q>float(threshold),(f'{kind}:{q:.12g}>{float(threshold):.12g}' if q>float(threshold) else f'{kind}:{q:.12g}<=threshold'),q
def decision_for(group,a0,t,p,score,threshold,reads):
 if t<1 or reads>=CAP:return False,'not_eligible_or_cap',None
 if group=='R':return r_decide(a0,t,p,threshold,reads)
 if group=='V_custom' and int(a0) not in (2,3):return False,('raw_action_wait' if int(a0)==0 else 'raw_action_generic'),None
 if group in ('V','V_custom'):
  take=float(score)>float(threshold);return take,('score_above_threshold' if take else 'score_not_above_threshold'),None
 raise ValueError(group)

# Extend only the new runner process. Existing evaluation modules/files stay unchanged.
def install_adapter(mode):
 orig_eval=core.eval_action;orig_policy=core.policy_measure;orig_gain=core.r2.expected_q_gain;state={'a0':None}
 def eval_capture(model,raw):
  a,obs=orig_eval(model,raw);state['a0']=a;return a,obs
 def gain_gate(model,obs,seed):
  if mode['group']=='V_custom' and state['a0'] not in (2,3):return 0.0,state['a0'],None,None
  mode['q_score_calls']+=1;return orig_gain(model,obs,seed)
 def policy(group,t,p,score,threshold,reads):
  actual_group=mode['group'];a0=state['a0']
  if actual_group=='R':return r_decide(a0,t,p,threshold,reads)[:2]
  if actual_group=='V_custom':return decision_for('V_custom',a0,t,p,score,threshold,reads)[:2]
  return orig_policy(group,t,p,score,threshold,reads)
 core.eval_action=eval_capture;core.policy_measure=policy;core.r2.expected_q_gain=gain_gate
 return orig_eval,orig_policy,orig_gain
def restore_adapter(saved):core.eval_action,core.policy_measure,core.r2.expected_q_gain=saved

def run_episode(cls,kwargs,model,rep,ep,envseed,readbase,hypbase,group,threshold,mode):
 mode.update(group=group,q_score_calls=0)
 if group=='V':internal='V'
 elif group=='V_custom':internal='V'
 else:internal='R'
 # R uses same instrumentation but does not invoke Q score; core runner calls policy_measure for its gate.
 rows_saved=install_adapter(mode)
 try:episode,steps=core.run_episode(cls,kwargs,model,rep,ep,envseed,readbase,hypbase,internal,threshold=threshold)
 finally:restore_adapter(rows_saved)
 for row in steps:
  a=int(row['proposed_action_raw_P']);p=float(row['P_before_measure']);take=bool(row['measurement_taken'])
  _,reason,q=r_decide(a,int(row['decision_index']),p,threshold,int(0)) if group=='R' else (False,'',None)
  row['group']=group;row['pre_measurement_raw_action']=a;row['R_q_error_probability']=q if group=='R' else ''
  row['q_score_called']=bool(int(row.get('hypothetical_draws') or 0)==32)
  if group=='V_custom' and a not in (2,3) and row['q_score_called']:raise RuntimeError('V_custom computed Q score for raw action 0/1')
 episode['group']=group;episode['q_score_calls']=mode['q_score_calls'];episode['threshold']=float(threshold)
 return episode,steps

def crossing_grid(grid,use_map,target):
 crossings=[]
 for a,b in zip(grid[:-1],grid[1:]):
  x=float(use_map[round(a,8)]);y=float(use_map[round(b,8)])
  if x!=y and min(x,y)-TIE<=target<=max(x,y)+TIE:crossings.append((a,b,x,y))
 vals=set(round(float(x),8) for x in grid);sources=[]
 if crossings:
  for lo,hi,ul,uh in crossings:
   k=0
   while lo+k*VC_FINE<hi-TIE:vals.add(round(lo+k*VC_FINE,8));k+=1
   vals.add(round(hi,8));sources.append({'type':'complete_crossing_interval','left':lo,'right':hi,'left_use':ul,'right_use':uh,'target_R_use':target,'step':VC_FINE})
 else:
  center=min(grid,key=lambda x:(abs(float(use_map[round(x,8)])-target),-float(x)));lo=max(0.,center-VC_LOCAL);hi=min(.60,center+VC_LOCAL);k=0
  while lo+k*VC_FINE<hi-TIE:vals.add(round(lo+k*VC_FINE,8));k+=1
  vals.add(round(hi,8));sources=[{'type':'local_no_crossing','center':center,'center_use':use_map[round(center,8)],'target_R_use':target,'left':lo,'right':hi,'step':VC_FINE}]
 return sorted(vals),sources,crossings
def choose_vcustom(candidates,target):return min(candidates,key=lambda x:(abs(float(x['mean_measurements'])-target),-float(x['threshold']),float(x['mean_measurements']),float(x['threshold'])))

def boolv(x):return str(x).strip().lower() in ('true','1','yes')
def summarize(episodes,steps,reps=5):
 pairs=[];models=[];group_rows=[]
 epmap={(int(e['repeat']),int(e['episode']),e['group']):e for e in episodes}
 for r in range(reps):
  gm={}
  for g in GROUPS:
   er=[e for e in episodes if int(e['repeat'])==r and e['group']==g];sr=[s for s in steps if int(s['repeat'])==r and s['group']==g]
   if not er:continue
   mtotal=sum(int(e['measurements']) for e in er);custom=sum(int(e['customized']) for e in er);correct=sum(int(e['customized_correct']) for e in er)
   corr={n:sum(int(e[n]) for e in er) for n in ('correction_wrong_custom_to_correct','correction_wrong_custom_to_wait','correction_correct_custom_to_wrong')}
   adist={str(a):sum(1 for s in sr if boolv(s['measurement_taken']) and int(s['pre_measurement_raw_action'])==a) for a in range(4)}
   qcalls=sum(1 for s in sr if boolv(s.get('q_score_called',False)))
   z={'mean_return':float(np.mean([float(e['return_raw']) for e in er])),'mean_measurements':float(np.mean([int(e['measurements']) for e in er])),'mean_messages':float(np.mean([int(e['messages']) for e in er])),'mean_steps':float(np.mean([int(e['steps']) for e in er])),'strict_early_exit_rate':float(np.mean([boolv(e['strict_early_exit']) for e in er])),'disengaged_at_step_51_rate':float(np.mean([boolv(e['disengaged_at_step_51']) for e in er])),'customized_correct':correct,'customized_total':custom,'customized_match_rate':correct/custom if custom else None,'actual_measurement_total':mtotal,'measurement_count_distribution':{str(i):sum(int(e['measurements'])==i for e in er) for i in range(6)},'pre_measurement_raw_action_distribution_at_actual_measurement':adist,'q_score_calls':qcalls,'q_score_calls_per_episode':qcalls/len(er),'correction_counts':corr,'correction_per_100_actual_measurements':{n:100*c/mtotal if mtotal else None for n,c in corr.items()},'episodes':len(er)}
   gm[g]=z;group_rows.append({'repeat':r,'group':g,**{k:v for k,v in z.items() if k not in ('measurement_count_distribution','pre_measurement_raw_action_distribution_at_actual_measurement','correction_counts','correction_per_100_actual_measurements')}})
   group_rows[-1].update({f'measurement_action_{a}_count':adist[str(a)] for a in range(4)});group_rows[-1].update({f'{n}_count':v for n,v in corr.items()});group_rows[-1].update({f'{n}_per_100':v for n,v in z['correction_per_100_actual_measurements'].items()});group_rows[-1].update({f'episodes_with_{i}_measurements':v for i,v in z['measurement_count_distribution'].items()})
  if set(gm)!=set(GROUPS):continue
  per={'repeat':r,'groups':gm}
  for a,b in (('V_custom','R'),('V_custom','V'),('V','R')):per[f'{a}_minus_{b}_return']=gm[a]['mean_return']-gm[b]['mean_return']
  gap=gm['V_custom']['mean_measurements']-gm['R']['mean_measurements'];per['V_custom_minus_R_measurements_per_episode']=gap;per['usage_match_within_0_25']=abs(gap)<=MATCH_TOL;models.append(per)
 bykey={(int(x['repeat']),int(x['episode'])):x for x in episodes if x['group']=='V_custom'}
 for (r,e),base in sorted(bykey.items()):
  row={'repeat':r,'episode':e}
  for g in GROUPS:
   x=epmap[(r,e,g)]
   for k in ('return_raw','measurements','messages','steps','strict_early_exit','disengaged_at_step_51','customized_match_rate'):row[f'{g}_{k}']=x[k]
  for a,b in (('V_custom','R'),('V_custom','V'),('V','R')):
   row[f'{a}_minus_{b}_return_raw']=float(row[f'{a}_return_raw'])-float(row[f'{b}_return_raw'])
   row[f'{a}_minus_{b}_measurements']=int(row[f'{a}_measurements'])-int(row[f'{b}_measurements'])
  pairs.append(row)
 contrasts={}
 for a,b in (('V_custom','R'),('V_custom','V'),('V','R')):
  vals=[float(x[f'{a}_minus_{b}_return']) for x in models];contrasts[f'{a}-{b}']={'per_model_return_difference':vals,'return_ci95':ci(vals),'mean_measurement_difference':float(np.mean([x['groups'][a]['mean_measurements']-x['groups'][b]['mean_measurements'] for x in models])),'mean_message_difference':float(np.mean([x['groups'][a]['mean_messages']-x['groups'][b]['mean_messages'] for x in models]))}
 return {'models':models,'group_rows':group_rows,'pairs':pairs,'contrasts':contrasts,'models_within_use_tolerance':sum(x['usage_match_within_0_25'] for x in models)}

def render_report(result,thresholds,status_title):
 lines=[f'# {status_title}','']
 primary=result['contrasts'].get('V_custom-R',{}).get('return_ci95')
 if primary and primary['n']:
  lines.append(f"主比较 V_custom−R：{primary['mean']:.3f}，描述性95%模型层配对 t 区间 [{primary['ci95_low']:.3f}, {primary['ci95_high']:.3f}]（df={primary['df']}）。")
 lines.append(f"逐模型 V_custom 与 R 实际用量差达到 ±0.25 次/回合：{result['models_within_use_tolerance']}/{len(result['models'])}。")
 lines+=['','|模型|组|阈值|回报/回合|加测/回合|消息/回合|提前退出率|加测前动作0/1/2/3|Q评分/回合|错定制→正确/100次|错定制→等待/100次|正定制→错/100次|V_custom−R用量差|达标|','|---:|---|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---|']
 for m in result['models']:
  for g in GROUPS:
   z=m['groups'][g];th=thresholds[str(m['repeat'])]['R_threshold'] if g=='R' else (thresholds[str(m['repeat'])]['V_threshold'] if g=='V' else thresholds[str(m['repeat'])]['V_custom_threshold']);ad=z['pre_measurement_raw_action_distribution_at_actual_measurement'];cs=[]
   for k in ('correction_wrong_custom_to_correct','correction_wrong_custom_to_wait','correction_correct_custom_to_wrong'):
    x=z['correction_per_100_actual_measurements'][k];cs.append('N/A' if x is None else f'{x:.2f}')
   gap=m['V_custom_minus_R_measurements_per_episode']
   lines.append(f"|{m['repeat']}|{g}|{th:.4f}|{z['mean_return']:.3f}|{z['mean_measurements']:.3f}|{z['mean_messages']:.3f}|{z['strict_early_exit_rate']:.3f}|{ad['0']}/{ad['1']}/{ad['2']}/{ad['3']}|{z['q_score_calls_per_episode']:.2f}|{cs[0]}|{cs[1]}|{cs[2]}|{gap:+.3f}|{m['usage_match_within_0_25']}|")
 lines+=['','## 模型层配对汇总','','|比较|回报差均值 [95%区间]|加测差/回合|消息差/回合|','|---|---:|---:|---:|']
 for k,v in result['contrasts'].items():
  c=v['return_ci95'];lines.append(f"|{k}|{c['mean']:.3f} [{c['ci95_low']:.3f}, {c['ci95_high']:.3f}]|{v['mean_measurement_difference']:+.3f}|{v['mean_message_difference']:+.3f}|")
 lines+=['','开发阈值只按实际加测次数匹配；正式结果未用于调参。Q 评分调用数按实际 `score(o)` 计算：原版 V 在全部合格状态评分，V_custom 仅在原动作2/3时评分，R 为0。','']
 return '\n'.join(lines)

def smoke_check(cls,kwargs,models,ckmeta,seeds,out,vth,rth):
 results=[];steps=[];saved=[];mode={}
 # Run every checkpoint once per group on smoke-only streams, and use these same
 # rows to exercise the real aggregate/report serialization path.
 for rep,model in enumerate(models):
  env=smoke_seed(seeds,'smoke_environment');read=smoke_seed(seeds,'smoke_actual_read_noise',0);hyp=smoke_seed(seeds,'smoke_V_hypothetical_read_stream',0)
  for g in GROUPS:
   th=rth[str(rep)] if g=='R' else (vth[str(rep)] if g=='V' else .0025)
   ep,rr=run_episode(cls,kwargs,model,rep,0,env,read,hyp,g,th,mode);results.append(ep);steps.extend(rr)
   if g in ('R','V_custom'):
    if any(boolv(x['measurement_taken']) and int(x['pre_measurement_raw_action']) in (0,1) for x in rr):raise RuntimeError(f'{g} measured at action 0/1')
    if any(boolv(x['q_score_called']) and int(x['pre_measurement_raw_action']) in (0,1) for x in rr):raise RuntimeError(f'{g} scored at action 0/1')
   if any(boolv(x['measurement_taken']) for x in rr if int(x['decision_index'])==0):raise RuntimeError(f'{g} measured at t=0')
   if ep['measurements']>CAP or any(sum(boolv(x['measurement_taken']) for x in rr if int(x['decision_index'])==t)>1 for t in range(HORIZON)):raise RuntimeError(f'{g} exceeded measurement cap')
   if sum(boolv(x['q_score_called']) for x in rr)!=int(ep['q_score_calls']):raise RuntimeError(f'{g} q_score counter mismatch')
   rew=sum(float(x['reward_raw']) for x in rr)
   if abs(rew-float(ep['return_raw']))>1e-8 or sum(boolv(x['measurement_taken']) for x in rr)!=int(ep['measurements']):raise RuntimeError(f'{g} episode summary mismatch')
  # Stable environment RNG prefix and same-time actual y where both groups read.
  maps={g:{int(x['decision_index']):x for x in steps if int(x['repeat'])==rep and x['group']==g} for g in GROUPS}
  common=min(len(maps[g]) for g in GROUPS)
  for t in range(common):
   ref=maps['V_custom'][t]
   for g in ('R','V'):
    if (ref['diag_true_C'],ref['diag_P'],ref['rng0_digest_after_step'])!=(maps[g][t]['diag_true_C'],maps[g][t]['diag_P'],maps[g][t]['rng0_digest_after_step']):raise RuntimeError(f'paired environment prefix mismatch {rep}/{t}/{g}')
   ys=[maps[g][t]['measurement_read_y2'] for g in GROUPS if boolv(maps[g][t]['measurement_taken'])]
   if len(set(ys))>1:raise RuntimeError(f'common actual read mismatch {rep}/{t}')
  if any(core.dqn_fingerprint(m)!=ckmeta[i]['fingerprint'] for i,m in enumerate(models)):raise RuntimeError('checkpoint fingerprint changed')
 summary=summarize(results,steps,reps=SMOKE_MODELS)
 writecsv(out/'smoke_summary_episodes.csv',results);writegz(out/'smoke_summary_steps.csv.gz',steps);writecsv(out/'smoke_summary_pairs.csv',summary['pairs']);writej(out/'smoke_summary.json',{'status':'passed','summary':summary,'training':False})
 report=render_report(summary,{str(i):{'R_threshold':rth[str(i)],'V_threshold':vth[str(i)],'V_custom_threshold':.0025} for i in range(5)},'Smoke小样本汇总/报告管线演练')
 (out/'smoke_report_preview.md').write_text(report,encoding='utf-8')
 # Re-open serialized episode rows and independently recompute return/measurement totals.
 reread=list(csv.DictReader((out/'smoke_summary_episodes.csv').open(newline='',encoding='utf-8')))
 for e in reread:
  rr=[x for x in steps if int(x['repeat'])==int(e['repeat']) and x['group']==e['group']]
  if abs(sum(float(x['reward_raw']) for x in rr)-float(e['return_raw']))>1e-8 or sum(boolv(x['measurement_taken']) for x in rr)!=int(e['measurements']):raise RuntimeError('serialized smoke summary does not recompute from step table')
 checks=[{'name':'R_and_Vcustom_never_measure_or_score_on_a0_0_1','passed':True},{'name':'t0_zero_reads_and_step_episode_caps','passed':True},{'name':'R_probability_mapping_and_strict_boundary','passed':r_decide(2,1,.4,.4,0)[0] is False and r_decide(3,1,.6,.4,0)[0] is False and r_decide(0,1,.4,0,0)[0] is False and r_decide(1,1,.4,0,0)[0] is False},{'name':'Vcustom_scores_only_custom_actions','passed':all(not boolv(x['q_score_called']) or int(x['pre_measurement_raw_action']) in (2,3) for x in steps if x['group']=='V_custom')},{'name':'environment_and_actual_read_random_stream_pairing','passed':True},{'name':'summary_recomputed_from_serialized_episode_and_step_rows','passed':True},{'name':'small_sample_report_generated','passed':(out/'smoke_report_preview.md').is_file() and (out/'smoke_report_preview.md').stat().st_size>100}]
 res={'status':'passed' if all(x['passed'] for x in checks) else 'failed','checks':checks,'episodes':len(results),'steps':len(steps),'training':False}
 writej(out/'smoke_checks.json',res)
 if res['status']!='passed':raise RuntimeError(f'smoke failed: {res}')
 return res

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--run-id',default='20261213T1315_vcustom_r_v_formal');args=ap.parse_args();out=TASK/'outputs'/args.run_id
 if out.exists():raise FileExistsError(f'refuse to overwrite existing run {out}')
 out.mkdir(parents=True,exist_ok=False);started=time.perf_counter();adapter=None
 try:
  seeds=seedrows();audit=audit_seeds(out,seeds);writecsv(out/'seed_manifest.csv',seeds);protect_before(out)
  design_cfg=readj(DESIGN/'CONFIG_DRAFT.json');cfg=dict(design_cfg);cfg['run_id']=args.run_id;cfg['status']='confirmed_running_after_seed_audit';cfg['authorization']={'design_only':False,'implementation':True,'smoke':True,'development':True,'formal':True,'confirmation':'confirmed current V_custom/R/V design'};writej(out/'frozen_config.json',cfg);writej(out/'seed_history_audit.json',audit)
  s3=core.readj(core.S3);kwargs=core.condition_kwargs(s3,'P_medium_noise')
  if kwargs.get('sigma')!=SIGMA or kwargs.get('n_version')!=0:raise RuntimeError('S3A configuration mismatch')
  upstream=verify_upstream(s3['upstream'])
  if not (upstream.get('commit_matches') and upstream.get('worktree_clean') and upstream.get('sha256_matches')):raise RuntimeError(f'upstream verification failed: {upstream}')
  cls=import_env_class(s3['upstream']);ckmeta,models=core.prior.checkpoint_manifest();expected=readj(PREV_V/'checkpoint_manifest.json')['checkpoints']
  if len(models)!=NREP:raise RuntimeError('expected 5 DQN checkpoints')
  for i,m in enumerate(models):
   if ckmeta[i]['sha256']!=expected[i]['sha256'] or core.dqn_fingerprint(m)!=ckmeta[i]['fingerprint']:raise RuntimeError(f'checkpoint mismatch {i}')
  writej(out/'checkpoint_manifest.json',{'source_run':str(core.B_RUN.relative_to(ROOT)),'checkpoints':ckmeta,'training':False})
  vsrc=readj(PREV_V/'thresholds_frozen.json')['thresholds_by_checkpoint'];rsrc=readj(PREV_RV/'R_thresholds_frozen.json')['thresholds_by_checkpoint']
  vth={str(i):float(vsrc[str(i)]['V_threshold']) for i in range(5)};rth={str(i):float(rsrc[str(i)]['R_threshold']) for i in range(5)}
  smoke=smoke_check(cls,kwargs,models,ckmeta,seeds,out,vth,rth);writej(out/'smoke_complete.json',{'status':'passed','summary_report_pipeline_checked':True})
  dev_eps={g:[] for g in GROUPS};dev_steps=[];r_targets={};candidate_summaries={};candidate_episodes=[];refine=[];frozen={};mode={}
  # Run fixed R and original V once on every development episode; these establish R use and diagnostics.
  for rep,model in enumerate(models):
   for epidx in range(DEV_EP):
    envseed=seed_for(seeds,'development','environment_episode',rep,epidx);read=seed_for(seeds,'development','actual_extra_read_noise',rep,epidx,0);hyp=seed_for(seeds,'development','V_hypothetical_read_stream',rep,epidx,0)
    for g,threshold in (('R',rth[str(rep)]),('V',vth[str(rep)])):
     row,rr=run_episode(cls,kwargs,model,rep,epidx,envseed,read,hyp,g,threshold,mode);dev_eps[g].append(row)
     if g=='V':dev_steps.extend(rr)
   r_targets[str(rep)]=float(np.mean([x['measurements'] for x in dev_eps['R'] if int(x['repeat'])==rep]))
  for rep,model in enumerate(models):
   usemap={};coarse=[]
   for th in V_GRID:
    rows=[]
    for epidx in range(DEV_EP):
     envseed=seed_for(seeds,'development','environment_episode',rep,epidx);read=seed_for(seeds,'development','actual_extra_read_noise',rep,epidx,0);hyp=seed_for(seeds,'development','V_hypothetical_read_stream',rep,epidx,0)
     ep,rr=run_episode(cls,kwargs,model,rep,epidx,envseed,read,hyp,'V_custom',th,mode);rows.append(ep)
     candidate_episodes.append({'repeat':rep,'stage':'coarse','threshold':th,'episode':epidx,'env_seed':envseed,'measurements':ep['measurements']})
    cand={'repeat':rep,'stage':'coarse','threshold':th,'mean_measurements':float(np.mean([x['measurements'] for x in rows])),'episodes':DEV_EP};coarse.append(cand);usemap[round(th,8)]=cand['mean_measurements'];candidate_summaries[(rep,round(th,8))]=cand
   target=r_targets[str(rep)];grid=[];cross=[]
   for a,b in zip(V_GRID[:-1],V_GRID[1:]):
    x=usemap[round(a,8)];y=usemap[round(b,8)]
    if x!=y and min(x,y)-TIE<=target<=max(x,y)+TIE:cross.append((a,b,x,y))
   values=set(round(x,8) for x in V_GRID);sources=[]
   if cross:
    for lo,hi,x,y in cross:
     k=0
     while lo+k*VC_FINE<hi-TIE:values.add(round(lo+k*VC_FINE,8));k+=1
     values.add(round(hi,8));sources.append({'type':'complete_crossing_interval','left':lo,'right':hi,'left_use':x,'right_use':y,'target_R_use':target,'step':VC_FINE})
   else:
    center=min(V_GRID,key=lambda x:(abs(usemap[round(x,8)]-target),-x));lo=max(0.,center-VC_LOCAL);hi=min(.60,center+VC_LOCAL);k=0
    while lo+k*VC_FINE<hi-TIE:values.add(round(lo+k*VC_FINE,8));k+=1
    values.add(round(hi,8));sources=[{'type':'local_no_crossing','center':center,'center_use':usemap[round(center,8)],'target_R_use':target,'left':lo,'right':hi,'step':VC_FINE}]
   refine.append({'repeat':rep,'R_target_mean_measurements':target,'crossing_intervals':[{'left':a,'right':b,'left_use':x,'right_use':y} for a,b,x,y in cross],'fine_search_sources':sources,'candidate_count':len(values)})
   for th in sorted(values):
    key=(rep,round(th,8))
    if key in candidate_summaries:continue
    rows=[]
    for epidx in range(DEV_EP):
     envseed=seed_for(seeds,'development','environment_episode',rep,epidx);read=seed_for(seeds,'development','actual_extra_read_noise',rep,epidx,0);hyp=seed_for(seeds,'development','V_hypothetical_read_stream',rep,epidx,0)
     ep,rr=run_episode(cls,kwargs,model,rep,epidx,envseed,read,hyp,'V_custom',th,mode);rows.append(ep)
     candidate_episodes.append({'repeat':rep,'stage':'fine','threshold':th,'episode':epidx,'env_seed':envseed,'measurements':ep['measurements']})
    candidate_summaries[key]={'repeat':rep,'stage':'fine','threshold':th,'mean_measurements':float(np.mean([x['measurements'] for x in rows])),'episodes':DEV_EP}
   cand=[x for (r,_),x in candidate_summaries.items() if r==rep]
   selected=min(cand,key=lambda x:(abs(x['mean_measurements']-target),-x['threshold'],x['mean_measurements'],x['threshold']))
   frozen[str(rep)]={'repeat':rep,'R_threshold':rth[str(rep)],'R_dev_mean_measurements':target,'V_threshold':vth[str(rep)],'V_custom_threshold':selected['threshold'],'V_custom_dev_mean_measurements':selected['mean_measurements'],'development_gap_Vcustom_minus_R':selected['mean_measurements']-target,'candidate_count':len(cand),'selection_rule':'counts only: min absolute use gap; ties higher threshold, then lower use, then ascending threshold'}
  writecsv(out/'development_R_episodes.csv',dev_eps['R']);writecsv(out/'development_V_episodes.csv',dev_eps['V']);writegz(out/'development_V_steps.csv.gz',dev_steps);writecsv(out/'V_custom_threshold_candidates.csv',list(candidate_summaries.values()));writecsv(out/'V_custom_threshold_candidate_episodes.csv',candidate_episodes);writej(out/'V_custom_refinement_intervals.json',{'details':refine,'coarse_grid':V_GRID,'fine_step':VC_FINE,'selection_uses_rewards':False})
  freeze={'status':'frozen_before_formal_test','thresholds_by_checkpoint':frozen,'selection_input':'development actual measurement counts only','formal_results_used':False,'candidate_summary_sha256':sha(out/'V_custom_threshold_candidates.csv'),'candidate_episode_sha256':sha(out/'V_custom_threshold_candidate_episodes.csv')};writej(out/'thresholds_frozen.json',freeze);freeze_hash=sha(out/'thresholds_frozen.json');(out/'thresholds_frozen.sha256').write_text(freeze_hash+'  thresholds_frozen.json\n')
  # Main paired test; log all groups and stable-key episode comparisons.
  episodes=[];steps=[];mode={}
  for rep,model in enumerate(models):
   for epidx in range(TEST_EP):
    envseed=seed_for(seeds,'formal_test','environment_episode',rep,epidx);read=seed_for(seeds,'formal_test','actual_extra_read_noise',rep,epidx,0);hyp=seed_for(seeds,'formal_test','V_hypothetical_read_stream',rep,epidx,0)
    for g,th in (('V_custom',frozen[str(rep)]['V_custom_threshold']),('R',rth[str(rep)]),('V',vth[str(rep)])):
     ep,rr=run_episode(cls,kwargs,model,rep,epidx,envseed,read,hyp,g,th,mode);episodes.append(ep);steps.extend(rr)
    maps={g:{int(x['decision_index']):x for x in steps if int(x['repeat'])==rep and int(x['episode'])==epidx and x['group']==g} for g in GROUPS};common=min(len(maps[g]) for g in GROUPS)
    for t in range(common):
     ref=maps['V_custom'][t]
     for g in ('R','V'):
      cur=maps[g][t]
      if (ref['diag_true_C'],ref['diag_P'])!=(cur['diag_true_C'],cur['diag_P']):raise RuntimeError(f'paired environment C/P mismatch {rep}/{epidx}/{t}/{g}')
     ys=[maps[g][t]['measurement_read_y2'] for g in GROUPS if boolv(maps[g][t]['measurement_taken'])]
     if len(set(ys))>1:raise RuntimeError(f'paired actual read mismatch {rep}/{epidx}/{t}')
   if core.dqn_fingerprint(model)!=ckmeta[rep]['fingerprint']:raise RuntimeError(f'checkpoint fingerprint changed {rep}')
  # Stable-key summary and a second, independent smoke check of all production aggregations.
  summ=summarize(episodes,steps);writecsv(out/'formal_episodes.csv',episodes);writegz(out/'formal_steps.csv.gz',steps);writecsv(out/'paired_episode_comparisons.csv',summ['pairs']);writecsv(out/'checkpoint_summary.csv',summ['group_rows']);writej(out/'summary.json',{'primary':'V_custom-R','contrasts':summ['contrasts'],'checkpoint_results':summ['models'],'models_within_use_tolerance':summ['models_within_use_tolerance'],'episode_rows':len(episodes),'step_rows':len(steps),'training':False,'model_updates':0})
  if sha(out/'thresholds_frozen.json')!=freeze_hash:raise RuntimeError('threshold freeze changed after formal began')
  prot=protect_after(out);elapsed=time.perf_counter()-started;runtime={'elapsed_seconds':elapsed,'python':platform.python_version(),'numpy':np.__version__,'torch':core.r2.torch.__version__,'runner_sha256':sha(HERE),'core_runner_sha256':sha(core.HERE),'checkpoint_hashes':[x['sha256'] for x in ckmeta],'upstream':upstream,'threshold_freeze_sha256':freeze_hash,'training_steps':0,'model_updates':0};writej(out/'runtime_manifest.json',runtime)
  report=render_report(summ,frozen,'S3A 完整回合 V_custom、R、原版 V 正式结果');(out/'REPORT.md').write_text(report,encoding='utf-8')
  # Linear-time serialized-log reconciliation. The earlier nested scan was O(episodes × steps).
  step_return={};step_measurements={}
  for row in steps:
   key=(int(row['repeat']),int(row['episode']),row['group'])
   step_return[key]=step_return.get(key,0.0)+float(row['reward_raw'])
   step_measurements[key]=step_measurements.get(key,0)+int(boolv(row['measurement_taken']))
  step_rows_match=all(abs(step_return.get((int(e['repeat']),int(e['episode']),e['group']),float('inf'))-float(e['return_raw']))<1e-8 and step_measurements.get((int(e['repeat']),int(e['episode']),e['group']),-1)==int(e['measurements']) for e in episodes)
  checks={'seed_audit_passed':audit['status']=='passed','smoke_passed':readj(out/'smoke_checks.json')['status']=='passed','smoke_report_pipeline_passed':(out/'smoke_report_preview.md').is_file(),'thresholds_frozen_before_formal':freeze['formal_results_used'] is False,'episode_rows_complete':len(episodes)==NREP*TEST_EP*3,'paired_rows_complete':len(summ['pairs'])==NREP*TEST_EP,'step_rows_match_episode_sums':step_rows_match,'all_models_retained':len(summ['models'])==5,'protection_unchanged':not prot['changed'] and not prot['missing'] and prot['git_index_unchanged'] and prot['staged_patch_unchanged'],'no_model_updates':True}
  writej(out/'final_audit.json',{'status':'passed' if all(checks.values()) else 'failed','checks':checks,'primary_V_custom_minus_R':summ['contrasts']['V_custom-R']['return_ci95'],'models_within_0_25':summ['models_within_use_tolerance']});writej(out/'completion.json',{'status':'completed','seed_audit':'passed','smoke':'passed','small_summary_report':'passed','V_custom_thresholds':'frozen_before_formal','formal':'completed','training':False,'model_updates':0})
  print(json.dumps({'run_dir':str(out),'primary':summ['contrasts']['V_custom-R']['return_ci95'],'use_match_count':summ['models_within_use_tolerance'],'use_gaps':[m['V_custom_minus_R_measurements_per_episode'] for m in summ['models']]},ensure_ascii=False))
 except Exception as e:
  writej(out/'failure.json',{'status':'failed_preserved','error_type':type(e).__name__,'error':str(e),'formal_started':(out/'formal_episodes.csv').exists()})
  try:protect_after(out)
  except Exception:pass
  raise
if __name__=='__main__':main()
