#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Per-checkpoint use-matched full-episode U/V comparison; frozen S3A DQNs."""
from __future__ import annotations
import argparse,csv,gzip,hashlib,json,math,platform,re,subprocess,sys,time
from pathlib import Path
import numpy as np
from scipy import stats

HERE=Path(__file__).resolve(); TASK=HERE.parents[1]; PART2=TASK.parent; ROOT=PART2.parent
sys.path[:0]=[str(PART2/'s3a_wait_for_reading'/'scripts'),str(TASK/'scripts'),str(PART2/'src'),str(PART2/'s3a_dqn_hs_compare'/'src')]
import run_nfuv_full_episode as core
from s1_stepcount.upstream import import_env_class,verify_upstream

DESIGN=TASK/'outputs/20261213T0710_nfuv_per_model_matched_use_design'
PREVIOUS=TASK/'outputs/20261213T0515_nfuv_formal_retry1'
SEED_SOURCE=DESIGN/'seed_manifest_proposed.csv'
NREP=5;DEV_EP=100;TEST_EP=200;SIGMA=.4;EPS=1e-6;CAP=5;HORIZON=51
U_COARSE=[0,.05,.10,.15,.20,.25,.30,.35,.40,.45,.50]
V_COARSE=[0,.0025,.005,.01,.02,.04,.06,.08,.12,.20,.40,.60]
U_FINE=.01;V_FINE=.0025
U_LOCAL=.05;V_LOCAL=.02
TARGET=3.;BAND=(2.75,3.25);MATCH_TOL=.25;TIE=1e-12
GROUPS=('N','U','V')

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
def ci(a):
 x=np.asarray(a,dtype=np.float64);n=len(x);m=float(x.mean()) if n else None
 if n<2:return {'n':n,'mean':m,'ci95_low':None,'ci95_high':None,'df':max(0,n-1)}
 h=float(stats.t.ppf(.975,n-1)*x.std(ddof=1)/math.sqrt(n))
 return {'n':n,'mean':m,'sd':float(x.std(ddof=1)),'ci95_low':m-h,'ci95_high':m+h,'df':n-1}

def rows_seed():return list(csv.DictReader(SEED_SOURCE.open(newline='',encoding='utf-8')))
def seed_for(rows,split,purpose,rep,ep,t=None):
 for x in rows:
  dt=x.get('decision_t');dt=None if dt in (None,'') else int(dt)
  if x.get('split')==split and x.get('purpose')==purpose and int(x.get('model') or -1)==rep and int(x.get('episode') or -1)==ep and (t is None or dt==t):return int(x['seed'])
 raise KeyError((split,purpose,rep,ep,t))

def build_run_seed_rows(proposed):
 # Reuse the already registered development/formal blocks. Expand smoke noise into
 # per-decision independent substreams so core.run_episode can index smoke reads safely.
 # This retry uses a fresh smoke block because the previous smoke block was consumed
 # by a check that exposed a mistaken P×H assertion (the frozen B input has no P×H slot).
 rows=[{'seed':2301000000,'purpose':'smoke_environment','split':'smoke','model':'','episode':'','decision_t':''}]
 for t in range(51):rows.append({'seed':2301010000+t,'purpose':'smoke_actual_read_noise','split':'smoke','model':0,'episode':0,'decision_t':t})
 for t in range(51):rows.append({'seed':2301020000+t,'purpose':'smoke_V_hypothetical_read_stream','split':'smoke','model':0,'episode':0,'decision_t':t})
 rows.append({'seed':2301030000,'purpose':'smoke_pairing_probe','split':'smoke','model':'','episode':'','decision_t':''})
 rows.extend(x for x in proposed if x.get('split')!='smoke')
 return rows

def audit_seeds(out,rows):
 vals=[int(x['seed']) for x in rows]
 pat=re.compile(rb'(?<!\d)\d{9,10}(?!\d)')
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
 # Parse old task seed manifests, excluding the design folder whose seeds were reserved only.
 reservation_only={TASK/'outputs/20261213T0840_nfuv_matched_use',TASK/'outputs/20261213T0845_nfuv_matched_use_retry1'}
 # The failed 0845 attempt did execute smoke transitions, so those smoke IDs count as
 # consumed history even though its development/formal allocation was never touched.
 spent_smoke=[]
 spent_manifest=TASK/'outputs/20261213T0845_nfuv_matched_use_retry1/seed_manifest.csv'
 if spent_manifest.is_file():
  with spent_manifest.open(newline='',encoding='utf-8') as f:
   spent_smoke=[int(row['seed']) for row in csv.DictReader(f) if row.get('split')=='smoke']
 hist.update(spent_smoke)
 for p in TASK.rglob('*seed*.csv'):
  if not p.is_file() or DESIGN in p.parents or out in p.parents or any(x in p.parents for x in reservation_only):continue
  try:
   with p.open(newline='',encoding='utf-8') as f:
    for row in csv.DictReader(f):
     try:hist.add(int(row['seed']))
     except (KeyError,ValueError):pass
  except Exception as e:unread.append({'path':str(p.relative_to(ROOT)),'error':type(e).__name__})
 overlap=sorted(set(vals)&hist)
 result={'status':'passed' if len(vals)==154604 and len(set(vals))==154604 and not overlap and not unread else 'failed',
  'proposed_count':len(vals),'unique_count':len(set(vals)),'historical_distinct_values':len(hist),'historical_source_files':len(set(sources)),
  'overlap':overlap,'unreadable_sources':unread,'excluded_reservation_only_manifests':[str(SEED_SOURCE.relative_to(ROOT)),'part2_stepcount/s3a_same_step_measurement/outputs/20261213T0840_nfuv_matched_use/seed_manifest.csv','non-smoke rows from part2_stepcount/s3a_same_step_measurement/outputs/20261213T0845_nfuv_matched_use_retry1/seed_manifest.csv'],
  'consumed_smoke_seed_count_from_previous_failed_attempt':len(spent_smoke),
  'exclusion_reason':'the prior design folder contains a proposal only; 0840 failed before any RNG use; 0845 executed smoke only (its smoke IDs are included in history), then failed its P×H assertion. Its development/formal allocations remain unconsumed. Existing completed run manifests remain included.'}
 writej(out/'seed_history_audit_prerun.json',result)
 if result['status']!='passed':raise RuntimeError(f'seed audit failed: {result}')
 return result

def make_protected(out):
 base=readj(DESIGN/'protection_start.json')['protected_sha256']
 for rel,h in base.items():
  p=ROOT/rel
  if not p.is_file() or sha(p)!=h:raise RuntimeError(f'protected baseline changed: {rel}')
 protected=dict(base)
 extra=[str(HERE.relative_to(ROOT)),str((TASK/'scripts/run_nfuv_full_episode.py').relative_to(ROOT)),str((TASK/'scripts/run_nfuv_formal_resume.py').relative_to(ROOT)),
  str((TASK/'outputs/20261213T0515_nfuv_formal_retry1/REPORT.md').relative_to(ROOT)),str((TASK/'outputs/20261213T0515_nfuv_formal_retry1/summary.json').relative_to(ROOT)),
  str((TASK/'outputs/20261213T0515_nfuv_formal_retry1/formal_episodes.csv').relative_to(ROOT)),str((TASK/'outputs/20261213T0515_nfuv_formal_retry1/formal_steps.csv.gz').relative_to(ROOT)),
  str((TASK/'outputs/20261213T0515_nfuv_formal_retry1/thresholds_frozen.json').relative_to(ROOT)),str(SEED_SOURCE.relative_to(ROOT))]
 for rel in extra:
  p=ROOT/rel
  if not p.is_file():raise FileNotFoundError(rel)
  protected[rel]=sha(p)
 status=subprocess.run(['git','status','--short'],cwd=ROOT,text=True,capture_output=True,check=True).stdout
 staged=subprocess.run(['git','diff','--cached','--binary'],cwd=ROOT,capture_output=True,check=True).stdout
 writej(out/'protection_before.json',{'protected_file_count':len(protected),'protected_sha256':protected,'git_status_short':status,
  'git_index_sha256':sha(ROOT/'.git/index'),'staged_patch_sha256':hashlib.sha256(staged).hexdigest()})

def verify_protection(out):
 before=readj(out/'protection_before.json');changed=[];missing=[]
 for rel,h in before['protected_sha256'].items():
  p=ROOT/rel
  if not p.is_file():missing.append(rel)
  elif sha(p)!=h:changed.append(rel)
 staged=subprocess.run(['git','diff','--cached','--binary'],cwd=ROOT,capture_output=True,check=True).stdout
 status=subprocess.run(['git','status','--short'],cwd=ROOT,text=True,capture_output=True,check=True).stdout
 result={'protected_file_count':len(before['protected_sha256']),'changed':changed,'missing':missing,
  'git_index_unchanged':sha(ROOT/'.git/index')==before['git_index_sha256'],
  'staged_patch_unchanged':hashlib.sha256(staged).hexdigest()==before['staged_patch_sha256'],'git_status_short_after':status}
 writej(out/'protection_after.json',result)
 if changed or missing or not result['git_index_unchanged'] or not result['staged_patch_unchanged']:raise RuntimeError(f'protection audit failed: {result}')
 return result

def run_policy_candidate(cls,kwargs,model,rep,method,threshold,split,ep,seedrows):
 envseed=seed_for(seedrows,split,'environment_episode',rep,ep)
 actual=seed_for(seedrows,split,'actual_extra_read_noise',rep,ep,0)
 hypo=seed_for(seedrows,split,'V_hypothetical_read_stream',rep,ep,0)
 result,_=core.run_episode(cls,kwargs,model,rep,ep,envseed,actual,hypo,method,float(threshold))
 return result

def adjacent_crossings(grid,candidate_map):
 # Returns every adjacent coarse interval with unequal endpoint use counts that brackets 3.
 out=[]
 for a,b in zip(grid[:-1],grid[1:]):
  ca=float(candidate_map[round(a,8)]['mean_measurements']);cb=float(candidate_map[round(b,8)]['mean_measurements'])
  if ca!=cb and min(ca,cb)-TIE<=TARGET<=max(ca,cb)+TIE:out.append((a,b,ca,cb))
 return out

def refinement_grid(method,coarse,candidates):
 crossings=adjacent_crossings(coarse,candidates)
 step=U_FINE if method=='U' else V_FINE
 lo_bound,hi_bound=(0.,.5) if method=='U' else (0.,.60)
 values=set(round(float(x),8) for x in coarse)
 source=[]
 if crossings:
  for left,right,cl,cr in crossings:
   k=0
   while left+k*step < right-TIE:
    values.add(round(left+k*step,8));k+=1
   values.add(round(right,8))
   source.append({'type':'crossing_interval','left':left,'right':right,'left_use':cl,'right_use':cr,'fine_step':step})
 else:
  ordered=sorted(candidates.values(),key=lambda x:(abs(float(x['mean_measurements'])-TARGET),float(x['threshold']) if method=='U' else -float(x['threshold'])))
  center=float(ordered[0]['threshold']);radius=U_LOCAL if method=='U' else V_LOCAL
  lo=max(lo_bound,center-radius);hi=min(hi_bound,center+radius);k=0
  while lo+k*step < hi-TIE:
   values.add(round(lo+k*step,8));k+=1
  values.add(round(hi,8))
  source=[{'type':'local_no_crossing','center':center,'local_low':lo,'local_high':hi,'fine_step':step,'center_use':ordered[0]['mean_measurements']}]
 return sorted(values),source,crossings

def pair_thresholds(urows,vrows):
 pairs=[]
 for u in urows:
  for v in vrows:
   uc=float(u['mean_measurements']);vc=float(v['mean_measurements'])
   band=(BAND[0]<=uc<=BAND[1] and BAND[0]<=vc<=BAND[1])
   outdist=max(0.,BAND[0]-uc,uc-BAND[1])+max(0.,BAND[0]-vc,vc-BAND[1])
   pairs.append({'U_threshold':float(u['threshold']),'V_threshold':float(v['threshold']),'U_mean_reads':uc,'V_mean_reads':vc,
    'absolute_use_gap':abs(uc-vc),'distance_from_target_sum':abs(uc-TARGET)+abs(vc-TARGET),'outside_band_distance_sum':outdist,
    'combined_use':uc+vc,'both_in_target_band':band})
 eligible=[x for x in pairs if x['both_in_target_band']]
 def conservative(x):return (x['U_threshold'],-x['V_threshold'])
 if eligible:
  best=min((round(x['absolute_use_gap']/TIE)*TIE,round(x['distance_from_target_sum']/TIE)*TIE,x['combined_use'],*conservative(x)) for x in eligible)
  key=lambda x:(round(x['absolute_use_gap']/TIE)*TIE,round(x['distance_from_target_sum']/TIE)*TIE,x['combined_use'],*conservative(x))
  selected=min(eligible,key=key);rule='both_in_band:min_gap_then_closeness_to_3_then_lower_combined_use_then_conservative_thresholds'
 else:
  key=lambda x:(round(x['outside_band_distance_sum']/TIE)*TIE,round(x['absolute_use_gap']/TIE)*TIE,round(x['distance_from_target_sum']/TIE)*TIE,x['combined_use'],*conservative(x))
  selected=min(pairs,key=key);rule='no_eligible_pair:min_distance_outside_band_then_gap_then_closeness_then_lower_use_then_conservative_thresholds'
 return selected,rule,len(eligible),len(pairs)

def get_seeds_for_smoke(rows,purpose,t=None):
 for x in rows:
  dt=x.get('decision_t');dt=None if dt in (None,'') else int(dt)
  if x.get('split')=='smoke' and x.get('purpose')==purpose and (t is None or dt==t):return int(x['seed'])
 raise KeyError((purpose,t))

def smoke(cls,kwargs,models,ckmeta,seedrows,out):
 model=models[0];envseed=get_seeds_for_smoke(seedrows,'smoke_environment')
 readbase=get_seeds_for_smoke(seedrows,'smoke_actual_read_noise',0)
 hypbase=get_seeds_for_smoke(seedrows,'smoke_V_hypothetical_read_stream',0)
 n1,ns1=core.run_episode(cls,kwargs,model,0,0,envseed,readbase,hypbase,'N')
 n2,ns2=core.run_episode(cls,kwargs,model,0,0,envseed,readbase,hypbase,'N')
 u,us=core.run_episode(cls,kwargs,model,0,0,envseed,readbase,hypbase,'U',.5)
 v,vs=core.run_episode(cls,kwargs,model,0,0,envseed,readbase,hypbase,'V',-1e9)
 def at(rows,t):return next(x for x in rows if int(x['decision_index'])==t)
 checks=[]
 checks.append({'name':'t0_no_measure_and_t1_eligible','passed':all(not bool(at(r,0)['measurement_taken']) and bool(at(r,1)['measurement_eligible']) for r in (ns1,us,vs))})
 checks.append({'name':'one_per_step_and_cap','passed':all(x['measurements']<=CAP for x in (n1,u,v)) and all(sum(bool(r['measurement_taken']) for r in rr if int(r['decision_index'])==t)<=1 for rr in (ns1,us,vs) for t in range(HORIZON))})
 # U/V are forced to measure at t=1 by smoke-only thresholds; y uses same indexed seed and same C.
 shared=(at(us,1)['measurement_read_y2']==at(vs,1)['measurement_read_y2'] and at(us,1)['diag_true_C']==at(vs,1)['diag_true_C'])
 checks.append({'name':'same_actual_read_at_shared_decision','passed':bool(shared),'U_y':at(us,1)['measurement_read_y2'],'V_y':at(vs,1)['measurement_read_y2']})
 vpre=all(not r['measurement_taken'] or (r['measurement_score_o']!='' and r['score_o_input']==r['policy_observation_raw'] and r['measurement_read_y2']!='') for r in vs)
 checks.append({'name':'score_o_is_full_visible_input_before_actual_read','passed':bool(vpre),'feature_order':'[P,L,H,D,tau]'})
 cseq=lambda rows:[(int(r['diag_true_C']),float(r['diag_P'])) for r in rows]
 common=min(len(ns1),len(us),len(vs))
 aligned=cseq(ns1)[:common]==cseq(us)[:common]==cseq(vs)[:common]
 rng_aligned=all(ns1[t]['rng0_digest_after_step']==us[t]['rng0_digest_after_step']==vs[t]['rng0_digest_after_step'] for t in range(common))
 checks.append({'name':'shared_exogenous_context_probability_and_environment_rng_prefix','passed':bool(aligned and rng_aligned),'common_steps':common,'environment_rng_match':rng_aligned})
 fields=('diag_true_C','diag_P','action','reward_raw','next_u','next_H','next_D','next_tau','next_uH','terminated','termination_reasons')
 nrepeat=len(ns1)==len(ns2) and all(all(ns1[i][k]==ns2[i][k] for k in fields) for i in range(len(ns1))) and n1['return_raw']==n2['return_raw']
 checks.append({'name':'N_exact_no_measurement_replay','passed':bool(nrepeat),'steps':len(ns1)})
 # Verify a read-noise draw has no impact on the separate environment generator by repeated N path above.
 checks.append({'name':'environment_rng_independent_of_measurement_and_hypothetical_streams','passed':bool(nrepeat and readbase!=hypbase),'environment_seed':envseed})
 p05,_=core.r1.update_probability(.5,0.5,EPS); pplus,_=core.r1.update_probability(.5,1.,EPS)
 b05=core.r1.bobs_from_raw(np.asarray([.5,.3,.2,.8,.15],np.float32),float(p05)); bp=core.r1.bobs_from_raw(np.asarray([.5,.3,.2,.8,.15],np.float32),float(pplus))
 checks.append({'name':'posterior_label_boundary_and_frozen_B_observation_slots_preserved','passed':bool(b05[1]==0 and bp[1]==1 and np.array_equal(b05[2:],np.asarray([.3,.2,.8],dtype=np.float32)) and np.array_equal(bp[2:],np.asarray([.3,.2,.8],dtype=np.float32))),'note':'B observation is [P,L,H,D,tau]; it intentionally has no P×H slot.'})
 checks.append({'name':'five_frozen_checkpoints_shape_actions','passed':len(models)==5 and all(tuple(x['observation_shape'])==(5,) and x['action_count']==4 for x in ckmeta)})
 result={'status':'passed' if all(x['passed'] for x in checks) else 'failed','checks':checks,'seed_roles':{'environment':envseed,'actual_read_base':readbase,'hypothetical_base':hypbase},'training':False}
 writej(out/'smoke_checks.json',result)
 if result['status']!='passed':raise RuntimeError(f'smoke failed: {result}')
 core.writegz(out/'smoke_steps.csv.gz',[*ns1,*us,*vs]);core.writecsv(out/'smoke_episodes.csv',[n1,u,v])
 return result

def cached_q_gain_setup():
 original=core.r2.expected_q_gain;cache={}
 def wrapped(model,obs,seed):
  a=np.asarray(obs,dtype=np.float32);key=(id(model),a.tobytes(),int(seed))
  if key not in cache:cache[key]=original(model,a,seed)
  return cache[key]
 core.r2.expected_q_gain=wrapped
 return cache

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--run-id',default='20261213T0855_nfuv_matched_use_retry2');args=ap.parse_args()
 out=TASK/'outputs'/args.run_id
 if out.exists():raise FileExistsError(f'refuse to overwrite {out}')
 out.mkdir(parents=True,exist_ok=False);started=time.perf_counter()
 try:
  proposed=list(csv.DictReader(SEED_SOURCE.open(newline='',encoding='utf-8')));seedrows=build_run_seed_rows(proposed)
  audit=audit_seeds(out,seedrows);core.writecsv(out/'seed_manifest.csv',seedrows);make_protected(out)
  draft=readj(DESIGN/'CONFIG_DRAFT.json');cfg=dict(draft);cfg['run_id']=args.run_id;cfg['status']='confirmed_frozen_running'
  cfg['user_confirmation']='confirmed: add adjacent-coarse-threshold crossing fine-search rule; reseed audit; smoke; dev counts-only threshold matching; freeze; formal N/U/V'
  cfg['seed_plan']={'count':len(seedrows),'source_design':'20261213T0710_nfuv_per_model_matched_use_design','smoke_streams':'per-t dedicated and independently indexed','seed_audit':'passed before checkpoint inference'}
  cfg['development']['refinement_rule']={'coarse_U':U_COARSE,'coarse_V':V_COARSE,'crossing_interval_rule':'for every adjacent coarse-threshold pair whose two development mean-read counts bracket 3 (inclusive with unequal endpoints), evaluate the entire threshold interval at U step .01 or V step .0025','if_no_crossing':'local grid around the single coarse threshold closest to 3: U +/- .05 step .01; V +/- .02 step .0025','pair_choice_uses':'measurement counts only','reward_used_in_selection':False}
  cfg['formal_test']['groups']=['N','U','V'];cfg['formal_test']['episodes_per_model']=TEST_EP
  writej(out/'frozen_config.json',cfg);writej(out/'seed_history_audit.json',audit)
  # Copy confirmation amendment in the new run; old design folder is left unchanged.
  (out/'protocol_addendum.md').write_text('''# 确认后的阈值细搜规则\n\n若相邻粗阈值的100回合平均加测数跨过3次，则在该粗阈值完整区间细搜：U步长0.01，V步长0.0025。对每一段跨目标的相邻区间都执行。若没有任何区间跨过目标，则沿用局部细搜：围绕粗阈值中用量最接近3次者，U ±0.05/步长0.01，V ±0.02/步长0.0025。阈值配对只读开发加测数。测试前冻结；测试用量不用于调阈值。\n''',encoding='utf-8')
  s3=core.readj(core.S3);kwargs=core.condition_kwargs(s3,'P_medium_noise')
  if kwargs.get('sigma')!=SIGMA or kwargs.get('n_version')!=0:raise RuntimeError('P_medium_noise mismatch')
  upstream=verify_upstream(s3['upstream'])
  if not (upstream.get('commit_matches') and upstream.get('worktree_clean') and upstream.get('sha256_matches')):raise RuntimeError(f'upstream mismatch: {upstream}')
  cls=import_env_class(s3['upstream']);ckmeta,models=core.prior.checkpoint_manifest()
  if len(models)!=NREP or any(tuple(x['observation_shape'])!=(5,) or x['action_count']!=4 for x in ckmeta):raise RuntimeError('checkpoint metadata mismatch')
  writej(out/'checkpoint_manifest.json',{'source_run':str(core.B_RUN.relative_to(ROOT)),'checkpoints':ckmeta,'training':False})
  smoke(cls,kwargs,models,ckmeta,seedrows,out)
  writej(out/'smoke_complete.json',{'passed':True,'development_begins_after_smoke':True})
  cache=cached_q_gain_setup()
  # First evaluate coarse grids. Save all episode-level counts and rewards; reward is diagnostic only.
  candidate_episode_rows=[];candidate_summary={};dev_seed_usage={}
  for rep,model in enumerate(models):
   for method,grid in (('U',U_COARSE),('V',V_COARSE)):
    for threshold in grid:
     ep_rows=[]
     for e in range(DEV_EP):
      envseed=seed_for(seedrows,'development','environment_episode',rep,e)
      actual=seed_for(seedrows,'development','actual_extra_read_noise',rep,e,0)
      hypo=seed_for(seedrows,'development','V_hypothetical_read_stream',rep,e,0)
      ep,_=core.run_episode(cls,kwargs,model,rep,e,envseed,actual,hypo,method,float(threshold));ep_rows.append(ep)
      candidate_episode_rows.append({'repeat':rep,'method':method,'stage':'coarse','threshold':float(threshold),'episode':e,'env_seed':envseed,'measurements':ep['measurements'],'return_raw_diagnostic':ep['return_raw'],'messages':ep['messages']})
     candidate_summary[(rep,method,round(float(threshold),8))]={'repeat':rep,'method':method,'stage':'coarse','threshold':float(threshold),'mean_measurements':float(np.mean([x['measurements'] for x in ep_rows])),'mean_return_diagnostic':float(np.mean([x['return_raw'] for x in ep_rows])),'mean_messages':float(np.mean([x['messages'] for x in ep_rows])),'episodes':DEV_EP}
   if core.dqn_fingerprint(model)!=ckmeta[rep]['fingerprint']:raise RuntimeError(f'checkpoint changed during coarse development rep={rep}')
  fine_records=[];refinement_audit=[]
  for rep in range(NREP):
   for method,grid in (('U',U_COARSE),('V',V_COARSE)):
    coarse_map={round(x,8):candidate_summary[(rep,method,round(x,8))] for x in grid}
    fine_grid,sources,crossings=refinement_grid(method,grid,coarse_map)
    refinement_audit.append({'repeat':rep,'method':method,'coarse_crossings':[{'left':a,'right':b,'left_use':c,'right_use':d} for a,b,c,d in crossings],'fine_sources':sources,'evaluated_candidate_count':len(fine_grid)})
    for threshold in fine_grid:
     key=(rep,method,round(float(threshold),8))
     if key in candidate_summary:continue
     ep_rows=[]
     for e in range(DEV_EP):
      envseed=seed_for(seedrows,'development','environment_episode',rep,e)
      actual=seed_for(seedrows,'development','actual_extra_read_noise',rep,e,0)
      hypo=seed_for(seedrows,'development','V_hypothetical_read_stream',rep,e,0)
      ep,_=core.run_episode(cls,kwargs,models[rep],rep,e,envseed,actual,hypo,method,float(threshold));ep_rows.append(ep)
      candidate_episode_rows.append({'repeat':rep,'method':method,'stage':'fine','threshold':float(threshold),'episode':e,'env_seed':envseed,'measurements':ep['measurements'],'return_raw_diagnostic':ep['return_raw'],'messages':ep['messages']})
     candidate_summary[key]={'repeat':rep,'method':method,'stage':'fine','threshold':float(threshold),'mean_measurements':float(np.mean([x['measurements'] for x in ep_rows])),'mean_return_diagnostic':float(np.mean([x['return_raw'] for x in ep_rows])),'mean_messages':float(np.mean([x['messages'] for x in ep_rows])),'episodes':DEV_EP}
    if core.dqn_fingerprint(models[rep])!=ckmeta[rep]['fingerprint']:raise RuntimeError(f'checkpoint changed during fine development rep={rep}')
  # Mark any coarse row duplicated by the fine grid only once in summaries; episode rows retain its coarse run.
  all_candidates=list(candidate_summary.values())
  core.writecsv(out/'development_threshold_candidate_episodes.csv',candidate_episode_rows)
  core.writecsv(out/'development_threshold_candidates.csv',all_candidates)
  writej(out/'refinement_intervals.json',{'rules':'all adjacent coarse intervals crossing 3; otherwise bounded local refinement','details':refinement_audit,
   'candidate_counts_by_model_method':{f'{r}:{m}':sum(1 for x in all_candidates if x['repeat']==r and x['method']==m) for r in range(NREP) for m in ('U','V')},'q_gain_cache_entries':len(cache)})
  # Select one paired threshold per checkpoint using counts only. Reward is not referenced below.
  selected={};pair_audit=[]
  for rep in range(NREP):
   uu=sorted([x for x in all_candidates if x['repeat']==rep and x['method']=='U'],key=lambda x:x['threshold'])
   vv=sorted([x for x in all_candidates if x['repeat']==rep and x['method']=='V'],key=lambda x:x['threshold'])
   pair,rule,nqual,npairs=pair_thresholds(uu,vv)
   selected[str(rep)]={'repeat':rep,'U_threshold':pair['U_threshold'],'V_threshold':pair['V_threshold'],'U_dev_mean_measurements':pair['U_mean_reads'],'V_dev_mean_measurements':pair['V_mean_reads'],
    'absolute_development_use_gap':pair['absolute_use_gap'],'both_in_development_target_band':pair['both_in_target_band'],'selection_rule':rule,
    'qualifying_pairs':nqual,'candidate_pairs':npairs,'U_candidates':len(uu),'V_candidates':len(vv)}
   pair_audit.append(pair)
  frozen={'status':'frozen_before_formal_test','thresholds_by_checkpoint':selected,'selection_input':'development mean actual measurement counts only; no development reward used','formal_data_used':False,
   'candidate_file_sha256':sha(out/'development_threshold_candidates.csv'),'episode_count_file_sha256':sha(out/'development_threshold_candidate_episodes.csv'),'selection_rule_sha256':hashlib.sha256(json.dumps(selected,sort_keys=True).encode()).hexdigest()}
  writej(out/'thresholds_frozen.json',frozen);freeze_hash=sha(out/'thresholds_frozen.json');(out/'thresholds_frozen.sha256').write_text(freeze_hash+'  thresholds_frozen.json\n')
  writecsv(out/'threshold_pair_selection_audit.csv',[{'repeat':r,**selected[str(r)]} for r in range(NREP)])
  # Formal N/U/V evaluation; all rows remain included. Random streams are indexed by episode/t.
  episodes=[];steps=[];paired=[];permodel=[];distribution=[]
  for rep,model in enumerate(models):
   group_eps={g:[] for g in GROUPS};group_steps={g:[] for g in GROUPS}
   for e in range(TEST_EP):
    envseed=seed_for(seedrows,'formal_test','environment_episode',rep,e)
    actual=seed_for(seedrows,'formal_test','actual_extra_read_noise',rep,e,0)
    hypo=seed_for(seedrows,'formal_test','V_hypothetical_read_stream',rep,e,0)
    for g in GROUPS:
     threshold=None if g=='N' else selected[str(rep)][f'{g}_threshold']
     ep,rr=core.run_episode(cls,kwargs,model,rep,e,envseed,actual,hypo,g,threshold)
     ep['threshold']=threshold;group_eps[g].append(ep);group_steps[g].extend(rr);episodes.append(ep);steps.extend(rr)
    maps={g:{int(x['decision_index']):x for x in group_steps[g] if int(x['episode'])==e} for g in GROUPS}
    common=min(len(maps[g]) for g in GROUPS)
    for t in range(common):
     if len({(maps[g][t]['diag_true_C'],maps[g][t]['diag_P']) for g in GROUPS})!=1:raise RuntimeError(f'paired external C/P mismatch rep={rep},ep={e},t={t}')
     ys=[maps[g][t]['measurement_read_y2'] for g in GROUPS if maps[g][t]['measurement_taken']]
     if len(set(ys))>1:raise RuntimeError(f'actual y not shared rep={rep},ep={e},t={t}')
    d={g:group_eps[g][-1] for g in GROUPS};pr={'repeat':rep,'episode':e,'env_seed':envseed}
    for g in GROUPS:
     for k in ('return_raw','measurements','messages','steps','strict_early_exit','customized_match_rate'):pr[f'{g}_{k}']=d[g][k]
    for a,b in (('V','U'),('V','N'),('U','N')):
     for k in ('return_raw','measurements','messages'):pr[f'{a}_minus_{b}_{k}']=float(d[a][k])-float(d[b][k])
    paired.append(pr)
   if core.dqn_fingerprint(model)!=ckmeta[rep]['fingerprint']:raise RuntimeError(f'frozen checkpoint changed formal rep={rep}')
   gsum={}
   for g in GROUPS:
    rr=group_eps[g];mcounts=[int(x['measurements']) for x in rr];custom_n=sum(int(x['customized']) for x in rr);custom_ok=sum(int(x['customized_correct']) for x in rr)
    corrections=sum(int(x['correction_wrong_custom_to_correct']) for x in rr);reads=sum(mcounts)
    gsum[g]={'mean_return':float(np.mean([x['return_raw'] for x in rr])),'mean_measurements':float(np.mean(mcounts)),'mean_messages':float(np.mean([x['messages'] for x in rr])),'mean_steps':float(np.mean([x['steps'] for x in rr])),
      'strict_early_exit_rate':float(np.mean([x['strict_early_exit'] for x in rr])),'customized_correct':custom_ok,'customized_total':custom_n,'customized_match_rate':custom_ok/custom_n if custom_n else None,
      'wrong_custom_to_correct_count':corrections,'actual_measurement_total':reads,'wrong_custom_to_correct_per_100_measurements':100*corrections/reads if reads else None,
      'wrong_custom_to_wait_count':sum(int(x['correction_wrong_custom_to_wait']) for x in rr),'correct_custom_to_wrong_count':sum(int(x['correction_correct_custom_to_wrong']) for x in rr),
      'baseline_wrong_custom_measurement_denominator':sum(int(x['baseline_wrong_custom_measurement_denominator']) for x in rr),
      'baseline_correct_custom_measurement_denominator':sum(int(x['baseline_correct_custom_measurement_denominator']) for x in rr),
      'measurement_count_distribution':{str(i):sum(x==i for x in mcounts) for i in range(6)}}
    for i in range(6):distribution.append({'repeat':rep,'group':g,'measurement_count':i,'episodes':gsum[g]['measurement_count_distribution'][str(i)],'proportion':gsum[g]['measurement_count_distribution'][str(i)]/TEST_EP})
   permodel.append({'repeat':rep,'checkpoint_sha256':ckmeta[rep]['sha256'],'groups':gsum,
    'V_minus_U_measurements_per_episode':gsum['V']['mean_measurements']-gsum['U']['mean_measurements'],
    'V_U_use_match_within_0_25':abs(gsum['V']['mean_measurements']-gsum['U']['mean_measurements'])<=MATCH_TOL})
  if sha(out/'thresholds_frozen.json')!=freeze_hash:raise RuntimeError('threshold freeze hash changed after formal start')
  core.writecsv(out/'formal_episodes.csv',episodes);core.writegz(out/'formal_steps.csv.gz',steps);core.writecsv(out/'paired_episode_comparisons.csv',paired)
  core.writecsv(out/'measurement_count_distribution.csv',distribution)
  cp_rows=[]
  for x in permodel:
   r={'repeat':x['repeat'],'checkpoint_sha256':x['checkpoint_sha256'],'V_minus_U_measurements_per_episode':x['V_minus_U_measurements_per_episode'],'V_U_use_match_within_0_25':x['V_U_use_match_within_0_25'],
      'U_threshold':selected[str(x['repeat'])]['U_threshold'],'V_threshold':selected[str(x['repeat'])]['V_threshold']}
   for g,z in x['groups'].items():
    for k,v in z.items():
     if k!='measurement_count_distribution':r[f'{g}_{k}']=v
   cp_rows.append(r)
  core.writecsv(out/'checkpoint_summary.csv',cp_rows)
  contrasts={}
  for a,b in (('V','U'),('V','N'),('U','N')):
   mrows=[]
   for rep in range(NREP):
    rr=[x for x in paired if int(x['repeat'])==rep]
    mrows.append({'repeat':rep,'return_difference':float(np.mean([x[f'{a}_minus_{b}_return_raw'] for x in rr])),'measurement_difference':float(np.mean([x[f'{a}_minus_{b}_measurements'] for x in rr])),'message_difference':float(np.mean([x[f'{a}_minus_{b}_messages'] for x in rr]))})
   contrasts[f'{a}-{b}']={'per_model':mrows,'return_ci95':ci([x['return_difference'] for x in mrows]),'measurement_ci95':ci([x['measurement_difference'] for x in mrows]),'message_ci95':ci([x['message_difference'] for x in mrows])}
  use=[x['V_minus_U_measurements_per_episode'] for x in permodel]
  summary={'primary':'V-U paired full episode raw cumulative S3A reward','contrasts':contrasts,'checkpoint_results':permodel,
   'usage_match_threshold_per_checkpoint':MATCH_TOL,'usage_match_by_checkpoint':use,'models_within_usage_threshold':sum(x['V_U_use_match_within_0_25'] for x in permodel),
   'formal_episode_count':len(episodes),'formal_step_count':len(steps),'training':False,'model_updates':0,'statistical_unit':'5 frozen DQN checkpoints; 200 paired episodes averaged within checkpoint'}
  writej(out/'summary.json',summary)
  clips={'epsilon':EPS,'actual_extra_measurements':sum(int(x['measurements']) for x in episodes),'prior_clip_count':sum(int(x['prior_probability_clipped']) for x in steps),
   'posterior_clip_count':sum(int(x['posterior_probability_clipped']) for x in steps),'hypothetical_clip_count':sum(int(x['hypothetical_prior_clips'])+int(x['hypothetical_posterior_clips']) for x in steps)}
  writej(out/'probability_clip_counts.json',clips)
  protected=verify_protection(out);elapsed=time.perf_counter()-started
  runtime={'elapsed_seconds':elapsed,'python':platform.python_version(),'numpy':np.__version__,'torch':core.r2.torch.__version__,'runner_sha256':sha(HERE),
   'core_nfuv_runner_sha256':sha(core.HERE),'checkpoint_hashes':[x['sha256'] for x in ckmeta],'upstream':upstream,'threshold_freeze_sha256':freeze_hash,
   'development_Q_score_cache_entries':len(cache),'training_steps':0,'model_updates':0}
  writej(out/'runtime_manifest.json',runtime)
  prim=contrasts['V-U']['return_ci95'];lines=['# 逐模型匹配用量 S3A 完整回合实验报告','',
   f"主比较 V−U：{prim['mean']:.3f}，描述性95%配对t区间 [{prim['ci95_low']:.3f}, {prim['ci95_high']:.3f}]（五个冻结模型，df=4）。",
   f"正式测试逐模型达到±0.25次/回合标准：{summary['models_within_usage_threshold']}/5。各模型用量差为 {use}。所有模型与回合均保留。",'',
   '## 各模型结果','','|模型|组|平均回报|实际加测/回合|提醒/回合|回合步数|提前退出率|定制匹配|纠错/100次加测|纠错分子/加测分母|用量差 V−U|达标|','|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|']
  for x in permodel:
   for g,z in x['groups'].items():
    gap=x['V_minus_U_measurements_per_episode'] if g in ('U','V') else ''
    ok=x['V_U_use_match_within_0_25'] if g in ('U','V') else ''
    lines.append(f"|{x['repeat']}|{g}|{z['mean_return']:.3f}|{z['mean_measurements']:.3f}|{z['mean_messages']:.3f}|{z['mean_steps']:.2f}|{z['strict_early_exit_rate']:.3f}|{z['customized_correct']}/{z['customized_total']} ({z['customized_match_rate']})|{z['wrong_custom_to_correct_per_100_measurements']}|{z['wrong_custom_to_correct_count']}/{z['actual_measurement_total']}|{gap}|{ok}|")
  lines += ['', '## 主要及次要配对比较','','|比较|回报差均值 [95%区间]|加测差/回合|提醒差/回合|','|---|---:|---:|---:|']
  for k,z in contrasts.items():
   r=z['return_ci95'];lines.append(f"|{k}|{r['mean']:.3f} [{r['ci95_low']:.3f}, {r['ci95_high']:.3f}]|{z['measurement_ci95']['mean']:+.3f}|{z['message_ci95']['mean']:+.3f}|")
  lines += ['', '## 阈值匹配与检查','',
   '阈值由开发集加测次数配对，不使用开发回报。跨过3次的相邻粗网格区间按完整区间细搜；没有跨越区间才用局部细搜。所有粗/细候选与逐episode用量记录均保留。冻结阈值文件为 `thresholds_frozen.json`。',
   f"种子复审计 {audit['proposed_count']}个唯一值，历史扫描{audit['historical_distinct_values']}个值、{audit['historical_source_files']}个来源文件，零重叠；smoke通过。实际概率先验/后验裁剪 {clips['prior_clip_count']}/{clips['posterior_clip_count']}。保护文件{protected['protected_file_count']}个，变化{len(protected['changed'])}、缺失{len(protected['missing'])}；Git index和暂存patch未变。耗时{elapsed:.1f}秒。",'',
   '结果只适用于S3A模拟环境和五个冻结模型；不代表真实额外测量、活动或现实获益。', '', '## 复现命令','','```bash',f"MPLCONFIGDIR=/tmp/neurosync_nfuv_mpl PYTHONPYCACHEPREFIX=/tmp/neurosync_nfuv_pyc part2_stepcount/s3a_same_step_measurement/scripts/run_nfuv_matched_use.py --run-id {args.run_id}",'```','',
   '逐回合 `formal_episodes.csv`；逐步 `formal_steps.csv.gz`；逐模型 `checkpoint_summary.csv`；加测分布 `measurement_count_distribution.csv`；候选阈值及逐回合开发计数 `development_threshold_candidates.csv`、`development_threshold_candidate_episodes.csv`。']
  (out/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
  # Recomputed structural final audit.
  audit_checks={'seed_audit_passed':audit['status']=='passed','smoke_passed':readj(out/'smoke_checks.json')['status']=='passed',
   'thresholds_frozen_before_formal':frozen['formal_data_used'] is False,'formal_episodes_3000':len(episodes)==3000,
   'formal_steps_within_horizon':all(0<int(x['steps'])<=51 for x in episodes),'paired_episode_rows_600':len(paired)==NREP*TEST_EP,
   'all_groups_per_model_episode':len(episodes)==NREP*TEST_EP*len(GROUPS),'protection_unchanged':not protected['changed'] and not protected['missing'] and protected['git_index_unchanged'] and protected['staged_patch_unchanged'],
   'model_updates_zero':True,'all_runs_retained':True}
  writej(out/'final_audit.json',{'status':'passed' if all(audit_checks.values()) else 'failed','checks':audit_checks,'protected_file_count':protected['protected_file_count'],'usage_match_by_checkpoint':use,'primary':prim})
  writej(out/'completion.json',{'status':'completed','seed_audit':'passed','smoke':'passed','development_thresholds_frozen':True,'formal_test':'completed','all_checkpoints_and_episodes_retained':True,'training':False})
  print(json.dumps({'run_dir':str(out),'primary_V_minus_U':prim,'usage_match_by_checkpoint':use,'models_within_0_25':summary['models_within_usage_threshold'],'elapsed_seconds':elapsed},ensure_ascii=False))
 except Exception as e:
  writej(out/'failure.json',{'status':'failed_preserved','error_type':type(e).__name__,'error':str(e),'formal_started':(out/'formal_episodes.csv').exists()})
  try:verify_protection(out)
  except Exception as pe:writej(out/'failure_protection_error.json',{'error':str(pe)})
  raise

if __name__=='__main__':main()
