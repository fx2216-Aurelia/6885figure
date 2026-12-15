#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Fresh-pool replication of same-budget U/V extra-reading snapshot selection."""
from __future__ import annotations
import argparse, csv, gzip, hashlib, json, math, os, platform, re, subprocess, sys, time
from pathlib import Path
import numpy as np
from scipy import stats

HERE=Path(__file__).resolve(); TASK=HERE.parents[1]; PART2=TASK.parent; ROOT=PART2.parent
DESIGN=TASK/'outputs/20261212T2335_same_budget_replication_design'
DRAFT=DESIGN/'round3_same_budget_replication_draft.json'
SEED_DRAFT=DESIGN/'seed_manifest_proposed_retry1.csv'
os.environ.setdefault('OMP_NUM_THREADS','1'); os.environ.setdefault('MKL_NUM_THREADS','1'); os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
sys.path[:0]=[str(TASK/'scripts'),str(PART2/'s3a_wait_for_reading'/'scripts'),str(PART2/'s3a_missingness_timing'/'scripts'),str(PART2/'src'),str(PART2/'s3a_dqn_hs_compare'/'src')]
import run_round2_same_budget as r2
import run_round1_same_step as r1
from s1_stepcount.upstream import import_env_class, sha256_of_file, verify_upstream
from s2_stepcount.policies import dqn_fingerprint
from s3_stepcount.views import condition_kwargs

S3=PART2/'configs/s3a.json'; NREP=5; NBATCH=5; NEP=30; NFUT=20; K=5; SIGMA=.4; EPS=1e-6

def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def writej(p,x): Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2,default=r2.json_default)+'\n',encoding='utf-8')
def writecsv(p,rows):
 p=Path(p); p.parent.mkdir(parents=True,exist_ok=True)
 if not rows: p.write_text('',encoding='utf-8'); return
 with p.open('w',newline='',encoding='utf-8') as f:
  w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for x in rows for k in x)),extrasaction='ignore'); w.writeheader(); w.writerows(rows)
def seed_idx(rep,batch,episode): return int(rep)*150+int(batch)*30+int(episode)
def seed_ref(rep,batch,episode): return 1800000000+seed_idx(rep,batch,episode)
def seed_hyp(rep,batch,episode): return 1810000000+seed_idx(rep,batch,episode)
def seed_actual(rep,batch,episode,future): return 1820000000+seed_idx(rep,batch,episode)*20+int(future)
def seed_future(rep,batch,episode,future): return 1830000000+seed_idx(rep,batch,episode)*20+int(future)
def target(ep): return 10 if ep<10 else 25 if ep<20 else 40
def candidate_id(rep,batch,episode): return (int(rep)*5+int(batch))*30+int(episode)
def key_for(rep,batch,episode,t,cksha): return hashlib.sha256(f'r3|{rep}|{batch}|{episode}|{t}|{cksha}'.encode()).hexdigest()
def ci(values): return r2.ci(values)

def historical_seed_audit(out, proposed_rows):
 pat=re.compile(rb'(?<!\d)\d{9,10}(?!\d)'); skip={'.git','.venv','venv','__pycache__','.pytest_cache','node_modules','.next','dist','build'}
 historical=set(); sources=[]; unread=[]
 # Scan repo history outside this task. This avoids counting this task's proposed files as historical.
 for p in ROOT.rglob('*'):
  if not p.is_file() or TASK in p.parents or any(q in skip for q in p.parts): continue
  if p.suffix.lower() not in {'.json','.csv','.jsonl','.md','.py','.yaml','.yml','.txt'}: continue
  try:
   if p.stat().st_size>5_000_000: continue
   vals={int(m) for m in pat.findall(p.read_bytes())}
   if vals: historical.update(vals); sources.append(str(p.relative_to(ROOT)))
  except (OSError,UnicodeError,EOFError) as exc: unread.append({'path':str(p.relative_to(ROOT)),'error':type(exc).__name__})
 # Explicitly recover every previous seed CSV under this task, except this round's proposal/design files.
 current_design=DESIGN.resolve(); invalidated_run=(TASK/'outputs/20261212T2350_same_budget_replication_r3').resolve()
 for p in TASK.rglob('*seed*.csv'):
  if not p.is_file() or current_design in p.parents or invalidated_run in p.parents or out.resolve() in p.parents: continue
  try:
   with p.open(newline='',encoding='utf-8') as f:
    for row in csv.DictReader(f):
     try: historical.add(int(row['seed']))
     except (KeyError,ValueError): pass
  except Exception as exc: unread.append({'path':str(p.relative_to(ROOT)),'error':type(exc).__name__})
 proposed={int(x['seed']) for x in proposed_rows}; overlap=sorted(proposed & historical)
 audit={'status':'passed' if len(proposed)==31504 and len(proposed)==len(proposed_rows) and not overlap and not unread else 'failed',
  'proposed_count':len(proposed_rows),'proposed_unique':len(proposed),'historical_distinct_values_scanned':len(historical),'historical_source_files':len(sources),
  'overlap':overlap,'unreadable_sources':unread,'method':'fresh scan of seed-bearing repository files outside this task plus explicit parse of previous seed CSV manifests inside the task; current retry1 proposal excluded from historical set'}
 writej(out/'seed_history_audit_prerun.json',audit)
 writecsv(out/'seed_manifest.csv',proposed_rows)
 if audit['status']!='passed': raise RuntimeError(f'pre-run seed audit failed; smoke and model loading not started: {audit}')
 return audit

def protected_inventory():
 rels=[
 'part2_stepcount/s3a_same_step_measurement/scripts/run_round2_same_budget.py',
 'part2_stepcount/s3a_same_step_measurement/scripts/audit_round2_same_budget.py',
 'part2_stepcount/s3a_same_step_measurement/scripts/run_round1_same_step.py',
 'part2_stepcount/s3a_same_step_measurement/configs/round2_same_budget_selection_replay_frozen.json',
 'part2_stepcount/s3a_same_step_measurement/configs/round2_same_budget_selection_replay_draft.json',
 'part2_stepcount/configs/s3a.json',
 'part2_stepcount/s3a_same_step_measurement/outputs/20261212T2025_same_budget_selection_r2/REPORT.md',
 'part2_stepcount/s3a_same_step_measurement/outputs/20261212T2025_same_budget_selection_r2/summary.json',
 'part2_stepcount/s3a_same_step_measurement/outputs/20261212T2025_same_budget_selection_r2/checkpoint_summary.csv',
 'part2_stepcount/s3a_same_step_measurement/outputs/20261212T2025_same_budget_selection_r2/snapshot_summary.csv',
 'part2_stepcount/s3a_same_step_measurement/outputs/20261212T2025_same_budget_selection_r2/paired_futures.csv',
 'part2_stepcount/s3a_same_step_measurement/outputs/20261212T2025_same_budget_selection_r2/paired_steps.csv.gz',
 'part2_stepcount/s3a_same_step_measurement/outputs/20261212T2025_same_budget_selection_r2/selection_frozen.json',
 'part2_stepcount/s3a_same_step_measurement/outputs/20261212T2025_same_budget_selection_r2/seed_manifest.csv',
 'part2_stepcount/s3a_same_step_measurement/outputs/20261212T2025_same_budget_selection_r2/final_audit.json',
 'part2_stepcount/s3a_same_step_measurement/outputs/20261212T2335_same_budget_replication_design/PLAN.md',
 'part2_stepcount/s3a_same_step_measurement/outputs/20261212T2335_same_budget_replication_design/round3_same_budget_replication_draft.json',
 'part2_stepcount/s3a_same_step_measurement/outputs/20261212T2335_same_budget_replication_design/seed_manifest_proposed_retry1.csv',
 'part2_stepcount/s3a_same_step_measurement/outputs/20261212T2335_same_budget_replication_design/seed_history_audit_retry1.json']
 rels += [f'part2_stepcount/s3a_p_continuous/outputs/20261212T1905_continuous_p_pilot_retry2/checkpoints/B_continuous_P_r{i}.zip' for i in range(5)]
 return {x:sha(ROOT/x) for x in rels}

def capture_protection(out):
 status=subprocess.run(['git','status','--short'],cwd=ROOT,text=True,capture_output=True,check=True).stdout
 staged=subprocess.run(['git','diff','--cached','--binary'],cwd=ROOT,capture_output=True,check=True).stdout
 before={'git_status_short':status,'git_index_sha256':sha(ROOT/'.git/index'),'staged_patch_sha256':hashlib.sha256(staged).hexdigest(),'protected_sha256':protected_inventory()}
 writej(out/'protection_before.json',before)
 return before

def verify_protection(out):
 before=r2.readj(out/'protection_before.json'); changed=[]; missing=[]
 for rel,h in before['protected_sha256'].items():
  p=ROOT/rel
  if not p.is_file(): missing.append(rel)
  elif sha(p)!=h: changed.append(rel)
 staged=subprocess.run(['git','diff','--cached','--binary'],cwd=ROOT,capture_output=True,check=True).stdout
 status=subprocess.run(['git','status','--short'],cwd=ROOT,text=True,capture_output=True,check=True).stdout
 res={'protected_file_count':len(before['protected_sha256']),'changed':changed,'missing':missing,'git_index_unchanged':sha(ROOT/'.git/index')==before['git_index_sha256'],'staged_patch_unchanged':hashlib.sha256(staged).hexdigest()==before['staged_patch_sha256'],'git_status_short_after':status}
 writej(out/'protection_after.json',res)
 if changed or missing or not res['git_index_unchanged'] or not res['staged_patch_unchanged']: raise RuntimeError(f'protection verification failed: {res}')
 return res

def smoke(cls,kwargs,models,ckmeta,out):
 seeds={'reference':1799000000,'hypothetical':1799000001,'actual_read_reserved':1799000002,'future':1799000003}
 ep,rows,snap=r2.prior.run_reference_episode(cls,kwargs,models[0],ckmeta[0],0,0,seeds['reference'],10)
 if snap is None or int(snap['decision_index'])<1: raise RuntimeError('smoke failed to reach eligible t>=1 snapshot')
 target_row=next(x for x in rows if int(x['step'])==10)
 restore=r2.prior.exact_restore_check(cls,kwargs,snap,target_row)
 obs=r2.prior.b_observation(np.asarray(snap['obs'],dtype=np.float32))
 score,a0,q0,diag=r2.expected_q_gain(models[0],obs,seeds['hypothetical'])
 a,arows=r1.run_branch(cls,kwargs,models[0],snap,seeds['future'],action_override=a0,branch='smoke_A')
 # No actual extra reading is generated in smoke; same P validates replay plumbing and suffix alignment.
 b,brows=r1.run_branch(cls,kwargs,models[0],snap,seeds['future'],action_override=a0,pprime=float(obs[0]),branch='smoke_B_same_P')
 fields=('obs_u','obs_H','obs_D','obs_tau','obs_uH','action','reward_raw','next_u','next_H','next_D','next_tau','next_uH','diag_true_C','diag_P','terminated','termination_reasons','rng0_digest_after_step','rng1_digest_after_step')
 suffix=len(arows)==len(brows) and all(all(arows[i][k]==brows[i][k] for k in fields) for i in range(len(arows)))
 checks=[
  {'name':'candidate_t_at_least_1','passed':int(snap['decision_index'])>=1,'observed':int(snap['decision_index'])},
  {'name':'exact_snapshot_restore','passed':bool(restore['exact']),'evidence':restore},
  {'name':'q_finite_four_actions_and_argmax_matches_predict','passed':len(q0)==4 and np.isfinite(q0).all() and int(np.argmax(q0))==a0,'q':q0,'argmax':int(np.argmax(q0)),'deterministic_action':a0},
  {'name':'V_32_hypothetical_draws_visible_input_only','passed':diag['hypothetical_draws']==32 and math.isfinite(score),'score':score,'draws':diag},
  {'name':'same_first_action_suffix_exact','passed':bool(suffix and a['first_action']==b['first_action']==a0),'rows':len(arows)},
  {'name':'smoke_rng_roles_unique','passed':len(set(seeds.values()))==4,'seeds':seeds},
  {'name':'five_frozen_checkpoints_expected','passed':len(models)==5 and all(tuple(x['observation_shape'])==(5,) and x['action_count']==4 for x in ckmeta),'count':len(models)}]
 writej(out/'smoke_checks.json',{'status':'passed' if all(x['passed'] for x in checks) else 'failed','checks':checks,'actual_read_generated':False,'training':False})
 if not all(x['passed'] for x in checks): raise RuntimeError('smoke failed; formal candidate generation stopped')
 return checks

def is_wrong_custom(action,c): return int(action) in (2,3) and int(action)!=(2+int(c))
def is_correct_custom(action,c): return int(action) in (2,3) and int(action)==(2+int(c))

def summarize_secondary_behavior(paired):
 def truth(x): return bool(x) if isinstance(x,bool) else str(x).strip().lower() in ("true","1","yes")
 by_checkpoint=[]; by_batch=[]
 for rep in range(NREP):
  row={"repeat":rep}
  for selector in ("U","V"):
   selected=[x for x in paired if truth(x[selector+"_selected"]) and int(x["repeat"])==rep]
   if not selected: raise RuntimeError(f"empty selector sample {selector} repeat {rep}")
   row.update({selector+"_paired_futures":len(selected),selector+"_message_delta":float(np.mean([float(x["B_minus_A_messages"]) for x in selected])),
    selector+"_A_strict_early_exit_rate":float(np.mean([truth(x["A_strict_early_exit"]) for x in selected])),
    selector+"_B_strict_early_exit_rate":float(np.mean([truth(x["B_strict_early_exit"]) for x in selected])),
    selector+"_strict_early_exit_rate_delta":float(np.mean([int(truth(x["B_strict_early_exit"]))-int(truth(x["A_strict_early_exit"])) for x in selected]))})
   for batch in range(NBATCH):
    sub=[x for x in selected if int(x["batch"])==batch]
    by_batch.append({"repeat":rep,"batch":batch,"selector":selector,"paired_futures":len(sub),
     "message_delta":float(np.mean([float(x["B_minus_A_messages"]) for x in sub])),
     "A_strict_early_exit_rate":float(np.mean([truth(x["A_strict_early_exit"]) for x in sub])),
     "B_strict_early_exit_rate":float(np.mean([truth(x["B_strict_early_exit"]) for x in sub])),
     "strict_early_exit_rate_delta":float(np.mean([int(truth(x["B_strict_early_exit"]))-int(truth(x["A_strict_early_exit"])) for x in sub]))})
  by_checkpoint.append(row)
 aggregate={}
 for selector in ("U","V"):
  aggregate[selector]={}
  for metric in ("message_delta","strict_early_exit_rate_delta"):
   aggregate[selector][metric]=ci([x[selector+"_"+metric] for x in by_checkpoint])
  aggregate[selector]["paired_futures_total"]=sum(x[selector+"_paired_futures"] for x in by_checkpoint)
 aggregate["by_checkpoint"]=by_checkpoint
 return aggregate,by_batch

def run(args):
 start=time.perf_counter(); out=TASK/'outputs'/args.run_id
 if out.exists(): raise FileExistsError(f'refuse to overwrite output directory: {out}')
 out.mkdir(parents=True,exist_ok=False)
 try:
  cfg=r2.readj(DRAFT); seed_rows=list(csv.DictReader(SEED_DRAFT.open(newline='',encoding='utf-8')))
  seed_audit=historical_seed_audit(out,seed_rows)
  frozen=cfg.copy(); frozen['status']='confirmed_frozen_for_smoke_and_formal_replication'; frozen['run_id']=args.run_id; frozen['user_authorization']='confirmed: pre-run seed audit, smoke, freeze all U/V rosters, then formal paired replay'; frozen['seed_plan']['audit_status']='passed_at_run_start'
  writej(out/'frozen_config.json',frozen)
  protection=capture_protection(out)
  s3=r2.readj(S3); kwargs=condition_kwargs(s3,'P_medium_noise')
  if kwargs.get('sigma')!=SIGMA or kwargs.get('n_version')!=0: raise RuntimeError('S3A environment configuration mismatch')
  upstream=verify_upstream(s3['upstream'])
  if not (upstream.get('commit_matches') and upstream.get('worktree_clean') and upstream.get('sha256_matches')): raise RuntimeError(f'upstream verification failed: {upstream}')
  cls=import_env_class(s3['upstream']); ckmeta,models=r2.prior.checkpoint_manifest()
  if len(models)!=NREP or any(tuple(x['observation_shape'])!=(5,) or x['action_count']!=4 for x in ckmeta): raise RuntimeError('checkpoint manifest mismatch')
  writej(out/'checkpoint_manifest.json',{'checkpoints':ckmeta,'source_run':str(r2.prior.B_RUN.relative_to(ROOT))})
  checks=smoke(cls,kwargs,models,ckmeta,out)
  writej(out/'smoke_complete.json',{'passed':True,'formal_candidate_generation_after_smoke':True,'actual_read_generated':False})
  # Reference candidates and Q scores; nothing in this stage creates actual extra reads or outcome replays.
  reference_eps=[]; reference_steps=[]; snapshots=[]; candidates=[]; row_lookup={}; retention=[]
  for rep,model in enumerate(models):
   start_fp=dqn_fingerprint(model)
   for batch in range(NBATCH):
    reached={10:0,25:0,40:0}; ncan=0
    for epnum in range(NEP):
     t=target(epnum); ep,rows,snap=r2.prior.run_reference_episode(cls,kwargs,model,ckmeta[rep],rep,epnum,seed_ref(rep,batch,epnum),t)
     ep['batch']=batch; ep['model']=rep; reference_eps.append(ep)
     for row in rows:
      row['batch']=batch; row['model']=rep; reference_steps.append(row); row_lookup[(rep,batch,epnum,int(row['step']))]=row
     if snap is None: continue
     snap['batch']=batch; snap['model']=rep; snapshots.append(snap); reached[t]+=1; ncan+=1
     obs=r2.prior.b_observation(np.asarray(snap['obs'],dtype=np.float32)); p=float(obs[0]); cid=candidate_id(rep,batch,epnum)
     score,a0,q0,diag=r2.expected_q_gain(model,obs,seed_hyp(rep,batch,epnum))
     cand={'candidate_id':cid,'repeat':rep,'model':rep,'batch':batch,'episode':epnum,'target_t':t,'candidate_key':key_for(rep,batch,epnum,t,ckmeta[rep]['sha256']),
      'snapshot_sha256_full':snap['snapshot_sha256_full'],'P':p,'u_distance':abs(p-.5),'V_expected_Q_gain':score,'base_action':a0,'base_Q_values':q0,
      'hypothetical_seed':seed_hyp(rep,batch,epnum),'hypothetical_draws':diag['hypothetical_draws'],'hypothetical_prior_clips':diag['prior_clips'],'hypothetical_posterior_clips':diag['posterior_clips'],'B_observation':obs.tolist()}
     candidates.append(cand)
    retention.append({'repeat':rep,'batch':batch,'reference_episodes':NEP,'candidate_count':ncan,'unreached':NEP-ncan,'reached_t10':reached[10],'reached_t25':reached[25],'reached_t40':reached[40]})
   if dqn_fingerprint(model)!=start_fp: raise RuntimeError(f'frozen checkpoint changed during candidate generation model={rep}')
  if not candidates or any(not any(x['repeat']==r and x['batch']==b for x in candidates) for r in range(NREP) for b in range(NBATCH)): raise RuntimeError('candidate pool empty; five-model estimate incomplete')
  restores=[]
  for snap in snapshots:
   k=(int(snap['repeat']),int(snap['batch']),int(snap['episode']),int(snap['decision_index']))
   chk=r2.prior.exact_restore_check(cls,kwargs,snap,row_lookup[k]); restores.append({'repeat':k[0],'batch':k[1],'episode':k[2],'target_t':k[3],**chk})
   if not chk['exact']: raise RuntimeError(f'formal snapshot restore failed: {k}')
  writecsv(out/'reference_episodes.csv',reference_eps); r2.prior.write_gz(out/'reference_steps.csv.gz',reference_steps); r2.prior.dump_jsonl_gz(out/'candidate_snapshots.jsonl.gz',snapshots)
  writecsv(out/'pool_coverage.csv',retention); writecsv(out/'snapshot_restore_checks.csv',restores)
  # All 25 selection lists are frozen and hashed before any formal actual reading is sampled.
  scored=[]; selection={}
  for rep in range(NREP):
   for batch in range(NBATCH):
    pool=[x for x in candidates if x['repeat']==rep and x['batch']==batch]; k=min(K,len(pool))
    u=sorted(pool,key=lambda x:(x['u_distance'],x['candidate_key']))[:k]
    v=sorted(pool,key=lambda x:(-x['V_expected_Q_gain'],x['candidate_key']))[:k]
    us=[int(x['candidate_id']) for x in u]; vs=[int(x['candidate_id']) for x in v]
    selection[f'{rep}:{batch}']={'repeat':rep,'batch':batch,'candidate_count':len(pool),'k':k,'unreached':NEP-len(pool),'U_candidate_ids':us,'V_candidate_ids':vs,'overlap_candidate_ids':sorted(set(us)&set(vs))}
    for x in pool: scored.append({**x,'U_selected':x in u,'V_selected':x in v})
  writecsv(out/'candidate_scores.csv',scored)
  frozen_sel={'status':'frozen_before_any_formal_actual_reads_or_outcome_replays','run_id':args.run_id,'candidate_scores_sha256':sha(out/'candidate_scores.csv'),'candidate_count':len(candidates),'pool_count':NREP*NBATCH,'pools':selection,'actual_reading_generated':False}
  writej(out/'selection_frozen.json',frozen_sel); selection_hash=sha(out/'selection_frozen.json'); (out/'selection_frozen.sha256').write_text(selection_hash+'  selection_frozen.json\n')
  if sha(out/'selection_frozen.json')!=selection_hash: raise RuntimeError('selection hash mismatch')
  # Formal read/replay starts only after all U/V pools are frozen.
  snaps_by_id={candidate_id(s['repeat'],s['batch'],s['episode']):s for s in snapshots}; can_by_id={int(x['candidate_id']):x for x in candidates}
  selected=sorted({cid for block in selection.values() for name in ('U_candidate_ids','V_candidate_ids') for cid in block[name]})
  paired=[]; step_fields=['candidate_id','repeat','batch','episode','target_t','future','branch','decision_index','first_decision','raw_P','effective_P','P_prime','y2','B_policy_observation','action','reward_raw','cumulative_return_from_t','diag_true_C','diag_P','terminated','termination_reasons','rng0_digest_after_step','rng1_digest_after_step']
  with gzip.open(out/'paired_steps.csv.gz','wt',newline='',encoding='utf-8') as f:
   writer=csv.DictWriter(f,fieldnames=step_fields,extrasaction='ignore'); writer.writeheader()
   for cid in selected:
    snap=snaps_by_id[cid]; can=can_by_id[cid]; rep=int(can['repeat']); batch=int(can['batch']); epnum=int(can['episode']); t=int(can['target_t']); model=models[rep]
    for fut in range(NFUT):
     es=seed_future(rep,batch,epnum,fut); rs=seed_actual(rep,batch,epnum,fut)
     if es==rs: raise RuntimeError('actual read and future environment seed collision')
     y=float(int(snap['C'])+np.random.default_rng(rs).normal(0,SIGMA)); pp,upd=r1.update_probability(float(can['P']),y,EPS)
     a,arows=r1.run_branch(cls,kwargs,model,snap,es,branch='A_no_extra_read')
     b,brows=r1.run_branch(cls,kwargs,model,snap,es,pprime=float(pp),y2=y,branch='B_extra_read')
     common=min(len(arows),len(brows))
     for i in range(common):
      if any(arows[i][k]!=brows[i][k] for k in ('diag_true_C','diag_P','rng0_digest_after_step','rng1_digest_after_step')): raise RuntimeError(f'paired future mismatch candidate={cid}, future={fut}, step={i}')
     same_exact=False
     if a['first_action']==b['first_action']:
      fields=('obs_u','obs_H','obs_D','obs_tau','obs_uH','action','reward_raw','next_u','next_H','next_D','next_tau','next_uH','diag_true_C','diag_P','terminated','termination_reasons','rng0_digest_after_step','rng1_digest_after_step')
      same_exact=len(arows)==len(brows) and all(all(arows[i][k]==brows[i][k] for k in fields) for i in range(len(arows)))
      if not same_exact: raise RuntimeError('identical first action did not yield identical suffix')
     for row in arows: writer.writerow({**row,'candidate_id':cid,'batch':batch})
     for row in brows: writer.writerow({**row,'candidate_id':cid,'batch':batch})
     c=int(snap['C']); aa=int(a['first_action']); ba=int(b['first_action'])
     transition='wrong_custom_to_correct_custom' if is_wrong_custom(aa,c) and is_correct_custom(ba,c) else 'wrong_custom_to_wait' if is_wrong_custom(aa,c) and ba==0 else 'correct_custom_to_wrong_custom' if is_correct_custom(aa,c) and is_wrong_custom(ba,c) else 'other'
     paired.append({'candidate_id':cid,'repeat':rep,'batch':batch,'episode':epnum,'target_t':t,'future':fut,'env_seed':es,'actual_read_seed':rs,'C_at_t':c,'P_original':can['P'],**upd,
      'U_selected':any(cid in selection[f'{rep}:{bb}']['U_candidate_ids'] for bb in range(NBATCH)),'V_selected':any(cid in selection[f'{rep}:{bb}']['V_candidate_ids'] for bb in range(NBATCH)),
      'A_first_action':aa,'B_first_action':ba,'action_transition':r1.action_transition(aa,ba),'custom_transition':transition,'A_baseline_wrong_custom':is_wrong_custom(aa,c),'A_baseline_correct_custom':is_correct_custom(aa,c),
      'A_return_raw':a['return_raw'],'B_return_raw':b['return_raw'],'B_minus_A_return_raw':b['return_raw']-a['return_raw'],'A_messages':a['n_messages'],'B_messages':b['n_messages'],'B_minus_A_messages':b['n_messages']-a['n_messages'],
      'A_customized':a['n_customized'],'B_customized':b['n_customized'],'A_customized_correct':a['n_customized_correct'],'B_customized_correct':b['n_customized_correct'],
      'A_strict_early_exit':a['strict_early_exit'],'B_strict_early_exit':b['strict_early_exit'],'A_steps_from_t':a['steps_from_t'],'B_steps_from_t':b['steps_from_t'],'same_action_suffix_exact':same_exact,'shared_external_prefix_steps':common})
  if sha(out/'selection_frozen.json')!=selection_hash: raise RuntimeError('frozen selection changed during formal replay')
  writecsv(out/'paired_futures.csv',paired)
  # Per selected snapshot summaries, preserve all futures including unchanged/negative returns.
  snaprows=[]
  for cid in selected:
   rr=[x for x in paired if int(x['candidate_id'])==cid]; can=can_by_id[cid]; rep=int(can['repeat']); batch=int(can['batch'])
   snaprows.append({'candidate_id':cid,'repeat':rep,'batch':batch,'episode':can['episode'],'target_t':can['target_t'],'P':can['P'],'u_distance':can['u_distance'],'V_expected_Q_gain':can['V_expected_Q_gain'],
    'U_selected':any(cid in selection[f'{rep}:{bb}']['U_candidate_ids'] for bb in range(NBATCH)),'V_selected':any(cid in selection[f'{rep}:{bb}']['V_candidate_ids'] for bb in range(NBATCH)),'n_futures':len(rr),
    'mean_A_return_raw':float(np.mean([x['A_return_raw'] for x in rr])),'mean_B_return_raw':float(np.mean([x['B_return_raw'] for x in rr])),'mean_B_minus_A_return_raw':float(np.mean([x['B_minus_A_return_raw'] for x in rr])),
    'mean_B_minus_A_messages':float(np.mean([x['B_minus_A_messages'] for x in rr])),'action_change_rate':float(np.mean([x['A_first_action']!=x['B_first_action'] for x in rr])),'negative_return_pair_count':sum(x['B_minus_A_return_raw']<0 for x in rr),'unchanged_action_pair_count':sum(x['A_first_action']==x['B_first_action'] for x in rr)})
  writecsv(out/'snapshot_summary.csv',snaprows)
  batchrows=[]
  for rep in range(NREP):
   for batch in range(NBATCH):
    block=selection[f'{rep}:{batch}']; u=[x for x in snaprows if x['repeat']==rep and x['batch']==batch and x['U_selected']]; v=[x for x in snaprows if x['repeat']==rep and x['batch']==batch and x['V_selected']]
    um=float(np.mean([x['mean_B_minus_A_return_raw'] for x in u])); vm=float(np.mean([x['mean_B_minus_A_return_raw'] for x in v]))
    batchrows.append({'repeat':rep,'batch':batch,'candidate_count':block['candidate_count'],'k':block['k'],'overlap_count':len(block['overlap_candidate_ids']),'U_B_minus_A':um,'V_B_minus_A':vm,'V_minus_U':vm-um,
      'U_action_changed_snapshots':sum(x['action_change_rate']>0 for x in u),'V_action_changed_snapshots':sum(x['action_change_rate']>0 for x in v),'U_message_change':float(np.mean([np.mean([p['B_minus_A_messages'] for p in paired if p['candidate_id']==x['candidate_id']]) for x in u])),'V_message_change':float(np.mean([np.mean([p['B_minus_A_messages'] for p in paired if p['candidate_id']==x['candidate_id']]) for x in v]))})
  writecsv(out/'batch_summary.csv',batchrows)
  modelrows=[]
  for rep in range(NREP):
   br=[x for x in batchrows if x['repeat']==rep]
   modelrows.append({'repeat':rep,'candidate_count':sum(x['candidate_count'] for x in br),'mean_U_B_minus_A':float(np.mean([x['U_B_minus_A'] for x in br])),'mean_V_B_minus_A':float(np.mean([x['V_B_minus_A'] for x in br])),'mean_V_minus_U':float(np.mean([x['V_minus_U'] for x in br])),'total_U_V_overlap':sum(x['overlap_count'] for x in br),'mean_U_message_change':float(np.mean([x['U_message_change'] for x in br])),'mean_V_message_change':float(np.mean([x['V_message_change'] for x in br])),'checkpoint_sha256':ckmeta[rep]['sha256']})
  writecsv(out/'checkpoint_summary.csv',modelrows)
  # Transition counts are reported within U and V selector-specific selected case sets.
  corrections={}
  for label in ('U','V'):
   rows=[x for x in paired if x[label+'_selected']]; wrong=[x for x in rows if x['A_baseline_wrong_custom']]; correct=[x for x in rows if x['A_baseline_correct_custom']]
   nfix=sum(x['custom_transition']=='wrong_custom_to_correct_custom' for x in rows); nwait=sum(x['custom_transition']=='wrong_custom_to_wait' for x in rows); nbreak=sum(x['custom_transition']=='correct_custom_to_wrong_custom' for x in rows)
   corrections[label]={'selected_snapshot_future_pairs':len(rows),'wrong_custom_to_correct_custom':{'count':nfix,'denominator_baseline_wrong_custom':len(wrong),'rate_conditional':nfix/len(wrong) if wrong else None,'per_100_extra_read_pairs':100*nfix/len(rows) if rows else None},
    'wrong_custom_to_wait':{'count':nwait,'denominator_baseline_wrong_custom':len(wrong),'rate_conditional':nwait/len(wrong) if wrong else None},
    'correct_custom_to_wrong_custom':{'count':nbreak,'denominator_baseline_correct_custom':len(correct),'rate_conditional':nbreak/len(correct) if correct else None}}
  model_effects={}
  for key in ('mean_V_minus_U','mean_U_B_minus_A','mean_V_B_minus_A'):
   val=[x[key] for x in modelrows]; model_effects[key]=ci(val)
  overlap_total=sum(x['overlap_count'] for x in batchrows)
  # Contribution audit: selector-specific snapshot effects and share of positive mass in top five.
  concentration={}
  for label in ('U','V'):
   rr=[x for x in snaprows if x[label+'_selected']]; ordered=sorted(rr,key=lambda x:x['mean_B_minus_A_return_raw'],reverse=True); positive=sum(max(0,x['mean_B_minus_A_return_raw']) for x in rr)
   concentration[label]={'selected_snapshot_count':len(rr),'positive_effect_sum':positive,'top5_positive_contributors':[{k:x[k] for k in ('repeat','batch','episode','target_t','mean_B_minus_A_return_raw','U_selected','V_selected')} for x in ordered[:5]],'top5_share_of_positive_effect':sum(max(0,x['mean_B_minus_A_return_raw']) for x in ordered[:5])/positive if positive else None,'bottom5_contributors':[{k:x[k] for k in ('repeat','batch','episode','target_t','mean_B_minus_A_return_raw')} for x in ordered[-5:]]}
  summary={'statistical_unit':'five frozen checkpoint models; five batches averaged within model, snapshots/futures nested','checkpoint_effects':modelrows,'checkpoint_level_ci95':model_effects,'batch_rows':batchrows,'U_V_overlap_total_across_batches':overlap_total,'candidate_snapshots':len(candidates),'unique_selected_snapshots':len(selected),'actual_read_paired_futures':len(paired),'actual_read_updates':len(paired),'correction_diagnostics':corrections,'contribution_concentration':concentration,'all_selected_pairs_included':True,'selection_frozen_sha256':selection_hash,'training_steps':0,'model_updates':0}
  writej(out/'summary.json',summary)
  secondary,behavior_batches=summarize_secondary_behavior(paired); summary['secondary_behavior']=secondary
  writecsv(out/'behavior_by_checkpoint.csv',secondary['by_checkpoint']); writecsv(out/'behavior_by_batch.csv',behavior_batches); writej(out/'summary.json',summary)
  clips={'updates':len(paired),'prior_clip_count':sum(bool(x['P_prior_clip']) for x in paired),'posterior_clip_count':sum(bool(x['P_prime_clip']) for x in paired),'epsilon':EPS,'hypothetical_clip_counts_separate_in_candidate_scores':True}; writej(out/'probability_clip_counts.json',clips)
  if sha(out/'selection_frozen.json')!=selection_hash: raise RuntimeError('frozen selection hash changed')
  if any(dqn_fingerprint(models[i])!=ckmeta[i]['fingerprint'] for i in range(NREP)): raise RuntimeError('frozen model fingerprint changed')
  elapsed=time.perf_counter()-start
  writej(out/'runtime_manifest.json',{'python':platform.python_version(),'numpy':np.__version__,'torch':r2.torch.__version__,'runner_sha256':sha(HERE),'frozen_config_sha256':sha(out/'frozen_config.json'),'checkpoint_sha256':[x['sha256'] for x in ckmeta],'upstream_verification':upstream,'training_steps':0,'model_updates':0,'elapsed_seconds':elapsed,'selection_frozen_before_actual_reads':True,'seed_audit_status':seed_audit['status']})
  finalprotection=verify_protection(out)
  report=make_report(out,summary,seed_audit,clips,finalprotection,elapsed)
  (out/'REPORT.md').write_text(report,encoding='utf-8')
  audit_checks={'seed_audit_passed':seed_audit['status']=='passed' and not seed_audit['overlap'],'smoke_passed':r2.readj(out/'smoke_checks.json')['status']=='passed','25_UV_pools_frozen_before_reads':len(selection)==25 and frozen_sel['status']=='frozen_before_any_formal_actual_reads_or_outcome_replays','selection_hash_matches':sha(out/'selection_frozen.json')==selection_hash,'all_pools_select_k_for_both':all(len(v['U_candidate_ids'])==v['k']==len(v['V_candidate_ids'])==min(K,v['candidate_count']) for v in selection.values()),'paired_futures_match_unique_snapshots_x20':len(paired)==len(selected)*NFUT,'protected_and_staged_state_unchanged':not finalprotection['changed'] and not finalprotection['missing'] and finalprotection['git_index_unchanged'] and finalprotection['staged_patch_unchanged'],'no_training_or_updates':True}
  writej(out/'final_audit.json',{'status':'passed' if all(audit_checks.values()) else 'failed','checks':audit_checks,'protected_file_count':finalprotection['protected_file_count'],'candidate_count':len(candidates),'unique_selected_snapshots':len(selected),'paired_future_count':len(paired),'checkpoint_level_results':modelrows,'primary_cis':model_effects})
  writej(out/'completion.json',{'status':'completed','seed_audit_passed':True,'smoke_passed':True,'formal_rosters_frozen_before_reads':True,'formal_replay_completed':True,'full_round_N_F_U_V_run':False,'protection':finalprotection})
  print(json.dumps({'run_dir':str(out),'primary':model_effects['mean_V_minus_U'],'U_B_minus_A':model_effects['mean_U_B_minus_A'],'V_B_minus_A':model_effects['mean_V_B_minus_A'],'correction_diagnostics':corrections,'protected_file_count':finalprotection['protected_file_count'],'elapsed_seconds':elapsed},ensure_ascii=False))
 except Exception as exc:
  writej(out/'failure.json',{'status':'failed_preserved','run_id':args.run_id,'error_type':type(exc).__name__,'error':str(exc),'formal_selection_frozen':(out/'selection_frozen.json').is_file()})
  try: verify_protection(out)
  except Exception as audit_exc: writej(out/'failure_protection_audit_error.json',{'error_type':type(audit_exc).__name__,'error':str(audit_exc)})
  raise

def make_report(out,s,audit,clips,protection,elapsed):
 def fm(x): return f"{x['mean']:.3f} [{x['ci95_low']:.3f}, {x['ci95_high']:.3f}]"
 z=s['checkpoint_level_ci95']; c=s['correction_diagnostics']
 lines=[f'# 第三轮同预算快照复现（{out.name}）','',f"主结果 V−U：{fm(z['mean_V_minus_U'])} 模拟步（五个冻结模型，df=4）。",f"U 的加测−不加测 B−A：{fm(z['mean_U_B_minus_A'])}。",f"V 的加测−不加测 B−A：{fm(z['mean_V_B_minus_A'])}。",'', '## 每个模型与批次','', '|模型|批次|候选数|k|U/V重叠|U B−A|V B−A|V−U|','|---:|---:|---:|---:|---:|---:|---:|---:|']
 for x in s['batch_rows']: lines.append(f"|{x['repeat']}|{x['batch']}|{x['candidate_count']}|{x['k']}|{x['overlap_count']}|{x['U_B_minus_A']:.3f}|{x['V_B_minus_A']:.3f}|{x['V_minus_U']:.3f}|")
 lines += ['', '## 五个模型的平均效应','','|模型|U B−A|V B−A|V−U|','|---:|---:|---:|---:|']
 for x in s['checkpoint_effects']: lines.append(f"|{x['repeat']}|{x['mean_U_B_minus_A']:.3f}|{x['mean_V_B_minus_A']:.3f}|{x['mean_V_minus_U']:.3f}|")
 lines += ['', '## 定制提醒纠正', '', '每100次加测配对纠正错误定制次数以入选快照×实际读数未来为单位；并列出基线错误定制分母。真实 C 仅用于事后匹配判断。','']
 for label in ('U','V'):
  x=c[label]; a=x['wrong_custom_to_correct_custom']; b=x['wrong_custom_to_wait']; d=x['correct_custom_to_wrong_custom']
  lines.append(f"- {label}：错误定制→正确 {a['count']}/{a['denominator_baseline_wrong_custom']} 个基线错误定制案例；每100次加测配对纠正 {a['per_100_extra_read_pairs']:.3f} 次（入选配对分母 {x['selected_snapshot_future_pairs']}）。错误定制→等待 {b['count']}/{b['denominator_baseline_wrong_custom']}；正确定制→错误 {d['count']}/{d['denominator_baseline_correct_custom']}。")
 lines += ['', '## 提醒数量与严格提前退出变化','','以下为加测分支 B 减不加测分支 A，按五个 checkpoint 汇总；各模型值见 behavior_by_checkpoint.csv。']
 for label in ('U','V'):
  x=s['secondary_behavior'][label]; md=x['message_delta']; ed=x['strict_early_exit_rate_delta']
  lines.append(f"- {label}：消息变化 {md['mean']:+.4f}/回放回合，95%区间 [{md['ci95_low']:+.4f},{md['ci95_high']:+.4f}]；严格提前退出率变化 {ed['mean']:+.4f}，95%区间 [{ed['ci95_low']:+.4f},{ed['ci95_high']:+.4f}]。")
 lines += ['', '## 收益是否集中在少数快照','','前五个正向快照贡献占所选快照正向收益总和的比例：U {:.1%}，V {:.1%}。贡献最大的快照和负向尾部见 summary.json 的 contribution_concentration。'.format(s['contribution_concentration']['U']['top5_share_of_positive_effect'],s['contribution_concentration']['V']['top5_share_of_positive_effect'])]
 top=s['contribution_concentration']['V']['top5_positive_contributors']; lines += ['', 'V 选中快照中 B−A 最大的五项：', '', '|模型|批次|回合|目标步|平均 B−A|', '|---:|---:|---:|---:|---:|']
 for x in top: lines.append(f"|{x['repeat']}|{x['batch']}|{x['episode']}|{x['target_t']}|{x['mean_B_minus_A_return_raw']:.3f}|")
 if out.name=='20261213T0015_same_budget_replication_r3_retry1': lines += ['', '## 运行审计补充','','首次启动因发现种子扫描正则缺陷而中断，保留在 outputs/20261212T2350_same_budget_replication_r3/；该运行的 smoke、名单和部分逐步日志均排除。修正后重审计 retry1 种子并通过，正式运行重用同一预定种子清单作确定性重跑；没有合并中断运行数据。']
 lines += ['', '## 检查与保护', '',f"Smoke 通过；正式候选 {s['candidate_snapshots']}，唯一入选快照 {s['unique_selected_snapshots']}，正式加测配对 {s['actual_read_paired_futures']}。选择清单哈希 {s['selection_frozen_sha256']}；实际概率裁剪 {clips['prior_clip_count']}/{clips['updates']}（先验）、{clips['posterior_clip_count']}/{clips['updates']}（后验）。",f"种子重审计：{audit['status']}，拟用{audit['proposed_unique']}个唯一种子，与{audit['historical_distinct_values_scanned']}个历史值无重叠；扫描来源文件{audit['historical_source_files']}个。",f"运行前实际保护清单共{protection['protected_file_count']}个文件；运行后变化 {len(protection['changed'])} 个、缺失 {len(protection['missing'])} 个；Git index 与暂存 patch 未变。耗时 {elapsed:.1f}秒。",'','## 解释边界','','统计单位是五个冻结 DQN 模型；五批在模型内平均，不能把快照或未来当独立模型重复。结果只适用于 S3A 模拟器、当前假设的额外读数模型与冻结 checkpoint。没有训练或更新模型。完整回合 N/F/U/V 比较仍是草案，未运行。','', '## 复现命令','','```bash',f"MPLCONFIGDIR=/tmp/neurosync_same_step_mpl PYTHONPYCACHEPREFIX=/tmp/neurosync_same_step_pyc part2_stepcount/s2_env/.venv/bin/python part2_stepcount/s3a_same_step_measurement/scripts/run_round3_same_budget_replication.py --run-id {out.name}",'```','','逐对结果 `paired_futures.csv`；逐步日志 `paired_steps.csv.gz`；逐快照 `snapshot_summary.csv`；逐批次 `batch_summary.csv`；逐模型补充 `behavior_by_checkpoint.csv`、`behavior_by_batch.csv`；模型汇总 `checkpoint_summary.csv`；冻结名单 `selection_frozen.json`.']
 return '\n'.join(lines)+'\n'

def main():
 ap=argparse.ArgumentParser(); ap.add_argument('--run-id',default='20261212T2350_same_budget_replication_r3'); args=ap.parse_args(); run(args)
if __name__=='__main__': main()
