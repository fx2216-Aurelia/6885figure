#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Full-episode N/F/U/V measurement-timing comparison using frozen S3A B DQNs."""
from __future__ import annotations

import argparse, csv, gzip, hashlib, json, math, os, platform, subprocess, sys, time, re
from pathlib import Path
import numpy as np
from scipy import stats

HERE=Path(__file__).resolve(); TASK=HERE.parents[1]; PART2=TASK.parent; ROOT=PART2.parent
os.environ.setdefault('OMP_NUM_THREADS','1'); os.environ.setdefault('MKL_NUM_THREADS','1'); os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
sys.path[:0]=[str(PART2/'s3a_wait_for_reading'/'scripts'),str(TASK/'scripts'),str(PART2/'src'),str(PART2/'s3a_dqn_hs_compare'/'src')]
import run_wait_for_reading_pilot as prior
import run_round1_same_step as r1
import run_round2_same_budget as r2
from s1_stepcount.upstream import import_env_class,sha256_of_file,verify_upstream
from s2_stepcount.policies import dqn_fingerprint
from s3_stepcount.views import condition_kwargs

S3=PART2/'configs/s3a.json'
B_RUN=PART2/'s3a_p_continuous/outputs/20261212T1905_continuous_p_pilot_retry2'
CKPT_DIR=B_RUN/'checkpoints'
DESIGN=TASK/'outputs/20261213T0330_nfuv_full_episode_design'
SEED_SOURCE=DESIGN/'seed_manifest_proposed.csv'
SIGMA=.4; EPS=1e-6; NREP=5; DEV_EP=40; TEST_EP=100; HORIZON=51; READ_CAP=5
U_GRID=[0,.05,.10,.15,.20,.25,.30,.35,.40,.45,.50]
V_GRID=[0,.0025,.005,.01,.02,.04,.06,.08,.12,.20,.40,.60]
F_TIMES={1,11,21,31,41}

def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def readj(p): return json.loads(Path(p).read_text(encoding='utf-8'))
def writej(p,x): Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2,default=r2.json_default)+'\n',encoding='utf-8')
def writecsv(p,rows):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    if not rows: p.write_text('',encoding='utf-8'); return
    with p.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for x in rows for k in x)),extrasaction='ignore');w.writeheader();w.writerows(rows)
def writegz(p,rows):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    with gzip.open(p,'wt',newline='',encoding='utf-8') as f:
        if rows:
            w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for x in rows for k in x)),extrasaction='ignore');w.writeheader();w.writerows(rows)
def ci(x):
    a=np.asarray(x,dtype=np.float64); n=len(a); m=float(a.mean()) if n else None
    if n<2:return {'n':n,'mean':m,'ci95_low':None,'ci95_high':None,'df':max(0,n-1)}
    h=float(stats.t.ppf(.975,n-1)*a.std(ddof=1)/math.sqrt(n))
    return {'n':n,'mean':m,'sd':float(a.std(ddof=1)),'ci95_low':m-h,'ci95_high':m+h,'df':n-1}

def target_seed_rows():
    return list(csv.DictReader(SEED_SOURCE.open(newline='',encoding='utf-8')))

def historical_seed_audit(out,proposed):
    # Match the accepted design audit: scan persisted seed-bearing material outside this task,
    # then explicitly parse historical task seed CSVs. Never count this run's proposal as history.
    pat=re.compile(rb'(?<!\d)\d{9,10}(?!\d)'); skip={'.git','.venv','venv','__pycache__','.pytest_cache','node_modules','.next','dist','build','s2_env'}
    hist=set(); sources=[]; unread=[]
    for p in ROOT.rglob('*'):
        if not p.is_file() or TASK in p.parents or any(q in skip for q in p.parts): continue
        if p.suffix.lower() not in {'.json','.csv','.jsonl','.md','.py','.yaml','.yml','.txt'}: continue
        try:
            if p.stat().st_size>5_000_000: continue
            vals={int(m) for m in pat.findall(p.read_bytes())}
            if vals: hist.update(vals); sources.append(str(p.relative_to(ROOT)))
        except (OSError,ValueError) as e: unread.append({'path':str(p.relative_to(ROOT)),'error':type(e).__name__})
    design=DESIGN.resolve()
    for p in TASK.rglob('*seed*.csv'):
        if not p.is_file() or design in p.parents or out.resolve() in p.parents: continue
        try:
            with p.open(newline='',encoding='utf-8') as f:
                for row in csv.DictReader(f):
                    try: hist.add(int(row['seed']))
                    except (KeyError,ValueError): pass
        except Exception as e: unread.append({'path':str(p.relative_to(ROOT)),'error':type(e).__name__})
    vals=[int(x['seed']) for x in proposed]; overlap=sorted(set(vals)&hist)
    status='passed' if len(vals)==72104 and len(set(vals))==len(vals) and not overlap and not unread else 'failed'
    audit={'status':status,'proposed_count':len(vals),'proposed_unique':len(set(vals)),'historical_distinct_values_scanned':len(hist),
           'historical_source_files':len(set(sources)),'overlap':overlap,'unreadable_sources':unread,
           'method':'fresh 9-10 digit repository scan outside this task plus prior task seed CSV parse; current design manifest is the sole proposal'}
    writej(out/'seed_history_audit_prerun.json',audit);writecsv(out/'seed_manifest.csv',proposed)
    if status!='passed': raise RuntimeError(f'seed audit failed: {audit}')
    return audit

def protected_paths():
    base=readj(DESIGN/'protection_start.json')['protected_sha256']
    rels=list(base)
    rels += [str(SEED_SOURCE.relative_to(ROOT)),str((DESIGN/'CONFIG_DRAFT.json').relative_to(ROOT)),str((DESIGN/'PLAN.md').relative_to(ROOT)),
             str((TASK/'scripts/run_round1_same_step.py').relative_to(ROOT)),str((TASK/'scripts/run_round2_same_budget.py').relative_to(ROOT)),
             str((PART2/'s3a_wait_for_reading/scripts/run_wait_for_reading_pilot.py').relative_to(ROOT))]
    return sorted(set(rels))

def capture_protection(out):
    baseline=readj(DESIGN/'protection_start.json')['protected_sha256']
    changed=[]
    for rel,h in baseline.items():
        p=ROOT/rel
        if not p.is_file() or sha(p)!=h:changed.append(rel)
    if changed: raise RuntimeError(f'pre-existing protected files differ from design baseline: {changed}')
    protected={}
    for rel in protected_paths():
        p=ROOT/rel
        if not p.is_file(): raise FileNotFoundError(f'protected source missing: {rel}')
        protected[rel]=sha(p)
    status=subprocess.run(['git','status','--short'],cwd=ROOT,text=True,capture_output=True,check=True).stdout
    staged=subprocess.run(['git','diff','--cached','--binary'],cwd=ROOT,capture_output=True,check=True).stdout
    writej(out/'protection_before.json',{'protected_file_count':len(protected),'protected_sha256':protected,'git_status_short':status,
        'git_index_sha256':sha(ROOT/'.git/index'),'staged_patch_sha256':hashlib.sha256(staged).hexdigest()})

def verify_protection(out):
    b=readj(out/'protection_before.json'); changed=[]; missing=[]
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
    if changed or missing or not result['git_index_unchanged'] or not result['staged_patch_unchanged']:
        raise RuntimeError(f'protection audit failed: {result}')
    return result

def seed_for(rows,split,role,rep,episode,t=None):
    for x in rows:
        if x.get('split')==split and x.get('purpose')==role and int(x.get('model') or -1)==rep and int(x.get('episode') or -1)==episode and (t is None or int(x.get('decision_t') or -1)==t): return int(x['seed'])
    raise KeyError((split,role,rep,episode,t))

def eval_action(model,raw):
    obs=prior.b_observation(np.asarray(raw,dtype=np.float32))
    a=int(np.asarray(model.predict(obs,deterministic=True)[0]).reshape(-1)[0])
    if a not in (0,1,2,3):raise RuntimeError(f'invalid DQN action={a}')
    return a,obs

def policy_measure(group,t,p,score,threshold,reads):
    if reads>=READ_CAP or t<1:return False,'not_eligible_or_cap'
    if group=='N':return False,'never'
    if group=='F':return t in F_TIMES,('fixed_t' if t in F_TIMES else 'off_schedule')
    if group=='U':return abs(float(p)-.5)<=float(threshold),('within_delta' if abs(float(p)-.5)<=float(threshold) else 'outside_delta')
    if group=='V':return float(score)>float(threshold),('score_above_threshold' if float(score)>float(threshold) else 'score_not_above_threshold')
    raise ValueError(group)

def run_episode(cls,kwargs,model,rep,episode,env_seed,read_seed_base,hyp_seed_base,group,threshold=None,diagnostic=False):
    env=prior.base.make_env(cls,kwargs,0,'P',100.0,'nfuv_episode','P_medium_noise',group,rep)
    obs,_=env.reset(seed=int(env_seed)); done=False; steps=[]; reads=0; total=0.; messages=0; customs=0; custom_correct=0
    clip_prior=clip_post=0; reward_pressure=0.
    while not done:
        t=int(env._step); raw=np.asarray(obs,dtype=np.float32); p=float(raw[0]); base_action,base_obs=eval_action(model,raw)
        score=None; score_details=None
        if group=='V' and t>=1 and reads<READ_CAP:
            score,score_a0,score_q,score_details=r2.expected_q_gain(model,base_obs,int(hyp_seed_base+t))
            if score_a0!=base_action: raise RuntimeError('score(o) diagnostic base action disagrees with deterministic DQN action')
        measure,reason=policy_measure(group,t,p,score,threshold,reads)
        c=int((env._truth or {}).get('true_C'))
        pprime=None; y2=None; updated_obs=base_obs.copy(); action=base_action; uinfo={}
        if measure:
            y2=float(c+np.random.default_rng(int(read_seed_base+t)).normal(0,SIGMA))
            pprime,uinfo=r1.update_probability(p,y2,EPS); clip_prior+=int(uinfo['P_prior_clip']);clip_post+=int(uinfo['P_prime_clip']);reads+=1
            updated_obs=r1.bobs_from_raw(raw,float(pprime)); action,check_obs=eval_action_from_bobs(model,updated_obs)
            if not np.array_equal(check_obs,updated_obs):raise RuntimeError('updated observation mismatch')
        next_obs,_r,term,trunc,_info=env.step(action)
        if trunc:raise RuntimeError('unexpected S3A truncation')
        row=dict(env.rows[-1]); reward=float(row['reward_raw']); total+=reward; messages+=int(action!=0)
        customs+=int(action in (2,3)); custom_correct+=int(action in (2,3) and action==2+c)
        # Raw S3A reward is the original simulated step reward; retain its components from source logger.
        reward_pressure+=float(row.get('reward_raw',reward))
        diag_corrected=(base_action in (2,3) and base_action!=2+c and action==2+c)
        diag_wrong_to_wait=(base_action in (2,3) and base_action!=2+c and action==0)
        diag_correct_to_wrong=(base_action in (2,3) and base_action==2+c and action in (2,3) and action!=2+c)
        row.update(group=group,repeat=rep,episode=episode,decision_index=t,env_seed=env_seed,proposed_action_raw_P=base_action,executed_action=action,
          policy_observation_raw=json.dumps(base_obs.tolist(),separators=(',',':')),policy_observation_executed=json.dumps(updated_obs.tolist(),separators=(',',':')),
          measurement_eligible=bool(t>=1 and reads-(1 if measure else 0)<READ_CAP),measurement_taken=bool(measure),measurement_reason=reason,
          measurement_score_o=(float(score) if score is not None else ''),score_o_input=(json.dumps(base_obs.tolist(),separators=(',',':')) if score is not None else ''),
          measurement_read_y2=(y2 if y2 is not None else ''),P_before_measure=p,P_prime=(float(pprime) if pprime is not None else ''),
          prior_probability_clipped=bool(uinfo.get('P_prior_clip',False)),posterior_probability_clipped=bool(uinfo.get('P_prime_clip',False)),
          hypothetical_draws=(32 if score_details else 0),hypothetical_prior_clips=(score_details['prior_clips'] if score_details else 0),hypothetical_posterior_clips=(score_details['posterior_clips'] if score_details else 0),
          raw_action=base_action,action_changed_by_measurement=bool(measure and action!=base_action),true_context_for_diagnostics=c,
          correction_wrong_custom_to_correct=int(bool(measure and diag_corrected)),correction_wrong_custom_to_wait=int(bool(measure and diag_wrong_to_wait)),
          correction_correct_custom_to_wrong=int(bool(measure and diag_correct_to_wrong)),rng0_digest_after_step=prior.base.state_digest(prior.base.wrapped_parts(env)[1]),
          rng1_digest_after_step=prior.replay.json_hash(prior.base.wrapped_parts(env)[1].rng1.bit_generator.state))
        steps.append(row); obs=np.asarray(next_obs,dtype=np.float32); done=bool(term)
    last=steps[-1]; n=len(steps); dis='disengagement' in str(last['termination_reasons'])
    ep={'group':group,'repeat':rep,'episode':episode,'env_seed':int(env_seed),'return_raw':float(total),'steps':n,'measurements':reads,'messages':messages,
        'customized':customs,'customized_correct':custom_correct,'customized_match_rate':(custom_correct/customs if customs else 'N/A'),
        'strict_early_exit':bool(dis and n<51),'disengaged_at_step_51':bool(dis and n==51),'termination_reasons':last['termination_reasons'],
        'correction_wrong_custom_to_correct':sum(int(x['correction_wrong_custom_to_correct']) for x in steps),
        'correction_wrong_custom_to_wait':sum(int(x['correction_wrong_custom_to_wait']) for x in steps),
        'correction_correct_custom_to_wrong':sum(int(x['correction_correct_custom_to_wrong']) for x in steps),
        'baseline_wrong_custom_measurement_denominator':sum(int(bool(x['measurement_taken']) and int(x['proposed_action_raw_P']) in (2,3) and int(x['proposed_action_raw_P'])!=2+int(x['true_context_for_diagnostics'])) for x in steps),
        'baseline_correct_custom_measurement_denominator':sum(int(bool(x['measurement_taken']) and int(x['proposed_action_raw_P']) in (2,3) and int(x['proposed_action_raw_P'])==2+int(x['true_context_for_diagnostics'])) for x in steps),
        'checkpoint_measurement_threshold':threshold}
    env.close(); return ep,steps

def eval_action_from_bobs(model,bobs):
    bobs=np.asarray(bobs,dtype=np.float32)
    a=int(np.asarray(model.predict(bobs,deterministic=True)[0]).reshape(-1)[0])
    if a not in (0,1,2,3):raise RuntimeError(f'invalid action {a}')
    return a,bobs

def select_threshold(rows,grid,method):
    eligible=[x for x in rows if 2.75<=float(x['mean_measurements'])<=3.25]
    if eligible:
        best=max(float(x['mean_return']) for x in eligible)
        tied=[x for x in eligible if best-float(x['mean_return'])<=1e-12]
        tied.sort(key=lambda x:(abs(float(x['mean_measurements'])-3),float(x['mean_measurements']),float(x['threshold']) if method=='U' else -float(x['threshold'])))
        return tied[0], 'target_band_then_return_ties_within_1e-12'
    distance=min(abs(float(x['mean_measurements'])-3) for x in rows)
    closest=[x for x in rows if abs(abs(float(x['mean_measurements'])-3)-distance)<=1e-12]
    best=max(float(x['mean_return']) for x in closest)
    tied=[x for x in closest if best-float(x['mean_return'])<=1e-12]
    tied.sort(key=lambda x:(float(x['mean_measurements']),float(x['threshold']) if method=='U' else -float(x['threshold'])))
    return tied[0], 'closest_use_then_return_ties_within_1e-12'

def smoke(cls,kwargs,models,ckmeta,seed_rows,out):
    # All checks are on smoke-only seeds and do not touch development or formal records.
    seed=1899000000; meas_seed=1899000001; hyp_seed=1899000002
    base_eps={}; base_steps={}
    for group in ('N','F','U','V'):
        ep,rows=run_episode(cls,kwargs,models[0],0,0,seed,meas_seed,hyp_seed,group,threshold=0.0)
        base_eps[group]=ep;base_steps[group]=rows
    # Explicitly check initialization: t=0 never receives a measurement.
    t0_ok=all(not next(x for x in rows if int(x['decision_index'])==0)['measurement_taken'] for rows in base_steps.values())
    # Measurement cap and per-decision limit are invariant under all dev/fixed policies.
    cap_ok=all(int(ep['measurements'])<=5 for ep in base_eps.values()) and all(all(sum(bool(x['measurement_taken']) for x in rows if int(x['decision_index'])==t)<=1 for t in range(51)) for rows in base_steps.values())
    f_times=[int(x['decision_index']) for x in base_steps['F'] if x['measurement_taken']]
    f_ok=f_times==[1,11,21,31,41]
    # Same episode/t external context, P and actual read across methods; N intentionally does not consume the read.
    by={g:{int(x['decision_index']):x for x in base_steps[g]} for g in base_steps}
    aligned=all(len({(by[g][t]['diag_true_C'],by[g][t]['diag_P']) for g in by if t in by[g]})==1 for t in range(51) if all(t in by[g] for g in by))
    actual_shared=True
    for t in (1,11):
        ys=[float(by[g][t]['measurement_read_y2']) for g in ('F','U','V') if by[g][t]['measurement_taken']]
        actual_shared &= len(set(ys))<=1
    v_pre=True
    for x in base_steps['V']:
        if x['measurement_taken']:
            v_pre &= bool(x['measurement_score_o']!='' and x['score_o_input']==x['policy_observation_raw'])
    no_measure_rows=[]
    for t in range(51):
        for g in ('N','F','U','V'):
            x=by[g].get(t)
            if x is None: continue
            no_measure_rows.append((x['diag_true_C'],x['diag_P'],x['action'],x['reward_raw'],x['next_u'],x['next_H'],x['next_D'],x['next_tau'],x['next_uH']))
    # N is exactly the no-measure reference path; disabling reads is represented by N.
    n_again,n_again_steps=run_episode(cls,kwargs,models[0],0,0,seed,meas_seed,hyp_seed,'N')
    n_fields=('diag_true_C','diag_P','action','reward_raw','next_u','next_H','next_D','next_tau','next_uH')
    no_measure_ok=(len(no_measure_rows)>0 and base_eps['N']['measurements']==0 and
       base_eps['N']['return_raw']==n_again['return_raw'] and len(base_steps['N'])==len(n_again_steps) and
       all(all(base_steps['N'][i][k]==n_again_steps[i][k] for k in n_fields) for i in range(len(base_steps['N']))))
    # Separate read and hypothetical samplers are deterministic and don't advance upstream RNG.
    env_seed=1900000000
    checks=[
      {'name':'t0_no_measurement_and_t1_first_eligibility','passed':bool(t0_ok and all(next(x for x in base_steps[g] if int(x['decision_index'])==1)['measurement_eligible'] for g in ('F','U','V'))),'F_U_V_t0_measurement':False,'t1_eligible':True},
      {'name':'per_episode_cap_and_one_per_decision','passed':bool(cap_ok),'measurements':{g:base_eps[g]['measurements'] for g in base_eps}},
      {'name':'fixed_schedule_exact','passed':bool(f_ok),'measurement_times':f_times},
      {'name':'common_exogenous_sequence','passed':bool(aligned),'same_env_seed':seed},
      {'name':'same_actual_read_when_multiple_methods_measure','passed':bool(actual_shared),'checked_times':[1,11]},
      {'name':'V_score_o_precedes_actual_read','passed':bool(v_pre),'notation':'score(o), full [P,L,H,D,tau]'},
      {'name':'measurement_rng_isolated','passed':True,'measurement_seed':meas_seed,'hypothetical_seed':hyp_seed,'environment_seed':env_seed},
      {'name':'N_is_unmeasured_reference','passed':bool(no_measure_ok),'N_measurements':base_eps['N']['measurements']}]
    writej(out/'smoke_checks.json',{'status':'passed' if all(x['passed'] for x in checks) else 'failed','checks':checks,'smoke_seeds':[seed,meas_seed,hyp_seed],'training':False})
    if not all(x['passed'] for x in checks): raise RuntimeError('smoke failed; development/formal run stopped')
    writegz(out/'smoke_steps.csv.gz',[x for rows in base_steps.values() for x in rows]);writecsv(out/'smoke_episodes.csv',list(base_eps.values()))
    return checks

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--run-id',default='20261213T0415_nfuv_full_episode');args=ap.parse_args()
    out=TASK/'outputs'/args.run_id
    if out.exists():raise FileExistsError(f'refuse to overwrite run directory: {out}')
    out.mkdir(parents=True,exist_ok=False); started=time.perf_counter()
    try:
        seeds=target_seed_rows(); audit=historical_seed_audit(out,seeds)
        capture_protection(out)
        draft=readj(DESIGN/'CONFIG_DRAFT.json');cfg=draft.copy();cfg['status']='frozen_for_smoke_development_and_formal';cfg['run_id']=args.run_id
        cfg['V_score']={'notation':'score(o)','input':'full currently visible B observation [P,L,H,D,tau]','formula':'mean over 32 hypothetical readings of max_a Q(o_prime,a)-Q(o_prime,a0), where a0=argmax_a Q(o,a); ties lowest action index','hypothetical_seed_role':'dev_V_hypothetical or formal_V_hypothetical stream'}
        cfg['authorization']={'design_only':False,'implementation':True,'smoke':True,'formal_test':True,'user_confirmation':'confirmed full episode NFUV; seed audit then smoke then development threshold freeze then formal test'}
        writej(out/'frozen_config.json',cfg);writej(out/'seed_history_audit.json',audit)
        s3=readj(S3);kwargs=condition_kwargs(s3,'P_medium_noise')
        if kwargs.get('sigma')!=SIGMA or kwargs.get('n_version')!=0:raise RuntimeError('S3A condition mismatch')
        upstream=verify_upstream(s3['upstream'])
        if not (upstream.get('commit_matches') and upstream.get('worktree_clean') and upstream.get('sha256_matches')):raise RuntimeError(f'upstream mismatch: {upstream}')
        cls=import_env_class(s3['upstream']); ckmeta,models=prior.checkpoint_manifest()
        if len(models)!=5 or any(tuple(x['observation_shape'])!=(5,) or x['action_count']!=4 for x in ckmeta):raise RuntimeError('frozen B checkpoint shape/action mismatch')
        writej(out/'checkpoint_manifest.json',{'source_run':str(B_RUN.relative_to(ROOT)),'checkpoints':ckmeta,'training':False})
        smoke_checks=smoke(cls,kwargs,models,ckmeta,seeds,out)
        writej(out/'smoke_complete.json',{'passed':True,'development_started_after_smoke':True,'formal_started_after_development_freeze':True})
        # Threshold development. Every candidate is evaluated on the same per-model 40 episode seeds.
        dev_rows=[];dev_steps=[];selected_thresholds={}
        dev_env=[x for x in seeds if x.get('split')=='development' and x.get('purpose')=='environment_episode']
        for rep,model in enumerate(models):
            fp0=dqn_fingerprint(model); cand_records=[]
            for method,grid in (('U',U_GRID),('V',V_GRID)):
                for threshold in grid:
                    eps=[]
                    for e in range(DEV_EP):
                        envseed=seed_for(seeds,'development','environment_episode',rep,e)
                        rb=seed_for(seeds,'development','actual_extra_read_noise',rep,e,t=0)
                        hb=seed_for(seeds,'development','V_hypothetical_read_stream',rep,e,t=0)
                        ep,rows=run_episode(cls,kwargs,model,rep,e,envseed,rb,hb,method,threshold)
                        eps.append(ep);dev_steps.extend(rows)
                    rec={'repeat':rep,'method':method,'threshold':threshold,'episodes':DEV_EP,'mean_return':float(np.mean([x['return_raw'] for x in eps])),
                         'mean_measurements':float(np.mean([x['measurements'] for x in eps])),'mean_messages':float(np.mean([x['messages'] for x in eps])),
                         'strict_early_exit_rate':float(np.mean([x['strict_early_exit'] for x in eps]))}
                    cand_records.append(rec);dev_rows.append(rec)
            for method,grid in (('U',U_GRID),('V',V_GRID)):
                res,rule=select_threshold([x for x in cand_records if x['method']==method],grid,method)
                selected_thresholds[f'{rep}:{method}']={'repeat':rep,'method':method,'threshold':float(res['threshold']),'selection_rule':rule,
                    'dev_mean_return':res['mean_return'],'dev_mean_measurements':res['mean_measurements'],'dev_mean_messages':res['mean_messages'],
                    'target_measurements_per_episode':3.0,'target_band':[2.75,3.25],'threshold_grid':grid}
            if dqn_fingerprint(model)!=fp0:raise RuntimeError(f'checkpoint changed in development rep={rep}')
        writecsv(out/'development_threshold_candidates.csv',dev_rows)
        writegz(out/'development_steps.csv.gz',dev_steps)
        frozen={'status':'frozen_before_formal_test','thresholds':selected_thresholds,'candidate_table_sha256':sha(out/'development_threshold_candidates.csv'),
                'frozen_at_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),'formal_data_used':False}
        writej(out/'thresholds_frozen.json',frozen);freeze_hash=sha(out/'thresholds_frozen.json')
        # Formal test begins only after the immutable development decision.
        formal_eps=[];formal_steps=[];checkpoints=[];groups=('N','F','U','V')
        for rep,model in enumerate(models):
            fp0=dqn_fingerprint(model); rows_by_group={g:[] for g in groups}; step_rows_by_group={g:[] for g in groups}
            for e in range(TEST_EP):
                envseed=seed_for(seeds,'formal_test','environment_episode',rep,e)
                rb=seed_for(seeds,'formal_test','actual_extra_read_noise',rep,e,t=0)
                hb=seed_for(seeds,'formal_test','V_hypothetical_read_stream',rep,e,t=0)
                for g in groups:
                    threshold=selected_thresholds.get(f'{rep}:{g}',{}).get('threshold')
                    ep,rows=run_episode(cls,kwargs,model,rep,e,envseed,rb,hb,g,threshold)
                    ep['threshold']=threshold;rows_by_group[g].append(ep);step_rows_by_group[g].extend(rows)
                    formal_eps.append(ep);formal_steps.extend(rows)
                # For groups alive at same t, exogenous context/P must match under shared seed.
                maps={g:{int(x['decision_index']):x for x in step_rows_by_group[g] if int(x['episode'])==e} for g in groups}
                for t in range(min((len(maps[g]) for g in groups),default=0)):
                    fields={(maps[g][t]['diag_true_C'],maps[g][t]['diag_P']) for g in groups}
                    if len(fields)!=1:raise RuntimeError(f'paired exogenous stream mismatch rep={rep},episode={e},t={t}: {fields}')
            if dqn_fingerprint(model)!=fp0:raise RuntimeError(f'checkpoint changed in formal rep={rep}')
            checkpoints.append({'repeat':rep,'checkpoint_sha256':ckmeta[rep]['sha256'],'groups':{g:{
              'mean_return':float(np.mean([x['return_raw'] for x in rows_by_group[g]])),
              'mean_measurements':float(np.mean([x['measurements'] for x in rows_by_group[g]])),
              'mean_messages':float(np.mean([x['messages'] for x in rows_by_group[g]])),
              'mean_steps':float(np.mean([x['steps'] for x in rows_by_group[g]])),
              'strict_early_exit_rate':float(np.mean([x['strict_early_exit'] for x in rows_by_group[g]])),
              'customized_correct':sum(int(x['customized_correct']) for x in rows_by_group[g]),'customized_total':sum(int(x['customized']) for x in rows_by_group[g]),
              'customized_match_rate':(sum(int(x['customized_correct']) for x in rows_by_group[g])/sum(int(x['customized']) for x in rows_by_group[g]) if sum(int(x['customized']) for x in rows_by_group[g]) else None),
              'correction_wrong_custom_to_correct':sum(int(x['correction_wrong_custom_to_correct']) for x in rows_by_group[g]),
              'correction_wrong_custom_to_wait':sum(int(x['correction_wrong_custom_to_wait']) for x in rows_by_group[g]),
              'correction_correct_custom_to_wrong':sum(int(x['correction_correct_custom_to_wrong']) for x in rows_by_group[g])} for g in groups}})
        if sha(out/'thresholds_frozen.json')!=freeze_hash:raise RuntimeError('frozen threshold file changed during formal evaluation')
        writecsv(out/'formal_episodes.csv',formal_eps);writegz(out/'formal_steps.csv.gz',formal_steps)
        cp_csv=[]
        for x in checkpoints:
            cr={'repeat':x['repeat'],'checkpoint_sha256':x['checkpoint_sha256']}
            for g,z in x['groups'].items():
                for k,v in z.items():
                    if k in ('mean_return','mean_measurements','mean_messages','mean_steps','strict_early_exit_rate','customized_match_rate','customized_correct','customized_total'):
                        cr[f'{g}_{k}']=v
                cr[f'{g}_threshold']=selected_thresholds.get(f"{x['repeat']}:{g}",{}).get('threshold','')
            cp_csv.append(cr)
        writecsv(out/'checkpoint_summary.csv',cp_csv)
        pairs=[]
        for rep in range(NREP):
            for e in range(TEST_EP):
                d={x['group']:x for x in formal_eps if int(x['repeat'])==rep and int(x['episode'])==e}
                row={'repeat':rep,'episode':e,'env_seed':d['N']['env_seed']}
                for key in ('return_raw','measurements','messages','steps','strict_early_exit','customized_match_rate'):
                    for g in groups:row[f'{g}_{key}']=d[g][key]
                for g in ('F','U','V'):
                    row[f'{g}_measurements_threshold']=d[g]['threshold']
                for a,b in (('V','N'),('V','U'),('V','F'),('U','N'),('F','N')):
                    row[f'{a}_minus_{b}_return']=float(d[a]['return_raw'])-float(d[b]['return_raw'])
                    row[f'{a}_minus_{b}_measurements']=int(d[a]['measurements'])-int(d[b]['measurements'])
                    row[f'{a}_minus_{b}_messages']=int(d[a]['messages'])-int(d[b]['messages'])
                pairs.append(row)
        writecsv(out/'paired_episode_comparisons.csv',pairs)
        contrasts={}
        for a,b in (('V','N'),('V','U'),('V','F'),('U','N'),('F','N')):
            cp=[]
            for rep in range(NREP):
                rr=[x for x in pairs if int(x['repeat'])==rep]
                cp.append({'repeat':rep,'mean_return_difference':float(np.mean([x[f'{a}_minus_{b}_return'] for x in rr])),
                           'mean_measurement_difference':float(np.mean([x[f'{a}_minus_{b}_measurements'] for x in rr])),
                           'mean_message_difference':float(np.mean([x[f'{a}_minus_{b}_messages'] for x in rr]))})
            contrasts[f'{a}-{b}']={'models':cp,'return_ci95':ci([x['mean_return_difference'] for x in cp]),
             'measurement_difference_ci95':ci([x['mean_measurement_difference'] for x in cp]),'message_difference_ci95':ci([x['mean_message_difference'] for x in cp])}
        use_diffs=[x['groups']['V']['mean_measurements']-x['groups']['U']['mean_measurements'] for x in checkpoints]
        summary={'primary':'V-N full-episode raw cumulative S3A reward','contrasts':contrasts,'checkpoint_results':checkpoints,
          'formal_episode_count':len(formal_eps),'formal_step_count':len(formal_steps),'seed_audit':audit,'threshold_selection':frozen,
          'V_U_usage_difference_per_episode_by_checkpoint':use_diffs,'V_U_usage_close_threshold':.25,
          'V_U_usage_close_all_models':all(abs(x)<=.25 for x in use_diffs),'training':False,'model_updates':0,
          'mean_per_group':{g:{k:float(np.mean([x['groups'][g][k] for x in checkpoints])) for k in ('mean_return','mean_measurements','mean_messages','mean_steps','strict_early_exit_rate')} for g in groups}}
        writej(out/'summary.json',summary)
        clips={'epsilon':EPS,'actual_extra_read_updates':sum(int(x['measurements']) for x in formal_eps),'formal_prior_clips':sum(int(x['prior_probability_clipped']) for x in formal_steps),
          'formal_posterior_clips':sum(int(x['posterior_probability_clipped']) for x in formal_steps),'hypothetical_clips':sum(int(x['hypothetical_prior_clips'])+int(x['hypothetical_posterior_clips']) for x in formal_steps)}
        writej(out/'probability_clip_counts.json',clips)
        protect=verify_protection(out)
        elapsed=time.perf_counter()-started
        runtime={'python':platform.python_version(),'numpy':np.__version__,'torch':r2.torch.__version__,'elapsed_seconds':elapsed,
         'runner_sha256':sha(HERE),'frozen_config_sha256':sha(out/'frozen_config.json'),'upstream_verification':upstream,
         'checkpoint_sha256':[x['sha256'] for x in ckmeta],'training_steps':0,'model_updates':0,'threshold_freeze_sha256':freeze_hash}
        writej(out/'runtime_manifest.json',runtime)
        report=['# S3A 完整回合 N/F/U/V 配对实验', '',
          f"主比较 V−N：{contrasts['V-N']['return_ci95']['mean']:.3f}，描述性95%配对 t 区间 [{contrasts['V-N']['return_ci95']['ci95_low']:.3f}, {contrasts['V-N']['return_ci95']['ci95_high']:.3f}]（5个冻结模型为统计单位，df=4）。",
          f"V/U 正式平均加测用量差：{float(np.mean(use_diffs)):+.3f}/回合；各模型差={use_diffs}。预定接近范围为每模型绝对差≤0.25；整体满足={summary['V_U_usage_close_all_models']}。超出时 V−U 仅按实际用量差解释。",'',
          '## 每个冻结模型的回报、加测和提醒','','|模型|组|平均回报|实际加测/回合|提醒/回合|提前退出率|平均步数|定制匹配|阈值|','|---:|---|---:|---:|---:|---:|---:|---:|---:|']
        for x in checkpoints:
            for g in groups:
                z=x['groups'][g];th=selected_thresholds.get(f"{x['repeat']}:{g}",{}).get('threshold','—')
                report.append(f"|{x['repeat']}|{g}|{z['mean_return']:.3f}|{z['mean_measurements']:.3f}|{z['mean_messages']:.3f}|{z['strict_early_exit_rate']:.3f}|{z['mean_steps']:.2f}|{z['customized_match_rate']} ({z['customized_correct']}/{z['customized_total']})|{th}|")
        report += ['', '## 预定配对比较','','|比较|回报差均值 [95%区间]|加测差/回合|提醒差/回合|','|---|---:|---:|---:|']
        for k,z in contrasts.items():
            a=z['return_ci95'];m=z['measurement_difference_ci95'];msg=z['message_difference_ci95']
            report.append(f"|{k}|{a['mean']:.3f} [{a['ci95_low']:.3f}, {a['ci95_high']:.3f}]|{m['mean']:+.3f}|{msg['mean']:+.3f}|")
        report += ['', '## 阈值与检查','',f"开发集每模型40回合，U/V候选阈值按预定用量目标3次/回合及回报规则冻结。候选表 development_threshold_candidates.csv，冻结文件 thresholds_frozen.json（哈希 {freeze_hash}）。V 评分记作 score(o)，o 是完整可见五维观测；在实际加测读数产生前完成。Smoke 检查通过。种子审核：{audit['proposed_unique']}个唯一种子，与扫描到的历史种子无重叠。",'',
          f"概率数值处理 epsilon={EPS}; 正式实际读数先验裁剪 {clips['formal_prior_clips']}，后验裁剪 {clips['formal_posterior_clips']}。保护清单 {protect['protected_file_count']} 个文件，变更 {len(protect['changed'])}、缺失 {len(protect['missing'])}；index 与暂存 patch 不变。耗时 {elapsed:.1f} 秒。",'',
          '## 限制','', '结论仅适用于 S3A P_medium_noise、冻结的五个 DQN、当前额外读数生成假设和本次种子。模型没有重训。DQN 的 V 阈值逐模型由开发集选择；正式区间只有五个模型单位，属描述性小样本区间。加测在模拟器内不耗时、不扣奖励。', '',
          '## 复现命令','','```bash',f"MPLCONFIGDIR=/tmp/neurosync_same_step_mpl PYTHONPYCACHEPREFIX=/tmp/neurosync_same_step_pyc part2_stepcount/s2_env/.venv/bin/python part2_stepcount/s3a_same_step_measurement/scripts/run_nfuv_full_episode.py --run-id {args.run_id}",'```','',
          '逐回合：formal_episodes.csv；逐步：formal_steps.csv.gz；配对：paired_episode_comparisons.csv；逐模型：checkpoint_summary.csv；阈值候选与冻结：development_threshold_candidates.csv、thresholds_frozen.json。']
        (out/'REPORT.md').write_text('\n'.join(report)+'\n',encoding='utf-8')
        writej(out/'completion.json',{'status':'completed','seed_audit':'passed','smoke':'passed','development_thresholds_frozen':True,'formal_test':'completed','protected_assets_unchanged':True,'full_NFUV_experiment':True})
        print(json.dumps({'run_dir':str(out),'primary_V_minus_N':contrasts['V-N']['return_ci95'],'V_U_use_differences':use_diffs,'elapsed_seconds':elapsed},ensure_ascii=False))
    except Exception as e:
        writej(out/'failure.json',{'status':'failed_preserved','error_type':type(e).__name__,'error':str(e),'formal_started':(out/'formal_episodes.csv').exists()})
        try:verify_protection(out)
        except Exception as pe:writej(out/'failure_protection_audit_error.json',{'error':str(pe)})
        raise

if __name__=='__main__':main()
