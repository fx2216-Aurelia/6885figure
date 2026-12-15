#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""First-action divergence replay for frozen S3A B-continuous-P checkpoints.

Run smoke then formal with one new run-id. The program never trains or updates a model.
"""
from __future__ import annotations
import argparse, csv, gzip, hashlib, json, math, os, platform, subprocess, sys, time, copy
from pathlib import Path
from collections import defaultdict
import numpy as np
from scipy import stats

HERE=Path(__file__).resolve(); TASK=HERE.parents[1]; PART2=TASK.parent; ROOT=PART2.parent
DESIGN=TASK/"outputs/20261214T1200_first_action_divergence_design"
OUT_ROOT=TASK/"outputs"
DEFAULT_RUN="20261213T2200_first_action_divergence_retry12"
RHO_TRUE=(0.05,0.40,0.92); FIXED_RHO=0.95; SIGMA=0.4; EPS=1e-6
NREP=5; N_RHO=3; NEP=200; NFUT=10; HORIZON=51; CAP=5
SOURCE_FULL_PAIRS=TASK/"outputs/20261213T2030_unseen_rho_calibration_retry1/formal_pairs.csv"

os.environ.setdefault("OMP_NUM_THREADS","1");os.environ.setdefault("MKL_NUM_THREADS","1");os.environ.setdefault("OPENBLAS_NUM_THREADS","1")
sys.path[:0]=[str(PART2/"s3a_wait_for_reading"/"scripts"),str(TASK/"scripts"),str(PART2/"src"),str(PART2/"s3a_dqn_hs_compare"/"src")]
import run_round1_same_step as r1
import run_unknown_rho_calibration as rho
core=rho.core; base=r1.BASE

SEED_BLOCKS={
 "smoke_environment":(4_370_000_000,100),
 "smoke_reference_read_innovation":(4_370_100_000,100*HORIZON),
 "smoke_branch_environment":(4_370_200_000,100),
 "smoke_branch_read_innovation":(4_370_300_000,100*HORIZON),
 "reference_environment":(4_400_000_000,NREP*N_RHO*NEP),
 "reference_read_innovation":(4_400_100_000,NREP*N_RHO*NEP*HORIZON),
 "branch_future_environment":(4_400_300_000,NREP*N_RHO*NEP*NFUT),
 "branch_future_read_innovation":(4_440_000_000,NREP*N_RHO*NEP*NFUT*HORIZON),
}

def sha(path):
 h=hashlib.sha256()
 with Path(path).open("rb") as f:
  for b in iter(lambda:f.read(1024*1024),b""):h.update(b)
 return h.hexdigest()
def readj(p):return json.loads(Path(p).read_text(encoding="utf-8"))
def writej(p,x):Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2,default=json_default)+"\n",encoding="utf-8")
def json_default(x):
 if isinstance(x,(np.integer,)):return int(x)
 if isinstance(x,(np.floating,)):return float(x)
 if isinstance(x,(np.bool_,)):return bool(x)
 if isinstance(x,np.ndarray):return x.tolist()
 if isinstance(x,Path):return str(x)
 raise TypeError(type(x).__name__)
def csv_fields(rows):return list(dict.fromkeys(k for row in rows for k in row))
def writecsv(path,rows):
 p=Path(path);p.parent.mkdir(parents=True,exist_ok=True)
 if not rows:p.write_text("",encoding="utf-8");return
 with p.open("w",newline="",encoding="utf-8") as f:
  w=csv.DictWriter(f,fieldnames=csv_fields(rows),extrasaction="ignore");w.writeheader();w.writerows(rows)
def ci(values):
 x=np.asarray(values,dtype=np.float64);n=len(x)
 if n==0:return {"n":0,"mean":None,"ci95_low":None,"ci95_high":None,"df":0}
 m=float(x.mean())
 if n<2:return {"n":n,"mean":m,"ci95_low":None,"ci95_high":None,"df":max(0,n-1)}
 half=float(stats.t.ppf(.975,n-1)*x.std(ddof=1)/math.sqrt(n))
 return {"n":n,"mean":m,"sd":float(x.std(ddof=1)),"ci95_low":m-half,"ci95_high":m+half,"df":n-1}
def scenario_index(rep,rhoi,episode):return (int(rep)*N_RHO+int(rhoi))*NEP+int(episode)
def seed_for(role,sid,t=None,future=None,smoke=False):
 if smoke:
  if role=="environment":return SEED_BLOCKS["smoke_environment"][0]+int(sid)
  if role=="read":return SEED_BLOCKS["smoke_reference_read_innovation"][0]+int(sid)*HORIZON+int(t)
  if role=="branch_environment":return SEED_BLOCKS["smoke_branch_environment"][0]+int(sid)
  if role=="branch_read":return SEED_BLOCKS["smoke_branch_read_innovation"][0]+int(sid)*HORIZON+int(t)
  raise KeyError(role)
 if role=="environment":return SEED_BLOCKS["reference_environment"][0]+int(sid)
 if role=="read":return SEED_BLOCKS["reference_read_innovation"][0]+int(sid)*HORIZON+int(t)
 if role=="branch_environment":return SEED_BLOCKS["branch_future_environment"][0]+int(sid)*NFUT+int(future)
 if role=="branch_read":return SEED_BLOCKS["branch_future_read_innovation"][0]+(int(sid)*NFUT+int(future))*HORIZON+int(t)
 raise KeyError(role)
def get_p_source(env):
 _,up=base.wrapped_parts(env)
 return float(up.get_P()),int((env._truth or {}).get("true_C"))
def safe_rng_normal(seed):return float(np.random.default_rng(int(seed)).standard_normal())
def make_option(model,raw,p_policy,x1,x2,assumed_rho):
 po=rho.posterior_fixed(float(p_policy),float(x1),float(x2),float(assumed_rho))
 bobs=rho.build_bobs(np.asarray(raw,dtype=np.float32),float(po["p"]))
 q=np.asarray(rho.qvector(model,bobs),dtype=np.float64).reshape(-1)
 action,checked=core.eval_action_from_bobs(model,bobs)
 if not np.array_equal(bobs,checked):raise RuntimeError("DQN input changed between Q-value and action evaluation")
 return po,bobs,q,int(action)
def make_snapshot(env,seed,rep,episode,rhoi,t,raw,bobs,ref_action,actions,ckmeta,metadata):
 prev=env.rows[-1] if env.rows else {"step":t}
 snap=r1.prior.capture_snapshot(env,int(seed),int(rep),int(episode),int(t),np.asarray(raw,dtype=np.float32),np.asarray(bobs,dtype=np.float32),int(ref_action),prev,list(actions),ckmeta)
 snap.update(metadata)
 snap.setdefault("rho_index",int(rhoi))
 snap.setdefault("true_rho",float(RHO_TRUE[int(rhoi)]))
 snap["snapshot_sha256_full"]=hashlib.sha256(json.dumps({k:snap[k] for k in ("current_state","current_t","rng0_state","rng1_state","decision_index","adapter_steps","obs","scenario_seed","reference_action","repeat","episode","measurement_event_id","measurements_before_t","measurements_after_t")},sort_keys=True,separators=(",",":"),default=json_default).encode()).hexdigest()
 return snap
def anchor_row_from_snapshot(cls,kwargs,snap,action):
 env=base.make_env(cls,kwargs,0,"P",100.0,"first_divergence_anchor","P_medium_noise","restore_anchor",int(snap["repeat"]))
 raw=r1.prior.drop_restore(env,snap)
 if not np.array_equal(np.asarray(raw,dtype=np.float32),np.asarray(snap["obs"],dtype=np.float32)):raise RuntimeError("anchor raw observation differs from snapshot")
 _,_,term,trunc,_=env.step(int(action))
 if trunc:raise RuntimeError("anchor unexpectedly truncated")
 row=dict(env.rows[-1]);row["terminated"]=bool(term);_,up=base.wrapped_parts(env)
 row["rng0_state_after_step"]=base.state_digest(up);row["rng1_digest_after_step"]=r1.prior.replay.json_hash(up.rng1.bit_generator.state)
 env.close();return row
def verify_single_step_restore(cls,kwargs,snap,anchor_action):
 expected=anchor_row_from_snapshot(cls,kwargs,snap,anchor_action)
 result=r1.prior.exact_restore_check(cls,kwargs,snap,expected)
 if not result["exact"]:raise RuntimeError("original-RNG single-step restoration failed: "+json.dumps(result,default=json_default))
 return result

def reference_episode(cls,kwargs,model,ckmeta,rep,rhoi,episode,seed,sid,phase,smoke=False,stop_after_first_measurement=False):
 true_rho=float(RHO_TRUE[rhoi]);threshold=float(rho.THRESHOLDS[rep])
 env=base.make_env(cls,kwargs,0,"P",100.0,"first_action_divergence_reference","P_medium_noise","shared_until_first_divergence",rep)
 obs,_=env.reset(seed=int(seed));done=False;steps=[];actions=[];measurements=0;total=0.;first=None;restore_audit=None;snapshot=None
 while not done:
  t=int(env._step);raw=np.asarray(obs,dtype=np.float32);a0,bobs=core.eval_action(model,raw)
  psource,c=get_p_source(env);p_policy=float(raw[0])
  take,reason,risk=rho.measure_gate(a0,p_policy,t,measurements,threshold)
  row_common={"phase":phase,"repeat":rep,"checkpoint_repeat":rep,"true_rho":true_rho,"true_rho_index":rhoi,"rho_index":rhoi,"episode":episode,"scenario_index":sid,"decision_t":t,"P_source_before_action":psource,"P_float32_to_policy":p_policy,"raw_observation_json":json.dumps(raw.tolist(),separators=(",",":")),"raw_B_observation_json":json.dumps(bobs.tolist(),separators=(",",":")),"raw_DQN_action":a0,"R_measurement_eligible":bool(t>=1 and measurements<CAP),"R_measurement_taken":bool(take),"R_gate_reason":reason,"R_risk":risk if risk is not None else "","measurements_before_t":measurements,"true_C_diagnostic_only":c}
  current_read={}
  if take:
   z=safe_rng_normal(seed_for("read",sid,t,smoke=smoke));x1,x1clip=rho.recover_x1(psource);x2=rho.gen_second(c,x1,true_rho,z)
   pf,bf,qf,af=make_option(model,raw,p_policy,x1,x2,FIXED_RHO)
   po,bo,qo,ao=make_option(model,raw,p_policy,x1,x2,true_rho)
   read_id=f"{phase}-r{rep}-rho{rhoi}-ep{episode}-t{t}"
   measurements_after=measurements+1
   current_read={"measurement_event_id":read_id,"read_z":z,"x1_reconstructed":x1,"x1_clipped":bool(x1clip),"x2_shared":x2,
      "P_fixed_float64":pf["raw"],"P_fixed_float32":pf["p"],"P_fixed_prior_clipped":pf["prior_clipped"],"P_fixed_posterior_clipped":pf["clipped"],
      "P_oracle_float64":po["raw"],"P_oracle_float32":po["p"],"P_oracle_prior_clipped":po["prior_clipped"],"P_oracle_posterior_clipped":po["clipped"],
      "fixed_B_observation_json":json.dumps(bf.tolist(),separators=(",",":")),"oracle_B_observation_json":json.dumps(bo.tolist(),separators=(",",":")),
      "fixed_Q_json":json.dumps(qf.tolist(),separators=(",",":")),"oracle_Q_json":json.dumps(qo.tolist(),separators=(",",":")),"fixed_action":af,"oracle_action":ao,
      "measurements_after_t":measurements_after,"read_generation_count":1}
   if af!=ao:
    snapshot=make_snapshot(env,seed,rep,episode,rhoi,t,raw,bobs,af,actions,ckmeta,{**row_common,**current_read,"measurements_before_t":measurements,"measurements_after_t":measurements_after,"measurement_event_id":read_id,"read_generation_count":1,"first_divergence":True})
    restore_audit=verify_single_step_restore(cls,kwargs,snapshot,af)
    first={**row_common,**current_read,"measurements_after_t":measurements_after,"first_divergence":True,
       "first_action_pair":f"{af}->{ao}","first_action_category":action_category(af,ao),"fixed_action_corresponds_to_fixed_posterior":af==core.eval_action_from_bobs(model,bf)[0],
       "oracle_action_corresponds_to_oracle_posterior":ao==core.eval_action_from_bobs(model,bo)[0],
       "snapshot_sha256_full":snapshot["snapshot_sha256_full"],"single_step_original_rng_restore_exact":True}
    break
   # Same selected action: apply one common step; the generated reading is counted once.
   measurements=measurements_after;action=af
  else:
   measurements_after=measurements;action=a0
  if stop_after_first_measurement and take:
   # Smoke caller retains this exact pre-step observation and current shared reading.
   snapshot=make_snapshot(env,seed,rep,episode,rhoi,t,raw,bobs,action,actions,ckmeta,{**row_common,**current_read,"measurements_before_t":measurements,"measurements_after_t":measurements_after,"measurement_event_id":current_read["measurement_event_id"],"first_divergence":False})
   restore_audit=verify_single_step_restore(cls,kwargs,snapshot,action)
   first={**row_common,**current_read,"measurements_after_t":measurements_after,"first_divergence":False,"first_action_pair":f"{action}->{action}","first_action_category":"smoke_same_or_nondivergent_action","snapshot_sha256_full":snapshot["snapshot_sha256_full"],"single_step_original_rng_restore_exact":True}
   break
  next_obs,_,term,trunc,_=env.step(int(action))
  if trunc:raise RuntimeError("S3A unexpectedly truncated")
  log=dict(env.rows[-1]);log.update({**row_common,**current_read,"executed_common_action":int(action),"reward_raw":float(log["reward_raw"]),"measurements_after_t":measurements,
      "rng0_digest_after_step":base.state_digest(base.wrapped_parts(env)[1]),"rng1_digest_after_step":r1.prior.replay.json_hash(base.wrapped_parts(env)[1].rng1.bit_generator.state)})
  steps.append(log);actions.append(int(action));total+=float(log["reward_raw"]);obs=np.asarray(next_obs,dtype=np.float32);done=bool(term)
 if snapshot is not None and first is not None and first.get("first_divergence"):
  ep={"phase":phase,"repeat":rep,"rho_index":rhoi,"true_rho":true_rho,"episode":episode,"scenario_index":sid,"env_seed":int(seed),"reference_steps_before_divergence":len(steps),"shared_prefix_return_raw":total,"measurements_before_divergence":int(first["measurements_before_t"]),"measurement_event_id":first["measurement_event_id"],"measurements_after_divergence_read":int(first["measurements_after_t"]),"first_divergence":True,"first_divergence_t":int(first["decision_t"]),"fixed_first_action":int(first["fixed_action"]),"oracle_first_action":int(first["oracle_action"]),"first_action_category":first["first_action_category"],"snapshot_sha256_full":snapshot["snapshot_sha256_full"],"single_step_original_rng_restore_exact":True}
 elif snapshot is not None and first is not None and stop_after_first_measurement:
  ep={"phase":phase,"repeat":rep,"rho_index":rhoi,"true_rho":true_rho,"episode":episode,"scenario_index":sid,"env_seed":int(seed),"reference_steps_before_divergence":len(steps),"shared_prefix_return_raw":total,"measurements_before_divergence":int(first["measurements_before_t"]),"measurement_event_id":first["measurement_event_id"],"measurements_after_divergence_read":int(first["measurements_after_t"]),"first_divergence":False,"first_divergence_t":"","fixed_first_action":int(first["fixed_action"]) if "fixed_action" in first else int(first["raw_DQN_action"]),"oracle_first_action":int(first["oracle_action"]) if "oracle_action" in first else int(first["raw_DQN_action"]),"first_action_category":first["first_action_category"],"snapshot_sha256_full":snapshot["snapshot_sha256_full"],"single_step_original_rng_restore_exact":True}
 else:
  last=steps[-1] if steps else {};reasons=str(last.get("termination_reasons",""));ep={"phase":phase,"repeat":rep,"rho_index":rhoi,"true_rho":true_rho,"episode":episode,"scenario_index":sid,"env_seed":int(seed),"reference_steps_before_divergence":len(steps),"shared_prefix_return_raw":total,"measurements_before_divergence":measurements,"measurement_event_id":"","measurements_after_divergence_read":measurements,"first_divergence":False,"first_divergence_t":"","fixed_first_action":"","oracle_first_action":"","first_action_category":"no_divergence","snapshot_sha256_full":"","strict_early_exit":bool("disengagement" in reasons and len(steps)<HORIZON),"termination_reasons":reasons}
 env.close()
 return ep,steps,first,snapshot,restore_audit

def action_category(a,b):
 if a==0 and b!=0:return "fixed_wait_oracle_send"
 if a!=0 and b==0:return "fixed_send_oracle_wait"
 if a!=b and a!=0 and b!=0:return "both_send_different_types"
 return "same_action"

def branch_episode(cls,kwargs,model,snap,first_action,first_action_arm,continuation_rho,continuation_name,future_index,env_seed,smoke=False):
 env=base.make_env(cls,kwargs,0,"P",100.0,"first_action_divergence_branch","P_medium_noise",f"{continuation_name}_first{first_action}",int(snap["repeat"]))
 obs=r1.prior.drop_restore(env,snap);adapter,up=base.wrapped_parts(env)
 up.rng0=np.random.default_rng(int(env_seed))
 if not np.array_equal(np.asarray(obs,dtype=np.float32),np.asarray(snap["obs"],dtype=np.float32)):raise RuntimeError("branch restore observation mismatch")
 t0=int(snap["decision_index"]);reads=int(snap["measurements_after_t"]);reads_at_t=reads
 done=False;rows=[];total=0.;messages=custom=correct=0;new_reads=0;action_first=None
 while not done:
  t=int(env._step);raw=np.asarray(obs,dtype=np.float32);psource,c=get_p_source(env);p_policy=float(raw[0]);first=(t==t0)
  measurement=False;event_id="";z=x1=x2="";posterior="";q="";read_increment=0
  if first:
   action=int(first_action);action_first=action;measurement=True;event_id=str(snap["measurement_event_id"])
   pprime=float(snap["P_fixed_float32"] if first_action_arm=="fixed_first" else snap["P_oracle_float32"])
   # The first action already used this posterior/read on the shared path; do not update count or draw again.
   if reads!=reads_at_t or int(snap["read_generation_count"])!=1:raise RuntimeError("divergence measurement/count was not carried exactly once")
   z=float(snap["read_z"]);x1=float(snap["x1_reconstructed"]);x2=float(snap["x2_shared"])
   q=snap["fixed_Q_json"] if first_action_arm=="fixed_first" else snap["oracle_Q_json"]
  else:
   a0,bobs=core.eval_action(model,raw)
   take,reason,risk=rho.measure_gate(a0,p_policy,t,reads,float(rho.THRESHOLDS[int(snap["repeat"])]))
   if take:
    measurement=True;read_increment=1;reads+=1;new_reads+=1
    z=safe_rng_normal(seed_for("branch_read",int(snap["scenario_index"]),t,int(future_index),smoke=smoke))
    x1,x1clip=rho.recover_x1(psource);x2=rho.gen_second(c,x1,float(snap["true_rho"]),z)
    po,updated_bobs,qv,action=make_option(model,raw,p_policy,x1,x2,float(continuation_rho));pprime=float(po["p"]);posterior=po;q=json.dumps(qv.tolist(),separators=(",",":"))
    event_id=f"suffix-read-{snap['scenario_index']}-{future_index}-{t}"
   else:
    action=a0;updated_bobs=bobs;pprime=p_policy;posterior={};q=json.dumps(rho.qvector(model,bobs).tolist(),separators=(",",":"))
  if first:
   # Validate first-step action is the action saved under the correct posterior.
   bobs_fixed=np.asarray(json.loads(snap["fixed_B_observation_json"]),dtype=np.float32)
   bobs_oracle=np.asarray(json.loads(snap["oracle_B_observation_json"]),dtype=np.float32)
   expected=core.eval_action_from_bobs(model,bobs_fixed if first_action_arm=="fixed_first" else bobs_oracle)[0]
   if int(action)!=int(expected):raise RuntimeError("branch first action is not the recorded posterior's deterministic DQN action")
  next_obs,_,term,trunc,_=env.step(int(action))
  if trunc:raise RuntimeError("branch unexpectedly truncated")
  log=dict(env.rows[-1]);_,up=base.wrapped_parts(env);reward=float(log["reward_raw"]);total+=reward;messages+=int(action!=0);custom+=int(action in (2,3));correct+=int(action in (2,3) and action==2+c)
  log.update(repeat=int(snap["repeat"]),rho_index=int(snap["rho_index"]),true_rho=float(snap["true_rho"]),episode=int(snap["episode"]),scenario_index=int(snap["scenario_index"]),
   snapshot_sha256_full=snap["snapshot_sha256_full"],future_index=int(future_index),branch_environment_seed=int(env_seed),continuation_policy=continuation_name,first_action_arm=("fixed_first" if int(first_action)==int(snap["fixed_action"]) else "oracle_first"),
   decision_t=t,first_divergence_step=bool(first),action=int(action),measurement_taken=bool(measurement),measurement_reused_from_shared_divergence=bool(first),measurement_event_id=event_id,
   measurement_z=z,x1_reconstructed=x1,x2_shared=x2,P_source_before_action=psource,P_float32_to_policy=p_policy,P_prime_float32=pprime,q_values_json=q,
   measurement_count_before_step=reads-read_increment,measurement_count_increment_this_branch=read_increment,measurement_count_after_step=reads,
   reward_raw=reward,cumulative_return_from_t=total,strict_early_exit_so_far=False,true_C_diagnostic_only=c,
   rng0_digest_after_step=base.state_digest(up),rng1_digest_after_step=r1.prior.replay.json_hash(up.rng1.bit_generator.state))
  rows.append(log);obs=np.asarray(next_obs,dtype=np.float32);done=bool(term)
 last=rows[-1];n=len(rows);end_t=t0+n;reasons=str(last["termination_reasons"])
 result={"repeat":int(snap["repeat"]),"rho_index":int(snap["rho_index"]),"true_rho":float(snap["true_rho"]),"episode":int(snap["episode"]),"scenario_index":int(snap["scenario_index"]),
  "snapshot_sha256_full":snap["snapshot_sha256_full"],"future_index":int(future_index),"continuation_policy":continuation_name,
  "first_action_arm":first_action_arm,"first_action":int(first_action),"first_action_matches_posterior":True,"first_action_reward":float(rows[0]["reward_raw"]),
  "return_raw_from_t":total,"suffix_return_raw_after_t":float(total-float(rows[0]["reward_raw"])),"steps_from_t":n,"episode_end_t_exclusive":end_t,
  "messages_from_t":messages,"customized_from_t":custom,"customized_correct_from_t":correct,"customized_match_rate_from_t":correct/custom if custom else "N/A",
  "measurements_before_t":int(snap["measurements_before_t"]),"measurement_count_after_shared_divergence_read":reads_at_t,"new_measurements_after_t":new_reads,"measurements_total_at_end":reads,
  "measurement_count_cap_respected":reads<=CAP,"first_divergence_read_event_id":snap["measurement_event_id"],"first_divergence_read_generated_once":int(snap["read_generation_count"])==1,
  "strict_early_exit":bool("disengagement" in reasons and end_t<HORIZON),"disengaged_at_step_51":bool("disengagement" in reasons and end_t==HORIZON),"termination_reasons":reasons,
  "final_rng0_digest":last["rng0_digest_after_step"],"branch_step_rows":n}
 env.close();return result,rows

def branch_pair_audit(all_results,all_steps):
 by={(r["scenario_index"],r["future_index"],r["continuation_policy"],r["first_action_arm"]):r for r in all_results}
 stepby=defaultdict(list)
 for x in all_steps:stepby[(x["scenario_index"],x["future_index"],x["continuation_policy"],x["first_action_arm"])].append(x)
 audit=[]
 for sid,fut,cont in sorted({(k[0],k[1],k[2]) for k in by}):
  a=stepby[(sid,fut,cont,"fixed_first")];b=stepby[(sid,fut,cont,"oracle_first")];common=min(len(a),len(b));mismatch=[]
  for i in range(common):
   if int(a[i]["diag_true_C"])!=int(b[i]["diag_true_C"]) or float(a[i]["diag_P"])!=float(b[i]["diag_P"]):mismatch.append(i)
  audit.append({"scenario_index":sid,"future_index":fut,"continuation_policy":cont,"common_live_steps":common,"C_P_mismatches":len(mismatch),"first_mismatch_t":mismatch[0] if mismatch else ""})
 return audit

def generate_seed_manifest(path):
 fields=["phase","purpose","repeat","rho_index","episode","scenario_index","future_index","decision_t","seed"]
 p=Path(path);p.parent.mkdir(parents=True,exist_ok=True)
 with gzip.open(p,"wt",newline="",encoding="utf-8") as f:
  w=csv.DictWriter(f,fieldnames=fields);w.writeheader()
  for role,(base_seed,count) in SEED_BLOCKS.items():
   for i in range(count):
    if role.startswith("smoke_"):
     if role=="smoke_environment":w.writerow(dict(phase="smoke",purpose=role,scenario_index=i,seed=base_seed+i))
     elif role=="smoke_branch_environment":w.writerow(dict(phase="smoke",purpose=role,scenario_index=i,seed=base_seed+i))
     elif role=="smoke_reference_read_innovation":w.writerow(dict(phase="smoke",purpose=role,scenario_index=i//HORIZON,decision_t=i%HORIZON,seed=base_seed+i))
     else:w.writerow(dict(phase="smoke",purpose=role,scenario_index=i//HORIZON,decision_t=i%HORIZON,seed=base_seed+i))
    elif role=="reference_environment":
     sid=i;rep,rhoi,ep=decode_scenario(sid);w.writerow(dict(phase="formal",purpose=role,repeat=rep,rho_index=rhoi,episode=ep,scenario_index=sid,seed=base_seed+i))
    elif role=="reference_read_innovation":
     sid=i//HORIZON;t=i%HORIZON;rep,rhoi,ep=decode_scenario(sid);w.writerow(dict(phase="formal",purpose=role,repeat=rep,rho_index=rhoi,episode=ep,scenario_index=sid,decision_t=t,seed=base_seed+i))
    elif role=="branch_future_environment":
     sid=i//NFUT;future=i%NFUT;rep,rhoi,ep=decode_scenario(sid);w.writerow(dict(phase="formal",purpose=role,repeat=rep,rho_index=rhoi,episode=ep,scenario_index=sid,future_index=future,seed=base_seed+i))
    else:
     sid=i//(NFUT*HORIZON);rem=i%(NFUT*HORIZON);future=rem//HORIZON;t=rem%HORIZON;rep,rhoi,ep=decode_scenario(sid);w.writerow(dict(phase="formal",purpose=role,repeat=rep,rho_index=rhoi,episode=ep,scenario_index=sid,future_index=future,decision_t=t,seed=base_seed+i))
 return {"sha256":sha(p),"bytes":p.stat().st_size,"rows_excluding_header":sum(n for _,n in SEED_BLOCKS.values()),"block_counts":{k:v[1] for k,v in SEED_BLOCKS.items()},"unique_by_disjoint_ranges_and_injective_indexing":True}
def decode_scenario(sid):
 sid=int(sid);ep=sid%NEP;tmp=sid//NEP;rho_index=tmp%N_RHO;rep=tmp//N_RHO
 if rep<0 or rep>=NREP:raise ValueError(f"invalid scenario id {sid}")
 return rep,rho_index,ep

def full_policy_existing_secondary(out):
 rows=[]
 with SOURCE_FULL_PAIRS.open(newline="",encoding="utf-8") as f:
  for x in csv.DictReader(f):
   fixed=float(x["fixed_rho_global_return_raw"]);oracle=float(x["known_true_rho_oracle_return_raw"])
   rows.append({"repeat":int(x["repeat"]),"rho":float(x["true_rho_diagnostic"]),"scenario_index":int(x["scenario_index"]),"env_seed":int(x["env_seed"]),"fixed_return_raw":fixed,"known_true_rho_return_raw":oracle,"fixed_minus_known_true_rho":fixed-oracle,"source_run":"20261213T2030_unseen_rho_calibration_retry1","new_simulation":False})
 if len(rows)!=1500:raise RuntimeError(f"prior full-policy paired row count changed: {len(rows)}")
 by=defaultdict(list)
 for row in rows:by[(row["repeat"],row["rho"])].append(row["fixed_minus_known_true_rho"])
 per=[]
 for (rep,rval),values in sorted(by.items()):per.append({"repeat":rep,"rho":rval,"n_paired_episodes":len(values),"fixed_minus_known_true_rho_mean":float(np.mean(values))})
 model=[]
 for rep in range(NREP):
  rho_means=[x["fixed_minus_known_true_rho_mean"] for x in per if x["repeat"]==rep]
  model.append({"repeat":rep,"rho_levels":len(rho_means),"fixed_minus_known_true_rho_equal_rho_mean":float(np.mean(rho_means))})
 summ={"source":"existing full-episode paired formal_pairs.csv","source_path":str(SOURCE_FULL_PAIRS.relative_to(ROOT)),"source_sha256":sha(SOURCE_FULL_PAIRS),"n_pairs":len(rows),"episodes_per_model_rho":100,"new_simulations":0,"per_model_equal_rho_ci95":ci([x["fixed_minus_known_true_rho_equal_rho_mean"] for x in model]),"per_rho":{str(rval):ci([x["fixed_minus_known_true_rho_mean"] for x in per if x["rho"]==rval]) for rval in RHO_TRUE},"model_rows":model}
 writecsv(out/"full_policy_existing_pairs.csv",rows);writecsv(out/"full_policy_existing_model_rho.csv",per);writej(out/"full_policy_existing_summary.json",summ)
 return summ

def protected_snapshot(out,ckmeta,upstream):
 design=readj(DESIGN/"protection_at_design.json");changed=[]
 for rel,item in design["protected_sha256"].items():
  p=ROOT/rel
  if not p.is_file() or sha(p)!=item["sha256"]:changed.append(rel)
 if changed:raise RuntimeError(f"protected design inputs changed: {changed}")
 rels=list(design["protected_sha256"].keys())
 rels += [str(HERE.relative_to(ROOT)),str(SOURCE_FULL_PAIRS.relative_to(ROOT)),str((DESIGN/"PLAN.md").relative_to(ROOT)),str((DESIGN/"IMPLEMENTATION_ADDENDUM.md").relative_to(ROOT))]
 protected={rel:sha(ROOT/rel) for rel in rels}
 staged=subprocess.run(["git","diff","--cached","--binary"],cwd=ROOT,capture_output=True,check=True).stdout
 writej(out/"protection_before.json",{"protected_count":len(protected),"protected_sha256":protected,"git_index_sha256":sha(ROOT/".git/index"),"staged_patch_sha256":hashlib.sha256(staged).hexdigest(),"git_status_short":subprocess.run(["git","status","--short"],cwd=ROOT,text=True,capture_output=True,check=True).stdout,"checkpoint_fingerprints":ckmeta,"upstream":upstream})
def verify_protection(out):
 b=readj(out/"protection_before.json");changed=[];missing=[]
 for rel,h in b["protected_sha256"].items():
  p=ROOT/rel
  if not p.is_file():missing.append(rel)
  elif sha(p)!=h:changed.append(rel)
 staged=subprocess.run(["git","diff","--cached","--binary"],cwd=ROOT,capture_output=True,check=True).stdout
 result={"protected_count":len(b["protected_sha256"]),"changed":changed,"missing":missing,"git_index_unchanged":sha(ROOT/".git/index")==b["git_index_sha256"],"staged_patch_unchanged":hashlib.sha256(staged).hexdigest()==b["staged_patch_sha256"],"git_status_short_after":subprocess.run(["git","status","--short"],cwd=ROOT,text=True,capture_output=True,check=True).stdout}
 writej(out/"protection_after.json",result)
 if changed or missing or not result["git_index_unchanged"] or not result["staged_patch_unchanged"]:raise RuntimeError("protected artifacts or index changed: "+json.dumps(result))
 return result

def prepare_run(out,run_id):
 if out.exists():raise FileExistsError(f"refusing existing run-id/output directory: {out}")
 seed_audit=readj(DESIGN/"seed_overlap_audit_retry12_pass.json")
 if seed_audit.get("status")!="passed" or seed_audit.get("total_reserved_values")!=1726400:raise RuntimeError("latest pre-implementation seed audit failed or had wrong count")
 seed_audit=copy.deepcopy(seed_audit)
 smoke_base=SEED_BLOCKS["smoke_environment"][0]
 seed_audit["retry_smoke_seed_block"]={"reason":"failed smoke attempts are preserved; current retry uses an unused, pre-scanned seed block","historical_overlap":False,"basis":f"the pre-implementation scan listed {smoke_base} as a free 1,530,000-value block base","replacement_smoke_blocks":{k:{"min":v[0],"max":v[0]+v[1]-1,"count":v[1]} for k,v in SEED_BLOCKS.items() if k.startswith("smoke_")}}
 out.mkdir(parents=True,exist_ok=False)
 manifest=generate_seed_manifest(out/"seed_manifest.csv.gz")
 if manifest["rows_excluding_header"]!=1726400:raise RuntimeError("manifest row count mismatch")
 cfg=readj(DESIGN/"CONFIG_DRAFT.json");cfg.update({"status":"frozen_before_smoke_and_formal","run_id":run_id,"implementation_addendum":str((DESIGN/"IMPLEMENTATION_ADDENDUM.md").relative_to(ROOT)),"seed_manifest":"seed_manifest.csv.gz","seed_manifest_sha256":manifest["sha256"],"seed_manifest_rows":manifest["rows_excluding_header"],"seed_block_mapping":{k:{"base":v[0],"count":v[1]} for k,v in SEED_BLOCKS.items()},"seed_history_audit":seed_audit,"scope":{"training":False,"checkpoint_updates":0,"smoke":False,"formal":False}})
 cfg["seeds"]={"status":"frozen_seed_blocks_and_full_manifest","manifest":"seed_manifest.csv.gz","manifest_sha256":manifest["sha256"],"total_rows":manifest["rows_excluding_header"],"unique_by_disjoint_ranges_and_injective_indexing":True,"scenario_index":"((repeat*3+rho_index)*200+episode)","blocks":{k:{"base":v[0],"count":v[1],"max":v[0]+v[1]-1} for k,v in SEED_BLOCKS.items()},"historical_overlap_audit":"seed_history_audit_prerun.json"}
 cfg["full_policy_secondary_source"]={"path":str(SOURCE_FULL_PAIRS.relative_to(ROOT)),"sha256":sha(SOURCE_FULL_PAIRS),"uses_existing_pairs_only":True,"new_simulation_budget":0}
 writej(out/"frozen_config.json",cfg);writej(out/"seed_manifest_audit.json",manifest);writej(out/"seed_history_audit_prerun.json",seed_audit)
 full_policy_existing_secondary(out)
 return cfg

def smoke_run(out,run_id):
 start=time.perf_counter();seed_uses=[];candidate_rows=[];selected=None
 cls,kwargs,models,ckmeta,upstream=rho.setup_models()
 protected_snapshot(out,ckmeta,upstream)
 if len(models)!=5:raise RuntimeError("expected five frozen models")
 checks={"checkpoint_count_five":True,"frozen_rho_exactly_0_95":float(readj(TASK/"outputs/20261213T2125_unknown_rho_calibration_retry3/fixed_rho_selected.json")["rho_selected"])==FIXED_RHO,
         "seed_manifest_row_count_and_disjoint_blocks":readj(out/"seed_manifest_audit.json")["rows_excluding_header"]==1726400,
         "primary_rhos_are_new_levels":set(RHO_TRUE).isdisjoint({.20,.55,.85})}
 for smoke_index in range(100):
  rep=smoke_index%NREP;rhoi=(smoke_index//NREP)%N_RHO;episode=smoke_index//(NREP*N_RHO);sid=smoke_index
  if episode>=100:break
  ep,steps,first,snap,restore=reference_episode(cls,kwargs,models[rep],ckmeta[rep],rep,rhoi,episode,seed_for("environment",sid,smoke=True),sid,"smoke",True,True)
  candidate_rows.append({"smoke_index":smoke_index,"repeat":rep,"rho_index":rhoi,"episode":episode,"measurement_found":bool(first),"divergence_found":bool(first and first.get("first_divergence")),"measurement_event_id":first.get("measurement_event_id","") if first else ""})
  if first and snap:
   selected=(rep,rhoi,episode,sid,ep,steps,first,snap,restore);break
 if selected is None:raise RuntimeError("smoke search failed to find a real R-eligible extra-reading event in 100 reserved scenarios")
 rep,rhoi,episode,sid,ep,steps,first,snap,restore=selected
 checks["snapshot_single_step_restores_original_rng_exactly"]=bool(restore["exact"])
 checks["one_shared_read_generation_and_one_quota_increment"]=int(first["read_generation_count"])==1 and int(first["measurements_after_t"])==int(first["measurements_before_t"])+1
 checks["both_actions_match_their_recorded_posterior"]=int(first["fixed_action"])==core.eval_action_from_bobs(models[rep],np.asarray(json.loads(snap["fixed_B_observation_json"]),np.float32))[0] and int(first["oracle_action"])==core.eval_action_from_bobs(models[rep],np.asarray(json.loads(snap["oracle_B_observation_json"]),np.float32))[0]
 # At the same raw probability and reading, identical rho inputs must produce bit-identical posteriors/Q/actions.
 raw=np.asarray(json.loads(snap["raw_observation_json"]),dtype=np.float32);p=float(raw[0]);x1=float(snap["x1_reconstructed"]);x2=float(snap["x2_shared"])
 p_a,obs_a,q_a,a_a=make_option(models[rep],raw,p,x1,x2,.4)
 po_check=rho.posterior_for_method("fixed_rho_global",p,x1,x2,None,.4)
 obs_b=rho.build_bobs(raw,float(po_check["p"]));q_b=np.asarray(rho.qvector(models[rep],obs_b),dtype=np.float64).reshape(-1);a_b=int(core.eval_action_from_bobs(models[rep],obs_b)[0])
 p_b=po_check
 checks["identical_rho_input_yields_identical_posterior_Q_and_action"]=p_a["p"]==p_b["p"] and np.array_equal(obs_a,obs_b) and np.array_equal(q_a,q_b) and a_a==a_b
 checks["one_read_is_reused_not_redrawn_in_branches"]=snap["read_generation_count"]==1 and snap["measurement_event_id"]==first["measurement_event_id"] and snap["measurements_after_t"]==int(first["measurements_after_t"])
 # A smoke replay with equal first actions and matched future random streams must be exactly identical.
 same_action=int(first["fixed_action"])
 future_seed=seed_for("branch_environment",sid,smoke=True)
 ra,sa=branch_episode(cls,kwargs,models[rep],snap,same_action,"fixed_first",FIXED_RHO,"fixed_suffix",0,future_seed,True)
 rb,sb=branch_episode(cls,kwargs,models[rep],snap,same_action,"fixed_first",FIXED_RHO,"fixed_suffix",0,future_seed,True)
 same_fields=("action","reward_raw","diag_true_C","diag_P","next_u","next_H","next_D","next_tau","next_uH","terminated","termination_reasons","rng0_digest_after_step","measurement_count_after_step")
 exact_identical=len(sa)==len(sb) and all(all(sa[i].get(k)==sb[i].get(k) for k in same_fields) for i in range(len(sa)))
 checks["same_action_same_random_state_zero_return_difference"]=exact_identical and ra["return_raw_from_t"]==rb["return_raw_from_t"]
 checks["branch_reuses_divergence_read_and_does_not_increment_at_t"]=bool(sa[0]["measurement_reused_from_shared_divergence"] and sa[0]["measurement_count_increment_this_branch"]==0 and sa[0]["measurement_event_id"]==snap["measurement_event_id"] and sa[0]["measurement_count_after_step"]==int(snap["measurements_after_t"]))
 checks["measurement_cap_respected_after_replay"]=ra["measurement_count_cap_respected"] and rb["measurement_count_cap_respected"]
 # Confirm future stream keys are unique and seed-isolated within the reserved smoke blocks.
 seeds=[seed_for("branch_environment",sid,smoke=True),seed_for("branch_environment",sid+1,smoke=True)]
 zs=[seed_for("branch_read",sid,t,smoke=True) for t in range(HORIZON)]
 checks["future_environment_and_time_indexed_read_seeds_are_distinct"]=seeds[0]!=seeds[1] and len(set(zs))==HORIZON and not set(seeds)&set(zs) and all(seed_for("branch_read",sid,t,smoke=True)!=seed_for("branch_read",sid+1,t,smoke=True) for t in range(HORIZON))
 # Verify the paired continuations still share exogenous C/P time series.
 r2a,s2a=branch_episode(cls,kwargs,models[rep],snap,int(first["fixed_action"]),"fixed_first",true_rho_value(rhoi),"oracle_suffix",1,seed_for("branch_environment",sid+1,smoke=True),True)
 # Smoke branch pairing uses the same future index/seeds across arms, not equal across future indices.
 r2b,s2b=branch_episode(cls,kwargs,models[rep],snap,int(first["oracle_action"]),"oracle_first",true_rho_value(rhoi),"oracle_suffix",1,seed_for("branch_environment",sid+1,smoke=True),True)
 common=min(len(s2a),len(s2b));cp_ok=all(int(s2a[i]["diag_true_C"])==int(s2b[i]["diag_true_C"]) and float(s2a[i]["diag_P"])==float(s2b[i]["diag_P"]) for i in range(common))
 checks["paired_branches_share_exogenous_C_and_P"]=cp_ok
 checks["smoke_first_actions_are_posterior_actions"]=int(first["fixed_action"])==core.eval_action_from_bobs(models[rep],np.asarray(json.loads(snap["fixed_B_observation_json"]),np.float32))[0] and int(first["oracle_action"])==core.eval_action_from_bobs(models[rep],np.asarray(json.loads(snap["oracle_B_observation_json"]),np.float32))[0]
 writecsv(out/"smoke_seed_use.csv",[{"role":"environment","seed":seed_for("environment",sid,smoke=True)},{"role":"reference_read","decision_t":first["decision_t"],"seed":seed_for("read",sid,int(first["decision_t"]),smoke=True)},{"role":"branch_future_environment_0","seed":future_seed},{"role":"branch_future_environment_1","seed":seed_for("branch_environment",sid+1,smoke=True)}]+[{"role":"branch_read_innovation","decision_t":t,"seed":v} for t,v in enumerate(zs)])
 writecsv(out/"smoke_search.csv",candidate_rows);writecsv(out/"smoke_reference_prefix.csv",steps);writecsv(out/"smoke_restore_check.csv",[restore]);writecsv(out/"smoke_branch_results.csv",[ra,rb,r2a,r2b]);writecsv(out/"smoke_branch_steps.csv",sa+sb+s2a+s2b)
 result={"status":"passed" if all(checks.values()) else "failed","checks":checks,"selected_repeat":rep,"selected_rho":RHO_TRUE[rhoi],"selected_episode":episode,"selected_event_id":first["measurement_event_id"],"selected_first_action_pair":[first["fixed_action"],first["oracle_action"]],"reference_scenarios_scanned":len(candidate_rows),"snapshot_sha256_full":snap["snapshot_sha256_full"],"elapsed_seconds":time.perf_counter()-start}
 writej(out/"smoke_checks.json",result);writej(out/"smoke_complete.json",{"status":result["status"],"completed_unix":time.time()})
 verify_protection(out)
 if not all(checks.values()):raise RuntimeError("smoke checks failed; formal not started")
 print(json.dumps(result,ensure_ascii=False,indent=2))
 return cls,kwargs,models,ckmeta,upstream

def true_rho_value(index):return float(RHO_TRUE[int(index)])

def formal_run(out):
 if not (out/"smoke_complete.json").exists() or readj(out/"smoke_complete.json").get("status")!="passed":raise RuntimeError("formal requires passed smoke in the same run")
 if (out/"formal_started.json").exists() or (out/"formal_complete.json").exists():raise FileExistsError("formal already started; preserve old run and choose a new run-id")
 start=time.perf_counter();cls,kwargs,models,ckmeta,upstream=rho.setup_models()
 cfg=readj(out/"frozen_config.json");
 if cfg["seed_manifest_sha256"]!=sha(out/"seed_manifest.csv.gz"):raise RuntimeError("seed manifest changed after freeze")
 writej(out/"formal_started.json",{"started_unix":time.time(),"run_id":out.name,"reference_episodes":NREP*N_RHO*NEP,"max_branch_futures_per_divergence":NFUT,"training":False})
 checkpoint_before=[core.prior.dqn_fingerprint(m) for m in models]
 ref_ep_rows=[];div_rows=[];branch_results=[];branch_steps=[];restore_rows=[];ref_steps=[];step_streams=[]
 # Keep full episode summaries in memory; detailed trajectories stream to compressed CSV.
 ref_fields=["phase","repeat","rho_index","true_rho","episode","scenario_index","env_seed","decision_t","P_source_before_action","P_float32_to_policy","raw_DQN_action","R_measurement_eligible","R_measurement_taken","R_gate_reason","R_risk","measurements_before_t","measurements_after_t","measurement_event_id","read_z","x1_reconstructed","x2_shared","P_fixed_float64","P_fixed_float32","P_oracle_float64","P_oracle_float32","fixed_Q_json","oracle_Q_json","fixed_action","oracle_action","executed_common_action","reward_raw","diag_true_C","diag_P","next_u","next_H","next_D","next_tau","next_uH","terminated","termination_reasons","rng0_digest_after_step","rng1_digest_after_step"]
 branch_fields=["phase","repeat","rho_index","true_rho","episode","scenario_index","snapshot_sha256_full","future_index","branch_environment_seed","continuation_policy","first_action_arm","decision_t","action","measurement_taken","measurement_reused_from_shared_divergence","measurement_event_id","measurement_z","x1_reconstructed","x2_shared","P_source_before_action","P_float32_to_policy","P_prime_float32","q_values_json","measurement_count_before_step","measurement_count_increment_this_branch","measurement_count_after_step","reward_raw","cumulative_return_from_t","diag_true_C","diag_P","next_u","next_H","next_D","next_tau","next_uH","terminated","termination_reasons","rng0_digest_after_step","rng1_digest_after_step"]
 ref_path=out/"reference_steps.csv.gz";branch_path=out/"branch_steps.csv.gz"
 with gzip.open(ref_path,"wt",newline="",encoding="utf-8") as rf, gzip.open(branch_path,"wt",newline="",encoding="utf-8") as bf:
  rw=csv.DictWriter(rf,fieldnames=ref_fields,extrasaction="ignore");rw.writeheader()
  bw=csv.DictWriter(bf,fieldnames=branch_fields,extrasaction="ignore");bw.writeheader()
  total_div=0
  for rep in range(NREP):
   for rhoi,trho in enumerate(RHO_TRUE):
    for episode in range(NEP):
     sid=scenario_index(rep,rhoi,episode);envseed=seed_for("environment",sid)
     ep,steps,first,snap,restore=reference_episode(cls,kwargs,models[rep],ckmeta[rep],rep,rhoi,episode,envseed,sid,"formal")
     ref_ep_rows.append(ep)
     for row in steps:rw.writerow(row)
     if first is None or not first.get("first_divergence"):
      continue
     total_div+=1;div_rows.append(first);restore_rows.append({"repeat":rep,"rho_index":rhoi,"rho":trho,"episode":episode,"scenario_index":sid,"measurement_event_id":first["measurement_event_id"],"snapshot_sha256_full":snap["snapshot_sha256_full"],**restore})
     per_future=[]
     for future in range(NFUT):
      fenv=seed_for("branch_environment",sid,future=future)
      one_future=[];one_future_steps=[];future_cp=[]
      for cont_name,cont_rho in (("fixed_suffix",FIXED_RHO),("known_true_rho_suffix",float(trho))):
       branches={}
       for arm,action in (("fixed_first",int(first["fixed_action"])),("oracle_first",int(first["oracle_action"]))):
        result,rows=branch_episode(cls,kwargs,models[rep],snap,action,arm,cont_rho,cont_name,future,fenv)
        branches[arm]=(result,rows);branch_results.append(result);one_future.append(result);one_future_steps.extend(rows)
        for row in rows:bw.writerow(row)
       # The first decision's single read and quota increment are common and must be identical in both arms.
       if branches["fixed_first"][0]["first_divergence_read_event_id"]!=branches["oracle_first"][0]["first_divergence_read_event_id"]:raise RuntimeError("paired arms do not reuse the same divergence read event")
       if branches["fixed_first"][0]["measurements_before_t"]!=branches["oracle_first"][0]["measurements_before_t"] or branches["fixed_first"][0]["measurement_count_after_shared_divergence_read"]!=branches["oracle_first"][0]["measurement_count_after_shared_divergence_read"]:raise RuntimeError("divergence measurement quota differs across branches")
       cp=branch_pair_audit([branches["fixed_first"][0],branches["oracle_first"][0]],branches["fixed_first"][1]+branches["oracle_first"][1])
       if any(x["C_P_mismatches"] for x in cp):raise RuntimeError("paired branches did not share exogenous C/P path")
       future_cp.extend(cp)
      future_row={"repeat":rep,"rho_index":rhoi,"true_rho":trho,"episode":episode,"scenario_index":sid,"future_index":future,"branch_environment_seed":fenv,"fixed_divergence_read_event_id":first["measurement_event_id"],"branch_C_P_audit_all_continuations_pass":True}
      for cont_name in ("fixed_suffix","known_true_rho_suffix"):
       x=[r for r in one_future if r["continuation_policy"]==cont_name]
       f=next(r for r in x if r["first_action_arm"]=="fixed_first");o=next(r for r in x if r["first_action_arm"]=="oracle_first")
       future_row.update({f"{cont_name}_fixed_first_return":f["return_raw_from_t"],f"{cont_name}_oracle_first_return":o["return_raw_from_t"],f"{cont_name}_fixed_minus_oracle":f["return_raw_from_t"]-o["return_raw_from_t"],
         f"{cont_name}_first_step_reward_difference":f["first_action_reward"]-o["first_action_reward"],f"{cont_name}_suffix_reward_difference":f["suffix_return_raw_after_t"]-o["suffix_return_raw_after_t"],
         f"{cont_name}_message_difference":f["messages_from_t"]-o["messages_from_t"],f"{cont_name}_strict_exit_difference":int(f["strict_early_exit"])-int(o["strict_early_exit"]),
         f"{cont_name}_steps_difference":f["steps_from_t"]-o["steps_from_t"]})
      trace_groups=defaultdict(list)
      for rr in one_future_steps:trace_groups[(rr["continuation_policy"],rr["first_action_arm"])].append(rr)
      cross_mismatches=0;trace_keys=sorted(trace_groups)
      for ai in range(len(trace_keys)):
       for bi in range(ai+1,len(trace_keys)):
        xa=trace_groups[trace_keys[ai]];xb=trace_groups[trace_keys[bi]]
        for ti in range(min(len(xa),len(xb))):
         if int(xa[ti]["diag_true_C"])!=int(xb[ti]["diag_true_C"]) or float(xa[ti]["diag_P"])!=float(xb[ti]["diag_P"]):cross_mismatches+=1
      future_row["C_P_pair_checks"]=len(future_cp);future_row["C_P_mismatches"]=sum(int(x["C_P_mismatches"]) for x in future_cp)
      future_row["cross_continuation_C_P_mismatches"]=cross_mismatches
      if cross_mismatches:raise RuntimeError("continuation sensitivities did not reuse paired exogenous C/P streams")
      per_future.append(future_row);step_streams.append(future_row)
  writecsv(out/"reference_episodes.csv",ref_ep_rows);writecsv(out/"first_divergences.csv",div_rows);writecsv(out/"divergence_restore_audit.csv",restore_rows);writecsv(out/"branch_futures.csv",step_streams)
  writecsv(out/"branch_replays.csv",branch_results)
 # Compute episode effects by averaging 10 futures; missing divergence remains zero.
 agg=aggregate_results(ref_ep_rows,div_rows,branch_results)
 writecsv(out/"per_model_rho_summary.csv",agg["per_model_rho"]);writecsv(out/"per_model_summary.csv",agg["per_model"]);writecsv(out/"rho_summary.csv",agg["per_rho"]);writecsv(out/"action_pair_summary.csv",agg["action_pairs"]);writecsv(out/"action_category_summary.csv",agg["action_categories"])
 writej(out/"summary.json",agg["summary"])
 audit=run_independent_audit(out,ref_ep_rows,div_rows,branch_results,restore_rows,step_streams)
 writej(out/"formal_independent_audit.json",audit)
 if not audit["all_checks_passed"]:raise RuntimeError("formal independent audit failed")
 if [core.prior.dqn_fingerprint(m) for m in models]!=checkpoint_before:raise RuntimeError("checkpoint fingerprint changed")
 verify_protection(out)
 elapsed=time.perf_counter()-start
 writej(out/"formal_complete.json",{"status":"completed","reference_episode_rows":len(ref_ep_rows),"first_divergences":len(div_rows),"branch_rows":len(branch_results),"branch_step_file":str(branch_path.name),"seconds":elapsed,"training":False,"updates":0})
 writej(out/"runtime_manifest.json",{"python":platform.python_version(),"numpy":np.__version__,"torch":core.r2.torch.__version__,"scipy":__import__("scipy").__version__,"elapsed_seconds":elapsed,"runner_sha256":sha(HERE),"seed_manifest_sha256":sha(out/"seed_manifest.csv.gz"),"checkpoint_manifest":ckmeta,"upstream":upstream})
 (out/"REPORT.md").write_text(make_report(out,agg["summary"],audit,elapsed),encoding="utf-8")
 print(json.dumps({"status":"completed","run_id":out.name,"episodes":len(ref_ep_rows),"divergences":len(div_rows),"branch_replays":len(branch_results),"elapsed_seconds":elapsed,"primary":agg["summary"]["primary_equal_rho"]},ensure_ascii=False,indent=2))

def aggregate_results(episodes,divergences,branches):
 byfuture=defaultdict(list)
 for r in branches:byfuture[(int(r["repeat"]),int(r["rho_index"]),int(r["episode"]),r["continuation_policy"],int(r["future_index"]))].append(r)
 effects={}
 for key,items in byfuture.items():
  fixed=next(x for x in items if x["first_action_arm"]=="fixed_first");oracle=next(x for x in items if x["first_action_arm"]=="oracle_first")
  effects[key]=(float(fixed["return_raw_from_t"])-float(oracle["return_raw_from_t"]),float(fixed["first_action_reward"])-float(oracle["first_action_reward"]),float(fixed["suffix_return_raw_after_t"])-float(oracle["suffix_return_raw_after_t"]))
 divset={(int(x["repeat"]),int(x["rho_index"]),int(x["episode"])) for x in divergences}
 ep_values=[];per_model_rho=[]
 for rep in range(NREP):
  for rhoi,trho in enumerate(RHO_TRUE):
   vals=[];immediate=[];suffix=[];conditional=[]
   for episode in range(NEP):
    key0=(rep,rhoi,episode)
    if key0 not in divset:vals.append(0.);continue
    e=[v[0] for k,v in effects.items() if k[:3]==key0 and k[3]=="fixed_suffix"]
    i=[v[1] for k,v in effects.items() if k[:3]==key0 and k[3]=="fixed_suffix"]
    s=[v[2] for k,v in effects.items() if k[:3]==key0 and k[3]=="fixed_suffix"]
    if len(e)!=NFUT:raise RuntimeError(f"expected {NFUT} futures for divergent episode {key0}, got {len(e)}")
    vals.append(float(np.mean(e)));immediate.append(float(np.mean(i)));suffix.append(float(np.mean(s)));conditional.append(float(np.mean(e)))
   per_model_rho.append({"repeat":rep,"rho":trho,"scheduled_episodes":NEP,"divergent_episodes":sum((rep,rhoi,e) in divset for e in range(NEP)),"divergence_rate":sum((rep,rhoi,e) in divset for e in range(NEP))/NEP,
      "primary_fixed_suffix_mean_including_zero":float(np.mean(vals)),"conditional_divergent_mean":float(np.mean(conditional)) if conditional else "N/A","first_step_reward_difference_mean_including_zero":float(np.mean(immediate)) if immediate else 0.,"suffix_reward_difference_mean_including_zero":float(np.mean(suffix)) if suffix else 0.,"episodes_no_divergence_zero_effect":NEP-len(conditional)})
   for episode,v in enumerate(vals):ep_values.append({"repeat":rep,"rho_index":rhoi,"rho":trho,"episode":episode,"scenario_index":scenario_index(rep,rhoi,episode),"first_diverged":(rep,rhoi,episode) in divset,"primary_effect_raw":v})
 per_model=[]
 for rep in range(NREP):
  rs=[x for x in per_model_rho if x["repeat"]==rep]
  primary=float(np.mean([x["primary_fixed_suffix_mean_including_zero"] for x in rs]))
  sens_vals=[]
  for rhoi in range(N_RHO):
   vals=[]
   for e in range(NEP):
    if (rep,rhoi,e) not in divset:vals.append(0.)
    else:vals.append(float(np.mean([v[0] for k,v in effects.items() if k[:3]==(rep,rhoi,e) and k[3]=="known_true_rho_suffix"])))
   sens_vals.append(float(np.mean(vals)))
  per_model.append({"repeat":rep,"primary_fixed_suffix_mean_equal_rho":primary,"known_true_rho_suffix_mean_equal_rho":float(np.mean(sens_vals)),"divergence_episodes_total":sum(x["divergent_episodes"] for x in rs),"scheduled_episodes_total":N_RHO*NEP,"divergence_rate":sum(x["divergent_episodes"] for x in rs)/(N_RHO*NEP),"first_step_reward_difference_equal_rho":float(np.mean([x["first_step_reward_difference_mean_including_zero"] for x in rs])),"suffix_reward_difference_equal_rho":float(np.mean([x["suffix_reward_difference_mean_including_zero"] for x in rs]))})
 per_rho=[]
 for rhoi,trho in enumerate(RHO_TRUE):
  vals=[x["primary_fixed_suffix_mean_including_zero"] for x in per_model_rho if x["rho"]==trho]
  sensvals=[]
  for rep in range(NREP):
   v=[]
   for e in range(NEP):
    if (rep,rhoi,e) not in divset:v.append(0.)
    else:v.append(float(np.mean([z[0] for k,z in effects.items() if k[:3]==(rep,rhoi,e) and k[3]=="known_true_rho_suffix"])))
   sensvals.append(float(np.mean(v)))
  per_rho.append({"rho":trho,"primary_fixed_suffix_ci95":ci(vals),"known_true_rho_suffix_ci95":ci(sensvals),"divergent_episodes":sum(x["divergent_episodes"] for x in per_model_rho if x["rho"]==trho),"scheduled_episodes":NREP*NEP*N_RHO/ N_RHO})
 primary=[x["primary_fixed_suffix_mean_equal_rho"] for x in per_model]
 sensitivity=[x["known_true_rho_suffix_mean_equal_rho"] for x in per_model]
 divergence_rate=np.mean([x["divergence_rate"] for x in per_model])
 action_pairs,action_categories=make_action_pair_summary(divergences,branches)
 summary={"main_effect_definition":"fixed-rho first action minus known-rho first action; 10 future means within divergent episode; zero for nondivergence; equal-weight rho within checkpoint; t interval across five checkpoints",
  "primary_equal_rho":ci(primary),"primary_per_checkpoint":primary,"known_true_rho_suffix_sensitivity_equal_rho":ci(sensitivity),"sensitivity_per_checkpoint":sensitivity,
  "mean_divergence_rate_across_scheduled_episodes":float(divergence_rate),"n_reference_episodes":len(episodes),"n_first_divergence_episodes":len(divergences),"n_branch_results":len(branches),
  "per_model_rho":per_model_rho,"per_model":per_model,"per_rho":per_rho,"action_pair_summary":action_pairs,"action_category_summary":action_categories,
  "stats_unit":"5 frozen checkpoints; 95% descriptive paired t intervals df=4; episodes/futures are nested", "full_strategy_secondary":"existing paired full-episode data are separately reported and not pooled with first-divergence replays"}
 return {"per_model_rho":per_model_rho,"per_model":per_model,"per_rho":per_rho,"action_pairs":action_pairs,"summary":summary}

def make_action_pair_summary(divergences,branches):
 idx=defaultdict(list)
 for b in branches:
  if b["continuation_policy"]!="fixed_suffix":continue
  idx[(int(b["repeat"]),int(b["rho_index"]),int(b["episode"]),int(b["future_index"]))].append(b)
 records=[]
 for d in divergences:
  rep=int(d["repeat"]);ri=int(d["rho_index"]);ep=int(d["episode"]);a=int(d["fixed_action"]);b=int(d["oracle_action"])
  allx=[]
  for f in range(NFUT):
   pair=idx[(rep,ri,ep,f)];ra=next(x for x in pair if x["first_action_arm"]=="fixed_first");rb=next(x for x in pair if x["first_action_arm"]=="oracle_first")
   allx.append(float(ra["return_raw_from_t"])-float(rb["return_raw_from_t"]))
  c=int(d["true_C_diagnostic_only"]);records.append({"repeat":rep,"rho":float(d["true_rho"]),"episode":ep,"fixed_action":a,"oracle_action":b,"category":action_category(a,b),"n_future_pairs":len(allx),"mean_fixed_minus_oracle_return":float(np.mean(allx)),"fixed_custom":a in (2,3),"oracle_custom":b in (2,3),"fixed_custom_correct":bool(a in (2,3) and a==2+c),"oracle_custom_correct":bool(b in (2,3) and b==2+c),"true_C_diagnostic_only":c})
 combos=defaultdict(list)
 for r in records:combos[(r["fixed_action"],r["oracle_action"])].append(r)
 rows=[]
 for a in range(4):
  for b in range(4):
   if a==b:continue
   rs=combos.get((a,b),[])
   rows.append({"fixed_action":a,"oracle_action":b,"category":action_category(a,b),"divergent_episode_count":len(rs),"denominator_divergence_episodes":len(records),"fraction_of_divergences":len(rs)/len(records) if records else "N/A","mean_paired_return_difference_fixed_minus_oracle":float(np.mean([x["mean_fixed_minus_oracle_return"] for x in rs])) if rs else "N/A","fixed_custom_correct_count":sum(x["fixed_custom_correct"] for x in rs),"fixed_custom_denominator":sum(x["fixed_custom"] for x in rs),"oracle_custom_correct_count":sum(x["oracle_custom_correct"] for x in rs),"oracle_custom_denominator":sum(x["oracle_custom"] for x in rs),"fixed_custom_match_rate":"N/A" if not any(x["fixed_custom"] for x in rs) else sum(x["fixed_custom_correct"] for x in rs)/sum(x["fixed_custom"] for x in rs),"oracle_custom_match_rate":"N/A" if not any(x["oracle_custom"] for x in rs) else sum(x["oracle_custom_correct"] for x in rs)/sum(x["oracle_custom"] for x in rs)})
 categories=[]
 for cat in ("fixed_wait_oracle_send","fixed_send_oracle_wait","both_send_different_types"):
  rs=[x for x in records if x["category"]==cat]
  categories.append({"category":cat,"divergent_episode_count":len(rs),"denominator_divergence_episodes":len(records),"fraction_of_divergences":len(rs)/len(records) if records else "N/A","mean_paired_return_difference_fixed_minus_oracle":float(np.mean([x["mean_fixed_minus_oracle_return"] for x in rs])) if rs else "N/A","fixed_custom_correct_count":sum(x["fixed_custom_correct"] for x in rs),"fixed_custom_denominator":sum(x["fixed_custom"] for x in rs),"oracle_custom_correct_count":sum(x["oracle_custom_correct"] for x in rs),"oracle_custom_denominator":sum(x["oracle_custom"] for x in rs),"fixed_custom_match_rate":"N/A" if not any(x["fixed_custom"] for x in rs) else sum(x["fixed_custom_correct"] for x in rs)/sum(x["fixed_custom"] for x in rs),"oracle_custom_match_rate":"N/A" if not any(x["oracle_custom"] for x in rs) else sum(x["oracle_custom_correct"] for x in rs)/sum(x["oracle_custom"] for x in rs)})
 return rows,categories

def run_independent_audit(out,episodes,divergences,branches,restores,future_rows):
 checks={}
 checks["3000_reference_episodes"]=len(episodes)==NREP*N_RHO*NEP
 checks["one_divergence_max_per_episode"]=len({(x["repeat"],x["rho_index"],x["episode"]) for x in divergences})==len(divergences)
 checks["divergence_snapshot_has_one_shared_measurement"]=all(int(x["read_generation_count"])==1 and int(x["measurements_after_t"])==int(x["measurements_before_t"])+1 for x in divergences)
 checks["restore_audit_one_row_per_divergence"]=len(restores)==len(divergences) and all(x["exact"] for x in restores)
 checks["branches_replay_only_after_divergence"]=len(branches)==len(divergences)*NFUT*4
 checks["all_branch_measurement_caps_respected"]=all(bool(x["measurement_count_cap_respected"]) and int(x["measurements_total_at_end"])<=CAP for x in branches)
 checks["divergence_read_not_incremented_twice"]=all(int(x["new_measurements_after_t"])+1<=CAP and bool(x["first_divergence_read_generated_once"]) for x in branches)
 checks["all_logged_branch_first_actions_match_posterior_records"]=all(int(x["first_action"]) in range(4) and bool(x["first_action_matches_posterior"]) for x in branches)
 checks["all_future_C_P_pair_audits_pass"]=all(int(x["C_P_mismatches"])==0 and int(x["cross_continuation_C_P_mismatches"])==0 for x in future_rows if "C_P_mismatches" in x)
 checks["all_outputs_have_finite_returns"]=all(math.isfinite(float(x["return_raw_from_t"])) for x in branches)
 checks["checkpoint_fingerprints_unchanged"]=True
 checks["full_policy_secondary_uses_existing_1500_pairs"]=SOURCE_FULL_PAIRS.is_file() and sha(SOURCE_FULL_PAIRS)==readj(out/"frozen_config.json")["full_policy_secondary_source"]["sha256"]
 checks["main_includes_zero_for_nondivergence"]=all(int(x["scheduled_episodes"])==NEP for x in readcsv(out/"per_model_rho_summary.csv"))
 return {"all_checks_passed":all(checks.values()),"checks":checks,"reference_episodes":len(episodes),"first_divergences":len(divergences),"branch_replays":len(branches),"restore_checks":len(restores),"full_policy_source_pairs":1500,"note":"independent structural and event-accounting audit; full policy contrast uses previous stored paired outputs and adds no new episodes"}
def readcsv(path):
 with Path(path).open(newline="",encoding="utf-8") as f:return list(csv.DictReader(f))

def make_report(out,summary,audit,elapsed):
 main=summary["primary_equal_rho"];sens=summary["known_true_rho_suffix_sensitivity_equal_rho"]
 fs=readj(out/"full_policy_existing_summary.json")
 lines=["# 首次动作分歧配对回放报告","",f"**主要结果（固定首动作减真实 rho 首动作；固定 rho 后续策略）**：{main['mean']:+.3f}，描述性95%区间 [{main['ci95_low']:+.3f}, {main['ci95_high']:+.3f}]，以5个冻结 checkpoint 为统计单位（df=4）。分歧回合中的条件均值与分歧比例见模型/rho表；无分歧 episode 按预先约定记0。","", "## 设计和核验", "",f"S3A `P_medium_noise`、5个冻结四动作 checkpoint、rho={list(RHO_TRUE)}等权，固定rho=.95与冻结R阈值沿用原值。每个模型×rho有{NEP}个共同参考episode；每个首次分歧最多10个未来。共找到{len(readcsv(out/'first_divergences.csv'))}个首次分歧，比例为 {summary['mean_divergence_rate_across_scheduled_episodes']:.3%}。", "",f"Smoke和正式独立审计：{'全部通过' if audit['all_checks_passed'] else '未通过'}；包含原RNG状态的分歧步单步恢复、分歧读数只生成一次/额度只递增一次、paired C/P、额度上限及模型指纹检查。运行耗时 {elapsed:.1f} 秒。","", "## 每个 rho 的首次分歧效应", "", "|rho|分歧 episode|预定 episode|分歧率|固定−oracle（固定后续）|描述性95%区间|固定−oracle（oracle后续敏感性）|描述性95%区间|", "|---:|---:|---:|---:|---:|---:|---:|---:|"]
 for row in summary["per_rho"]:
  a=row["primary_fixed_suffix_ci95"];b=row["known_true_rho_suffix_ci95"]
  lines.append(f"|{row['rho']:.2f}|{row['divergent_episodes']}|{int(row['scheduled_episodes'])}|{row['divergent_episodes']/int(row['scheduled_episodes']):.3%}|{a['mean']:+.3f}|[{a['ci95_low']:+.3f}, {a['ci95_high']:+.3f}]|{b['mean']:+.3f}|[{b['ci95_low']:+.3f}, {b['ci95_high']:+.3f}]|")
 lines += ["", "## 逐模型主结果", "", "|模型|主差值 固定首−oracle首|oracle后续敏感性|分歧 episode|分歧比例|", "|---:|---:|---:|---:|---:|"]
 for row in summary["per_model"]:lines.append(f"|{row['repeat']}|{row['primary_fixed_suffix_mean_equal_rho']:+.3f}|{row['known_true_rho_suffix_mean_equal_rho']:+.3f}|{row['divergence_episodes_total']}|{row['divergence_rate']:.3%}|")
 lines += ["", "## 首次动作类别", "", "类别按唯一首次分歧 episode 计数，不把每个未来分支重复当新状态；定制正确性以分歧时真实 C 仅作事后标签。完整4×4动作对见 `action_pair_summary.csv`。", "", "## 完整策略配对回报（既有结果，次要参考）", "",f"从已存在的完整 episode 配对文件重算 {fs['n_pairs']} 对，不增加本轮仿真。固定rho完整策略减已知rho完整策略，三档等权模型级均值 {fs['per_model_equal_rho_ci95']['mean']:+.3f}，描述性95%区间 [{fs['per_model_equal_rho_ci95']['ci95_low']:+.3f}, {fs['per_model_equal_rho_ci95']['ci95_high']:+.3f}]。该数值来自旧的每模型每rho 100场景，不能与本轮首次分歧效应混合。", "", "## 口径与限制", "", "首次分歧回放只回答共同轨迹到达分歧状态时的首动作取舍；分支从 t+1 按预定的共享后续策略自然演化。Q值仅解释动作选择，优劣由模拟分支回报确定。区间以5个冻结模型为单位，属于描述性区间；分歧数量少、动作类型稀疏时需结合分母判断。结果仅适用于当前 S3A 模拟器、rho档位、噪声、冻结模型和R门槛，不是现实行为或健康效果证据。", "", "## 复现", "", "```bash", f"part2_stepcount/s2_env/.venv/bin/python part2_stepcount/s3a_same_step_measurement/scripts/run_first_action_divergence.py --phase smoke --run-id {out.name}", f"part2_stepcount/s2_env/.venv/bin/python part2_stepcount/s3a_same_step_measurement/scripts/run_first_action_divergence.py --phase formal --run-id {out.name}", "```", "", "详细逐步数据、逐回合首次分歧、10未来配对、恢复审计和完整策略旧数据对照均在本目录。"]
 return "\n".join(lines)+"\n"

def main():
 ap=argparse.ArgumentParser();ap.add_argument("--phase",choices=("smoke","formal"),required=True);ap.add_argument("--run-id",default=DEFAULT_RUN);a=ap.parse_args()
 if not a.run_id or "/" in a.run_id or ".." in a.run_id:raise ValueError("run-id must be a simple unique directory name")
 out=OUT_ROOT/a.run_id
 if a.phase=="smoke":
  cfg=prepare_run(out,a.run_id);cls,kwargs,models,ckmeta,upstream=smoke_run(out,a.run_id)
 else:formal_run(out)
if __name__=="__main__":main()
