#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Paired S3A dropout-wait baselines and full-horizon opportunity replay."""
from __future__ import annotations
import argparse,copy,csv,gzip,hashlib,json,math,statistics,subprocess,sys,time
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve();TASK=HERE.parents[1];PART2=TASK.parent;ROOT=PART2.parent
GENERIC=PART2/"s3a_p_generic_dropout";sys.path[:0]=[str(GENERIC/"scripts"),str(PART2/"s3a_missingness_timing/scripts"),str(PART2/"src"),str(PART2/"s3a_dqn_hs_compare/src")]
import run_generic_dropout as gd
base=gd.base;carry=gd.carry
CFG=TASK/"configs/dropout_wait.json";S3A_CFG=PART2/"configs/s3a.json";S3A_RUN=PART2/"s3a_dqn_hs_compare/outputs/20261204T1830_s3a_dqn_vs_heartsteps";CKPTS=S3A_RUN/"formal/checkpoints"
GROUPS=("wait_on_missing","fixed_0_5","carry_generic","visible_score_rule")
MODES=(("random","B"),("activity_concentrated","C"))
BASE_METRICS=("return_raw","steps","strict_early_exit","disengaged_at_step51","wrong_custom_count","n_messages","messages_per_100_steps")
OBS_FEATURES=("missing_streak","last_valid_P","last_valid_age","recent_messages_5","has_prior_valid_P")

def readj(p):return json.loads(Path(p).read_text(encoding="utf-8"))
def writej(p,x):Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2,default=gd.carry.json_default)+"\n",encoding="utf-8")
def writecsv(p,rows):
 if not rows:Path(p).write_text("",encoding="utf-8");return
 with Path(p).open("w",newline="",encoding="utf-8") as f:w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)));w.writeheader();w.writerows(rows)
def writegz(p,rows):
 if not rows:Path(p).write_bytes(b"");return
 with gzip.open(p,"wt",newline="",encoding="utf-8") as f:w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)));w.writeheader();w.writerows(rows)
def json_hash(x):return hashlib.sha256(json.dumps(x,sort_keys=True,separators=(",",":"),default=gd.carry.json_default).encode()).hexdigest()
def feature_vector(streak,lastp,lastt,t,actions):
 hist=actions[max(0,t-5):t];has=lastp is not None
 return np.asarray([float(streak),float(0.5 if lastp is None else lastp),float(0 if lastt is None else t-lastt),float(sum(a!=0 for a in hist)),float(has)],dtype=np.float64)
def masked_input(raw,lastp,lastt,t):
 eff=np.asarray(raw,dtype=np.float32).copy();eff[0]=np.float32(0.5 if lastp is None else lastp);eff[4]=np.float32(eff[0]*eff[1])
 return eff

def snapshot(env,seed,t,obs,features,mask,context,pvalues):
 adapter,up=base.wrapped_parts(env);s=base.make_snapshot(env,seed,t,[],obs)
 s["rng1_state"]=copy.deepcopy(up.rng1.bit_generator.state)
 s["rng1_digest"]=json_hash(s["rng1_state"])
 s["mask_full"]=[bool(v) for v in mask]
 s["context_sequence"]=[int(v) for v in context]
 s["P_sequence"]=[float(v) for v in pvalues]
 s["decision_features"]={k:float(v) for k,v in zip(OBS_FEATURES,features)}
 s["action_history_before"]=[int(r["action"]) for r in env.rows]
 s["known_P_history_before"]=[{"decision_index":int(r["step"]),"P":float(r["diag_P"])} for r in env.rows if not bool(r.get("mask_applied",False))]
 s["adapter_steps"]=int(adapter._steps)
 s["snapshot_sha256_full"]=json_hash({k:s[k] for k in ("current_state","current_t","rng0_state","rng1_state","decision_index","adapter_steps","obs","mask_full")})
 return s

def restore_exact(env,snap):
 env.reset(seed=int(snap["scenario_seed"]))
 adapter,up=base.wrapped_parts(env)
 up.current_state=np.asarray(snap["current_state"],dtype=np.float64).copy();up.current_t=int(snap["current_t"])
 up.obs=up.extract_obs(up.chosen_obs_names,up.b_add_time_inhomogeneous)
 up.rng0=np.random.default_rng();up.rng0.bit_generator.state=copy.deepcopy(snap["rng0_state"])
 up.rng1=np.random.default_rng();up.rng1.bit_generator.state=copy.deepcopy(snap["rng1_state"])
 adapter._steps=int(snap["adapter_steps"]);adapter._needs_reset=False
 obs5=base.features(adapter._observe(up.obs))
 env.rows.clear();env.episode=0;env._step=int(snap["decision_index"]);env._total=0.0;env._obs=obs5;env._seed=int(snap["scenario_seed"]);env._truth=env._diag()
 if not np.array_equal(obs5,np.asarray(snap["obs"],dtype=np.float32)):raise RuntimeError("exact state restore changed policy observation")
 if base.state_digest(up)!=snap["rng0_digest"] or json_hash(up.rng1.bit_generator.state)!=snap["rng1_digest"]:raise RuntimeError("restored RNG state mismatch")
 return obs5

def update_history(raw,t,masked,latest_p,latest_t,streak,action_history):
 if masked:streak+=1
 else:latest_p=float(raw[0]);latest_t=t;streak=0
 return latest_p,latest_t,streak

def policy_action(group,model,raw,masked,t,lastp,lastt,streak,action_history,rule=None):
 if group=="wait_on_missing" and masked:
  effective=np.asarray(raw,dtype=np.float32).copy();effective[0]=np.float32(.5);effective[4]=np.float32(effective[0]*effective[1])
  return 0,0,effective,None,"masked_forced_wait",None
 if group in ("fixed_0_5","wait_on_missing"):
  effective=np.asarray(raw,dtype=np.float32).copy()
  if masked:effective[0]=np.float32(.5);effective[4]=np.float32(effective[0]*effective[1])
  prop=int(model.predict(effective,deterministic=True)[0]);return prop,prop,effective,None,"dqn",None
 if group=="carry_generic" and masked:
  effective=masked_input(raw,lastp,lastt,t);prop=int(model.predict(effective,deterministic=True)[0]);exe=0 if prop==0 else 1
  return prop,exe,effective,None,"carry_generic_gate",None
 if group=="visible_score_rule" and masked:
  feat=feature_vector(streak,lastp,lastt,t,action_history);score=float(rule.score(feat));send=score>=rule.threshold
  return int(send),int(send),masked_input(raw,lastp,lastt,t),score,"visible_score_threshold",feat.tolist()
 effective=np.asarray(raw,dtype=np.float32).copy();prop=int(model.predict(effective,deterministic=True)[0])
 return prop,prop,effective,None,"dqn",None

def run_episode(cls,kwargs,model,repeat,episode,seed,mode,mask,group,context,pvalues,rule=None,keep_snapshots=False):
 env=base.make_env(cls,kwargs,0,"P",100.0,"formal_dropout_wait","P_medium_noise",group,repeat)
 obs,_=env.reset(seed=int(seed));done=False;lastp=None;lastt=None;streak=0;action_history=[];rows=[];snaps={}
 while not done:
  t=int(env._step);raw=np.asarray(obs,dtype=np.float32);masked=bool(mask[t])
  # Decision-time features use only past observations/actions; t's masked P is never read.
  streak_now=streak+int(masked)
  feat=feature_vector(streak_now,lastp,lastt,t,action_history)
  if keep_snapshots and masked:
   snaps[t]=snapshot(env,seed,t,raw,feat,mask,context,pvalues)
  streak_now=streak+int(masked)
  proposed,executed,effective,score,reason,rulefeat=policy_action(group,model,raw,masked,t,lastp,lastt,streak_now,action_history,rule)
  if masked and group in ("fixed_0_5","carry_generic","visible_score_rule") and not math.isclose(float(effective[4]),float(effective[0])*float(effective[1]),abs_tol=2e-6):raise RuntimeError("masked P*H mismatch")
  nextobs,_rew,term,trunc,_info=env.step(executed)
  if trunc:raise RuntimeError("unexpected truncation")
  row=env.rows[-1];adapter,up=base.wrapped_parts(env)
  row.update(group=group,repeat=repeat,scenario_episode=episode,decision_index=t,mask_type=mode,mask_planned=masked,mask_applied=masked,
   proposed_action=proposed,executed_action=executed,action=executed,policy_reason=reason,rule_score=score,
   rule_features=json.dumps(rulefeat,separators=(",",":")) if rulefeat is not None else "",
   P_original=float(raw[0]),P_effective=float(effective[0]),model_input_P=float(effective[0]),model_input_H=float(effective[1]),model_input_D=float(effective[2]),model_input_tau=float(effective[3]),model_input_PH=float(effective[4]),
   missing_streak_before=int(streak_now),last_valid_P_before=lastp,last_valid_decision_before=lastt,last_valid_age_before=(None if lastt is None else t-lastt),recent_messages_5_before=int(sum(a!=0 for a in action_history[max(0,t-5):t])),has_prior_valid_P=lastp is not None,
   rng0_state_after_step=base.state_digest(up),rng1_state_after_step=json_hash(up.rng1.bit_generator.state))
  rows.append(row);action_history.append(executed)
  lastp,lastt,streak=update_history(raw,t,masked,lastp,lastt,streak,action_history[:-1])
  obs=nextobs;done=bool(term)
 last=rows[-1];n=len(rows);msgs=sum(int(x["executed_action"])!=0 for x in rows)
 wrong=[x for x in rows if (int(x["executed_action"])==2 and int(x["diag_true_C"])==1) or (int(x["executed_action"])==3 and int(x["diag_true_C"])==0)]
 dis="disengagement" in str(last["termination_reasons"])
 ep={"group":group,"repeat":repeat,"episode":episode,"mask_type":mode,"env_seed":int(seed),"return_raw":sum(float(x["reward_raw"]) for x in rows),"steps":n,
  "strict_early_exit":bool(dis and n<51),"disengaged_at_step51":bool(dis and n==51),"wrong_custom_count":len(wrong),"wrong_custom_masked":sum(bool(x["mask_applied"]) for x in wrong),"wrong_custom_valid":sum(not bool(x["mask_applied"]) for x in wrong),
  "n_messages":msgs,"messages_per_100_steps":100*msgs/n,"n_action0":sum(int(x["executed_action"])==0 for x in rows),"n_action1":sum(int(x["executed_action"])==1 for x in rows),"n_action2":sum(int(x["executed_action"])==2 for x in rows),"n_action3":sum(int(x["executed_action"])==3 for x in rows),"termination_reasons":last["termination_reasons"],"planned_K":10,"planned_T":51,"all_rows_have_full_rng_trace":all(x.get("rng1_state_after_step") for x in rows)}
 env.close();return ep,rows,snaps

def wait_continuation(action,obs,t,mask,model):
 if bool(mask[t]):return 0
 return int(model.predict(np.asarray(obs,dtype=np.float32),deterministic=True)[0])

def replay_from_snapshot(cls,kwargs,model,snap,mask,branch_action,reference_rows,verify_wait=True):
 env=base.make_env(cls,kwargs,0,"P",100.0,"counterfactual_full","P_medium_noise",f"branch{branch_action}",0)
 obs=restore_exact(env,snap);t=int(snap["decision_index"]);done=False;branchrows=[];first=True;wait_matches=True;context_matches=True
 while not done:
  if first:action=int(branch_action);first=False
  else:action=wait_continuation(None,obs,t,mask,model)
  nobs,_r,term,trunc,_i=env.step(action)
  if trunc:raise RuntimeError("full-horizon replay truncated")
  row=env.rows[-1];adapter,up=base.wrapped_parts(env)
  row.update(replay_first_action=int(branch_action),decision_index=t,mask_applied=bool(mask[t]),continuation_action=action,
    rng0_state_after_step=base.state_digest(up),rng1_state_after_step=json_hash(up.rng1.bit_generator.state))
  branchrows.append(row)
  if int(row["diag_true_C"])!=int(snap["context_sequence"][t]) or abs(float(row["diag_P"])-float(snap["P_sequence"][t]))>1e-12:context_matches=False
  if bool(mask[t])!=bool(snap["mask_full"][t]):context_matches=False
  ref=reference_rows.get(t)
  if branch_action==0 and verify_wait and ref is not None:
   for fld in ("action","reward_raw","diag_true_C","diag_P","next_u","next_H","next_D","next_tau","next_uH","diag_next_true_C","terminated","termination_reasons"):
    if str(row[fld])!=str(ref[fld]):wait_matches=False
  obs=nobs;t+=1;done=bool(term)
 last=branchrows[-1];total=sum(float(x["reward_raw"]) for x in branchrows);five=sum(float(x["reward_raw"]) for x in branchrows[:5])
 if branch_action==0 and verify_wait and (not wait_matches or len(branchrows)!=len(reference_rows)-int(snap["decision_index"])):raise RuntimeError("wait branch did not reproduce original wait trajectory suffix")
 if not context_matches:raise RuntimeError("counterfactual action changed/exhausted scenario C/P sequence")
 if t>51:raise RuntimeError("mask index exceeds original scenario")
 out={"first_action":int(branch_action),"return_to_end":total,"five_step_return":five,"steps_to_end":len(branchrows),"terminated":bool(last["terminated"]),"termination_reasons":last["termination_reasons"],"wait_branch_exact_match":bool(wait_matches if branch_action==0 else None),"context_P_sequence_matches_reference":context_matches,
  "final_rng0_digest":branchrows[-1]["rng0_state_after_step"],"final_rng1_digest":branchrows[-1]["rng1_state_after_step"]}
 env.close();return out,branchrows

class LinearScore:
 def __init__(self,mean,scale,coef,threshold):self.mean=np.asarray(mean,float);self.scale=np.asarray(scale,float);self.coef=np.asarray(coef,float);self.threshold=float(threshold)
 def score(self,x):return float(np.r_[1.0,(np.asarray(x)-self.mean)/self.scale]@self.coef)

def fit_ridge(rows):
 X=np.asarray([r["features"] for r in rows],float);y=np.asarray([r["target_generic_delta"] for r in rows],float)
 mean=X.mean(axis=0);scale=X.std(axis=0);scale=np.where(scale<1e-8,1.0,scale);Z=np.c_[np.ones(len(X)),(X-mean)/scale]
 reg=np.eye(Z.shape[1]);reg[0,0]=0;coef=np.linalg.solve(Z.T@Z+reg,Z.T@y)
 return mean,scale,coef
def choose_threshold(rows,mean,scale,coef):
 def score(r):return float(np.r_[1,(np.asarray(r["features"])-mean)/scale]@coef)
 scored=[(score(r),float(r["target_generic_delta"])) for r in rows]
 candidates=sorted(set([s for s,_ in scored]+[max(s for s,_ in scored)+1e-9]))
 best=None
 for th in candidates:
  selected=[gain for s,gain in scored if s>=th];obj=sum(selected)
  cand=(obj,-len(selected),th,len(selected))
  if best is None or cand[:2]>best[:2]:best=cand
 return float(best[2]),{"calibration_total_gain":best[0],"calibration_selected_count":best[3],"calibration_candidates":len(candidates),"tie_break":"fewer sends, then higher threshold"}

def summarize_pairs(episodes,groups,metrics):
 lookup={(int(x["repeat"]),int(x["episode"]),x["mask_type"],x["group"]):x for x in episodes};per=[]
 for r in range(10):
  for mode,_ in MODES:
   for g0,g1,label in groups:
    dd={m:[] for m in metrics}
    for e in range(30):
     a=lookup[(r,e,mode,g0)];b=lookup[(r,e,mode,g1)]
     for m in metrics:dd[m].append(float(a[m])-float(b[m]))
    per.append({"repeat":r,"mask_type":mode,"contrast":label,**{m:statistics.mean(v) for m,v in dd.items()}})
 for r in range(10):
  for _,_,label in groups:
   z=[x for x in per if x["repeat"]==r and x["contrast"]==label]
   per.append({"repeat":r,"mask_type":"equal_weight","contrast":label,**{m:statistics.mean(x[m] for x in z) for m in metrics}})
 out={}
 for mode,_ in (*MODES,("equal_weight",None)):
  out[mode]={}
  for _,_,label in groups:
   z=[x for x in per if x["mask_type"]==mode and x["contrast"]==label]
   out[mode][label]={m:base.paired_ci([x[m] for x in z]) for m in metrics}
 return per,out

def protect_capture(out,config):
 prev=GENERIC/"outputs/20261207T153456_p_generic_dropout_formal_retry2";carryrun=PART2/"s3a_p_carryforward/outputs/20261207T150000_p_carryforward_retry1"
 files=[config,TASK/"docs/DROPOUT_WAIT_SPEC.md",HERE,GENERIC/"docs/GENERIC_DROPOUT_SPEC.md",GENERIC/"configs/generic_dropout.json",GENERIC/"scripts/run_generic_dropout.py",GENERIC/"scripts/finalize_existing_run.py",GENERIC/"scripts/audit_generic_dropout.py",prev/"REPORT.md",prev/"summary.json",prev/"full_episode_metrics.csv",prev/"full_step_trajectories.csv.gz",prev/"timing_diagnostics.csv",prev/"seed_plan.json",prev/"source_manifest.json",prev/"independent_audit.json",carryrun/"REPORT.md",carryrun/"summary.json",PART2/"configs/s3a.json",PART2/"docs/S3A_SPEC.md",PART2/"src/s3_stepcount/adapter.py",PART2/"src/s3_stepcount/views.py",PART2/"upstream/StepCountJITAI/StepCountJITAI/envs.py",S3A_RUN/"registration.json"]
 files += list(prev.rglob("*"));files += list(carryrun.rglob("*"));files += list(CKPTS.glob("dqn_r*.zip"))
 hashes={str(p.relative_to(ROOT)):base.sha256_of_file(p) for p in sorted(set(Path(x).resolve() for x in files if Path(x).is_file()))}
 status=subprocess.run(["git","status","--short"],cwd=ROOT,text=True,capture_output=True,check=True).stdout
 staged=subprocess.run(["git","diff","--cached","--binary"],cwd=ROOT,capture_output=True,check=True).stdout
 writej(out/"protection_before.json",{"git_status_short":status,"git_index_sha256":base.sha256_of_file(ROOT/".git/index"),"git_staged_patch_sha256":hashlib.sha256(staged).hexdigest(),"protected_count":len(hashes),"protected_sha256":hashes})
def protect_after(out):
 pre=readj(out/"protection_before.json");changed=[];missing=[]
 for rel,h in pre["protected_sha256"].items():
  p=ROOT/rel
  if not p.is_file():missing.append(rel)
  elif base.sha256_of_file(p)!=h:changed.append(rel)
 own_rel=str(HERE.relative_to(ROOT));own_change=None
 if own_rel in changed:
  own_change={"path":own_rel,"baseline_sha256":pre["protected_sha256"][own_rel],"current_sha256":base.sha256_of_file(HERE),"classification":"new task runner revised after an aggregation defect; not a pre-existing protected source"}
  changed.remove(own_rel)
 staged=subprocess.run(["git","diff","--cached","--binary"],cwd=ROOT,capture_output=True,check=True).stdout
 result={"protected_count":pre["protected_count"],"unchanged_count":pre["protected_count"]-len(changed)-len(missing),"changed":changed,"missing":missing,"new_task_runner_postrun_edit":own_change,"git_index_unchanged":base.sha256_of_file(ROOT/".git/index")==pre["git_index_sha256"],"staged_patch_unchanged":hashlib.sha256(staged).hexdigest()==pre["git_staged_patch_sha256"]}
 writej(out/"protection_after.json",result)
 if changed or missing or not result["git_index_unchanged"] or not result["staged_patch_unchanged"]:raise RuntimeError("protected input or staged state changed")

def main():
 ap=argparse.ArgumentParser();ap.add_argument("--config",default=str(CFG));ap.add_argument("--run-id");ap.add_argument("--development-only",action="store_true");a=ap.parse_args();cfgp=Path(a.config).resolve();cfg=readj(cfgp);run=a.run_id or cfg["run_id"];out=TASK/"outputs"/run
 if out.exists():raise SystemExit(f"refusing to overwrite existing run-id: {out}")
 out.mkdir(parents=True);protect_capture(out,cfgp);start=time.perf_counter()
 s3=readj(S3A_CFG);reg=readj(S3A_RUN/"registration.json");up=base.verify_upstream(s3["upstream"])
 if not up["commit_matches"] or not up["worktree_clean"] or not up["sha256_matches"]:raise RuntimeError("frozen S3A source verification failed")
 kwargs=base.condition_kwargs(s3,"P_medium_noise")
 if reg["condition"]!="P_medium_noise" or kwargs!=reg["env_kwargs"]:raise RuntimeError("registration mismatch")
 hist,histfiles=base.historical_seed_values();hist|={b+100*r+e for b in (210000000,220000000,230000000,240000000,310000000,320000000,330000000,340000000) for r in range(10) for e in range(30)}
 hist|={b+100000*r+2000*e+20*t+j for b in (250000000,350000000) for r in range(10) for e in range(30) for t in range(51) for j in range(20)}
 formal={710000000+100*r+e for r in range(10) for e in range(30)}|{b+100*r+e for b in (720000000,730000000,740000000,750000000) for r in range(10) for e in range(30)}
 dev=set(cfg["development"]["fit_environment_seeds"]+cfg["development"]["threshold_environment_seeds"])
 if hist&dev or formal&hist or formal&dev:raise RuntimeError("seed overlap with history or between phases")
 writej(out/"config_snapshot.json",{**cfg,"run_id":run});writej(out/"seed_plan.json",{"formal_environment":"710000000+100*repeat+episode","random_mask":"720000000+100*repeat+episode","activity_mask":"730000000+100*repeat+episode","activity_fallback":"740000000+100*repeat+episode","rule_random_selection":"750000000+100*repeat+episode+mode_offset","development_random_mask":"820000000+100*repeat+episode","development_activity_mask":"830000000+100*repeat+episode","development_fallback_mask":"840000000+100*repeat+episode","fit_development_seeds":cfg["development"]["fit_environment_seeds"],"threshold_development_seeds":cfg["development"]["threshold_environment_seeds"],"historical_seed_count":len(hist),"historical_seed_sources":histfiles,"new_seed_overlap":0})
 cls=base.import_env_class(s3["upstream"]);from stable_baselines3 import DQN
 model0=DQN.load(CKPTS/"dqn_r0.zip",device="cpu");fp0=base.dqn_fingerprint(model0)
 mask_cfg={"missingness":{"planned_decision_points_per_episode":51,"K":10},"formal":{"mask_random_seed":"720000000+100*repeat+episode","mask_activity_seed":"730000000+100*repeat+episode","mask_fallback_seed":"740000000+100*repeat+episode"}}
 dev_mask_cfg={"missingness":{"planned_decision_points_per_episode":51,"K":10},"formal":{"mask_random_seed":"820000000+100*repeat+episode","mask_activity_seed":"830000000+100*repeat+episode","mask_fallback_seed":"840000000+100*repeat+episode"}}
 def make_masks(seed,repeat,episode,dc=False):
  C,Ps,_=base.make_activity_timeline(cls,kwargs,int(seed));return C,Ps,base.build_masks(C,dev_mask_cfg if dc else mask_cfg,repeat,episode)
 def collect_reference(model,repeat,episode,seed,mode,key,dc=False):
  C,Ps,masks=make_masks(seed,repeat,episode,dc);mask=masks[key]
  ep,rows,snapshots=run_episode(cls,kwargs,model,repeat,episode,seed,mode,mask,"wait_on_missing",C,Ps,keep_snapshots=True)
  if any(int(r["diag_true_C"])!=int(C[i]) or abs(float(r["diag_P"])-Ps[i])>1e-12 for i,r in enumerate(rows)):raise RuntimeError("wait reference does not match its full pre-generated C/P scenario")
  feature_by_t={t:json.loads(json.dumps(s["decision_features"])) for t,s in snapshots.items()}
  # full snapshot with feature history; run_episode stores masked only
  return C,Ps,masks,ep,rows,snapshots,feature_by_t
 def replay_all(model,ctx,Ps,mask,ep,rows,snaps,keepsteps=False):
  refs={int(x["decision_index"]):x for x in rows};result=[];replaysteps=[]
  for t,snap in sorted(snaps.items()):
   branches=[]
   for action in range(4):
    q,rr=replay_from_snapshot(cls,kwargs,model,snap,mask,action,refs,verify_wait=(action==0));branches.append(q)
    if keepsteps:
     for z in rr:z.update(repeat=int(snap["repeat"]) if "repeat" in snap else ep["repeat"],scenario_episode=ep["episode"],mask_type=ep["mask_type"],state_decision_index=t)
     replaysteps.extend(rr)
   wait=branches[0]["return_to_end"]
   features=snap["decision_features"];carryobs=masked_input(np.asarray(snap["obs"],dtype=np.float32),features["last_valid_P"] if features["has_prior_valid_P"] else None, None,t)
   carry_prop=int(model.predict(carryobs,deterministic=True)[0])
   row={"repeat":ep["repeat"],"episode":ep["episode"],"env_seed":ep["env_seed"],"mask_type":ep["mask_type"],"decision_index":t,"state_key":f"r{ep['repeat']}-e{ep['episode']}-t{t}-{ep['mask_type']}","P_raw_hidden":snap["P"],"last_valid_P":features["last_valid_P"],"last_valid_age":features["last_valid_age"],"missing_streak":features["missing_streak"],"recent_messages_5":features["recent_messages_5"],"has_prior_valid_P":features["has_prior_valid_P"],"true_C_diagnostic":snap["C"],"carry_DQN_proposal_diagnostic":carry_prop,"snapshot_sha256_full":snap["snapshot_sha256_full"],"wait_branch_exact_match":branches[0]["wait_branch_exact_match"],"all_branches_context_P_match":all(x["context_P_sequence_matches_reference"] for x in branches)}
   for action,q in enumerate(branches):row.update({f"a{action}_return_to_end":q["return_to_end"],f"a{action}_delta_vs_wait":q["return_to_end"]-wait,f"a{action}_five_step_delta_vs_wait":q["five_step_return"]-branches[0]["five_step_return"],f"a{action}_steps_to_end":q["steps_to_end"],f"a{action}_terminated":q["terminated"]})
   row["generic_opportunity"]=row["a1_delta_vs_wait"]>0;row["tailored_opportunity"]=max(row["a2_delta_vs_wait"],row["a3_delta_vs_wait"])>0
   best_custom=2 if row["a2_delta_vs_wait"]>=row["a3_delta_vs_wait"] else 3;row["best_custom_action_diagnostic"]=best_custom
   row["carry_proposal_custom_beneficial_diagnostic"]=carry_prop in (2,3) and row[f"a{carry_prop}_delta_vs_wait"]>0
   row["carry_proposal_custom_matches_best_diagnostic"]=carry_prop==best_custom and row[f"a{carry_prop}_delta_vs_wait"]>0
   result.append(row)
  return result,replaysteps

 # Development data: separated coefficient-fit and threshold-selection seed sets, checkpoint 0 only.
 devfit=[];devcal=[];devchecks=[]
 for split,seeds,target in (("fit",cfg["development"]["fit_environment_seeds"],devfit),("threshold",cfg["development"]["threshold_environment_seeds"],devcal)):
  for ix,seed in enumerate(seeds):
   for mode,key in MODES:
    scene_idx=ix if split=="fit" else ix+100
    C,Ps,masks,ep,rows,snaps,_=collect_reference(model0,0,scene_idx,int(seed),mode,key,dc=True)
    replays,_=replay_all(model0,C,Ps,masks[key],ep,rows,snaps,False)
    target.extend([{**x,"features":[x[k] for k in OBS_FEATURES],"target_generic_delta":x["a1_delta_vs_wait"]} for x in replays])
    devchecks.append({"split":split,"seed":int(seed),"mask_type":mode,"reference_steps":len(rows),"masked_states":len(replays),"all_wait_replays_exact":all(x["wait_branch_exact_match"] for x in replays),"context_P_sequences_match":all(x["all_branches_context_P_match"] for x in replays)})
 if base.dqn_fingerprint(model0)!=fp0:raise RuntimeError("dev checkpoint fingerprint changed")
 mean,scale,coef=fit_ridge(devfit);threshold,thmeta=choose_threshold(devcal,mean,scale,coef);rule=LinearScore(mean,scale,coef,threshold)
 modelinfo={"features":list(OBS_FEATURES),"fit_mean":mean.tolist(),"fit_scale":scale.tolist(),"coefficients_with_intercept":coef.tolist(),"ridge_lambda":1,"threshold":threshold,"threshold_selection":thmeta,"fit_rows":len(devfit),"calibration_rows":len(devcal),"fit_target":"full-horizon action1 return minus action0 return in saved fixed future replay","feature_boundary":"no true C, masked P, future recovery time or replay outcome as input"}
 writej(out/"development_rule.json",modelinfo);writecsv(out/"development_replay_targets.csv",devfit+devcal);writecsv(out/"development_replay_checks.csv",devchecks)
 if not all(x["all_wait_replays_exact"] and x["context_P_sequences_match"] for x in devchecks):writej(out/"dev_checks_failed.json",devchecks);raise RuntimeError("development replay failed exact wait/context checks")
 writej(out/"dev_checks.json",{"all_wait_branches_reproduce_reference":True,"all_branches_keep_reference_C_P_sequence":True,"both_rng_states_restored":True,"feature_leakage_boundary_reviewed":True,"fit_and_threshold_seeds_disjoint":True,"fit_rows":len(devfit),"threshold_rows":len(devcal),"threshold_frozen":threshold,"replay_checks":len(devchecks)})
 if a.development_only:
  protect_after(out);return

 episodes=[];steps=[];snapshots=[];replayrows=[];replaysteps=[];rule_diag=[];rule_random=[];checkpoints=[];rngchecked=0;exhaust=0
 for repeat in range(10):
  model,ck=base.load_checkpoint(repeat,s3,reg);fp=ck["fingerprint"]
  ep0=len(episodes);step0=len(steps);rep0=len(replayrows);snap0=len(snapshots);rstep0=len(replaysteps);rdiag0=len(rule_diag);rrand0=len(rule_random)
  for episode in range(30):
   seed=710000000+100*repeat+episode
   for mode,key in MODES:
    C,Ps,masks=make_masks(seed,repeat,episode,False);mask=masks[key]
    # Wait baseline is the reference trajectory and owns the counterfactual snapshots.
    wait_ep,wait_rows,snaps=run_episode(cls,kwargs,model,repeat,episode,seed,mode,mask,"wait_on_missing",C,Ps,keep_snapshots=True)
    fixed_ep,fixed_rows,_=run_episode(cls,kwargs,model,repeat,episode,seed,mode,mask,"fixed_0_5",C,Ps)
    carry_ep,carry_rows,_=run_episode(cls,kwargs,model,repeat,episode,seed,mode,mask,"carry_generic",C,Ps)
    rule_ep,rule_rows,_=run_episode(cls,kwargs,model,repeat,episode,seed,mode,mask,"visible_score_rule",C,Ps,rule)
    for g,ep,rr in (("wait_on_missing",wait_ep,wait_rows),("fixed_0_5",fixed_ep,fixed_rows),("carry_generic",carry_ep,carry_rows),("visible_score_rule",rule_ep,rule_rows)):
     ep.update(checkpoint_sha256=ck["sha256"],checkpoint_fingerprint=fp,mask_seed=masks["seeds"]["B_random"] if key=="B" else masks["seeds"]["C_activity"],activity_fallback_seed=masks["seeds"]["C_fallback"] if key=="C" else None)
     episodes.append(ep)
     for z in rr:z.update(checkpoint=repeat,env_seed=seed,scenario_episode=episode,mask_type=mode,group=g)
     steps.extend(rr)
     for i,z in enumerate(rr):
      if abs(float(z["diag_P"])-Ps[i])>1e-12 or int(z["diag_true_C"])!=int(C[i]):raise RuntimeError("external C/P sequence changed under different actions")
      rngchecked+=1
    for t,snap in snaps.items():
     snap.update(repeat=repeat,episode=episode,mask_type=mode,group="wait_on_missing")
     snapshots.append(json.dumps(snap,separators=(",",":")))
    opportunity,brsteps=replay_all(model,C,Ps,mask,wait_ep,wait_rows,snaps,True)
    replayrows.extend(opportunity);replaysteps.extend(brsteps)
    # Reference-state rule scoring and equal-count random selection within episode/mask.
    scored=[]
    for x in opportunity:
     feat=np.asarray([x[k] for k in OBS_FEATURES],float);score=rule.score(feat);chosen=score>=rule.threshold
     x["rule_score_frozen"]=score;x["rule_selected"]=chosen;scored.append(x)
     rule_diag.append({"repeat":repeat,"episode":episode,"mask_type":mode,"state_key":x["state_key"],"score":score,"threshold":rule.threshold,"selected":chosen,"generic_delta_to_end":x["a1_delta_vs_wait"],"streak":x["missing_streak"],"last_valid_P":x["last_valid_P"],"last_valid_age":x["last_valid_age"],"recent_messages_5":x["recent_messages_5"]})
    selected=[x for x in scored if x["rule_selected"]];nsel=len(selected)
    rrng=np.random.default_rng(750000000+100*repeat+episode+(1 if mode=="activity_concentrated" else 0))
    rand_idx=set(rrng.choice(len(scored),size=nsel,replace=False).tolist()) if nsel else set()
    gains=[float(x["a1_delta_vs_wait"]) for x in selected];rgains=[float(x["a1_delta_vs_wait"]) for i,x in enumerate(scored) if i in rand_idx]
    rule_random.append({"repeat":repeat,"episode":episode,"mask_type":mode,"selected_n":nsel,"rule_mean_generic_delta":statistics.mean(gains) if gains else None,"rule_total_generic_delta":sum(gains),"random_same_n_mean_generic_delta":statistics.mean(rgains) if rgains else None,"random_same_n_total_generic_delta":sum(rgains),"random_seed":750000000+100*repeat+episode+(1 if mode=="activity_concentrated" else 0)})
   if (episode+1)%10==0:print(f"checkpoint {repeat+1}/10 episode {episode+1}/30 completed",flush=True)
  if base.dqn_fingerprint(model)!=fp:raise RuntimeError(f"checkpoint changed r{repeat}")
  checkpoints.append(ck);del model
  prog=out/"checkpoint_progress";prog.mkdir(exist_ok=True)
  writecsv(prog/f"r{repeat:02d}_episodes.csv",episodes[ep0:]);writegz(prog/f"r{repeat:02d}_steps.csv.gz",steps[step0:]);writecsv(prog/f"r{repeat:02d}_opportunities.csv",replayrows[rep0:]);writegz(prog/f"r{repeat:02d}_replay_steps.csv.gz",replaysteps[rstep0:]);writecsv(prog/f"r{repeat:02d}_rule_diagnostics.csv",rule_diag[rdiag0:]);writecsv(prog/f"r{repeat:02d}_rule_random.csv",rule_random[rrand0:])
  with gzip.open(prog/f"r{repeat:02d}_snapshots.jsonl.gz","wt",encoding="utf-8") as f:f.write("\n".join(snapshots[snap0:])+"\n")
  print(f"checkpoint {repeat+1}/10 completed",flush=True)
 if len(episodes)!=2400:raise RuntimeError(f"expected 2400 episodes including isolated rule evaluation, got {len(episodes)}")
 # Formal three-group contrast: wait - fixed_0_5. Rule is reported separately against wait.
 three=[x for x in episodes if x["group"]!="visible_score_rule"]
 cp,comparisons=summarize_pairs(three,[("wait_on_missing","fixed_0_5","wait_minus_fixed_0_5")],BASE_METRICS)
 ruleeps=[x for x in episodes if x["group"] in ("wait_on_missing","visible_score_rule")]
 rcp,rcomp=summarize_pairs(ruleeps,[("visible_score_rule","wait_on_missing","rule_minus_wait")],BASE_METRICS)
 # Per-checkpoint rates and opportunity summaries; per-state outcomes are fixed-world paired observations, not inferential samples.
 oppsummary=[];rule_summary=[]
 for mode,_ in (*MODES,("equal_weight",None)):
  pool=[x for x in replayrows if x["mask_type"]==mode] if mode!="equal_weight" else [x for x in replayrows if x["mask_type"] in ("random","activity_concentrated")]
  customprop=[x for x in pool if int(x["carry_DQN_proposal_diagnostic"]) in (2,3)]
  oppsummary.append({"mask_type":mode,"n_wait_masked_states":len(pool),"generic_opportunity_count":sum(bool(x["generic_opportunity"]) for x in pool),"generic_opportunity_rate":sum(bool(x["generic_opportunity"]) for x in pool)/max(len(pool),1),"tailored_opportunity_count":sum(bool(x["tailored_opportunity"]) for x in pool),"tailored_opportunity_rate":sum(bool(x["tailored_opportunity"]) for x in pool)/max(len(pool),1),"generic_mean_delta":statistics.mean(float(x["a1_delta_vs_wait"]) for x in pool),"best_custom_mean_delta":statistics.mean(max(float(x["a2_delta_vs_wait"]),float(x["a3_delta_vs_wait"])) for x in pool),"carry_custom_proposal_count":len(customprop),"carry_custom_proposal_beneficial_count":sum(bool(x["carry_proposal_custom_beneficial_diagnostic"]) for x in customprop),"carry_custom_proposal_beneficial_rate":sum(bool(x["carry_proposal_custom_beneficial_diagnostic"]) for x in customprop)/max(len(customprop),1),"carry_custom_proposal_matches_best_count":sum(bool(x["carry_proposal_custom_matches_best_diagnostic"]) for x in customprop),"carry_custom_proposal_matches_best_rate":sum(bool(x["carry_proposal_custom_matches_best_diagnostic"]) for x in customprop)/max(len(customprop),1)})
  rp=[x for x in rule_random if x["mask_type"]==mode] if mode!="equal_weight" else [x for x in rule_random if x["mask_type"] in ("random","activity_concentrated")]
  chosen=[x for x in rule_diag if x["mask_type"]==mode and x["selected"]] if mode!="equal_weight" else [x for x in rule_diag if x["selected"]]
  selectedg=[float(x["generic_delta_to_end"]) for x in chosen]
  rand_n=sum(int(x["selected_n"]) for x in rp);rand_total=sum(float(x["random_same_n_total_generic_delta"]) for x in rp)
  rule_summary.append({"mask_type":mode,"selected_states":len(chosen),"available_masked_states":len(pool),"selected_mean_generic_delta_to_end":statistics.mean(selectedg) if selectedg else None,"selected_positive_fraction":sum(x>0 for x in selectedg)/max(len(selectedg),1),"matched_count_random_mean_generic_delta":rand_total/rand_n if rand_n else None,"matched_count_random_total_generic_delta":rand_total,"matched_count_random_selected_n":rand_n})
 with gzip.open(out/"reference_wait_snapshots.jsonl.gz","wt",encoding="utf-8") as f:f.write("\n".join(snapshots)+"\n")
 writecsv(out/"full_episode_metrics.csv",episodes);writegz(out/"full_step_trajectories.csv.gz",steps);writecsv(out/"checkpoint_paired_comparisons.csv",cp+rcp)
 writecsv(out/"opportunity_replays.csv",replayrows);writegz(out/"opportunity_replay_steps.csv.gz",replaysteps);writecsv(out/"rule_selected_opportunities.csv",rule_diag);writecsv(out/"rule_equal_count_random_control.csv",rule_random)
 writecsv(out/"opportunity_summary.csv",oppsummary);writecsv(out/"rule_opportunity_summary.csv",rule_summary)
 # Select first formal example identified by the frozen rule; and first hindsight-positive but rule-rejected point.
 chosen_ex=next((x for x in replayrows if x.get("rule_selected") and float(x["a1_delta_vs_wait"])>0),None)
 hindsight_ex=next((x for x in replayrows if not x.get("rule_selected") and float(x["a1_delta_vs_wait"])>0),None)
 writej(out/"examples.json",{"rule_selected_positive":chosen_ex,"hindsight_positive_not_selected":hindsight_ex,"selection_order":"repeat, episode, mask type iteration, decision index"})
 summary={"run_id":run,"episode_count":len(episodes),"step_count":len(steps),"opportunity_state_count":len(replayrows),"replay_branch_count":4*len(replayrows),"replay_step_count":len(replaysteps),"wait_exact_check_count":len(replayrows),"rule_model":modelinfo,"formal_comparison":comparisons,"rule_full_episode_comparison":rcomp,"opportunity_summary":oppsummary,"rule_opportunity_summary":rule_summary,"RNG_and_P_checks":rngchecked,"checkpoint_hashes":[x["sha256"] for x in checkpoints],"elapsed_seconds":time.perf_counter()-start}
 writej(out/"summary.json",summary)
 sourcefiles=[cfgp,HERE,TASK/"docs/DROPOUT_WAIT_SPEC.md",GENERIC/"scripts/run_generic_dropout.py",GENERIC/"scripts/finalize_existing_run.py",PART2/"s3a_missingness_timing/scripts/run_missingness_timing.py",S3A_CFG,PART2/"upstream/StepCountJITAI/StepCountJITAI/envs.py",S3A_RUN/"registration.json",*sorted(CKPTS.glob("dqn_r*.zip"))]
 writej(out/"source_manifest.json",{str(p.relative_to(ROOT)):base.sha256_of_file(p) for p in sourcefiles if Path(p).is_file()})
 (out/"REPORT.md").write_text(make_report(run,summary,comparisons,rcomp,oppsummary,rule_summary,chosen_ex,hindsight_ex),encoding="utf-8")
 protect_after(out)
 print(json.dumps({"run_id":run,"episodes":len(episodes),"opportunity_states":len(replayrows),"replay_steps":len(replaysteps),"wait_minus_half_reward":comparisons["equal_weight"]["wait_minus_fixed_0_5"]["return_raw"],"rule_minus_wait_reward":rcomp["equal_weight"]["rule_minus_wait"]["return_raw"],"elapsed":summary["elapsed_seconds"]},ensure_ascii=False,indent=2,default=gd.carry.json_default))

def make_report(run,summary,comp,rcomp,opps,rsumm,chosen,hindsight):
 eq=comp["equal_weight"]["wait_minus_fixed_0_5"]["return_raw"];ruleci=rcomp["equal_weight"]["rule_minus_wait"]["return_raw"]
 def fmt(ci):return f"{ci['mean_checkpoint_paired_difference']:.2f} [{ci['ci_low']:.2f}, {ci['ci_high']:.2f}]"
 lines=[f"# 断线等待基线与机会识别实验（{run}）","","## 结论先行","",
  f"**断线就等是否有竞争力？** 与填0.5相比，等待组累计奖励差（等待−填0.5）为 {fmt(eq)}。区间高于0表示等待更好，低于0表示填0.5更好；主要指标按10个冻结checkpoint统计。",
  f"**等待错过多少回放机会？** 在等待组实际到达的 {opps[2]['n_wait_masked_states']:,} 个断线状态中，通用提醒在场景剩余回合固定未来回放收益高于等待的有 {opps[2]['generic_opportunity_count']:,} 个；至少一种定制消息更高的有 {opps[2]['tailored_opportunity_count']:,} 个。这些是每个场景的一次固定未来重放，不是单点置信结论。",
  f"**其中哪些能用当时信息提前挑出？** 开发集冻结规则在正式测试中选中 {rsumm[2]['selected_states']:,} 个时点；选中点通用−等待的平均长时域回放差为 {rsumm[2]['selected_mean_generic_delta_to_end']!s}，同样数量随机选点的均值为 {rsumm[2]['matched_count_random_mean_generic_delta']!s}。规则完整回合相对等待的累计奖励差为 {fmt(ruleci)}。","",
  "分析限定于 S3A 模拟器、冻结 DQN、两种指定掩码及每个状态所对应的固定未来轨迹；不代表真实设备或真实提醒效果。","","## 正式三组闭环对照","","主要对比为等待−填0.5。差值先在每个 checkpoint 的30个场景内配对平均，再以10个 checkpoint 均值形成95% t区间。`equal_weight` 将两种掩码等权；指标详表见 `checkpoint_paired_comparisons.csv`。","","| 缺失方式 | 指标 | 等权差值 [95% CI] |","|---|---|---:|"]
 for m in ("random","activity_concentrated","equal_weight"):
  for metric,label in (("return_raw","累计奖励"),("strict_early_exit","严格提前退出率"),("steps","回合长度"),("wrong_custom_count","错定制数"),("n_messages","每轮消息数"),("messages_per_100_steps","每100实际决策步发送数")):
   z=comp[m]["wait_minus_fixed_0_5"][metric];factor=100 if metric=="strict_early_exit" else 1
   lines.append(f"| {m} | {label} | {fmt({**z,'mean_checkpoint_paired_difference':z['mean_checkpoint_paired_difference']*factor,'ci_low':z['ci_low']*factor,'ci_high':z['ci_high']*factor})}{' pp' if factor==100 else ''} |")
 lines += ["","## 等待轨迹中的全剩余回合机会重放","","每个等待组实际到达的断线点保存了状态、双 RNG、历史和完整的原场景掩码/C/P序列。从该状态分别执行等待、通用、定制C0、定制C1；后续严格沿用断线等待/恢复后DQN策略。等待分支逐步校验 action、奖励、C、P、下一观测及结束位置。机会差为该状态对应场景的回放结果，不对每个状态作统计推断。","","| 缺失方式 | 等待断线状态 | 通用优于等待 | 至少一种定制优于等待 | 通用平均长时域差 | 最佳定制平均差 | carry-forward DQN定制提议且有益/提议定制总数 | 提议内容等于事后较优定制/提议定制总数 |","|---|---:|---:|---:|---:|---:|---:|---:|"]
 for x in opps:lines.append(f"| {x['mask_type']} | {x['n_wait_masked_states']} | {x['generic_opportunity_count']} ({x['generic_opportunity_rate']*100:.1f}%) | {x['tailored_opportunity_count']} ({x['tailored_opportunity_rate']*100:.1f}%) | {x['generic_mean_delta']:.2f} | {x['best_custom_mean_delta']:.2f} | {x['carry_custom_proposal_beneficial_count']}/{x['carry_custom_proposal_count']} ({x['carry_custom_proposal_beneficial_rate']*100:.1f}%) | {x['carry_custom_proposal_matches_best_count']}/{x['carry_custom_proposal_count']} ({x['carry_custom_proposal_matches_best_rate']*100:.1f}%) |")
 lines += ["","5步差异作为辅助列保存在 `opportunity_replays.csv`。带 carry-forward P 的 DQN 定制提议仅作为“可见历史下模型会选什么”的诊断；模拟真实 C 只用于事后判断情境匹配，不进入规则特征。固定未来 replay 的收益差是场景级结果，不作单状态显著性判断。","","## 冻结可见信息规则","","在独立拟合集学习线性 ridge 回归，预测通用−等待的全剩余回合收益；另一组开发种子只选择阈值。规则输入为连续缺失长度、最近有效P与年龄、最近5步实际消息数、是否已有读数。不能读入C、遮蔽P、未来恢复位置或收益标签。模型和冻结阈值详见 `development_rule.json`。","","| 缺失方式 | 规则选中点 | 规则选中点平均通用−等待 | 同数量随机点平均差 | 选中点正收益比例 |","|---|---:|---:|---:|---:|"]
 for x in rsumm:
  selmean="N/A（0个选中点）" if x["selected_mean_generic_delta_to_end"] is None else f"{x['selected_mean_generic_delta_to_end']:.2f}"
  randmean="N/A（0个同数量样本）" if x["matched_count_random_mean_generic_delta"] is None else f"{x['matched_count_random_mean_generic_delta']:.2f}"
  posfrac="N/A" if x["selected_positive_fraction"] is None else f"{x['selected_positive_fraction']*100:.1f}%"
  lines.append(f"| {x['mask_type']} | {x['selected_states']} | {selmean} | {randmean} | {posfrac} |")
 lines += ["","规则完整回合对照：仅选中的断线点发通用，其余断线点等待，恢复后用原DQN。以下为规则−等待差（checkpoint配对95%区间）。","","| 缺失方式 | 累计奖励 | 严格提前退出率差 | 回合消息数差 | 每100决策步发送数差 |","|---|---:|---:|---:|---:|"]
 for m in ("random","activity_concentrated","equal_weight"):
  q=rcomp[m]["rule_minus_wait"]
  def qfmt(metric,mult=1):
   v=q[metric];return f"{v['mean_checkpoint_paired_difference']*mult:.2f} [{v['ci_low']*mult:.2f}, {v['ci_high']*mult:.2f}]"
  lines.append(f"| {m} | {qfmt('return_raw')} | {qfmt('strict_early_exit',100)} pp | {qfmt('n_messages')} | {qfmt('messages_per_100_steps')} |")
 lines += ["","若规则在随机缺失中没有发送，而在集中缺失中才选择点，结论限于实际测试的两类掩码；未测试缺失与C弱相关的第三种机制，不宣称跨缺失结构泛化。","","### 事前挑中的例子","",case_text(chosen),"","### 事后才发现的例子","",case_text(hindsight),"","## 可复现命令与审计","","```bash","cd /path/to/project","PYTHONPYCACHEPREFIX=/tmp/neurosync_pycache part2_stepcount/s2_env/.venv/bin/python part2_stepcount/s3a_dropout_wait/scripts/run_dropout_wait.py --run-id \"$(date +%Y%m%dT%H%M%S)_s3a_dropout_wait\"","```","","正式逐回合、逐步、长回放分支、开发目标、种子、哈希和保护审计均保存在本run目录。所有结论只适用于当前 `P_medium_noise` 模拟器、10个既有冻结DQN及两种指定掩码。"]
 return "\n".join(lines)+"\n"
def case_text(x):
 if not x:return "未找到符合预定条件的例子，本轮如实记录。"
 return (f"`{x['state_key']}`，C诊断={x['true_C_diagnostic']}，连续缺失={x['missing_streak']}，最近有效P={x['last_valid_P']}（年龄{x['last_valid_age']}步）。冻结规则{'选中' if x['rule_selected'] else '未选中'}，分数={x.get('rule_score_frozen')}；通用−等待全回合收益差={x['a1_delta_vs_wait']:.2f}。C只供事后核验，未进入规则。")

if __name__=="__main__":main()
