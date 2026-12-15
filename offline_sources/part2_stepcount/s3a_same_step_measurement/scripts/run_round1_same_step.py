#!/usr/bin/env python3
"""Paired same-decision extra-reading pilot using frozen S3A B checkpoints."""
from __future__ import annotations

import argparse, csv, gzip, hashlib, json, math, os, platform, subprocess, sys, time, copy
from pathlib import Path

import numpy as np
from scipy import stats

HERE=Path(__file__).resolve(); TASK=HERE.parents[1]; PART2=TASK.parent; ROOT=PART2.parent
os.environ.setdefault("OMP_NUM_THREADS","1"); os.environ.setdefault("MKL_NUM_THREADS","1"); os.environ.setdefault("OPENBLAS_NUM_THREADS","1")
sys.path[:0]=[str(PART2/"s3a_wait_for_reading"/"scripts"),str(PART2/"s3a_missingness_timing"/"scripts"),str(PART2/"src"),str(PART2/"s3a_dqn_hs_compare"/"src")]
import run_wait_for_reading_pilot as prior
from s1_stepcount.upstream import import_env_class, sha256_of_file, verify_upstream
from s2_stepcount.policies import dqn_fingerprint
from s3_stepcount.views import condition_kwargs

BASE=prior.base; S3A_CFG=PART2/"configs/s3a.json"
CONFIG=TASK/"configs/round1_same_step_measurement_frozen.json"
DESIGN=TASK/"outputs/20261212T2248_same_step_measurement_design"
RUN_DEFAULT="20261212T1850_same_step_measurement_r1_retry1"
NREP=5; NEP=30; NFUT=20; TARGETS=(10,25,40); EPS=1e-6; SIGMA=.4

def readj(p): return json.loads(Path(p).read_text(encoding="utf-8"))
def writej(p,x):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(x,ensure_ascii=False,indent=2,default=json_default)+"\n",encoding="utf-8")
def json_default(x):
    if isinstance(x,(np.integer,)):return int(x)
    if isinstance(x,(np.floating,)):return float(x)
    if isinstance(x,(np.bool_,)):return bool(x)
    if isinstance(x,np.ndarray):return x.tolist()
    if callable(x):return {"unsupported_callable":getattr(x,"__qualname__",repr(x))}
    raise TypeError(type(x).__name__)
def write_csv(path,rows):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    if not rows:path.write_text("",encoding="utf-8");return
    with path.open("w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)),extrasaction="ignore");w.writeheader();w.writerows(rows)
def digest(x):return hashlib.sha256(json.dumps(x,sort_keys=True,separators=(",",":"),default=json_default).encode()).hexdigest()
def seed_ref(r,e):return 1510000000+30*r+e
def seed_future(r,e,f):return 1520000000+600*r+20*e+f
def seed_read(r,e,f):return 1530000000+600*r+20*e+f
def target(e):return 10 if e<10 else (25 if e<20 else 40)
def safe_sigmoid(z):
    z=float(z)
    if z>=0:return 1.0/(1.0+math.exp(-z)) if z<746 else 1.0
    ez=math.exp(z) if z>-746 else 0.0
    return ez/(1.0+ez)
def update_probability(p,y2,epsilon=EPS):
    p=float(p);y2=float(y2)
    if not math.isfinite(p) or p<0 or p>1:raise ValueError(f"invalid prior P={p}")
    if not math.isfinite(y2):raise ValueError(f"invalid y2={y2}")
    pc=min(1.0-epsilon,max(epsilon,p));prior_clipped=(pc!=p)
    z=math.log(pc)-math.log1p(-pc)+(2.0*y2-1.0)/(2.0*SIGMA*SIGMA)
    pu=safe_sigmoid(z);pp=min(1.0-epsilon,max(epsilon,pu));posterior_clipped=(pp!=pu)
    return np.float32(pp),{"P_raw":p,"P_prior_clipped":pc,"P_prior_clip":prior_clipped,"y2":y2,"posterior_logit":z,"P_prime_unclipped":pu,"P_prime":pp,"P_prime_clip":posterior_clipped}
def bobs_from_raw(raw,p_override=None):
    raw=np.asarray(raw,dtype=np.float32)
    p=float(raw[0]) if p_override is None else float(p_override)
    return np.asarray([p,float(p>0.5),float(raw[1]),float(raw[2]),float(raw[3])],dtype=np.float32)
def pred(model,obs):
    obs=np.asarray(obs,dtype=np.float32)
    if obs.shape!=(5,):raise RuntimeError(f"B observation shape {obs.shape}")
    a=int(np.asarray(model.predict(obs,deterministic=True)[0]).reshape(-1)[0])
    if a not in (0,1,2,3):raise RuntimeError(f"invalid action {a}")
    return a
def t_ci(vals):
    x=np.asarray(vals,dtype=np.float64);n=len(x)
    if n==0:return {"n":0,"mean":None,"ci95_low":None,"ci95_high":None}
    m=float(x.mean())
    if n<2:return {"n":n,"mean":m,"ci95_low":None,"ci95_high":None}
    h=float(stats.t.ppf(.975,n-1)*x.std(ddof=1)/math.sqrt(n))
    return {"n":n,"mean":m,"sd":float(x.std(ddof=1)),"ci95_low":m-h,"ci95_high":m+h,"df":n-1}

def run_branch(cls,kwargs,model,snap,envseed,action_override=None,pprime=None,y2=None,branch="A"):
    env=BASE.make_env(cls,kwargs,0,"P",100.0,"same_step_branch","P_medium_noise",branch,int(snap["repeat"]))
    raw=prior.drop_restore(env,snap)
    adapter,up=BASE.wrapped_parts(env);up.rng0=np.random.default_rng(int(envseed))
    t0=int(snap["decision_index"]);obs=np.asarray(raw,dtype=np.float32);rows=[];total=0.0;done=False;messages=custom=correct=0
    first_action=None
    while not done:
        step=int(env._step);raw_now=np.asarray(obs,dtype=np.float32)
        is_first=(step==t0)
        if is_first:
            effective_p=float(raw_now[0]) if pprime is None else float(pprime)
            model_obs=bobs_from_raw(raw_now,effective_p)
            action=pred(model,model_obs) if action_override is None else int(action_override)
            read_value=(y2 if branch=="B" else None)
        else:
            model_obs=prior.b_observation(raw_now);effective_p=float(raw_now[0]);action=pred(model,model_obs);read_value=None
        if first_action is None:first_action=int(action)
        next_obs,_reward,term,trunc,info=env.step(action)
        if trunc:raise RuntimeError("S3A n_version=0 unexpectedly truncated")
        row=dict(env.rows[-1]);_,up=BASE.wrapped_parts(env)
        c=int(row["diag_true_C"]);reward=float(row["reward_raw"]);total+=reward;messages+=int(action!=0)
        is_custom=action in (2,3);custom+=int(is_custom);correct+=int(is_custom and action==2+c)
        row.update(repeat=int(snap["repeat"]),episode=int(snap["episode"]),target_t=t0,branch=branch,decision_index=step,
          first_decision=is_first,raw_P=float(raw_now[0]),effective_P=effective_p,P_prime=(float(pprime) if is_first and pprime is not None else ""),
          y2=(float(read_value) if read_value is not None else ""),B_policy_observation=json.dumps(model_obs.tolist(),separators=(",",":")),
          action=int(action),reward_raw=reward,cumulative_return_from_t=total,diag_true_C=c,
          rng0_digest_after_step=BASE.state_digest(up),rng1_digest_after_step=prior.replay.json_hash(up.rng1.bit_generator.state))
        rows.append(row);obs=np.asarray(next_obs,dtype=np.float32);done=bool(term)
    last=rows[-1];n=len(rows);reasons=str(last["termination_reasons"]);dis="disengagement" in reasons;total_length=t0+n
    result={"repeat":int(snap["repeat"]),"episode":int(snap["episode"]),"target_t":t0,"branch":branch,"env_seed":int(envseed),
      "first_action":int(first_action),"return_raw":float(sum(float(r["reward_raw"]) for r in rows)),"steps_from_t":n,"total_decision_index_end":total_length,
      "n_messages":messages,"n_customized":custom,"n_customized_correct":correct,"customized_match_rate":(correct/custom if custom else "N/A"),
      "disengaged":bool(dis),"strict_early_exit":bool(dis and total_length<51),"disengaged_at_step_51":bool(dis and total_length==51),
      "termination_reasons":reasons,"snapshot_sha256_full":snap["snapshot_sha256_full"]}
    env.close();return result,rows

def action_transition(a,b):
    if a==b:return "same_wait" if a==0 else "same_send_type"
    if a==0:return "wait_to_send"
    if b==0:return "send_to_wait"
    if a==1 or b==1:return "send_type_generic_custom_change"
    return "custom_type_change"

def protect_before(out,protected):
    status=subprocess.run(["git","status","--short"],cwd=ROOT,text=True,capture_output=True,check=True).stdout
    staged=subprocess.run(["git","diff","--cached","--binary"],cwd=ROOT,capture_output=True,check=True).stdout
    writej(out/"protection_before.json",{"git_status_short":status,"git_index_sha256":sha256_of_file(ROOT/".git/index"),
      "staged_patch_sha256":hashlib.sha256(staged).hexdigest(),"protected_sha256":protected})
def protect_after(out):
    before=readj(out/"protection_before.json");changed=[];missing=[]
    for rel,h in before["protected_sha256"].items():
        p=ROOT/rel
        if not p.is_file():missing.append(rel)
        elif sha256_of_file(p)!=h:changed.append(rel)
    staged=subprocess.run(["git","diff","--cached","--binary"],cwd=ROOT,capture_output=True,check=True).stdout
    status=subprocess.run(["git","status","--short"],cwd=ROOT,text=True,capture_output=True,check=True).stdout
    result={"protected_count":len(before["protected_sha256"]),"changed":changed,"missing":missing,
      "git_index_unchanged":sha256_of_file(ROOT/".git/index")==before["git_index_sha256"],
      "staged_patch_unchanged":hashlib.sha256(staged).hexdigest()==before["staged_patch_sha256"],"git_status_short_after":status}
    writej(out/"protection_after.json",result)
    if changed or missing or not result["git_index_unchanged"] or not result["staged_patch_unchanged"]:raise RuntimeError(f"protection audit failed: {result}")

def main():
    global start
    start=time.time()
    ap=argparse.ArgumentParser();ap.add_argument("--run-id",default=RUN_DEFAULT);args=ap.parse_args()
    out=TASK/"outputs"/args.run_id
    if out.exists():raise FileExistsError(f"refusing to overwrite existing run directory {out}")
    out.mkdir(parents=True,exist_ok=False)
    cfg=readj(CONFIG);seed_audit=readj(DESIGN/"seed_history_audit_pre_run.json");retry_audit=readj(DESIGN/"smoke_retry3_seed_history_audit.json")
    if seed_audit.get("status")!="passed" or seed_audit.get("overlap") or seed_audit.get("unreadable_or_invalid_sources"):
        raise RuntimeError("fresh historical seed audit did not pass")
    if retry_audit.get("status")!="passed" or retry_audit.get("overlap") or retry_audit.get("unreadable_sources"):
        raise RuntimeError("retry smoke seed audit did not pass")
    seed_rows=list(csv.DictReader((DESIGN/"seed_manifest_round1_retry4.csv").open(newline="",encoding="utf-8")))
    seed_rows=[x for x in seed_rows if not str(x.get("purpose","")).startswith("smoke_")]
    smoke_seeds=cfg["smoke_retry_seeds"]
    seed_rows += [{"seed":int(smoke_seeds["environment"]),"purpose":"smoke_retry_environment"},
                  {"seed":int(smoke_seeds["future_environment_rng"]),"purpose":"smoke_retry_future_environment_rng"},
                  {"seed":int(smoke_seeds["extra_read_rng"]),"purpose":"smoke_retry_extra_read_rng"}]
    seed_values=[int(x["seed"]) for x in seed_rows]
    if len(seed_values)!=6153 or len(set(seed_values))!=6153:raise RuntimeError("frozen seed manifest does not contain 6153 unique seeds")
    seed_audit={**seed_audit,"retry_smoke_audit":retry_audit}
    cfg["status"]="frozen_running";cfg["run_id"]=args.run_id;cfg["seed_history_audit"]=seed_audit
    writej(out/"frozen_config.json",cfg);write_csv(out/"seed_manifest.csv",seed_rows)
    writej(out/"seed_history_audit.json",seed_audit)
    # Verify the original design-time protected inventory before including it in the run audit.
    baseline=readj(DESIGN/"protected_files_sha256.json")["captured_before_design_outputs"]
    prechanged=[]
    for rel,h in baseline.items():
        p=ROOT/rel
        if not p.is_file() or sha256_of_file(p)!=h:prechanged.append(rel)
    if prechanged:raise RuntimeError(f"previously protected files changed before pilot: {prechanged}")
    protected=dict(baseline)
    protected[str(HERE.relative_to(ROOT))]=sha256_of_file(HERE)
    protected[str(CONFIG.relative_to(ROOT))]=sha256_of_file(CONFIG)
    protect_before(out,protected)
    s3=readj(S3A_CFG);kwargs=condition_kwargs(s3,"P_medium_noise")
    if kwargs.get("sigma")!=SIGMA or kwargs.get("n_version")!=0:raise RuntimeError("S3A config differs from frozen P_medium_noise sigma/n_version")
    upstream=verify_upstream(s3["upstream"])
    if not (upstream.get("commit_matches") and upstream.get("worktree_clean") and upstream.get("sha256_matches")):raise RuntimeError(f"upstream verification failed: {upstream}")
    cls=import_env_class(s3["upstream"])
    ckmeta,models=prior.checkpoint_manifest()
    writej(out/"checkpoint_manifest.json",{"checkpoints":ckmeta,"source_run":str(prior.B_RUN.relative_to(ROOT))})
    fingerprints=[x["fingerprint"] for x in ckmeta]
    # The only prediction in smoke is deterministic, on a dedicated seed, after seed/hash preflight.
    smoke_ref,smoke_rows,smoke_snap=prior.run_reference_episode(cls,kwargs,models[0],ckmeta[0],0,0,int(smoke_seeds["environment"]),10)
    if smoke_snap is None:raise RuntimeError("smoke reference did not reach t=10")
    smoke_row=next(r for r in smoke_rows if int(r["step"])==10)
    restore=prior.exact_restore_check(cls,kwargs,smoke_snap,smoke_row)
    # Explicitly exercise the probability update and float32 input boundaries.
    p_half,_=update_probability(.5,.5);p_y1,_=update_probability(.5,1.0)
    p0,c0=update_probability(0.0,.5);p_ext,c_ext=update_probability(.5,1000.0)
    mapped=bobs_from_raw(np.asarray([.63,.2,.3,.8,.126],np.float32),float(p_half))
    smoke_future_seed=int(smoke_seeds["future_environment_rng"]);smoke_read_seed=int(smoke_seeds["extra_read_rng"])
    smoke_rng=np.random.default_rng(smoke_read_seed);smoke_noise=float(smoke_rng.normal(0,SIGMA));y2=float(smoke_snap["C"]+smoke_noise)
    smoke_noise_replay=float(np.random.default_rng(smoke_read_seed).normal(0,SIGMA))
    ares,arows=run_branch(cls,kwargs,models[0],smoke_snap,smoke_future_seed,0,None,None,"A_smoke_same_action")
    bres,brows=run_branch(cls,kwargs,models[0],smoke_snap,smoke_future_seed,0,float(p_half),y2,"B_smoke_same_action")
    equivalent=len(arows)==len(brows) and all(all(arows[i].get(k)==brows[i].get(k) for k in ("obs_u","obs_H","obs_D","obs_tau","obs_uH","action","reward_raw","next_u","next_H","next_D","next_tau","next_uH","diag_true_C","diag_P","terminated","termination_reasons","rng0_digest_after_step")) for i in range(len(arows)))
    checks=[
      {"name":"B_input_order_and_dtype","passed":bool(mapped.shape==(5,) and mapped.dtype==np.float32 and np.array_equal(mapped,np.asarray([.5,0,.2,.3,.8],np.float32))),"probe":mapped.tolist()},
      {"name":"exact_snapshot_restore_with_original_rng_and_action","passed":bool(restore["exact"]),"detail":restore},
      {"name":"Bayes_update_hand_cases","passed":bool(abs(float(p_half)-.5)<1e-7 and abs(float(p_y1)-safe_sigmoid(3.125))<1e-6),"P_half_y_half":float(p_half),"P_half_y_one":float(p_y1),"expected_sigmoid_3_125":safe_sigmoid(3.125)},
      {"name":"prior_and_posterior_probability_clipping","passed":bool(c0["P_prior_clip"] and c_ext["P_prime_clip"] and np.float32(EPS)<=p0<=np.float32(1.0-EPS) and np.float32(EPS)<=p_ext<=np.float32(1.0-EPS)),"P_zero_case":c0,"posterior_extreme_case":c_ext},
      {"name":"same_current_C_extra_read_independent_stream","passed":bool(smoke_snap["C"] in (0,1) and y2==float(smoke_snap["C"]+smoke_noise) and smoke_noise==smoke_noise_replay),"C":smoke_snap["C"],"epsilon":smoke_noise,"y2":y2,"dedicated_read_seed":smoke_read_seed,"environment_rng_consumed_by_read_sampler":False},
      {"name":"same_first_action_suffix_exactly_paired","passed":bool(ares["first_action"]==bres["first_action"]==0 and equivalent),"steps":len(arows),"A_action":ares["first_action"],"B_action":bres["first_action"]},
      {"name":"checkpoint_fingerprints_loaded_and_frozen","passed":bool(all(tuple(x["observation_shape"])==(5,) and x["action_count"]==4 for x in ckmeta)),"checkpoints":len(ckmeta)}]
    writej(out/"smoke_checks.json",{"status":"passed" if all(x["passed"] for x in checks) else "failed","checks":checks,"smoke_seeds":[int(smoke_seeds["environment"]),smoke_future_seed,smoke_read_seed],"training":False})
    if not all(x["passed"] for x in checks):raise RuntimeError("smoke failed; formal replay not started")
    writej(out/"smoke_complete.json",{"passed":True,"formal_replay_started_after_smoke":True})
    # Capture all reference episodes and snapshots before any paired future replay.
    ref_eps=[];ref_steps=[];snaps=[];row_lookup={};retention=[]
    for r,model in enumerate(models):
        startfp=dqn_fingerprint(model);reached={10:0,25:0,40:0}
        for e in range(NEP):
            t=target(e);seed=seed_ref(r,e)
            ep,rows,snap=prior.run_reference_episode(cls,kwargs,model,ckmeta[r],r,e,seed,t)
            ref_eps.append(ep);ref_steps.extend(rows)
            for row in rows:row_lookup[(r,e,int(row["step"]))]=row
            if snap is not None:snaps.append(snap);reached[t]+=1
        if dqn_fingerprint(model)!=startfp:raise RuntimeError(f"frozen checkpoint fingerprint changed during references r={r}")
        retention.append({"repeat":r,"episodes":NEP,"scheduled_t10":10,"scheduled_t25":10,"scheduled_t40":10,
          "reached":sum(reached.values()),"not_reached":NEP-sum(reached.values()),"reached_t10":reached[10],"reached_t25":reached[25],"reached_t40":reached[40]})
    write_csv(out/"reference_episodes.csv",ref_eps);prior.write_gz(out/"reference_steps.csv.gz",ref_steps)
    prior.dump_jsonl_gz(out/"snapshots.jsonl.gz",snaps);write_csv(out/"snapshot_retention.csv",retention)
    if any(x["reached"]==0 for x in retention):raise RuntimeError("checkpoint has no reached snapshots; retain failure and stop")
    restores=[]
    for snap in snaps:
        rr=row_lookup[(int(snap["repeat"]),int(snap["episode"]),int(snap["decision_index"]))]
        res=prior.exact_restore_check(cls,kwargs,snap,rr);restores.append(res)
        if not res["exact"]:raise RuntimeError(f"formal exact restore failed: {res}")
    write_csv(out/"snapshot_restore_checks.csv",restores)
    # One row per transition is streamed to avoid holding the full paired log in memory.
    paired=[];snap_summaries=[];clip_prior=clip_post=read_count=0
    step_path=out/"paired_steps.csv.gz"
    step_fields=["repeat","episode","target_t","future","branch","decision_index","raw_P","effective_P","P_prime","y2","B_policy_observation","action","reward_raw","cumulative_return_from_t","diag_true_C","diag_P","terminated","termination_reasons","rng0_digest_after_step","rng1_digest_after_step"]
    with gzip.open(step_path,"wt",newline="",encoding="utf-8") as sf:
        sw=csv.DictWriter(sf,fieldnames=step_fields,extrasaction="ignore");sw.writeheader()
        for snap in snaps:
            r=int(snap["repeat"]);e=int(snap["episode"]);t=int(snap["decision_index"]);model=models[r]
            diffs=[];metricacc={k:[] for k in ("return_raw","n_messages","n_customized","n_customized_correct","strict_early_exit","disengaged_at_step_51","steps_from_t")}
            for f in range(NFUT):
                es=seed_future(r,e,f);rs=seed_read(r,e,f)
                readrng=np.random.default_rng(rs);y2=float(int(snap["C"])+readrng.normal(0,SIGMA))
                pp,update=update_probability(float(snap["P"]),y2);read_count+=1;clip_prior+=int(update["P_prior_clip"]);clip_post+=int(update["P_prime_clip"])
                a,arows=run_branch(cls,kwargs,model,snap,es,branch="A")
                b,brows=run_branch(cls,kwargs,model,snap,es,pprime=float(pp),y2=y2,branch="B")
                common=min(len(arows),len(brows))
                for i in range(common):
                    if any(arows[i][k]!=brows[i][k] for k in ("diag_true_C","diag_P","rng0_digest_after_step","rng1_digest_after_step")):
                        raise RuntimeError(f"paired external random stream mismatch r={r},e={e},f={f},i={i}")
                same_action_exact=False
                if a["first_action"]==b["first_action"]:
                    fields=("obs_u","obs_H","obs_D","obs_tau","obs_uH","action","reward_raw","next_u","next_H","next_D","next_tau","next_uH","diag_true_C","diag_P","terminated","termination_reasons","rng0_digest_after_step")
                    same_action_exact=len(arows)==len(brows) and all(all(arows[i][k]==brows[i][k] for k in fields) for i in range(len(arows)))
                    if not same_action_exact:raise RuntimeError("equal first action did not yield identical suffix trajectory")
                for row in arows:sw.writerow({**row,"future":f})
                for row in brows:sw.writerow({**row,"future":f})
                transition=action_transition(a["first_action"],b["first_action"])
                pair={"repeat":r,"episode":e,"target_t":t,"future":f,"env_seed":es,"extra_read_seed":rs,"C_at_t":int(snap["C"]),"P_original":float(snap["P"]),**update,
                  "A_first_action":a["first_action"],"B_first_action":b["first_action"],"first_action_transition":transition,"same_action_suffix_exact":same_action_exact,
                  "A_return_raw":a["return_raw"],"B_return_raw":b["return_raw"],"B_minus_A_return_raw":b["return_raw"]-a["return_raw"],
                  "A_messages":a["n_messages"],"B_messages":b["n_messages"],"A_customized":a["n_customized"],"B_customized":b["n_customized"],
                  "A_customized_correct":a["n_customized_correct"],"B_customized_correct":b["n_customized_correct"],"A_customized_match_rate":a["customized_match_rate"],"B_customized_match_rate":b["customized_match_rate"],
                  "A_strict_early_exit":a["strict_early_exit"],"B_strict_early_exit":b["strict_early_exit"],"A_disengaged_at_step_51":a["disengaged_at_step_51"],"B_disengaged_at_step_51":b["disengaged_at_step_51"],
                  "A_steps_from_t":a["steps_from_t"],"B_steps_from_t":b["steps_from_t"],"shared_external_prefix_steps":common,"snapshot_sha256_full":snap["snapshot_sha256_full"]}
                paired.append(pair);diffs.append(pair["B_minus_A_return_raw"])
                for g,res in (("A",a),("B",b)):
                    for k in metricacc:metricacc[k].append(res["return_raw"] if k=="return_raw" else res[k])
            srow={"repeat":r,"episode":e,"target_t":t,"snapshot_sha256_full":snap["snapshot_sha256_full"],"n_futures":NFUT,
              "B_minus_A_return_raw":float(np.mean(diffs)),**{f"mean_{g}_{k}":float(np.mean(v)) for g in ("A","B") for k,v in metricacc.items() if k!="n_customized_correct"},
              "A_customized_correct_total":int(sum(x["A_customized_correct"] for x in paired[-NFUT:])),"B_customized_correct_total":int(sum(x["B_customized_correct"] for x in paired[-NFUT:]))}
            snap_summaries.append(srow)
    write_csv(out/"paired_futures.csv",paired);write_csv(out/"snapshot_summary.csv",snap_summaries)
    # Checkpoint is the statistical unit; futures and snapshots remain nested.
    cp_rows=[]
    metric_pairs=[("return_raw","A_return_raw","B_return_raw"),("messages","A_messages","B_messages"),("strict_early_exit","A_strict_early_exit","B_strict_early_exit"),("steps_from_t","A_steps_from_t","B_steps_from_t")]
    for r in range(NREP):
        ss=[x for x in snap_summaries if x["repeat"]==r];pp=[x for x in paired if x["repeat"]==r]
        cp={"repeat":r,"n_snapshots":len(ss),"n_t10":sum(x["target_t"]==10 for x in ss),"n_t25":sum(x["target_t"]==25 for x in ss),"n_t40":sum(x["target_t"]==40 for x in ss),"checkpoint_sha256":ckmeta[r]["sha256"],
            "B_minus_A_return_raw":float(np.mean([x["B_minus_A_return_raw"] for x in ss]))}
        for name,ak,bk in metric_pairs:
            av=[float(x[ak]) for x in pp];bv=[float(x[bk]) for x in pp]
            cp[f"A_mean_{name}"]=float(np.mean(av));cp[f"B_mean_{name}"]=float(np.mean(bv));cp[f"B_minus_A_{name}"]=float(np.mean(np.asarray(bv)-np.asarray(av)))
        cp["A_customized_correct_total"]=sum(int(x["A_customized_correct"]) for x in pp);cp["A_customized_total"]=sum(int(x["A_customized"]) for x in pp)
        cp["B_customized_correct_total"]=sum(int(x["B_customized_correct"]) for x in pp);cp["B_customized_total"]=sum(int(x["B_customized"]) for x in pp)
        cp_rows.append(cp)
    write_csv(out/"checkpoint_summary.csv",cp_rows)
    stats_out={"B_minus_A_return_raw":t_ci([x["B_minus_A_return_raw"] for x in cp_rows]),"checkpoint_rows":cp_rows,
      "paired_difference_metrics":{k:t_ci([x[f"B_minus_A_{k}"] for x in cp_rows]) for k in ("messages","strict_early_exit","steps_from_t")},
      "action_transitions":{name:{"count":sum(x["first_action_transition"]==name for x in paired),"rate":sum(x["first_action_transition"]==name for x in paired)/max(1,len(paired))} for name in sorted({x["first_action_transition"] for x in paired})},
      "same_first_action_pairs":sum(x["A_first_action"]==x["B_first_action"] for x in paired),"total_pairs":len(paired),
      "customized_match_rate_A":sum(x["A_customized_correct_total"] for x in cp_rows)/sum(x["A_customized_total"] for x in cp_rows) if sum(x["A_customized_total"] for x in cp_rows) else "N/A",
      "customized_match_rate_B":sum(x["B_customized_correct_total"] for x in cp_rows)/sum(x["B_customized_total"] for x in cp_rows) if sum(x["B_customized_total"] for x in cp_rows) else "N/A",
      "n_reference_episodes":len(ref_eps),"n_retained_snapshots":len(snaps),"n_future_pairs":len(paired),"n_trajectory_branches":2*len(paired),
      "statistical_unit":"five frozen DQN training checkpoints; snapshot and future means nested within checkpoint","df":4}
    writej(out/"summary.json",stats_out)
    writej(out/"probability_clip_counts.json",{"epsilon":EPS,"formal_extra_read_updates":read_count,"P_before_logit_clip_count":clip_prior,"P_prime_after_sigmoid_clip_count":clip_post,
      "P_before_logit_clip_rate":clip_prior/max(1,read_count),"P_prime_after_sigmoid_clip_rate":clip_post/max(1,read_count),"smoke_edge_case_clips_excluded":True})
    if any(dqn_fingerprint(models[r])!=fingerprints[r] for r in range(NREP)):raise RuntimeError("frozen checkpoint fingerprint changed during pilot")
    report=make_report(args.run_id,stats_out,retention,seed_audit,read_count,clip_prior,clip_post,upstream)
    (out/"REPORT.md").write_text(report,encoding="utf-8")
    cfg["status"]="completed";writej(out/"frozen_config.json",cfg)
    writej(out/"runtime_manifest.json",{"python":platform.python_version(),"elapsed_seconds":time.time()-start,
      "upstream_verification":upstream,"training_steps":0,"model_updates":0,
      "runner_sha256":sha256_of_file(HERE),"frozen_config_sha256":sha256_of_file(out/"frozen_config.json"),
      "checkpoint_sha256":[x["sha256"] for x in ckmeta],"environment_rng_and_reading_rng_separate":True})
    protect_after(out)
    print(json.dumps({"run_dir":str(out),"primary":stats_out["B_minus_A_return_raw"],"clip_counts":{"prior":clip_prior,"posterior":clip_post},"protection":readj(out/"protection_after.json")},ensure_ascii=False))

def make_report(run_id,s,retention,seed_audit,nupdates,clip_prior,clip_post,upstream):
    main=s["B_minus_A_return_raw"]
    if main["ci95_low"] is not None and main["ci95_low"]>0:conclusion="区间完全高于0：在本次冻结模型和模拟条件下，额外读数路径的整轮回报有正向证据。"
    elif main["ci95_high"] is not None and main["ci95_high"]<0:conclusion="区间完全低于0：本次额外读数路径的整轮回报低于原始单次读数路径。"
    else:conclusion="95%区间跨0：本 pilot 对额外读数是否提高整轮回报的方向证据不足。"
    lines=[f"# S3A 同一步额外读数配对 pilot（{run_id}）","",conclusion,
      f"主比较 B−A 原始累计模拟步数：均值 {main['mean']:.3f}，描述性95%配对 t 区间 [{main['ci95_low']:.3f}, {main['ci95_high']:.3f}]，5个冻结 checkpoint（df=4）。","",
      "## 每个冻结模型", "","|repeat|快照数|B−A回报|B−A消息数|B−A提前退出率|B−A后续步数|","|---:|---:|---:|---:|---:|---:|"]
    for x in s["checkpoint_rows"]:lines.append(f"|{x['repeat']}|{x['n_snapshots']}|{x['B_minus_A_return_raw']:.3f}|{x['B_minus_A_messages']:.3f}|{x['B_minus_A_strict_early_exit']:.4f}|{x['B_minus_A_steps_from_t']:.3f}|")
    clips=readj(TASK/"outputs"/run_id/"probability_clip_counts.json")
    lines += ["","## 动作变化与提醒指标","",f"配对数 {s['total_pairs']}；首步动作相同的配对 {s['same_first_action_pairs']}。全部配对进入主结果。", "","|首步转移|次数|比例|","|---|---:|---:|"]
    for name,x in s["action_transitions"].items():lines.append(f"|{name}|{x['count']}|{x['rate']:.3f}|")
    lines += ["",f"全程定制匹配率：A {s['customized_match_rate_A']}（正确/定制发送总数见 checkpoint_summary.csv）；B {s['customized_match_rate_B']}。概率裁剪：logit更新前 P 裁剪 {clip_prior}/{nupdates}；sigmoid 后 P′ 裁剪 {clip_post}/{nupdates}（epsilon={EPS:g}）。","",
      "## 设计和检查", "",f"- 参考回合 {s['n_reference_episodes']}；保留快照 {s['n_retained_snapshots']}；配对未来 {s['n_future_pairs']}；A/B分支轨迹 {s['n_trajectory_branches']}。",
      "- 输入顺序、精确快照恢复、贝叶斯手算、裁剪边界、同首步动作的完全相同后缀均通过 smoke；全部正式快照用原 RNG 和参考动作精确恢复。",
      f"- 历史种子审计：{seed_audit['proposed_count']}个拟用值唯一，与{seed_audit['historical_distinct_seed_values']}个历史值无重叠，覆盖{seed_audit['historical_source_files']}个来源文件。",
      f"- 上游核验 commit={upstream['head']}；没有训练或更新模型。统计单位为五个 checkpoint；episode/future/snapshot不是独立模型重复。","",
      "## 限制", "","额外读数沿用模拟器的独立同方差高斯信号假设；epsilon裁剪是工程数值处理。回报是抽象的模拟步数，不是实际活动、压力或真实测量收益。五个冻结模型和单一噪声条件不能支持对真实传感器加测价值的结论。","",
      "## 复现命令", "","```bash",f"MPLCONFIGDIR=/tmp/neurosync_same_step_mpl part2_stepcount/s2_env/.venv/bin/python part2_stepcount/s3a_same_step_measurement/scripts/run_round1_same_step.py --run-id {run_id}","```","",
      "逐步数据：paired_steps.csv.gz；逐配对结果：paired_futures.csv；按快照与 checkpoint 汇总：snapshot_summary.csv、checkpoint_summary.csv。"]
    return "\n".join(lines)+"\n"

if __name__=="__main__":main()
