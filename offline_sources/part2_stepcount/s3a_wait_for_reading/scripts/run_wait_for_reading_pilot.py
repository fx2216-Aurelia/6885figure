#!/usr/bin/env python3
"""Frozen-B four-branch S3A replay pilot; no training or model updates."""
from __future__ import annotations

import argparse, csv, gzip, hashlib, json, math, os, platform, subprocess, sys, time, copy
from pathlib import Path

import numpy as np
from scipy import stats

HERE=Path(__file__).resolve(); TASK=HERE.parents[1]; PART2=TASK.parent; ROOT=PART2.parent
sys.path.insert(0,str(PART2/"s3a_dropout_wait"/"scripts"))
sys.path.insert(0,str(PART2/"s3a_p_continuous"/"scripts"))
sys.path.insert(0,str(PART2/"src")); sys.path.insert(0,str(PART2/"s3a_dqn_hs_compare"/"src"))
os.environ.setdefault("OMP_NUM_THREADS","1"); os.environ.setdefault("MKL_NUM_THREADS","1"); os.environ.setdefault("OPENBLAS_NUM_THREADS","1")

import run_dropout_wait as replay  # existing snapshot/restore functions
base=replay.base
from s1_stepcount.upstream import import_env_class,sha256_of_file,verify_upstream
from s2_stepcount.policies import dqn_fingerprint
from s3_stepcount.views import condition_kwargs,make_env

CFG_PATH=TASK/"configs/wait_for_reading_pilot_frozen_3152.json"
S3A_CFG=PART2/"configs/s3a.json"
B_RUN=PART2/"s3a_p_continuous/outputs/20261212T1905_continuous_p_pilot_retry2"
CKPT_DIR=B_RUN/"checkpoints"
RUN_DEFAULT="20261212T2241_wait_for_reading_pilot"
CHECKPOINTS=5; EPISODES=30; FUTURES=20; TARGETS=(10,25,40)

def readj(p): return json.loads(Path(p).read_text(encoding="utf-8"))
def writej(p,x):
    Path(p).parent.mkdir(parents=True,exist_ok=True)
    Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2,default=json_default)+"\n",encoding="utf-8")
def json_default(v):
    if isinstance(v,(np.integer,)): return int(v)
    if isinstance(v,(np.floating,)): return float(v)
    if isinstance(v,(np.bool_,)): return bool(v)
    if isinstance(v,np.ndarray): return v.tolist()
    raise TypeError(type(v).__name__)
def write_csv(p,rows):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    if not rows: p.write_text("",encoding="utf-8");return
    with p.open("w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)),extrasaction="ignore");w.writeheader();w.writerows(rows)
def write_gz(p,rows):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    if not rows: p.write_bytes(b"");return
    with gzip.open(p,"wt",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)),extrasaction="ignore");w.writeheader();w.writerows(rows)
def dump_jsonl_gz(p,rows):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    with gzip.open(p,"wt",encoding="utf-8") as f:
        for row in rows:f.write(json.dumps(row,ensure_ascii=False,default=json_default,separators=(",",":"))+"\n")
def digest_obj(x):return hashlib.sha256(json.dumps(x,sort_keys=True,separators=(",",":"),default=json_default).encode()).hexdigest()

def b_observation(raw):
    """Convert raw S3A [P,H,D,tau,P*H] to frozen B [P,L,H,D,tau]."""
    p,h,d,tau,_ph=(float(v) for v in np.asarray(raw,dtype=np.float32))
    return np.asarray([p,float(p>0.5),h,d,tau],dtype=np.float32)

def model_action(model,raw):
    obs=b_observation(raw)
    if obs.shape!=(5,) or obs.dtype!=np.float32:raise RuntimeError("invalid frozen-B observation shape/dtype")
    action=int(np.asarray(model.predict(obs,deterministic=True)[0]).reshape(-1)[0])
    if action not in (0,1,2,3):raise RuntimeError(f"invalid model action {action}")
    return action,obs

def t_ci(values):
    x=np.asarray(values,dtype=np.float64);n=len(x)
    if n<2:return {"n":n,"mean":float(x.mean()) if n else None,"ci95_low":None,"ci95_high":None,"df":max(n-1,0)}
    m=float(x.mean());h=float(stats.t.ppf(.975,n-1)*x.std(ddof=1)/math.sqrt(n))
    return {"n":n,"mean":m,"sd":float(x.std(ddof=1)),"ci95_low":m-h,"ci95_high":m+h,"df":n-1}

def target_for_episode(e):return 10 if e<10 else (25 if e<20 else 40)
def reference_seed(cfg,r,e):return int(cfg["seed_plan_proposed"]["reference_base"]+30*r+e)
def future_seed(cfg,r,e,f):return int(cfg["seed_plan_proposed"]["future_base"]+600*r+20*e+f)

def expand_seed_rows(cfg):
    s=cfg["seed_plan_proposed"]
    out=[{"seed":int(s["smoke_environment_seed"]),"purpose":"smoke_environment"},
         {"seed":int(s["smoke_future_rng_seed"]),"purpose":"smoke_future_rng"}]
    for r in range(5):
        for e in range(30):out.append({"seed":reference_seed(cfg,r,e),"purpose":"reference_environment","repeat":r,"episode":e,"target_t":target_for_episode(e)})
    for r in range(5):
        for e in range(30):
            for f in range(20):out.append({"seed":future_seed(cfg,r,e,f),"purpose":"snapshot_future_rng_reserved","repeat":r,"episode":e,"future":f})
    return out

def historical_seeds():
    # Scan persisted experiment/config CSV and JSON, excluding virtualenvs and this task's proposed files.
    found=set();sources=[];skipped=[]
    roots=(PART2,ROOT/"website_reminder_rl"/"outputs")
    def walk(x,in_seed=False):
        got=set()
        if isinstance(x,dict):
            for k,v in x.items():got|=walk(v,in_seed or "seed" in str(k).lower())
        elif isinstance(x,list):
            for v in x:got|=walk(v,in_seed)
        elif in_seed:
            try:got.add(int(x))
            except (TypeError,ValueError):pass
        return got
    for root in roots:
        for p in root.rglob("*"):
            if not p.is_file():continue
            if TASK in p.parents or any(x in p.parts for x in (".venv","s2_env","node_modules")):continue
            try:
                vals=set()
                name=p.name.lower()
                if p.suffix.lower()==".csv" or name.endswith(".csv.gz"):
                    opener=gzip.open if name.endswith(".gz") else open
                    with opener(p,"rt",newline="",encoding="utf-8") as f:
                        rd=csv.DictReader(f);fields=[x for x in (rd.fieldnames or []) if "seed" in x.lower()]
                        for row in rd:
                            for k in fields:
                                try:vals.add(int(row[k]))
                                except (TypeError,ValueError):pass
                elif p.suffix.lower()==".json":vals=walk(json.loads(p.read_text(encoding="utf-8")))
                elif name.endswith(".jsonl.gz"):
                    with gzip.open(p,"rt",encoding="utf-8") as f:
                        for line in f:
                            try: vals|=walk(json.loads(line))
                            except (ValueError,json.JSONDecodeError): continue
                else:continue
                if vals:found|=vals;sources.append(str(p.relative_to(ROOT)))
            except (OSError,ValueError,UnicodeDecodeError,json.JSONDecodeError):skipped.append(str(p.relative_to(ROOT)))
    return found,sorted(set(sources)),skipped

def protect_before(out,cfg_path):
    baseline=readj(TASK/"outputs/20261212T1700_wait_for_reading_plan/protection_before.json")
    protected=dict(baseline["protected_sha256"])
    relevant=[
      S3A_CFG,PART2/"docs/S3A_SPEC.md",PART2/"src/s3_stepcount/adapter.py",PART2/"src/s3_stepcount/views.py",
      PART2/"upstream/StepCountJITAI/StepCountJITAI/envs.py",
      PART2/"s3a_dropout_wait/scripts/run_dropout_wait.py",PART2/"s3a_p_carryforward/scripts/run_carry_forward.py",
      PART2/"s3a_missingness_timing/scripts/run_missingness_timing.py",HERE,cfg_path,
      B_RUN/"frozen_config.json",B_RUN/"REPORT.md",B_RUN/"training_summary.csv",B_RUN/"eval_episodes.csv",
      B_RUN/"eval_steps.csv.gz",B_RUN/"primary_summary.json"]
    relevant+=sorted(CKPT_DIR.glob("B_continuous_P_r*.zip"))
    for p in relevant:
        if p.is_file():protected[str(p.relative_to(ROOT))]=sha256_of_file(p)
    status=subprocess.run(["git","status","--short"],cwd=ROOT,text=True,capture_output=True,check=True).stdout
    staged=subprocess.run(["git","diff","--cached","--binary"],cwd=ROOT,capture_output=True,check=True).stdout
    data={"git_status_short":status,"git_index_sha256":sha256_of_file(ROOT/".git/index"),"staged_patch_sha256":hashlib.sha256(staged).hexdigest(),"protected_file_count":len(protected),"protected_sha256":protected,"baseline_plan_protection":"part2_stepcount/s3a_wait_for_reading/outputs/20261212T1700_wait_for_reading_plan/protection_before.json"}
    writej(out/"protection_before.json",data)

def protect_after(out):
    before=readj(out/"protection_before.json");changed=[];missing=[]
    for rel,h in before["protected_sha256"].items():
        p=ROOT/rel
        if not p.is_file():missing.append(rel)
        elif sha256_of_file(p)!=h:changed.append(rel)
    staged=subprocess.run(["git","diff","--cached","--binary"],cwd=ROOT,capture_output=True,check=True).stdout
    status=subprocess.run(["git","status","--short"],cwd=ROOT,text=True,capture_output=True,check=True).stdout
    result={"protected_count":before["protected_file_count"],"unchanged_count":before["protected_file_count"]-len(changed)-len(missing),"changed":changed,"missing":missing,
      "git_index_unchanged":sha256_of_file(ROOT/".git/index")==before["git_index_sha256"],"staged_patch_unchanged":hashlib.sha256(staged).hexdigest()==before["staged_patch_sha256"],"git_status_short_after":status}
    writej(out/"protection_after.json",result)
    if changed or missing or not result["git_index_unchanged"] or not result["staged_patch_unchanged"]:raise RuntimeError("protected files or staged state changed")

def capture_snapshot(env,seed,r,e,t,raw,bobs,ref_action,ref_row,actions,ckmeta):
    adapter,up=base.wrapped_parts(env)
    s=base.make_snapshot(env,int(seed),int(t),list(actions),np.asarray(raw,dtype=np.float32))
    s.update({"repeat":int(r),"episode":int(e),"target_t":int(t),"reference_action":int(ref_action),"reference_B_observation":bobs.tolist(),
      "reference_row_step":int(ref_row["step"]),"rng1_state":copy.deepcopy(up.rng1.bit_generator.state),"rng1_digest":replay.json_hash(up.rng1.bit_generator.state),
      "adapter_steps":int(adapter._steps),"logger_step":int(env._step),"logger_total_before_t":float(env._total),"checkpoint_sha256":ckmeta["sha256"],"checkpoint_fingerprint":ckmeta["fingerprint"]})
    s["snapshot_sha256_full"]=digest_obj({k:s[k] for k in ("current_state","current_t","rng0_state","rng1_state","decision_index","adapter_steps","obs","scenario_seed","reference_action","repeat","episode")})
    return s

def run_reference_episode(cls,kwargs,model,ckmeta,r,e,seed,target):
    env=base.make_env(cls,kwargs,0,"P",100.0,"wait_for_reading_reference","P_medium_noise",f"B_r{r}",r)
    obs,_=env.reset(seed=int(seed));actions=[];rows=[];snap=None;done=False;target_reached=False
    while not done:
        t=int(env._step);raw=np.asarray(obs,dtype=np.float32);bobs=b_observation(raw)
        action=int(np.asarray(model.predict(bobs,deterministic=True)[0]).reshape(-1)[0])
        if t==target:
            snap=capture_snapshot(env,seed,r,e,t,raw,bobs,action,env.rows[-1] if env.rows else {"step":t},actions,ckmeta) if env.rows else None
            # At t=0 no target is scheduled; for selected t>=10, a preceding row exists.
            if snap is None:raise RuntimeError("scheduled snapshot unexpectedly at initial reset")
            target_reached=True
        next_obs,_rew,term,trunc,info=env.step(action)
        if trunc:raise RuntimeError("S3A n_version=0 unexpectedly truncated")
        row=dict(env.rows[-1]);adapter,up=base.wrapped_parts(env)
        row.update(repeat=int(r),episode=int(e),target_t=int(target),env_seed=int(seed),B_observation=json.dumps(bobs.tolist()),
          action_B=int(action),rng0_state_after_step=base.state_digest(up),rng1_digest_after_step=replay.json_hash(up.rng1.bit_generator.state))
        rows.append(row);actions.append(int(action));obs=next_obs;done=bool(term)
    last=rows[-1]
    ep={"repeat":int(r),"episode":int(e),"env_seed":int(seed),"target_t":int(target),"target_reached":bool(target_reached),"reference_steps":len(rows),
      "reference_return_raw":float(sum(float(x["reward_raw"]) for x in rows)),"termination_reasons":last["termination_reasons"],"strict_early_exit":bool("disengagement" in last["termination_reasons"] and len(rows)<51),
      "snapshot_sha256_full":snap["snapshot_sha256_full"] if snap else None,"checkpoint_sha256":ckmeta["sha256"]}
    env.close();return ep,rows,snap

def exact_restore_check(cls,kwargs,snap,refrow):
    env=base.make_env(cls,kwargs,0,"P",100.0,"wait_for_reading_exact_restore","P_medium_noise","exact_restore",snap["repeat"])
    raw=drop_restore(env,snap)
    bobs=b_observation(raw)
    action=int(snap["reference_action"])
    obs2,_reward,term,trunc,info=env.step(action)
    row=env.rows[-1];adapter,up=base.wrapped_parts(env)
    obs_exact=np.array_equal(np.asarray(raw,dtype=np.float32),np.asarray(snap["obs"],dtype=np.float32))
    bobs_exact=np.array_equal(bobs,np.asarray(snap["reference_B_observation"],dtype=np.float32))
    raw_next=np.asarray([row[f"next_{k}"] for k in ("u","H","D","tau","uH")],dtype=np.float32)
    ref_next=np.asarray([refrow[f"next_{k}"] for k in ("u","H","D","tau","uH")],dtype=np.float32)
    exact=(obs_exact and bobs_exact and row["action"]==refrow["action"] and row["reward_raw"]==refrow["reward_raw"] and np.array_equal(raw_next,ref_next)
      and row["diag_true_C"]==refrow["diag_true_C"] and row["diag_P"]==refrow["diag_P"] and bool(term)==bool(refrow["terminated"])
      and row["termination_reasons"]==refrow["termination_reasons"] and base.state_digest(up)==refrow["rng0_state_after_step"]
      and replay.json_hash(up.rng1.bit_generator.state)==refrow["rng1_digest_after_step"] and not trunc)
    result={"repeat":snap["repeat"],"episode":snap["episode"],"t":snap["decision_index"],"exact":bool(exact),"raw_obs_exact":bool(obs_exact),"B_obs_exact":bool(bobs_exact),
      "action_match":row["action"]==refrow["action"],"reward_match":row["reward_raw"]==refrow["reward_raw"],"raw_next_obs_match":bool(np.array_equal(raw_next,ref_next)),
      "C_P_match":row["diag_true_C"]==refrow["diag_true_C"] and row["diag_P"]==refrow["diag_P"],"termination_match":bool(term)==bool(refrow["terminated"]) and row["termination_reasons"]==refrow["termination_reasons"],
      "rng0_rng1_match":base.state_digest(up)==refrow["rng0_state_after_step"] and replay.json_hash(up.rng1.bit_generator.state)==refrow["rng1_digest_after_step"]}
    env.close();return result

def drop_restore(env,snap):
    # Call the existing exact restoration function from run_dropout_wait.py.
    return replay.restore_exact(env,snap)

def t1_action(model,raw,visible):
    if not visible:return 0,False,None
    action,obs=model_action(model,raw)
    return action,True,obs

def run_branch(cls,kwargs,model,snap,future_rng,first_action,next_visible,branch_name,retain_steps=True):
    env=base.make_env(cls,kwargs,0,"P",100.0,"wait_for_reading_branch","P_medium_noise",branch_name,snap["repeat"])
    raw=drop_restore(env,snap)
    adapter,up=base.wrapped_parts(env)
    # A fresh future context/observation stream is installed identically in all four sibling branches.
    up.rng0=np.random.default_rng(int(future_rng))
    obs=np.asarray(raw,dtype=np.float32);idx=int(snap["decision_index"]);done=False;branch_rows=[]
    total=0.0;messages=0;steps=0;policy_calls=0;last_info={}
    while not done:
        current_idx=idx
        if current_idx==int(snap["decision_index"]):
            action=int(first_action);called=False;bobs=None;role="forced_t_action"
        elif current_idx==int(snap["decision_index"])+1:
            action,called,bobs=t1_action(model,obs,bool(next_visible));role="frozen_B_visible" if called else "forced_missing_wait"
        else:
            action,bobs=model_action(model,obs);called=True;role="frozen_B_after_t1"
        next_obs,_r,term,trunc,info=env.step(action)
        if trunc:raise RuntimeError("unexpected truncated branch")
        row=env.rows[-1];_,up=base.wrapped_parts(env)
        reward=float(row["reward_raw"]);total+=reward;steps+=1;messages+=int(action!=0);policy_calls+=int(called);last_info=info
        rowout={"repeat":snap["repeat"],"episode":snap["episode"],"target_t":snap["decision_index"],"future_rng_seed":int(future_rng),"branch":branch_name,
          "decision_index":current_idx,"action":int(action),"policy_called":bool(called),"policy_call_role":role,"next_step_reading_visible":bool(next_visible),
          "B_observation_to_policy":json.dumps(bobs.tolist()) if bobs is not None else "","true_C_diagnostic":row["diag_true_C"],"P_diagnostic_only":row["diag_P"],
          "reward_raw":reward,"cumulative_return_from_t":total,"terminated":bool(term),"termination_reasons":"+".join(info["termination_reasons"]),
          "rng0_digest_after_step":base.state_digest(up),"rng1_digest_after_step":replay.json_hash(up.rng1.bit_generator.state)}
        if retain_steps:branch_rows.append(rowout)
        obs=np.asarray(next_obs,dtype=np.float32);idx+=1;done=bool(term)
    last=env.rows[-1];nsteps=len(env.rows);dis="disengagement" in str(last["termination_reasons"])
    result={"repeat":snap["repeat"],"episode":snap["episode"],"target_t":snap["decision_index"],"future_index":int(future_rng-future_seed(readj(CFG_PATH),snap["repeat"],snap["episode"],0)),
      "future_rng_seed":int(future_rng),"branch":branch_name,"first_action":int(first_action),"next_reading_visible":bool(next_visible),"return_raw":total,
      "n_messages":messages,"steps_from_t":nsteps,"strict_early_exit":bool(dis and nsteps < (51-int(snap["decision_index"]))),
      "disengaged_at_step_51":bool(dis and nsteps == (51-int(snap["decision_index"]))),"disengaged":bool(dis),
      "termination_reasons":"+".join(last_info["termination_reasons"]),"policy_calls":policy_calls,"final_rng0_digest":branch_rows[-1]["rng0_digest_after_step"] if branch_rows else base.state_digest(up),
      "C_P_trace": [(x["true_C_diagnostic"],x["P_diagnostic_only"],x["rng0_digest_after_step"]) for x in branch_rows]}
    env.close();return result,branch_rows

def run_smoke(cls,kwargs,models,ckmeta,out):
    model=models[0];seed=1300000000;target=10
    ep,rows,snap=run_reference_episode(cls,kwargs,model,ckmeta,0,0,seed,target)
    if snap is None:raise RuntimeError("smoke trajectory failed to reach t=10")
    refrow=next(x for x in rows if int(x["step"])==target)
    exact=exact_restore_check(cls,kwargs,snap,refrow)
    # Exercise both masked branches with a sentinel that fails if predict is called.
    class NeverPredict:
        def predict(self,*a,**k):raise AssertionError("model called in a forced-missing branch")
    wait_action,wait_called,_=t1_action(NeverPredict(),np.asarray([.73,.2,.3,.8,.146],np.float32),False)
    visible_action,visible_called,visible_obs=t1_action(model,np.asarray([.5,.2,.3,.8,.1],np.float32),True)
    field_raw=np.asarray([.73,.2,.3,.8,.146],np.float32);field_b=b_observation(field_raw)
    boundary=b_observation(np.asarray([.5,.2,.3,.8,.1],np.float32))
    fields_ok=np.array_equal(field_b,np.asarray([.73,1,.2,.3,.8],np.float32)) and np.array_equal(boundary,np.asarray([.5,0,.2,.3,.8],np.float32))
    # One small four-way sibling replay verifies the common future stream before the full matrix.
    check_seed=1300000001
    branches=[]
    for name,a,v in (("wait_visible",0,True),("send_visible",1,True),("wait_missing",0,False),("send_missing",1,False)):
        res,st=run_branch(cls,kwargs,model,snap,check_seed,a,v,name,True);branches.append((res,st))
    common=min(len(x[1]) for x in branches);pair_ok=all(all(branches[0][1][i][k]==item[1][i][k] for k in ("true_C_diagnostic","P_diagnostic_only","rng0_digest_after_step")) for item in branches[1:] for i in range(common))
    missing_gate_ok=(wait_action==0 and wait_called is False and visible_called is True and visible_obs is not None and visible_action in (0,1,2,3))
    checks=[
      {"name":"B_field_order_strict_boundary","passed":bool(fields_ok),"raw_probe":field_raw.tolist(),"converted":field_b.tolist(),"P_half_converted":boundary.tolist()},
      {"name":"original_rng_reference_action_exact_restore","passed":bool(exact["exact"]),"detail":exact},
      {"name":"missing_t1_branch_does_not_call_model","passed":bool(missing_gate_ok),"forced_action":wait_action,"policy_called":wait_called},
      {"name":"four_branches_share_future_random_stream","passed":bool(pair_ok),"common_steps":common,"branches":4}
    ]
    writej(out/"smoke_checks.json",{"status":"passed" if all(x["passed"] for x in checks) else "failed","smoke_environment_seed":seed,"smoke_future_rng_seed":check_seed,"checks":checks})
    if not all(x["passed"] for x in checks):raise RuntimeError("smoke failed; formal reference/replay not started")
    return checks

def expected_checkpoint_path(r):return CKPT_DIR/f"B_continuous_P_r{r}.zip"

def checkpoint_manifest():
    from stable_baselines3 import DQN
    rows=[];models=[]
    for r in range(5):
        p=expected_checkpoint_path(r);h=sha256_of_file(p);model=DQN.load(p,device="cpu")
        fp=dqn_fingerprint(model);obs_shape=tuple(model.observation_space.shape);n_actions=int(model.action_space.n)
        if obs_shape!=(5,) or n_actions!=4:raise RuntimeError(f"B checkpoint metadata mismatch r{r}: {obs_shape}, {n_actions}")
        rows.append({"repeat":r,"path":str(p.relative_to(ROOT)),"sha256":h,"fingerprint":fp,"observation_shape":obs_shape,"action_count":n_actions})
        models.append(model)
    return rows,models

def write_svg_plot(out,checkpoint_rows,summary):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    qs=[.1,.9];means=[];lo=[];hi=[]
    for q in qs:
        key="D_0_1" if q==.1 else "D_0_9";ci=t_ci([float(x[key]) for x in checkpoint_rows]);means.append(ci["mean"]);lo.append(ci["ci95_low"]);hi.append(ci["ci95_high"])
    fig,ax=plt.subplots(figsize=(7.5,4.5));ax.axhline(0,color="#555",lw=1,ls="--")
    ax.errorbar(qs,means,yerr=[np.asarray(means)-np.asarray(lo),np.asarray(hi)-np.asarray(means)],fmt="o-",capsize=5,color="#1769aa")
    ax.set_xticks(qs,["10%","90%"]);ax.set_xlabel("Next-step reading recovery probability q");ax.set_ylabel("Wait now − send generic now\nCumulative raw simulated return")
    ax.set_title("Frozen B: reading availability and first-action value");ax.grid(axis="y",alpha=.25);fig.tight_layout();fig.savefig(out/"D_by_read_probability.png",dpi=180);plt.close(fig)

def main():
    ap=argparse.ArgumentParser();ap.add_argument("--run-id",default=RUN_DEFAULT);args=ap.parse_args()
    out=TASK/"outputs"/args.run_id
    if out.exists():raise FileExistsError(f"refusing to overwrite existing run directory: {out}")
    out.mkdir(parents=True,exist_ok=False)
    cfg=readj(CFG_PATH);cfg["status"]="frozen_running"
    s3=readj(S3A_CFG);kwargs=condition_kwargs(s3,"P_medium_noise")
    if cfg["environment"]["n_version"]!=int(kwargs.get("n_version",-1)) or kwargs["sigma"]!=cfg["environment"]["sigma"]:raise RuntimeError("S3A environment/config mismatch")
    seed_rows=expand_seed_rows(cfg);seed_values=[int(x["seed"]) for x in seed_rows]
    if len(seed_values)!=3152 or len(set(seed_values))!=3152:raise RuntimeError(f"expected 3152 distinct seed values; got {len(seed_values)}/{len(set(seed_values))}")
    hist,sources,skipped=historical_seeds();overlap=sorted(set(seed_values)&hist)
    if overlap:raise RuntimeError(f"seed overlap with history: {overlap[:20]}")
    writej(out/"frozen_config.json",cfg);write_csv(out/"seed_manifest.csv",seed_rows)
    writej(out/"seed_overlap_audit.json",{"status":"passed","proposed_seed_count":3152,"unique_seed_count":len(set(seed_values)),"historical_seed_values_scanned":len(hist),"historical_source_files":sources,"historical_source_file_count":len(sources),"overlap":overlap,"skipped_unreadable":skipped})
    protect_before(out,CFG_PATH)
    upstream=verify_upstream(s3["upstream"])
    if not (upstream.get("commit_matches") and upstream.get("worktree_clean") and upstream.get("sha256_matches")):raise RuntimeError(f"upstream verification failed: {upstream}")
    cls=import_env_class(s3["upstream"])
    ckmeta,models=checkpoint_manifest()
    writej(out/"checkpoint_manifest.json",{"checkpoints":ckmeta,"all_shape_5_and_action_4":True})
    fps=[x["fingerprint"] for x in ckmeta]
    smoke=run_smoke(cls,kwargs,models,ckmeta[0],out)
    if dqn_fingerprint(models[0])!=fps[0]:raise RuntimeError("checkpoint changed during smoke")
    writej(out/"smoke_complete.json",{"passed":True,"training":False,"formal_references_started_after_smoke":True,"checks":len(smoke)})
    # First collect all fully visible reference episodes and scheduled snapshots. No future branches run until all reachable snapshots exactly restore.
    reference_eps=[];reference_rows=[];snapshots=[];row_lookup={};retention=[]
    for r,model in enumerate(models):
        fp0=dqn_fingerprint(model);reached=0
        for e in range(30):
            seed=reference_seed(cfg,r,e);target=target_for_episode(e)
            ep,rows,snap=run_reference_episode(cls,kwargs,model,ckmeta[r],r,e,seed,target)
            reference_eps.append(ep);reference_rows.extend(rows)
            for row in rows:row_lookup[(r,e,int(row["step"]))]=row
            if snap is not None:snapshots.append(snap);reached+=1
        if dqn_fingerprint(model)!=fp0:raise RuntimeError(f"checkpoint fingerprint changed in reference r{r}")
        retention.append({"repeat":r,"episodes":30,"scheduled_t10":10,"scheduled_t25":10,"scheduled_t40":10,
          "reached":reached,"not_reached":30-reached,"reached_t10":sum(x["repeat"]==r and x["target_t"]==10 for x in snapshots),
          "reached_t25":sum(x["repeat"]==r and x["target_t"]==25 for x in snapshots),"reached_t40":sum(x["repeat"]==r and x["target_t"]==40 for x in snapshots)})
    write_csv(out/"reference_episodes.csv",reference_eps);write_gz(out/"reference_steps.csv.gz",reference_rows);dump_jsonl_gz(out/"snapshots.jsonl.gz",snapshots);write_csv(out/"snapshot_retention.csv",retention)
    if any(x["reached"]==0 for x in retention):raise RuntimeError("a checkpoint has no retained snapshots; do not replace it; primary estimate unavailable")
    # Validate exact reconstruction for every retained snapshot before launching the future matrix.
    restore_checks=[]
    for snap in snapshots:
        refrow=row_lookup[(int(snap["repeat"]),int(snap["episode"]),int(snap["decision_index"]))]
        check=exact_restore_check(cls,kwargs,snap,refrow);restore_checks.append(check)
        if not check["exact"]:raise RuntimeError(f"formal snapshot exact-restore mismatch: {check}")
    write_csv(out/"snapshot_restore_checks.csv",restore_checks)
    # Freeze model fingerprints before replay.
    branch_summary=[];step_file=out/"branch_steps.csv.gz";future_rows=[];snapshot_acc={}
    step_fields=["repeat","episode","target_t","future_rng_seed","branch","decision_index","action","policy_called","policy_call_role","next_step_reading_visible","B_observation_to_policy","true_C_diagnostic","P_diagnostic_only","reward_raw","cumulative_return_from_t","terminated","termination_reasons","rng0_digest_after_step","rng1_digest_after_step"]
    with gzip.open(step_file,"wt",newline="",encoding="utf-8") as stepout:
        stepwriter=csv.DictWriter(stepout,fieldnames=step_fields,extrasaction="ignore");stepwriter.writeheader()
        for snap in snapshots:
            r=int(snap["repeat"]);e=int(snap["episode"]);t0=int(snap["decision_index"]);model=models[r]
            accum={"D_visible":[],"D_missing":[],"D_0_1":[],"D_0_9":[],"D_0_9_minus_D_0_1":[],
              "wait_messages_q01":[],"send_messages_q01":[],"wait_messages_q09":[],"send_messages_q09":[],
              "wait_early_exit_q01":[],"send_early_exit_q01":[],"wait_early_exit_q09":[],"send_early_exit_q09":[],
              "wait_steps_q01":[],"send_steps_q01":[],"wait_steps_q09":[],"send_steps_q09":[]}
            for f in range(FUTURES):
                fs=future_seed(cfg,r,e,f)
                branches={}
                for name,a,v in (("wait_visible",0,True),("send_visible",1,True),("wait_missing",0,False),("send_missing",1,False)):
                    res,steps=run_branch(cls,kwargs,model,snap,fs,a,v,name,True);branches[name]=res
                    for sr in steps:stepwriter.writerow(sr)
                # Common random number audit over every time index where all four paths remain alive.
                trace=[branches[k]["C_P_trace"] for k in ("wait_visible","send_visible","wait_missing","send_missing")]
                common=min(map(len,trace));mismatch=None
                for i in range(common):
                    if any(trace[j][i]!=trace[0][i] for j in range(1,4)):
                        mismatch={"future":f,"index":i,"records":[trace[j][i] for j in range(4)]};break
                if mismatch:raise RuntimeError(f"four-branch RNG/C/P mismatch: {mismatch}")
                dv=branches["wait_visible"]["return_raw"]-branches["send_visible"]["return_raw"]
                dm=branches["wait_missing"]["return_raw"]-branches["send_missing"]["return_raw"]
                d01=.1*dv+.9*dm;d09=.9*dv+.1*dm
                def mix(field,action,q):
                    vis=branches[f"{action}_visible"][field];miss=branches[f"{action}_missing"][field]
                    return q*vis+(1-q)*miss
                fr={"repeat":r,"episode":e,"target_t":t0,"snapshot_sha256_full":snap["snapshot_sha256_full"],"future_index":f,"future_rng_seed":fs,
                  "D_visible":dv,"D_missing":dm,"D_0_1":d01,"D_0_9":d09,"D_0_9_minus_D_0_1":d09-d01,
                  "wait_return_q01":mix("return_raw","wait",.1),"send_return_q01":mix("return_raw","send",.1),
                  "wait_return_q09":mix("return_raw","wait",.9),"send_return_q09":mix("return_raw","send",.9),"shared_C_P_rng_steps":common,"rng_trace_match":True}
                for qtag,q in (("q01",.1),("q09",.9)):
                    fr[f"wait_messages_{qtag}"]=mix("n_messages","wait",q);fr[f"send_messages_{qtag}"]=mix("n_messages","send",q)
                    fr[f"wait_early_exit_{qtag}"]=mix("strict_early_exit","wait",q);fr[f"send_early_exit_{qtag}"]=mix("strict_early_exit","send",q)
                    fr[f"wait_steps_{qtag}"]=mix("steps_from_t","wait",q);fr[f"send_steps_{qtag}"]=mix("steps_from_t","send",q)
                future_rows.append(fr)
                for key in accum:accum[key].append(fr[key])
            snaprow={"repeat":r,"episode":e,"target_t":t0,"snapshot_sha256_full":snap["snapshot_sha256_full"],"future_count":FUTURES,
              **{k:float(np.mean(v)) for k,v in accum.items()},"checkpoint_sha256":snap["checkpoint_sha256"]}
            snapshot_acc[(r,e)]=snaprow
    write_gz(out/"future_branch_contrasts.csv.gz",future_rows)
    snapshot_rows=list(snapshot_acc.values());write_csv(out/"snapshot_summary.csv",snapshot_rows)
    if any(dqn_fingerprint(models[r])!=fps[r] for r in range(5)):raise RuntimeError("a frozen model fingerprint changed during replay")
    checkpoint_rows=[]
    value_keys=list(snapshot_rows[0].keys())
    metrics=[k for k in value_keys if k.startswith("D_") or k.startswith("wait_") or k.startswith("send_")]
    for r in range(5):
        rr=[x for x in snapshot_rows if x["repeat"]==r]
        if not rr:raise RuntimeError(f"repeat {r} has no reachable snapshot")
        row={"repeat":r,"n_snapshots":len(rr),"n_t10":sum(x["target_t"]==10 for x in rr),"n_t25":sum(x["target_t"]==25 for x in rr),"n_t40":sum(x["target_t"]==40 for x in rr),"checkpoint_sha256":ckmeta[r]["sha256"]}
        for k in metrics:row[k]=float(np.mean([x[k] for x in rr]))
        checkpoint_rows.append(row)
    write_csv(out/"checkpoint_summary.csv",checkpoint_rows)
    statkeys=["D_visible","D_missing","D_0_1","D_0_9","D_0_9_minus_D_0_1"]
    summary={k:t_ci([float(x[k]) for x in checkpoint_rows]) for k in statkeys}
    summary["statistical_unit"]="five frozen B training checkpoints; snapshot and future averages are nested within checkpoint"
    summary["n_checkpoints"]=len(checkpoint_rows);summary["n_reference_episodes"]=len(reference_eps);summary["n_retained_snapshots"]=len(snapshots)
    summary["n_future_replays"]=len(future_rows);summary["n_full_branch_trajectories"]=4*len(future_rows)
    summary["interpretation_rules"]={"D_q_positive":"wait has greater mean raw return than send at that q","D_q_negative":"generic send has greater mean raw return than wait at that q",
      "primary_positive":"higher read recovery probability increases relative value of waiting","action_switch":"requires D(0.1) and D(0.9) to support opposite signs, with checkpoint-level intervals excluding zero"}
    writej(out/"summary.json",summary)
    # Per-q descriptive message, exit and length means, nested through snapshot then checkpoint.
    descriptive={}
    for key in ("wait_messages_q01","send_messages_q01","wait_messages_q09","send_messages_q09","wait_early_exit_q01","send_early_exit_q01","wait_early_exit_q09","send_early_exit_q09","wait_steps_q01","send_steps_q01","wait_steps_q09","send_steps_q09"):
        descriptive[key]=float(np.mean([x[key] for x in checkpoint_rows]))
    # Derive the probability of disengagement exactly on decision 51 from the saved
    # branch step log; this is descriptive and does not alter the primary analysis.
    disengage51=[]
    by_branch={}
    with gzip.open(step_file,"rt",newline="",encoding="utf-8") as f:
        for row in csv.DictReader(f):
            key=(int(row["repeat"]),int(row["episode"]),int(row["target_t"]),int(row["future_rng_seed"]),row["branch"])
            by_branch.setdefault(key,[]).append(row)
    for key,rr in by_branch.items():
        last=rr[-1];t0=key[2];steps=len(rr)
        disengage51.append(bool("disengagement" in last["termination_reasons"] and steps==(51-t0)))
    descriptive["branch_disengaged_at_step_51_rate"] = float(np.mean(disengage51)) if disengage51 else 0.0
    descriptive["branch_trajectory_count_reconstructed"] = len(by_branch)
    writej(out/"descriptive_metrics.json",descriptive)
    write_svg_plot(out,checkpoint_rows,summary)
    report=make_report(args.run_id,checkpoint_rows,summary,retention,descriptive,upstream,seed_rows)
    (out/"REPORT.md").write_text(report,encoding="utf-8")
    # Complete output metadata and final protection audit.
    cfg["status"]="completed";writej(out/"frozen_config.json",cfg)
    writej(out/"runtime_manifest.json",{"python":platform.python_version(),"elapsed_seconds":time.time()-start_time,"upstream_verification":upstream,
      "source_sha256":{"runner":sha256_of_file(HERE),"config":sha256_of_file(CFG_PATH),"dropout_replay_helper":sha256_of_file(PART2/"s3a_dropout_wait/scripts/run_dropout_wait.py"),
        "snapshot_helper":sha256_of_file(PART2/"s3a_missingness_timing/scripts/run_missingness_timing.py")},"model_updates":0,"training_steps":0})
    protect_after(out)
    print(json.dumps({"run_dir":str(out),"summary":summary,"protection":readj(out/"protection_after.json")},ensure_ascii=False))

def make_report(run_id,cp_rows,summary,retention,desc,upstream,seed_rows):
    d01=summary["D_0_1"];d09=summary["D_0_9"];primary=summary["D_0_9_minus_D_0_1"]
    if primary["ci95_low"] is not None and primary["ci95_low"]>0:
        rel="95% 区间在0以上：按预定规则，有证据表明读数恢复概率提高会增加等待的相对价值。"
    elif primary["ci95_high"] is not None and primary["ci95_high"]<0:
        rel="95% 区间在0以下：按预定规则，有证据表明读数恢复概率提高会降低等待的相对价值。"
    else:rel="95% 区间覆盖0：相对价值变化的方向证据不足。"
    if d01["ci95_high"] is not None and d09["ci95_low"] is not None and d01["ci95_high"]<0<d09["ci95_low"]:switch="两个q的区间分别支持低恢复概率时发、高恢复概率时等，支持首步偏好由发转等。"
    elif d09["ci95_high"] is not None and d01["ci95_low"] is not None and d09["ci95_high"]<0<d01["ci95_low"]:switch="两个q的区间分别支持低恢复概率时等、高恢复概率时发，支持首步偏好由等转发。"
    else:switch="D(0.1)与D(0.9)没有以区间明确支持相反首步动作；相对价值变化不自动表示首步偏好改变。"
    lines=[f"# 冻结 B 的读数等待回放 pilot（{run_id}）","","## 预先分开的两个问题","",rel,switch,"",
      f"主指标 D(0.9)−D(0.1) 均值 {primary['mean']:.3f}，描述性95% t区间 [{primary['ci95_low']:.3f}, {primary['ci95_high']:.3f}]（五个 checkpoint，df=4）。",
      f"D(0.1)={d01['mean']:.3f} [{d01['ci95_low']:.3f}, {d01['ci95_high']:.3f}]；D(0.9)={d09['mean']:.3f} [{d09['ci95_low']:.3f}, {d09['ci95_high']:.3f}]。正值偏向等，负值偏向发。","",
      "## 五个 checkpoint","","|repeat|保留快照|D(0.1)|D(0.9)|D(0.9)−D(0.1)|","|---:|---:|---:|---:|---:|"]
    for x in cp_rows:lines.append(f"|{x['repeat']}|{x['n_snapshots']}|{x['D_0_1']:.3f}|{x['D_0_9']:.3f}|{x['D_0_9_minus_D_0_1']:.3f}|")
    lines += ["","## 快照保留", "","|repeat|分配30回合|到达t=10|到达t=25|到达t=40|保留总数|未到达|","|---:|---:|---:|---:|---:|---:|---:|"]
    for x in retention:lines.append(f"|{x['repeat']}|30|{x['reached_t10']}|{x['reached_t25']}|{x['reached_t40']}|{x['reached']}|{x['not_reached']}|")
    lines += ["","## 分支描述性结果", "",f"q=0.1：wait/send 平均消息数 {desc['wait_messages_q01']:.2f}/{desc['send_messages_q01']:.2f}；严格提前退出率 {desc['wait_early_exit_q01']:.3f}/{desc['send_early_exit_q01']:.3f}；从t起平均步数 {desc['wait_steps_q01']:.2f}/{desc['send_steps_q01']:.2f}。",
      f"q=0.9：wait/send 平均消息数 {desc['wait_messages_q09']:.2f}/{desc['send_messages_q09']:.2f}；严格提前退出率 {desc['wait_early_exit_q09']:.3f}/{desc['send_early_exit_q09']:.3f}；从t起平均步数 {desc['wait_steps_q09']:.2f}/{desc['send_steps_q09']:.2f}。",
      f"分支逐步日志重建的第51步退出比例为 {desc.get('branch_disengaged_at_step_51_rate',float('nan')):.3f}（{desc.get('branch_trajectory_count_reconstructed',0)}条完整分支）。","",
      "## 检查、复现与限制","",f"- 共 {summary['n_reference_episodes']} 条正常可见参考回合、{summary['n_retained_snapshots']} 个快照、{summary['n_future_replays']} 个快照未来、{summary['n_full_branch_trajectories']} 条分支自然回放。",
      "- Smoke字段顺序、精确快照恢复、缺失分支不调用模型及四支共享C/P/RNG流检查均通过；正式每个快照的原随机状态/参考动作恢复核验均通过。",
      f"- 上游核验 commit={upstream['head']}；模型冻结，无训练或参数更新。种子表3152项均唯一并经历史重叠扫描。",
      "- 区间只以五个独立训练 checkpoint 为单位；多个快照/未来是其内部重复，不能当成额外模型。结果只适用于本次合成环境、正常B轨迹所到达的快照和t+2后恢复可见的设定，不估计现实传感器的可用性。","",
      "复现命令（同一run-id会拒绝覆盖；复跑需登记全新种子和run-id）：","","```bash",
      "MPLCONFIGDIR=/tmp/neurosync_wait_reading_mpl part2_stepcount/s2_env/.venv/bin/python \\",
      f"  part2_stepcount/s3a_wait_for_reading/scripts/run_wait_for_reading_pilot.py --run-id {run_id}","```","",
      "查看：`checkpoint_summary.csv`、`snapshot_summary.csv`、`future_branch_contrasts.csv.gz`、`branch_steps.csv.gz`、`D_by_read_probability.png` 和 `summary.json`。"]
    return "\n".join(lines)+"\n"

start_time=time.time()
if __name__=="__main__":main()
