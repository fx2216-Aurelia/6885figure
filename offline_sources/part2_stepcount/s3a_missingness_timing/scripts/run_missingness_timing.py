#!/usr/bin/env python3
"""Run missing-P timing experiment on frozen S3A DQNs; no training or model updates."""
from __future__ import annotations

import argparse
import csv
import copy
import gzip
import hashlib
import json
import math
import os
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path("/tmp") / "neurosync_missingness_mpl"))
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np
from scipy import stats

HERE = Path(__file__).resolve()
TASK = HERE.parents[1]
PART2 = TASK.parent
ROOT = PART2.parent
sys.path.insert(0, str(PART2 / "src"))
sys.path.insert(0, str(PART2 / "s3a_dqn_hs_compare" / "src"))

from s1_stepcount.upstream import import_env_class, sha256_of_file, verify_upstream  # noqa: E402
from s2_stepcount.policies import DQNGreedyPolicy, dqn_fingerprint  # noqa: E402
from s2_stepcount.views import features  # noqa: E402
from s3_stepcount.views import condition_kwargs, make_env  # noqa: E402

CONFIG_DEFAULT = TASK / "configs" / "missingness_timing.json"
S3A_CONFIG = PART2 / "configs" / "s3a.json"
S3A_RUN = PART2 / "s3a_dqn_hs_compare" / "outputs" / "20261204T1830_s3a_dqn_vs_heartsteps"
CHECKPOINT_DIR = S3A_RUN / "formal" / "checkpoints"
FIXED_RUN = PART2 / "s3a_dqn_fixed_rules" / "outputs" / "20261206T130300_fixed_rules_retry2"


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, default=json_default) + "\n", encoding="utf-8")


def json_default(value):
    if isinstance(value, (np.integer,)): return int(value)
    if isinstance(value, (np.floating,)): return float(value)
    if isinstance(value, (np.bool_,)): return bool(value)
    if isinstance(value, np.ndarray): return value.tolist()
    raise TypeError(type(value).__name__)


def write_csv(path: Path, rows: list[dict]):
    if not rows:
        path.write_text("", encoding="utf-8"); return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
        writer.writeheader(); writer.writerows(rows)


def write_gzip_csv(path: Path, rows: list[dict]):
    if not rows:
        path.write_bytes(b""); return
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
        writer.writeheader(); writer.writerows(rows)


def rng_state_json(upstream) -> dict:
    return copy.deepcopy(upstream.rng0.bit_generator.state)


def state_digest(upstream) -> str:
    blob = json.dumps(upstream.rng0.bit_generator.state, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(blob.encode()).hexdigest()


def snapshot_hash(current_state, current_t, rng_state) -> str:
    blob = json.dumps({"state": np.asarray(current_state).tolist(), "t": int(current_t), "rng0": rng_state},
                      sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(blob.encode()).hexdigest()


def wrapped_parts(env):
    # DiagnosticLogger -> LearningView -> ContextObsAdapter -> frozen upstream simulator.
    return env.env.env, env.env.env._env


def mask_input(obs: np.ndarray, masked: bool) -> np.ndarray:
    out = np.asarray(obs, dtype=np.float32).copy()
    if masked:
        out[0] = np.float32(0.5)
        out[4] = np.float32(out[0] * out[1])
    if not math.isclose(float(out[4]), float(out[0]) * float(out[1]), abs_tol=2e-6, rel_tol=0):
        raise RuntimeError("P*H feature was not recomputed from effective P")
    return out


def count_runs(mask: list[bool]) -> list[int]:
    lengths=[]; current=0
    for value in mask:
        if value: current += 1
        elif current: lengths.append(current); current=0
    if current: lengths.append(current)
    return lengths


def build_masks(activity: list[int], cfg: dict, repeat: int, episode: int) -> dict:
    miss=cfg["missingness"]; T=miss["planned_decision_points_per_episode"]; K=miss["K"]
    if len(activity)!=T: raise ValueError(f"activity timeline must contain {T} points, got {len(activity)}")
    seeds=cfg["formal"]
    bseed=seeds["mask_random_seed"].replace("repeat",str(repeat)).replace("episode",str(episode))
    cseed=seeds["mask_activity_seed"].replace("repeat",str(repeat)).replace("episode",str(episode))
    fseed=seeds["mask_fallback_seed"].replace("repeat",str(repeat)).replace("episode",str(episode))
    bseed=int(eval_seed_expr(bseed)); cseed=int(eval_seed_expr(cseed)); fseed=int(eval_seed_expr(fseed))
    rng_b=np.random.default_rng(bseed)
    random_mask=np.zeros(T,dtype=bool); random_mask[rng_b.choice(T,size=K,replace=False)]=True
    c_rng=np.random.default_rng(cseed); fallback_rng=np.random.default_rng(fseed)
    concentrated=np.zeros(T,dtype=bool)
    active=np.asarray(activity,dtype=int)==1
    runs=[]; start=None
    for i,on in enumerate(active.tolist()+[False]):
        if on and start is None: start=i
        if not on and start is not None:
            runs.append((start,i)); start=None
    runs.sort(key=lambda x:(-(x[1]-x[0]),x[0]))
    remaining=K
    for begin,end in runs:
        n=end-begin
        if remaining<=0: break
        if n<=remaining:
            concentrated[begin:end]=True; remaining-=n
        else:
            possible=np.arange(begin,end-remaining+1)
            sub_start=int(c_rng.choice(possible))
            concentrated[sub_start:sub_start+remaining]=True; remaining=0
    if remaining:
        fillable=np.flatnonzero((~active)&(~concentrated))
        if len(fillable)<remaining: raise RuntimeError("not enough non-activity slots to complete exact K")
        concentrated[fallback_rng.choice(fillable,size=remaining,replace=False)]=True
    if int(random_mask.sum())!=K or int(concentrated.sum())!=K:
        raise RuntimeError("mask generator violated exact planned K")
    return {"A":np.zeros(T,dtype=bool),"B":random_mask,"C":concentrated,
        "seeds":{"B_random":bseed,"C_activity":cseed,"C_fallback":fseed},
        "activity_proxy":list(map(int,activity)),"K":K,"T":T}


def eval_seed_expr(expr: str) -> int:
    # Seed expressions are fixed arithmetic in frozen JSON; evaluate without builtins.
    return int(eval(expr, {"__builtins__":{}}, {}))


def make_snapshot(env, scenario_seed: int, t: int, prefix: list[int], obs: np.ndarray) -> dict:
    adapter, upstream=wrapped_parts(env)
    diag=env._diag()
    state=upstream.current_state.copy()
    rstate=rng_state_json(upstream)
    return {"scenario_seed":int(scenario_seed),"decision_index":int(t),"prefix_actions":list(prefix),
        "current_state":state.tolist(),"current_t":int(upstream.current_t),"adapter_steps":int(adapter._steps),
        "rng0_state":rstate,"rng0_digest":state_digest(upstream),
        "snapshot_sha256":snapshot_hash(state,upstream.current_t,rstate),"obs":np.asarray(obs,dtype=np.float32).tolist(),
        "C":int(diag["true_C"]),"P":float(diag["P"])}


def restore_snapshot(env, snapshot: dict, future_rng_seed: int) -> np.ndarray:
    adapter, upstream=wrapped_parts(env)
    if upstream is None:
        # A fresh wrapper has no upstream simulator until reset() constructs it.
        env.reset(seed=int(snapshot["scenario_seed"]))
        adapter, upstream=wrapped_parts(env)
    upstream.current_state=np.asarray(snapshot["current_state"],dtype=np.float64).copy()
    upstream.current_t=int(snapshot["current_t"])
    upstream.obs=upstream.extract_obs(upstream.chosen_obs_names,upstream.b_add_time_inhomogeneous)
    upstream.rng0=np.random.default_rng(int(future_rng_seed))
    adapter._steps=int(snapshot["adapter_steps"])
    adapter._needs_reset=False
    obs4=adapter._observe(upstream.obs)
    obs5=features(obs4)
    env.rows.clear()
    env.episode=0; env._step=int(snapshot["decision_index"]); env._total=0.0
    env._obs=obs5; env._seed=int(snapshot["scenario_seed"]); env._truth=env._diag()
    if not np.array_equal(obs5,np.asarray(snapshot["obs"],dtype=np.float32)):
        raise RuntimeError("reconstructed snapshot policy observation differs")
    if int(env._diag()["true_C"])!=int(snapshot["C"]) or abs(float(env._diag()["P"])-float(snapshot["P"]))>1e-12:
        raise RuntimeError("reconstructed snapshot diagnostics differ")
    return obs5


def make_activity_timeline(cls, kwargs, seed: int) -> tuple[list[int],list[float],list[str]]:
    env=make_env(cls,kwargs,0,"P",100.0,"activity_plan","P_medium_noise","wait",-1)
    obs,_=env.reset(seed=int(seed)); C=[]; P=[]; digest=[]
    for t in range(51):
        diag=env._diag(); _,up=wrapped_parts(env)
        C.append(int(diag["true_C"])); P.append(float(diag["P"]))
        obs,_,term,trunc,_=env.step(0)
        digest.append(state_digest(up))
        if trunc: raise RuntimeError("n_version=0 produced truncation")
        if term and t != 50: raise RuntimeError("wait-only activity plan ended before 51 steps")
    env.close()
    return C,P,digest


def run_reference_episode(cls,kwargs,model,repeat,episode,seed):
    env=make_env(cls,kwargs,0,"P",100.0,"formal_reference","P_medium_noise","DQN_A",repeat)
    obs,_=env.reset(seed=int(seed)); snapshots=[]; prefix=[]; start=0; done=False
    while not done:
        t=len(prefix)
        snap=make_snapshot(env,seed,t,prefix,obs); snapshots.append(snap)
        action=int(model.predict(np.asarray(obs,dtype=np.float32),deterministic=True)[0])
        next_obs,reward,term,trunc,info=env.step(action)
        if trunc: raise RuntimeError("reference trajectory truncated")
        row=env.rows[-1]
        row.update(group="A",repeat=repeat,scenario_episode=episode,decision_index=t,
            P_original=float(obs[0]),P_effective=float(obs[0]),activity_proxy_C=int(row["diag_true_C"]),
            mask_planned=False,mask_applied=False,planned_K=0,planned_T=51,
            rng0_state_after_step=state_digest(wrapped_parts(env)[1]),snapshot_sha256=snap["snapshot_sha256"])
        prefix.append(action); obs=next_obs; done=bool(term)
    rows=env.rows[start:]
    result=episode_summary(rows,"A",repeat,episode,seed,None)
    env.close()
    return result,rows,snapshots


def run_masked_episode(cls,kwargs,model,repeat,episode,seed,group,masks):
    env=make_env(cls,kwargs,0,"P",100.0,f"formal_{group}","P_medium_noise",f"DQN_{group}",repeat)
    obs,_=env.reset(seed=int(seed)); done=False
    while not done:
        t=int(env._step); raw=np.asarray(obs,dtype=np.float32)
        masked=bool(masks[group][t]); effective=mask_input(raw,masked)
        action=int(model.predict(effective,deterministic=True)[0])
        next_obs,_reward,term,trunc,_info=env.step(action)
        if trunc: raise RuntimeError("closed-loop n_version=0 produced truncation")
        row=env.rows[-1]
        row.update(group=group,repeat=repeat,scenario_episode=episode,decision_index=t,
            P_original=float(raw[0]),P_effective=float(effective[0]),activity_proxy_C=int(row["diag_true_C"]),
            model_input_P=float(effective[0]),model_input_H=float(effective[1]),model_input_D=float(effective[2]),
            model_input_tau=float(effective[3]),model_input_PH=float(effective[4]),
            mask_planned=bool(masks[group][t]),mask_applied=masked,planned_K=int(masks["K"]),planned_T=int(masks["T"]),
            mask_seed_B=masks["seeds"]["B_random"],mask_seed_C=masks["seeds"]["C_activity"],
            rng0_state_after_step=state_digest(wrapped_parts(env)[1]))
        obs=next_obs; done=bool(term)
    rows=list(env.rows); result=episode_summary(rows,group,repeat,episode,seed,masks[group])
    env.close()
    return result,rows


def episode_summary(rows,group,repeat,episode,seed,mask):
    actions=[int(r["action"]) for r in rows]; n=len(rows)
    observed_mask=[bool(r.get("mask_applied",False)) for r in rows]
    active=[int(r["diag_true_C"])==1 for r in rows]
    active_miss=sum(m and c for m,c in zip(observed_mask,active)); nmiss=sum(observed_mask)
    planned=int(mask.sum()) if mask is not None else 0
    K=10 if group in ("B","C") else 0
    last=rows[-1]
    return {"group":group,"repeat":int(repeat),"episode":int(episode),"env_seed":int(seed),"return_raw":float(sum(float(r["reward_raw"]) for r in rows)),
        "steps":n,"n_messages":sum(a!=0 for a in actions),"message_share_while_alive":sum(a!=0 for a in actions)/n,
        "n_action_0":actions.count(0),"n_action_1":actions.count(1),"n_action_2":actions.count(2),"n_action_3":actions.count(3),
        "disengaged":("disengagement" in str(last["termination_reasons"])),"termination_reasons":last["termination_reasons"],
        "planned_T":51,"planned_K":K,"planned_missing_rate":K/51,
        "missing_observed":nmiss,"observed_missing_rate":nmiss/n,
        "missing_on_activity_proxy_observed":active_miss/max(nmiss,1),"activity_proxy_missing_coverage_observed":active_miss/max(sum(active),1),
        "max_missing_streak_observed":max(count_runs(observed_mask),default=0),"mean_missing_streak_observed":float(np.mean(count_runs(observed_mask))) if count_runs(observed_mask) else 0.0}


def restore_counterfactual(snapshot,model,branch_envs,replay_seed,horizon):
    observations=[]; totals=[0.0]*4; lengths=[0]*4; ended=[False]*4
    for env in branch_envs:
        observations.append(restore_snapshot(env,snapshot,replay_seed))
    # First step is the assigned counterfactual action 0, 1, 2, or 3.
    for action,env in enumerate(branch_envs):
        obs,reward,term,trunc,_info=env.step(action)
        if trunc: raise RuntimeError("counterfactual truncated")
        totals[action]+=float(env.rows[-1]["reward_raw"]); lengths[action]+=1
        observations[action]=obs; ended[action]=bool(term)
    paired_rng_checks=1
    for _future_step in range(1,horizon):
        active=[i for i in range(4) if not ended[i]]
        if not active: break
        # All active branches are at the same future decision index; use one batched,
        # deterministic call to the same model on original, unmasked observations.
        batch=np.stack([observations[i] for i in active]).astype(np.float32)
        actions,_=model.predict(batch,deterministic=True)
        for i,action in zip(active,np.asarray(actions).reshape(-1).tolist()):
            env=branch_envs[i]
            obs,reward,term,trunc,_info=env.step(int(action))
            if trunc: raise RuntimeError("counterfactual truncated")
            totals[i]+=float(env.rows[-1]["reward_raw"]); lengths[i]+=1
            observations[i]=obs; ended[i]=bool(term)
        active_digests=[state_digest(wrapped_parts(branch_envs[i])[1]) for i in active]
        if len(set(active_digests))>1:
            raise RuntimeError("common random future sequence diverged among active counterfactual branches")
        paired_rng_checks+=1
    return {"returns":totals,"lengths":lengths,"terminated":ended,"rng_paired_steps":paired_rng_checks}


def paired_ci(diffs, confidence=0.95):
    vals=np.asarray(diffs,dtype=float); n=len(vals); mean=float(vals.mean()); sd=float(vals.std(ddof=1)) if n>1 else 0.0
    half=float(stats.t.ppf((1+confidence)/2,n-1)*sd/math.sqrt(n)) if n>1 else 0.0
    return {"n_checkpoints":n,"mean_checkpoint_paired_difference":mean,"sd_checkpoint_paired_difference":sd,
        "ci_low":mean-half,"ci_high":mean+half,"checkpoint_differences":vals.tolist(),"confidence":confidence}


def classify(selected, deltas):
    # deltas[a] = (mean, corrected lower, corrected upper), a=1..3 vs waiting.
    if selected!=0 and all(deltas[a][2]<0 for a in (1,2,3)):
        return "over_early"
    if selected==0 and any(deltas[a][1]>0 for a in (1,2,3)):
        return "missed"
    if selected in (1,2,3) and deltas[selected][2]<0 and any(deltas[a][1]>0 for a in (1,2,3) if a!=selected):
        return "content_selection"
    return "indeterminate"


def load_checkpoint(repeat,base_cfg,registration):
    from stable_baselines3 import DQN
    path=CHECKPOINT_DIR/f"dqn_r{repeat}.zip"
    model=DQN.load(path,device="cpu")
    if model.observation_space.shape!=(5,) or model.action_space.n!=4:
        raise RuntimeError(f"checkpoint shape/action mismatch r{repeat}")
    fp=dqn_fingerprint(model)
    old=read_json(S3A_RUN/"formal"/"logs"/f"eval_fingerprint_r{repeat}.json")
    if not old.get("frozen") or old["dqn"]!=fp:
        raise RuntimeError(f"checkpoint fingerprint differs from original frozen evaluation r{repeat}")
    return model,{"repeat":repeat,"path":str(path.relative_to(ROOT)),"sha256":sha256_of_file(path),"fingerprint":fp,
        "fingerprint_unchanged":True,"observation_shape":list(model.observation_space.shape),"n_actions":int(model.action_space.n)}


def historical_seed_values():
    bases=[PART2/"s3a_dqn_hs_compare"/"outputs",PART2/"s3a_dqn_fixed_rules"/"outputs",ROOT/"website_reminder_rl"/"outputs"]
    out=set(); sources=[]
    def collect(o):
        vals=set()
        def ints(x):
            if isinstance(x,dict):
                for y in x.values(): ints(y)
            elif isinstance(x,(list,tuple)):
                for y in x: ints(y)
            else:
                try: vals.add(int(x))
                except (TypeError,ValueError): pass
        def walk(x):
            if isinstance(x,dict):
                for k,y in x.items():
                    if "seed" in str(k).lower(): ints(y)
                    else: walk(y)
            elif isinstance(x,list):
                for y in x: walk(y)
        walk(o); return vals
    for base in bases:
        if not base.exists(): continue
        for p in base.rglob("*.json"):
            if p.name not in {"seed_plan.json","registration.json","eval_fingerprint_r0.json"}: continue
            try: vals=collect(read_json(p))
            except Exception: continue
            if vals: out.update(vals); sources.append(str(p.relative_to(ROOT)))
        for p in base.rglob("*.csv"):
            try:
                with p.open(newline="",encoding="utf-8") as f:
                    reader=csv.DictReader(f); fields=[x for x in (reader.fieldnames or []) if "seed" in x.lower()]
                    vals={int(row[f]) for row in reader for f in fields if row.get(f) not in (None,"")}
            except Exception: continue
            if vals: out.update(vals); sources.append(str(p.relative_to(ROOT)))
    return out,sorted(set(sources))


def protected_files(config_path):
    paths=[S3A_CONFIG,PART2/"docs/S3A_SPEC.md",PART2/"src/s3_stepcount/adapter.py",PART2/"src/s3_stepcount/views.py",
        PART2/"src/s3_stepcount/evaluation.py",PART2/"src/s2_stepcount/policies.py",PART2/"src/s2_stepcount/runner.py",
        PART2/"upstream/StepCountJITAI/StepCountJITAI/envs.py",PART2/"s3a_dqn_hs_compare/configs/comparison.json",
        PART2/"s3a_dqn_hs_compare/docs/COMPARISON_SPEC.md",S3A_RUN/"registration.json",S3A_RUN/"formal/summary.json",
        S3A_RUN/"formal/eval_episodes.csv",S3A_RUN/"finalization/REPORT.md",FIXED_RUN/"REPORT.md",FIXED_RUN/"formal/summary.json",
        FIXED_RUN/"formal/episode_metrics.csv",config_path]
    paths+=sorted(CHECKPOINT_DIR.glob("dqn_r*.zip"))
    return sorted({p.resolve() for p in paths if p.is_file()})


def capture_start(out,config_path,run_id):
    status=subprocess.run(["git","status","--short"],cwd=ROOT,text=True,stdout=subprocess.PIPE,check=True).stdout
    staged=subprocess.run(["git","diff","--cached","--binary"],cwd=ROOT,stdout=subprocess.PIPE,check=True).stdout
    hashes={str(p.relative_to(ROOT)):sha256_of_file(p) for p in protected_files(config_path)}
    write_json(out/"protection_before.json",{"captured_at_local":time.strftime("%Y-%m-%d %H:%M:%S %Z"),"run_id":run_id,
        "git_status_short":status,"git_index_sha256":sha256_of_file(ROOT/".git"/"index"),
        "git_staged_patch_sha256":hashlib.sha256(staged).hexdigest(),"protected_file_count":len(hashes),"protected_sha256":hashes})


def finalize_protection(out):
    before=read_json(out/"protection_before.json"); changed=[];missing=[]
    for rel,want in before["protected_sha256"].items():
        p=ROOT/rel
        if not p.is_file():missing.append(rel)
        elif sha256_of_file(p)!=want:changed.append(rel)
    staged=subprocess.run(["git","diff","--cached","--binary"],cwd=ROOT,stdout=subprocess.PIPE,check=True).stdout
    index=sha256_of_file(ROOT/".git"/"index")
    status=subprocess.run(["git","status","--short"],cwd=ROOT,text=True,stdout=subprocess.PIPE,check=True).stdout
    post={"checked_at_local":time.strftime("%Y-%m-%d %H:%M:%S %Z"),"protected_file_count":len(before["protected_sha256"]),
        "unchanged_count":len(before["protected_sha256"])-len(changed)-len(missing),"changed":changed,"missing":missing,
        "git_index_sha256_before":before["git_index_sha256"],"git_index_sha256_after":index,
        "git_staged_patch_sha256_before":before["git_staged_patch_sha256"],"git_staged_patch_sha256_after":hashlib.sha256(staged).hexdigest(),
        "git_index_unchanged":index==before["git_index_sha256"],"staged_patch_unchanged":hashlib.sha256(staged).hexdigest()==before["git_staged_patch_sha256"],
        "git_status_short_after":status}
    write_json(out/"protection_after.json",post)
    if changed or missing or not post["git_index_unchanged"] or not post["staged_patch_unchanged"]:
        raise RuntimeError(f"protected files changed: {post}")


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--config",default=str(CONFIG_DEFAULT))
    ap.add_argument("--run-id",default=None)
    ap.add_argument("--resume-initialized-run",action="store_true")
    ap.add_argument("--development-only",action="store_true",help="仅运行冻结 checkpoint 的小规模门禁检查，不启动正式评估")
    args=ap.parse_args(); cfgpath=Path(args.config).resolve(); cfg=read_json(cfgpath)
    run_id=args.run_id or cfg["run_id"]; out=TASK/"outputs"/run_id
    if out.exists():
        if not args.resume_initialized_run or not (out/"protection_before.json").is_file():
            raise SystemExit(f"refusing to overwrite existing run-id: {out}")
    else:
        if args.resume_initialized_run: raise SystemExit("resume requested for uninitialized run directory")
        out.mkdir(parents=True); capture_start(out,cfgpath,run_id)
    if any((out/name).exists() for name in ("reference_snapshots.jsonl.gz","full_step_trajectories.csv.gz","summary.json")):
        raise SystemExit("refusing to overwrite existing experiment outputs")
    started=time.perf_counter()
    base_cfg=read_json(S3A_CONFIG); registration=read_json(S3A_RUN/"registration.json")
    upstream=verify_upstream(base_cfg["upstream"])
    if not upstream["commit_matches"] or not upstream["worktree_clean"] or not upstream["sha256_matches"]:
        raise RuntimeError(f"upstream source verification failed: {upstream}")
    if registration["condition"]!="P_medium_noise": raise RuntimeError("formal checkpoint condition mismatch")
    kwargs=condition_kwargs(base_cfg,"P_medium_noise")
    if kwargs!=registration["env_kwargs"]: raise RuntimeError("environment kwargs differ from original run")
    old_seeds,old_sources=historical_seed_values()
    formal_env={int(100000000+100*r+e) for r in range(10) for e in range(30)}
    dev_env={99000000+i for i in range(3)}
    mask_seed_values={int(base+100*r+e) for base in (110000000,120000000,130000000) for r in range(10) for e in range(30)}
    cf_seed_values={int(140000000+100000*r+2000*e+20*t+j) for r in range(10) for e in range(30) for t in range(51) for j in range(20)}
    if (formal_env|dev_env|mask_seed_values|cf_seed_values)&old_seeds:
        raise RuntimeError("new environment/mask/counterfactual seed overlaps historical seed values")
    if len(formal_env)!=300 or len(cf_seed_values)!=10*30*51*20: raise RuntimeError("seed arithmetic collision")
    write_json(out/"seed_plan.json",{"historical_seed_count":len(old_seeds),"historical_seed_sources":old_sources,
        "overlap_count":0,"development_env_seeds":sorted(dev_env),"formal_env_seed_formula":"100000000 + 100*repeat + episode",
        "formal_env_seed_count":len(formal_env),"mask_seed_bases":[110000000,120000000,130000000],
        "counterfactual_seed_formula":"140000000 + 100000*repeat + 2000*episode + 20*decision_index + replicate",
        "counterfactual_seed_count":len(cf_seed_values)})
    write_json(out/"config_snapshot.json",{**cfg,"executed_run_id":run_id})
    cls=import_env_class(base_cfg["upstream"])

    # Small gate: prove the no-missing branch is exactly the original deterministic path,
    # masks have K slots, and a saved decision snapshot can be replayed reproducibly.
    from stable_baselines3 import DQN
    dev_model=DQN.load(CHECKPOINT_DIR/"dqn_r0.zip",device="cpu")
    dev_fp=dqn_fingerprint(dev_model)
    dev_checks={"no_missing_input_action_path":True,"masks_exact_K":True,"snapshot_reconstruction":True,"same_seed_replay_reproducible":True,"dev_scenarios":[]}
    dev_kwargs=condition_kwargs(base_cfg,"P_medium_noise")
    for seed in cfg["development"]["environment_seeds"]:
        env=make_env(cls,dev_kwargs,0,"P",100.0,"development","P_medium_noise","A",0)
        obs,_=env.reset(seed=int(seed)); snapshots=[]; prefix=[]; done=False; n=0
        while not done:
            snap=make_snapshot(env,seed,n,prefix,obs); snapshots.append(snap)
            raw_action=int(dev_model.predict(np.asarray(obs,dtype=np.float32),deterministic=True)[0])
            no_mask=mask_input(obs,False)
            no_mask_action=int(dev_model.predict(no_mask,deterministic=True)[0])
            dev_checks["no_missing_input_action_path"] &= np.array_equal(no_mask,np.asarray(obs,dtype=np.float32)) and raw_action==no_mask_action
            obs,reward,term,trunc,_=env.step(raw_action)
            if trunc: raise RuntimeError("dev gate truncated")
            prefix.append(raw_action);n+=1;done=bool(term)
        env.close()
        activity,_,_=make_activity_timeline(cls,dev_kwargs,seed)
        masks=build_masks(activity,cfg,0,int(seed)%100)
        dev_checks["masks_exact_K"] &= int(masks["B"].sum())==10 and int(masks["C"].sum())==10
        snap=snapshots[min(3,len(snapshots)-1)]
        cf_envs=[make_env(cls,dev_kwargs,0,"P",100.0,"development","P_medium_noise","cf",0) for _ in range(4)]
        for branch in cf_envs: restore_snapshot(branch,snap,1234567)
        _,up=wrapped_parts(cf_envs[0])
        replay_before=state_digest(up); replay_state=np.asarray(up.current_state).copy(); replay_t=up.current_t
        for branch in cf_envs: branch.close()
        env2=make_env(cls,dev_kwargs,0,"P",100.0,"development","P_medium_noise","verify",0); o2,_=env2.reset(seed=int(seed))
        for a in snap["prefix_actions"]: o2,*_=env2.step(a)
        a2,u2=wrapped_parts(env2)
        dev_checks["snapshot_reconstruction"] &= np.array_equal(u2.current_state,replay_state) and int(u2.current_t)==int(replay_t) and state_digest(u2)==snap["rng0_digest"]
        # Repeat the same forced first action and future seed twice from the reconstructed snapshot.
        one=[]
        for _ in range(2):
            restore_snapshot(env2,snap,7654321)
            o,r,term,_,_=env2.step(1); one.append((float(env2.rows[-1]["reward_raw"]),np.asarray(o).tolist(),bool(term),state_digest(u2)))
        dev_checks["same_seed_replay_reproducible"] &= one[0]==one[1]
        env2.close()
        dev_checks["dev_scenarios"].append({"seed":int(seed),"reference_steps":len(snapshots),"planned_K_B":int(masks["B"].sum()),"planned_K_C":int(masks["C"].sum()),"snapshot_sha256":snap["snapshot_sha256"],"first_forced_action_return":one[0][0]})
    if any(not dev_checks[k] for k in ("no_missing_input_action_path","masks_exact_K","snapshot_reconstruction","same_seed_replay_reproducible")):
        write_json(out/"dev_checks_failed.json",dev_checks);raise RuntimeError(f"development gate failed: {dev_checks}")
    if dqn_fingerprint(dev_model)!=dev_fp: raise RuntimeError("DQN checkpoint changed during dev gate")
    write_json(out/"dev_checks.json",dev_checks);del dev_model
    if args.development_only:
        write_json(out/"source_manifest.json",{str(p.relative_to(ROOT)):sha256_of_file(p) for p in source_paths(cfgpath)})
        finalize_protection(out)
        print(json.dumps({"run_id":run_id,"development_only":True,"dev_checks_passed":True,"scenarios":len(dev_checks["dev_scenarios"])},ensure_ascii=False,indent=2))
        return

    # Frozen formal evaluation.
    checkpoint_audits=[]; episode_rows=[]; step_rows=[]; diag_rows=[]
    case_record=None; total_cf_common_steps=0; paired_exogenous_steps_checked=0
    with gzip.open(out/"reference_snapshots.jsonl.gz","wt",encoding="utf-8") as snapshot_file:
      for repeat in range(10):
        model,ckmeta=load_checkpoint(repeat,base_cfg,registration); fp0=ckmeta["fingerprint"]
        policy=DQNGreedyPolicy(model); kwargs=condition_kwargs(base_cfg,"P_medium_noise")
        for episode in range(30):
          seed=int(100000000+100*repeat+episode)
          activity,planned_P,activity_rng_digest=make_activity_timeline(cls,kwargs,seed)
          masks=build_masks(activity,cfg,repeat,episode)
          if (masks["activity_proxy"]!=activity):raise RuntimeError("activity proxy/mask mismatch")
          ref_ep,ref_rows,snapshots=run_reference_episode(cls,kwargs,model,repeat,episode,seed)
          # C/P are exogenous in n_version=0: activity timeline must match the reference prefix.
          if [int(r["diag_true_C"]) for r in ref_rows]!=activity[:len(ref_rows)]:
            raise RuntimeError(f"activity proxy context drift at r{repeat} e{episode}")
          if any(abs(float(r["diag_P"])-planned_P[i])>1e-12 for i,r in enumerate(ref_rows)):
            raise RuntimeError("external P timeline drifted between wait activity plan and reference DQN")
          if any(r["rng0_state_after_step"]!=activity_rng_digest[i] for i,r in enumerate(ref_rows)):
            raise RuntimeError("reference environment RNG stream differs from exogenous timeline")
          ref_ep.update({"checkpoint_sha256":ckmeta["sha256"],"checkpoint_fingerprint":fp0,"planned_missing_rate":0.0})
          episode_rows.append(ref_ep);step_rows.extend(ref_rows)
          state_input_data=[]
          for snap in snapshots:
            t=snap["decision_index"];raw=np.asarray(snap["obs"],dtype=np.float32)
            inputs={g:mask_input(raw,bool(masks[g][t])) for g in ("A","B","C")}
            acts={g:int(model.predict(inputs[g],deterministic=True)[0]) for g in ("A","B","C")}
            state_input_data.append({"snapshot":snap,"inputs":inputs,"actions":acts})
            # Compact, replayable decision-before snapshot. Prefix actions reconstruct the state exactly.
            snapshot_file.write(json.dumps({"repeat":repeat,"episode":episode,**snap},ensure_ascii=False,separators=(",",":"))+"\n")
          # The mask schedules are fixed before closed-loop runs; models see only the masked 5-vector.
          for group in ("B","C"):
            ep,rows=run_masked_episode(cls,kwargs,model,repeat,episode,seed,group,masks)
            if [int(r["diag_true_C"]) for r in rows] != activity[:len(rows)]:
              raise RuntimeError(f"{group} exogenous C stream did not pair at r{repeat} e{episode}")
            if any(abs(float(r["diag_P"])-planned_P[i])>1e-12 for i,r in enumerate(rows)):
              raise RuntimeError(f"{group} exogenous P stream did not pair at r{repeat} e{episode}")
            if any(r["rng0_state_after_step"]!=activity_rng_digest[i] for i,r in enumerate(rows)):
              raise RuntimeError(f"{group} environment RNG stream did not pair at r{repeat} e{episode}")
            paired_exogenous_steps_checked += len(rows)
            ep.update({"checkpoint_sha256":ckmeta["sha256"],"checkpoint_fingerprint":fp0,
                "planned_activity_proxy_points":int(sum(activity)),"planned_missing_activity_proxy_share":float(sum(masks[group]&np.asarray(activity,dtype=bool))/masks["K"]),
                "max_missing_streak_planned":max(count_runs(masks[group].tolist()),default=0),"mean_missing_streak_planned":float(np.mean(count_runs(masks[group].tolist()))),
                "mask_seed":masks["seeds"]["B_random"] if group=="B" else masks["seeds"]["C_activity"],"mask_fallback_seed":masks["seeds"]["C_fallback"] if group=="C" else None})
            episode_rows.append(ep);step_rows.extend(rows)
          # Shared-state action comparison and snapshot-based 5-step counterfactuals.
          branch_envs=[make_env(cls,kwargs,0,"P",100.0,"counterfactual","P_medium_noise",f"branch_{a}",repeat) for a in range(4)]
          for entry in state_input_data:
            snap=entry["snapshot"];t=snap["decision_index"]
            bseed=masks["seeds"]["B_random"]; cseed=masks["seeds"]["C_activity"]
            replay_returns=np.zeros((20,4),dtype=np.float64); replay_lengths=np.zeros((20,4),dtype=int); rng_steps=0
            for replicate in range(20):
              replay_seed=int(140000000+100000*repeat+2000*episode+20*t+replicate)
              replay=restore_counterfactual(snap,model,branch_envs,replay_seed,5)
              replay_returns[replicate]=replay["returns"]; replay_lengths[replicate]=replay["lengths"];rng_steps+=replay["rng_paired_steps"]
            total_cf_common_steps+=rng_steps
            deltas={}; cf_summary={}
            for action in (1,2,3):
              paired=replay_returns[:,action]-replay_returns[:,0]
              # Bonferroni: familywise two-sided alpha=.05 over three send-vs-wait contrasts.
              ci=paired_ci(paired,confidence=1-0.05/3)
              deltas[action]=(ci["mean_checkpoint_paired_difference"],ci["ci_low"],ci["ci_high"])
              cf_summary[action]={"mean_send_minus_wait":ci["mean_checkpoint_paired_difference"],"ci_low":ci["ci_low"],"ci_high":ci["ci_high"],
                  "send_return_mean":float(replay_returns[:,action].mean()),"wait_return_mean":float(replay_returns[:,0].mean()),
                  "send_steps_mean":float(replay_lengths[:,action].mean()),"replay_differences":(paired.tolist() if action==1 else None)}
            labels={g:classify(entry["actions"][g],deltas) for g in ("A","B","C")}
            drow={"repeat":repeat,"episode":episode,"env_seed":seed,"decision_index":t,"snapshot_sha256":snap["snapshot_sha256"],
              "reference_prefix_actions":json.dumps(snap["prefix_actions"]),"activity_proxy_C":snap["C"],"P_original":snap["P"],
              "B_masked":bool(masks["B"][t]),"C_masked":bool(masks["C"][t]),"P_A":float(entry["inputs"]["A"][0]),"P_B":float(entry["inputs"]["B"][0]),"P_C":float(entry["inputs"]["C"][0]),
              "A_action":entry["actions"]["A"],"B_action":entry["actions"]["B"],"C_action":entry["actions"]["C"],
              "A_classification":labels["A"],"B_classification":labels["B"],"C_classification":labels["C"],"n_counterfactual_replays":20,
              "counterfactual_rng_seed_base":int(140000000+100000*repeat+2000*episode+20*t),"paired_future_rng_steps":rng_steps}
            for action in (1,2,3):
              drow[f"delta_action{action}_mean"]=deltas[action][0];drow[f"delta_action{action}_ci_low"]=deltas[action][1];drow[f"delta_action{action}_ci_high"]=deltas[action][2]
              drow[f"counterfactual_return_action{action}_mean"]=cf_summary[action]["send_return_mean"]
            drow["counterfactual_return_action0_wait_mean"]=float(replay_returns[:,0].mean())
            diag_rows.append(drow)
            if case_record is None and entry["actions"]["B"]!=entry["actions"]["C"] and any(labels[g] in ("over_early","missed","content_selection") for g in ("B","C")):
              # Fixed first case by repeat, episode, decision order.
              case_record={"selection_rule":"first B/C action disagreement in repeat/episode/decision order with a classifiable B or C decision",
                "repeat":repeat,"episode":episode,"env_seed":seed,"decision_index":t,"snapshot":snap,
                "inputs":{"A":entry["inputs"]["A"].tolist(),"B":entry["inputs"]["B"].tolist(),"C":entry["inputs"]["C"].tolist()},
                "actions":entry["actions"],"classifications":labels,"counterfactual":{
                    "action0_wait":{"return_mean":float(replay_returns[:,0].mean()),"returns_by_replay":replay_returns[:,0].tolist(),"steps_mean":float(replay_lengths[:,0].mean())},
                    **{f"action{a}":{"return_mean":float(replay_returns[:,a].mean()),"returns_by_replay":replay_returns[:,a].tolist(),"steps_mean":float(replay_lengths[:,a].mean()),
                        "delta_vs_wait_mean":deltas[a][0],"ci_low":deltas[a][1],"ci_high":deltas[a][2]} for a in (1,2,3)},
                    "familywise_confidence_per_contrast":1-0.05/3},
                "replay_seed_formula":"140000000 + 100000*repeat + 2000*episode + 20*decision_index + replicate",
                "replay_rng_seeds":[int(140000000+100000*repeat+2000*episode+20*t+j) for j in range(20)]}
          for e in branch_envs:e.close()
        if dqn_fingerprint(model)!=fp0: raise RuntimeError(f"checkpoint changed during evaluation r{repeat}")
        checkpoint_audits.append(ckmeta);del model

    # Final invariants and paired summaries.
    if len(episode_rows)!=900: raise RuntimeError(f"expected 900 group episodes, found {len(episode_rows)}")
    write_gzip_csv(out/"full_step_trajectories.csv.gz",step_rows)
    write_csv(out/"full_episode_metrics.csv",episode_rows)
    write_csv(out/"missingness_by_episode.csv",[x for x in episode_rows if x["group"] in ("B","C")])
    write_csv(out/"common_state_diagnostics.csv",diag_rows)
    write_json(out/"checkpoint_audit.json",{"checkpoints":checkpoint_audits,"all_frozen":all(x["fingerprint_unchanged"] for x in checkpoint_audits)})
    write_json(out/"counterfactual_replay_case.json",case_record if case_record else {"case_found":False,"selection_rule":cfg["formal"]["replay_case_selection"]})
    write_json(out/"pairing_audit.json",{"status":"verified by per-step C, P, and rng0 digests","reference_activity_timeline":"generated by wait-only path before policy actions; C/P matched reference path through each shared index",
      "closed_loop_exogenous_steps_checked_against_reference":paired_exogenous_steps_checked,
      "counterfactual_common_future_rng":"four branch environments reset to the same snapshot and same future RNG seed per replicate; checked all active branches at each shared future step",
      "counterfactual_rng_paired_steps_total":total_cf_common_steps,"counterfactual_replay_count_per_state":20,"diagnostic_state_count":len(diag_rows),
      "note":"A/B/C closed-loop H/D and episode termination may diverge; only exogenous context/P streams are paired by common step."})
    summary=make_summary(episode_rows,diag_rows)
    write_csv(out/"checkpoint_paired_summary.csv",summary["checkpoint_rows"])
    write_csv(out/"timing_by_checkpoint.csv",summary["timing_checkpoint_rows"])
    summary.update({"run_id":run_id,"dev_checks_passed":True,"n_counterfactual_replays_per_state":20,"counterfactual_ci_confidence_per_contrast":1-0.05/3,
        "historical_seed_count":len(old_seeds),"historical_seed_overlap_count":0,"total_runtime_seconds":time.perf_counter()-started})
    write_json(out/"summary.json",summary)
    plot_errors(out,summary)
    write_json(out/"source_manifest.json",{str(p.relative_to(ROOT)):sha256_of_file(p) for p in source_paths(cfgpath)})
    (out/"REPORT.md").write_text(render_report(run_id,summary,case_record,time.perf_counter()-started),encoding="utf-8")
    finalize_protection(out)
    print(json.dumps({"run_id":run_id,"formal_episodes":len(episode_rows),"reference_states":len(diag_rows),
        "main_C_minus_B":summary["full_episode_contrasts"]["C_minus_B"],"timing_C_minus_B":summary["timing_contrasts"]["C_minus_B"],
        "runtime_seconds":summary["total_runtime_seconds"],"case_found":bool(case_record)},ensure_ascii=False,indent=2))


def make_summary(episodes,diagnostics):
    by_ep={(int(x["repeat"]),int(x["episode"]),x["group"]):x for x in episodes}
    metric_names=["return_raw","n_messages","message_share_while_alive","steps","disengaged","observed_missing_rate","missing_on_activity_proxy_observed","max_missing_streak_observed"]
    checkpoint_rows=[]
    for r in range(10):
        rr=[x for x in episodes if int(x["repeat"])==r]
        row={"repeat":r,"episodes_per_group":30}
        for g in ("A","B","C"):
            group=[x for x in rr if x["group"]==g]
            for m in metric_names:row[f"{g}_{m}"]=float(np.mean([float(x[m]) for x in group]))
            row[f"{g}_activity_proxy_planned_missing_share"]=float(np.mean([float(x.get("planned_missing_activity_proxy_share",0.0)) for x in group]))
        for g in ("B","C"):
            for m in metric_names:
                row[f"{g}_minus_A_{m}"]=float(np.mean([float(by_ep[(r,e,g)][m])-float(by_ep[(r,e,"A")][m]) for e in range(30)]))
        for m in metric_names:
            row[f"C_minus_B_{m}"]=float(np.mean([float(by_ep[(r,e,"C")][m])-float(by_ep[(r,e,"B")][m]) for e in range(30)]))
        checkpoint_rows.append(row)
    # Timing categories paired at the same A-reference decision states.
    cats=("over_early","missed","content_selection","indeterminate")
    timing_rows=[]
    for r in range(10):
        group=[x for x in diagnostics if int(x["repeat"])==r]
        den=len(group); row={"repeat":r,"n_common_states":den}
        for g in ("A","B","C"):
            for cat in cats:
                row[f"{g}_{cat}_rate"]=sum(x[f"{g}_classification"]==cat for x in group)/max(den,1)
        for g in ("B","C"):
            row[f"{g}_action_flip_vs_A_rate"]=sum(x[f"{g}_action"]!=x["A_action"] for x in group)/max(den,1)
        row["C_action_flip_vs_B_rate"]=sum(x["C_action"]!=x["B_action"] for x in group)/max(den,1)
        for cat in cats: row[f"C_minus_B_{cat}_rate"]=row[f"C_{cat}_rate"]-row[f"B_{cat}_rate"]
        timing_rows.append(row)
    full_metrics={}
    for m in metric_names:
        full_metrics[m]={g:float(np.mean([x[f"{g}_{m}"] for x in checkpoint_rows])) for g in ("A","B","C")}
    full_contrasts={}
    for m in metric_names:
        full_contrasts[f"C_minus_B_{m}"]=paired_ci([x[f"C_minus_B_{m}"] for x in checkpoint_rows])
        full_contrasts[f"C_minus_A_{m}"]=paired_ci([x[f"C_minus_A_{m}"] for x in checkpoint_rows])
        full_contrasts[f"B_minus_A_{m}"]=paired_ci([x[f"B_minus_A_{m}"] for x in checkpoint_rows])
    timing_means={g:{} for g in ("A","B","C")};timing_contrasts={"C_minus_B":{}}
    for g in ("A","B","C"):
        for cat in cats:timing_means[g][cat]=float(np.mean([x[f"{g}_{cat}_rate"] for x in timing_rows]))
        timing_means[g]["action_flip_vs_A_rate"]=float(np.mean([x.get(f"{g}_action_flip_vs_A_rate",0) for x in timing_rows]))
    timing_means["B"]["action_flip_vs_A_rate"]=float(np.mean([x["B_action_flip_vs_A_rate"] for x in timing_rows]))
    timing_means["C"]["action_flip_vs_A_rate"]=float(np.mean([x["C_action_flip_vs_A_rate"] for x in timing_rows]))
    timing_means["C"]["action_flip_vs_B_rate"]=float(np.mean([x["C_action_flip_vs_B_rate"] for x in timing_rows]))
    for cat in cats:timing_contrasts["C_minus_B"][cat+"_rate"]=paired_ci([x[f"C_minus_B_{cat}_rate"] for x in timing_rows])
    timing_contrasts["C_minus_B"]["action_flip_rate"]=paired_ci([x["C_action_flip_vs_B_rate"] for x in timing_rows])
    return {"statistical_unit":"10 independent DQN checkpoints; episode differences averaged within checkpoint first",
        "checkpoint_rows":checkpoint_rows,"timing_checkpoint_rows":timing_rows,"group_means":full_metrics,
        "full_episode_contrasts":full_contrasts,"timing_group_rates":timing_means,"timing_contrasts":timing_contrasts,
        "timing_denominator_states_total":len(diagnostics),"timing_denominator_definition":"all decision states reached on A no-added-missing reference paths; same exact states for A/B/C",
        "categorization":{"over_early":"selected send and all three corrected send-minus-wait CI upper bounds < 0","missed":"selected wait and any corrected send-minus-wait CI lower bound > 0","content_selection":"selected message CI upper < 0 and a different message CI lower > 0","indeterminate":"all remaining states"}}


def plot_errors(out,summary):
    import matplotlib.pyplot as plt
    rows=summary["timing_checkpoint_rows"]; groups=("B","C"); categories=("over_early","missed")
    means=[]; lows=[]; highs=[]
    for g in groups:
      for cat in categories:
        vals=np.asarray([r[f"{g}_{cat}_rate"] for r in rows],float); c=paired_ci(vals)
        means.append(float(vals.mean()));lows.append(float(vals.mean()-c["ci_low"]));highs.append(float(c["ci_high"]-vals.mean()))
    fig,ax=plt.subplots(figsize=(8,4.8));x=np.arange(2);w=.34
    for i,cat in enumerate(categories):
        ids=[i,2+i]
        ax.bar(x+(i-.5)*w,[means[j] for j in ids],w,label={"over_early":"过早提醒","missed":"错过提醒"}[cat],
               yerr=np.array([[lows[j] for j in ids],[highs[j] for j in ids]]),capsize=4)
    ax.set_xticks(x,["随机缺失 B","活动代理集中缺失 C"]);ax.set_ylabel("共同参考状态中的比例")
    ax.set_title("五步反事实判定：活动代理为 C=1");ax.legend();ax.set_ylim(bottom=0)
    ax.grid(axis="y",alpha=.25);fig.tight_layout();fig.savefig(out/"timing_error_comparison.png",dpi=180);plt.close(fig)


def source_paths(config_path):
    return [config_path,TASK/"docs/MISSINGNESS_TIMING_SPEC.md",HERE,S3A_CONFIG,PART2/"docs/S3A_SPEC.md",
        PART2/"src/s3_stepcount/adapter.py",PART2/"src/s3_stepcount/views.py",PART2/"src/s3_stepcount/evaluation.py",
        PART2/"src/s2_stepcount/policies.py",PART2/"upstream/StepCountJITAI/StepCountJITAI/envs.py",
        PART2/"s3a_dqn_hs_compare/configs/comparison.json",S3A_RUN/"registration.json",FIXED_RUN/"REPORT.md"]


def render_report(run_id,summary,case_record,elapsed):
    main=summary["full_episode_contrasts"]["C_minus_B_return_raw"]
    msg=summary["full_episode_contrasts"]["C_minus_B_n_messages"]
    steps=summary["full_episode_contrasts"]["C_minus_B_steps"]
    timing=summary["timing_contrasts"]["C_minus_B"]
    a=summary["group_means"]
    lines=[f"# S3A P 缺失时机实验报告（{run_id}）","",
      "本实验复用原 S3A `P_medium_noise` 环境和十个冻结四动作 DQN checkpoint，只遮蔽策略输入的 P。它不是网站邀请、压力评估或真实活动数据研究。","",
      "## 方法核对与分组","",
      "模拟器没有独立活动量，故事前使用 **activity-proxy context：C=1** 作为掩码代理；不是可测身体活动。上下文 C/P 是每步外生输入，DQN 仅收到 `[P,H,D,tau,P*H]`。动作编号是 0等待、1通用、2情境0定制、3情境1定制。P 缺失填0.5并重算 P×H，模型与转移不变。","",
      "每条场景 T=51，B/C 都精确计划 K=10（19.61%）；B 均匀无放回随机，C 优先选择较长连续 C=1 段，不足则按冻结配置的随机补足。A 无新增缺失。随机掩码 RNG 与环境 RNG 分离。开发检查使用三个独立 seed；正式每 checkpoint 30 场景、十个 checkpoint 共 300 场景。","",
      "## 完整闭环结果","",
      "| 组 | 累计原始模拟步数奖励/轮 | 消息/轮 | 回合长度 | 提前退出率 | 观察到的缺失率 | 缺失落在 C=1 占比 |","|---|---:|---:|---:|---:|---:|---:|"]
    for g,label in (("A","无新增缺失 A"),("B","随机缺失 B"),("C","活动代理集中缺失 C")):
        items=[x for x in summary["checkpoint_rows"]]
        lines.append(f"| {label} | {np.mean([x[f'{g}_return_raw'] for x in items]):.1f} | {np.mean([x[f'{g}_n_messages'] for x in items]):.2f} | {np.mean([x[f'{g}_steps'] for x in items]):.2f} | {np.mean([x[f'{g}_disengaged'] for x in items])*100:.1f}% | {np.mean([x[f'{g}_observed_missing_rate'] for x in items])*100:.1f}% | {np.mean([x[f'{g}_missing_on_activity_proxy_observed'] for x in items])*100:.1f}% |")
    lines += ["",f"主比较 C−B：累计奖励差 {main['mean_checkpoint_paired_difference']:.2f}，95% 区间 [{main['ci_low']:.2f}, {main['ci_high']:.2f}]；消息数差 {msg['mean_checkpoint_paired_difference']:.2f}，95% 区间 [{msg['ci_low']:.2f}, {msg['ci_high']:.2f}]；回合长度差 {steps['mean_checkpoint_paired_difference']:.2f}，区间 [{steps['ci_low']:.2f}, {steps['ci_high']:.2f}]。统计单位为十个独立训练 checkpoint，各自先对 30 个配对场景求均值。","",
      "## 同状态时机诊断","",
      f"在 A 无缺失参考轨迹的 {summary['timing_denominator_states_total']} 个决策状态上，对 A/B/C 使用完全相同的状态和五维输入适配。四个强制首步动作从相同状态快照出发；之后原始 DQN 接管最多五步。每状态 20 组共享未来随机流回放；三条发送−等待区间做 Bonferroni 校正（每条双侧 98.333%）。同一状态按置信区间分类，不用 DQN Q 值或单次奖励作真值。","",
      "| 组 | 过早提醒 | 错过提醒 | 内容选择问题 | 无法判定 | 相对 A 动作翻转 |","|---|---:|---:|---:|---:|---:|"]
    for g,label in (("A","A"),("B","B随机"),("C","C活动代理")):
        rates=summary["timing_group_rates"][g]
        lines.append(f"| {label} | {rates['over_early']*100:.2f}% | {rates['missed']*100:.2f}% | {rates['content_selection']*100:.2f}% | {rates['indeterminate']*100:.2f}% | {rates['action_flip_vs_A_rate']*100:.2f}% |")
    lines += ["",f"时机错误率主比较 C−B：过早差 {timing['over_early_rate']['mean_checkpoint_paired_difference']*100:.2f} 个百分点，95% 区间 [{timing['over_early_rate']['ci_low']*100:.2f}, {timing['over_early_rate']['ci_high']*100:.2f}]；错过差 {timing['missed_rate']['mean_checkpoint_paired_difference']*100:.2f} 个百分点，区间 [{timing['missed_rate']['ci_low']*100:.2f}, {timing['missed_rate']['ci_high']*100:.2f}]。两类均以同一 A 参考状态为分母。翻转率单独列报，不等同于错误率。","",
      "## 缺失结构与随机性","",
      "详见 `missingness_by_episode.csv` 和逐步轨迹。计划缺失率固定为 10/51；提前退出会使观察到的缺失率与计划率不同。B/C 的活动代理重叠、计划与观测连续缺失段长分别记录。环境 seed 在三组内共享；实测每个共同决策前缀的 C、P 与环境 RNG 状态一致。策略动作仍会改变 H/D、奖励和终止步。掩码由独立 seed 流生成，不推进环境随机流。","",
      "## 可复现与限制","",
      f"开发门槛通过：无新增缺失与原确定性推理动作逐状态一致；快照前缀可重建；同快照/同未来 seed 重放可复现；B/C 每场景精确 10 个计划点。冻结模型评估耗时 {elapsed:.1f} 秒，未训练或更改 checkpoint。","",
      "来源、哈希、逐 episode/逐步 CSV、共同状态诊断、配对审计、快照和案例均在本 run 目录。结论限于 C=1 活动代理、20% 固定计划缺失、P=0.5 填补与五步模拟奖励标准；不说明真实活动情境或真实提醒的最优时机。","",
      f"可重放案例：{'已选择，见 counterfactual_replay_case.json。' if case_record else '未找到满足预登记规则的 B/C 动作分歧且可判定状态；不补造案例。'}"]
    return "\n".join(lines)+"\n"


if __name__=="__main__":main()
