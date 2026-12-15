#!/usr/bin/env python3
"""Five-pair S3A pilot: continuous P versus binary label only."""
from __future__ import annotations

import argparse, csv, gzip, hashlib, json, math, os, platform, subprocess, sys, time
from pathlib import Path

import numpy as np
from scipy.stats import t

HERE = Path(__file__).resolve()
TASK = HERE.parents[1]
PART2 = TASK.parent
ROOT = PART2.parent
sys.path.insert(0, str(PART2 / "src"))
sys.path.insert(0, str(PART2 / "s3a_dqn_hs_compare" / "src"))
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

from gymnasium import ObservationWrapper, spaces
from s1_stepcount.upstream import import_env_class, sha256_of_file, verify_upstream
from s2_stepcount.policies import dqn_fingerprint
from s2_stepcount.runner import build_dqn
from s3_stepcount.evaluation import score_episodes
from s3_stepcount.views import condition_kwargs, make_env

CFG_PATH = TASK / "configs" / "continuous_p_pilot_draft.json"
BASE_PATH = PART2 / "configs" / "s3a.json"
RUN_ID = "20261212T1905_continuous_p_pilot_retry2"


def readj(p): return json.loads(Path(p).read_text(encoding="utf-8"))
def writej(p, x): Path(p).write_text(json.dumps(x, ensure_ascii=False, indent=2, default=lambda z: z.item() if isinstance(z, np.generic) else z.tolist() if isinstance(z, np.ndarray) else str(z)) + "\n", encoding="utf-8")

def write_rows(path, rows):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    if not rows: path.write_text("", encoding="utf-8"); return
    op = gzip.open if path.suffix == ".gz" else open
    with op(path, "wt", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)), extrasaction="ignore")
        w.writeheader(); w.writerows(rows)

class LabelProbabilityView(ObservationWrapper):
    """Map original [P,H,D,tau,P*H] to [P_slot,L,H,D,tau]."""
    def __init__(self, env, group):
        super().__init__(env)
        if group not in ("A_binary_label", "B_continuous_P"): raise ValueError(group)
        self.group = group
        self.observation_space = spaces.Box(0.0, 1.0, shape=(5,), dtype=np.float32)

    def observation(self, obs):
        p, h, d, tau, _ph = map(float, obs)
        l = float(p > 0.5)
        p_slot = 0.5 if self.group == "A_binary_label" else p
        return np.asarray([p_slot, l, h, d, tau], dtype=np.float32)

def seed_manifest(cfg):
    p = cfg["active_seed_block"]
    seeds = [{"seed":p["train_environment_base"]+r,"purpose":"train_environment","repeat":r} for r in range(5)]
    seeds += [{"seed":p["dqn_base"]+r,"purpose":"dqn_initialization_exploration","repeat":r} for r in range(5)]
    for r in range(5):
        seeds += [{"seed":p["evaluation_base"]+p["evaluation_per_repeat"]*r+e,"purpose":"paired_evaluation_environment","repeat":r,"episode":e} for e in range(30)]
    seeds.append({"seed":int(p["smoke_seed"]),"purpose":"smoke_environment"})
    return seeds

def collect_historical_seeds():
    found, sources = set(), []
    roots = [PART2, ROOT / "website_reminder_rl" / "outputs"]
    for root in roots:
        for p in root.rglob("*"):
            if not p.is_file(): continue
            if TASK in p.parents and "outputs" not in p.parts: continue
            try:
                if p.suffix.lower() == ".csv":
                    with p.open(newline="", encoding="utf-8") as f:
                        rd=csv.DictReader(f)
                        fs=[x for x in (rd.fieldnames or []) if "seed" in x.lower()]
                        vals={int(row[x]) for row in rd for x in fs if row.get(x) not in (None, "")}
                elif p.suffix.lower() == ".json":
                    obj=json.loads(p.read_text(encoding="utf-8")); vals=set()
                    def walk(x, seed_key=False):
                        if isinstance(x,dict):
                            for k,v in x.items(): walk(v, seed_key or "seed" in str(k).lower())
                        elif isinstance(x,list):
                            for v in x: walk(v,seed_key)
                        elif seed_key:
                            try: vals.add(int(x))
                            except (TypeError,ValueError): pass
                    walk(obj)
                else: continue
            except (OSError,ValueError,json.JSONDecodeError,UnicodeDecodeError): continue
            if vals: found |= vals; sources.append(str(p.relative_to(ROOT)))
    return found, sorted(set(sources))

def make_wrapped(cls, kwargs, group, phase, repeat, diagnostics="on"):
    raw = make_env(cls, kwargs, 0, "P", 100.0, phase, "P_medium_noise", group, repeat, diagnostics)
    return LabelProbabilityView(raw, group), raw

def smoke_check(cls, kwargs, cfg, out):
    seed=int(cfg["smoke_seed"])
    ea, la=make_wrapped(cls,kwargs,"A_binary_label","smoke",-1)
    eb, lb=make_wrapped(cls,kwargs,"B_continuous_P","smoke",-1)
    oa,_=ea.reset(seed=seed); ob,_=eb.reset(seed=seed)
    raw=np.asarray(la._obs,dtype=np.float32)
    expected=np.asarray(cfg["observation"]["reset_expected_example"],dtype=np.float32)
    checks=[]
    raw_expected=np.asarray([0.5,0.1,0.1,1.0,0.05],dtype=np.float32)
    checks.append({"name":"actual_reset_matches_registered_initial_values","passed":bool(np.allclose(raw,raw_expected,rtol=0,atol=1e-7)),"raw_reset_observation":raw.tolist(),"expected_raw_reset_observation":raw_expected.tolist()})
    checks.append({"name":"group_reset_examples_match","passed":bool(np.allclose(oa,expected,rtol=0,atol=1e-7) and np.allclose(ob,expected,rtol=0,atol=1e-7)),"A":oa.tolist(),"B":ob.tolist(),"expected_policy_observation":expected.tolist()})
    pvals=[0.1,0.25,0.499,0.5,0.501,0.75,0.9]
    side=[]
    for p in pvals:
        z=np.asarray([p,0.1,0.1,0.5,p*0.1],dtype=np.float32)
        aa=ea.observation(z); bb=eb.observation(z)
        side.append({"P":p,"L":float(p>0.5),"A":aa.tolist(),"B":bb.tolist()})
    a_invariant=all(np.array_equal(np.asarray(x["A"]),np.asarray(side[0]["A"])) for x in side if (x["P"]>0.5)==(side[0]["P"]>0.5))
    b_tracks=all(abs(x["B"][0]-x["P"])<1e-7 for x in side)
    checks.append({"name":"strict_half_boundary_and_within_side_information","passed":bool(side[3]["L"]==0 and side[4]["L"]==1 and a_invariant and b_tracks),"constructed_inputs":side,"A_constant_within_same_label_side":a_invariant,"B_slot_tracks_P":b_tracks})
    # Isolated base environments receive exactly the same actions; only outer observations differ.
    seq=[0,1,2,3]*13
    ea.reset(seed=seed); eb.reset(seed=seed)
    for action in seq:
        _,_,ta,tra,_=ea.step(action); _,_,tb,trb,_=eb.step(action)
        if ta or tra or tb or trb: break
    fields=("obs_u","obs_H","obs_D","obs_tau","obs_uH","diag_true_C","diag_P","action","reward_raw","reward_learning","next_u","next_H","next_D","next_tau","next_uH","diag_next_true_C","terminated","truncated","termination_reasons")
    raw_equal=len(la.rows)==len(lb.rows) and all(all(x.get(k)==y.get(k) for k in fields) for x,y in zip(la.rows,lb.rows))
    checks.append({"name":"wrapper_preserves_same_state_action_transitions","passed":raw_equal,"rows":len(la.rows),"compared_fields":list(fields)})
    # Observation is deliberately only five numbers; C/diagnostics cannot be represented in it.
    checks.append({"name":"policy_observation_shape_and_dtype","passed":oa.shape==(5,) and ob.shape==(5,) and oa.dtype==np.float32 and ob.dtype==np.float32,"A_shape":list(oa.shape),"B_shape":list(ob.shape),"dtype":str(oa.dtype)})
    writej(out/"smoke_checks.json",{"status":"passed" if all(x["passed"] for x in checks) else "failed","seed":seed,"checks":checks})
    write_rows(out/"smoke_boundary_examples.csv",side)
    ea.close(); eb.close()
    if not all(x["passed"] for x in checks): raise RuntimeError("smoke check failed; formal pilot not started")
    return checks

def episode_eval(model, env, raw, seed, group, repeat, episode):
    obs,_=env.reset(seed=int(seed)); start=len(raw.rows); done=False; info={}; steps=0
    while not done:
        action,_=model.predict(obs,deterministic=True)
        obs,_,term,trunc,info=env.step(int(np.asarray(action).reshape(-1)[0]))
        if trunc: raise RuntimeError("unexpected truncation")
        steps+=1; done=bool(term)
    rows=raw.rows[start:]
    if len(rows)!=steps: raise RuntimeError("episode logger and transitions disagree")
    score=score_episodes(rows)[0]
    tailored=int(score["n_tailored"]); correct=int(score["n_tailored_correct"])
    return {"group":group,"repeat":repeat,"episode":episode,"env_seed":seed,"return_raw":float(score["return_raw"]),"steps":steps,
      "n_messages":int(score["n_messages"]),"messages_per_100_alive_steps":100*int(score["n_messages"])/steps,"n_tailored":tailored,"n_tailored_correct":correct,"tailored_match_rate":correct/tailored if tailored else "N/A",
      "disengaged":bool("disengagement" in info["termination_reasons"]),"strict_early_exit":bool("disengagement" in info["termination_reasons"] and steps<51),"termination_reasons":"+".join(info["termination_reasons"])}, rows

def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--run-id",default=RUN_ID); args=ap.parse_args()
    out=TASK/"outputs"/args.run_id
    if out.exists(): raise FileExistsError(f"refusing existing run directory: {out}")
    out.mkdir(parents=True,exist_ok=False)
    cfg=readj(CFG_PATH); base=readj(BASE_PATH)
    # Freeze user-confirmed boundary semantics and registered example.
    cfg["observation"]["L_formula"]="float(P > 0.5)"
    cfg["observation"]["reset_expected_example"]=[0.5,0.0,0.1,0.1,1.0]
    cfg["status"]="frozen_and_running"
    active=cfg["active_seed_block"]
    cfg["smoke_seed"]=int(active["smoke_seed"])
    cfg["seed_plan_proposal"]["retry_block_reason"]="The previous implementation attempt consumed the original first training seed before an evaluation logging-key error; use a fresh independent block for the complete pilot."
    cfg["seed_plan_proposal"]["active_block"]=active
    seed_rows=seed_manifest(cfg); seed_values=[int(x["seed"]) for x in seed_rows]
    hist,sources=collect_historical_seeds()
    collisions=sorted(set(seed_values)&hist)
    if len(set(seed_values))!=len(seed_values) or collisions: raise RuntimeError(f"seed audit failed: duplicates/overlap {collisions[:20]}")
    writej(out/"frozen_config.json",cfg); write_rows(out/"seed_manifest.csv",seed_rows)
    writej(out/"seed_audit.json",{"count":len(seed_values),"unique_count":len(set(seed_values)),"historical_unique_values_scanned":len(hist),"historical_sources":sources,"overlap":collisions,"smoke_seed":cfg["smoke_seed"],"passed":True})
    # Source/dependency snapshot and pre-run protection, before any experiment execution.
    verify=verify_upstream(base["upstream"])
    if not (verify.get("commit_matches") and verify.get("worktree_clean") and verify.get("sha256_matches")): raise RuntimeError(f"upstream verification failed: {verify}")
    cls=import_env_class(base["upstream"]); kwargs=condition_kwargs(base,"P_medium_noise")
    protected=[BASE_PATH, PART2/"docs/S3A_SPEC.md", PART2/"src/s3_stepcount/adapter.py",PART2/"src/s3_stepcount/views.py",PART2/"src/s2_stepcount/runner.py",PART2/"s3a_dqn_hs_compare/configs/comparison.json",PART2/"s3a_dqn_hs_compare/scripts/run_comparison.py"]
    protected += sorted((PART2/"s3a_dqn_hs_compare/outputs/20261204T1830_s3a_dqn_vs_heartsteps/formal/checkpoints").glob("dqn_r*.zip"))
    protected += [PART2/"s3a_dqn_fixed_rules/outputs/20261206T130300_fixed_rules_retry2/REPORT.md"]
    status=subprocess.run(["git","status","--short"],cwd=ROOT,capture_output=True,text=True,check=True).stdout
    staged=subprocess.run(["git","diff","--cached","--binary"],cwd=ROOT,capture_output=True,check=True).stdout
    writej(out/"protection_before.json",{"git_status_short":status,"git_index_sha256":sha256_of_file(ROOT/".git/index"),"staged_patch_sha256":hashlib.sha256(staged).hexdigest(),"protected_sha256":{str(p.relative_to(ROOT)):sha256_of_file(p) for p in protected if p.is_file()},"upstream_verification":verify})
    writej(out/"source_versions.json",{"python":platform.python_version(),"numpy":np.__version__,"config_sha256":sha256_of_file(CFG_PATH),"frozen_config_sha256":sha256_of_file(out/"frozen_config.json"),"script_sha256":sha256_of_file(HERE),"baseline_config_sha256":sha256_of_file(BASE_PATH),"dqn_config":cfg["training"]["dqn"]})
    smoke=smoke_check(cls,kwargs,cfg,out)
    writej(out/"smoke_complete.json",{"passed":True,"checks":len(smoke),"formal_training_started_after_smoke":True})
    from stable_baselines3 import DQN
    train_stats=[]; eval_eps=[]; eval_steps=[]; started=time.perf_counter()
    dcfg=cfg["training"]["dqn"]
    for r in range(5):
        for group in ("A_binary_label","B_continuous_P"):
            env,raw=make_wrapped(cls,kwargs,group,"train",r)
            model=build_dqn(env,{"dqn":dcfg},active["dqn_base"]+r)
            initial=dqn_fingerprint(model)
            model.get_env().seed(active["train_environment_base"]+r)
            t0=time.perf_counter(); model.learn(total_timesteps=10000,log_interval=None); elapsed=time.perf_counter()-t0
            if model.num_timesteps!=10000 or len(raw.rows)!=10000: raise RuntimeError("training interaction count mismatch")
            ck=out/"checkpoints"/f"{group}_r{r}.zip"; ck.parent.mkdir(exist_ok=True); model.save(ck)
            train_stats.append({"group":group,"repeat":r,"env_seed":active["train_environment_base"]+r,"dqn_seed":active["dqn_base"]+r,"env_steps":int(model.num_timesteps),"updates":int(model._n_updates),"seconds":elapsed,"changed":dqn_fingerprint(model)!=initial,"final_exploration_rate":float(model.exploration_rate),"checkpoint":str(ck.relative_to(out))})
            write_rows(out/"training_logs"/f"{group}_r{r}.csv.gz",raw.rows)
            env.close()
            frozen=DQN.load(ck,device="cpu")
            eval_env,eval_raw=make_wrapped(cls,kwargs,group,"eval",r)
            before=dqn_fingerprint(frozen)
            for e in range(30):
                seed=active["evaluation_base"]+active["evaluation_per_repeat"]*r+e
                ep,rows=episode_eval(frozen,eval_env,eval_raw,seed,group,r,e)
                eval_eps.append(ep)
                for row in rows:
                    row["group"]=group; row["repeat"]=r; row["eval_episode"]=e
                # Reconstruct adapted observations from logged raw columns without exposing C.
                for row in rows:
                    p=float(row["obs_u"]); h=float(row["obs_H"]); d=float(row["obs_D"]); tau=float(row["obs_tau"])
                    slot=0.5 if group=="A_binary_label" else p
                    row.update(obs_P_slot=slot,obs_L=float(p>0.5),obs_H=h,obs_D=d,obs_tau=tau)
                    pn=float(row["next_u"]); row.update(next_P_slot=0.5 if group=="A_binary_label" else pn,next_L=float(pn>0.5),next_H=float(row["next_H"]),next_D=float(row["next_D"]),next_tau=float(row["next_tau"]))
                    row["policy_obs"]=json.dumps([row["obs_P_slot"],row["obs_L"],row["obs_H"],row["obs_D"],row["obs_tau"]])
                eval_steps.extend(rows)
            if before!=dqn_fingerprint(frozen): raise RuntimeError("evaluation checkpoint changed")
            eval_env.close()
    train_elapsed=time.perf_counter()-started
    write_rows(out/"training_summary.csv",train_stats); write_rows(out/"eval_episodes.csv",eval_eps); write_rows(out/"eval_steps.csv.gz",eval_steps)
    repeat_rows=[]; pair_diffs=[]
    for r in range(5):
        a=[x for x in eval_eps if x["repeat"]==r and x["group"]=="A_binary_label"]
        b=[x for x in eval_eps if x["repeat"]==r and x["group"]=="B_continuous_P"]
        a.sort(key=lambda x:x["episode"]); b.sort(key=lambda x:x["episode"])
        if [x["env_seed"] for x in a]!=[x["env_seed"] for x in b]: raise RuntimeError("eval seed pairing mismatch")
        diff=float(np.mean([x["return_raw"] for x in b])-np.mean([x["return_raw"] for x in a])); pair_diffs.append(diff)
        repeat_rows.append({"repeat":r,"A_mean_return_raw":float(np.mean([x["return_raw"] for x in a])),"B_mean_return_raw":float(np.mean([x["return_raw"] for x in b])),"B_minus_A":diff,
          "A_mean_messages":float(np.mean([x["n_messages"] for x in a])),"B_mean_messages":float(np.mean([x["n_messages"] for x in b])),
          "A_messages_per_100_alive_steps":float(np.mean([x["messages_per_100_alive_steps"] for x in a])),"B_messages_per_100_alive_steps":float(np.mean([x["messages_per_100_alive_steps"] for x in b])),
          "A_mean_steps":float(np.mean([x["steps"] for x in a])),"B_mean_steps":float(np.mean([x["steps"] for x in b])),
          "A_strict_early_exit_rate":float(np.mean([x["strict_early_exit"] for x in a])),"B_strict_early_exit_rate":float(np.mean([x["strict_early_exit"] for x in b])),
          "A_tailored_match_rate":(sum(x["n_tailored_correct"] for x in a)/sum(x["n_tailored"] for x in a)) if sum(x["n_tailored"] for x in a) else "N/A",
          "B_tailored_match_rate":(sum(x["n_tailored_correct"] for x in b)/sum(x["n_tailored"] for x in b)) if sum(x["n_tailored"] for x in b) else "N/A"})
    dif=np.asarray(pair_diffs); mean=float(dif.mean()); half=float(t.ppf(.975,4)*dif.std(ddof=1)/math.sqrt(5))
    write_rows(out/"paired_by_training_repeat.csv",repeat_rows)
    summary={"primary":"B_minus_A_raw_episode_return","n_independent_training_pairs":5,"mean_B_minus_A":mean,"sd_between_pair_means":float(dif.std(ddof=1)),"ci95_low":mean-half,"ci95_high":mean+half,"df":4,"per_pair_differences":pair_diffs,"interpretation":"95% paired t interval over independent training pairs; episodes are averaged within pair"}
    writej(out/"primary_summary.json",summary); writej(out/"training_runtime.json",{"total_seconds":train_elapsed,"per_model":train_stats})
    cfg["status"]="completed"
    writej(out/"frozen_config.json",cfg)
    versions=readj(out/"source_versions.json")
    versions["config_sha256"]=sha256_of_file(CFG_PATH)
    versions["frozen_config_sha256"]=sha256_of_file(out/"frozen_config.json")
    versions["script_sha256"]=sha256_of_file(HERE)
    writej(out/"source_versions.json",versions)
    # Post-run integrity audit.
    before=readj(out/"protection_before.json"); changed=[]
    for rel,want in before["protected_sha256"].items():
        if sha256_of_file(ROOT/rel)!=want: changed.append(rel)
    status_after=subprocess.run(["git","status","--short"],cwd=ROOT,capture_output=True,text=True,check=True).stdout
    staged_after=subprocess.run(["git","diff","--cached","--binary"],cwd=ROOT,capture_output=True,check=True).stdout
    after={"protected_changed":changed,"git_index_unchanged":sha256_of_file(ROOT/".git/index")==before["git_index_sha256"],"staged_patch_unchanged":hashlib.sha256(staged_after).hexdigest()==before["staged_patch_sha256"],"git_status_after":status_after}
    writej(out/"protection_after.json",after)
    report=(f"# 四动作 S3A 连续 P pilot 结果\n\n主要结果：B−A 平均差 **{mean:.3f}** 原始模拟步数/回合，95% 配对 t 区间 [{mean-half:.3f}, {mean+half:.3f}]（5 个独立训练对，df=4）。\n\n"
      "A 组只获得二值标签 L；B 组获得连续 P 与同一 L。两组都是五维输入，均从头训练。模拟回报是 StepCountJITAI 的步数单位，不是网站两动作任务的奖励。\n\n"
      "|训练对|A均值|B均值|B−A|A消息/回合|B消息/回合|\n|---:|---:|---:|---:|---:|---:|\n"+
      "\n".join(f"|{x['repeat']}|{x['A_mean_return_raw']:.3f}|{x['B_mean_return_raw']:.3f}|{x['B_minus_A']:.3f}|{x['A_mean_messages']:.2f}|{x['B_mean_messages']:.2f}|" for x in repeat_rows)+
      "\n\nsmoke检查在训练前通过。具体配置、种子、checkpoint、逐步/逐回合数据与保护审计见本目录。结果仅限当前 P_medium_noise 合成任务。\n")
    (out/"REPORT.md").write_text(report,encoding="utf-8")
    print(json.dumps({"run_dir":str(out),"summary":summary,"protection_after":after},ensure_ascii=False))

if __name__=="__main__": main()
