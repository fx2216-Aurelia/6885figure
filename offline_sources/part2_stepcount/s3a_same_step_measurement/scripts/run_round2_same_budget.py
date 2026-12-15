#!/usr/bin/env python3
"""U-vs-V same-budget snapshot selection replay using frozen S3A B checkpoints."""
from __future__ import annotations

import argparse, csv, gzip, hashlib, json, math, os, platform, subprocess, sys, time
from pathlib import Path
import numpy as np
import torch
from scipy import stats

HERE=Path(__file__).resolve(); TASK=HERE.parents[1]; PART2=TASK.parent; ROOT=PART2.parent
os.environ.setdefault("OMP_NUM_THREADS","1"); os.environ.setdefault("MKL_NUM_THREADS","1"); os.environ.setdefault("OPENBLAS_NUM_THREADS","1")
sys.path[:0]=[str(PART2/"s3a_wait_for_reading"/"scripts"),str(TASK/"scripts"),str(PART2/"s3a_missingness_timing"/"scripts"),str(PART2/"src"),str(PART2/"s3a_dqn_hs_compare"/"src")]
import run_wait_for_reading_pilot as prior
import run_round1_same_step as r1
from s1_stepcount.upstream import import_env_class,sha256_of_file,verify_upstream
from s2_stepcount.policies import dqn_fingerprint
from s3_stepcount.views import condition_kwargs

BASE=prior.base; S3A_CFG=PART2/"configs/s3a.json"
CONFIG=TASK/"configs/round2_same_budget_selection_replay_frozen.json"
DESIGN=TASK/"outputs/20261212T2008_same_budget_selection_design"
NREP=5; NEP=30; NFUT=20; NDRAW=32; EPS=1e-6; SIGMA=.4; K=5

def readj(p): return json.loads(Path(p).read_text(encoding="utf-8"))
def writej(p,x):
    p=Path(p); p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(json.dumps(x,ensure_ascii=False,indent=2,default=json_default)+"\n",encoding="utf-8")
def json_default(x):
    if isinstance(x,np.integer): return int(x)
    if isinstance(x,np.floating): return float(x)
    if isinstance(x,np.bool_): return bool(x)
    if isinstance(x,np.ndarray): return x.tolist()
    raise TypeError(type(x).__name__)
def writecsv(p,rows):
    p=Path(p); p.parent.mkdir(parents=True,exist_ok=True)
    if not rows: p.write_text("",encoding="utf-8"); return
    with p.open("w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for row in rows for k in row)),extrasaction="ignore"); w.writeheader(); w.writerows(rows)
def sha_bytes(b): return hashlib.sha256(b).hexdigest()
def target_for(e): return 10 if e<10 else (25 if e<20 else 40)
def cid_for(r,e): return 30*int(r)+int(e)
def ref_seed(r,e): return 1610000000+30*int(r)+int(e)
def hypo_seed(r,e): return 1620000000+30*int(r)+int(e)
def future_seed(r,e,f): return 1630000000+600*int(r)+20*int(e)+int(f)
def actual_seed(r,e,f): return 1640000000+600*int(r)+20*int(e)+int(f)
def stable_key(r,e,t,checkpoint_sha): return hashlib.sha256(f"r2|{r}|{e}|{t}|{checkpoint_sha}".encode()).hexdigest()
def ci(values):
    x=np.asarray(values,dtype=np.float64); n=len(x)
    if not n: return {"n":0,"mean":None,"ci95_low":None,"ci95_high":None,"df":0}
    m=float(x.mean())
    if n<2: return {"n":n,"mean":m,"ci95_low":None,"ci95_high":None,"df":n-1}
    h=float(stats.t.ppf(.975,n-1)*x.std(ddof=1)/math.sqrt(n))
    return {"n":n,"mean":m,"sd":float(x.std(ddof=1)),"ci95_low":m-h,"ci95_high":m+h,"df":n-1}

def torch_q(model,obs):
    x=np.asarray(obs,dtype=np.float32)
    if x.shape!=(5,) or not np.isfinite(x).all(): raise RuntimeError(f"invalid B observation {x}")
    tensor,_=model.policy.obs_to_tensor(x)
    with torch.no_grad(): q=model.q_net(tensor).detach().cpu().numpy().reshape(-1)
    if q.shape!=(4,) or not np.isfinite(q).all(): raise RuntimeError(f"invalid Q vector {q}")
    return q.astype(np.float64)

def expected_q_gain(model,obs,seed):
    """V score depends only on visible P and an isolated hypothetical random stream."""
    obs=np.asarray(obs,dtype=np.float32); p=float(obs[0]); q0=torch_q(model,obs); a0=int(np.argmax(q0))
    predict_action=int(np.asarray(model.predict(obs,deterministic=True)[0]).reshape(-1)[0])
    if predict_action!=a0: raise RuntimeError(f"Q argmax/predict disagreement {a0}!={predict_action}")
    rng=np.random.default_rng(int(seed)); gains=[]; prior_clips=post_clips=0
    for _ in range(NDRAW):
        c_sim=int(rng.random()<p); y_sim=float(c_sim+rng.normal(0,SIGMA))
        pp,info=r1.update_probability(p,y_sim,EPS)
        prior_clips+=int(info["P_prior_clip"]); post_clips+=int(info["P_prime_clip"])
        op=np.asarray([float(pp),float(float(pp)>.5),float(obs[2]),float(obs[3]),float(obs[4])],dtype=np.float32)
        qp=torch_q(model,op); gains.append(float(np.max(qp)-qp[a0]))
    return float(np.mean(gains)),a0,q0.tolist(),{"hypothetical_draws":NDRAW,"prior_clips":prior_clips,"posterior_clips":post_clips}

def capture_protection(out):
    baseline=readj(DESIGN/"protected_sha256_before.json")
    paths=list(baseline)
    paths += [str(HERE.relative_to(ROOT)),str(CONFIG.relative_to(ROOT)),
      "part2_stepcount/s3a_same_step_measurement/configs/round2_same_budget_selection_replay_draft.json"]
    protected={}
    for rel in paths:
        p=ROOT/rel
        if not p.is_file(): raise FileNotFoundError(f"protected input missing: {rel}")
        protected[rel]=sha256_of_file(p)
    status=subprocess.run(["git","status","--short"],cwd=ROOT,text=True,capture_output=True,check=True).stdout
    staged=subprocess.run(["git","diff","--cached","--binary"],cwd=ROOT,capture_output=True,check=True).stdout
    writej(out/"protection_before.json",{"git_status_short":status,"git_index_sha256":sha256_of_file(ROOT/".git/index"),"staged_patch_sha256":sha_bytes(staged),"protected_sha256":protected})

def verify_protection(out):
    before=readj(out/"protection_before.json"); changed=[]; missing=[]
    for rel,h in before["protected_sha256"].items():
        p=ROOT/rel
        if not p.is_file(): missing.append(rel)
        elif sha256_of_file(p)!=h: changed.append(rel)
    staged=subprocess.run(["git","diff","--cached","--binary"],cwd=ROOT,capture_output=True,check=True).stdout
    status=subprocess.run(["git","status","--short"],cwd=ROOT,text=True,capture_output=True,check=True).stdout
    result={"protected_count":len(before["protected_sha256"]),"changed":changed,"missing":missing,
      "git_index_unchanged":sha256_of_file(ROOT/".git/index")==before["git_index_sha256"],
      "staged_patch_unchanged":sha_bytes(staged)==before["staged_patch_sha256"],"git_status_short_after":status}
    writej(out/"protection_after.json",result)
    if changed or missing or not result["git_index_unchanged"] or not result["staged_patch_unchanged"]: raise RuntimeError(f"protection audit failed: {result}")
    return result

def smoke(cls,kwargs,models,ckmeta,out,cfg):
    seeds=cfg["seed_plan"]["smoke"]
    ep,rows,snap=prior.run_reference_episode(cls,kwargs,models[0],ckmeta[0],0,0,int(seeds["reference_environment"]),10)
    if snap is None or int(snap["decision_index"])<1: raise RuntimeError("smoke candidate absent or before first noisy reading")
    restore=prior.exact_restore_check(cls,kwargs,snap,next(x for x in rows if int(x["step"])==10))
    obs=prior.b_observation(np.asarray(snap["obs"],dtype=np.float32)); q=torch_q(models[0],obs)
    a0=int(np.argmax(q)); ap=int(np.asarray(models[0].predict(obs,deterministic=True)[0]).reshape(-1)[0])
    score,a0v,q0,diag=expected_q_gain(models[0],obs,int(seeds["hypothetical_stream"]))
    key=stable_key(0,0,int(snap["decision_index"]),ckmeta[0]["sha256"])
    smoke_roster={"candidate_id":0,"target_t":int(snap["decision_index"]),"candidate_key":key,"U_selected":True,"V_selected":True,"V_score":score,"base_action":a0}
    freeze_path=out/"smoke"/"selection_frozen.json"
    writej(freeze_path,{"selected":[smoke_roster],"actual_reading_generated":False})
    freeze_hash=sha256_of_file(freeze_path)
    # Generate the smoke-only actual reading after freezing this smoke roster.
    c=int(snap["C"]); actual_rng=np.random.default_rng(int(seeds["actual_read"])); y=float(c+actual_rng.normal(0,SIGMA))
    pp,_=r1.update_probability(float(obs[0]),y,EPS); future=int(seeds["future_environment"])
    ar,arows=r1.run_branch(cls,kwargs,models[0],snap,future,action_override=a0,branch="A")
    br,brows=r1.run_branch(cls,kwargs,models[0],snap,future,action_override=a0,pprime=float(pp),y2=y,branch="B")
    fields=("obs_u","obs_H","obs_D","obs_tau","obs_uH","action","reward_raw","next_u","next_H","next_D","next_tau","next_uH","diag_true_C","diag_P","terminated","termination_reasons","rng0_digest_after_step")
    same=len(arows)==len(brows) and all(all(arows[i][k]==brows[i][k] for k in fields) for i in range(len(arows)))
    y_again=float(c+np.random.default_rng(int(seeds["actual_read"])).normal(0,SIGMA))
    checks=[
      {"name":"first_measurement_candidate_t_ge_1","passed":int(snap["decision_index"])>=1,"observed_t":int(snap["decision_index"])},
      {"name":"Q_vector_and_predict_argmax_agree","passed":q.shape==(4,) and np.isfinite(q).all() and a0==ap==a0v,"q_values":q.tolist(),"q_argmax":a0,"predict_action":ap},
      {"name":"V_uses_32_hypothetical_draws","passed":diag["hypothetical_draws"]==32 and math.isfinite(score),"score":score},
      {"name":"snapshot_exact_restore","passed":bool(restore["exact"]),"detail":restore},
      {"name":"selection_frozen_before_actual_read","passed":freeze_hash==sha256_of_file(freeze_path) and readj(freeze_path)["actual_reading_generated"] is False,"selection_sha256":freeze_hash},
      {"name":"independent_actual_read_reproducible","passed":y==y_again and int(seeds["actual_read"])!=future,"actual_read_seed":seeds["actual_read"],"future_seed":future},
      {"name":"same_first_action_suffix_exact","passed":same and ar["first_action"]==br["first_action"]==a0,"steps":len(arows)},
      {"name":"four_smoke_seeds_distinct","passed":len(set(int(x) for x in seeds.values()))==4}
    ]
    writej(out/"smoke_checks.json",{"status":"passed" if all(x["passed"] for x in checks) else "failed","checks":checks,"seed_roles":seeds,"training":False})
    if not all(x["passed"] for x in checks): raise RuntimeError("smoke failed; formal candidate evaluation not started")
    return checks

def make_candidate(r,e,t,snap,model,ckmeta):
    if int(t)<1: raise RuntimeError("t=0 initialization cannot enter candidate pool")
    obs=prior.b_observation(np.asarray(snap["obs"],dtype=np.float32)); p=float(obs[0])
    key=stable_key(r,e,t,ckmeta["sha256"]); score,a0,q0,diag=expected_q_gain(model,obs,hypo_seed(r,e))
    return {"candidate_id":cid_for(r,e),"repeat":r,"episode":e,"target_t":t,"candidate_key":key,
      "snapshot_sha256_full":snap["snapshot_sha256_full"],"P":p,"u_distance":abs(p-.5),"V_expected_Q_gain":score,
      "base_action":a0,"base_Q_values":q0,"hypothetical_seed":hypo_seed(r,e),
      "hypothetical_prior_clip_count":diag["prior_clips"],"hypothetical_posterior_clip_count":diag["posterior_clips"],
      "B_observation":obs.tolist()}

def select_lists(candidates):
    selection={}; flags={x["candidate_id"]:{"U":False,"V":False} for x in candidates}; scored=[]
    for r in range(NREP):
        pool=[x for x in candidates if x["repeat"]==r]; n=len(pool); k=min(K,n)
        u=sorted(pool,key=lambda x:(x["u_distance"],x["candidate_key"]))[:k]
        v=sorted(pool,key=lambda x:(-x["V_expected_Q_gain"],x["candidate_key"]))[:k]
        uids=[x["candidate_id"] for x in u]; vids=[x["candidate_id"] for x in v]
        selection[str(r)]={"candidate_count":n,"k":k,"U_candidate_ids":uids,"V_candidate_ids":vids,
          "overlap_candidate_ids":sorted(set(uids)&set(vids)),"unreached":NEP-n}
        for x in u: flags[x["candidate_id"]]["U"]=True
        for x in v: flags[x["candidate_id"]]["V"]=True
    for x in candidates: scored.append({**x,"U_selected":flags[x["candidate_id"]]["U"],"V_selected":flags[x["candidate_id"]]["V"]})
    return selection,scored

def report_text(out,summary,clips,elapsed):
    lines=[f"# 第二轮同预算快照配对回放（{out.name}）","",
      f"主比较 V−U：均值 {summary['V_minus_U']['mean']:.3f}，描述性95%配对 t 区间 [{summary['V_minus_U']['ci95_low']:.3f}, {summary['V_minus_U']['ci95_high']:.3f}]，5个冻结 checkpoint（df=4）。",
      f"U 相对不加测 B−A：{summary['U_B_minus_A']['mean']:.3f} [{summary['U_B_minus_A']['ci95_low']:.3f}, {summary['U_B_minus_A']['ci95_high']:.3f}]。",
      f"V 相对不加测 B−A：{summary['V_B_minus_A']['mean']:.3f} [{summary['V_B_minus_A']['ci95_low']:.3f}, {summary['V_B_minus_A']['ci95_high']:.3f}]。","",
      "## 按模型结果","","|模型|候选数|U/V重叠|U B−A|V B−A|V−U|U动作变化率|V动作变化率|U消息变化|V消息变化|","|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for x in summary["checkpoint_rows"]:
        lines.append(f"|{x['repeat']}|{x['candidate_count']}|{x['overlap_count']}|{x['U_B_minus_A']:.3f}|{x['V_B_minus_A']:.3f}|{x['V_minus_U']:.3f}|{x['U_action_change_rate']:.3f}|{x['V_action_change_rate']:.3f}|{x['U_message_change']:.3f}|{x['V_message_change']:.3f}|")
    lines += ["",f"参考回合 {summary['reference_episodes']}；候选快照 {summary['candidate_snapshots']}；唯一入选快照 {summary['unique_selected_snapshots']}；每个入选快照20个未来；交集结果只回放一次。",
      f"正式读数裁剪：logit前P {clips['prior_clip_count']}/{clips['updates']}，sigmoid后P′ {clips['posterior_clip_count']}/{clips['updates']}。",
      f"耗时 {elapsed:.1f}s；未训练模型。名单在生成实际读数前冻结，哈希记于 selection_frozen.sha256。",
      "完整回合四组 N/F/U/V 仍是草案；本次只估计同一候选池中的加测时机排序效果。结论限定于 S3A 模拟器和冻结 DQN。","",
      "## 复现命令","","MPLCONFIGDIR=/tmp/neurosync_same_step_mpl PYTHONPYCACHEPREFIX=/tmp/neurosync_same_step_pyc part2_stepcount/s2_env/.venv/bin/python part2_stepcount/s3a_same_step_measurement/scripts/run_round2_same_budget.py --run-id "+out.name,"",
      "逐配对结果 paired_futures.csv；逐步轨迹 paired_steps.csv.gz；快照汇总 snapshot_summary.csv；模型汇总 checkpoint_summary.csv。"]
    (out/"REPORT.md").write_text("\n".join(lines)+"\n",encoding="utf-8")

def main():
    started=time.perf_counter(); ap=argparse.ArgumentParser(); ap.add_argument("--run-id",default="20261212T2025_same_budget_selection_r2"); args=ap.parse_args()
    out=TASK/"outputs"/args.run_id
    if out.exists(): raise FileExistsError(f"refuse to overwrite run directory: {out}")
    out.mkdir(parents=True,exist_ok=False)
    try:
        cfg=readj(CONFIG); audit=readj(DESIGN/"seed_overlap_audit_retry1.json")
        seed_rows=list(csv.DictReader((DESIGN/"seed_manifest_round2_proposed.csv").open(newline="",encoding="utf-8"))); seeds=[int(x["seed"]) for x in seed_rows]
        if audit.get("status")!="passed" or audit.get("overlap_in_recovered_legacy_json") or len(seeds)!=6304 or len(set(seeds))!=6304:
            raise RuntimeError("seed manifest or historical overlap audit failed")
        cfg["status"]="frozen_running"; cfg["run_id"]=args.run_id
        cfg["user_confirmation"]="confirmed: smoke first, then formal paired replay; full-round comparison remains draft"
        writej(out/"frozen_config.json",cfg); writecsv(out/"seed_manifest.csv",seed_rows); writej(out/"seed_overlap_audit.json",audit)
        capture_protection(out)
        s3=readj(S3A_CFG); kwargs=condition_kwargs(s3,"P_medium_noise")
        if kwargs.get("sigma")!=SIGMA or kwargs.get("n_version")!=0: raise RuntimeError("S3A condition mismatch")
        upstream=verify_upstream(s3["upstream"])
        if not (upstream.get("commit_matches") and upstream.get("worktree_clean") and upstream.get("sha256_matches")): raise RuntimeError(f"upstream verification failed: {upstream}")
        cls=import_env_class(s3["upstream"]); ckmeta,models=prior.checkpoint_manifest()
        if len(models)!=NREP or any(tuple(x["observation_shape"])!=(5,) or x["action_count"]!=4 for x in ckmeta): raise RuntimeError("checkpoint shape/action mismatch")
        writej(out/"checkpoint_manifest.json",{"checkpoints":ckmeta,"source_run":str(prior.B_RUN.relative_to(ROOT))})
        checks=smoke(cls,kwargs,models,ckmeta,out,cfg)
        writej(out/"smoke_complete.json",{"passed":True,"formal_reference_generation_after_smoke":True,"check_count":len(checks)})
        refs=[]; refsteps=[]; snaps=[]; candidates=[]; rowlookup={}; retention=[]
        for r,model in enumerate(models):
            fp=dqn_fingerprint(model); reached={10:0,25:0,40:0}
            for e in range(NEP):
                t=target_for(e); ep,rows,snap=prior.run_reference_episode(cls,kwargs,model,ckmeta[r],r,e,ref_seed(r,e),t)
                refs.append(ep); refsteps.extend(rows)
                for row in rows: rowlookup[(r,e,int(row["step"]))]=row
                if snap is not None: snaps.append(snap); reached[t]+=1; candidates.append(make_candidate(r,e,t,snap,model,ckmeta[r]))
            if dqn_fingerprint(model)!=fp: raise RuntimeError(f"frozen checkpoint changed during reference repeat={r}")
            retention.append({"repeat":r,"episodes":NEP,"candidate_count":sum(reached.values()),"not_reached":NEP-sum(reached.values()),"reached_t10":reached[10],"reached_t25":reached[25],"reached_t40":reached[40]})
        if any(not any(x["repeat"]==r for x in candidates) for r in range(NREP)): raise RuntimeError("checkpoint has no candidate; five-checkpoint estimate incomplete")
        restore=[]
        for snap in snaps:
            r=int(snap["repeat"]); e=int(snap["episode"]); t=int(snap["decision_index"])
            check=prior.exact_restore_check(cls,kwargs,snap,rowlookup[(r,e,t)]); restore.append(check)
            if not check["exact"]: raise RuntimeError(f"formal snapshot restore failed: {check}")
        writecsv(out/"reference_episodes.csv",refs); prior.write_gz(out/"reference_steps.csv.gz",refsteps)
        prior.dump_jsonl_gz(out/"snapshots.jsonl.gz",snaps); writecsv(out/"snapshot_retention.csv",retention); writecsv(out/"snapshot_restore_checks.csv",restore)
        selection,score_rows=select_lists(candidates); writecsv(out/"candidate_scores.csv",score_rows)
        frozen={"run_id":args.run_id,"status":"frozen_before_actual_reads_or_outcome_replays","candidate_scores_sha256":sha256_of_file(out/"candidate_scores.csv"),
          "candidate_count":len(candidates),"target_reachability":retention,"selectors":selection,"actual_reading_generated":False}
        writej(out/"selection_frozen.json",frozen); freeze_hash=sha256_of_file(out/"selection_frozen.json")
        (out/"selection_frozen.sha256").write_text(freeze_hash+"  selection_frozen.json\n",encoding="utf-8")
        if sha256_of_file(out/"selection_frozen.json")!=freeze_hash: raise RuntimeError("selection freeze hash mismatch")
        snap_by_id={cid_for(int(x["repeat"]),int(x["episode"])):x for x in snaps}; cand_by_id={x["candidate_id"]:x for x in candidates}
        selected=sorted({int(cid) for block in selection.values() for field in ("U_candidate_ids","V_candidate_ids") for cid in block[field]})
        pairs=[]; clip0=clip1=reads=0
        stepfields=["candidate_id","repeat","episode","target_t","future","branch","decision_index","first_decision","raw_P","effective_P","P_prime","y2","B_policy_observation","action","reward_raw","cumulative_return_from_t","diag_true_C","diag_P","terminated","termination_reasons","rng0_digest_after_step","rng1_digest_after_step"]
        with gzip.open(out/"paired_steps.csv.gz","wt",newline="",encoding="utf-8") as f:
            writer=csv.DictWriter(f,fieldnames=stepfields,extrasaction="ignore"); writer.writeheader()
            for cid in selected:
                snap=snap_by_id[cid]; r=int(snap["repeat"]); e=int(snap["episode"]); t=int(snap["decision_index"]); cand=cand_by_id[cid]; model=models[r]
                for future in range(NFUT):
                    es=future_seed(r,e,future); rs=actual_seed(r,e,future)
                    if es==rs: raise RuntimeError("future/actual-read seed collision")
                    y=float(int(snap["C"])+np.random.default_rng(rs).normal(0,SIGMA))
                    pp,upd=r1.update_probability(float(cand["P"]),y,EPS); reads+=1; clip0+=int(upd["P_prior_clip"]); clip1+=int(upd["P_prime_clip"])
                    a,arows=r1.run_branch(cls,kwargs,model,snap,es,branch="A")
                    b,brows=r1.run_branch(cls,kwargs,model,snap,es,pprime=float(pp),y2=y,branch="B")
                    common=min(len(arows),len(brows))
                    for i in range(common):
                        if any(arows[i][k]!=brows[i][k] for k in ("diag_true_C","diag_P","rng0_digest_after_step","rng1_digest_after_step")): raise RuntimeError(f"paired RNG mismatch candidate={cid}, future={future}, i={i}")
                    same=False
                    if a["first_action"]==b["first_action"]:
                        fields=("obs_u","obs_H","obs_D","obs_tau","obs_uH","action","reward_raw","next_u","next_H","next_D","next_tau","next_uH","diag_true_C","diag_P","terminated","termination_reasons","rng0_digest_after_step")
                        same=len(arows)==len(brows) and all(all(arows[i][k]==brows[i][k] for k in fields) for i in range(len(arows)))
                        if not same: raise RuntimeError("equal first actions produced non-identical suffix")
                    for row in arows: writer.writerow({**row,"candidate_id":cid,"future":future})
                    for row in brows: writer.writerow({**row,"candidate_id":cid,"future":future})
                    pairs.append({"candidate_id":cid,"repeat":r,"episode":e,"target_t":t,"future":future,"env_seed":es,"actual_read_seed":rs,"C_at_t":int(snap["C"]),"P_original":cand["P"],**upd,
                      "A_first_action":a["first_action"],"B_first_action":b["first_action"],"action_transition":r1.action_transition(a["first_action"],b["first_action"]),"same_action_suffix_exact":same,
                      "A_return_raw":a["return_raw"],"B_return_raw":b["return_raw"],"B_minus_A_return_raw":b["return_raw"]-a["return_raw"],
                      "A_messages":a["n_messages"],"B_messages":b["n_messages"],"B_minus_A_messages":b["n_messages"]-a["n_messages"],
                      "A_customized":a["n_customized"],"B_customized":b["n_customized"],"A_customized_correct":a["n_customized_correct"],"B_customized_correct":b["n_customized_correct"],
                      "A_strict_early_exit":a["strict_early_exit"],"B_strict_early_exit":b["strict_early_exit"],"A_steps_from_t":a["steps_from_t"],"B_steps_from_t":b["steps_from_t"],"shared_external_prefix_steps":common})
        if sha256_of_file(out/"selection_frozen.json")!=freeze_hash: raise RuntimeError("frozen selection changed during replay")
        writecsv(out/"paired_futures.csv",pairs)
        snaprows=[]
        for cid in selected:
            pp=[x for x in pairs if int(x["candidate_id"])==cid]; c=cand_by_id[cid]; r=int(c["repeat"]); block=selection[str(r)]
            um=cid in block["U_candidate_ids"]; vm=cid in block["V_candidate_ids"]
            denA=sum(x["A_customized"] for x in pp); denB=sum(x["B_customized"] for x in pp)
            corrA=sum(x["A_customized_correct"] for x in pp); corrB=sum(x["B_customized_correct"] for x in pp)
            snaprows.append({"candidate_id":cid,"repeat":r,"episode":c["episode"],"target_t":c["target_t"],"candidate_key":c["candidate_key"],"P":c["P"],"u_distance":c["u_distance"],"V_expected_Q_gain":c["V_expected_Q_gain"],"U_selected":um,"V_selected":vm,"n_futures":len(pp),
              "mean_A_return_raw":float(np.mean([x["A_return_raw"] for x in pp])),"mean_B_return_raw":float(np.mean([x["B_return_raw"] for x in pp])),"mean_B_minus_A_return_raw":float(np.mean([x["B_minus_A_return_raw"] for x in pp])),
              "mean_A_messages":float(np.mean([x["A_messages"] for x in pp])),"mean_B_messages":float(np.mean([x["B_messages"] for x in pp])),"mean_B_minus_A_messages":float(np.mean([x["B_minus_A_messages"] for x in pp])),
              "A_customized_correct":corrA,"A_customized_total":denA,"B_customized_correct":corrB,"B_customized_total":denB,
              "first_action_change_rate":float(np.mean([x["A_first_action"]!=x["B_first_action"] for x in pp])),"same_action_suffix_count":sum(bool(x["same_action_suffix_exact"]) for x in pp)})
        writecsv(out/"snapshot_summary.csv",snaprows)
        cp=[]
        for r in range(NREP):
            block=selection[str(r)]; u=[x for x in snaprows if x["repeat"]==r and x["U_selected"]]; v=[x for x in snaprows if x["repeat"]==r and x["V_selected"]]
            if len(u)!=block["k"] or len(v)!=block["k"]: raise RuntimeError(f"selection/replay count mismatch r={r}")
            um=float(np.mean([x["mean_B_minus_A_return_raw"] for x in u])); vm=float(np.mean([x["mean_B_minus_A_return_raw"] for x in v]))
            def mean(rows,key): return float(np.mean([x[key] for x in rows])) if rows else 0.0
            def match(rows,side):
                den=sum(x[side+"_customized_total"] for x in rows); num=sum(x[side+"_customized_correct"] for x in rows)
                return (num/den if den else "N/A",num,den)
            ua,uan,uad=match(u,"A"); ub,ubn,ubd=match(u,"B"); va,van,vad=match(v,"A"); vb,vbn,vbd=match(v,"B")
            cp.append({"repeat":r,"candidate_count":block["candidate_count"],"k":block["k"],"overlap_count":len(block["overlap_candidate_ids"]),"U_B_minus_A":um,"V_B_minus_A":vm,"V_minus_U":vm-um,
              "U_message_change":mean(u,"mean_B_minus_A_messages"),"V_message_change":mean(v,"mean_B_minus_A_messages"),"U_action_change_rate":mean(u,"first_action_change_rate"),"V_action_change_rate":mean(v,"first_action_change_rate"),
              "U_A_custom_match":ua,"U_A_custom_correct":uan,"U_A_custom_total":uad,"U_B_custom_match":ub,"U_B_custom_correct":ubn,"U_B_custom_total":ubd,
              "V_A_custom_match":va,"V_A_custom_correct":van,"V_A_custom_total":vad,"V_B_custom_match":vb,"V_B_custom_correct":vbn,"V_B_custom_total":vbd,"checkpoint_sha256":ckmeta[r]["sha256"]})
        writecsv(out/"checkpoint_summary.csv",cp)
        summary={"statistical_unit":"five frozen training checkpoints; snapshots and futures are nested","n_checkpoints":NREP,"reference_episodes":len(refs),"candidate_snapshots":len(candidates),"unique_selected_snapshots":len(selected),"paired_future_rows":len(pairs),
          "U_B_minus_A":ci([x["U_B_minus_A"] for x in cp]),"V_B_minus_A":ci([x["V_B_minus_A"] for x in cp]),"V_minus_U":ci([x["V_minus_U"] for x in cp]),"checkpoint_rows":cp,
          "selected_overlap_total":sum(x["overlap_count"] for x in cp),"all_selected_pairs_included":True,"selection_frozen_sha256":freeze_hash}
        transitions={}
        for x in pairs: transitions[x["action_transition"]]=transitions.get(x["action_transition"],0)+1
        summary["action_transitions"]={k:{"count":v,"rate":v/len(pairs)} for k,v in transitions.items()}
        writej(out/"summary.json",summary)
        clips={"updates":reads,"prior_clip_count":clip0,"posterior_clip_count":clip1,"epsilon":EPS,"hypothetical_clips_not_in_actual_counts":True}; writej(out/"probability_clip_counts.json",clips)
        elapsed=time.perf_counter()-started
        writej(out/"runtime_manifest.json",{"python":platform.python_version(),"numpy":np.__version__,"torch":torch.__version__,"script_sha256":sha256_of_file(HERE),"frozen_config_sha256":sha256_of_file(out/"frozen_config.json"),
          "checkpoint_sha256":[x["sha256"] for x in ckmeta],"upstream_verification":upstream,"training_steps":0,"model_updates":0,"elapsed_seconds":elapsed,"selection_frozen_before_actual_reads":True})
        report_text(out,summary,clips,elapsed); protection=verify_protection(out)
        writej(out/"completion.json",{"status":"completed","smoke_passed":True,"formal_replay_completed":True,"full_round_four_group_comparison_run":False,"protection":protection})
        print(json.dumps({"run_dir":str(out),"V_minus_U":summary["V_minus_U"],"U_B_minus_A":summary["U_B_minus_A"],"V_B_minus_A":summary["V_B_minus_A"],"clips":clips},ensure_ascii=False))
    except Exception as exc:
        writej(out/"failure.json",{"status":"failed_preserved","run_id":args.run_id,"error_type":type(exc).__name__,"error":str(exc),"formal_complete":False,"selection_frozen":(out/"selection_frozen.json").is_file()})
        try: verify_protection(out)
        except Exception as audit_exc: writej(out/"failure_protection_audit_error.json",{"error_type":type(audit_exc).__name__,"error":str(audit_exc)})
        raise

if __name__=="__main__": main()
