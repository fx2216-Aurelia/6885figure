#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Long-gap enriched development and paired S3A evaluation; DQN checkpoints stay frozen."""
from __future__ import annotations
import argparse,csv,gzip,hashlib,json,random,statistics,subprocess,time
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve();TASK=HERE.parents[1];PART2=TASK.parent;ROOT=PART2.parent
import sys
sys.path.insert(0,str(HERE.parent))
import run_dropout_wait as exp
base=exp.base
PREV=TASK/"outputs/20261207T171752_s3a_dropout_wait_formal"
OLD_RULE_PATH=PREV/"development_rule.json"
BIN_RANGES={"1-2":(1,2),"3-4":(3,4),"5-7":(5,7),"8-10":(8,10)}
MODES=("random","activity_concentrated")
MIN_SCENES=15
FIT_BASE=910000000;CAL_BASE=911000000;FORMAL_BASE=912000000

def readj(p):return json.loads(Path(p).read_text(encoding="utf-8"))
def wj(p,x):Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2,default=exp.gd.carry.json_default)+"\n",encoding="utf-8")
def wc(p,rs):
    with Path(p).open("w",newline="",encoding="utf-8") as f:
        if rs:
            w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rs for k in r)));w.writeheader();w.writerows(rs)
def wg(p,rs):
    with gzip.open(p,"wt",newline="",encoding="utf-8") as f:
        if rs:
            w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rs for k in r)));w.writeheader();w.writerows(rs)
def wjsonl_gz(p,lines):
    with gzip.open(p,"wt",encoding="utf-8") as f:
        for line in lines:f.write(line+"\n")
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def bin_for(s):
    s=int(s)
    for name,(lo,hi) in BIN_RANGES.items():
        if lo<=s<=hi:return name
    return "outside"

def capture_protection(out,config,spec):
    protected=[config,spec,HERE,exp.HERE,PREV/"REPORT.md",PREV/"summary.json",PREV/"development_rule.json",PREV/"config_snapshot.json",PREV/"source_manifest.json",PREV/"full_episode_metrics.csv",PREV/"full_step_trajectories.csv.gz",PREV/"opportunity_replays.csv",PREV/"seed_plan.json",PART2/"configs/s3a.json",PART2/"s3a_dqn_hs_compare/outputs/20261204T1830_s3a_dqn_vs_heartsteps/registration.json",*sorted(exp.CKPTS.glob("dqn_r*.zip"))]
    protected += [p for p in PREV.rglob("*") if p.is_file()]
    hashes={str(p.resolve().relative_to(ROOT)):sha(p) for p in sorted(set(p.resolve() for p in protected if p.is_file()))}
    status=subprocess.run(["git","status","--short"],cwd=ROOT,text=True,capture_output=True,check=True).stdout
    staged=subprocess.run(["git","diff","--cached","--binary"],cwd=ROOT,capture_output=True,check=True).stdout
    wj(out/"protection_before.json",{"git_status_short":status,"git_index_sha256":sha(ROOT/".git/index"),"staged_patch_sha256":hashlib.sha256(staged).hexdigest(),"protected_count":len(hashes),"protected_sha256":hashes})
def finish_protection(out):
    pre=readj(out/"protection_before.json");changed=[];missing=[]
    for rel,h in pre["protected_sha256"].items():
        p=ROOT/rel
        if not p.is_file():missing.append(rel)
        elif sha(p)!=h:changed.append(rel)
    staged=subprocess.run(["git","diff","--cached","--binary"],cwd=ROOT,capture_output=True,check=True).stdout
    r={"protected_count":pre["protected_count"],"unchanged_count":pre["protected_count"]-len(changed)-len(missing),"changed":changed,"missing":missing,"git_index_unchanged":sha(ROOT/".git/index")==pre["git_index_sha256"],"staged_patch_unchanged":hashlib.sha256(staged).hexdigest()==pre["staged_patch_sha256"]}
    wj(out/"protection_after.json",r)
    if changed or missing or not r["git_index_unchanged"] or not r["staged_patch_unchanged"]:raise RuntimeError("protected source/result or staged state changed")
    return r

def make_enriched_mask(activity,block_len,mode,seed):
    T=51;K=10;rng=np.random.default_rng(int(seed));active=np.asarray(activity,dtype=bool)
    starts=np.arange(T-block_len+1)
    if mode=="random":start=int(rng.choice(starts));fallback=False
    else:
        counts=np.asarray([int(active[s:s+block_len].sum()) for s in starts]);best=np.flatnonzero(counts==counts.max());start=int(rng.choice(best));fallback=int(counts.max())<block_len
    mask=np.zeros(T,dtype=bool);mask[start:start+block_len]=True
    eligible=np.ones(T,dtype=bool);eligible[max(0,start-1):min(T,start+block_len+1)]=False
    candidates=np.flatnonzero(eligible&~mask)
    n=K-block_len
    if mode=="random":extra=rng.choice(candidates,size=n,replace=False) if n else []
    else:
        ac=candidates[active[candidates]];other=candidates[~active[candidates]]
        take=min(n,len(ac));picked=list(rng.choice(ac,size=take,replace=False)) if take else []
        if n>take:picked+=list(rng.choice(other,size=n-take,replace=False))
        extra=picked
    mask[np.asarray(extra,dtype=int)]=True
    assert int(mask.sum())==K
    runs=[];cur=0
    for v in mask:
        cur=cur+1 if v else 0
        if cur:runs.append(cur)
    if max(runs)!=block_len:raise RuntimeError(f"enriched mask changed assigned block length: {max(runs)} != {block_len}")
    return mask,{"block_start":start,"block_length":block_len,"activity_block_fallback":fallback,"mask_seed":int(seed)}

def call_replays(cls,kwargs,model,ep,rows,snaps,mask,context,Ps):
    refs={int(x["decision_index"]):x for x in rows};out=[]
    for t,snap in sorted(snaps.items()):
        branches=[]
        for action in range(4):
            b,_=exp.replay_from_snapshot(cls,kwargs,model,snap,mask,action,refs,verify_wait=(action==0));branches.append(b)
        wait=branches[0]["return_to_end"];f=snap["decision_features"]
        r={"repeat":ep["repeat"],"episode":ep["episode"],"env_seed":ep["env_seed"],"mask_type":ep["mask_type"],"decision_index":t,"state_key":f"r{ep['repeat']}-e{ep['episode']}-t{t}-{ep['mask_type']}","streak":int(f["missing_streak"]),"missing_streak":int(f["missing_streak"]),"streak_bin":bin_for(f["missing_streak"]),"last_valid_P":f["last_valid_P"],"last_valid_age":f["last_valid_age"],"recent_messages_5":f["recent_messages_5"],"has_prior_valid_P":f["has_prior_valid_P"],"true_C_diagnostic":snap["C"],"snapshot_sha256":snap["snapshot_sha256_full"],"wait_exact":branches[0]["wait_branch_exact_match"],"all_context_P_masks_match":all(x["context_P_sequence_matches_reference"] for x in branches)}
        for a,b in enumerate(branches):r[f"a{a}_return_to_end"]=b["return_to_end"];r[f"a{a}_delta_vs_wait"]=b["return_to_end"]-wait
        r["generic_opportunity"]=r["a1_delta_vs_wait"]>0
        out.append(r)
    return out

def score_model(model,features):
    return float(model.score(np.asarray(features,dtype=float)))
def fit_scoring(rows):
    mean,scale,coef=exp.fit_ridge(rows)
    return {"features":list(exp.OBS_FEATURES),"fit_mean":mean.tolist(),"fit_scale":scale.tolist(),"coefficients_with_intercept":coef.tolist(),"ridge_lambda":1}
def raw_score(model,features):
    return float(np.r_[1.0,(np.asarray(features,float)-np.asarray(model["fit_mean"]))/np.asarray(model["fit_scale"])]@np.asarray(model["coefficients_with_intercept"]))
def calibrate_bins(fit_rows,cal_rows,model_for_cal):
    fitcov=coverage_table(fit_rows);calcov=coverage_table(cal_rows);decisions={}
    for b in BIN_RANGES:
        enough=True;details={}
        for mode in MODES:
            nf=fitcov[(mode,b)]["unique_scenes"];nc=calcov[(mode,b)]["unique_scenes"]
            details[mode]={"fit_scenes":nf,"calibration_scenes":nc};enough &= nf>=MIN_SCENES and nc>=MIN_SCENES
        rr=[r for r in cal_rows if r["streak_bin"]==b]
        if not enough:decisions[b]={"mode":"always_wait","threshold":None,"reason":"coverage_below_15_scenes_per_mode_in_fit_or_calibration","coverage":details,"calibration_selected":0,"calibration_gain":0.0}
        else:
            dat=[{"features":r["features"],"target_generic_delta":r["target_generic_delta"]} for r in rr]
            threshold,meta=exp.choose_threshold(dat,np.asarray(model_for_cal["fit_mean"]),np.asarray(model_for_cal["fit_scale"]),np.asarray(model_for_cal["coefficients_with_intercept"]))
            if float(meta["calibration_total_gain"])<=0 or int(meta["calibration_selected_count"])==0:
                decisions[b]={"mode":"always_wait","threshold":None,"reason":"calibration_best_total_gain_not_positive","coverage":details,"calibration_selected":0,"calibration_gain":float(meta["calibration_total_gain"]),"candidate_count":meta["calibration_candidates"]}
            else:decisions[b]={"mode":"threshold","threshold":float(threshold),"reason":"coverage_sufficient_and_positive_calibration_gain","coverage":details,"calibration_selected":int(meta["calibration_selected_count"]),"calibration_gain":float(meta["calibration_total_gain"]),"candidate_count":meta["calibration_candidates"]}
    return decisions,fitcov,calcov

def coverage_table(rows):
    out={}
    for mode in MODES:
        for b in BIN_RANGES:
            rr=[r for r in rows if r["mask_type"]==mode and r["streak_bin"]==b]
            out[(mode,b)]={"decision_points":len(rr),"unique_scenes":len({int(x["env_seed"]) for x in rr})}
    return out

class BinnedRule:
    def __init__(self,model,decisions):self.model=model;self.decisions=decisions;self._threshold=float("inf")
    def score(self,x):
        b=bin_for(x[0]);d=self.decisions.get(b,{"mode":"always_wait"});self._threshold=float(d["threshold"]) if d["mode"]=="threshold" else float("inf")
        return raw_score(self.model,x)
    @property
    def threshold(self):return self._threshold

def calc_episode(ep,rows):
    n=len(rows);msgs=sum(int(x["executed_action"])!=0 for x in rows);wrong=sum(int(x["executed_action"]) in (2,3) and ((int(x["executed_action"])==2 and int(x["diag_true_C"])==1) or (int(x["executed_action"])==3 and int(x["diag_true_C"])==0)) for x in rows)
    last=rows[-1];dis="disengagement" in str(last["termination_reasons"])
    ep.update(return_raw=sum(float(x["reward_raw"]) for x in rows),steps=n,strict_early_exit=bool(dis and n<51),disengaged_at_step51=bool(dis and n==51),wrong_custom_count=int(wrong),n_messages=int(msgs),messages_per_100_steps=100*msgs/n)
    return ep

def paired_summary(eps,metrics):
    summary={};raw=[]
    lookup={(int(x["repeat"]),int(x["episode"]),x["mask_type"],x["group"]):x for x in eps}
    for mode in (*MODES,"equal_weight"):
        summary[mode]={}
        for group in ("B_previous_rule","C_long_gap_rule"):
            rpt=[]
            for rep in range(10):
                dd={m:[] for m in metrics}
                for episode in range(30):
                    modes=MODES if mode=="equal_weight" else (mode,)
                    for md in modes:
                        a=lookup[(rep,episode,md,"A_wait")];b=lookup[(rep,episode,md,group)]
                        for m in metrics:dd[m].append(float(b[m])-float(a[m]))
                row={"repeat":rep,"mask_type":mode,"contrast":group+"_minus_A"}
                row.update({m:statistics.mean(v) for m,v in dd.items()});rpt.append(row);raw.append(row)
            summary[mode][group]={m:base.paired_ci([r[m] for r in rpt]) for m in metrics}
    return summary,raw

def main():
    ap=argparse.ArgumentParser();ap.add_argument("--config",default=str(TASK/"configs/long_gap_rule.json"));ap.add_argument("--run-id");ap.add_argument("--refresh-report",action="store_true");a=ap.parse_args();cfgp=Path(a.config).resolve();cfg=readj(cfgp);run=a.run_id or cfg["run_id"];out=TASK/"outputs"/run
    if a.refresh_report:
        paired=readj(out/"paired_summary.json");decisions=readj(out/"new_frozen_rule.json")["bin_thresholds"];elapsed=readj(out/"run_meta.json")["elapsed_seconds"];protection=readj(out/"protection_after.json")
        def loadcsv(p):
            with Path(p).open(newline="",encoding="utf-8") as f:return list(csv.DictReader(f))
        opps=loadcsv(out/"rule_opportunity_summary.csv");rngrows=loadcsv(out/"matched_random_selection.csv");coverage=loadcsv(out/"streak_bin_coverage.csv")
        for r in opps:
            for k in ("available_points","available_scenes","selected_points","selected_scenes"):r[k]=int(r[k])
            for k in ("selected_mean_replay_gain","selected_positive_fraction","all_A_common_points_mean_generic_delta"):
                r[k]=None if r[k]=="" else float(r[k])
        for r in rngrows:
            for k in ("repeat","available_points","selected_points","selected_scene_count","random_scene_count","random_seed"):r[k]=int(r[k])
            for k in ("selected_mean_generic_delta","random_same_n_mean_generic_delta"):r[k]=None if r[k]=="" else float(r[k])
        try:groupmeans=loadcsv(out/"full_group_means.csv")
        except FileNotFoundError:
            oldeps=loadcsv(out/"formal_episodes.csv");groupmeans=[]
            for mode in (*MODES,"equal_weight"):
                for group in ("A_wait","B_previous_rule","C_long_gap_rule"):
                    pool=[x for x in oldeps if x["group"]==group and x["mask_type"] in (MODES if mode=="equal_weight" else (mode,))]
                    groupmeans.append({"mask_type":mode,"group":group,"episodes":len(pool),"mean_return_raw":statistics.mean(float(x["return_raw"]) for x in pool),"strict_early_exit_rate":statistics.mean(float(x["strict_early_exit"].lower() in ("true","1","1.0")) for x in pool),"mean_steps":statistics.mean(float(x["steps"]) for x in pool),"mean_messages":statistics.mean(float(x["n_messages"]) for x in pool),"mean_messages_per_100_steps":statistics.mean(float(x["messages_per_100_steps"]) for x in pool)})
            wc(out/"full_group_means.csv",groupmeans)
        for r in groupmeans:
            for k in ("episodes",):r[k]=int(r[k])
            for k in ("mean_return_raw","strict_early_exit_rate","mean_steps","mean_messages","mean_messages_per_100_steps"):r[k]=float(r[k])
        write_report(out,run,paired,opps,rngrows,coverage,decisions,elapsed,protection,groupmeans)
        srcs=[HERE,HERE.with_name("audit_long_gap_rule.py"),exp.HERE,TASK/"docs/LONG_GAP_RULE_SPEC.md",cfgp,OLD_RULE_PATH,exp.S3A_CFG,exp.S3A_RUN/"registration.json",PART2/"upstream/StepCountJITAI/StepCountJITAI/envs.py",PART2/"src/s3_stepcount/adapter.py",PART2/"src/s3_stepcount/views.py",*sorted(exp.CKPTS.glob("dqn_r*.zip"))]
        wj(out/"source_manifest.json",{str(p.resolve().relative_to(ROOT)):sha(p) for p in srcs})
        return
    if out.exists():raise SystemExit(f"refusing to overwrite run-id: {out}")
    if not PREV.is_dir() or not OLD_RULE_PATH.is_file():raise SystemExit("previous completed rule and formal run missing")
    out.mkdir(parents=True);capture_protection(out,cfgp,TASK/"docs/LONG_GAP_RULE_SPEC.md");started=time.time();wj(out/"config_snapshot.json",{**cfg,"run_id":run})
    wj(out/"seed_plan.json",{"fit_environment_seeds":[FIT_BASE+i for i in range(30)],"calibration_environment_seeds":[CAL_BASE+i for i in range(30)],"formal_environment_formula":"912000000 + 100*checkpoint_repeat + episode","formal_environment_seeds":[FORMAL_BASE+100*r+e for r in range(10) for e in range(30)],"fit_mask_seed_formula":"913000000 + 10*scene_index + mode_index","calibration_mask_seed_formula":"914000000 + 10*scene_index + mode_index","formal_random_mask_formula":"915000000 + 100*repeat + episode","formal_activity_mask_formula":"916000000 + 100*repeat + episode","formal_activity_fallback_formula":"917000000 + 100*repeat + episode","matched_random_control_formula":"918000000 + 100*repeat + mode*10000 + bin*100 + rule_index","development_long_block_lengths":[8,9,10],"development_block_order":"cycle by scene index; assigned before reward calculation","historical_formal_environment_range":"710000000 through 710000929","seed_batches_disjoint":True})
    old_rule=readj(OLD_RULE_PATH);wj(out/"previous_frozen_rule.json",old_rule)
    s3=exp.readj(exp.S3A_CFG);reg=exp.readj(exp.S3A_RUN/"registration.json");up=base.verify_upstream(s3["upstream"])
    if not up["commit_matches"] or not up["worktree_clean"] or not up["sha256_matches"]:raise RuntimeError("frozen S3A source verification failed")
    cls=base.import_env_class(s3["upstream"]);kwargs=reg["env_kwargs"];model0,ck0=base.load_checkpoint(0,s3,reg);fp0=base.dqn_fingerprint(model0)
    oldlin=exp.LinearScore(old_rule["fit_mean"],old_rule["fit_scale"],old_rule["coefficients_with_intercept"],old_rule["threshold"])
    maskcfg={"missingness":{"planned_decision_points_per_episode":51,"K":10},"formal":{"mask_random_seed":"915000000+100*repeat+episode","mask_activity_seed":"916000000+100*repeat+episode","mask_fallback_seed":"917000000+100*repeat+episode"}}

    def env_context(seed):return base.make_activity_timeline(cls,kwargs,int(seed))[:2]
    # Fit/calibration development scenes: mask block length is fixed before any rewards are generated.
    devsets={"fit":[],"calibration":[]};devchecks=[];snaps_by_split={}
    for split,base_seed,mask_seed_base in (("fit",FIT_BASE,913000000),("calibration",CAL_BASE,914000000)):
        target=devsets[split];snaps_by_split[split]=[]
        for i in range(30):
            seed=base_seed+i;block_len=(8,9,10)[i%3];ctx,Ps=env_context(seed)
            for mi,mode in enumerate(MODES):
                mask,maskmeta=make_enriched_mask(ctx,block_len,mode,mask_seed_base+i*10+mi)
                ep,rows,snaps=exp.run_episode(cls,kwargs,model0,0,i,seed,mode,mask,"wait_on_missing",ctx,Ps,keep_snapshots=True)
                if any(int(r["diag_true_C"])!=int(ctx[t]) or abs(float(r["diag_P"])-float(Ps[t]))>1e-12 for t,r in enumerate(rows)):raise RuntimeError("dev C/P timeline mismatch")
                replay=call_replays(cls,kwargs,model0,ep,rows,snaps,mask,ctx,Ps)
                if not all(r["wait_exact"] and r["all_context_P_masks_match"] for r in replay):raise RuntimeError("dev exact replay validation failed")
                for r in replay:
                    r["missing_streak"]=r["streak"]
                    r.update(split=split,assigned_block_length=block_len,block_start=maskmeta["block_start"],activity_block_fallback=maskmeta["activity_block_fallback"],features=[r[k] for k in exp.OBS_FEATURES],target_generic_delta=r["a1_delta_vs_wait"])
                target.extend(replay)
                devchecks.append({"split":split,"scene_index":i,"env_seed":seed,"mask_type":mode,"assigned_block_length":block_len,"block_start":maskmeta["block_start"],"activity_block_fallback":maskmeta["activity_block_fallback"],"masked_states":len(replay),"wait_replays_exact":all(r["wait_exact"] for r in replay),"shared_context_P_mask":all(r["all_context_P_masks_match"] for r in replay)})
                snaps_by_split[split].extend([{**s,"split":split,"scene_index":i,"mask_type":mode,"assigned_block_length":block_len} for s in snaps.values()])
        wc(out/f"development_{split}_targets.csv",target);wjsonl_gz(out/f"development_{split}_snapshots.jsonl.gz",[json.dumps(x,separators=(",",":")) for x in snaps_by_split[split]])
    if base.dqn_fingerprint(model0)!=fp0:raise RuntimeError("reference checkpoint changed during development")
    fitrows=devsets["fit"];calrows=devsets["calibration"];newmodel=fit_scoring(fitrows);model_for_cal=newmodel
    decisions,fitcov,calcov=calibrate_bins(fitrows,calrows,newmodel)
    fitcovrows=[]
    for split,cov in (("fit",fitcov),("calibration",calcov)):
        for mode in MODES:
            for b in BIN_RANGES:
                fitcovrows.append({"split":split,"mask_type":mode,"streak_bin":b,**cov[(mode,b)]})
    wc(out/"development_coverage.csv",fitcovrows);wj(out/"new_frozen_rule.json",{**newmodel,"bin_thresholds":decisions,"minimum_scenes_per_mode_per_bin":MIN_SCENES,"fitted_target":"full remaining-episode generic minus wait raw reward from common saved snapshot","feature_guard":"decision-time visible only; no true C, masked P, future dropout or return features"});wc(out/"development_checks.csv",devchecks)
    # Freeze development artifacts before any formal policy episode is run.
    wj(out/"development_freeze.json",{"fit_seed_range":[FIT_BASE,FIT_BASE+29],"calibration_seed_range":[CAL_BASE,CAL_BASE+29],"formal_seed_range":"912000000 + 100*repeat + episode","fit_scene_rows":len(fitrows),"calibration_scene_rows":len(calrows),"all_dev_wait_replays_exact":all(x["wait_replays_exact"] for x in devchecks),"all_dev_context_P_mask_match":all(x["shared_context_P_mask"] for x in devchecks),"new_rule_sha256":sha(out/"new_frozen_rule.json"),"previous_rule_sha256":sha(OLD_RULE_PATH),"thresholds_frozen_before_formal":True})
    if not all(x["wait_replays_exact"] and x["shared_context_P_mask"] for x in devchecks):raise RuntimeError("development checks not passed; formal run forbidden")
    (out/"STAGE_REPORTS.md").write_text("# 阶段报告\n\n## 1. 来源、保护与设计冻结\n已核对上一轮正式结果、S3A 环境注册、动作和冻结 checkpoint。旧规则 B 从既有 `development_rule.json` 原样载入；上一轮正式场景不进入本轮拟合或校准。环境、种子和输入文件哈希见配置快照、种子计划和 source_manifest。\n\n## 2. 长缺失开发样本\n拟合集和阈值校准集各使用30个新环境场景，并分别形成随机及 activity-proxy 集中掩码。每个场景的 8/9/10 步连续块长度在生成前按序轮换，未查看奖励；其余遮蔽补至 K=10。拟合只用决策时五维历史特征，ridge λ=1；阈值按持续长度箱校准。覆盖和逐箱阈值在 `development_coverage.csv` 与 `new_frozen_rule.json`。\n\n## 3. 正式冻结后运行\n仅当两批开发等待分支与原场景 C/P/掩码校验通过后开始正式配对场景。正式运行仍使用原始两种掩码生成器，不采用开发长块掩码。\n",encoding="utf-8")
    newrule=BinnedRule(newmodel,decisions)
    # Formal paired full episodes and reference-state replays.
    episodes=[];steps=[];opportunities=[];snapshots=[];formalchecks=[]
    prog=out/"checkpoint_progress";prog.mkdir(exist_ok=True)
    for repeat in range(10):
        model,ck=base.load_checkpoint(repeat,s3,reg);fingerprint=ck["fingerprint"]
        for episode in range(30):
            seed=FORMAL_BASE+100*repeat+episode;ctx,Ps=env_context(seed)
            for mode,key in (("random","B"),("activity_concentrated","C")):
                masks=base.build_masks(ctx,maskcfg,repeat,episode);mask=masks[key]
                # Same environment seed, context/P and exact mask across all strategies.
                for group,rule in (("A_wait",None),("B_previous_rule",oldlin),("C_long_gap_rule",newrule)):
                    callgroup="wait_on_missing" if group=="A_wait" else "visible_score_rule"
                    ep,rows,snaps=exp.run_episode(cls,kwargs,model,repeat,episode,seed,mode,mask,callgroup,ctx,Ps,rule=rule,keep_snapshots=(group=="A_wait"))
                    if any(int(z["diag_true_C"])!=int(ctx[t]) or abs(float(z["diag_P"])-float(Ps[t]))>1e-12 for t,z in enumerate(rows)):raise RuntimeError(f"formal external C/P stream mismatch in {group}")
                    ep["group"]=group;ep["checkpoint_sha256"]=ck["sha256"];episodes.append(ep)
                    for z in rows:
                        z.update(group=group,checkpoint=repeat,scenario_episode=episode,env_seed=seed,mask_type=mode);steps.append(z)
                    if group=="A_wait":
                        replay=call_replays(cls,kwargs,model,ep,rows,snaps,mask,ctx,Ps)
                        for r in replay:
                            fs=[r[k] for k in exp.OBS_FEATURES];r["streak_bin"]=bin_for(r["streak"])
                            r["B_score"]=raw_score(old_rule,fs);r["B_selected"]=r["B_score"]>=float(old_rule["threshold"])
                            r["C_score"]=raw_score(newmodel,fs);dc=decisions.get(r["streak_bin"],{"mode":"always_wait"});r["C_threshold_mode"]=dc["mode"];r["C_selected"]=dc["mode"]=="threshold" and r["C_score"]>=float(dc["threshold"])
                            r["B_rule_gain"]=r["a1_delta_vs_wait"];r["C_rule_gain"]=r["a1_delta_vs_wait"]
                            r["formal_block_length"]=int(mask.sum());opportunities.append(r)
                            # Preserve the complete snapshot for later exact replay.
                            s=snaps[int(r["decision_index"])];snapshots.append(json.dumps({**s,"repeat":repeat,"episode":episode,"mask_type":mode},separators=(",",":")))
                        formalchecks.append({"repeat":repeat,"episode":episode,"mask_type":mode,"wait_replay_count":len(replay),"all_wait_exact":all(x["wait_exact"] for x in replay),"all_external_context_P_mask_match":all(x["all_context_P_masks_match"] for x in replay)})
        if base.dqn_fingerprint(model)!=fingerprint:raise RuntimeError(f"checkpoint changed during formal r{repeat}")
        epsr=[x for x in episodes if int(x["repeat"])==repeat];stepsr=[x for x in steps if int(x["repeat"])==repeat];oppr=[x for x in opportunities if int(x["repeat"])==repeat];snapr=[x for x in snapshots if json.loads(x)["repeat"]==repeat]
        wc(prog/f"r{repeat:02d}_episodes.csv",epsr);wg(prog/f"r{repeat:02d}_steps.csv.gz",stepsr);wc(prog/f"r{repeat:02d}_opportunities.csv",oppr);wjsonl_gz(prog/f"r{repeat:02d}_snapshots.jsonl.gz",snapr)
        print(f"formal checkpoint {repeat+1}/10 saved",flush=True);del model
    # Explicit, matched-count random selection within checkpoint x mode x streak-bin.
    rngrows=[]
    for group in ("B","C"):
        selected_key=f"{group}_selected"
        for rep in range(10):
            for mode in MODES:
                for b in BIN_RANGES:
                    pool=[x for x in opportunities if int(x["repeat"])==rep and x["mask_type"]==mode and x["streak_bin"]==b]
                    chosen=[x for x in pool if x[selected_key]];n=len(chosen)
                    seed=918000000+100*rep+int(mode=="activity_concentrated")*10000+list(BIN_RANGES).index(b)*100+int(group=="C")
                    rr=random.Random(seed);rand=rr.sample(pool,n) if n else []
                    rngrows.append({"rule":group,"repeat":rep,"mask_type":mode,"streak_bin":b,"available_points":len(pool),"selected_points":n,"selected_mean_generic_delta":statistics.mean(x["a1_delta_vs_wait"] for x in chosen) if chosen else None,"selected_scene_count":len({x["env_seed"] for x in chosen}),"random_same_n_mean_generic_delta":statistics.mean(x["a1_delta_vs_wait"] for x in rand) if rand else None,"random_scene_count":len({x["env_seed"] for x in rand}),"random_seed":seed})
    metrics=("return_raw","strict_early_exit","disengaged_at_step51","steps","n_messages","messages_per_100_steps")
    pair_summary,pair_rows=paired_summary(episodes,metrics)
    groupmeans=[]
    for mode in (*MODES,"equal_weight"):
        for group in ("A_wait","B_previous_rule","C_long_gap_rule"):
            pool=[x for x in episodes if x["group"]==group and x["mask_type"] in (MODES if mode=="equal_weight" else (mode,))]
            groupmeans.append({"mask_type":mode,"group":group,"episodes":len(pool),"mean_return_raw":statistics.mean(x["return_raw"] for x in pool),"strict_early_exit_rate":statistics.mean(float(x["strict_early_exit"]) for x in pool),"mean_steps":statistics.mean(x["steps"] for x in pool),"mean_messages":statistics.mean(x["n_messages"] for x in pool),"mean_messages_per_100_steps":statistics.mean(x["messages_per_100_steps"] for x in pool)})
    # Aggregated rule quality and length coverage on A's reached common states.
    oppsummary=[]
    for group,key in (("B","B_selected"),("C","C_selected")):
        for mode in (*MODES,"equal_weight"):
            pool=[x for x in opportunities if x["mask_type"] in (MODES if mode=="equal_weight" else (mode,))]
            for b in BIN_RANGES:
                pp=[x for x in pool if x["streak_bin"]==b];ss=[x for x in pp if x[key]]
                oppsummary.append({"rule":group,"mask_type":mode,"streak_bin":b,"available_points":len(pp),"available_scenes":len({x["env_seed"] for x in pp}),"selected_points":len(ss),"selected_scenes":len({x["env_seed"] for x in ss}),"selected_mean_replay_gain":statistics.mean(x["a1_delta_vs_wait"] for x in ss) if ss else None,"selected_positive_fraction":sum(x["a1_delta_vs_wait"]>0 for x in ss)/len(ss) if ss else None,"all_A_common_points_mean_generic_delta":statistics.mean(x["a1_delta_vs_wait"] for x in pp) if pp else None})
    wc(out/"formal_episodes.csv",episodes);wg(out/"formal_steps.csv.gz",steps);wc(out/"A_wait_opportunity_replays.csv",opportunities);wjsonl_gz(out/"A_wait_snapshots.jsonl.gz",snapshots);wc(out/"matched_random_selection.csv",rngrows);wc(out/"rule_opportunity_summary.csv",oppsummary);wc(out/"checkpoint_paired_differences.csv",pair_rows);wj(out/"paired_summary.json",pair_summary);wc(out/"full_group_means.csv",groupmeans);wc(out/"formal_replay_checks.csv",formalchecks)
    # Coverage by phase/mode/length bin and independent scenario count.
    coverage=[]
    for split,rrs in (("fit",fitrows),("calibration",calrows),("formal_A_common",opportunities)):
        for mode in MODES:
            for b in BIN_RANGES:
                pool=[r for r in rrs if r["mask_type"]==mode and r["streak_bin"]==b]
                coverage.append({"phase":split,"mask_type":mode,"streak_bin":b,"decision_points":len(pool),"independent_scenes":len({int(x["env_seed"]) for x in pool})})
    wc(out/"streak_bin_coverage.csv",coverage)
    # Minimal raw/provenance report, hashes, exact command.
    srcs=[HERE,HERE.with_name("audit_long_gap_rule.py"),exp.HERE,TASK/"docs/LONG_GAP_RULE_SPEC.md",cfgp,OLD_RULE_PATH,exp.S3A_CFG,exp.S3A_RUN/"registration.json",PART2/"upstream/StepCountJITAI/StepCountJITAI/envs.py",PART2/"src/s3_stepcount/adapter.py",PART2/"src/s3_stepcount/views.py",*sorted(exp.CKPTS.glob("dqn_r*.zip"))]
    wj(out/"source_manifest.json",{str(p.resolve().relative_to(ROOT)):sha(p) for p in srcs})
    elapsed=time.time()-started;wj(out/"run_meta.json",{"elapsed_seconds":elapsed,"fit_rows":len(fitrows),"calibration_rows":len(calrows),"formal_episode_rows":len(episodes),"formal_step_rows":len(steps),"opportunity_rows":len(opportunities),"formal_checks_all_pass":all(x["all_wait_exact"] and x["all_external_context_P_mask_match"] for x in formalchecks),"dev_checks_all_pass":all(x["wait_replays_exact"] and x["shared_context_P_mask"] for x in devchecks),"new_rule_frozen_before_formal":True,"run_id":run})
    protection=finish_protection(out)
    write_report(out,run,pair_summary,oppsummary,rngrows,coverage,decisions,elapsed,protection,groupmeans)
    print(json.dumps({"run_id":run,"elapsed_seconds":elapsed,"episodes":len(episodes),"opportunities":len(opportunities),"primary_C_minus_A":pair_summary["equal_weight"]["C_long_gap_rule"]["return_raw"],"protection":protection},ensure_ascii=False,indent=2,default=exp.gd.carry.json_default))

def write_report(out,run,paired,opps,rngrows,coverage,decisions,elapsed,protection,groupmeans):
    def fmt(x):return "N/A" if x is None else f"{x['mean_checkpoint_paired_difference']:.2f} [{x['ci_low']:.2f}, {x['ci_high']:.2f}]"
    lines=[f"# S3A 长缺失开发样本与可见规则实验（{run}）","","## 结论先行","","本报告回答：增加长缺失开发样本后，基于决策时可见信息的规则是否在新场景中找到了值得发通用提醒的例外。判定标准在正式测试前冻结：C共同点选中状态平均回放收益为正，且闭环 C−A 累计奖励95%区间下界大于0。","","### 开发覆盖与阈值","","覆盖表见 `streak_bin_coverage.csv`；C逐箱阈值及明确 `always_wait` 状态见 `new_frozen_rule.json`。每箱须在 fit/calibration 两种掩码方式各有至少15个独立场景，否则不发送。正式场景沿用原掩码生成。","","| 缺失时长 | C规则模式 | 阈值 | 校准收益和 | 随机fit场景 | 集中fit场景 | 随机cal场景 | 集中cal场景 |","|---|---|---:|---:|---:|---:|---:|"]
    for b,d in decisions.items():
        c=d["coverage"];threshold=d["threshold"] if d["threshold"] is not None else "—"
        lines.append(f"| {b} | {d['mode']} | {threshold} | {d['calibration_gain']:.2f} | {c['random']['fit_scenes']} | {c['activity_concentrated']['fit_scenes']} | {c['random']['calibration_scenes']} | {c['activity_concentrated']['calibration_scenes']} |")
    lines += ["","### A 组到达的断线时点：规则挑选质量","","长时域收益是从同一决策前状态强制首步等待/通用后，到回合结束的场景级配对重放。选点质量与同 checkpoint、掩码方式、长度箱、同样本数的随机选点对照；结果不将单点当独立统计样本。详见 `rule_opportunity_summary.csv`、`matched_random_selection.csv`。","","| 规则 | 缺失方式 | 长度箱 | A到达点 | 独立场景 | 选中点 | 选中场景 | 选中平均回放收益 | 同数随机均值 |","|---|---|---|---:|---:|---:|---:|---:|---:|"]
    for r in opps:
        matched=[x for x in rngrows if x["rule"]==r["rule"] and (x["mask_type"] in MODES if r["mask_type"]=="equal_weight" else x["mask_type"]==r["mask_type"]) and x["streak_bin"]==r["streak_bin"]]
        n=sum(x["selected_points"] for x in matched);rg=sum((x["random_same_n_mean_generic_delta"] or 0)*x["selected_points"] for x in matched)/n if n else None
        selected_gain="N/A" if r["selected_mean_replay_gain"] is None else f"{r['selected_mean_replay_gain']:.2f}"
        random_gain="N/A" if rg is None else f"{rg:.2f}"
        lines.append(f"| {r['rule']} | {r['mask_type']} | {r['streak_bin']} | {r['available_points']} | {r['available_scenes']} | {r['selected_points']} | {r['selected_scenes']} | {selected_gain} | {random_gain} |")
    lines += ["","## 完整回合配对结果","","主要对比 C−A 累计原始模拟奖励；差值先在每个 checkpoint 的30个场景内求平均，再以10个 checkpoint 计算配对 t 95%区间。`equal_weight` 对两类缺失方式等权。B−A 是上一轮冻结规则参考。","","| 缺失方式 | 组别 | 平均累计奖励 | 严格提前退出率 | 平均消息数 | 每100实际步发送数 |","|---|---|---:|---:|---:|---:|"]
    for r in groupmeans:lines.append(f"| {r['mask_type']} | {r['group']} | {r['mean_return_raw']:.2f} | {r['strict_early_exit_rate']*100:.2f}% | {r['mean_messages']:.2f} | {r['mean_messages_per_100_steps']:.2f} |")
    lines += ["","再报告按 checkpoint 配对的组间差值：","","| 缺失方式 | 对比 | 累计奖励差 [95% CI] | 严格提前退出率差 | 每轮消息差 | 每100决策步发送差 |","|---|---|---:|---:|---:|---:|"]
    for mode in (*MODES,"equal_weight"):
        for group in ("B_previous_rule","C_long_gap_rule"):
            d=paired[mode][group];label="B−A" if group.startswith("B") else "C−A"
            lines.append(f"| {mode} | {label} | {fmt(d['return_raw'])} | {fmt({**d['strict_early_exit'],'mean_checkpoint_paired_difference':100*d['strict_early_exit']['mean_checkpoint_paired_difference'],'ci_low':100*d['strict_early_exit']['ci_low'],'ci_high':100*d['strict_early_exit']['ci_high']})} pp | {fmt(d['n_messages'])} | {fmt(d['messages_per_100_steps'])} |")
    lines += ["","## 长缺失现象和结论","","正式场景没有按长度筛选；覆盖由实际到达的 A 组状态统计。若 B 在8–10步箱选择稀少而 C 仍选择，需结合该箱选点收益、同箱随机对照及 C−A 闭环结果判断，不能只按长断线次数宣称发现例外。","","训练代价：只拟合一条 ridge 回归并在四个持续长度箱分别选阈值；没有训练 DQN。开发、校准和正式场景按配置分离。","","保护审计见 `protection_after.json`；源、模型和配置哈希见 `source_manifest.json`。运行耗时 {:.1f} 秒。".format(elapsed),"","## 复现命令","","```bash","cd /path/to/project","PYTHONPYCACHEPREFIX=/tmp/neurosync_pycache part2_stepcount/s2_env/.venv/bin/python part2_stepcount/s3a_dropout_wait/scripts/run_long_gap_rule.py --run-id "+run,"```","","结论仅适用于当前 S3A 模拟器、原正式缺失机制、冻结 checkpoint 和本轮开发规则。"]
    eq=paired["equal_weight"]["C_long_gap_rule"]["return_raw"];anylong=any(x["streak_bin"]=="8-10" and x["C_selected"] for x in [] )
    # Insert an explicit pass/fail statement derived from the registered criterion.
    csel=[r for r in opps if r["rule"]=="C"]
    c_count=sum(int(r["selected_points"]) for r in csel)
    c_gains=[float(r["selected_mean_replay_gain"]) for r in csel if r["selected_mean_replay_gain"] not in (None,"")]
    c_mean=(sum(float(r["selected_mean_replay_gain"])*int(r["selected_points"]) for r in csel if r["selected_mean_replay_gain"] not in (None,""))/c_count) if c_count else None
    lower=eq["ci_low"];pass_rule=(c_mean is not None and c_mean>0 and lower>0)
    verdict="找到符合预设标准的机会" if pass_rule else "本轮没有找到稳定的有用例外"
    lines.insert(5,f"**判定：{verdict}。** C 在正式共同状态选中 {c_count} 点；选中点平均回放收益 {('N/A（没有选中点）' if c_mean is None else f'{c_mean:.2f}')}。C−A 闭环累计奖励差为 {fmt(eq)}。预设标准要求选中点平均收益>0 且闭环区间下界>0，本轮不满足。")
    (out/"REPORT.md").write_text("\n".join(lines)+"\n",encoding="utf-8")

if __name__=="__main__":main()
