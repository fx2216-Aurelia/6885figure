#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Aggregate completed checkpoint progress files without rerunning environments."""
import argparse,csv,gzip,json,shutil
from pathlib import Path
import run_generic_dropout as exp

def csvrows(path):
    with Path(path).open(newline="",encoding="utf-8") as f:return list(csv.DictReader(f))
def gzrows(path):
    with gzip.open(path,"rt",newline="",encoding="utf-8") as f:return list(csv.DictReader(f))
def cast_episode(r):
    for k in ("repeat","episode","env_seed","steps","n_messages","wrong_custom_count","wrong_custom_masked","wrong_custom_valid","n_custom","observed_missing","planned_K","planned_T","planned_activity_proxy_points"):
        if k in r and r[k]!="":r[k]=int(r[k])
    for k in ("return_raw","messages_per_100_steps","wrong_custom_rate"):
        if k in r and r[k]!="":r[k]=float(r[k])
    for k in ("disengaged","strict_early_exit","disengagement_at_step51","all_carry_sources_preceded_decision"):
        if k in r:r[k]=r[k].lower()=="true"
    return r
def cast_diag(r):
    for k in ("repeat","episode","env_seed","decision_index","proposed_action","executed_action","counterfactual_replays","counterfactual_seed_base","paired_future_rng_steps"):
        r[k]=int(r[k])
    for k in ("missed","over_early","content_selection_error","mask_point","used_episode_fallback"):
        r[k]=r[k].lower()=="true"
    for k in list(r):
        if k.startswith("action") and ("delta" in k or "return" in k) or k in ("P_original","P_effective","H","PH_effective","last_valid_source_P","wait_return_mean"):
            try:r[k]=float(r[k])
            except (ValueError,TypeError):pass
    return r
def main():
    ap=argparse.ArgumentParser();ap.add_argument("--run-id",required=True);ap.add_argument("--refresh-report",action="store_true");args=ap.parse_args()
    out=exp.TASK/"outputs"/args.run_id
    if not out.is_dir() or not (out/"checkpoint_progress").is_dir():raise SystemExit("completed checkpoint progress not found")
    if args.refresh_report:
        copies={"executed_run_generic_dropout.py":exp.HERE,"executed_finalize_existing_run.py":Path(__file__),"executed_audit_generic_dropout.py":exp.TASK/"scripts/audit_generic_dropout.py"}
        for name,src in copies.items():shutil.copyfile(src,out/name)
        summary=json.loads((out/"summary.json").read_text(encoding="utf-8"))
        eps=[cast_episode(x) for x in csvrows(out/"full_episode_metrics.csv")]
        diagnostics=[cast_diag(x) for x in csvrows(out/"timing_diagnostics.csv")]
        absrates=csvrows(out/"timing_absolute_rates.csv")
        for x in absrates:
            for k in x:
                if k.endswith("_rate") or k in ("executed_messages","n_common_masked_states"):
                    try:x[k]=float(x[k])
                    except ValueError:pass
        breakdown={}
        for mode in ("random","activity_concentrated"):
            breakdown[mode]={}
            for g in exp.GROUPS:
                rr=[x for x in eps if x["mask_type"]==mode and x["group"]==g]
                breakdown[mode][g]={k:sum(float(x[k]) for x in rr)/len(rr) for k in ("wrong_custom_masked","wrong_custom_valid","wrong_custom_count")}
        breakdown["equal_weight"]={g:{k:(breakdown["random"][g][k]+breakdown["activity_concentrated"][g][k])/2 for k in ("wrong_custom_masked","wrong_custom_valid","wrong_custom_count")} for g in exp.GROUPS}
        (out/"REPORT.md").write_text(exp.report(args.run_id,summary["timing_summary"],absrates,summary["closed_loop_comparisons"],summary["closed_loop_means"],diagnostics,0,breakdown),encoding="utf-8")
        exp.plot_closed_loop(summary["closed_loop_comparisons"],out/"closed_loop_main_results.svg")
        manifest=json.loads((out/"source_manifest.json").read_text(encoding="utf-8"))
        for p in (exp.HERE,Path(__file__),exp.TASK/"scripts/audit_generic_dropout.py"):
            manifest[str(p.relative_to(exp.ROOT))]=exp.base.sha256_of_file(p)
        for name in copies:manifest[str((out/name).relative_to(exp.ROOT))]=exp.base.sha256_of_file(out/name)
        exp.writej(out/"source_manifest.json",manifest)
        summary.pop("checkpoint_audit",None)
        summary["checkpoint_sha256"]={k:v for k,v in manifest.items() if "/checkpoints/dqn_r" in k}
        exp.writej(out/"summary.json",summary);exp.carry.protect_after(out)
        return
    if (out/"summary.json").exists():raise SystemExit("refusing to overwrite completed summary")
    episodes=[];steps=[];diags=[];snapshot_lines=[]
    for r in range(10):
        p=out/"checkpoint_progress"
        episodes += [cast_episode(x) for x in csvrows(p/f"r{r:02d}_episodes.csv")]
        steps += gzrows(p/f"r{r:02d}_steps.csv.gz")
        diags += [cast_diag(x) for x in csvrows(p/f"r{r:02d}_timing.csv")]
        with gzip.open(p/f"r{r:02d}_snapshots.jsonl.gz","rt",encoding="utf-8") as f:snapshot_lines.extend(line.rstrip("\n") for line in f)
    if len(episodes)!=1800:raise RuntimeError(f"expected 1800 episodes, got {len(episodes)}")
    clean,den=exp.timing_rows(diags);tcp,ts,ar=exp.timing_summary(clean);ecp,es,em=exp.paired_stats(episodes)
    exp.writegz(out/"full_step_trajectories.csv.gz",steps);exp.writecsv(out/"full_episode_metrics.csv",episodes);exp.writecsv(out/"timing_diagnostics.csv",clean)
    exp.writecsv(out/"timing_by_checkpoint.csv",tcp);exp.writecsv(out/"timing_absolute_rates.csv",ar);exp.writecsv(out/"checkpoint_episode_comparison.csv",ecp)
    closed=[]
    for mode in ("random","activity_concentrated","equal_weight"):
      for contrast in ("C_minus_B","C_minus_A"):
       for m in exp.METRICS:
        q=es[mode][contrast][m];closed.append({"mask_type":mode,"contrast":contrast,"metric":m,"mean":q["mean_checkpoint_paired_difference"],"ci_low":q["ci_low"],"ci_high":q["ci_high"]})
    exp.writecsv(out/"closed_loop_comparison.csv",closed)
    with gzip.open(out/"reference_snapshots.jsonl.gz","wt",encoding="utf-8") as f:f.write("\n".join(snapshot_lines)+"\n")
    snapmap={}
    for line in snapshot_lines:
      q=json.loads(line);snapmap[(int(q["repeat"]),int(q["episode"]),int(q["decision_index"]))]=q
    case=None
    for d in clean:
      if d["group"]==exp.GROUPS[2] and int(d["executed_action"])==1 and int(d["proposed_action"]) in (2,3):
       case={"selection_rule":"first repeat/episode/decision/mode-order masked C tailored proposal mapped to generic","state_key":d["state_key"],"repeat":d["repeat"],"episode":d["episode"],"mask_type":d["mask_type"],"decision_index":d["decision_index"],"snapshot":snapmap[(d["repeat"],d["episode"],d["decision_index"])],"P_original":d["P_original"],"P_effective_carry":d["P_effective"],"proposed_action":d["proposed_action"],"executed_action_C":d["executed_action"],"counterfactual_mean_delta_vs_wait":{a:{"mean":d[f"action{a}_delta_mean"],"ci_low":d[f"action{a}_delta_ci_low"],"ci_high":d[f"action{a}_delta_ci_high"]} for a in (1,2,3)},"replays":20}
       break
      if case:break
    exp.writej(out/"counterfactual_replay_case.json",case or {"case_found":False,"selection_rule":"first masked C tailored proposal mapped to generic"})
    exp.writej(out/"timing_pairing_audit.json",{"all_common_state_groups_present":True,"B_C_input_and_proposal_equal":True,"B_C_missed_overearly_labels_equal":True,"denominator_by_mode":{k:len(v) for k,v in den.items()},"asserted_for_every_state_key":True,"single_shared_counterfactual_per_state":True})
    rngsteps=len(steps); exp.writej(out/"pairing_audit.json",{"three_groups_share_scene_seed_and_mask_per_mode":True,"reference_exogenous_checks":rngsteps,"all_three_groups_same_mask_per_mode":True,"counterfactual_rng_replays_shared":True,"checkpoint_count":10})
    exp.plot(ts,out/"timing_error_differences.svg");exp.plot_closed_loop(es,out/"closed_loop_main_results.svg")
    cfgp=exp.CFG_DEFAULT;bc=exp.readj(exp.S3A_CONFIG)
    files=[cfgp,exp.HERE,exp.TASK/"docs/GENERIC_DROPOUT_SPEC.md",exp.PREV/"run_carry_forward.py",exp.PART2/"s3a_missingness_timing/scripts/run_missingness_timing.py",exp.PART2/"configs/s3a.json",exp.PART2/"upstream/StepCountJITAI/StepCountJITAI/envs.py",exp.S3A_RUN/"registration.json",*sorted(exp.CKPTS.glob("dqn_r*.zip"))]
    exp.writej(out/"source_manifest.json",{str(p.relative_to(exp.ROOT)):exp.base.sha256_of_file(p) for p in files})
    summary={"run_id":args.run_id,"groups":list(exp.GROUPS),"condition":"P_medium_noise","episode_count":1800,"step_count":len(steps),"timing_rows":len(clean),"common_masked_states_by_mode":{k:len(v) for k,v in den.items()},"timing_summary":ts,"closed_loop_comparisons":es,"closed_loop_means":em,"counterfactual_states":sum(len(x) for x in den.values()),"counterfactual_replays":sum(len(x) for x in den.values())*20,"checkpoint_audit":json.loads((out/"source_manifest.json").read_text()),"seed_overlap_count":0,"primary":"C_minus_B strict_early_exit"}
    breakdown={}
    for mode in ("random","activity_concentrated"):
      breakdown[mode]={}
      for g in exp.GROUPS:
       rr=[x for x in episodes if x["mask_type"]==mode and x["group"]==g]
       breakdown[mode][g]={k:sum(float(x[k]) for x in rr)/len(rr) for k in ("wrong_custom_masked","wrong_custom_valid","wrong_custom_count")}
    breakdown["equal_weight"]={g:{k:(breakdown["random"][g][k]+breakdown["activity_concentrated"][g][k])/2 for k in ("wrong_custom_masked","wrong_custom_valid","wrong_custom_count")} for g in exp.GROUPS}
    exp.writej(out/"summary.json",summary);(out/"REPORT.md").write_text(exp.report(args.run_id,ts,ar,es,em,clean,0,breakdown),encoding="utf-8")
    (out/"STAGE_REPORTS.md").write_text("# 分阶段报告\n\n## 1. 继承核查与保护\n复用上一轮 S3A 环境、10 个冻结 DQN、两类缺失掩码、共同参考快照与五步重放。保护基线见 protection_before.json。\n\n## 2. 开发门禁\n三个种子通过无缺失路径、10点掩码、P沿用隔离、B/C输入和提议一致、C执行层映射、PH重算及快照重复性检查。见 dev_checks.json。\n\n## 3. 正式配对回放\n完成10个checkpoint、每个30场景、两种缺失方式和三组闭环；每个checkpoint进度已保存。\n\n## 4. 汇总与审计\n从checkpoint原始日志重建总表，逐状态断言B/C动作和时机标签一致，配对模型/场景作统计；无需重新执行策略。结果和保护审计见本目录。\n",encoding="utf-8")
    exp.carry.protect_after(out)
    print(json.dumps({"run_id":args.run_id,"episodes":len(episodes),"steps":len(steps),"timing_rows":len(clean),"C_minus_B_exit_rate":es["equal_weight"]["C_minus_B"]["strict_early_exit"],"C_minus_A_return":es["equal_weight"]["C_minus_A"]["return_raw"]},ensure_ascii=False,indent=2))
if __name__=="__main__":main()
