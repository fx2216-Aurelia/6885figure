#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Aggregate completed dropout-wait checkpoint progress; does not rerun environments."""
import argparse,csv,gzip,json,shutil
from pathlib import Path
import run_dropout_wait as exp

def load_csv(p,gz=False):
    op=gzip.open if gz else open
    with op(p,"rt",newline="",encoding="utf-8") as f:return list(csv.DictReader(f))
def num_fields(rows,ints=(),floats=(),bools=()):
    for r in rows:
      for k in ints:
       if r.get(k) not in (None,""):r[k]=int(float(r[k]))
      for k in floats:
       if r.get(k) not in (None,""):r[k]=float(r[k])
      for k in bools:
       if k in r:r[k]=str(r[k]).strip().lower() in ("true","1","1.0")
    return rows
def rebuild_opportunity_summary(out):
    opps=[]
    for r in range(10):opps+=load_csv(out/"checkpoint_progress"/f"r{r:02d}_opportunities.csv")
    opps=num_fields(opps,ints=("carry_DQN_proposal_diagnostic",),floats=("a1_delta_vs_wait","a2_delta_vs_wait","a3_delta_vs_wait"),bools=("generic_opportunity","tailored_opportunity","carry_proposal_custom_beneficial_diagnostic","carry_proposal_custom_matches_best_diagnostic","rule_selected"))
    result=[]
    for mode in ("random","activity_concentrated","equal_weight"):
      pool=[x for x in opps if x["mask_type"] in (("random","activity_concentrated") if mode=="equal_weight" else (mode,))]
      custom=[x for x in pool if x["carry_DQN_proposal_diagnostic"] in (2,3)]
      n=max(len(pool),1);cn=max(len(custom),1)
      result.append({"mask_type":mode,"n_wait_masked_states":len(pool),"generic_opportunity_count":sum(x["generic_opportunity"] for x in pool),"generic_opportunity_rate":sum(x["generic_opportunity"] for x in pool)/n,"tailored_opportunity_count":sum(x["tailored_opportunity"] for x in pool),"tailored_opportunity_rate":sum(x["tailored_opportunity"] for x in pool)/n,"generic_mean_delta":sum(x["a1_delta_vs_wait"] for x in pool)/n,"best_custom_mean_delta":sum(max(x["a2_delta_vs_wait"],x["a3_delta_vs_wait"]) for x in pool)/n,"carry_custom_proposal_count":len(custom),"carry_custom_proposal_beneficial_count":sum(x["carry_proposal_custom_beneficial_diagnostic"] for x in custom),"carry_custom_proposal_beneficial_rate":sum(x["carry_proposal_custom_beneficial_diagnostic"] for x in custom)/cn,"carry_custom_proposal_matches_best_count":sum(x["carry_proposal_custom_matches_best_diagnostic"] for x in custom),"carry_custom_proposal_matches_best_rate":sum(x["carry_proposal_custom_matches_best_diagnostic"] for x in custom)/cn})
    return result
def write_all(out,run,refresh=False):
    if (out/"summary.json").exists():
      if not refresh:raise SystemExit("refusing to overwrite finalized run")
      summary=json.loads((out/"summary.json").read_text(encoding="utf-8"));examples=json.loads((out/"examples.json").read_text(encoding="utf-8"))
      oppsummary=rebuild_opportunity_summary(out);summary["opportunity_summary"]=oppsummary
      raw_opps=[]
      for r in range(10):raw_opps+=load_csv(out/"checkpoint_progress"/f"r{r:02d}_opportunities.csv")
      raw_opps=num_fields(raw_opps,ints=("repeat","episode","env_seed","decision_index","carry_DQN_proposal_diagnostic","best_custom_action_diagnostic","a0_steps_to_end","a1_steps_to_end","a2_steps_to_end","a3_steps_to_end"),floats=("P_raw_hidden","last_valid_P","last_valid_age","missing_streak","recent_messages_5","a0_return_to_end","a1_return_to_end","a2_return_to_end","a3_return_to_end","a0_delta_vs_wait","a1_delta_vs_wait","a2_delta_vs_wait","a3_delta_vs_wait","a0_five_step_delta_vs_wait","a1_five_step_delta_vs_wait","a2_five_step_delta_vs_wait","a3_five_step_delta_vs_wait"),bools=("has_prior_valid_P","wait_branch_exact_match","all_branches_context_P_match","a0_terminated","a1_terminated","a2_terminated","a3_terminated","generic_opportunity","tailored_opportunity","carry_proposal_custom_beneficial_diagnostic","carry_proposal_custom_matches_best_diagnostic","rule_selected"))
      for x in raw_opps:
       try:x["rule_score_frozen"]=float(x["rule_score_frozen"])
       except (KeyError,ValueError):x["rule_score_frozen"]=None
      exp.writecsv(out/"opportunity_replays.csv",raw_opps)
      exp.writej(out/"summary.json",summary);exp.writecsv(out/"opportunity_summary.csv",oppsummary)
      rulesummary=summary["rule_opportunity_summary"]
      (out/"REPORT.md").write_text(exp.make_report(run,summary,summary["formal_comparison"],summary["rule_full_episode_comparison"],oppsummary,rulesummary,examples["rule_selected_positive"],examples["hindsight_positive_not_selected"]),encoding="utf-8")
      audit=Path(__file__).with_name("audit_saved_run.py")
      for name,src in (("executed_run_dropout_wait.py",exp.HERE),("executed_finalize_dropout_wait.py",Path(__file__)),("executed_audit_saved_run.py",audit)):shutil.copyfile(src,out/name)
      manifest=json.loads((out/"source_manifest.json").read_text(encoding="utf-8"))
      for name in ("executed_run_dropout_wait.py","executed_finalize_dropout_wait.py","executed_audit_saved_run.py"):manifest[str((out/name).relative_to(exp.ROOT))]=exp.base.sha256_of_file(out/name)
      manifest[str(exp.HERE.relative_to(exp.ROOT))]=exp.base.sha256_of_file(exp.HERE);manifest[str(Path(__file__).relative_to(exp.ROOT))]=exp.base.sha256_of_file(Path(__file__));manifest[str(audit.relative_to(exp.ROOT))]=exp.base.sha256_of_file(audit)
      exp.writej(out/"source_manifest.json",manifest);exp.protect_after(out);return
    prog=out/"checkpoint_progress";episodes=[];steps=[];opps=[];rsteps=[];rdiag=[];rrandom=[];snaplines=[]
    for r in range(10):
      prefix=f"r{r:02d}_"
      episodes+=load_csv(prog/f"{prefix}episodes.csv")
      steps+=load_csv(prog/f"{prefix}steps.csv.gz",True)
      opps+=load_csv(prog/f"{prefix}opportunities.csv")
      rsteps+=load_csv(prog/f"{prefix}replay_steps.csv.gz",True)
      rdiag+=load_csv(prog/f"{prefix}rule_diagnostics.csv")
      rrandom+=load_csv(prog/f"{prefix}rule_random.csv")
      with gzip.open(prog/f"{prefix}snapshots.jsonl.gz","rt",encoding="utf-8") as f:snaplines.extend(x.rstrip("\n") for x in f)
    eps=num_fields(episodes,ints=("repeat","episode","env_seed","steps","wrong_custom_count","wrong_custom_masked","wrong_custom_valid","n_messages","n_action0","n_action1","n_action2","n_action3","planned_K","planned_T"),floats=("return_raw","messages_per_100_steps"),bools=("strict_early_exit","disengaged_at_step51","all_rows_have_full_rng_trace"))
    opps=num_fields(opps,ints=("repeat","episode","env_seed","decision_index","carry_DQN_proposal_diagnostic","best_custom_action_diagnostic","a0_steps_to_end","a1_steps_to_end","a2_steps_to_end","a3_steps_to_end"),floats=tuple(["P_raw_hidden","last_valid_P","last_valid_age","missing_streak","recent_messages_5","a0_return_to_end","a1_return_to_end","a2_return_to_end","a3_return_to_end","a0_delta_vs_wait","a1_delta_vs_wait","a2_delta_vs_wait","a3_delta_vs_wait","a0_five_step_delta_vs_wait","a1_five_step_delta_vs_wait","a2_five_step_delta_vs_wait","a3_five_step_delta_vs_wait"]),bools=("has_prior_valid_P","wait_branch_exact_match","all_branches_context_P_match","a0_terminated","a1_terminated","a2_terminated","a3_terminated","generic_opportunity","tailored_opportunity","carry_proposal_custom_beneficial_diagnostic","carry_proposal_custom_matches_best_diagnostic","rule_selected"))
    for x in opps:
      try:x["rule_score_frozen"]=float(x["rule_score_frozen"])
      except (KeyError,ValueError):x["rule_score_frozen"]=None
    rrdiag=num_fields(rdiag,ints=("repeat","episode","decision_index","streak","recent_messages_5"),floats=("score","threshold","generic_delta_to_end","last_valid_P","last_valid_age"),bools=("selected",))
    rrandom=num_fields(rrandom,ints=("repeat","episode","selected_n","random_seed"),floats=("rule_mean_generic_delta","rule_total_generic_delta","random_same_n_mean_generic_delta","random_same_n_total_generic_delta"))
    if len(eps)!=2400:raise RuntimeError(f"expected 2400 episode rows, got {len(eps)}")
    threes=[x for x in eps if x["group"]!="visible_score_rule"]
    cp,comp=exp.summarize_pairs(threes,[("wait_on_missing","fixed_0_5","wait_minus_fixed_0_5")],exp.BASE_METRICS)
    ruleeps=[x for x in eps if x["group"] in ("wait_on_missing","visible_score_rule")]
    rcp,rcomp=exp.summarize_pairs(ruleeps,[("visible_score_rule","wait_on_missing","rule_minus_wait")],exp.BASE_METRICS)
    oppsummary=[];rulesummary=[]
    for mode,_ in (*exp.MODES,("equal_weight",None)):
      pool=[x for x in opps if x["mask_type"]==mode] if mode!="equal_weight" else [x for x in opps if x["mask_type"] in ("random","activity_concentrated")]
      customprop=[x for x in pool if int(x["carry_DQN_proposal_diagnostic"]) in (2,3)]
      oppsummary.append({"mask_type":mode,"n_wait_masked_states":len(pool),"generic_opportunity_count":sum(bool(x["generic_opportunity"]) for x in pool),"generic_opportunity_rate":sum(bool(x["generic_opportunity"]) for x in pool)/max(len(pool),1),"tailored_opportunity_count":sum(bool(x["tailored_opportunity"]) for x in pool),"tailored_opportunity_rate":sum(bool(x["tailored_opportunity"]) for x in pool)/max(len(pool),1),"generic_mean_delta":sum(float(x["a1_delta_vs_wait"]) for x in pool)/max(len(pool),1),"best_custom_mean_delta":sum(max(float(x["a2_delta_vs_wait"]),float(x["a3_delta_vs_wait"])) for x in pool)/max(len(pool),1),"carry_custom_proposal_count":len(customprop),"carry_custom_proposal_beneficial_count":sum(bool(x["carry_proposal_custom_beneficial_diagnostic"]) for x in customprop),"carry_custom_proposal_beneficial_rate":sum(bool(x["carry_proposal_custom_beneficial_diagnostic"]) for x in customprop)/max(len(customprop),1),"carry_custom_proposal_matches_best_count":sum(bool(x["carry_proposal_custom_matches_best_diagnostic"]) for x in customprop),"carry_custom_proposal_matches_best_rate":sum(bool(x["carry_proposal_custom_matches_best_diagnostic"]) for x in customprop)/max(len(customprop),1)})
      chosen=[x for x in opps if x["rule_selected"] and (mode=="equal_weight" or x["mask_type"]==mode)]
      rp=[x for x in rrandom if mode=="equal_weight" or x["mask_type"]==mode]
      gains=[float(x["a1_delta_vs_wait"]) for x in chosen]
      rn=sum(int(x["selected_n"]) for x in rp);rt=sum(float(x["random_same_n_total_generic_delta"]) for x in rp)
      rulesummary.append({"mask_type":mode,"selected_states":len(chosen),"available_masked_states":len(pool),"selected_mean_generic_delta_to_end":sum(gains)/len(gains) if gains else None,"selected_positive_fraction":sum(x>0 for x in gains)/len(gains) if gains else None,"matched_count_random_mean_generic_delta":rt/rn if rn else None,"matched_count_random_total_generic_delta":rt,"matched_count_random_selected_n":rn})
    chosen_ex=next((x for x in opps if x["rule_selected"] and float(x["a1_delta_vs_wait"])>0),None)
    hindsight=next((x for x in opps if not x["rule_selected"] and float(x["a1_delta_vs_wait"])>0),None)
    exp.writegz(out/"full_step_trajectories.csv.gz",steps);exp.writecsv(out/"full_episode_metrics.csv",eps);exp.writecsv(out/"opportunity_replays.csv",opps);exp.writegz(out/"opportunity_replay_steps.csv.gz",rsteps)
    exp.writecsv(out/"checkpoint_paired_comparisons.csv",cp+rcp);exp.writecsv(out/"rule_selected_opportunities.csv",rdiag);exp.writecsv(out/"rule_equal_count_random_control.csv",rrandom);exp.writecsv(out/"opportunity_summary.csv",oppsummary);exp.writecsv(out/"rule_opportunity_summary.csv",rulesummary)
    with gzip.open(out/"reference_wait_snapshots.jsonl.gz","wt",encoding="utf-8") as f:f.write("\n".join(snaplines)+"\n")
    exp.writej(out/"examples.json",{"rule_selected_positive":chosen_ex,"hindsight_positive_not_selected":hindsight,"selection_order":"repeat, episode, mask mode, decision index"})
    summary={"run_id":run,"episode_count":len(eps),"step_count":len(steps),"opportunity_state_count":len(opps),"replay_branch_count":4*len(opps),"replay_step_count":len(rsteps),"wait_exact_check_count":sum(bool(x["wait_branch_exact_match"]) for x in opps),"all_counterfactual_C_P_and_mask_match":all(bool(x["all_branches_context_P_match"]) for x in opps),"rule_model":exp.readj(out/"development_rule.json"),"formal_comparison":comp,"rule_full_episode_comparison":rcomp,"opportunity_summary":oppsummary,"rule_opportunity_summary":rulesummary,"checkpoint_progress_files":10}
    exp.writej(out/"summary.json",summary)
    sourcefiles=[exp.CFG,exp.HERE,Path(__file__),exp.TASK/"docs/DROPOUT_WAIT_SPEC.md",exp.GENERIC/"scripts/run_generic_dropout.py",exp.GENERIC/"scripts/finalize_existing_run.py",exp.PART2/"s3a_missingness_timing/scripts/run_missingness_timing.py",exp.S3A_CFG,exp.PART2/"upstream/StepCountJITAI/StepCountJITAI/envs.py",exp.S3A_RUN/"registration.json",*sorted(exp.CKPTS.glob("dqn_r*.zip"))]
    manifest={str(p.relative_to(exp.ROOT)):exp.base.sha256_of_file(p) for p in sourcefiles if p.is_file()};exp.writej(out/"source_manifest.json",manifest)
    (out/"REPORT.md").write_text(exp.make_report(run,summary,comp,rcomp,oppsummary,rulesummary,chosen_ex,hindsight),encoding="utf-8")
    (out/"STAGE_REPORTS.md").write_text("# 分阶段报告\n\n## 1. 来源与保护核对\n确认并复用 S3A `P_medium_noise` 注册环境、动作编号、十个冻结 DQN checkpoint，以及上一轮掩码算法。保护哈希和 Git 暂存基线见 protection_before/after。\n\n## 2. 快照、回放和开发评分规则\n快照保存完整模拟状态、两条 RNG、当时观察历史及关联的完整 C/P/缺失序列。等待分支逐行核对原轨迹；四种强制首步后继续断线等待/有效时冻结 DQN。规则拟合与阈值选择使用互不重叠的开发种子。\n\n## 3. 正式闭环配对运行\n十个 checkpoint、每个30个新场景、随机与activity-proxy集中掩码，保存三组主对照和独立评分规则诊断。\n\n## 4. 汇总与限制\n从checkpoint分块原始输出生成配对区间与机会摘要。固定未来的单状态差仅作场景级回放结果；不宣称真人效果。\n",encoding="utf-8")
    exp.protect_after(out)
def main():
    p=argparse.ArgumentParser();p.add_argument("--run-id",required=True);p.add_argument("--refresh-report",action="store_true");a=p.parse_args();out=exp.TASK/"outputs"/a.run_id
    if not out.is_dir() or not (out/"checkpoint_progress").is_dir():raise SystemExit("completed checkpoint progress missing")
    write_all(out,a.run_id,a.refresh_report)
    print(json.dumps({"run_id":a.run_id,"episodes":2400,"opportunities":len(load_csv(out/"opportunity_replays.csv")),"summary":exp.readj(out/"summary.json")["formal_comparison"]["equal_weight"]["wait_minus_fixed_0_5"]["return_raw"]},ensure_ascii=False,indent=2,default=exp.gd.carry.json_default))
if __name__=="__main__":main()
