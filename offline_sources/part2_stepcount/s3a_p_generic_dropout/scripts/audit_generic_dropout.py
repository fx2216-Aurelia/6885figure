#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Independent CSV-level audit of a completed generic-on-dropout run."""
import argparse,csv,gzip,json,math,collections
from pathlib import Path
import run_generic_dropout as exp

def rows(path,gz=False):
    op=gzip.open if gz else open
    with op(path,"rt",newline="",encoding="utf-8") as f:return list(csv.DictReader(f))
def b(v):return str(v).lower()=="true"
def main():
    ap=argparse.ArgumentParser();ap.add_argument("--run-id",required=True);a=ap.parse_args();out=exp.TASK/"outputs"/a.run_id
    steps=rows(out/"full_step_trajectories.csv.gz",True);eps=rows(out/"full_episode_metrics.csv");diags=rows(out/"timing_diagnostics.csv")
    errors=[]; groupcounts={g:0 for g in exp.GROUPS}; bystep={};byep={}
    for r in steps:
        g=r["group"];key=(int(r["repeat"]),int(r["scenario_episode"]),r["mask_type"],g);groupcounts[g]+=1
        t=int(r["decision_index"]); masked=b(r["mask_applied"]); p=int(r["proposed_action"]); x=int(r["executed_action"])
        if int(r["action"])!=x:errors.append("action_alias_mismatch")
        expected=1 if g==exp.GROUPS[2] and masked and p in (2,3) else p
        if x!=expected:errors.append("execution_mapping")
        if g!=exp.GROUPS[2] and x!=p:errors.append("A_B_changed_action")
        if g in (exp.GROUPS[1],exp.GROUPS[2]):
            src=r["last_valid_source_decision"].strip(); srct=None if src=="" else int(float(src)); p_eff=float(r["P_effective"])
            if masked:
                if srct is not None and srct>=t:errors.append("carry_future_leak")
                expected_p=0.5 if srct is None else float(r["last_valid_source_P"])
                if not math.isclose(p_eff,expected_p,abs_tol=1e-7):errors.append("carry_source_value_mismatch")
            elif srct!=t or not math.isclose(p_eff,float(r["P_original"]),abs_tol=1e-7):errors.append("current_valid_P_mismatch")
        if not math.isclose(float(r["model_input_PH"]),float(r["model_input_P"])*float(r["model_input_H"]),abs_tol=2e-6):errors.append("PH_recompute")
        bystep.setdefault((int(r["repeat"]),int(r["scenario_episode"]),r["mask_type"],t),[]).append(r)
        byep.setdefault(key,[]).append(r)
    common_prefix=0
    for key,rr in bystep.items():
        if len(rr)<2:continue
        if len({r["rng0_state_after_step"] for r in rr})!=1:errors.append("exogenous_rng_mismatch")
        if len({r["diag_P"] for r in rr})!=1:errors.append("environment_P_mismatch")
        if len({r["mask_planned"] for r in rr})!=1:errors.append("mask_mismatch")
        common_prefix+=1
    episode_lookup={(int(r["repeat"]),int(r["episode"]),r["mask_type"],r["group"]):r for r in eps}
    reward_checks=0
    for key,rr in byep.items():
        ep=episode_lookup.get(key)
        if ep is None:errors.append("missing_episode_row");continue
        reward=sum(float(r["reward_raw"]) for r in rr);msgs=sum(int(r["executed_action"])!=0 for r in rr)
        wrong=[r for r in rr if (int(r["executed_action"])==2 and int(r["diag_true_C"])==1) or (int(r["executed_action"])==3 and int(r["diag_true_C"])==0)]
        wm=sum(b(r["mask_applied"]) for r in wrong);wv=len(wrong)-wm
        if not math.isclose(reward,float(ep["return_raw"]),abs_tol=1e-7):errors.append("reward_recompute")
        if msgs!=int(ep["n_messages"]):errors.append("message_recompute")
        if len(rr)!=int(ep["steps"]):errors.append("length_recompute")
        if len(wrong)!=int(ep["wrong_custom_count"]) or wm!=int(ep["wrong_custom_masked"]) or wv!=int(ep["wrong_custom_valid"]):errors.append("wrong_custom_recompute")
        if key[-1]==exp.GROUPS[2] and wm!=0:errors.append("C_masked_wrong_custom_nonzero")
        end=rr[-1];dis="disengagement" in str(end["termination_reasons"])
        if b(ep["strict_early_exit"])!=(dis and len(rr)<51):errors.append("strict_exit_recompute")
        if b(ep["disengagement_at_step51"])!=(dis and len(rr)==51):errors.append("step51_exit_recompute")
        reward_checks+=1
    diagkeys={}
    for d in diags:
        k=d["state_key"];diagkeys.setdefault(k,{})[d["group"]]=d
    cf_checks=0
    for k,q in diagkeys.items():
        if set(q)!=set(exp.GROUPS):errors.append("timing_group_denominator");continue
        a0,bb,cc=(q[g] for g in exp.GROUPS)
        if bb["P_effective"]!=cc["P_effective"] or bb["PH_effective"]!=cc["PH_effective"] or bb["proposed_action"]!=cc["proposed_action"]:errors.append("B_C_input_or_proposal")
        if bb["timing_status"]!=cc["timing_status"] or bb["missed"]!=cc["missed"] or bb["over_early"]!=cc["over_early"]:errors.append("B_C_timing_label")
        if len({d["counterfactual_seed_base"] for d in q.values()})!=1:errors.append("counterfactual_not_shared")
        for col in ("action1_delta_mean","action1_delta_ci_low","action1_delta_ci_high","action2_delta_mean","action2_delta_ci_low","action2_delta_ci_high","action3_delta_mean","action3_delta_ci_low","action3_delta_ci_high"):
            if len({d[col] for d in q.values()})!=1:errors.append("counterfactual_value_mismatch")
        cf_checks+=1
    if len(eps)!=1800 or any(sum(x["group"]==g for x in eps)!=600 for g in exp.GROUPS):errors.append("row_counts")
    protection=json.loads((out/"protection_after.json").read_text(encoding="utf-8"))
    if protection["changed"] or protection["missing"] or not protection["git_index_unchanged"] or not protection["staged_patch_unchanged"]:errors.append("protection_failure")
    result={"run_id":a.run_id,"step_rows":len(steps),"episode_rows":len(eps),"timing_rows":len(diags),"step_rows_by_group":groupcounts,"multi_group_step_rows_checked":common_prefix,"episode_reward_action_exit_recomputations":reward_checks,"shared_counterfactual_states_checked":cf_checks,"assertions_passed":not errors,"error_count":len(errors),"errors":dict(collections.Counter(errors)),"protected_files_unchanged":protection["unchanged_count"],"git_index_unchanged":protection["git_index_unchanged"],"staged_patch_unchanged":protection["staged_patch_unchanged"]}
    exp.writej(out/"independent_audit.json",result)
    if errors:raise SystemExit(json.dumps(result,ensure_ascii=False,indent=2))
    print(json.dumps(result,ensure_ascii=False,indent=2))
if __name__=="__main__":main()
