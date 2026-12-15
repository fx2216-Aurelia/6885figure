#!/usr/bin/env python3
"""Independent arithmetic, pairing and frozen-rule audit of a saved long-gap run."""
import argparse,csv,gzip,json,math
from pathlib import Path

def load(path,gz=False):
    op=gzip.open if gz else open
    with op(path,"rt",newline="",encoding="utf-8") as f:return list(csv.DictReader(f))
def bval(x):return str(x).strip().lower() in ("1","1.0","true")
def score(features,m):
    mu=m["fit_mean"];sc=m["fit_scale"];co=m["coefficients_with_intercept"]
    return co[0]+sum(co[i+1]*(float(features[i])-mu[i])/sc[i] for i in range(len(features)))
def binfor(s):
    s=int(s)
    return "1-2" if 1<=s<=2 else "3-4" if 3<=s<=4 else "5-7" if 5<=s<=7 else "8-10" if 8<=s<=10 else "outside"
def main():
    ap=argparse.ArgumentParser();ap.add_argument("--run-id",required=True);a=ap.parse_args();out=Path(__file__).resolve().parents[1]/"outputs"/a.run_id
    eps=load(out/"formal_episodes.csv");steps=load(out/"formal_steps.csv.gz",True);opps=load(out/"A_wait_opportunity_replays.csv");checks=load(out/"formal_replay_checks.csv")
    previous=json.load(open(out/"previous_frozen_rule.json"));new=json.load(open(out/"new_frozen_rule.json"));prot=json.load(open(out/"protection_after.json"))
    by={}
    for x in steps:by.setdefault((int(x["repeat"]),int(x["scenario_episode"]),x["mask_type"],x["group"]),[]).append(x)
    epmap={(int(x["repeat"]),int(x["episode"]),x["mask_type"],x["group"]):x for x in eps}
    episode_ok=len(eps)==1800 and len(epmap)==len(eps)
    max_metric_error=0.0
    for e in eps:
        ss=by[(int(e["repeat"]),int(e["episode"]),e["mask_type"],e["group"])]
        err=max(abs(sum(float(x["reward_raw"]) for x in ss)-float(e["return_raw"])),abs(len(ss)-int(e["steps"])),abs(sum(int(x["executed_action"])!=0 for x in ss)-int(e["n_messages"])))
        max_metric_error=max(max_metric_error,err)
    streams_ok=True;mask_ok=True;gate_ok=True;rule_ok=True;score_max_error=0.0;strat_counts={g:0 for g in ("A_wait","B_previous_rule","C_long_gap_rule")}
    for rep in range(10):
      for ep in range(30):
       for mode in ("random","activity_concentrated"):
        gs={g:by[(rep,ep,mode,g)] for g in strat_counts};maps={g:{int(x["decision_index"]):x for x in arr} for g,arr in gs.items()}
        common=set(maps["A_wait"]) & set(maps["B_previous_rule"]) & set(maps["C_long_gap_rule"])
        if not common:streams_ok=False
        for t in common:
            arow=maps["A_wait"][t]
            for g in ("B_previous_rule","C_long_gap_rule"):
                x=maps[g][t]
                if arow["diag_true_C"]!=x["diag_true_C"] or arow["diag_P"]!=x["diag_P"]:streams_ok=False
                if arow["mask_applied"]!=x["mask_applied"]:mask_ok=False
            if bval(arow["mask_applied"]) and int(arow["executed_action"])!=0:gate_ok=False
        for g in ("B_previous_rule","C_long_gap_rule"):
            for x in gs[g]:
                if not bval(x["mask_applied"]):continue
                feats=json.loads(x["rule_features"]);s=score(feats,previous if g.startswith("B") else new)
                score_max_error=max(score_max_error,abs(s-float(x["rule_score"])))
                if g.startswith("B"):
                    send=s>=float(previous["threshold"])
                else:
                    d=new["bin_thresholds"].get(binfor(feats[0]),{"mode":"always_wait"});send=d["mode"]=="threshold" and s>=float(d["threshold"])
                if int(x["proposed_action"])!=int(send) or int(x["executed_action"])!=int(send):rule_ok=False
                strat_counts[g]+=int(send)
    replay_ok=bool(checks) and len(checks)==600 and all(bval(x["all_wait_exact"]) and bval(x["all_external_context_P_mask_match"]) for x in checks)
    devchecks=json.load(open(out/"development_freeze.json"));dev_ok=devchecks["all_dev_wait_replays_exact"] and devchecks["all_dev_context_P_mask_match"] and devchecks["thresholds_frozen_before_formal"]
    op_ok=len(opps)==5976 and all(bval(x["wait_exact"]) and bval(x["all_context_P_masks_match"]) for x in opps)
    cformal_selected=sum(bval(x["C_selected"]) for x in opps);bformal_selected=sum(bval(x["B_selected"]) for x in opps)
    result={"run_id":a.run_id,"episode_rows":len(eps),"episode_metrics_recompute_max_error":max_metric_error,"all_formal_episodes_present":episode_ok,"paired_external_C_P_streams_equal_on_shared_decisions":streams_ok,"planned_masks_equal":mask_ok,"A_wait_gate_correct":gate_ok,"B_C_scores_and_actions_recomputed":rule_ok,"max_rule_score_error":score_max_error,"A_wait_full_replay_exact_and_shared_future":op_ok,"formal_replay_check_rows":len(checks),"development_freeze_checks_pass":dev_ok,"C_formal_selected_common_states":cformal_selected,"B_formal_selected_common_states":bformal_selected,"protected_files_unchanged":not prot["changed"] and not prot["missing"] and prot["unchanged_count"]==prot["protected_count"],"git_index_unchanged":prot["git_index_unchanged"],"staged_patch_unchanged":prot["staged_patch_unchanged"]}
    (out/"independent_audit.json").write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n",encoding="utf-8");print(json.dumps(result,ensure_ascii=False,indent=2))
    if not all((episode_ok,max_metric_error<1e-8,streams_ok,mask_ok,gate_ok,rule_ok,score_max_error<1e-8,replay_ok,op_ok,dev_ok,result["protected_files_unchanged"],prot["git_index_unchanged"],prot["staged_patch_unchanged"])):raise SystemExit(1)
if __name__=="__main__":main()
