#!/usr/bin/env python3
"""Independent arithmetic and linkage audit of a completed saved run (no env/model calls)."""
import argparse,csv,gzip,json,math
from pathlib import Path

def rows(path, zipped=False):
    op=gzip.open if zipped else open
    with op(path,"rt",newline="",encoding="utf-8") as f:return list(csv.DictReader(f))

def main():
    p=argparse.ArgumentParser();p.add_argument("--run-id",required=True);a=p.parse_args()
    out=Path(__file__).resolve().parents[1]/"outputs"/a.run_id
    eps=rows(out/"full_episode_metrics.csv");steps=rows(out/"full_step_trajectories.csv.gz",True);opps=rows(out/"opportunity_replays.csv")
    by={}
    for x in steps:
        k=(x["group"],int(x["repeat"]),int(x["scenario_episode"]),x["mask_type"]);by.setdefault(k,[]).append(x)
    epchecks=[];maxerr=0.0
    for e in eps:
        k=(e["group"],int(e["repeat"]),int(e["episode"]),e["mask_type"]);ss=by[k]
        reward=sum(float(s["reward_raw"]) for s in ss);msgs=sum(int(s["executed_action"])!=0 for s in ss);n=len(ss)
        err=max(abs(reward-float(e["return_raw"])),abs(msgs-int(e["n_messages"])),abs(n-int(e["steps"])),abs(100*msgs/n-float(e["messages_per_100_steps"])))
        maxerr=max(maxerr,err);epchecks.append(err<1e-8)
    replay_checks=[]
    for x in opps:
        a0=float(x["a0_return_to_end"]);rerr=abs(float(x["a0_delta_vs_wait"]))
        for j in (1,2,3):rerr=max(rerr,abs(float(x[f"a{j}_delta_vs_wait"])-(float(x[f"a{j}_return_to_end"])-a0)))
        replay_checks.append(x["wait_branch_exact_match"]=="True" and x["all_branches_context_P_match"]=="True" and rerr<1e-8)
    model=json.loads((out/"development_rule.json").read_text());features=model["features"];mean=model["fit_mean"];scale=model["fit_scale"];coef=model["coefficients_with_intercept"];threshold=float(model["threshold"])
    rule_checks=[]
    for x in opps:
        fs=[(1.0 if x[k].strip().lower() in ("true","1","1.0") else 0.0) if k=="has_prior_valid_P" else float(x[k]) for k in features]
        score=coef[0]+sum(coef[i+1]*(fs[i]-mean[i])/scale[i] for i in range(len(fs)))
        rule_checks.append(abs(score-float(x["rule_score_frozen"]))<1e-7 and (score>=threshold)==(x["rule_selected"]=="True"))
    prot=json.loads((out/"protection_after.json").read_text())
    result={"run_id":a.run_id,"episode_rows":len(eps),"episode_metrics_recomputed":all(epchecks),"max_episode_arithmetic_error":maxerr,"opportunity_rows":len(opps),"all_wait_and_shared_future_checks":all(replay_checks),"all_frozen_rule_scores_and_selections_recomputed":all(rule_checks),"protected_files_unchanged":prot.get("changed")==[] and prot.get("missing")==[] and prot.get("unchanged_count")==prot.get("protected_count"),"git_index_unchanged":prot.get("git_index_unchanged"),"staged_patch_unchanged":prot.get("staged_patch_unchanged")}
    (out/"independent_audit.json").write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n")
    print(json.dumps(result,ensure_ascii=False,indent=2))
    if not all(result[k] for k in ("episode_metrics_recomputed","all_wait_and_shared_future_checks","all_frozen_rule_scores_and_selections_recomputed","protected_files_unchanged","git_index_unchanged","staged_patch_unchanged")):raise SystemExit(1)
if __name__=="__main__":main()
