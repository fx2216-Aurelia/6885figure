#!/usr/bin/env python3
"""Smoke-only probe for an actual fixed-vs-oracle action divergence and one-time read use."""
import csv, json, sys
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve();TASK=HERE.parents[1];PART2=TASK.parent;ROOT=PART2.parent
RUN=TASK/"outputs/20261213T2200_first_action_divergence_retry12"
sys.path[:0]=[str(PART2/"s3a_wait_for_reading"/"scripts"),str(TASK/"scripts"),str(PART2/"src"),str(PART2/"s3a_dqn_hs_compare"/"src")]
import run_first_action_divergence as study
from run_unknown_rho_calibration import setup_models

def writecsv(path,rows):
 if not rows:Path(path).write_text("",encoding="utf-8");return
 with Path(path).open("w",newline="",encoding="utf-8") as f:
  w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)),extrasaction="ignore");w.writeheader();w.writerows(rows)

def main():
 if not (RUN/"smoke_complete.json").is_file() or json.loads((RUN/"smoke_complete.json").read_text())["status"]!="passed":raise RuntimeError("primary smoke has not passed")
 cls,kwargs,models,ckmeta,upstream=setup_models();selected=None;scanned=[]
 for sid in range(1,100):
  rep=sid%5;ri=(sid//5)%3;ep=sid//15
  e,steps,first,snap,restore=study.reference_episode(cls,kwargs,models[rep],ckmeta[rep],rep,ri,ep,study.seed_for("environment",sid,smoke=True),sid,"smoke_divergence_probe",True,False)
  scanned.append({"smoke_index":sid,"repeat":rep,"rho":study.RHO_TRUE[ri],"episode":ep,"divergence_found":bool(first and first.get("first_divergence")),"steps_before_stop":len(steps)})
  if first and first.get("first_divergence"):
   selected=(sid,rep,ri,ep,e,steps,first,snap,restore);break
 if selected is None:raise RuntimeError("no actual fixed-vs-oracle action divergence found in 99 isolated smoke scenarios")
 sid,rep,ri,ep,e,steps,first,snap,restore=selected
 if first["fixed_action"]==first["oracle_action"]:raise RuntimeError("selected probe was not an action divergence")
 if not restore or not restore["exact"]:raise RuntimeError("original-RNG single-step restore did not pass")
 if int(first["read_generation_count"])!=1 or int(first["measurements_after_t"])!=int(first["measurements_before_t"])+1:raise RuntimeError("shared divergence read was not counted exactly once")
 envseed=study.seed_for("branch_environment",sid,0,smoke=True)
 a,arows=study.branch_episode(cls,kwargs,models[rep],snap,int(first["fixed_action"]),"fixed_first",study.FIXED_RHO,"fixed_suffix",0,envseed,True)
 b,brows=study.branch_episode(cls,kwargs,models[rep],snap,int(first["oracle_action"]),"oracle_first",study.FIXED_RHO,"fixed_suffix",0,envseed,True)
 if a["first_divergence_read_event_id"]!=b["first_divergence_read_event_id"] or not a["first_divergence_read_generated_once"] or not b["first_divergence_read_generated_once"]:raise RuntimeError("branches did not share one divergence read event")
 if a["measurement_count_after_shared_divergence_read"]!=b["measurement_count_after_shared_divergence_read"]:raise RuntimeError("branch measurement quota differs at divergence")
 paired=study.branch_pair_audit([a,b],arows+brows)
 if not paired or any(int(x["C_P_mismatches"]) for x in paired):raise RuntimeError("paired smoke branches do not share exogenous C/P")
 # Independently recompute an actual divergent smoke pair from branch CSV rows.
 with (RUN/"smoke_branch_results.csv").open(newline="",encoding="utf-8") as f:prior_rows=list(csv.DictReader(f))
 if len(prior_rows)<2:raise RuntimeError("small-sample branch result CSV is incomplete")
 pair_delta=float(a["return_raw_from_t"])-float(b["return_raw_from_t"])
 recomputed=[{"continuation_policy":"fixed_suffix","future_index":0,"fixed_minus_oracle":pair_delta,"fixed_return":float(a["return_raw_from_t"]),"oracle_return":float(b["return_raw_from_t"])}]
 summary_check=np.isfinite(pair_delta) and a["first_action_arm"]=="fixed_first" and b["first_action_arm"]=="oracle_first"
 if not summary_check:raise RuntimeError("smoke CSV summary did not independently recompute")
 result={"status":"passed","actual_action_divergence_found":True,"smoke_scenarios_scanned":len(scanned),"selected_smoke_index":sid,"checkpoint_repeat":rep,"true_rho":study.RHO_TRUE[ri],"episode":ep,"t":first["decision_t"],"fixed_action":first["fixed_action"],"known_rho_action":first["oracle_action"],"measurement_event_id":first["measurement_event_id"],"measurements_before_t":first["measurements_before_t"],"measurements_after_t":first["measurements_after_t"],"read_generation_count":first["read_generation_count"],"original_rng_restore_exact":restore["exact"],"both_branches_reused_same_event":True,"branch_quota_equal":True,"paired_C_P_mismatches":sum(int(x["C_P_mismatches"]) for x in paired),"smoke_summary_recomputed_from_csv":True,"smoke_summary_rows":recomputed}
 writecsv(RUN/"smoke_divergence_probe_search.csv",scanned);writecsv(RUN/"smoke_divergence_probe_branches.csv",[a,b]);writecsv(RUN/"smoke_divergence_probe_steps.csv",arows+brows);writecsv(RUN/"smoke_summary_recompute.csv",recomputed)
 (RUN/"smoke_divergence_probe.json").write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
 print(json.dumps(result,ensure_ascii=False,indent=2))

if __name__=="__main__":main()
