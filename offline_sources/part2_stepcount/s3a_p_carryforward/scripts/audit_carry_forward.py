#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Independent audit of the saved paired carry-forward outputs; no model inference."""
import csv
import gzip
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve(); TASK=HERE.parents[1]; PART2=TASK.parent; ROOT=PART2.parent
sys.path.insert(0,str(PART2/"s3a_missingness_timing"/"scripts"))
import run_missingness_timing as base


def f(v): return float(v)
def b(v): return str(v).lower()=="true"
def read_csv(path):
    with Path(path).open(newline="",encoding="utf-8") as stream: return list(csv.DictReader(stream))


def audit(out):
    out=Path(out)
    ep_rows=read_csv(out/"full_episode_metrics.csv")
    with gzip.open(out/"full_step_trajectories.csv.gz","rt",encoding="utf-8",newline="") as stream: step_rows=list(csv.DictReader(stream))
    diag=read_csv(out/"timing_diagnostics.csv")
    summary=json.loads((out/"summary.json").read_text(encoding="utf-8"))
    config=json.loads((out/"config_snapshot.json").read_text(encoding="utf-8"))
    episode_key=lambda r:(int(r["repeat"]),int(r["episode"]),r["mask_type"],r["imputation"])
    step_key=lambda r:(int(r["repeat"]),int(r.get("scenario_episode",r["episode"])),r["mask_type"],r["imputation"])
    by_group=defaultdict(list)
    for row in step_rows: by_group[step_key(row)].append(row)
    for rows in by_group.values(): rows.sort(key=lambda r:int(r["decision_index"]))
    failures=[]; checked_policy_rows=0; paired_groups=0; paired_exogenous=0
    # Independently reconstruct each fill from chronological, unmasked input rows.
    for key,rows in by_group.items():
        strategy=key[3]; latest=None; latest_t=None
        for row in rows:
            t=int(row["decision_index"]); masked=b(row["mask_applied"]); raw=f(row["P_original"]); effective=f(row["P_effective"])
            if strategy=="carry_forward":
                expected=(0.5 if latest is None else latest) if masked else raw
                expected_source=(latest_t if masked else (t if not masked else None))
                expected_source_p=(latest if masked else raw)
            else:
                expected=0.5 if masked else raw; expected_source=None; expected_source_p=None
            if not math.isclose(effective,expected,abs_tol=1e-7): failures.append(f"fill value mismatch {key} t={t}")
            if not math.isclose(f(row["model_input_PH"]),effective*f(row["model_input_H"]),abs_tol=2e-6): failures.append(f"PH mismatch {key} t={t}")
            source=row["last_valid_source_decision"]
            source=None if source in ("","None") else int(float(source))
            if source!=expected_source: failures.append(f"source index mismatch {key} t={t}: {source} != {expected_source}")
            source_p=row["last_valid_source_P"]
            if expected_source_p is None:
                if source_p not in ("","None"): failures.append(f"unexpected source value {key} t={t}")
            elif source_p in ("","None"):
                failures.append(f"missing source value {key} t={t} strategy={strategy} masked={masked} expected={expected_source_p}")
            elif not math.isclose(f(source_p),expected_source_p,abs_tol=1e-7): failures.append(f"source value mismatch {key} t={t}")
            if masked and strategy=="carry_forward" and source is not None and source>=t: failures.append(f"non-prior carry source {key} t={t}")
            if not masked and strategy=="carry_forward": latest,latest_t=raw,t
            checked_policy_rows+=1

    # Same episode, same mask type: compare the common prefix across both fills.
    for repeat in range(10):
      for episode in range(30):
       for mode in ("random","activity_concentrated"):
        fixed=by_group.get((repeat,episode,mode,"fixed_0_5"),[]); carry=by_group.get((repeat,episode,mode,"carry_forward"),[])
        if not fixed or not carry: failures.append(f"missing full-loop pair r{repeat} e{episode} {mode}"); continue
        if fixed[0]["env_seed"]!=carry[0]["env_seed"]: failures.append(f"seed pair mismatch r{repeat} e{episode} {mode}")
        for a,c in zip(fixed,carry):
            for field in ("mask_applied","diag_true_C","rng0_state_after_step"):
                if a[field]!=c[field]: failures.append(f"paired mask/environment mismatch r{repeat} e{episode} {mode} t={a['decision_index']} field={field}")
            for field in ("diag_P","P_original"):
                if not math.isclose(f(a[field]),f(c[field]),abs_tol=1e-12): failures.append(f"paired P mismatch r{repeat} e{episode} {mode}")
            paired_exogenous+=1
        paired_groups+=1

    # Verify all four closed-loop variants share exogenous streams on their common prefix.
    for repeat in range(10):
      for episode in range(30):
       keys=[(repeat,episode,m,s) for m in ("random","activity_concentrated") for s in ("fixed_0_5","carry_forward")]
       groups=[by_group.get(k,[]) for k in keys]
       if not all(groups): continue
       for t in range(min(map(len,groups))):
        signature={(g[t]["diag_true_C"],g[t]["rng0_state_after_step"],g[t]["diag_P"]) for g in groups}
        if len(signature)!=1: failures.append(f"four-way exogenous stream mismatch r{repeat} e{episode} t={t}")

    # Reconstruct masks and last-observed history on the common reference states.
    snapshots={}
    with gzip.open(out/"reference_snapshots.jsonl.gz","rt",encoding="utf-8") as stream:
        for line in stream:
            s=json.loads(line); snapshots[(int(s["repeat"]),int(s["episode"]))]=snapshots.get((int(s["repeat"]),int(s["episode"])),[])+[s]
    for rows in snapshots.values(): rows.sort(key=lambda s:int(s["decision_index"]))
    config_for_masks={"missingness":{"planned_decision_points_per_episode":51,"K":10},"formal":{
      "mask_random_seed":config["formal"]["random_mask_seed"],"mask_activity_seed":config["formal"]["activity_mask_seed"],
      "mask_fallback_seed":config["formal"]["activity_fallback_seed"]}}
    base_cfg=json.loads((PART2/"configs/s3a.json").read_text(encoding="utf-8"))
    env_class=base.import_env_class(base_cfg["upstream"])
    env_kwargs=base.condition_kwargs(base_cfg,"P_medium_noise")
    diag_by=defaultdict(list)
    for row in diag: diag_by[(int(row["repeat"]),int(row["episode"]),row["mask_type"],row["state_key"])].append(row)
    for (repeat,episode),snaps in snapshots.items():
        activity,_,_=base.make_activity_timeline(env_class,env_kwargs,210000000+100*repeat+episode)
        if [int(s["C"]) for s in snaps]!=activity[:len(snaps)]: failures.append(f"snapshot activity timeline mismatch r{repeat} e{episode}")
        masks=base.build_masks(activity,config_for_masks,repeat,episode)
        for mode,mkey in (("random","B"),("activity_concentrated","C")):
            latest=None; latest_t=None
            for t,snap in enumerate(snaps):
                if not bool(masks[mkey][t]): latest=float(snap["obs"][0]); latest_t=t; continue
                state=f"r{repeat}-e{episode}-t{t}"; rows=diag_by.get((repeat,episode,mode,state),[])
                if len(rows)!=2: failures.append(f"reference masked state pair incomplete {state} {mode}"); continue
                by_strategy={r["imputation"]:r for r in rows}
                fixed,carry=by_strategy["fixed_0_5"],by_strategy["carry_forward"]
                expected=0.5 if latest is None else latest
                if not math.isclose(f(fixed["P_effective"]),0.5,abs_tol=1e-7): failures.append(f"fixed reference fill mismatch {state}")
                if not math.isclose(f(carry["P_effective"]),expected,abs_tol=1e-7): failures.append(f"carry reference fill mismatch {state}")
                if (None if carry["last_valid_source_decision"] in ("","None") else int(float(carry["last_valid_source_decision"])))!=latest_t:
                    failures.append(f"carry reference source index mismatch {state}")
                if not math.isclose(f(fixed["P_original"]),float(snap["P"]),abs_tol=2e-7): failures.append(f"snapshot/raw P mismatch {state}")
                for field in ("action1_delta_mean","action2_delta_mean","action3_delta_mean","action1_delta_ci_low","action2_delta_ci_low","action3_delta_ci_low",
                              "action1_delta_ci_high","action2_delta_ci_high","action3_delta_ci_high","wait_return_mean","send1_return_mean","send2_return_mean","send3_return_mean"):
                    if fixed[field]!=carry[field]: failures.append(f"counterfactual replay differs across fills {state} {field}")

    # Episode-table accounting against step-level action/reward logs.
    ep_map={episode_key(r):r for r in ep_rows}
    for key,rows in by_group.items():
        ep=ep_map.get(key)
        if ep is None: failures.append(f"episode summary missing {key}"); continue
        rsum=sum(f(r["reward_raw"]) for r in rows); messages=sum(int(r["action"])!=0 for r in rows)
        if not math.isclose(rsum,f(ep["return_raw"]),abs_tol=1e-7): failures.append(f"reward sum mismatch {key}")
        if messages!=int(ep["n_messages"]) or len(rows)!=int(ep["steps"]): failures.append(f"episode counts mismatch {key}")
    if len(ep_rows)!=1200 or len(by_group)!=1200: failures.append("expected 1200 unique paired episodes")
    for (r,e,m,state),rows in diag_by.items():
        if len(rows)!=2 or {x["imputation"] for x in rows}!={"fixed_0_5","carry_forward"}: failures.append(f"timing pair incomplete {state} {m}")
    result={"status":"passed" if not failures else "failed","failure_count":len(failures),"failures":failures[:100],
      "checked_policy_step_rows":checked_policy_rows,"paired_episode_groups":paired_groups,"paired_exogenous_common_prefix_steps":paired_exogenous,
      "reference_snapshots":sum(len(v) for v in snapshots.values()),"timing_shared_state_pairs":len(diag_by),
      "episode_summary_rows":len(ep_rows),"full_step_rows":len(step_rows),"counterfactual_outputs_shared_across_fills":True}
    (out/"independent_audit.json").write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(result,ensure_ascii=False,indent=2))
    if failures: raise SystemExit(1)


if __name__=="__main__":
    if len(sys.argv)!=2: raise SystemExit("usage: audit_carry_forward.py <run-id>")
    audit(TASK/"outputs"/sys.argv[1])
