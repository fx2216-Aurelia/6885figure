#!/usr/bin/env python3
"""Stage runner for the frozen cross-budget experiment."""
from __future__ import annotations
import argparse,json,time,hashlib,platform,sys
from pathlib import Path
import numpy as np
import experiment as x

RUN=x.RUN

def write_phase_json(name,obj):
    p=RUN/name
    if p.exists():raise FileExistsError(p)
    x.writej(p,obj)

def smoke(attempt):
    models,gates=x.load_models();cls,kwargs,_=x.load_env_class_and_kwargs()
    out=x.smoke_phase(attempt,models,gates,cls,kwargs)
    # Independent tiny paired data path: both active methods have zero measurement quota.
    eps=[];steps=[]
    for method in ("R_Fixed95","AOMDP_inspired_Fixed95"):
        ep,st=x.run_active_episode(cls,kwargs,models,gates,0,0,x.smoke_seed("smoke_environment",0),
             x.seed_base("smoke_actual_read_innovation"),method,0,"smoke",eta=0.,
             planner_seed_fn=lambda ph,r,s,t,j:x.smoke_seed("smoke_planner_rollout",s,t,j))
        eps.append(ep);steps.extend(st)
    x.writecsv(RUN/f"smoke_budget0_episodes_attempt{attempt}.csv",eps)
    x.writegz(RUN/f"smoke_budget0_steps_attempt{attempt}.csv.gz",steps)
    out["budget0_pair_equal_return_and_actions"]=eps[0]["return_raw"]==eps[1]["return_raw"] and [s["executed_action"] for s in steps if s["method"]=="R_Fixed95"]==[s["executed_action"] for s in steps if s["method"]=="AOMDP_inspired_Fixed95"]
    out["budget0_measurements_both_zero"]=all(e["measurements"]==0 for e in eps)
    if not out["budget0_pair_equal_return_and_actions"] or not out["budget0_measurements_both_zero"]:
        out["status"]="failed";write_phase_json(f"smoke_pair_attempt{attempt}.json",out);raise RuntimeError("budget-zero smoke pair failed")
    write_phase_json(f"smoke_pair_attempt{attempt}.json",out)
    return out

def timing(attempt):
    models,gates=x.load_models();cls,kwargs,_=x.load_env_class_and_kwargs()
    episodes=[];steps=[];t0=time.perf_counter()
    for r in range(x.NREP):
        for budget in x.CAPS:
            ep,st=x.run_active_episode(cls,kwargs,models,gates,r,0,x.scene_seed("development",r,0),
                x.seed_base("development_actual_read_innovation"),"AOMDP_inspired_Fixed95",budget,"development",eta=0.,planner_seed_fn=x.rollout_seed)
            episodes.append(ep);steps.extend(st)
    elapsed=time.perf_counter()-t0
    x.writecsv(RUN/f"timing_aomdp_episodes_attempt{attempt}.csv",episodes)
    x.writegz(RUN/f"timing_aomdp_steps_attempt{attempt}.csv.gz",steps)
    calls=sum(e["planner_calls"] for e in episodes);decisions=sum(e["decision_steps"] for e in episodes)
    seconds_per_call=elapsed/calls if calls else 0.
    by_budget={str(b):{"episodes":sum(e["budget"]==b for e in episodes),"mean_planner_calls":float(np.mean([e["planner_calls"] for e in episodes if e["budget"]==b]))} for b in x.CAPS}
    calls5=by_budget["5"]["mean_planner_calls"]
    calls_formal=sum(by_budget[str(b)]["mean_planner_calls"]*x.NREP*x.NFORMAL for b in x.CAPS)
    calls_dev=calls5*len(x.ETA_CANDIDATES)*x.NREP*x.NDEV
    estimated_aomdp_seconds=seconds_per_call*(calls_formal+calls_dev)
    estimate={"attempt":attempt,"status":"measured","episodes":len(episodes),"decisions":decisions,"planner_calls":calls,
       "elapsed_seconds":elapsed,"seconds_per_planner_call":seconds_per_call,"observed_planner_calls_per_episode_by_budget":by_budget,
       "estimated_planner_calls_development":calls_dev,"estimated_planner_calls_formal":calls_formal,
       "estimated_aomdp_development_and_formal_seconds":estimated_aomdp_seconds,
       "karine_training_50000_steps_estimated_seconds":None,"full_episode_runtime_excludes_karine_training":True,
       "estimated_scope":"Budget-5 planner calls for 3 eta development candidates (300 episodes) plus formal AOMDP budgets 1,3,5 (500 episodes each); uses measured per-budget mean planner calls and measured seconds/call",
       "planned_strategy_episode_count":3500,"available_compute_limit_seconds":None,
       "decision":"review estimate before launching development/training/formal; no scale changes are automatic"}
    write_phase_json(f"timing_estimate_attempt{attempt}.json",estimate)
    return estimate

def development():
    models,gates=x.load_models();cls,kwargs,_=x.load_env_class_and_kwargs()
    eps=[];steps=[]
    for r in range(x.NREP):
        for i in range(x.NDEV):
            envseed=x.scene_seed("development",r,i)
            ep,st=x.run_active_episode(cls,kwargs,models,gates,r,i,envseed,x.seed_base("development_actual_read_innovation"),"R_Fixed95",5,"development",eta=0.,planner_seed_fn=x.rollout_seed)
            ep["eta_candidate"]="shared_R";eps.append(ep);steps.extend(st)
            for eta in x.ETA_CANDIDATES:
                ep,st=x.run_active_episode(cls,kwargs,models,gates,r,i,envseed,x.seed_base("development_actual_read_innovation"),"AOMDP_inspired_Fixed95",5,"development",eta=eta,planner_seed_fn=x.rollout_seed)
                ep["eta_candidate"]=eta;eps.append(ep);steps.extend(st)
    x.writecsv(RUN/"development_episodes.csv",eps);x.writegz(RUN/"development_steps.csv.gz",steps)
    rows=[]
    for eta in x.ETA_CANDIDATES:
        grp=[e for e in eps if e["method"]=="AOMDP_inspired_Fixed95" and e["eta_candidate"]==eta]
        means=[float(np.mean([e["return_raw"] for e in grp if e["repeat"]==r])) for r in range(x.NREP)]
        measures=[float(np.mean([e["measurements"] for e in grp if e["repeat"]==r])) for r in range(x.NREP)]
        rows.append({"eta":eta,"return_equal_weight_model_mean":float(np.mean(means)),"measurements_per_episode":float(np.mean(measures)),"per_model_return_means":means,"per_model_measurements":measures})
    chosen=sorted(rows,key=lambda r:(-r["return_equal_weight_model_mean"],r["measurements_per_episode"],-r["eta"]))[0]
    detail={"status":"frozen_after_development","criterion":"maximize equal-weight mean raw return across five models; ties within exact floating equality resolved by fewer measurements then larger eta","candidates":rows,"selected_eta":chosen["eta"],"formal_data_used":False}
    write_phase_json("eta_selection.json",detail)
    cfg=x.readj(RUN/"CONFIG_FROZEN.json");cfg["selected_global_eta_after_development"]=chosen["eta"];cfg["status"]="formal_configuration_frozen"
    cfg["formal_frozen_at_utc"]=time.strftime("%Y-%m-%dT%H:%M:%SZ",time.gmtime())
    x.writej(RUN/"CONFIG_FORMAL_FROZEN.json",cfg)
    return detail

def train_karine():
    cls,kwargs,_=x.load_env_class_and_kwargs();models=[];rows=[]
    ck=RUN/"checkpoints_formal";ck.mkdir(exist_ok=False)
    for r in range(x.NREP):
        model,summary=x.training_model(r,cls,kwargs,ck);models.append(model);rows.append(summary)
    write_phase_json("karine_training_summary.json",{"models":rows,"total_steps":sum(x["timesteps"] for x in rows),"total_updates":sum(x["updates"] for x in rows),"training_seconds":sum(x["elapsed_seconds"] for x in rows)})
    return rows

def formal():
    models,gates=x.load_models();karine=x.load_karine_models(RUN/"checkpoints_formal");x.karine_models=karine
    cls,kwargs,_=x.load_env_class_and_kwargs();eta=x.readj(RUN/"eta_selection.json")["selected_eta"]
    eps=[];steps=[]
    for r in range(x.NREP):
        for i in range(x.NFORMAL):
            envseed=x.scene_seed("formal",r,i)
            for budget in x.CAPS:
                for method in ("R_Fixed95","AOMDP_inspired_Fixed95"):
                    ep,st=x.run_active_episode(cls,kwargs,models,gates,r,i,envseed,x.seed_base("formal_actual_read_innovation"),method,budget,"formal",eta=eta,planner_seed_fn=x.rollout_seed)
                    eps.append(ep);steps.extend(st);x.write_progress(RUN,"formal",{"repeat":r,"scene":i,"budget":budget,"method":method,"return_raw":ep["return_raw"],"planner_seconds":ep["planner_seconds"]})
            ep,st=x.run_karine_episode(cls,kwargs,karine[r],r,i,envseed,"formal",True);eps.append(ep);steps.extend(st)
    x.writecsv(RUN/"formal_episodes.csv",eps);x.writegz(RUN/"formal_steps.csv.gz",steps)
    summaries,contrasts,metrics,primary,primary_by_model=x.paired_stats(eps)
    x.writecsv(RUN/"formal_contrasts_by_model.csv",contrasts);x.writecsv(RUN/"formal_contrasts_summary.csv",summaries);x.writecsv(RUN/"formal_metrics_by_model.csv",metrics)
    x.writej(RUN/"formal_primary_summary.json",{"primary_budget1_3_equal_weight":primary,"primary_by_model":primary_by_model,"formal_episode_count":len(eps),"formal_step_count":len(steps)})
    costs=[]
    for cost in (0.,5.,10.,20.):
        for b in x.CAPS:
            per=[]
            for r in range(x.NREP):
                ds=[]
                for i in range(x.NFORMAL):
                    aa=next(e for e in eps if int(e["repeat"])==r and int(e["scene_index"])==i and e["method"]=="AOMDP_inspired_Fixed95" and int(e["budget"])==b)
                    rr=next(e for e in eps if int(e["repeat"])==r and int(e["scene_index"])==i and e["method"]=="R_Fixed95" and int(e["budget"])==b)
                    ds.append((float(aa["return_raw"])-cost*int(aa["measurements"]))-(float(rr["return_raw"])-cost*int(rr["measurements"])) )
                per.append(float(np.mean(ds)))
            from scipy import stats
            arr=np.asarray(per);mean=float(arr.mean());half=float(stats.t.ppf(.975,4)*arr.std(ddof=1)/np.sqrt(5))
            costs.append({"measurement_cost_each_raw_reward_units":cost,"budget":b,"AOMDP_minus_R_net_return_mean":mean,"ci95_low":mean-half,"ci95_high":mean+half,"per_model":per})
        if cost in (0.,5.,10.,20.):
            per_main=[]
            for r in range(x.NREP):
                vals=[next(c["AOMDP_minus_R_net_return_mean"] for c in costs if c["measurement_cost_each_raw_reward_units"]==cost and c["budget"]==b and c["per_model"][r] is not None) for b in (1,3)]
                per_main.append(float(np.mean(vals)))
            from scipy import stats
            arr=np.asarray(per_main);mean=float(arr.mean());half=float(stats.t.ppf(.975,4)*arr.std(ddof=1)/np.sqrt(5))
            costs.append({"measurement_cost_each_raw_reward_units":cost,"budget":"equal_weight_1_3","AOMDP_minus_R_net_return_mean":mean,"ci95_low":mean-half,"ci95_high":mean+half,"per_model":per_main})
    x.writecsv(RUN/"measurement_cost_sensitivity.csv",costs)
    return eps,steps

def main():
    p=argparse.ArgumentParser();p.add_argument("phase",choices=["smoke","aggregate-smoke","timing","development","train","formal"]);p.add_argument("--attempt",type=int,default=1)
    a=p.parse_args()
    if a.phase=="smoke":result=smoke(a.attempt)
    elif a.phase=="aggregate-smoke":
        result=x.aggregation_smoke_check();write_phase_json(f"aggregation_smoke_attempt{a.attempt}.json",result)
        if not result["pass"]:raise RuntimeError("independent aggregate smoke failed")
    elif a.phase=="timing":result=timing(a.attempt)
    elif a.phase=="development":result=development()
    elif a.phase=="train":result=train_karine()
    else:result=formal()
    print(json.dumps(result,ensure_ascii=False,default=x.core.r2.json_default))

if __name__=="__main__":main()
