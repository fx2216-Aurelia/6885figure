#!/usr/bin/env python3
"""Independent consistency audit for a completed continuous-P pilot run."""
import argparse,csv,gzip,json,math
from pathlib import Path
import numpy as np
from scipy.stats import t

def rows(path):
    op=gzip.open if str(path).endswith(".gz") else open
    with op(path,"rt",newline="",encoding="utf-8") as f: return list(csv.DictReader(f))

def main():
    ap=argparse.ArgumentParser(); ap.add_argument("run_dir"); a=ap.parse_args(); p=Path(a.run_dir)
    eps=rows(p/"eval_episodes.csv"); steps=rows(p/"eval_steps.csv.gz"); train=rows(p/"training_summary.csv")
    failures=[]; groups={"A_binary_label","B_continuous_P"}
    if len(eps)!=300: failures.append(f"expected 300 eval episodes, got {len(eps)}")
    for g in groups:
        if sum(x["group"]==g for x in eps)!=150: failures.append(f"{g}: not 150 evaluation episodes")
    pair_seed_mismatch=0
    for r in range(5):
        aa={(int(x["episode"]),int(x["env_seed"])) for x in eps if x["group"]=="A_binary_label" and int(x["repeat"])==r}
        bb={(int(x["episode"]),int(x["env_seed"])) for x in eps if x["group"]=="B_continuous_P" and int(x["repeat"])==r}
        pair_seed_mismatch += int(aa!=bb or len(aa)!=30)
    ix={}; common=0; rng_mismatch=[]; row_bad=[]; ep_recalc={}
    for z in steps:
        g=z["group"]; r=int(z["repeat"]); e=int(z["eval_episode"]); st=int(z["step"])
        key=(r,e,st); ix.setdefault(key,{})[g]=(z["diag_true_C"],z["diag_P"])
        pval=float(z["obs_u"]); slot=float(z["obs_P_slot"]); lab=float(z["obs_L"]); act=int(z["action"])
        want_slot=.5 if g=="A_binary_label" else pval
        q=json.loads(z["policy_obs"])
        expected=[want_slot,float(pval>.5),float(z["obs_H"]),float(z["obs_D"]),float(z["obs_tau"])]
        if not (math.isclose(slot,want_slot,abs_tol=1e-7) and lab==float(pval>.5) and len(q)==5 and np.allclose(q,expected,rtol=0,atol=1e-7)): row_bad.append((key,"observation mismatch"))
        acc=ep_recalc.setdefault((g,r,e),{"return_raw":0.0,"steps":0,"messages":0,"tailored":0,"correct":0})
        acc["return_raw"]+=float(z["reward_raw"]); acc["steps"]+=1; acc["messages"]+=int(act!=0)
        if act>=2:
            acc["tailored"]+=1; acc["correct"]+=int(act-2==int(z["diag_true_C"]))
    for k,v in ix.items():
        if len(v)==2:
            common+=1
            if v["A_binary_label"]!=v["B_continuous_P"]: rng_mismatch.append((k,v))
    episode_mismatch=[]
    for ep in eps:
        key=(ep["group"],int(ep["repeat"]),int(ep["episode"])); x=ep_recalc.get(key)
        if not x: episode_mismatch.append((key,"no steps")); continue
        for field,xfield,got in (("return_raw","return_raw",float(ep["return_raw"])),("steps","steps",int(ep["steps"])),("n_messages","messages",int(ep["n_messages"])),("n_tailored","tailored",int(ep["n_tailored"])),("n_tailored_correct","correct",int(ep["n_tailored_correct"]))):
            if not math.isclose(float(x[xfield]),float(got),rel_tol=0,abs_tol=1e-7): episode_mismatch.append((key,field,x[xfield],got))
    train_bad=[]
    for x in train:
        if int(x["env_steps"])!=10000 or int(x["updates"])<=0 or x["changed"]!="True": train_bad.append(x)
    dif=[]; repeat_summaries=[]; overall={}
    for r in range(5):
        aa=[x for x in eps if x["group"]=="A_binary_label" and int(x["repeat"])==r]
        bb=[x for x in eps if x["group"]=="B_continuous_P" and int(x["repeat"])==r]
        dd=float(np.mean([float(x["return_raw"]) for x in bb])-np.mean([float(x["return_raw"]) for x in aa])); dif.append(dd)
        repeat_summaries.append({"repeat":r,"B_minus_A":dd})
    m=float(np.mean(dif)); h=float(t.ppf(.975,4)*np.std(dif,ddof=1)/math.sqrt(5))
    for g in groups:
        x=[ep for ep in eps if ep["group"]==g]; n_tail=sum(int(ep["n_tailored"]) for ep in x)
        overall[g]={"episodes":len(x),"mean_raw_return":float(np.mean([float(ep["return_raw"]) for ep in x])),"mean_messages":float(np.mean([int(ep["n_messages"]) for ep in x])),"mean_messages_per_100_alive_steps":float(np.mean([float(ep["messages_per_100_alive_steps"]) for ep in x])),"mean_episode_length":float(np.mean([int(ep["steps"]) for ep in x])),"strict_early_exit_count":sum(ep["strict_early_exit"]=="True" for ep in x),"strict_early_exit_rate":float(np.mean([ep["strict_early_exit"]=="True" for ep in x])),"tailored_correct_numerator":sum(int(ep["n_tailored_correct"]) for ep in x),"tailored_denominator":n_tail,"tailored_match_rate":sum(int(ep["n_tailored_correct"]) for ep in x)/n_tail if n_tail else None}
    result={"status":"passed" if not (failures or pair_seed_mismatch or rng_mismatch or row_bad or episode_mismatch or train_bad) else "failed","failures":failures,"training_models":len(train),"training_model_errors":train_bad,"evaluation_episode_count":len(eps),"paired_seed_mismatch_repeats":pair_seed_mismatch,"eval_step_rows":len(steps),"common_paired_prefix_steps":common,"common_prefix_C_or_P_mismatches":len(rng_mismatch),"policy_observation_mismatches":len(row_bad),"episode_recalculation_mismatches":len(episode_mismatch),"primary":{"repeat_differences":repeat_summaries,"mean_B_minus_A":m,"ci95_low":m-h,"ci95_high":m+h,"df":4},"overall_metrics":overall,"notes":["C/P matching is checked only on the common alive prefix; action-dependent hidden-state and reward trajectories may differ.","Statistical unit is the five independent training pairs."]}
    (p/"independent_output_audit.json").write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(result,ensure_ascii=False,indent=2))
    if result["status"]!="passed": raise SystemExit(1)
if __name__=="__main__": main()
