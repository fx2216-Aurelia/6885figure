#!/usr/bin/env python3
"""Independent standard-library audit and reconstruction from frozen raw CSVs."""
import csv,gzip,json,hashlib,math,statistics
from pathlib import Path
from scipy.stats import t as student_t
RUN=Path(__file__).resolve().parent

def readcsv(p):
    with Path(p).open(newline="",encoding="utf-8") as f:return list(csv.DictReader(f))
def readgz(p):
    with gzip.open(p,"rt",newline="",encoding="utf-8") as f:return list(csv.DictReader(f))
def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def ci(vals):
    x=[float(v) for v in vals];m=statistics.mean(x);sd=statistics.stdev(x);h=float(student_t.ppf(.975,len(x)-1))*sd/math.sqrt(len(x))
    return {"n_model_pairs":len(x),"mean":m,"sd":sd,"ci95_low":m-h,"ci95_high":m+h,"df":len(x)-1}

episodes=readcsv(RUN/"formal_episodes.csv")
steps=readgz(RUN/"formal_steps.csv.gz")
assert len(episodes)==3500 and len(steps)==173949
key=lambda e:(int(e["repeat"]),e["method"],str(e["budget"]),int(e["scene_index"]))
by={key(e):e for e in episodes};assert len(by)==len(episodes)
assert sum(e["method"]=="R_Fixed95" for e in episodes)==1500
assert sum(e["method"]=="AOMDP_inspired_Fixed95" for e in episodes)==1500
assert sum(e["method"]=="Karine_style_PHD_Dueling_DQN" for e in episodes)==500

step_groups={}
for s in steps:
    k=(int(s["repeat"]),s["method"],str(s["budget"]),int(s["scene_index"]))
    step_groups.setdefault(k,[]).append(s)
assert len(step_groups)==len(episodes)
reward_sum_error=0.;quota_ok=t0_ok=continuous_t_ok=one_terminal_ok=True
for k,rows in step_groups.items():
    rows.sort(key=lambda r:int(r["decision_t"]))
    e=by[k];ts=[int(r["decision_t"]) for r in rows]
    continuous_t_ok &= ts==list(range(len(rows)))==list(range(int(e["steps"])))
    reward=sum(float(r["reward_raw"]) for r in rows)
    reward_sum_error=max(reward_sum_error,abs(reward-float(e["return_raw"])))
    measured=[r for r in rows if r["measurement_taken"].lower()=="true"]
    b=str(e["budget"])
    if b!="all":quota_ok &= len(measured)<=int(b) and int(e["measurements"])==len(measured)
    else:quota_ok &= len(measured)==0 and int(e["measurements"])==0
    t0_ok &= all(int(r["decision_t"])>=1 for r in measured)
    one_terminal_ok &= sum(r["terminated"].lower()=="true" for r in rows)==1 and rows[-1]["terminated"].lower()=="true"

# Common exogenous context and first-reading P for each shared scene/time, including all methods/budgets.
external={};shared_context_p=True
for s in steps:
    k=(int(s["repeat"]),int(s["scene_index"]),int(s["decision_t"]))
    v=(int(s["C_diagnostic_only"]),float(s["P_source_high_precision_diagnostic"]))
    if k in external:
        shared_context_p &= external[k][0]==v[0] and abs(external[k][1]-v[1])<=1e-12
    else:external[k]=v

# Innovation z is shared by R and AOMDP whenever either actually reads at same scene-time.
innovations={};shared_read_innovation=True
for s in steps:
    if s["method"] not in ("R_Fixed95","AOMDP_inspired_Fixed95") or s["measurement_taken"].lower()!="true":continue
    k=(int(s["repeat"]),int(s["scene_index"]),int(s["decision_t"]))
    z=float(s["measurement_z"])
    innovations.setdefault(k,[]).append((s["method"],z))
for vals in innovations.values():
    if len(vals)>1:shared_read_innovation &= max(v[1] for v in vals)-min(v[1] for v in vals)<=1e-15

# Independently reconstruct paired differences from episode-level raw returns.
comparisons=[]
for label,left,right,b in [(f"AOMDP_minus_R_b{b}","AOMDP_inspired_Fixed95","R_Fixed95",b) for b in (1,3,5)]+[(f"AOMDP_minus_Karine_b{b}","AOMDP_inspired_Fixed95","Karine_style_PHD_Dueling_DQN",b) for b in (1,3,5)]+[(f"R_minus_Karine_b{b}","R_Fixed95","Karine_style_PHD_Dueling_DQN",b) for b in (1,3,5)]:
    model_vals=[]
    for r in range(5):
        diffs=[]
        for i in range(100):
            kk=(r,left,str(b),i)
            kr=(r,right,"all" if right.startswith("Karine") else str(b),i)
            diffs.append(float(by[kk]["return_raw"])-float(by[kr]["return_raw"]))
        model_vals.append({"repeat":r,"mean_paired_difference":statistics.mean(diffs)})
    comparisons.append({"comparison":label,"summary":ci([v["mean_paired_difference"] for v in model_vals]),"by_model":model_vals})
primary_by=[]
for r in range(5):
    bm=[]
    for b in (1,3):
        c=next(c for c in comparisons if c["comparison"]==f"AOMDP_minus_R_b{b}")
        bm.append(c["by_model"][r]["mean_paired_difference"])
    primary_by.append({"repeat":r,"equal_weight_budget1_budget3":statistics.mean(bm)})
primary=ci([x["equal_weight_budget1_budget3"] for x in primary_by])

# Correct, model-level measurement-cost sensitivity, independently derived.
costs=[]
for cost in (0.,5.,10.,20.):
    by_budget={}
    for b in (1,3,5):
        vals=[]
        for r in range(5):
            ds=[]
            for i in range(100):
                a=by[(r,"AOMDP_inspired_Fixed95",str(b),i)];rr=by[(r,"R_Fixed95",str(b),i)]
                ds.append((float(a["return_raw"])-cost*int(a["measurements"]))-(float(rr["return_raw"])-cost*int(rr["measurements"])))
            vals.append(statistics.mean(ds))
        by_budget[b]=vals;costs.append({"cost_each":cost,"budget":b,**ci(vals),"per_model":vals})
    main=[statistics.mean([by_budget[b][r] for b in (1,3)]) for r in range(5)]
    costs.append({"cost_each":cost,"budget":"equal_weight_1_3",**ci(main),"per_model":main})

checks={"formal_episode_count_3500":len(episodes)==3500,"episode_keys_unique":len(by)==3500,
 "method_counts_correct":sum(e["method"]=="R_Fixed95" for e in episodes)==1500 and sum(e["method"]=="AOMDP_inspired_Fixed95" for e in episodes)==1500 and sum(e["method"]=="Karine_style_PHD_Dueling_DQN" for e in episodes)==500,
 "step_count_matches":len(steps)==173949,"episode_return_recomputes":reward_sum_error<1e-7,"t_sequence_and_lengths":bool(continuous_t_ok),
 "quota_and_measurement_count":bool(quota_ok),"t0_never_measures":bool(t0_ok),"one_terminal_per_episode":bool(one_terminal_ok),
 "shared_context_and_source_P":bool(shared_context_p),"shared_second_read_innovation":bool(shared_read_innovation),
 "checkpoint_metrics_valid":all(json.loads((RUN/"checkpoints_formal"/f"karine_training_r{r}.json").read_text())["timesteps"]==10000 and json.loads((RUN/"checkpoints_formal"/f"karine_training_r{r}.json").read_text())["zero_measurements"] for r in range(5))}
out={"status":"passed" if all(checks.values()) else "failed","checks":checks,"max_episode_return_sum_error":reward_sum_error,
     "main_AOMDP_minus_R_equal_weight_budgets_1_3":primary,"main_by_model":primary_by,"paired_contrasts":comparisons,
     "cost_sensitivity_corrected":costs,"formal_rows":len(episodes),"step_rows":len(steps),"shared_exogenous_scene_time_keys":len(external),"shared_reading_keys":len(innovations)}
path=RUN/"independent_audit.json"
if path.exists():raise FileExistsError(path)
path.write_text(json.dumps(out,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
with (RUN/"measurement_cost_sensitivity_corrected.csv").open("x",newline="",encoding="utf-8") as f:
    w=csv.DictWriter(f,fieldnames=["cost_each","budget","n_model_pairs","mean","sd","ci95_low","ci95_high","df","per_model"]);w.writeheader()
    for row in costs:w.writerow({**row,"per_model":json.dumps(row["per_model"])})
if not all(checks.values()):raise SystemExit("independent audit failed; see independent_audit.json")
print(json.dumps({"status":out["status"],"checks":checks,"primary":primary,"by_model":primary_by},ensure_ascii=False,indent=2))
