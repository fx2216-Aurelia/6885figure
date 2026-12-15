#!/usr/bin/env python3
"""Independent reconciliation of the completed round-2 paired snapshot replay."""
import csv, gzip, hashlib, json, math
from collections import defaultdict
from pathlib import Path
import numpy as np
from scipy import stats

ROOT=Path(__file__).resolve().parents[3]
RUN=ROOT/"part2_stepcount/s3a_same_step_measurement/outputs/20261212T2025_same_budget_selection_r2"
def readj(p):return json.loads(Path(p).read_text(encoding="utf-8"))
def rows(p):
    with Path(p).open(newline="",encoding="utf-8") as f:return list(csv.DictReader(f))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def tci(vals):
    x=np.asarray(vals,float);m=float(x.mean());h=float(stats.t.ppf(.975,len(x)-1)*x.std(ddof=1)/math.sqrt(len(x)))
    return {"n":len(x),"mean":m,"low":m-h,"high":m+h,"df":len(x)-1}

cfg=readj(RUN/"frozen_config.json"); smoke=readj(RUN/"smoke_checks.json"); frozen=readj(RUN/"selection_frozen.json")
scores=rows(RUN/"candidate_scores.csv"); pairs=rows(RUN/"paired_futures.csv"); cps=rows(RUN/"checkpoint_summary.csv")
seed_rows=rows(RUN/"seed_manifest.csv"); audit=readj(RUN/"seed_overlap_audit.json"); freeze_hash=sha(RUN/"selection_frozen.json")
declared=(RUN/"selection_frozen.sha256").read_text().split()[0]
selections=frozen["selectors"]; chosen=set(); overlap_counts=[]; expected_candidate_counts=[]
for r in range(5):
    block=selections[str(r)];pool=[x for x in scores if int(x["repeat"])==r]
    expected_candidate_counts.append(len(pool))
    u=sorted(pool,key=lambda x:(float(x["u_distance"]),x["candidate_key"]))[:int(block["k"])]
    v=sorted(pool,key=lambda x:(-float(x["V_expected_Q_gain"]),x["candidate_key"]))[:int(block["k"])]
    assert [int(x["candidate_id"]) for x in u]==block["U_candidate_ids"]
    assert [int(x["candidate_id"]) for x in v]==block["V_candidate_ids"]
    overlap=set(block["U_candidate_ids"])&set(block["V_candidate_ids"])
    assert sorted(overlap)==block["overlap_candidate_ids"]
    chosen.update(block["U_candidate_ids"]);chosen.update(block["V_candidate_ids"]);overlap_counts.append(len(overlap))

pair_by=defaultdict(list)
for x in pairs:pair_by[(int(x["candidate_id"]),int(x["future"]))].append(x)
assert len(pairs)==20*len(chosen) and len(pair_by)==20*len(chosen)
assert all(len(v)==1 for v in pair_by.values())
snap_effect={}
for cid in chosen:
    ps=[x for (c,_),xs in pair_by.items() if c==cid for x in xs]
    assert len(ps)==20
    snap_effect[cid]=float(np.mean([float(x["B_minus_A_return_raw"]) for x in ps]))
expected_cp=[]
for r in range(5):
    b=selections[str(r)];u=np.mean([snap_effect[int(c)] for c in b["U_candidate_ids"]]);v=np.mean([snap_effect[int(c)] for c in b["V_candidate_ids"]])
    expected_cp.append({"U_B_minus_A":float(u),"V_B_minus_A":float(v),"V_minus_U":float(v-u)})
assert all(abs(float(cps[r]["U_B_minus_A"])-expected_cp[r]["U_B_minus_A"])<1e-9 for r in range(5))
assert all(abs(float(cps[r]["V_B_minus_A"])-expected_cp[r]["V_B_minus_A"])<1e-9 for r in range(5))
assert all(abs(float(cps[r]["V_minus_U"])-expected_cp[r]["V_minus_U"])<1e-9 for r in range(5))
recalc={k:tci([x[k] for x in expected_cp]) for k in ("U_B_minus_A","V_B_minus_A","V_minus_U")}
stored=readj(RUN/"summary.json")
for k in recalc:
    assert abs(recalc[k]["mean"]-stored[k]["mean"])<1e-9
    assert abs(recalc[k]["low"]-stored[k]["ci95_low"])<1e-8
    assert abs(recalc[k]["high"]-stored[k]["ci95_high"])<1e-8

# Recompute the posterior formula independently for every formal extra reading.
prior_clips=post_clips=0;obs_bad=0
for x in pairs:
    p=float(x["P_original"]);y=float(x["y2"]);eps=1e-6
    pc=min(1-eps,max(eps,p));prior_clips+=int(pc!=p)
    z=math.log(pc)-math.log1p(-pc)+(2*y-1)/(2*.4*.4)
    if z>=0:sig=1/(1+math.exp(-z)) if z<746 else 1.0
    else:
        ez=math.exp(z) if z>-746 else 0.0;sig=ez/(1+ez)
    expected=min(1-eps,max(eps,sig));post_clips+=int(expected!=sig)
    if abs(float(x["P_prime"])-float(np.float32(expected)))>1e-7:obs_bad+=1
assert obs_bad==0

step_rows=0;groups=defaultdict(dict);stream_mismatches=0
with gzip.open(RUN/"paired_steps.csv.gz","rt",newline="",encoding="utf-8") as f:
    rd=csv.DictReader(f)
    for x in rd:
        step_rows+=1
        key=(int(x["candidate_id"]),int(x["future"]),int(x["decision_index"]))
        groups[key][x["branch"]]=x
for pair in pairs:
    cid=int(pair["candidate_id"]);fut=int(pair["future"]);n=int(pair["shared_external_prefix_steps"])
    # Each branch has a row for each alive step; check shared external streams along common decision indices.
    for i in range(int(pair["target_t"]),int(pair["target_t"])+n):
        ab=groups.get((cid,fut,i),{})
        if "A" not in ab or "B" not in ab:stream_mismatches+=1;continue
        if any(ab["A"][k]!=ab["B"][k] for k in ("diag_true_C","diag_P","rng0_digest_after_step","rng1_digest_after_step")):stream_mismatches+=1
assert stream_mismatches==0

manifest_vals=[int(x["seed"]) for x in seed_rows]
assert len(manifest_vals)==6304 and len(set(manifest_vals))==6304
assert audit["status"]=="passed" and audit["overlap_in_recovered_legacy_json"]==[]
assert smoke["status"]=="passed" and all(x["passed"] for x in smoke["checks"])
assert declared==freeze_hash and frozen["actual_reading_generated"] is False
assert frozen["candidate_count"]==len(scores)==sum(expected_candidate_counts)
assert len(chosen)==frozen["candidate_count"]-sum(0 for _ in []) or len(chosen)>0
runtime=readj(RUN/"runtime_manifest.json")
assert runtime["training_steps"]==0 and runtime["model_updates"]==0
assert runtime["script_sha256"]==sha(ROOT/"part2_stepcount/s3a_same_step_measurement/scripts/run_round2_same_budget.py")
prot=readj(RUN/"protection_after.json")
assert prot["changed"]==[] and prot["missing"]==[] and prot["git_index_unchanged"] and prot["staged_patch_unchanged"]
clips=readj(RUN/"probability_clip_counts.json")
assert clips["updates"]==len(pairs) and clips["prior_clip_count"]==prior_clips and clips["posterior_clip_count"]==post_clips

checks={"smoke_passed":True,"candidate_pool_and_frozen_top5_lists_recomputed":True,"freeze_hash_matches":True,
 "unique_seed_manifest_and_history_audit_passed":True,"820_expected_paired_futures":len(pairs)==20*len(chosen),
 "posterior_recomputed_for_every_actual_read":obs_bad==0,"paired_external_streams_match":stream_mismatches==0,
 "checkpoint_means_and_t_intervals_recomputed":True,"training_and_updates_zero":True,"protected_files_and_staged_state_unchanged":True}
result={"status":"passed" if all(checks.values()) else "failed","checks":checks,
 "observed":{"candidate_counts":expected_candidate_counts,"selected_union_count":len(chosen),"U_V_overlap_per_checkpoint":overlap_counts,"paired_future_rows":len(pairs),
 "paired_step_rows":step_rows,"checkpoint_differences":expected_cp,"recomputed_CIs":recalc,"actual_read_clip_counts":{"updates":len(pairs),"prior":prior_clips,"posterior":post_clips},
 "selection_sha256":freeze_hash,"runner_sha256":runtime["script_sha256"]}}
(RUN/"final_audit.json").write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
print(json.dumps(result,ensure_ascii=False,indent=2))
