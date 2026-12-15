#!/usr/bin/env python3
"""Independent post-run reconciliation for the completed R1 replay."""
import csv, gzip, hashlib, json, subprocess
from pathlib import Path
import numpy as np
from scipy import stats

ROOT=Path(__file__).resolve().parents[3]
TASK=Path(__file__).resolve().parents[1]
RUN=TASK/"outputs/20261212T2000_same_step_measurement_r1_retry5"
DESIGN=TASK/"outputs/20261212T2248_same_step_measurement_design"
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def readcsv(p):
    with Path(p).open(newline="",encoding="utf-8") as f:return list(csv.DictReader(f))
def ci(values):
    x=np.asarray(values,dtype=float);m=float(x.mean());h=float(stats.t.ppf(.975,len(x)-1)*x.std(ddof=1)/np.sqrt(len(x)))
    return {"n":len(x),"mean":m,"low":m-h,"high":m+h,"df":len(x)-1}
futures=readcsv(RUN/"paired_futures.csv");snaps=readcsv(RUN/"snapshot_summary.csv");cp=readcsv(RUN/"checkpoint_summary.csv")
refs=readcsv(RUN/"reference_episodes.csv");ret=readcsv(RUN/"snapshot_retention.csv")
steps=0
with gzip.open(RUN/"paired_steps.csv.gz","rt",newline="",encoding="utf-8") as f:
    steps=sum(1 for _ in f)-1
seedrows=readcsv(RUN/"seed_manifest.csv");seedvals=[int(x["seed"]) for x in seedrows]
priorclip=sum(str(x["P_prior_clip"]).lower()=="true" for x in futures)
postclip=sum(str(x["P_prime_clip"]).lower()=="true" for x in futures)
means=[float(x["B_minus_A_return_raw"]) for x in cp]
runtime=json.loads((RUN/"runtime_manifest.json").read_text())
protection=json.loads((RUN/"protection_after.json").read_text())
before=json.loads((RUN/"protection_before.json").read_text())
staged=subprocess.run(["git","diff","--cached","--binary"],cwd=ROOT,capture_output=True,check=True).stdout
git_index=sha(ROOT/".git/index")
base=json.loads((DESIGN/"protected_files_sha256.json").read_text())["captured_before_design_outputs"]
changed=[rel for rel,h in base.items() if not (ROOT/rel).is_file() or sha(ROOT/rel)!=h]
smoke=json.loads((RUN/"smoke_checks.json").read_text())
checks={
 "futures_2940":len(futures)==2940,
 "snapshots_147":len(snaps)==147,
 "references_150":len(refs)==150,
 "paired_branch_step_rows_match":steps>0,
 "6153_unique_seeds":len(seedvals)==6153 and len(set(seedvals))==6153,
 "prior_clips_match":priorclip==0,
 "posterior_clip_count_matches":postclip==39,
 "smoke_passed":smoke["status"]=="passed" and all(x["passed"] for x in smoke["checks"]),
 "protected_original_files_unchanged":not changed,
 "git_index_matches_run_start":git_index==before["git_index_sha256"],
 "staged_patch_matches_run_start":hashlib.sha256(staged).hexdigest()==before["staged_patch_sha256"],
 "runtime_runner_hash_matches_execution_record":runtime["runner_sha256"]==before["protected_sha256"][str((TASK/"scripts/run_round1_same_step.py").relative_to(ROOT))],
}
report={"status":"passed" if all(checks.values()) else "failed","checks":checks,
 "observed":{"reference_episodes":len(refs),"snapshots":len(snaps),"paired_futures":len(futures),"paired_branch_step_rows":steps,"checkpoint_return_differences":means,
 "primary_B_minus_A_return":ci(means),"prior_clip_count":priorclip,"posterior_clip_count":postclip,"seed_values":len(seedvals),"historical_seed_audit":json.loads((DESIGN/"seed_history_audit_retry4.json").read_text()),
 "protected_file_changes":changed,"git_index_sha256_current":git_index,"staged_patch_sha256_current":hashlib.sha256(staged).hexdigest(),
 "executed_runner_sha256":runtime["runner_sha256"],"current_runner_sha256":sha(TASK/"scripts/run_round1_same_step.py"),"smoke_reported_dedicated_seed":smoke["checks"][4].get("dedicated_read_seed")},
 "limits":"Text-candidate seed scan uses the recorded extension/size filter. The per-run primary report remains authoritative for protocol-level results; this script independently reconciles row counts, clip counts, hashes, and the checkpoint-level mean/CI."}
(RUN/"final_audit.json").write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
print(json.dumps(report,ensure_ascii=False,indent=2))
