#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Rebuild derived summary/report files from saved experiment outputs only."""
import csv
import hashlib
import json
import sys
from pathlib import Path

HERE=Path(__file__).resolve(); TASK=HERE.parents[1]; PART2=TASK.parent; ROOT=PART2.parent
sys.path.insert(0,str(TASK/"scripts"))
import run_carry_forward as runner

def sha(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda:f.read(1024*1024),b""): h.update(block)
    return h.hexdigest()

def read_csv(path):
    with Path(path).open(newline="",encoding="utf-8") as f: return list(csv.DictReader(f))

def main(run_id):
    out=TASK/"outputs"/run_id
    if not (out/"summary.json").is_file() or not (out/"full_episode_metrics.csv").is_file(): raise SystemExit("formal result files are incomplete")
    if (out/"report_finalization.json").exists(): raise SystemExit("derived report already finalized; refusing overwrite")
    summary=json.loads((out/"summary.json").read_text(encoding="utf-8"))
    timing=runner.build_timing_summary(summary["timing"]["checkpoint_paired_rows"])
    # Ensure deterministic recomputation preserves the previously reported contrasts.
    for mode in ("random","activity_concentrated","equal_weight"):
        for metric in ("missed_rate","over_early_rate"):
            old=summary["timing"]["contrasts"][mode][metric]["mean_checkpoint_paired_difference"]
            new=timing["contrasts"][mode][metric]["mean_checkpoint_paired_difference"]
            if abs(old-new)>1e-12: raise SystemExit(f"statistical recomputation mismatch: {mode} {metric}")
    summary["timing"]=timing
    (out/"summary.json").write_text(json.dumps(summary,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    runner.write_csv(out/"timing_rate_levels.csv",timing["absolute_checkpoint_rates"])
    episodes=read_csv(out/"full_episode_metrics.csv")
    for row in episodes: row["disengaged"] = str(row["disengaged"]).lower()=="true"
    _paired,ep_summary,ep_means=runner.build_episode_comparisons(episodes)
    case=json.loads((out/"counterfactual_replay_case.json").read_text(encoding="utf-8"))
    (out/"REPORT.md").write_text(runner.make_report(run_id,timing,ep_summary,ep_means,
        summary["diagnostic_rows"],summary["elapsed_seconds"],case),encoding="utf-8")
    runner.svg_plot(timing,out/"carry_forward_timing_comparison.svg")
    executed=out/"executed_run_carry_forward.py"
    if sha(executed)!=json.loads((out/"source_manifest.json").read_text(encoding="utf-8"))[str((TASK/"scripts/run_carry_forward.py").relative_to(ROOT))]:
        raise SystemExit("saved executed source copy does not match original source manifest")
    manifest={"run_source_manifest":"source_manifest.json","executed_source_copy":"executed_run_carry_forward.py",
        "executed_source_copy_sha256":sha(executed),"post_run_report_builder":str(HERE.relative_to(ROOT)),
        "post_run_report_builder_sha256":sha(HERE),"audit_script":str((TASK/"scripts/audit_carry_forward.py").relative_to(ROOT)),
        "audit_script_sha256":sha(TASK/"scripts/audit_carry_forward.py"),
        "note":"Runner edits after formal execution only corrected derived report text, absolute-rate table, and mean denominator; raw episode, step, timing and reward records were not changed."}
    (out/"post_run_audit_manifest.json").write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    (out/"report_finalization.json").write_text(json.dumps({"derived_from_saved_logs_only":True,
        "formal_simulation_rerun":False,"models_loaded_or_inferred":False,"raw_result_files_modified":False,
        "changes":["opening now states actual leak/early conclusions","common masked point count is averaged across ten checkpoints",
                   "absolute timing class rates and indeterminate-rate differences are shown"]},ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print(json.dumps({"run_id":run_id,"missed":timing["contrasts"]["equal_weight"]["missed_rate"],
      "over_early":timing["contrasts"]["equal_weight"]["over_early_rate"],"report":str(out/"REPORT.md")},ensure_ascii=False,indent=2))

if __name__=="__main__":
    if len(sys.argv)!=2: raise SystemExit("usage: finalize_carry_forward.py <run-id>")
    main(sys.argv[1])
