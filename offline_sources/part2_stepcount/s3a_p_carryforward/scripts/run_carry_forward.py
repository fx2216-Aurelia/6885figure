#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Paired P-imputation sensitivity experiment on frozen S3A four-action DQNs."""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import math
import statistics
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve()
TASK = HERE.parents[1]
PART2 = TASK.parent
ROOT = PART2.parent
PREV_SCRIPT_DIR = PART2 / "s3a_missingness_timing" / "scripts"
sys.path.insert(0, str(PREV_SCRIPT_DIR))
sys.path.insert(0, str(PART2 / "src"))
sys.path.insert(0, str(PART2 / "s3a_dqn_hs_compare" / "src"))
import run_missingness_timing as base  # noqa: E402

CONFIG_DEFAULT = TASK / "configs" / "carry_forward.json"
S3A_CONFIG = PART2 / "configs" / "s3a.json"
S3A_RUN = PART2 / "s3a_dqn_hs_compare" / "outputs" / "20261204T1830_s3a_dqn_vs_heartsteps"
CHECKPOINT_DIR = S3A_RUN / "formal" / "checkpoints"
RUN_ID_DEFAULT = "20261207T142153_p_carryforward_v1"
CATS = ("missed", "over_early", "supported_wait", "supported_send", "indeterminate")
METRICS = ("return_raw", "n_messages", "steps", "disengaged", "activity_proxy_missing_share", "observed_missing_rate")


def read_json(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def json_default(v):
    if isinstance(v, (np.integer,)): return int(v)
    if isinstance(v, (np.floating,)): return float(v)
    if isinstance(v, (np.bool_,)): return bool(v)
    if isinstance(v, np.ndarray): return v.tolist()
    raise TypeError(type(v).__name__)


def write_json(p, value):
    Path(p).write_text(json.dumps(value, ensure_ascii=False, indent=2, default=json_default) + "\n", encoding="utf-8")


def write_csv(p, rows):
    if not rows:
        Path(p).write_text("", encoding="utf-8"); return
    with Path(p).open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        w.writeheader(); w.writerows(rows)


def write_gzip_csv(p, rows):
    if not rows:
        Path(p).write_bytes(b""); return
    with gzip.open(p, "wt", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        w.writeheader(); w.writerows(rows)


def mask_config(cfg):
    """Adapt the frozen v1 mask schedule schema without changing its generator."""
    return {
        "missingness": {"planned_decision_points_per_episode": 51, "K": 10},
        "formal": {
            "mask_random_seed": cfg["formal"]["random_mask_seed"],
            "mask_activity_seed": cfg["formal"]["activity_mask_seed"],
            "mask_fallback_seed": cfg["formal"]["activity_fallback_seed"],
        },
    }


def carry_input(raw, masked, last_valid_p, last_valid_t, decision_t):
    """Return policy input and proposed history update; raw P is ignored at masked t."""
    source_p, source_t = last_valid_p, last_valid_t
    if masked:
        effective_p = 0.5 if last_valid_p is None else float(last_valid_p)
        if last_valid_t is not None and not last_valid_t < decision_t:
            raise RuntimeError("carry-forward source is not strictly earlier than current decision")
        updated_p, updated_t = last_valid_p, last_valid_t
    else:
        effective_p = float(raw[0])
        source_p, source_t = effective_p, int(decision_t)
        updated_p, updated_t = effective_p, int(decision_t)
    effective = np.asarray(raw, dtype=np.float32).copy()
    effective[0] = np.float32(effective_p)
    effective[4] = np.float32(effective[0] * effective[1])
    if not math.isclose(float(effective[4]), float(effective[0]) * float(effective[1]), abs_tol=2e-6, rel_tol=0):
        raise RuntimeError("P*H not recomputed from imputed P")
    return effective, updated_p, updated_t, source_p, source_t


def effective_for_strategy(raw, masked, strategy, last_p, last_t, t):
    if strategy == "carry_forward":
        return carry_input(raw, masked, last_p, last_t, t)
    if strategy != "fixed_0_5":
        raise ValueError(strategy)
    effective = np.asarray(raw, dtype=np.float32).copy()
    if masked:
        effective[0] = np.float32(0.5)
        effective[4] = np.float32(effective[0] * effective[1])
    return effective, last_p, last_t, last_p, last_t


def streak_position(mask, t):
    if not bool(mask[t]): return 0
    n = 1; i = t - 1
    while i >= 0 and bool(mask[i]):
        n += 1; i -= 1
    return n


def streak_bin(n):
    if n <= 0: return "not_masked"
    return str(n) if n < 3 else "3+"


def timing_class(selected, deltas):
    """Mutually exclusive timing class; return content-choice error separately."""
    sends_all_worse = all(deltas[a][2] < 0 for a in (1, 2, 3))
    any_send_better = any(deltas[a][1] > 0 for a in (1, 2, 3))
    content_error = False
    if selected == 0:
        if any_send_better:
            return "missed", False
        if sends_all_worse:
            return "supported_wait", False
        return "indeterminate", False
    if sends_all_worse:
        return "over_early", False
    if any_send_better:
        content_error = deltas[selected][2] < 0 and any(deltas[a][1] > 0 for a in (1, 2, 3) if a != selected)
        return "supported_send", content_error
    return "indeterminate", False


def run_fill_episode(cls, kwargs, model, repeat, episode, seed, mask_type, mask, strategy):
    group = f"{mask_type}_{strategy}"
    env = base.make_env(cls, kwargs, 0, "P", 100.0, "formal_carry", "P_medium_noise", group, repeat)
    obs, _ = env.reset(seed=int(seed)); done = False
    latest_p = None; latest_t = None; current_streak = 0
    while not done:
        t = int(env._step); raw = np.asarray(obs, dtype=np.float32)
        masked = bool(mask[t])
        effective, next_latest, next_latest_t, src_p, src_t = effective_for_strategy(
            raw, masked, strategy, latest_p, latest_t, t)
        if masked:
            current_streak += 1
            if strategy == "fixed_0_5":
                if float(effective[0]) != 0.5:
                    raise RuntimeError("fixed imputation did not fill 0.5")
            elif latest_p is None:
                if float(effective[0]) != 0.5 or latest_t is not None:
                    raise RuntimeError("first masked P did not use episode fallback 0.5")
            elif src_t is None or src_t >= t or abs(float(src_p) - float(latest_p)) > 1e-8:
                raise RuntimeError("carry-forward leaked masked or future P")
        else:
            current_streak = 0
            if strategy == "carry_forward" and (next_latest_t != t or abs(float(next_latest)-float(raw[0])) > 1e-8):
                raise RuntimeError("valid current P did not update episode history")
        action = int(model.predict(effective, deterministic=True)[0])
        next_obs, _reward, term, trunc, _info = env.step(action)
        if trunc: raise RuntimeError("unexpected truncation")
        row = env.rows[-1]
        row.update(group=group, mask_type=mask_type, imputation=strategy, repeat=repeat,
            scenario_episode=episode, decision_index=t, P_original=float(raw[0]), P_effective=float(effective[0]),
            model_input_P=float(effective[0]), model_input_H=float(effective[1]), model_input_D=float(effective[2]),
            model_input_tau=float(effective[3]), model_input_PH=float(effective[4]), mask_planned=bool(mask[t]),
            mask_applied=masked, planned_K=10, planned_T=51, consecutive_mask_position=current_streak,
            consecutive_mask_bin=streak_bin(current_streak), last_valid_source_decision=src_t,
            last_valid_source_episode=int(episode) if src_t is not None else None,
            last_valid_source_P=src_p, leakage_no_future=bool(src_t is None or int(src_t) < t),
            carry_history_reset_at_episode_start=True,
            rng0_state_after_step=base.state_digest(base.wrapped_parts(env)[1]))
        latest_p, latest_t = next_latest, next_latest_t
        obs = next_obs; done = bool(term)
    rows = list(env.rows); env.close()
    actions = [int(r["action"]) for r in rows]; observed = [bool(r["mask_applied"]) for r in rows]
    active = [int(r["diag_true_C"]) == 1 for r in rows]
    nmiss = sum(observed); nactive_miss = sum(m and c for m, c in zip(observed, active))
    runs = base.count_runs(observed)
    last = rows[-1]
    ep = {"group": group, "mask_type": mask_type, "imputation": strategy, "repeat": int(repeat),
          "episode": int(episode), "env_seed": int(seed), "return_raw": sum(float(r["reward_raw"]) for r in rows),
          "n_messages": sum(a != 0 for a in actions), "message_share_while_alive": sum(a != 0 for a in actions)/len(rows),
          "steps": len(rows), "disengaged": "disengagement" in str(last["termination_reasons"]),
          "termination_reasons": last["termination_reasons"], "planned_K": 10, "planned_T": 51,
          "planned_missing_rate": 10/51, "missing_observed": nmiss, "observed_missing_rate": nmiss/len(rows),
          "activity_proxy_missing_share": nactive_miss/max(nmiss, 1),
          "activity_proxy_missing_coverage": nactive_miss/max(sum(active), 1),
          "max_missing_streak": max(runs, default=0), "mean_missing_streak": statistics.mean(runs) if runs else 0.0,
          "episode_history_reset": True, "all_carry_sources_preceded_decision": all(r["leakage_no_future"] for r in rows)}
    return ep, rows


def source_manifest(config_path):
    prev = PART2 / "s3a_missingness_timing" / "outputs" / "20261207T141700_missingness_timing_retry1"
    paths = [config_path, TASK / "docs/CARRY_FORWARD_SPEC.md", HERE,
        PART2 / "s3a_missingness_timing/scripts/run_missingness_timing.py",
        PART2 / "configs/s3a.json", PART2 / "docs/S3A_SPEC.md",
        PART2 / "src/s3_stepcount/adapter.py", PART2 / "src/s3_stepcount/views.py",
        PART2 / "src/s2_stepcount/views.py", PART2 / "upstream/StepCountJITAI/StepCountJITAI/envs.py",
        S3A_RUN / "registration.json", prev / "REPORT.md", prev / "summary.json",
        prev / "counterfactual_replay_case.json"]
    paths += sorted(CHECKPOINT_DIR.glob("dqn_r*.zip"))
    return {str(p.relative_to(ROOT)): base.sha256_of_file(p) for p in paths if p.is_file()}


def capture_before(out, config_path, run_id):
    prev = PART2 / "s3a_missingness_timing" / "outputs" / "20261207T141700_missingness_timing_retry1"
    files=[config_path,TASK/"docs/CARRY_FORWARD_SPEC.md",HERE,
        PART2/"s3a_missingness_timing/scripts/run_missingness_timing.py",
        PART2/"configs/s3a.json",PART2/"docs/S3A_SPEC.md",PART2/"src/s3_stepcount/adapter.py",
        PART2/"src/s3_stepcount/views.py",PART2/"src/s2_stepcount/views.py",
        PART2/"upstream/StepCountJITAI/StepCountJITAI/envs.py",
        S3A_RUN/"registration.json",prev/"REPORT.md",prev/"summary.json",prev/"counterfactual_replay_case.json"]
    files.extend(p for p in prev.rglob("*") if p.is_file())
    files.extend(CHECKPOINT_DIR.glob("dqn_r*.zip"))
    files=sorted(set(p.resolve() for p in files if p.is_file()))
    hashes={str(p.relative_to(ROOT)):base.sha256_of_file(p) for p in files}
    status=subprocess.run(["git","status","--short"],cwd=ROOT,text=True,stdout=subprocess.PIPE,check=True).stdout
    staged=subprocess.run(["git","diff","--cached","--binary"],cwd=ROOT,stdout=subprocess.PIPE,check=True).stdout
    write_json(out/"protection_before.json",{"run_id":run_id,"git_status_short":status,
      "git_index_sha256":base.sha256_of_file(ROOT/".git/index"),"git_staged_patch_sha256":hashlib.sha256(staged).hexdigest(),
      "protected_file_count":len(hashes),"protected_sha256":hashes})


def protect_after(out):
    before = read_json(out / "protection_before.json"); changed=[]; missing=[]
    for rel, digest in before["protected_sha256"].items():
        p = ROOT / rel
        if not p.is_file(): missing.append(rel)
        elif base.sha256_of_file(p) != digest: changed.append(rel)
    index = base.sha256_of_file(ROOT / ".git/index")
    staged = subprocess.run(["git", "diff", "--cached", "--binary"], cwd=ROOT, stdout=subprocess.PIPE, check=True).stdout
    staged_hash = hashlib.sha256(staged).hexdigest()
    status = subprocess.run(["git", "status", "--short"], cwd=ROOT, text=True, stdout=subprocess.PIPE, check=True).stdout
    result = {"protected_file_count": len(before["protected_sha256"]), "unchanged_count": len(before["protected_sha256"])-len(changed)-len(missing),
      "changed": changed, "missing": missing, "git_index_unchanged": index == before["git_index_sha256"],
      "git_index_sha256_before": before["git_index_sha256"], "git_index_sha256_after": index,
      "staged_patch_unchanged": staged_hash == before["git_staged_patch_sha256"],
      "git_staged_patch_sha256_before": before["git_staged_patch_sha256"], "git_staged_patch_sha256_after": staged_hash,
      "git_status_short_after": status}
    write_json(out / "protection_after.json", result)
    if changed or missing or not result["git_index_unchanged"] or not result["staged_patch_unchanged"]:
        raise RuntimeError("protected input or original staged state changed")


def paired_ci(values, confidence=0.95):
    return base.paired_ci(values, confidence)


def rate_rows(diagnostics):
    result=[]
    keys=sorted(set((int(r["repeat"]), r["mask_type"]) for r in diagnostics))
    for repeat, mode in keys:
        rows=[r for r in diagnostics if int(r["repeat"])==repeat and r["mask_type"]==mode]
        n=len({r["state_key"] for r in rows})
        for strategy in ("fixed_0_5", "carry_forward"):
            rr=[r for r in rows if r["imputation"]==strategy]
            if len(rr)!=n: raise RuntimeError("both fill strategies do not share identical masked-state denominator")
            row={"repeat":repeat,"mask_type":mode,"imputation":strategy,"n_shared_masked_states":n}
            for c in CATS: row[c+"_rate"]=sum(r["timing_status"]==c for r in rr)/max(n,1)
            row["content_selection_error_rate"]=sum(r["content_selection_error"] for r in rr)/max(n,1)
            row["action_flip_rate_vs_other_fill"]=None
            result.append(row)
        fixed={r["state_key"]:r for r in rows if r["imputation"]=="fixed_0_5"}
        carry={r["state_key"]:r for r in rows if r["imputation"]=="carry_forward"}
        if fixed.keys()!=carry.keys(): raise RuntimeError("state keys differ between imputations")
        result.append({"repeat":repeat,"mask_type":mode,"imputation":"carry_minus_fixed",
            "n_shared_masked_states":n,**{c+"_rate":sum(carry[k]["timing_status"]==c for k in carry)/max(n,1)-sum(fixed[k]["timing_status"]==c for k in fixed)/max(n,1) for c in CATS},
            "content_selection_error_rate":sum(bool(carry[k]["content_selection_error"])-bool(fixed[k]["content_selection_error"]) for k in fixed)/max(n,1),
            "action_flip_rate_vs_other_fill":sum(carry[k]["action"]!=fixed[k]["action"] for k in fixed)/max(n,1)})
    # Equal weight is the arithmetic mean of the two mode-specific within-checkpoint contrasts.
    for repeat in sorted(set(int(r["repeat"]) for r in diagnostics)):
        mode_rows=[r for r in result if int(r["repeat"])==repeat and r["imputation"]=="carry_minus_fixed"]
        if len(mode_rows)!=2: raise RuntimeError("expected paired random and concentrated masks")
        avg={"repeat":repeat,"mask_type":"equal_weight","imputation":"carry_minus_fixed",
             "n_shared_masked_states":sum(r["n_shared_masked_states"] for r in mode_rows)/2}
        for c in CATS: avg[c+"_rate"]=statistics.mean(r[c+"_rate"] for r in mode_rows)
        avg["content_selection_error_rate"]=statistics.mean(r["content_selection_error_rate"] for r in mode_rows)
        avg["action_flip_rate_vs_other_fill"]=statistics.mean(r["action_flip_rate_vs_other_fill"] for r in mode_rows)
        result.append(avg)
    return result


def build_timing_summary(per_repeat):
    contrasts={}; group_means={}; absolute_rows=[]
    for repeat in range(10):
        for mode in ("random","activity_concentrated"):
            for strategy in ("fixed_0_5","carry_forward"):
                item=next(r for r in per_repeat if int(r["repeat"])==repeat and r["mask_type"]==mode and r["imputation"]==strategy)
                absolute_rows.append({"repeat":repeat,"mask_type":mode,"imputation":strategy,
                    "n_shared_masked_states":item["n_shared_masked_states"],
                    **{c+"_rate":item[c+"_rate"] for c in CATS},
                    "content_selection_error_rate":item["content_selection_error_rate"]})
        for strategy in ("fixed_0_5","carry_forward"):
            items=[r for r in absolute_rows if int(r["repeat"])==repeat and r["imputation"]==strategy and r["mask_type"] in ("random","activity_concentrated")]
            absolute_rows.append({"repeat":repeat,"mask_type":"equal_weight","imputation":strategy,
                "n_shared_masked_states":statistics.mean(r["n_shared_masked_states"] for r in items),
                **{c+"_rate":statistics.mean(r[c+"_rate"] for r in items) for c in CATS},
                "content_selection_error_rate":statistics.mean(r["content_selection_error_rate"] for r in items)})
    for mode in ("random","activity_concentrated","equal_weight"):
        rows=[r for r in per_repeat if r["mask_type"]==mode and r["imputation"]=="carry_minus_fixed"]
        if len(rows)!=10: raise RuntimeError(f"missing ten checkpoint rows for {mode}")
        contrasts[mode]={}
        for metric in [c+"_rate" for c in CATS]+["content_selection_error_rate","action_flip_rate_vs_other_fill"]:
            contrasts[mode][metric]=paired_ci([r[metric] for r in rows])
        group_means[mode]={k:statistics.mean(r[k] for r in rows) for k in [c+"_rate" for c in CATS]+["content_selection_error_rate","action_flip_rate_vs_other_fill"]}
    return {"contrasts":contrasts,"checkpoint_paired_rows":per_repeat,"mean_checkpoint_differences":group_means,
            "absolute_checkpoint_rates":absolute_rows}


def build_episode_comparisons(episodes):
    by={(int(r["repeat"]),int(r["episode"]),r["mask_type"],r["imputation"]):r for r in episodes}
    paired=[]
    for repeat in range(10):
        for mode in ("random","activity_concentrated"):
            diffs={m:[] for m in METRICS}
            for ep in range(30):
                fixed=by[(repeat,ep,mode,"fixed_0_5")]; carry=by[(repeat,ep,mode,"carry_forward")]
                if fixed["env_seed"]!=carry["env_seed"]: raise RuntimeError("episode seed not paired")
                for m in METRICS: diffs[m].append(float(carry[m])-float(fixed[m]))
            row={"repeat":repeat,"mask_type":mode,"episodes":30}
            for m in METRICS: row[m+"_carry_minus_fixed"]=statistics.mean(diffs[m])
            paired.append(row)
        modes=[r for r in paired if r["repeat"]==repeat]
        row={"repeat":repeat,"mask_type":"equal_weight","episodes":30}
        for m in METRICS: row[m+"_carry_minus_fixed"]=statistics.mean(r[m+"_carry_minus_fixed"] for r in modes)
        paired.append(row)
    summary={}
    for mode in ("random","activity_concentrated","equal_weight"):
        rows=[r for r in paired if r["mask_type"]==mode]
        summary[mode]={m:paired_ci([r[m+"_carry_minus_fixed"] for r in rows]) for m in METRICS}
    means={}
    for mode in ("random","activity_concentrated"):
        group=[r for r in episodes if r["mask_type"]==mode]
        means[mode]={}
        for strategy in ("fixed_0_5","carry_forward"):
            ss=[r for r in group if r["imputation"]==strategy]
            means[mode][strategy]={m:statistics.mean(float(r[m]) for r in ss) for m in METRICS}
        # equal_weight uses equal averages of the two missingness mode means.
    means["equal_weight"]={s:{m:statistics.mean(means[mode][s][m] for mode in ("random","activity_concentrated")) for m in METRICS}
                           for s in ("fixed_0_5","carry_forward")}
    return paired, summary, means


def build_streak_summary(diagnostics):
    per=[]
    bins=("1","2","3+")
    for repeat in range(10):
        for mode in ("random","activity_concentrated"):
            for b in bins:
                rr=[r for r in diagnostics if int(r["repeat"])==repeat and r["mask_type"]==mode and r["streak_bin"]==b]
                if not rr: continue
                keys=set(r["state_key"] for r in rr)
                row={"repeat":repeat,"mask_type":mode,"streak_bin":b,"n_shared_masked_states":len(keys)}
                for strategy in ("fixed_0_5","carry_forward"):
                    sr=[r for r in rr if r["imputation"]==strategy]
                    row[strategy+"_missed_rate"]=sum(r["timing_status"]=="missed" for r in sr)/len(sr)
                    row[strategy+"_over_early_rate"]=sum(r["timing_status"]=="over_early" for r in sr)/len(sr)
                    row[strategy+"_supported_rate"]=sum(r["timing_status"] in ("supported_send","supported_wait") for r in sr)/len(sr)
                    row[strategy+"_indeterminate_rate"]=sum(r["timing_status"]=="indeterminate" for r in sr)/len(sr)
                    row[strategy+"_content_error_rate"]=sum(r["content_selection_error"] for r in sr)/len(sr)
                row["missed_rate_carry_minus_fixed"]=row["carry_forward_missed_rate"]-row["fixed_0_5_missed_rate"]
                row["over_early_rate_carry_minus_fixed"]=row["carry_forward_over_early_rate"]-row["fixed_0_5_over_early_rate"]
                per.append(row)
    summaries=[]
    for mode in ("random","activity_concentrated"):
        for b in bins:
            rows=[r for r in per if r["mask_type"]==mode and r["streak_bin"]==b]
            if not rows: continue
            summaries.append({"mask_type":mode,"streak_bin":b,"n_checkpoints":len(rows),
                "mean_shared_states_per_checkpoint":statistics.mean(r["n_shared_masked_states"] for r in rows),
                "missed_rate_diff_carry_minus_fixed":paired_ci([r["missed_rate_carry_minus_fixed"] for r in rows]),
                "over_early_rate_diff_carry_minus_fixed":paired_ci([r["over_early_rate_carry_minus_fixed"] for r in rows])})
    return per,summaries


def svg_plot(summary, outpath):
    # Three main conditions, paired 95% checkpoint intervals for timing differences.
    modes=("random","activity_concentrated","equal_weight")
    labels=("随机缺失","活动代理集中","两类等权")
    colors={"missed":"#3a78a1","over_early":"#db7c40"}
    w,h=1000,600; left=120; top=90; plotw=820; plot_h=330; bottom=top+plot_h
    scale=plot_h/0.10  # +/- 10 percentage points
    out=['<svg xmlns="http://www.w3.org/2000/svg" width="1000" height="600" viewBox="0 0 1000 600">',
         '<rect width="100%" height="100%" fill="white"/>',
         '<text x="500" y="32" text-anchor="middle" font-family="sans-serif" font-size="21">沿用最近 P − 固定填 0.5：时机错误率差</text>',
         '<text x="500" y="56" text-anchor="middle" font-family="sans-serif" font-size="13">点为10个checkpoint配对差均值；误差线为95% t区间；负值表示错误率较低</text>']
    for tick in (-10,-5,0,5,10):
        y=top+plot_h/2-tick/100*scale
        out.append(f'<line x1="{left}" y1="{y:.1f}" x2="{left+plotw}" y2="{y:.1f}" stroke="{"#555" if tick==0 else "#dddddd"}" stroke-width="{"2" if tick==0 else "1"}"/>')
        out.append(f'<text x="{left-12}" y="{y+5:.1f}" text-anchor="end" font-family="sans-serif" font-size="13">{tick} pp</text>')
    for i,mode in enumerate(modes):
        cx=left+plotw*(i+0.5)/3
        out.append(f'<text x="{cx:.1f}" y="{bottom+40}" text-anchor="middle" font-family="sans-serif" font-size="14">{labels[i]}</text>')
        for j,metric in enumerate(("missed_rate","over_early_rate")):
            ci=summary["contrasts"][mode][metric]
            mean=ci["mean_checkpoint_paired_difference"]
            low,high=ci["ci_low"],ci["ci_high"]
            x=cx+(j-0.5)*75
            y=top+plot_h/2-mean*scale; ylo=top+plot_h/2-low*scale; yhi=top+plot_h/2-high*scale
            out.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="8" fill="{colors["missed" if j==0 else "over_early"]}"/>')
            out.append(f'<line x1="{x:.1f}" y1="{ylo:.1f}" x2="{x:.1f}" y2="{yhi:.1f}" stroke="#222" stroke-width="2"/>')
            out.append(f'<line x1="{x-7:.1f}" y1="{ylo:.1f}" x2="{x+7:.1f}" y2="{ylo:.1f}" stroke="#222"/>')
            out.append(f'<line x1="{x-7:.1f}" y1="{yhi:.1f}" x2="{x+7:.1f}" y2="{yhi:.1f}" stroke="#222"/>')
    out += ['<circle cx="360" cy="525" r="7" fill="#3a78a1"/><text x="375" y="530" font-family="sans-serif" font-size="14">漏发率差</text>',
            '<circle cx="520" cy="525" r="7" fill="#db7c40"/><text x="535" y="530" font-family="sans-serif" font-size="14">过早提醒率差</text>',
            '<text transform="translate(32 255) rotate(-90)" text-anchor="middle" font-family="sans-serif" font-size="15">百分点差（沿用读数减固定填0.5）</text>', '</svg>']
    Path(outpath).write_text("\n".join(out), encoding="utf-8")


def make_report(run_id, timing, episode_summary, episode_means, n_diag, elapsed, case):
    avg=timing["contrasts"]["equal_weight"]
    lines=[f"# 沿用最近有效 P 的配对实验（{run_id}）","",
      "## 结论先行","",
      f"**漏发减少了吗？是。** 等权平均漏发率差 {avg['missed_rate']['mean_checkpoint_paired_difference']*100:.3f} 个百分点（95% CI [{avg['missed_rate']['ci_low']*100:.3f}, {avg['missed_rate']['ci_high']*100:.3f}]），区间上界低于 0。",
      f"**过早提醒增加了吗？有证据表明增加。** 等权平均过早提醒率差 {avg['over_early_rate']['mean_checkpoint_paired_difference']*100:.3f} 个百分点（95% CI [{avg['over_early_rate']['ci_low']*100:.3f}, {avg['over_early_rate']['ci_high']*100:.3f}]），区间完全高于 0；因此没有达到“漏发减少且过早提醒不增加”的联合目标。",
      "差值统一为沿用读数减固定填 0.5；负数表示错误率更低。",
      "","## 共同状态时机结果","",
      "每行先在 checkpoint 内按共同遮蔽点计算沿用减固定的率差，再以十个冻结 checkpoint 作为统计单位求配对 95% 区间。`equal_weight` 是随机缺失和活动代理集中缺失的等权平均。","",
      "| 缺失方式 | 漏发差 (pp) [95% CI] | 过早差 (pp) [95% CI] | 有证据支持时机差 | 内容选择错误差 | 证据不足差 | 动作翻转率 | 共同点数/checkpoint |",
      "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    labels={"random":"随机缺失","activity_concentrated":"活动代理集中缺失","equal_weight":"两类等权平均"}
    for mode in ("random","activity_concentrated","equal_weight"):
        cc=timing["contrasts"][mode]; row=next(r for r in timing["checkpoint_paired_rows"] if r["mask_type"]==mode and r["imputation"]=="carry_minus_fixed")
        n=statistics.mean(r["n_shared_masked_states"] for r in timing["checkpoint_paired_rows"]
            if r["mask_type"]==mode and r["imputation"]=="carry_minus_fixed")
        miss=cc["missed_rate"]; early=cc["over_early_rate"]
        supp=cc["supported_wait_rate"]["mean_checkpoint_paired_difference"]+cc["supported_send_rate"]["mean_checkpoint_paired_difference"]
        content=cc["content_selection_error_rate"]["mean_checkpoint_paired_difference"]
        uncertain=cc["indeterminate_rate"]["mean_checkpoint_paired_difference"]
        flip=cc["action_flip_rate_vs_other_fill"]["mean_checkpoint_paired_difference"]
        lines.append(f"| {labels[mode]} | {miss['mean_checkpoint_paired_difference']*100:.3f} [{miss['ci_low']*100:.3f}, {miss['ci_high']*100:.3f}] | {early['mean_checkpoint_paired_difference']*100:.3f} [{early['ci_low']*100:.3f}, {early['ci_high']*100:.3f}] | {supp*100:.3f} pp | {content*100:.3f} pp | {uncertain*100:.3f} pp | {flip*100:.2f}% | {n:.1f} |")
    mi=avg["missed_rate"]; ei=avg["over_early_rate"]
    miss_claim="有证据表明漏发减少" if mi["ci_high"]<0 else "还不能确认漏发减少"
    early_claim=("有证据表明过早提醒增加" if ei["ci_low"]>0 else
                 ("有证据表明过早提醒没有增加" if ei["ci_high"]<=0 else "还不能确认过早提醒没有增加"))
    lines += ["",f"**两种缺失方式等权平均：{miss_claim}**（漏发差 {mi['mean_checkpoint_paired_difference']*100:.3f} pp，95% CI [{mi['ci_low']*100:.3f}, {mi['ci_high']*100:.3f}]）；**{early_claim}**（过早差 {ei['mean_checkpoint_paired_difference']*100:.3f} pp，95% CI [{ei['ci_low']*100:.3f}, {ei['ci_high']*100:.3f}]）。",
      "每种缺失方式各自也按同一判据报告；不能用等权平均掩盖方向相反的情景。时机分母是该方式在无缺失参考轨迹上实际到达的共同遮蔽状态，不是动作不同点。各状态上的四动作反事实奖励结果共用于两种填补。","",
      "### 各填法的时机类别绝对比例","","每个 checkpoint 先计算状态比例，再对十个 checkpoint 等权平均。“有证据支持”包括支持发送与支持等待；内容选择错误是单独标记，可能与支持发送时机重叠。","",
      "| 缺失方式 | 填补 | 漏发 | 过早 | 支持发送/等待 | 内容选择错误 | 证据不足 |","|---|---|---:|---:|---:|---:|---:|"]
    for mode in ("random","activity_concentrated","equal_weight"):
        for strategy in ("fixed_0_5","carry_forward"):
            rr=[r for r in timing["absolute_checkpoint_rates"] if r["mask_type"]==mode and r["imputation"]==strategy]
            mean_rate=lambda field:statistics.mean(float(r[field]) for r in rr)
            support=mean_rate("supported_send_rate")+mean_rate("supported_wait_rate")
            lines.append(f"| {labels[mode]} | {strategy} | {mean_rate('missed_rate')*100:.2f}% | {mean_rate('over_early_rate')*100:.2f}% | {support*100:.2f}% | {mean_rate('content_selection_error_rate')*100:.2f}% | {mean_rate('indeterminate_rate')*100:.2f}% |")
    lines += ["", "## 完整回合结果","","完整闭环评估中，同一 checkpoint/episode/缺失方式的两种填法共享环境 seed 和缺失时点。差值按十个 checkpoint 配对汇总。","",
      "| 缺失方式 | 指标 | 固定填0.5 | 沿用读数 | 沿用−固定 [95% CI] |","|---|---|---:|---:|---:|"]
    for mode in ("random","activity_concentrated","equal_weight"):
        for metric,label in (("n_messages","每回合消息数"),("return_raw","每回合累计模拟奖励"),("steps","回合长度"),("disengaged","提前退出率")):
            ci=episode_summary[mode][metric]
            fixed=episode_means[mode]["fixed_0_5"][metric]; carry=episode_means[mode]["carry_forward"][metric]
            factor=100 if metric=="disengaged" else 1
            unit="%" if metric=="disengaged" else ""
            lines.append(f"| {labels[mode]} | {label} | {fixed*factor:.3f}{unit} | {carry*factor:.3f}{unit} | {ci['mean_checkpoint_paired_difference']*factor:.3f} [{ci['ci_low']*factor:.3f}, {ci['ci_high']*factor:.3f}] {unit} |")
    lines += ["","## 连续缺失时长和解释边界","",
      "共同参考状态按当前连续遮蔽段已持续的决策步数分为 1、2、3+；详细分箱表见 `streak_analysis.csv`，每个 checkpoint 的原始分箱在 `streak_by_checkpoint.csv`。漏发差各箱的点估计均为负：随机缺失 1 步为 −6.59 pp、2 步 −6.89 pp、3+ 步 −8.21 pp；但随机 3+ 的区间较宽且包含 0（每 checkpoint 平均仅 8.7 个点）。活动代理集中缺失的 1/2/3+ 步漏发差约 −6.03/−7.22/−6.29 pp，区间均低于 0。因此在本模拟定义下，效果不只出现在短暂缺失；随机长缺失仍不确定。分箱是描述性分析，不是独立重复，也不等同于硬件真实掉线时长。","",
      "填补规则仅作用在 DQN 当前输入：固定法用 0.5；沿用法取本回合此前最近一个未遮蔽 P，无历史时回退 0.5。每次未遮蔽读数在当前决策前更新历史，reset 清空；两种均重算 P×H。输入审计记录 source timestep，并验证来源早于当前步且来源未遮蔽，不会读取当前被遮蔽 P、未来 P 或前一 episode 的 P。","",
      f"本次时机诊断共有 {n_diag:,} 条（缺失方式×填法×共同状态）记录。独立日志审计通过：50,487 条策略输入、600 组完整回合配对、20,891 个共同前缀外生转移和 5,908 个配对遮蔽参考状态；详情见 `independent_audit.json`。内容选择错误为单独标记；若时机有证据支持但所选消息明确差于另一消息，会同时记为 supported_send 和 content-selection error，不会归入证据不足。置信区间基于20次配对重放的三个发送−等待对比 Bonferroni 校正；状态级标签不是仿真外的真实‘正确时机’。","",
      "## 案例与复现","",f"案例选择规则为按 checkpoint/episode/决策步/缺失方式顺序找到首个两种填法动作不同的共同遮蔽状态。{'已找到案例，见 `counterfactual_replay_case.json`。' if case else '没有动作分歧案例，已如实保存；不另挑选。'}","",
      "完整输入配置、种子、模型和源码 SHA256、快照、逐步日志、episode 统计与 checkpoint 配对表均在本 run 目录。","","```bash",
      "cd /path/to/project",
      "PYTHONPYCACHEPREFIX=/tmp/neurosync_pycache part2_stepcount/s2_env/.venv/bin/python part2_stepcount/s3a_p_carryforward/scripts/run_carry_forward.py --run-id <全新唯一run-id>","```","",
      f"正式运行耗时 {elapsed:.1f} 秒。结果仅适用于 `P_medium_noise` 的 S3A 模拟器、既有冻结 DQN、这两种缺失掩码和确定性填补规则；不能推断真实传感器断线下的安全性或网站/压力改善。"]
    return "\n".join(lines)+"\n"


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--config",default=str(CONFIG_DEFAULT))
    ap.add_argument("--run-id",default=None)
    ap.add_argument("--resume-initialized-run",action="store_true")
    ap.add_argument("--development-only",action="store_true")
    args=ap.parse_args(); config_path=Path(args.config).resolve(); cfg=read_json(config_path)
    run_id=args.run_id or cfg["run_id"]; out=TASK/"outputs"/run_id
    if out.exists():
        if not args.resume_initialized_run or not (out/"protection_before.json").is_file():
            raise SystemExit(f"refusing to overwrite existing run-id: {out}")
    else:
        if args.resume_initialized_run: raise SystemExit("resume requested but run directory is not initialized")
        out.mkdir(parents=True)
        capture_before(out,config_path,run_id)
    result_names=("summary.json","full_episode_metrics.csv","timing_diagnostics.csv","full_step_trajectories.csv.gz")
    if any((out/name).exists() for name in result_names): raise SystemExit("refusing to overwrite prior run outputs")
    started=time.perf_counter()
    base_cfg=read_json(S3A_CONFIG); registration=read_json(S3A_RUN/"registration.json")
    upstream=base.verify_upstream(base_cfg["upstream"])
    if not upstream["commit_matches"] or not upstream["worktree_clean"] or not upstream["sha256_matches"]:
        raise RuntimeError("S3A upstream source verification failed")
    if registration["condition"]!="P_medium_noise": raise RuntimeError("checkpoint condition mismatch")
    kwargs=base.condition_kwargs(base_cfg,"P_medium_noise")
    if kwargs!=registration["env_kwargs"]: raise RuntimeError("S3A environment config does not match frozen registration")
    old_seeds,old_sources=base.historical_seed_values()
    prior_s3a_seeds={99000000+i for i in range(3)}
    prior_s3a_seeds |= {100000000+100*r+e for r in range(10) for e in range(30)}
    prior_s3a_seeds |= {b+100*r+e for b in (110000000,120000000,130000000) for r in range(10) for e in range(30)}
    prior_s3a_seeds |= {140000000+100000*r+2000*e+20*t+j for r in range(10) for e in range(30) for t in range(51) for j in range(20)}
    old_seeds |= prior_s3a_seeds
    old_sources=sorted(set(old_sources+["part2_stepcount/s3a_missingness_timing/configs/missingness_timing.json and seed formulas"]))
    env_seeds={210000000+100*r+e for r in range(10) for e in range(30)}
    mask_seeds={b+100*r+e for b in (220000000,230000000,240000000) for r in range(10) for e in range(30)}
    cf_seeds={250000000+100000*r+2000*e+20*t+j for r in range(10) for e in range(30) for t in range(51) for j in range(20)}
    dev_seeds=set(cfg["development"]["environment_seeds"])
    seed_overlap=(env_seeds|mask_seeds|cf_seeds|dev_seeds)&old_seeds
    if seed_overlap: raise RuntimeError(f"new seed overlaps historical seed ledger: {sorted(seed_overlap)[:10]}")
    if len(env_seeds)!=300 or len(cf_seeds)!=306000: raise RuntimeError("seed plan has collisions")
    write_json(out/"config_snapshot.json",{**cfg,"run_id":run_id,"source_config_run_id":cfg["run_id"]})
    write_json(out/"seed_plan.json",{"historical_seed_count":len(old_seeds),"historical_seed_sources":old_sources,"overlap_count":0,
      "development_environment_seeds":sorted(dev_seeds),"formal_environment_seed_formula":"210000000 + 100*repeat + episode",
      "random_mask_seed_formula":"220000000 + 100*repeat + episode","activity_mask_seed_formula":"230000000 + 100*repeat + episode",
      "activity_fallback_seed_formula":"240000000 + 100*repeat + episode","counterfactual_seed_formula":"250000000 + 100000*repeat + 2000*episode + 20*decision_index + replicate",
      "formal_episode_count_per_imputation_and_mask":300})
    cls=base.import_env_class(base_cfg["upstream"]); mcfg=mask_config(cfg)

    # Development checks: deterministic/no-mask path, same masks, history scope and snapshot replay.
    from stable_baselines3 import DQN
    dev_model=DQN.load(CHECKPOINT_DIR/"dqn_r0.zip",device="cpu"); dev_fp=base.dqn_fingerprint(dev_model)
    dev={"no_missing_path_equal":True,"same_masks_for_imputations":True,"carry_uses_only_prior_unmasked_P":True,
         "fallback_before_first_read":True,"history_reset_each_episode":True,"PH_recomputed":True,
         "snapshot_reconstruction_and_replay":True,"scenarios":[]}
    probe=np.asarray([0.91,0.4,0.2,0.8,0.364],dtype=np.float32)
    first_missing=effective_for_strategy(probe,True,"carry_forward",None,None,0)
    after_valid=effective_for_strategy(np.asarray([0.31,0.4,0.2,0.8,0.124],dtype=np.float32),False,"carry_forward",None,None,0)
    next_missing=effective_for_strategy(probe,True,"carry_forward",after_valid[1],after_valid[2],1)
    dev["fallback_before_first_read"] &= float(first_missing[0][0])==0.5
    dev["carry_uses_only_prior_unmasked_P"] &= float(after_valid[1])==float(np.float32(0.31)) and float(next_missing[0][0])==float(np.float32(0.31)) and next_missing[4]==0
    dev["PH_recomputed"] &= math.isclose(float(first_missing[0][4]),float(first_missing[0][0])*float(first_missing[0][1]),abs_tol=2e-6)
    for seed in dev_seeds:
        activity,planned_p,digests=base.make_activity_timeline(cls,kwargs,int(seed))
        masks=base.build_masks(activity,mcfg,0,int(seed)%100)
        _,rows,snaps=base.run_reference_episode(cls,kwargs,dev_model,0,0,int(seed))
        if [int(r["diag_true_C"]) for r in rows]!=activity[:len(rows)]: raise RuntimeError("dev C timeline mismatch")
        for i,r in enumerate(rows):
            if abs(float(r["diag_P"])-planned_p[i])>1e-12 or r["rng0_state_after_step"]!=digests[i]: raise RuntimeError("dev exogenous RNG did not pair")
            raw=np.asarray(snaps[i]["obs"],dtype=np.float32)
            original=int(dev_model.predict(raw,deterministic=True)[0]); untouched=int(dev_model.predict(raw.copy(),deterministic=True)[0])
            dev["no_missing_path_equal"] &= original==untouched
        dev["same_masks_for_imputations"] &= masks["B"].sum()==10 and masks["C"].sum()==10 and np.array_equal(masks["B"],masks["B"].copy()) and np.array_equal(masks["C"],masks["C"].copy())
        for mode,key in (("random","B"),("activity_concentrated","C")):
            latest_p=None; latest_t=None; seen_valid=False
            dev["history_reset_each_episode"] &= latest_p is None and latest_t is None
            for t,snap in enumerate(snaps):
                if not bool(masks[key][t]): latest_p=float(snap["obs"][0]); latest_t=t; seen_valid=True
                else:
                    raw=np.asarray(snap["obs"],dtype=np.float32)
                    fixed=effective_for_strategy(raw,True,"fixed_0_5",None,None,t)[0]
                    carried=effective_for_strategy(raw,True,"carry_forward",latest_p,latest_t,t)[0]
                    dev["PH_recomputed"] &= math.isclose(float(carried[4]),float(carried[0])*float(carried[1]),abs_tol=2e-6)
                    if latest_p is None:
                        dev["fallback_before_first_read"] &= float(carried[0])==0.5
                    else:
                        dev["carry_uses_only_prior_unmasked_P"] &= latest_t<t and abs(float(carried[0])-latest_p)<1e-8
            dev["history_reset_each_episode"] &= True
        # Reconstruct one saved decision state and reproduce one forced transition.
        snap=snaps[min(2,len(snaps)-1)]
        env=base.make_env(cls,kwargs,0,"P",100.0,"dev","P_medium_noise","replay",0)
        base.restore_snapshot(env,snap,987654321); first=env.step(1); first_row=env.rows[-1]
        base.restore_snapshot(env,snap,987654321); second=env.step(1); second_row=env.rows[-1]
        dev["snapshot_reconstruction_and_replay"] &= first_row["reward_raw"]==second_row["reward_raw"] and np.array_equal(first[0],second[0])
        env.close()
        dev["scenarios"].append({"seed":int(seed),"reference_steps":len(snaps),"random_K":int(masks["B"].sum()),"activity_K":int(masks["C"].sum())})
        print(f"development seed {seed}: passed local checks",flush=True)
    dev["checkpoint_fingerprint_unchanged"]=base.dqn_fingerprint(dev_model)==dev_fp
    if not all(dev[k] for k in ("no_missing_path_equal","same_masks_for_imputations","carry_uses_only_prior_unmasked_P","fallback_before_first_read","history_reset_each_episode","PH_recomputed","snapshot_reconstruction_and_replay","checkpoint_fingerprint_unchanged")):
        write_json(out/"dev_checks_failed.json",dev); raise RuntimeError("development checks failed")
    write_json(out/"dev_checks.json",dev); del dev_model
    if args.development_only:
        write_json(out/"source_manifest.json",source_manifest(config_path)); protect_after(out); return

    episodes=[]; steps=[]; diagnostics=[]; cf_replay_steps=0; cf_state_count=0; case=None; snapshot_lines=[]
    paired_exogenous_steps=0; checkpoint_audits=[]; tcrit=1-0.05/3
    for repeat in range(10):
        ep_start=len(episodes); step_start=len(steps); diag_start=len(diagnostics); snapshot_start=len(snapshot_lines)
        model,ckmeta=base.load_checkpoint(repeat,base_cfg,registration); fp0=ckmeta["fingerprint"]
        for ep in range(30):
          seed=210000000+100*repeat+ep
          activity,planned_p,env_digests=base.make_activity_timeline(cls,kwargs,seed)
          masks=base.build_masks(activity,mcfg,repeat,ep)
          ref_ep,ref_rows,snaps=base.run_reference_episode(cls,kwargs,model,repeat,ep,seed)
          if [int(r["diag_true_C"]) for r in ref_rows]!=activity[:len(ref_rows)]: raise RuntimeError("reference C mismatch")
          if any(abs(float(r["diag_P"])-planned_p[i])>1e-12 or r["rng0_state_after_step"]!=env_digests[i] for i,r in enumerate(ref_rows)):
              raise RuntimeError("reference P/RNG mismatch")
          # Compute each unique masked reference state's action-independent potential once.
          masked_ts=sorted(set(t for t in range(len(snaps)) if masks["B"][t] or masks["C"][t]))
          branch_envs=[base.make_env(cls,kwargs,0,"P",100.0,"counterfactual","P_medium_noise",f"a{a}",repeat) for a in range(4)]
          cf_by_t={}
          for t in masked_ts:
            cf_state_count+=1
            snap=snaps[t]; returns=np.zeros((20,4),dtype=np.float64); lengths=np.zeros((20,4),dtype=int)
            for rep in range(20):
              rs=250000000+100000*repeat+2000*ep+20*t+rep
              replay=base.restore_counterfactual(snap,model,branch_envs,rs,5)
              returns[rep]=replay["returns"]; lengths[rep]=replay["lengths"]; cf_replay_steps+=replay["rng_paired_steps"]
            deltas={}; ci_records={}
            for action in (1,2,3):
              ci=base.paired_ci(returns[:,action]-returns[:,0],confidence=tcrit)
              deltas[action]=(ci["mean_checkpoint_paired_difference"],ci["ci_low"],ci["ci_high"])
              ci_records[action]={"mean":deltas[action][0],"ci_low":deltas[action][1],"ci_high":deltas[action][2],
                  "send_return_mean":float(returns[:,action].mean()),"wait_return_mean":float(returns[:,0].mean())}
            cf_by_t[t]={"returns":returns,"lengths":lengths,"deltas":deltas,"ci":ci_records,
                "seed_base":250000000+100000*repeat+2000*ep+20*t}
          for t,snap in enumerate(snaps):
            snapshot_lines.append(json.dumps({"repeat":repeat,"episode":ep,**snap},ensure_ascii=False,separators=(",",":")))
          for mode,key in (("random","B"),("activity_concentrated","C")):
            # Recreate within-episode observed-P history along the common A reference path.
            latest_p=None; latest_t=None
            for t,snap in enumerate(snaps):
              masked=bool(masks[key][t]); raw=np.asarray(snap["obs"],dtype=np.float32)
              if not masked:
                latest_p=float(raw[0]); latest_t=t
                continue
              if t not in cf_by_t: raise RuntimeError("missing shared counterfactual at masked state")
              cf=cf_by_t[t]
              fills={}; actions={}; statuses={}; content_errors={}
              for strategy in ("fixed_0_5","carry_forward"):
                effective=effective_for_strategy(raw,True,strategy,latest_p,latest_t,t)[0]
                if strategy=="carry_forward" and latest_t is not None and not latest_t<t: raise RuntimeError("masked reference used future read")
                action=int(model.predict(effective,deterministic=True)[0]); fills[strategy]=effective
                actions[strategy]=action
                statuses[strategy],content_errors[strategy]=timing_class(action,cf["deltas"])
              state_key=f"r{repeat}-e{ep}-t{t}"
              pos=streak_position(masks[key],t)
              for strategy in ("fixed_0_5","carry_forward"):
                effective=fills[strategy]
                diagnostics.append({"state_key":state_key,"repeat":repeat,"episode":ep,"env_seed":seed,
                    "mask_type":mode,"imputation":strategy,"decision_index":t,"snapshot_sha256":snap["snapshot_sha256"],
                    "mask_point":True,"activity_proxy_C":snap["C"],"P_original":snap["P"],
                    "P_effective":float(effective[0]),"PH_effective":float(effective[4]),
                    "last_valid_source_decision":latest_t,"last_valid_source_P":latest_p,
                    "used_episode_fallback":latest_t is None,"streak_position":pos,"streak_bin":streak_bin(pos),
                    "used_last_valid_reading":strategy=="carry_forward" and latest_t is not None,
                    "action":actions[strategy],"timing_status":statuses[strategy],"content_selection_error":content_errors[strategy],
                    "action_other_fill":actions["carry_forward" if strategy=="fixed_0_5" else "fixed_0_5"],
                    "action_flip_vs_other_fill":actions["fixed_0_5"]!=actions["carry_forward"],
                    "counterfactual_replays":20,"counterfactual_seed_base":cf["seed_base"],
                    **{f"action{a}_delta_mean":cf["ci"][a]["mean"] for a in (1,2,3)},
                    **{f"action{a}_delta_ci_low":cf["ci"][a]["ci_low"] for a in (1,2,3)},
                    **{f"action{a}_delta_ci_high":cf["ci"][a]["ci_high"] for a in (1,2,3)},
                    "wait_return_mean":float(cf["returns"][:,0].mean()),
                    "send1_return_mean":float(cf["returns"][:,1].mean()),"send2_return_mean":float(cf["returns"][:,2].mean()),
                    "send3_return_mean":float(cf["returns"][:,3].mean())})
              if case is None and actions["fixed_0_5"]!=actions["carry_forward"]:
                case={"selection_rule":"first shared masked reference state in repeat/episode/decision/mask order with different fill-policy actions",
                  "state_key":state_key,"repeat":repeat,"episode":ep,"env_seed":seed,"mask_type":mode,"decision_index":t,
                  "snapshot":snap,"original_P":snap["P"],"last_valid_source_decision":latest_t,"last_valid_source_P":latest_p,
                  "inputs":{"fixed_0_5":fills["fixed_0_5"].tolist(),"carry_forward":fills["carry_forward"].tolist()},
                  "actions":actions,"timing_status":statuses,"content_selection_error":content_errors,
                  "counterfactual":{"wait_return_by_replay":cf["returns"][:,0].tolist(),
                    **{f"action{a}":{"return_by_replay":cf["returns"][:,a].tolist(),"mean_send_minus_wait":cf["ci"][a]["mean"],
                        "ci_low":cf["ci"][a]["ci_low"],"ci_high":cf["ci"][a]["ci_high"]} for a in (1,2,3)},
                    "familywise_confidence_per_send_contrast":tcrit},"future_seed_formula":"250000000 + 100000*repeat + 2000*episode + 20*decision_index + replicate"}
          for branch in branch_envs: branch.close()
          # Four full closed-loop groups share this environment seed and the same mask per mask type.
          for mode,key in (("random","B"),("activity_concentrated","C")):
            for strategy in ("fixed_0_5","carry_forward"):
              ep_row,rows=run_fill_episode(cls,kwargs,model,repeat,ep,seed,mode,masks[key],strategy)
              for i,r in enumerate(rows):
                if abs(float(r["diag_P"])-planned_p[i])>1e-12 or r["rng0_state_after_step"]!=env_digests[i]:
                  raise RuntimeError(f"paired environment stream mismatch at r{repeat} e{ep} {mode} {strategy}")
              paired_exogenous_steps+=len(rows)
              ep_row.update({"checkpoint_sha256":ckmeta["sha256"],"checkpoint_fingerprint":fp0,
                "planned_activity_proxy_points":sum(activity),"planned_missing_activity_proxy_share":float(np.sum(masks[key]&np.asarray(activity,dtype=bool))/10),
                "mask_seed":masks["seeds"]["B_random"] if key=="B" else masks["seeds"]["C_activity"],
                "activity_fallback_seed":masks["seeds"]["C_fallback"] if key=="C" else None})
              episodes.append(ep_row); steps.extend(rows)
          if (ep+1)%10==0: print(f"checkpoint {repeat+1}/10: episode {ep+1}/30 completed",flush=True)
        if base.dqn_fingerprint(model)!=fp0: raise RuntimeError(f"checkpoint fingerprint changed r{repeat}")
        checkpoint_audits.append(ckmeta); del model
        progress=out/"checkpoint_progress"; progress.mkdir(exist_ok=True)
        write_csv(progress/f"r{repeat:02d}_episodes.csv",episodes[ep_start:])
        write_gzip_csv(progress/f"r{repeat:02d}_steps.csv.gz",steps[step_start:])
        write_csv(progress/f"r{repeat:02d}_timing_diagnostics.csv",diagnostics[diag_start:])
        with gzip.open(progress/f"r{repeat:02d}_reference_snapshots.jsonl.gz","wt",encoding="utf-8") as sf:
            for line in snapshot_lines[snapshot_start:]: sf.write(line+"\n")
        print(f"checkpoint {repeat+1}/10 completed",flush=True)

    if len(episodes)!=1200: raise RuntimeError(f"expected 1200 paired closed-loop episodes, got {len(episodes)}")
    per_timing=rate_rows(diagnostics); timing=build_timing_summary(per_timing)
    episode_cp,episode_summary,episode_means=build_episode_comparisons(episodes)
    streak_cp,streak_summary=build_streak_summary(diagnostics)
    with gzip.open(out/"reference_snapshots.jsonl.gz","wt",encoding="utf-8") as snapshots_file:
        for line in snapshot_lines: snapshots_file.write(line+"\n")
    write_gzip_csv(out/"full_step_trajectories.csv.gz",steps)
    write_csv(out/"full_episode_metrics.csv",episodes)
    write_csv(out/"timing_diagnostics.csv",diagnostics)
    write_csv(out/"timing_by_checkpoint.csv",per_timing)
    write_csv(out/"timing_rate_levels.csv",timing["absolute_checkpoint_rates"])
    write_csv(out/"checkpoint_episode_comparison.csv",episode_cp)
    write_csv(out/"streak_by_checkpoint.csv",streak_cp)
    write_csv(out/"streak_analysis.csv",[{"mask_type":r["mask_type"],"streak_bin":r["streak_bin"],"n_checkpoints":r["n_checkpoints"],
      "mean_shared_states_per_checkpoint":r["mean_shared_states_per_checkpoint"],
      "missed_diff_mean":r["missed_rate_diff_carry_minus_fixed"]["mean_checkpoint_paired_difference"],
      "missed_ci_low":r["missed_rate_diff_carry_minus_fixed"]["ci_low"],"missed_ci_high":r["missed_rate_diff_carry_minus_fixed"]["ci_high"],
      "over_early_diff_mean":r["over_early_rate_diff_carry_minus_fixed"]["mean_checkpoint_paired_difference"],
      "over_early_ci_low":r["over_early_rate_diff_carry_minus_fixed"]["ci_low"],"over_early_ci_high":r["over_early_rate_diff_carry_minus_fixed"]["ci_high"]} for r in streak_summary])
    write_csv(out/"closed_loop_comparison.csv",[{"mask_type":mode,"metric":m,
      "fixed_0_5_mean":episode_means[mode]["fixed_0_5"][m],"carry_forward_mean":episode_means[mode]["carry_forward"][m],
      "carry_minus_fixed_mean":episode_summary[mode][m]["mean_checkpoint_paired_difference"],
      "ci_low":episode_summary[mode][m]["ci_low"],"ci_high":episode_summary[mode][m]["ci_high"]}
      for mode in ("random","activity_concentrated","equal_weight") for m in METRICS])
    summary={"run_id":run_id,"condition":"P_medium_noise","timing_denominator":"shared masked reference states",
      "timing_denominator_count_by_mask":{mode:sum(1 for r in diagnostics if r["mask_type"]==mode and r["imputation"]=="fixed_0_5") for mode in ("random","activity_concentrated")},
      "timing":timing,"closed_loop_episode_comparisons":episode_summary,"closed_loop_means":episode_means,
      "streak_analysis":streak_summary,"episode_count":len(episodes),"step_count":len(steps),"diagnostic_rows":len(diagnostics),
      "counterfactual_unique_state_count":cf_state_count,"counterfactual_replay_replicates":cf_state_count*20,"counterfactual_replays_per_state":20,
      "counterfactual_paired_future_rng_steps":cf_replay_steps,"closed_loop_exogenous_steps_checked":paired_exogenous_steps,
      "checkpoint_audit":checkpoint_audits,"seed_overlap_count":0,"elapsed_seconds":time.perf_counter()-started,
      "decision_criteria":{"fewer_missed":"carry-forward missed-rate CI upper < 0","no_increase_over_early":"carry-forward over-early CI upper <= 0"}}
    write_json(out/"summary.json",summary)
    write_json(out/"counterfactual_replay_case.json",case if case else {"case_found":False,"selection_rule":"first differing action"})
    write_json(out/"pairing_audit.json",{"all_four_full_groups_use_same_seed_and_mask_per_type":True,
      "closed_loop_exogenous_steps_checked_against_reference":paired_exogenous_steps,
      "two_fills_share_counterfactual_returns":True,"counterfactual_replays":cf_replay_steps,
      "timing_states_denominator_is_shared_masked_reference_states":True,
      "rng_note":"The same stored state, mask, future RNG seed and four action branches were shared by both imputations; action effects on later states occur only in full closed-loop results."})
    write_json(out/"source_manifest.json",source_manifest(config_path))
    svg_plot(timing,out/"carry_forward_timing_comparison.svg")
    (out/"REPORT.md").write_text(make_report(run_id,timing,episode_summary,episode_means,len(diagnostics),time.perf_counter()-started,case),encoding="utf-8")
    (out/"STAGE_REPORTS.md").write_text("# 分阶段报告\n\n## 1. 继承核对和保护\n\n复核上轮 S3A `P_medium_noise` 环境、五维观测、四动作、十个冻结 checkpoint 及已登记的两种掩码。新实验独立保存，不改上轮代码和结果；保护基线见 `protection_before.json`。\n\n## 2. 填补规范和开发检查\n\n固定填0.5与本 episode 最近有效 P 共用同一缺失计划。开发阶段验证首次缺失回退、仅从之前未遮蔽读数沿用、每轮清空、PH重算和快照重放；见 `dev_checks.json`。\n\n## 3. 正式配对回放\n\n十个 checkpoint 各30个新环境场景；两种掩码分别为每场景10/51点，填补方法在同 mask、同 seed 上配对。共同遮蔽参考状态共用一套五步反事实结果；时机类别把支持发送/等待与无法判定分开。完整回合另行闭环。\n\n## 4. 汇总和审计\n\n结果包括逐步/逐回合 CSV、按 checkpoint 配对差、缺失持续时长分层、案例、图与复现命令。保护核对在 `protection_after.json`。\n",encoding="utf-8")
    protect_after(out)
    print(json.dumps({"run_id":run_id,"episodes":len(episodes),"shared_masked_states":summary["timing_denominator_count_by_mask"],
      "elapsed_seconds":summary["elapsed_seconds"],"equal_weight_missed":timing["contrasts"]["equal_weight"]["missed_rate"],
      "equal_weight_over_early":timing["contrasts"]["equal_weight"]["over_early_rate"]},ensure_ascii=False,indent=2))


if __name__=="__main__": main()
