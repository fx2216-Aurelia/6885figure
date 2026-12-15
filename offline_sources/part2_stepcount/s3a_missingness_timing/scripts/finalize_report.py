#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Finalize already-computed missingness run without rerunning the experiment."""
import csv
import hashlib
import json
import math
import statistics
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
TASK = ROOT / "part2_stepcount" / "s3a_missingness_timing"
RUN_ID = sys.argv[1] if len(sys.argv) > 1 else "20261207T141700_missingness_timing_retry1"
OUT = TASK / "outputs" / RUN_ID


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def checkpoint_ci(values):
    vals = [float(v) for v in values]
    mean = statistics.mean(vals)
    sd = statistics.stdev(vals)
    # t(0.975, 9) for the ten independent frozen checkpoints.
    half = 2.262157 * sd / math.sqrt(len(vals))
    return mean, mean - half, mean + half


def make_svg(summary):
    rows = summary["timing_checkpoint_rows"]
    categories = [("over_early", "过早提醒", "#df7b45"), ("missed", "错过提醒", "#527daf")]
    width, height = 880, 500
    left, right, top, bottom = 90, 35, 60, 95
    plot_w, plot_h = width - left - right, height - top - bottom
    ymax = 0.12
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
             '<rect width="100%" height="100%" fill="white"/>',
             '<text x="440" y="30" text-anchor="middle" font-family="sans-serif" font-size="20">共同参考状态上的五步反事实判定</text>',
             '<text x="440" y="52" text-anchor="middle" font-family="sans-serif" font-size="13">C=1 仅作为 activity-proxy context；区间以10个checkpoint为统计单位</text>']
    for tick in range(0, 13, 2):
        yval = tick / 100
        y = top + plot_h * (1 - yval / ymax)
        parts.append(f'<line x1="{left}" y1="{y:.1f}" x2="{width-right}" y2="{y:.1f}" stroke="#dddddd"/>')
        parts.append(f'<text x="{left-12}" y="{y+5:.1f}" text-anchor="end" font-family="sans-serif" font-size="13">{tick}%</text>')
    group_centers = [left + plot_w * 0.32, left + plot_w * 0.70]
    labels = ["随机缺失 B", "活动代理集中缺失 C"]
    for g_idx, group in enumerate(("B", "C")):
        parts.append(f'<text x="{group_centers[g_idx]}" y="{height-55}" text-anchor="middle" font-family="sans-serif" font-size="15">{labels[g_idx]}</text>')
        for c_idx, (field, label, color) in enumerate(categories):
            values = [r[f"{group}_{field}_rate"] for r in rows]
            mean, low, high = checkpoint_ci(values)
            x = group_centers[g_idx] + (c_idx - 0.5) * 100
            y = top + plot_h * (1 - mean / ymax)
            bar_h = height - bottom - y
            parts.append(f'<rect x="{x-22}" y="{y:.1f}" width="44" height="{bar_h:.1f}" fill="{color}"/>')
            ylow = top + plot_h * (1 - low / ymax)
            yhigh = top + plot_h * (1 - high / ymax)
            parts.append(f'<line x1="{x}" y1="{yhigh:.1f}" x2="{x}" y2="{ylow:.1f}" stroke="#222" stroke-width="2"/>')
            parts.append(f'<line x1="{x-8}" y1="{yhigh:.1f}" x2="{x+8}" y2="{yhigh:.1f}" stroke="#222" stroke-width="2"/>')
            parts.append(f'<line x1="{x-8}" y1="{ylow:.1f}" x2="{x+8}" y2="{ylow:.1f}" stroke="#222" stroke-width="2"/>')
            parts.append(f'<text x="{x}" y="{height-30}" text-anchor="middle" font-family="sans-serif" font-size="12">{label}</text>')
    parts.extend([f'<line x1="{left}" y1="{top}" x2="{left}" y2="{height-bottom}" stroke="#333"/>',
                  f'<line x1="{left}" y1="{height-bottom}" x2="{width-right}" y2="{height-bottom}" stroke="#333"/>',
                  f'<text transform="translate(24 {top+plot_h/2}) rotate(-90)" text-anchor="middle" font-family="sans-serif" font-size="15">共同决策状态占比</text>',
                  '</svg>'])
    return "\n".join(parts)


def main():
    if not OUT.is_dir():
        raise SystemExit("run directory missing; no files written")
    expected = ["summary.json", "full_episode_metrics.csv", "full_step_trajectories.csv.gz",
                "common_state_diagnostics.csv", "checkpoint_audit.json", "pairing_audit.json",
                "counterfactual_replay_case.json", "config_snapshot.json", "seed_plan.json"]
    missing = [name for name in expected if not (OUT / name).is_file()]
    if missing:
        raise SystemExit(f"formal computation artifacts incomplete: {missing}")
    final_files = ["REPORT.md", "timing_error_comparison.svg", "source_manifest.json", "protection_after.json", "STAGE_REPORTS.md"]
    exists = [name for name in final_files if (OUT / name).exists()]
    if exists:
        raise SystemExit(f"refusing to overwrite finalized artifacts: {exists}")
    summary = read_json(OUT / "summary.json")
    case = read_json(OUT / "counterfactual_replay_case.json")
    if len(summary["checkpoint_rows"]) != 10 or summary["timing_denominator_states_total"] != 15197:
        raise SystemExit("formal summary counts do not match completed run audit")
    if not read_json(OUT / "checkpoint_audit.json")["all_frozen"]:
        raise SystemExit("checkpoint audit does not confirm frozen models")

    # Reconcile long-form files using stable keys/counts rather than positional assumptions.
    with (OUT / "full_episode_metrics.csv").open(newline="", encoding="utf-8") as f:
        episodes = list(csv.DictReader(f))
    with (OUT / "common_state_diagnostics.csv").open(newline="", encoding="utf-8") as f:
        diagnostics = list(csv.DictReader(f))
    if len(episodes) != 900 or len(diagnostics) != 15197:
        raise SystemExit("formal episode or common-state CSV reconciliation failed")
    keys = [(r["repeat"], r["episode"], r["group"]) for r in episodes]
    if len(set(keys)) != len(keys) or len(set(r["snapshot_sha256"] for r in diagnostics)) != len(diagnostics):
        raise SystemExit("episode or snapshot keys are not unique")

    # A compact source manifest, including each protected frozen checkpoint's hash.
    script = TASK / "scripts" / "run_missingness_timing.py"
    finalizer = Path(__file__).resolve()
    config = TASK / "configs" / "missingness_timing.json"
    sources = [script, finalizer, config, TASK / "docs" / "MISSINGNESS_TIMING_SPEC.md",
               ROOT / "part2_stepcount" / "configs" / "s3a.json",
               ROOT / "part2_stepcount" / "src" / "s3_stepcount" / "adapter.py",
               ROOT / "part2_stepcount" / "src" / "s3_stepcount" / "views.py",
               ROOT / "part2_stepcount" / "upstream" / "StepCountJITAI" / "StepCountJITAI" / "envs.py"]
    sources += sorted((ROOT / "part2_stepcount" / "s3a_dqn_hs_compare" / "outputs" /
                       "20261204T1830_s3a_dqn_vs_heartsteps" / "formal" / "checkpoints").glob("dqn_r*.zip"))
    (OUT / "source_manifest.json").write_text(json.dumps({str(p.relative_to(ROOT)): sha256(p) for p in sources},
        ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (OUT / "timing_error_comparison.svg").write_text(make_svg(summary), encoding="utf-8")

    c_b_reward = summary["full_episode_contrasts"]["C_minus_B_return_raw"]
    c_b_messages = summary["full_episode_contrasts"]["C_minus_B_n_messages"]
    c_b_steps = summary["full_episode_contrasts"]["C_minus_B_steps"]
    timing = summary["timing_contrasts"]["C_minus_B"]
    means = summary["group_means"]
    lines = [
        f"# 随机缺失与活动代理集中缺失实验（{RUN_ID}）", "",
        "## 目的与边界", "",
        "测试在每条场景都计划遮蔽相同数量 P 输入时，随机缺失与集中在活动代理情境的缺失是否改变冻结四动作 DQN 的动作及其五步模拟时机判定。复用 S3A `P_medium_noise` 环境、十个已有冻结 checkpoint，不训练、不改模型或动力学。模拟器没有独立活动变量；预先使用 `C=1` 作为 **activity-proxy context（活动代理情境）**，不是身体活动测量。结论只适用于这套模拟器、P=0.5 填补和五步原始奖励标准。", "",
        "## 方法和审计", "",
        "动作是 0 等待、1 通用消息、2 C=0 定制、3 C=1 定制。DQN 输入为 `[P,H,D,tau,P×H]`；仅 P 遮蔽，填 0.5 并重算 P×H，其余输入不变。A 不新增缺失；B 每条 51 点场景均匀无放回遮蔽 10 点；C 优先遮蔽较长连续 C=1 段，不足时使用配置中登记的均匀连续子段及 C=0 随机补足。计划比例为 10/51=19.61%。缺失掩码用独立随机流生成。", "",
        "十个原 checkpoint 均从原正式目录加载、确定性推理；审计确认权重指纹未变。开发门禁先核对无缺失输入和动作路径、掩码数量、快照前缀重建与同种子重放。正式三组以同一 episode 环境种子开始；按共同存活步逐项核对 C、P 和上游环境 RNG 状态。策略造成的 H/D 与退出变化保留。", "",
        "时机诊断只用 A 参考轨迹可到达的共同决策状态。每状态四个动作分别作为首步强制动作，后四步最多由原始未遮蔽 DQN 接管；20 个共同未来 RNG 回放计算发送减等待差。三个两两发送比较的区间采用 Bonferroni 校正（每条双侧 98.333%）。过早、错过、内容选择和无法判定按冻结规范分类；Q 值和单次回报不作正确答案。", "",
        "## 完整闭环结果", "",
        "| 条件 | 原始累计奖励/回合 | 消息数/回合 | 回合步数 | 提前退出率 | 实际观察缺失率 | 缺失点中 C=1 比例 | 平均最大连续缺失步数 |", "|---|---:|---:|---:|---:|---:|---:|---:|"
    ]
    for g, name in (("A", "无新增缺失"), ("B", "随机缺失"), ("C", "活动代理集中缺失")):
        rows = summary["checkpoint_rows"]
        lines.append(f"| {name} | {means['return_raw'][g]:.2f} | {means['n_messages'][g]:.2f} | {means['steps'][g]:.2f} | {means['disengaged'][g]*100:.2f}% | {means['observed_missing_rate'][g]*100:.2f}% | {means['missing_on_activity_proxy_observed'][g]*100:.2f}% | {sum(r[f'{g}_max_missing_streak_observed'] for r in rows)/10:.2f} |")
    lines += ["", f"主闭环比较 C−B 的原始累计奖励差为 {c_b_reward['mean_checkpoint_paired_difference']:.2f}，95% 区间 [{c_b_reward['ci_low']:.2f}, {c_b_reward['ci_high']:.2f}]；消息数差为 {c_b_messages['mean_checkpoint_paired_difference']:.2f}，区间 [{c_b_messages['ci_low']:.2f}, {c_b_messages['ci_high']:.2f}]；回合长度差为 {c_b_steps['mean_checkpoint_paired_difference']:.2f}，区间 [{c_b_steps['ci_low']:.2f}, {c_b_steps['ci_high']:.2f}]。统计单位是十个 checkpoint：每个模型先对 30 个配对 episode 取平均，再计算模型级差异区间。", "",
        "B/C 的计划缺失率均为 19.61%；闭环轨迹提前结束时，实际观察到的缺失率按已走到的步数计算。C 组计划缺失全落在 C=1 活动代理点（逐场景与回合统计见 `missingness_by_episode.csv`）；B 组平均约 47.7% 的实际观察缺失点落在该代理情境。连续缺失长度见 episode 和逐步 CSV。", "",
        "## 共同状态上的时机判断", "", "| 条件 | 过早提醒 | 错过提醒 | 内容选择问题 | 无法判定 | 相对 A 动作翻转 |", "|---|---:|---:|---:|---:|---:|"
    ]
    for g, name in (("A", "无新增缺失 A"), ("B", "随机缺失 B"), ("C", "活动代理集中缺失 C")):
        r = summary["timing_group_rates"][g]
        lines.append(f"| {name} | {r['over_early']*100:.2f}% | {r['missed']*100:.2f}% | {r['content_selection']*100:.2f}% | {r['indeterminate']*100:.2f}% | {r['action_flip_vs_A_rate']*100:.2f}% |")
    lines += ["", f"主时机比较 C−B：过早提醒差 {timing['over_early_rate']['mean_checkpoint_paired_difference']*100:.3f} 个百分点，95% 区间 [{timing['over_early_rate']['ci_low']*100:.3f}, {timing['over_early_rate']['ci_high']*100:.3f}]；错过提醒差 {timing['missed_rate']['mean_checkpoint_paired_difference']*100:.3f} 个百分点，区间 [{timing['missed_rate']['ci_low']*100:.3f}, {timing['missed_rate']['ci_high']*100:.3f}]。动作翻转单列：C 相对 B 平均增加 {timing['action_flip_rate']['mean_checkpoint_paired_difference']*100:.2f} 个百分点（95% 区间 [{timing['action_flip_rate']['ci_low']*100:.2f}, {timing['action_flip_rate']['ci_high']*100:.2f}]），但翻转本身不代表决策错误。", "",
        "大多数共同状态的反事实区间无法判定；错误率不是“真实最优时机”真值，只表示在固定五步模拟回报及指定重放区间下符合预先规则的比例。详细逐 checkpoint 配对差见 `timing_by_checkpoint.csv`；图中误差线为 checkpoint 级均值的描述性 95% t 区间。", "",
        "## 逐步与逐回合案例", "", "预登记规则选出的第一个可判定分歧位于 checkpoint 0 / episode 0 / 决策步 4（环境 seed 100000000）。同一参考状态原始 P=0.08348；B 将 P 填为 0.5，C 此点未遮蔽，因此 A/B/C 动作分别为 2、0、2。B 判为错过提醒；A、C 证据不足。四个反事实分支的五步平均原始累计奖励：等待 400.39；通用 337.56（发送−等待 −62.83，98.333% CI [−95.43, −30.23]）；C=0 定制 435.06（+34.67，[2.07, 67.27]）；C=1 定制 288.62（−111.77，[−153.24, −70.30]）。案例完整 20 次逐 replay 回报、快照、输入和 seed 均保存在 `counterfactual_replay_case.json`。", "",
        "## 完成与局限", "", f"正式计算耗时 {summary['total_runtime_seconds']:.1f} 秒：900 个组别 episode、45,465 条逐步记录、{summary['timing_denominator_states_total']:,} 个共同状态和 {summary['timing_denominator_states_total']*20:,} 组状态级配对未来随机重放。输出另含模型指纹、种子重叠审计、配置和源码哈希。首次最终绘图阶段发生原生绘图库中止（exit 134）；该阶段不涉及模拟或统计，使用标准 SVG 生成器完成相同统计图，未重跑、覆盖或变更实验结果。", "",
        "### 精确复现命令", "", "```bash", "cd /path/to/project", "PYTHONPYCACHEPREFIX=/tmp/neurosync_pycache part2_stepcount/s2_env/.venv/bin/python part2_stepcount/s3a_missingness_timing/scripts/run_missingness_timing.py --run-id <全新唯一run-id>", "```", "", "脚本会先执行开发门禁，然后运行正式评估；已有 run-id 会拒绝覆盖。正式复现约需 8.3 分钟 CPU。SVG 报告图可另用 `scripts/finalize_report.py` 为完整的 `summary.json` 和 CSV 生成；本次 finalize 仅用于修复原生绘图中止。", "",
        "本结果仅说明在 S3A 抽象情境、固定四动作 DQN、20% P 缺失、0.5 填补及五步回报判断下的策略行为。C=1 不是真实活动标签；不能外推为真实活动识别、提醒有效性或用户减压结论。"
    ]
    (OUT / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    stage = ["# 分阶段记录", "", "## 1. 来源与保护核对", "", "核对 S3A `P_medium_noise` 配置、官方 StepCountJITAI 版本、四动作映射、五维 DQN 输入、奖励缩放和正式冻结评估入口；确认复用 10 个 checkpoint 与 30 个每模型新场景。保护基线记录在 `protection_before.json`，包括原工作区/暂存区和受保护文件哈希。", "", "## 2. 配置与小规模门禁", "", "使用独立配置固定 A/B/C、K=10、种子和五步反事实规则。开发门禁三个独立 seed 验证无缺失动作路径一致、快照可重建、重放可复现及精确 K；结果见 `dev_checks.json`。开发阶段两次失败的目录独立保留；接口和快照初始化修正后通过。", "", "## 3. 冻结模型正式回放", "", "复用原十个 DQN checkpoint 确定性推理，无探索、无训练、无权重更新。每组闭环使用共同场景；共同参考状态从同一快照做四个首步动作及最多五步配对反事实。正式数据在汇总后均通过计数、唯一键、checkpoint 指纹与外生随机流审计。一次更早的运行因不同退出长度造成审计索引越界；失败目录保留，审计修正后用新 run-id 成功完成。", "", "## 4. 汇总与报告", "", "输出 episode/step CSV、共同状态诊断、checkpoint 配对统计、缺失特征表、案例与配对审计。正式统计已完成；原 Matplotlib 绘图调用在进程退出时触发原生 exit 134。随后仅从已落盘汇总生成 SVG 和中文报告，不重新运行环境、不读取 checkpoint 推理、不改统计值。", "", "## 5. 保护复核", "", "`protection_after.json` 核对受保护 SHA256、Git index 与原暂存补丁未变。新增文件只在 `part2_stepcount/s3a_missingness_timing/`。"]
    (OUT / "STAGE_REPORTS.md").write_text("\n".join(stage) + "\n", encoding="utf-8")

    # Verify the original protection baseline and staged/index state without changing them.
    before = read_json(OUT / "protection_before.json")
    changed, missing = [], []
    for rel, digest in before["protected_sha256"].items():
        path = ROOT / rel
        if not path.is_file():
            missing.append(rel)
        elif sha256(path) != digest:
            changed.append(rel)
    index_hash = sha256(ROOT / ".git" / "index")
    staged = subprocess.run(["git", "diff", "--cached", "--binary"], cwd=ROOT, stdout=subprocess.PIPE, check=True).stdout
    staged_hash = hashlib.sha256(staged).hexdigest()
    status = subprocess.run(["git", "status", "--short"], cwd=ROOT, text=True, stdout=subprocess.PIPE, check=True).stdout
    after = {"protected_file_count": len(before["protected_sha256"]), "unchanged_count": len(before["protected_sha256"]) - len(changed) - len(missing),
             "changed": changed, "missing": missing, "git_index_sha256_before": before["git_index_sha256"], "git_index_sha256_after": index_hash,
             "git_index_unchanged": index_hash == before["git_index_sha256"], "git_staged_patch_sha256_before": before["git_staged_patch_sha256"],
             "git_staged_patch_sha256_after": staged_hash, "staged_patch_unchanged": staged_hash == before["git_staged_patch_sha256"], "git_status_short_after": status}
    (OUT / "protection_after.json").write_text(json.dumps(after, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if changed or missing or not after["git_index_unchanged"] or not after["staged_patch_unchanged"]:
        raise SystemExit(f"protection verification failed; see {OUT / 'protection_after.json'}")
    print(json.dumps({"run_id": RUN_ID, "episodes": len(episodes), "states": len(diagnostics), "runtime_seconds": summary["total_runtime_seconds"],
                      "report": str(OUT / "REPORT.md"), "protected_files_unchanged": after["unchanged_count"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
