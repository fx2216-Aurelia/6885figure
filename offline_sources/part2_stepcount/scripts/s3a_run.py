"""Part 2 · S3A：情境观测误差实验（part2_stepcount/docs/S3A_SPEC.md）。

用法（在项目根目录，用 S2 的环境）：
    part2_stepcount/s2_env/.venv/bin/python part2_stepcount/scripts/s3a_run.py gate     # 阶段 1–2：输入审查 + 动力学隔离、信息边界、时序、观测机制
    part2_stepcount/s2_env/.venv/bin/python part2_stepcount/scripts/s3a_run.py dev      # 阶段 1–3：再加小型开发运行
    part2_stepcount/s2_env/.venv/bin/python part2_stepcount/scripts/s3a_run.py formal   # 阶段 1、2、4、5：正式矩阵与报告

只改变策略拿到的情境信息；状态转移、动作、奖励规则不变。不修改上游源码、S1、S2、Part 1 或硬件部分。
"""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import os
import platform
import shutil
import subprocess
import sys
import time
import traceback
import warnings
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from pathlib import Path

PART2 = Path(__file__).resolve().parents[1]
PROJECT_ROOT = PART2.parent
sys.path.insert(0, str(PART2 / "src"))
os.environ.setdefault("MPLCONFIGDIR", str(PART2 / ".cache" / "matplotlib"))

import numpy as np  # noqa: E402

from s1_stepcount.reference import context_stream  # noqa: E402 - S1 中独立重写的情境流，只读使用
from s1_stepcount.upstream import import_env_class, sha256_of_file, verify_upstream  # noqa: E402
from s2_stepcount.policies import DQNGreedyPolicy, LinearThompsonSampling, NoReminderPolicy, RandomPolicy, dqn_fingerprint  # noqa: E402
from s2_stepcount.runner import paired_stats, seed_list, train_dqn, train_ts  # noqa: E402
from s3_stepcount.adapter import ContextObsAdapter  # noqa: E402
from s3_stepcount.evaluation import observation_quality, run_episodes, score_episodes  # noqa: E402
from s3_stepcount.experiment import run_condition, write_rows  # noqa: E402
from s3_stepcount.views import FEATURES, LOG_FIELDS, condition_kwargs, make_env  # noqa: E402

CONFIG_PATH = PART2 / "configs" / "s3a.json"
BASELINE = PART2 / "outputs" / "s3a" / "_protection" / "baseline_20261203T1615.json"
SOURCES = ["src/s3_stepcount/adapter.py", "src/s3_stepcount/views.py", "src/s3_stepcount/evaluation.py", "src/s3_stepcount/experiment.py", "scripts/s3a_run.py", "scripts/s3a_protect.py",
           "configs/s3a.json", "docs/S3A_SPEC.md", "tests_s3a/test_s3a.py"]
S2_SOURCES = ["src/s2_stepcount/adapter.py", "src/s2_stepcount/views.py", "src/s2_stepcount/policies.py", "src/s2_stepcount/runner.py", "configs/s2.json"]
METHOD_TEXT = {"no_reminder": "不提醒", "random": "随机", "ts_greedy": "TS 贪心", "dqn_greedy": "DQN 贪心"}
NUMERIC = ("obs_u", "obs_H", "obs_D", "obs_tau", "obs_uH", "diag_P", "reward_raw", "reward_learning", "next_u", "next_H", "next_D", "next_tau", "next_uH", "cumulative_reward_raw")
INTEGER = ("repeat", "env_seed", "episode", "step", "diag_true_C", "action", "diag_next_true_C")


def rel(path) -> str:
    return str(Path(path).relative_to(PROJECT_ROOT))


def write_json(path: Path, payload) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o)) + "\n", encoding="utf-8")


def read_json(path: Path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def md_table(headers, rows) -> str:
    return "\n".join(["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)] + ["| " + " | ".join(str(c) for c in r) + " |" for r in rows])


def read_log(path: Path) -> "list[dict]":
    with gzip.open(path, "rt", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        for k in NUMERIC:
            r[k] = float(r[k])
        for k in INTEGER:
            r[k] = int(r[k])
        r["terminated"], r["truncated"] = r["terminated"] == "True", r["truncated"] == "True"
    return rows


class Checks:
    def __init__(self):
        self.items = []

    def add(self, group: str, name: str, passed: bool, detail: str) -> None:
        self.items.append({"group": group, "name": name, "passed": bool(passed), "detail": detail})

    def ok(self, prefix: str = "") -> bool:
        return all(c["passed"] for c in self.items if c["group"].startswith(prefix))

    def table(self, prefix: str = "") -> str:
        return md_table(["组", "检查", "结果", "说明"], [[c["group"], c["name"], "通过" if c["passed"] else "**未通过**", c["detail"]] for c in self.items if c["group"].startswith(prefix)])

    def count(self, prefix: str = "") -> str:
        items = [c for c in self.items if c["group"].startswith(prefix)]
        return f"{sum(c['passed'] for c in items)}/{len(items)}"


def stage_file(path: Path, title: str, what: str, why: str, how: str, code: str, body: "list[str]", checks: Checks, prefix: str, limits: "list[str]") -> None:
    lines = [f"# {title}", "", f"- **做什么**：{what}", f"- **为什么**：{why}", f"- **方法**：{how}", f"- **对应代码**：{code}", "", *body, "",
             f"## 检查结果（{checks.count(prefix)} 项通过）", "", checks.table(prefix), "", "## 剩余限制", "", *[f"- {x}" for x in limits]]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def registration(cfg: dict, mode: str) -> dict:
    plan = cfg[mode]
    repeats = [{"repeat": r, "train_env_seed": seed_list(plan["seeds"]["train_env"], r)[0], "ts_policy_seed": seed_list(plan["seeds"]["ts_policy"], r)[0], "dqn_seed": seed_list(plan["seeds"]["dqn"], r)[0],
                "random_policy_seed": seed_list(plan["seeds"]["random_policy"], r)[0], "eval_env_seeds": seed_list(plan["seeds"]["eval_env"], r, plan["n_eval_episodes"])} for r in range(plan["n_repeats"])]
    return {"mode": mode, "train_steps_per_learner_per_condition": plan["train_steps"], "n_repeats": plan["n_repeats"], "n_eval_episodes": plan["n_eval_episodes"], "conditions": cfg["conditions"],
            "methods": cfg["methods"], "repeats": repeats, "primary_comparisons": cfg["primary_comparisons"], "sensitivity_conditions": cfg["sensitivity_conditions"],
            "ts": cfg["ts"], "dqn": cfg["dqn"], "reward_scale": cfg["reward_scale"], "pairing": "同一重复内，四个条件与四种方法共用训练环境种子、算法种子和评估环境种子"}


def all_s3a_seeds(cfg: dict) -> "dict[str, set]":
    out = {}
    for mode in ("formal", "dev"):
        for key, rule in cfg[mode]["seeds"].items():
            out[f"{mode}.{key}"] = {s for r in range(cfg[mode]["n_repeats"]) for s in seed_list(rule, r, cfg[mode]["n_eval_episodes"] if key == "eval_env" else 1)}
    g = cfg["gate"]
    out["gate.isolation"] = {g["isolation_seeds"]["base"] + i for i in range(g["isolation_seeds"]["n"])} | {g["isolation_random_sequence_seed"]}
    out["gate.observation"] = {g["observation_check_seeds"]["base"] + i for i in range(g["observation_check_seeds"]["n"])}
    out["gate.diagnostic"] = set(g["diagnostic_independence_seeds"].values())
    return out


# ---------- 阶段 1：输入审查 ----------


def stage1(run_dir: Path, cfg: dict, checks: Checks, ctx: dict) -> None:
    g = "1 输入审查"
    s2_cfg = read_json(PART2 / cfg["s2_reference"]["config"])
    s2_run = PART2 / cfg["s2_reference"]["formal_run"]
    info, reg = read_json(s2_run / "run_info.json"), read_json(s2_run / "registration.json")
    expected = ["REPORT.md", "INTERPRETATION.md", "CHECKS.md", "summary.json", "summary_by_repeat.csv", "eval_episodes.csv", "registration.json", "s2_config_snapshot.json", "logs/eval_steps.csv.gz"] \
        + [f"checkpoints/{k}_r{r}.{ext}" for r in range(10) for k, ext in (("ts", "npz"), ("dqn", "zip"))] + [f"logs/train_{k}_r{r}.csv.gz" for r in range(10) for k in ("ts", "dqn")]
    missing = [n for n in expected if not (s2_run / n).is_file()]
    checks.add(g, "s2_formal_run_exists_and_is_complete", info["status"] == "passed" and info["mode"] == "formal" and info["checks_passed"] == "30/30" and not missing and reg["mode"] == "formal"
               and reg["n_repeats"] == 10 and reg["train_steps_per_learner"] == 100000,
               f"`{cfg['s2_reference']['formal_run']}`：run_info 状态 {info['status']}、模式 {info['mode']}、检查 {info['checks_passed']}；{len(expected)} 个应有文件缺失 {missing}。按运行记录的内容确认，不按目录时间挑选")
    same_cfg = sha256_of_file(s2_run / "s2_config_snapshot.json") == sha256_of_file(PART2 / "configs" / "s2.json")
    same_src = {n: info["source_sha256"].get(n) == sha256_of_file(PART2 / n) for n in S2_SOURCES}
    checks.add(g, "s2_code_and_config_unchanged_since_its_formal_run", same_cfg and all(same_src.values()), f"S2 的配置与正式运行时的快照相同 = {same_cfg}；S2 源码校验值与其运行记录相同：{same_src}")
    kw = cfg["env"]["kwargs_without_sigma"]
    s2_kw = s2_cfg["env"]["kwargs"]
    diff = sorted(k for k in set(kw) | set(s2_kw) if kw.get(k) != s2_kw.get(k))
    checks.add(g, "environment_equals_s2_except_registered_changes", diff == ["chosen_obs_names", "sigma"] and kw["chosen_obs_names"] == ["C", "P", "H", "D"] and kw["n_version"] == 0
               and cfg["conditions"]["C_reference"]["sigma"] == s2_kw["sigma"] and kw["chosen_context_for_P"] == 1,
               f"S3A 的上游参数与 S2 主配置相比，不同的键只有 {diff}（观测改为同时返回 C 与 P；sigma 由条件指定）；`C_reference` 的 sigma 与 S2 相同；`chosen_context_for_P = 1`")
    checks.add(g, "learners_and_scaling_equal_s2", all(cfg[k] == s2_cfg[k] for k in ("ts", "dqn", "reward_scale", "methods", "upstream")), "TS、DQN 的全部超参数、奖励缩放、方法清单、上游版本与 S2 配置逐项相同")
    cond = cfg["conditions"]
    checks.add(g, "four_conditions_as_specified", {k: (v["sigma"], v["context_view"]) for k, v in cond.items()} == {"C_reference": (0.4, "C"), "P_low_noise": (0.2, "P"), "P_medium_noise": (0.4, "P"), "P_high_noise": (0.8, "P")}
               and all(v["sigma"] > cfg["upstream_sigma_special_branch_threshold"] for v in cond.values()), "四个条件的 sigma 与观测量符合规格；所有 sigma 都大于 0.1（不落入上游的特殊分支）")
    mine = all_s3a_seeds(cfg)
    flat = [s for group in mine.values() for s in group]
    used = {0, 1} | {s for mode in ("formal", "dev") for key, rule in s2_cfg[mode]["seeds"].items() for r in range(s2_cfg[mode]["n_repeats"]) for s in seed_list(rule, r, s2_cfg[mode]["n_eval_episodes"] if key == "eval_env" else 1)}
    used |= {s for p in reg["repeats"] for s in (p["train_env_seed"], p["ts_policy_seed"], p["dqn_seed"], p["random_policy_seed"], *p["eval_env_seeds"])} | {3, 5, 7, 11, 21, 31, 41, 77, 78, 12345, 4000}
    checks.add(g, "seeds_new_and_disjoint", len(flat) == len(set(flat)) and not (set(flat) & used),
               f"S3A 登记的 {len(flat)} 个种子（{', '.join(f'{k} {len(v)}' for k, v in mine.items())}）互不重叠，也不与 S1、S2 用过的 {len(used)} 个种子（含 S2 的开发、训练、评估和检查用种子）重叠")
    upstream = verify_upstream(cfg["upstream"])
    checks.add(g, "upstream_is_the_pinned_unmodified_commit", upstream["commit_matches"] and upstream["worktree_clean"] and upstream["sha256_matches"], f"上游 HEAD `{upstream['head']}`，工作区无改动，校验值相符")
    base = read_json(BASELINE)
    checks.add(g, "protection_baseline_recorded_before_any_s3a_file", len(base["files"]) > 1000 and not any("s3a" in n.lower() or "s3_stepcount" in n for n in base["files"]),
               f"基线 `{rel(BASELINE)}`（{base['taken_at']}）：{len(base['files'])} 个已有文件的 SHA-256、Git 状态与暂存区、上游提交、四个虚拟环境的依赖清单；其中没有任何 S3A 文件")
    stage_file(run_dir / "STAGE1_INPUT_AUDIT.md", "S3A 阶段 1：规格、保护清单与输入审查",
               "确认 S3A 要沿用的 S2 配置与正式运行确实存在且完整；确认 S3A 的配置只在登记的两处与 S2 不同；记录保护基线。",
               "S3A 的比较以「其余都与 S2 相同」为前提；如果引用的运行不完整，或配置在别处悄悄不同，后面的差异就说不清来源。",
               "读取 S2 的 run_info、registration 和文件清单（按内容判断，不按目录时间）；逐键比较配置；核对种子集合；核对上游提交；读取开始时保存的保护基线。",
               "`scripts/s3a_run.py` 的 `stage1`；`scripts/s3a_protect.py`。",
               [f"- 规格：`part2_stepcount/docs/S3A_SPEC.md`（快照 `S3A_SPEC_snapshot.md`）；配置：`part2_stepcount/configs/s3a.json`（快照 `s3a_config_snapshot.json`）。",
                f"- 开始时的 Git 暂存区（原样保留）：`{base['git_staged'].strip().replace(chr(10), '；').replace(chr(9), ' ')}`。",
                f"- 依赖（S2 的环境，未升级、未新增）：{ctx['versions']}。完整清单 `pip_freeze.txt`。"],
               checks, g, ["S2 的结果已被查看，S3A 不是未受其影响的预注册实验。", "保护基线只覆盖项目目录内的文件；项目外的只读位置（旧项目、硬件包、WESAD）本轮没有接触。"])
    print(f"[阶段 1] 输入审查 {checks.count(g)} 项通过", flush=True)


# ---------- 阶段 2：门槛检查 ----------


def fixed_sequences(cfg: dict) -> "dict[str, list[int]]":
    rng = np.random.default_rng(cfg["gate"]["isolation_random_sequence_seed"])
    return {"always_0": [0] * 51, "always_1": [1] * 51, "always_2": [2] * 51, "always_3": [3] * 51, "generic_x4_then_0": [1] * 4 + [0] * 47,
            "fixed_random": [int(a) for a in rng.integers(4, size=51)]}


def rollout(cls, cfg: dict, condition: str, seed: int, actions: "list[int]") -> dict:
    """固定动作序列下的一轮：逐步记录真实量（诊断通路）、观测、奖励和 rng0 状态。"""
    env = ContextObsAdapter(cls, condition_kwargs(cfg, condition), 1, cfg["conditions"][condition]["context_view"])
    obs, _ = env.reset(seed=seed)
    out = {"C": [env.diagnostic()["true_C"]], "P": [env.diagnostic()["P"]], "u": [float(obs[0])], "H": [float(obs[1])], "D": [float(obs[2])], "reward": [], "rng": [], "end": None, "infos": []}
    for a in actions:
        obs, reward, terminated, truncated, info = env.step(a)
        truth = env.diagnostic()
        out["C"].append(truth["true_C"]); out["P"].append(truth["P"]); out["u"].append(float(obs[0])); out["H"].append(float(obs[1])); out["D"].append(float(obs[2]))  # noqa: E702
        out["reward"].append(reward)
        out["rng"].append(json.dumps(env._env.rng0.bit_generator.state, sort_keys=True, default=str))
        out["infos"].append(info)
        if terminated:
            out["end"] = (len(out["reward"]), tuple(info["termination_reasons"]), truncated)
            break
    return out


def stage2(run_dir: Path, cfg: dict, cls, checks: Checks, ctx: dict) -> dict:
    from scipy.stats import norm

    conditions = list(cfg["conditions"])
    gate = cfg["gate"]
    iso_seeds = [gate["isolation_seeds"]["base"] + i for i in range(gate["isolation_seeds"]["n"])]
    sequences = fixed_sequences(cfg)

    # 2a sigma 只影响观测
    g = "2a 动力学隔离"
    source = (PART2 / cfg["upstream"]["path"] / "StepCountJITAI" / "envs.py").read_text(encoding="utf-8")
    body = source[source.index("def sample_context"):source.index("def create_obs_array")]
    order_ok = body.index("chosen_rng.choice(2") < body.index("chosen_rng.standard_normal()") and body.count("chosen_rng.") == 2 and "if input_sigma > 0.1:" in body
    checks.add(g, "upstream_draw_order_read_from_source", order_ok,
               "上游 `sample_context` 的源码：每次调用恰好两次用到发生器——先 `choice` 抽真实情境，再 `standard_normal` 抽特征噪声；sigma 只出现在 `x = mu + sigma·z` 和后验计算里；并含 `if input_sigma > 0.1:` 分支")
    n_steps, dyn_bad, rng_bad, p_same_sigma_bad, p_changes, ends = 0, [], [], [], 0, set()
    stream_worst = 0.0
    for seed in iso_seeds:
        for name, actions in sequences.items():
            runs = {c: rollout(cls, cfg, c, seed, actions) for c in conditions}
            ref = runs["C_reference"]
            n_steps += len(ref["reward"])
            ends.add(ref["end"][1] if ref["end"] else None)
            for c in conditions[1:]:
                if any(runs[c][k] != ref[k] for k in ("C", "H", "D", "reward", "end")):
                    dyn_bad.append((seed, name, c))
                if runs[c]["rng"] != ref["rng"]:
                    rng_bad.append((seed, name, c))
            if runs["P_medium_noise"]["P"] != ref["P"]:
                p_same_sigma_bad.append((seed, name))
            p_changes += int(runs["P_low_noise"]["P"][1:] != runs["P_medium_noise"]["P"][1:] != runs["P_high_noise"]["P"][1:])
            for c in conditions:
                stream = context_stream(seed, cfg["conditions"][c]["sigma"], len(runs[c]["reward"]))
                if [s["c"] for s in stream] != runs[c]["C"][1:]:
                    dyn_bad.append((seed, name, c, "independent stream"))
                stream_worst = max(stream_worst, max(abs(s["p1"] - p) for s, p in zip(stream, runs[c]["P"][1:])))
    n_runs = len(iso_seeds) * len(sequences)
    checks.add(g, "sigma_changes_only_the_observation", not dyn_bad and n_steps > 2000,
               f"{len(iso_seeds)} 个种子 × {len(sequences)} 条固定动作序列，四个条件逐步比较（每个条件 {n_steps} 步）：真实 C、H、D、奖励、结束步与结束原因完全相同。出现过的结束原因 {sorted(map(str, ends))}。不同的：{dyn_bad}")
    checks.add(g, "rng0_state_identical_step_by_step", not rng_bad, f"每一步之后上游 `rng0` 的内部状态在四个条件下相同（随机数的调用次数和顺序与 sigma 无关）。不同的：{rng_bad}")
    checks.add(g, "p_differs_across_sigma_and_matches_independent_stream", p_changes == n_runs and stream_worst <= 1e-12 and not p_same_sigma_bad,
               f"全部 {n_runs} 轮中三个 sigma 的 P 序列互不相同；用另建发生器、按各自 sigma 独立重算的 P 与适配器给出的最大相差 {stream_worst:.1e}；sigma 相同的 `C_reference` 与 `P_medium_noise` 内部 P 逐位相同")
    demo_kwargs = {**cfg["env"]["kwargs_without_sigma"], "sigma": 0.1}
    env = ContextObsAdapter(cls, demo_kwargs, 1, "P")
    env.reset(seed=iso_seeds[0])
    special = []
    for _ in range(50):
        env.step(0)
        special.append((env.diagnostic()["P"], env.diagnostic()["true_C"]))
    checks.add("2b 观测量 P", "sigma_special_branch_confirmed_and_unused", all(p == float(c) for p, c in special) and all(v["sigma"] > 0.1 for v in cfg["conditions"].values()),
               "演示（不是实验条件）：sigma = 0.1 时 50 步的 P 全部恰好等于真实情境（0 或 1）——上游在 sigma ≤ 0.1 时走特殊分支。S3A 的三个概率条件都大于 0.1，不使用它")

    # 2b P 的方向、范围、特征；2c 时序；信息边界
    g = "2b 观测量 P"
    rows_by_condition = {}
    for c in conditions:
        env = make_env(cls, condition_kwargs(cfg, c), 1, cfg["conditions"][c]["context_view"], cfg["reward_scale"], "gate", c, "fixed_random", 0)
        for seed in iso_seeds:
            obs, _ = env.reset(seed=seed)
            for a in sequences["fixed_random"]:
                obs, _r, terminated, _t, info = env.step(a)
                if terminated:
                    break
        rows_by_condition[c] = env.rows
    first_ok, range_ok, feat_ok, uses_p, direction = True, True, True, True, {}
    for c in conditions[1:]:
        rows = rows_by_condition[c]
        first_ok &= all(r["obs_u"] == 0.5 and r["diag_true_C"] == 0 for r in rows if r["step"] == 0)
        range_ok &= all(0.0 <= r["obs_u"] <= 1.0 and 0.0 <= r["diag_P"] <= 1.0 for r in rows)
        uses_p &= all(r["obs_u"] == float(np.float32(r["diag_P"])) for r in rows)
        feat_ok &= all(r["obs_uH"] == float(np.float32(r["obs_u"]) * np.float32(r["obs_H"])) for r in rows) and any(r["obs_uH"] != r["diag_true_C"] * r["obs_H"] for r in rows)
        later = [r for r in rows if r["step"] > 0]
        direction[c] = (round(float(np.mean([r["obs_u"] for r in later if r["diag_true_C"] == 1])), 3), round(float(np.mean([r["obs_u"] for r in later if r["diag_true_C"] == 0])), 3))
    ref_rows = rows_by_condition["C_reference"]
    checks.add(g, "p_is_probability_of_context_1", range_ok and all(hi > 0.5 > lo for hi, lo in direction.values()),
               f"P 都在 [0, 1] 内；真实情境为 1 时 P 的平均值高于 0.5、为 0 时低于 0.5（方向正确，`chosen_context_for_P = 1`）：{direction}（每项为 C=1 / C=0 时的平均 P）")
    checks.add(g, "first_step_initialisation_preserved", first_ok and all(r["obs_u"] == 0.0 for r in ref_rows if r["step"] == 0),
               "概率条件每轮首步的观测是 P = 0.5、真实情境是 0（上游的固定初始化，没有改成完美观测）；`C_reference` 首步看到 C = 0")
    checks.add(g, "policy_features_use_p_not_c", uses_p and feat_ok and all(r["obs_u"] == r["diag_true_C"] and r["obs_uH"] == float(np.float32(r["diag_true_C"]) * np.float32(r["obs_H"])) for r in ref_rows),
               "概率条件：策略特征的第 1 维恰为 P、第 5 维恰为 P·H（float32），不是 C·H；`C_reference`：第 1 维为 C、第 5 维为 C·H")

    g = "2c 时序与信息边界"
    rows = [r for r in rows_by_condition["P_medium_noise"] if not r["terminated"]]
    tailored = [r for r in rows if r["action"] >= 2]
    high = lambda r: r["reward_raw"] > 0.1 + 1e-9  # noqa: E731
    by_before = sum(1 for r in tailored if high(r) == (r["action"] - 2 == r["diag_true_C"]))
    by_after = sum(1 for r in tailored if high(r) == (r["action"] - 2 == r["diag_next_true_C"]))
    checks.add(g, "reward_follows_true_context_before_action", by_before == len(tailored) and by_after < len(tailored) and len(tailored) > 50,
               f"`P_medium_noise` 下 {len(tailored)} 个未结束的定制消息步：奖励是否有增量与「动作前的真实情境是否匹配」{by_before}/{len(tailored)} 一致；若错位一格用动作后的情境解释，只有 {by_after}/{len(tailored)} 一致")
    all_rows = rows_by_condition["P_medium_noise"]
    chain = all(a["next_u"] == b["obs_u"] and a["next_H"] == b["obs_H"] and a["diag_next_true_C"] == b["diag_true_C"] for a, b in zip(all_rows, all_rows[1:]) if a["episode"] == b["episode"] and not a["terminated"])
    later = [r for r in all_rows if r["step"] > 0]
    same_index = float(np.mean([(r["obs_u"] > 0.5) != (r["diag_true_C"] == 1) for r in later]))
    shifted = float(np.mean([(r["obs_u"] > 0.5) != (r["diag_next_true_C"] == 1) for r in later]))
    checks.add(g, "observation_pairs_with_same_step_context", chain and same_index < 0.2 and 0.35 < shifted < 0.65,
               f"每一步返回的下一观测恰是下一步决策时的观测；观测 P_t 与同一步的真实情境 C_t 配对时误判率 {100 * same_index:.1f}%，若与下一步的 C_(t+1) 配对则是 {100 * shifted:.1f}%（接近瞎猜）——观测与情境没有错位")
    keys = set()
    for c in conditions:
        for info in rollout(cls, cfg, c, iso_seeds[0], sequences["fixed_random"])["infos"]:
            keys |= set(info)
    reset_keys = set(ContextObsAdapter(cls, condition_kwargs(cfg, "P_medium_noise"), 1, "P").reset(seed=iso_seeds[0])[1])
    checks.add(g, "info_contains_no_true_context", keys == {"termination_reasons", "steps_taken"} and reset_keys == {"upstream_seed", "episode_in_stream"},
               f"适配器 `step` 的 info 只有 {sorted(keys)}，`reset` 的 info 只有 {sorted(reset_keys)}：没有真实情境或由它派生的量（学习包装另加 `reward_raw`）")
    n, seeds = gate["diagnostic_independence_steps"], gate["diagnostic_independence_seeds"]
    prints, diag_cols = {}, {}
    for mode in ("on", "off", "scrambled"):
        env = make_env(cls, condition_kwargs(cfg, "P_medium_noise"), seeds["env"], "P", cfg["reward_scale"], "gate", "P_medium_noise", "ts", 0, diagnostics=mode)
        ts, _ = train_ts(env, cfg, seeds["ts"], seeds["env"], n)
        diag_cols[mode] = [r["diag_true_C"] for r in env.rows[:500]]
        actions_ts = [r["action"] for r in env.rows]
        env = make_env(cls, condition_kwargs(cfg, "P_medium_noise"), seeds["env"], "P", cfg["reward_scale"], "gate", "P_medium_noise", "dqn", 0, diagnostics=mode)
        model, _ = train_dqn(env, cfg, seeds["dqn"], seeds["env"], n)
        prints[mode] = (ts.fingerprint(), dqn_fingerprint(model), hash(tuple(actions_ts)), hash(tuple(r["action"] for r in env.rows)))
    checks.add(g, "diagnostics_do_not_influence_policies", prints["on"] == prints["off"] == prints["scrambled"] and set(diag_cols["off"]) == {None} and diag_cols["on"] == [1 - v for v in diag_cols["scrambled"]],
               f"在 `P_medium_noise` 上各训练 {n} 步：诊断正常、关闭、故意把真实情境取反三种情况下，TS 后验与 DQN 网络参数的校验值相同，训练中选的动作序列也相同；"
               "三次日志里的 `diag_true_C` 列确实不同（正常 / 全空 / 取反），说明诊断通路被用到了但不影响策略")

    # 2d 与 S2 一致、种子、接口
    g = "2d 与 S2 的一致性和接口"
    from stable_baselines3 import DQN

    s2_run = PART2 / cfg["s2_reference"]["formal_run"]
    plan = read_json(s2_run / "registration.json")["repeats"][0]
    with open(s2_run / "eval_episodes.csv", newline="", encoding="utf-8") as f:
        s2_returns = {(r["method"], int(r["episode"])): (float(r["return_raw"]), int(r["steps"])) for r in csv.DictReader(f) if r["repeat"] == "0"}
    policies = {"no_reminder": NoReminderPolicy(), "random": RandomPolicy(plan["random_policy_seed"]), "ts_greedy": LinearThompsonSampling.load(s2_run / "checkpoints" / "ts_r0.npz"),
                "dqn_greedy": DQNGreedyPolicy(DQN.load(s2_run / "checkpoints" / "dqn_r0.zip", device="cpu"))}
    worst, steps_same, n_eps = 0.0, True, 0
    for method, policy in policies.items():
        env = make_env(cls, condition_kwargs(cfg, "C_reference"), 0, "C", cfg["reward_scale"], "gate", "C_reference", method, 0)
        run_episodes(policy, env, plan["eval_env_seeds"])
        for ep in score_episodes(env.rows):
            want = s2_returns[(method, ep["episode"])]
            worst, steps_same, n_eps = max(worst, abs(ep["return_raw"] - want[0])), steps_same and ep["steps"] == want[1], n_eps + 1
    checks.add(g, "c_reference_reproduces_s2_evaluation", worst <= 1e-9 and steps_same and n_eps == 120,
               f"用 S2 正式运行重复 0 的检查点（TS、DQN）和同样的随机策略种子，在 S3A 的 `C_reference` 环境上回放 S2 的 30 个评估种子：四种方法共 {n_eps} 轮的累计奖励与 S2 记录最大相差 {worst:.1e}，步数全部相同。"
               "（只作语义核对，不是 S3A 的结果）")
    env = ContextObsAdapter(cls, condition_kwargs(cfg, "P_high_noise"), iso_seeds[1], "P")

    def p_seq(seed):
        env.reset(seed=seed)
        return [float(env.step(0)[0][0]) for _ in range(12)]

    a, b, c2, d2 = p_seq(iso_seeds[2]), p_seq(iso_seeds[2]), p_seq(None), p_seq(None)
    checks.add(g, "seeding_and_consecutive_episodes", a == b and c2 != d2 and c2 != a and raises(RuntimeError, lambda: env.step(0) if env._needs_reset else [env.step(0) for _ in range(60)]) and raises(ValueError, lambda: (env.reset(), env.step(4))),
               "指定同一种子两次得到相同的观测序列；不给种子连续两轮的观测序列不同（随机流继续）；结束后再 step 报 RuntimeError；非法动作报 ValueError")
    from gymnasium.utils.env_checker import check_env as gym_check
    from stable_baselines3.common.env_checker import check_env as sb3_check

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        lib_ok = {c: (not raises(Exception, lambda c=c: gym_check(ContextObsAdapter(cls, condition_kwargs(cfg, c), 7, cfg["conditions"][c]["context_view"]), skip_render_check=True)))
                  and (not raises(Exception, lambda c=c: sb3_check(make_env(cls, condition_kwargs(cfg, c), 7, cfg["conditions"][c]["context_view"], cfg["reward_scale"], "gate", c, "x", 0)))) for c in conditions}
    checks.add(g, "gymnasium_and_sb3_interface_checks", all(lib_ok.values()), f"四个条件的环境都通过 Gymnasium 与 Stable-Baselines3 的 `check_env`：{lib_ok}")
    same_baselines = True
    for method, make in (("no_reminder", lambda: NoReminderPolicy()), ("random", lambda: RandomPolicy(gate["isolation_random_sequence_seed"]))):
        scored = []
        for c in conditions:
            env = make_env(cls, condition_kwargs(cfg, c), 0, cfg["conditions"][c]["context_view"], cfg["reward_scale"], "gate", c, method, 0)
            run_episodes(make(), env, iso_seeds)
            scored.append([(e["return_raw"], e["steps"], e["n_action_1"], e["n_action_2"], e["n_action_3"], e["true_contexts"], e["termination_reasons"]) for e in score_episodes(env.rows)])
        same_baselines &= all(s == scored[0] for s in scored)
    checks.add(g, "no_reminder_and_random_identical_across_conditions", same_baselines, f"不提醒与随机策略（每个条件用同一策略种子重建）在四个条件下、{len(iso_seeds)} 个种子上的累计奖励、步数、各动作次数、真实情境序列和结束原因逐轮相同")

    # 2e 观测机制（不提醒轨迹，配对种子）
    obs_seeds = [gate["observation_check_seeds"]["base"] + i for i in range(gate["observation_check_seeds"]["n"])]
    quality, first_step, c_ref = {}, {}, None
    for c in conditions[1:]:
        env = make_env(cls, condition_kwargs(cfg, c), 0, "P", cfg["reward_scale"], "gate", c, "no_reminder", 0)
        run_episodes(NoReminderPolicy(), env, obs_seeds)
        later = [r for r in env.rows if r["step"] > 0]
        sigma = cfg["conditions"][c]["sigma"]
        quality[c] = {"sigma": sigma, **observation_quality(np.array([r["obs_u"] for r in later]), np.array([r["diag_true_C"] for r in later]), cfg["reliability_bins"]),
                      "theoretical_error_rate": float(norm.cdf(-0.5 / sigma))}
        first = [r for r in env.rows if r["step"] == 0]
        first_step[c] = {"n": len(first), "all_P_equal_0.5": all(r["obs_u"] == 0.5 for r in first), "all_true_C_equal_0": all(r["diag_true_C"] == 0 for r in first)}
        contexts = [r["diag_true_C"] for r in env.rows]
        c_ref = c_ref or contexts
        quality[c]["same_true_contexts_as_other_sigmas"] = contexts == c_ref
        quality[c]["P"] = [r["obs_u"] for r in later]
    g = "2e 观测机制"
    checks.add(g, "observation_quality_measured_on_paired_no_reminder_trajectories", all(q["n"] == 50 * len(obs_seeds) and q["same_true_contexts_as_other_sigmas"] for q in quality.values())
               and all(f["all_P_equal_0.5"] and f["all_true_C_equal_0"] for f in first_step.values()),
               f"三个 sigma 各用同样的 {len(obs_seeds)} 个种子、一直不提醒的 51 步轨迹：第 1–50 步共 {50 * len(obs_seeds)} 个观测，真实情境序列三者相同；首步 P = 0.5、C = 0 单独统计，不计入")
    checks.add(g, "error_rate_close_to_theory", all(abs(q["error_rate_at_0.5"] - q["theoretical_error_rate"]) < 0.015 for q in quality.values()),
               "实测误判率（阈值 0.5）与理论值 Φ(−0.5/sigma)：" + "；".join(f"sigma={q['sigma']} 实测 {100 * q['error_rate_at_0.5']:.2f}%（{q['n_errors']}/{q['n']}），理论 {100 * q['theoretical_error_rate']:.2f}%" for q in quality.values()))
    ctx["observation_quality"] = {c: {k: v for k, v in q.items() if k != "P"} for c, q in quality.items()}
    ctx["first_step"] = first_step
    write_json(run_dir / "observation_quality.json", {"note": "一直不提醒的轨迹、配对种子；第 1–50 步。首步（P=0.5、C=0）单独列出", "first_step": first_step, "by_condition": ctx["observation_quality"]})
    plot_observation(run_dir, cfg, quality)
    write_json(run_dir / "gate_checks.json", [c for c in checks.items if c["group"].startswith("2")])
    stage_file(run_dir / "STAGE2_GATE.md", "S3A 阶段 2：动力学隔离、信息边界、时序与观测机制（训练前的门槛）",
               "确认改变 sigma 只改变策略看到的 P，不改变真实情境、H、D、奖励和结束；确认策略特征、时序和诊断通路符合规格；单独测量三个 sigma 下 P 的质量。",
               "如果 sigma 同时改变了动力学，后面看到的差异就不能归到「观测误差」上。只有这一关通过才开始训练。",
               "固定种子与固定动作序列，四个条件逐步比较；逐步比较上游 `rng0` 的状态；用独立重写的情境流重算 P；对照错位一格的解释；把诊断关闭或取反后重训；用 S2 的检查点回放核对 `C_reference`。",
               "`scripts/s3a_run.py` 的 `stage2`、`rollout`；`src/s3_stepcount/adapter.py`、`views.py`、`evaluation.py`。",
               ["## 观测机制的实测（一直不提醒的轨迹，配对种子，第 1–50 步）", "",
                md_table(["条件", "sigma", "观测数", "误判率（P > 0.5 判为 1）", "理论误判率", "Brier 分数", "C=1 / C=0 时的平均 P", "P 离 0 或 1 不到 0.1 的比例"],
                         [[c, q["sigma"], q["n"], f"{100 * q['error_rate_at_0.5']:.2f}%（{q['n_errors']} 个）", f"{100 * q['theoretical_error_rate']:.2f}%", f"{q['brier']:.4f}",
                           f"{q['mean_P_when_C1']:.3f} / {q['mean_P_when_C0']:.3f}", f"{100 * q['share_within_0.1_of_0_or_1']:.1f}%"] for c, q in quality.items()]), "",
                "sigma 是观测机制的参数，不是准确率；上表才是实测的观测质量。`C_reference` 的观测是真实情境本身（误判率 0）。",
                f"首步单独统计：三个条件各 {len(obs_seeds)} 轮的首步都是 P = 0.5、真实情境 0（上游的固定初始化）。", "",
                "可靠性（各分箱内真实情境为 1 的比例；括号内为样本数）：", "",
                md_table(["P 的分箱", *quality], [[b["range"], *[f"{'—' if q['reliability_bins'][k]['share_true_C1'] is None else format(q['reliability_bins'][k]['share_true_C1'], '.3f')}（{q['reliability_bins'][k]['n']}）" for q in quality.values()]]
                                                  for k, b in enumerate(next(iter(quality.values()))["reliability_bins"])]), "",
                "图：`figures/observation_quality.png`。"],
               checks, "2",
               ["观测噪声是上游的独立同分布高斯特征噪声：没有时间相关性，也不像真实传感器的误差结构。", "P 是按正确的 sigma 和先验算出的后验，所以是校准良好的概率；真实系统里的分数不一定如此。",
                "隔离检查覆盖的是固定动作序列；训练中的动作不同，但 `rng0` 每步的调用与动作、sigma 都无关（正式运行后再用日志核对各条件、各方法共同存活前缀上的真实情境）。"])
    print(f"[阶段 2] 门槛检查 {checks.count('2')} 项通过", flush=True)
    return quality


def raises(kind, call) -> bool:
    try:
        call()
    except kind:
        return True
    except Exception:  # noqa: BLE001
        return False
    return False


def plot_observation(run_dir: Path, cfg: dict, quality: dict) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    (run_dir / "figures").mkdir(exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for c, q in quality.items():
        bins = [b for b in q["reliability_bins"] if b["n"]]
        axes[0].plot([b["mean_P"] for b in bins], [b["share_true_C1"] for b in bins], marker="o", label=f"{c} (sigma={q['sigma']})")
        axes[1].hist(q["P"], bins=20, range=(0, 1), histtype="step", lw=1.5, label=f"{c}: error {100 * q['error_rate_at_0.5']:.1f}%, Brier {q['brier']:.3f}")
    axes[0].plot([0, 1], [0, 1], color="gray", ls="--", lw=0.8)
    axes[0].set_xlabel("mean P in bin")
    axes[0].set_ylabel("share of true context = 1")
    axes[0].set_title("Reliability of the simulated context probability P", fontsize=10)
    axes[1].set_xlabel("P (policy observation in the P conditions)")
    axes[1].set_ylabel("count (steps 1-50 of never-send episodes)")
    axes[1].set_yscale("log")
    axes[1].set_title("Distribution of P; first step (P = 0.5 by initialisation) excluded", fontsize=10)
    for ax in axes:
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(run_dir / "figures" / "observation_quality.png", dpi=130)
    plt.close(fig)


# ---------- 阶段 3/4：训练与冻结评估 ----------


def run_matrix(run_dir: Path, cfg: dict, reg: dict, checks: Checks, g: str) -> dict:
    import multiprocessing

    (run_dir / "logs").mkdir()
    (run_dir / "checkpoints").mkdir()
    tasks = [{"cfg": cfg, "condition": c, "run_dir": str(run_dir), "phase": reg["mode"], "train_steps": reg["train_steps_per_learner_per_condition"], "repeats": reg["repeats"]} for c in cfg["conditions"]]
    started = time.perf_counter()
    with ProcessPoolExecutor(max_workers=cfg["max_parallel_conditions"], mp_context=multiprocessing.get_context("spawn")) as pool:
        results = list(pool.map(run_condition, tasks))
    wall = time.perf_counter() - started
    episodes = [e for res in results for e in res["episodes"]]
    training = [t for res in results for t in res["training"]]
    flags = {k: all(res["flags"][k] for res in results) for k in results[0]["flags"]}
    n_train, methods, conditions = reg["train_steps_per_learner_per_condition"], cfg["methods"], list(cfg["conditions"])
    eval_rows = {c: read_log(run_dir / "logs" / f"eval_{c}.csv.gz") for c in conditions}
    write_rows(run_dir / "eval_episodes.csv", episodes, list(episodes[0]))
    print(f"[训练与评估] 四个条件并行完成，墙钟 {wall:.0f} 秒；各条件进程内耗时 " + "，".join(f"{res['condition']} {res['seconds']:.0f}s" for res in results), flush=True)

    checks.add(g, "training_budget_and_seeds_as_registered", flags["budget_ok"] and len(training) == len(conditions) * 2 * reg["n_repeats"],
               f"每个条件、每个重复、每种学习方法的训练日志恰为 {n_train} 行，环境种子与登记相同，没有 truncated（共 {len(training)} 次训练）")
    heads = {(t["repeat"]): set() for t in training}
    for t in training:
        heads[t["repeat"]].add(t["true_context_head"])
    checks.add(g, "training_true_context_stream_shared", all(len(v) == 1 for v in heads.values()),
               "同一重复内，四个条件 × 两种学习方法的训练环境抽到的真实情境流（按全局步序号，前 300 步）完全相同——sigma 与动作都不改变它")
    checks.add(g, "replay_buffer_and_updates", flags["buffer_ok"] and flags["changed_ok"], "DQN 回放池保存全部转移，结束标志数等于完成的 episode 数、没有「超时」标记；训练后 DQN 参数改变；TS 更新次数等于训练步数")
    checks.add(g, "parameters_frozen_during_evaluation", flags["frozen_ok"], "评估用的 TS 后验与 DQN 参数从检查点重新加载（DQN 不带环境），校验值与训练结束时相同，评估前后也相同")
    prints = {}
    for t in training:
        prints.setdefault((t["repeat"], t["learner"]), set()).add(t["checkpoint_fingerprint"])
    checks.add(g, "each_condition_trained_its_own_model", all(len(v) == len(conditions) for v in prints.values()), "同一重复、同一算法种子下，四个条件训练出的参数互不相同（每个条件都重新训练，没有复用权重）")
    sums_ok, n_rows = True, 0
    for c in conditions:
        logged = {}
        for r in eval_rows[c]:
            key = (r["method"], r["repeat"], r["episode"])
            logged[key] = logged.get(key, 0.0) + r["reward_raw"]
        n_rows += len(eval_rows[c])
        mine = {(e["method"], e["repeat"], e["episode"]): e["return_raw"] for e in episodes if e["condition"] == c}
        sums_ok &= logged.keys() == mine.keys() and all(abs(logged[k] - mine[k]) < 1e-9 for k in mine)
    checks.add(g, "episode_returns_equal_sum_of_saved_logs", sums_ok and len(episodes) == len(conditions) * len(methods) * reg["n_repeats"] * reg["n_eval_episodes"],
               f"从保存的评估逐步日志（{n_rows} 行）重新读入求和，与 {len(episodes)} 个 episode 的累计奖励一致")
    index = {(e["condition"], e["method"], e["repeat"], e["episode"]): e for e in episodes}
    seeds_ok = all(index[(c, m, p["repeat"], k)]["env_seed"] == s for c in conditions for m in methods for p in reg["repeats"] for k, s in enumerate(p["eval_env_seeds"]))
    checks.add(g, "evaluation_seeds_paired_across_conditions_and_methods", seeds_ok, "每个重复内，四个条件 × 四种方法使用同一批评估种子，与登记相同")
    base_same = all(tuple(index[(c, m, r, k)][f] for f in ("return_raw", "steps", "n_action_1", "n_action_2", "n_action_3", "true_contexts")) ==
                    tuple(index[(conditions[0], m, r, k)][f] for f in ("return_raw", "steps", "n_action_1", "n_action_2", "n_action_3", "true_contexts"))
                    for c in conditions for m in ("no_reminder", "random") for r in range(reg["n_repeats"]) for k in range(reg["n_eval_episodes"]))
    checks.add(g, "no_reminder_and_random_identical_across_conditions", base_same, "不提醒与随机策略在四个条件下的每个评估 episode 的累计奖励、步数、各消息次数、真实情境序列完全相同（它们不看观测）")
    prefix_ok, compared = True, 0
    for r in range(reg["n_repeats"]):
        for k in range(reg["n_eval_episodes"]):
            seqs = [index[(c, m, r, k)]["true_contexts"] for c in conditions for m in methods]
            n = min(map(len, seqs))
            compared += n
            prefix_ok &= all(s[:n] == seqs[0][:n] for s in seqs)
    checks.add(g, "true_contexts_identical_on_common_prefix", prefix_ok, f"逐个评估 episode，比较 16 个（条件 × 方法）组合在共同存活步数内的真实情境序列：共 {compared} 个决策点，全部相同。动作、H、D 与存活时间不同属正常")
    leak_ok = all(r["obs_u"] == float(np.float32(r["diag_P"])) for c in conditions[1:] for r in eval_rows[c]) and all(r["obs_u"] == r["diag_true_C"] for r in eval_rows["C_reference"])
    checks.add(g, "logged_policy_observation_is_p_in_p_conditions", leak_ok, "评估日志中，概率条件下策略观测的第 1 维逐行等于 P，`C_reference` 下逐行等于真实情境")
    return {"episodes": episodes, "training": training, "eval_rows": eval_rows, "wall_seconds": wall, "condition_seconds": {res["condition"]: res["seconds"] for res in results}}


def summarize(cfg: dict, reg: dict, data: dict) -> dict:
    from scipy import stats as scipy_stats

    conditions, methods, n, episodes = list(cfg["conditions"]), cfg["methods"], reg["n_repeats"], data["episodes"]
    keys = ("return_raw", "steps", "n_messages", "message_share_while_alive", "n_action_1", "n_action_2", "n_action_3", "n_tailored", "n_tailored_correct", "n_tailored_wrong", "disengaged")
    by_repeat = []
    for c in conditions:
        for m in methods:
            for r in range(n):
                eps = [e for e in episodes if e["condition"] == c and e["method"] == m and e["repeat"] == r]
                by_repeat.append({"condition": c, "method": m, "repeat": r, "n_episodes": len(eps), **{k: float(np.mean([e[k] for e in eps])) for k in keys}})
    col = lambda c, m, k="return_raw": np.array([x[k] for x in by_repeat if x["condition"] == c and x["method"] == m])  # noqa: E731
    t_crit = float(scipy_stats.t.ppf(0.975, n - 1)) if n > 1 else float("nan")
    cells = {}
    for c in conditions:
        for m in methods:
            eps = [e for e in episodes if e["condition"] == c and e["method"] == m]
            tailored, correct = sum(e["n_tailored"] for e in eps), sum(e["n_tailored_correct"] for e in eps)
            exits = [e["steps"] for e in eps if e["disengaged"]]
            cells[f"{c}|{m}"] = {"mean": float(col(c, m).mean()), "sd": float(col(c, m).std(ddof=1)) if n > 1 else float("nan"), "min": float(col(c, m).min()), "max": float(col(c, m).max()),
                                 **{k: float(col(c, m, k).mean()) for k in keys[1:]}, "tailored_total": tailored, "tailored_correct_total": correct,
                                 "tailored_match_rate": correct / tailored if tailored else None, "mean_exit_step_when_disengaged": float(np.mean(exits)) if exits else None, "n_episodes": len(eps)}
    primary = {p["name"] for p in cfg["primary_comparisons"]}
    comparisons = []
    for c in conditions:
        name = f"{c}: dqn_greedy - ts_greedy"
        comparisons.append({"name": name, "role": "主要" if name in primary else ("敏感性" if c in cfg["sensitivity_conditions"] else "次要"), **paired_stats(col(c, "dqn_greedy"), col(c, "ts_greedy"), t_crit)})
    for m in ("ts_greedy", "dqn_greedy"):
        for c in conditions[1:]:
            name = f"{m}: {c} - C_reference"
            comparisons.append({"name": name, "role": "主要" if name in primary else "敏感性", **paired_stats(col(c, m), col("C_reference", m), t_crit)})
    for m in ("ts_greedy", "dqn_greedy"):
        for a, b in (("P_medium_noise", "P_low_noise"), ("P_high_noise", "P_medium_noise")):
            comparisons.append({"name": f"{m}: {a} - {b}", "role": "探索性", **paired_stats(col(a, m), col(b, m), t_crit)})
    behaviour = {}
    h_edges, c_edges = cfg["h_bins"], cfg["confidence_bins"]["edges"]
    for c in conditions:
        for m in methods:
            rows = [r for r in data["eval_rows"][c] if r["method"] == m]
            a, u, h = np.array([r["action"] for r in rows]), np.array([r["obs_u"] for r in rows]), np.array([r["obs_H"] for r in rows])
            conf, likely = np.abs(2 * u - 1), (u > 0.5).astype(int)
            kind = np.where(a == 0, 0, np.where(a == 1, 1, np.where(a - 2 == likely, 2, 3)))  # 0 不发 1 通用 2 定制给观测上更可能的情境 3 定制给更不可能的情境
            half = u == 0.5
            by_conf = [{"range": "u = 0.5（两类一样可能；概率条件的首步）", "n": int(half.sum()), "shares": [float(np.mean(a[half] == k)) for k in range(4)] if half.any() else None, "is_raw_actions": True}]
            for lo, hi in zip(c_edges[:-1], c_edges[1:]):
                mask = (conf >= lo) & (conf < hi) & ~half
                by_conf.append({"range": f"[{lo:.1f}, {min(hi, 1.0):.1f}{']' if hi > 1 else ')'}", "n": int(mask.sum()), "shares": [float(np.mean(kind[mask] == k)) for k in range(4)] if mask.any() else None, "is_raw_actions": False})
            behaviour[f"{c}|{m}"] = {"n_decisions": len(rows), "action_share": [float(np.mean(a == k)) for k in range(4)],
                                     "no_message_by_h": [{"range": f"[{lo:.1f}, {min(hi, 1.0):.1f}{']' if hi > 1 else ')'}", "n": int(np.sum((h >= lo) & (h < hi))),
                                                          "share": float(np.mean(a[(h >= lo) & (h < hi)] == 0)) if np.any((h >= lo) & (h < hi)) else None} for lo, hi in zip(h_edges[:-1], h_edges[1:])],
                                     "by_confidence": by_conf, "h_median": float(np.median(h)), "h_p95": float(np.percentile(h, 95))}
    train = {}
    for c in conditions:
        for learner in ("ts", "dqn"):
            runs = [t for t in data["training"] if t["condition"] == c and t["learner"] == learner]
            tail = [np.mean([ret for end, ret in t["episode_returns"] if end > 0.9 * reg["train_steps_per_learner_per_condition"]]) for t in runs]
            train[f"{c}|{learner}"] = {"env_steps": sorted({t["env_steps"] for t in runs}), "updates": sorted({t["updates"] for t in runs}), "seconds_mean": float(np.mean([t["seconds"] for t in runs])),
                                       "completed_episodes_mean": float(np.mean([t["completed_episodes"] for t in runs])), "training_return_last_10pct": float(np.mean(tail))}
    return {"by_repeat": by_repeat, "cells": cells, "comparisons": comparisons, "t_critical": t_crit, "behaviour": behaviour, "training": train}


def make_figures(run_dir: Path, cfg: dict, reg: dict, data: dict, summary: dict) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig_dir = run_dir / "figures"
    fig_dir.mkdir(exist_ok=True)
    conditions, methods = list(cfg["conditions"]), cfg["methods"]
    colors = {"no_reminder": "tab:gray", "random": "tab:olive", "ts_greedy": "tab:blue", "dqn_greedy": "tab:red", "ts": "tab:blue", "dqn": "tab:red"}
    labels = [f"{c}\n(sigma={cfg['conditions'][c]['sigma']})" for c in conditions]
    fig, ax = plt.subplots(figsize=(10, 4.8))
    for j, m in enumerate(methods):
        for i, c in enumerate(conditions):
            values = [x["return_raw"] for x in summary["by_repeat"] if x["condition"] == c and x["method"] == m]
            x0 = i + (j - 1.5) * 0.18
            ax.scatter([x0] * len(values), values, color=colors[m], alpha=0.6, s=14, label=m if i == 0 else None)
            ax.hlines(np.mean(values), x0 - 0.07, x0 + 0.07, color="k")
    ax.set_xticks(range(len(conditions)))
    ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylabel(f"raw return per evaluation episode\n(dot = one training repeat, mean of {reg['n_eval_episodes']} episodes)")
    ax.set_title("Frozen-policy evaluation by observation condition (dynamics identical; only the context observation differs)", fontsize=9)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, ncol=4)
    fig.tight_layout()
    fig.savefig(fig_dir / "returns_by_condition.png", dpi=130)
    plt.close(fig)

    n_train, width = reg["train_steps_per_learner_per_condition"], max(1000, reg["train_steps_per_learner_per_condition"] // 50)
    fig, axes = plt.subplots(1, len(conditions), figsize=(4 * len(conditions), 3.8), sharey=True)
    for ax, c in zip(axes, conditions):
        for learner in ("ts", "dqn"):
            curves = []
            for run in (t for t in data["training"] if t["condition"] == c and t["learner"] == learner):
                ends, rets = np.array([e for e, _ in run["episode_returns"]]), np.array([v for _, v in run["episode_returns"]])
                curves.append([rets[(ends > lo) & (ends <= lo + width)].mean() if np.any((ends > lo) & (ends <= lo + width)) else np.nan for lo in range(0, n_train, width)])
            curves, x = np.array(curves), np.arange(0, n_train, width) + width / 2
            ax.plot(x, np.nanmean(curves, axis=0), color=colors[learner], label=f"{learner} (with exploration)")
            ax.fill_between(x, np.nanmin(curves, axis=0), np.nanmax(curves, axis=0), color=colors[learner], alpha=0.15)
        ax.set_title(c, fontsize=9)
        ax.set_xlabel("training env steps")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("raw return per training episode")
    axes[0].legend(fontsize=7)
    fig.suptitle("Training-time returns (include exploration; not the evaluation result)", fontsize=9)
    fig.tight_layout()
    fig.savefig(fig_dir / "training_curves.png", dpi=130)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    for ax, m in zip(axes, ("ts_greedy", "dqn_greedy")):
        for k, c in enumerate(conditions):
            bins = summary["behaviour"][f"{c}|{m}"]["no_message_by_h"]
            ax.bar(np.arange(len(bins)) + (k - 1.5) * 0.2, [b["share"] if b["share"] is not None else 0 for b in bins], width=0.2, label=c)
        ax.set_xticks(range(len(bins)))
        ax.set_xticklabels([b["range"] for b in bins], fontsize=8)
        ax.set_xlabel("habituation H before the action")
        ax.set_title(f"{m}: share of decisions with no message", fontsize=9)
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("share of action 0 (bins with no decisions are shown as 0)")
    axes[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(fig_dir / "no_message_share_by_habituation.png", dpi=130)
    plt.close(fig)

    ex = cfg["example_trajectories"]
    fig, axes = plt.subplots(4, len(conditions), figsize=(4.2 * len(conditions), 8.5), sharex=True)
    for j, c in enumerate(conditions):
        for m in ("ts_greedy", "dqn_greedy"):
            rows = [r for r in data["eval_rows"][c] if r["method"] == m and r["repeat"] == ex["repeat"] and r["episode"] == ex["episode"]]
            steps = [r["step"] for r in rows]
            axes[0, j].step(steps, [r["action"] for r in rows], where="post", color=colors[m], label=m, alpha=0.8)
            axes[1, j].plot(steps, [r["obs_H"] for r in rows], color=colors[m])
            axes[2, j].plot(steps, [r["obs_D"] for r in rows], color=colors[m])
            axes[3, j].plot(steps, [r["cumulative_reward_raw"] for r in rows], color=colors[m])
        ref = [r for r in data["eval_rows"][c] if r["method"] == "no_reminder" and r["repeat"] == ex["repeat"] and r["episode"] == ex["episode"]]
        axes[0, j].scatter([r["step"] for r in ref], [r["diag_true_C"] + 2 for r in ref], marker="_", color="k", s=25, label="true context + 2 (diagnostic)")
        axes[0, j].plot([r["step"] for r in ref], [2 + r["obs_u"] for r in ref], color="gray", lw=0.6, label="2 + observed u")
        axes[0, j].set_title(c, fontsize=9)
        axes[3, j].set_xlabel("step")
    for ax, name in zip(axes[:, 0], ("action", "H before action", "D before action", "cumulative raw reward")):
        ax.set_ylabel(name)
    axes[0, 0].legend(fontsize=6)
    for ax in axes.ravel():
        ax.grid(alpha=0.3)
    fig.suptitle(f"Example evaluation episode fixed in advance (repeat {ex['repeat']}, episode {ex['episode']}; same environment seed in every panel)", fontsize=9)
    fig.tight_layout()
    fig.savefig(fig_dir / "example_episode.png", dpi=120)
    plt.close(fig)


def protection_checks(run_dir: Path, checks: Checks, g: str) -> None:
    s1 = subprocess.run([str(PART2 / ".venv" / "bin" / "python"), "-m", "pytest", "-q", str(PART2 / "tests")], cwd=PROJECT_ROOT, capture_output=True, text=True, check=False)
    s2 = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", str(PART2 / "tests_s2")], cwd=PROJECT_ROOT, capture_output=True, text=True, check=False)
    last = lambda p: ([x for x in p.stdout.strip().splitlines() if "passed" in x or "failed" in x or "error" in x] or [p.stderr.strip()[-200:]])[-1]  # noqa: E731
    checks.add(g, "s1_and_s2_tests_pass", s1.returncode == 0 and s2.returncode == 0, f"S1 的测试（S1 的环境）：{last(s1)}；S2 的测试（S2 的环境）：{last(s2)}")
    result_path = run_dir / "protection_check.json"
    proc = subprocess.run(["/usr/bin/python3", str(PART2 / "scripts" / "s3a_protect.py"), "verify", str(BASELINE), str(result_path)], cwd=PROJECT_ROOT, capture_output=True, text=True, check=False)
    result = read_json(result_path) if result_path.is_file() else {"ok": False}
    checks.add(g, "protected_files_unchanged", proc.returncode == 0 and result["ok"],
               f"与本轮开始时的基线（{result.get('n_baseline_files')} 个文件：Part 1、硬件、S1、S2 的代码、配置、模型和结果）比较：缺失 {result.get('missing')}，被改动 {result.get('changed_not_allowed')}，"
               f"S3A 之外的新文件 {result.get('new_outside_s3a')}；允许追加的说明文件有变化的：{result.get('changed_allowed')}；Git 暂存区不变 = {result.get('git_index_same')}；"
               f"上游仍为固定提交且无改动 = {result.get('upstream_same')}；四个虚拟环境的依赖清单不变 = {result.get('venvs_same')}")


def pct(v) -> str:
    return "不适用" if v is None else f"{100 * v:.1f}%"


def trajectory_text(rows: "list[dict]") -> str:
    digit = lambda u: str(min(9, int(u * 10)))  # noqa: E731
    return (f"真实情境 `{''.join(str(r['diag_true_C']) for r in rows)}`<br>观测 u×10 取整 `{''.join(digit(r['obs_u']) for r in rows)}`<br>动作 `{''.join(str(r['action']) for r in rows)}`<br>"
            f"{len(rows)} 步，H → {rows[-1]['next_H']:.2f}，D → {rows[-1]['next_D']:.2f}，累计 {rows[-1]['cumulative_reward_raw']:.1f}，{rows[-1]['termination_reasons']}")


def results_tables(cfg: dict, reg: dict, data: dict, summary: dict) -> "list[str]":
    conditions, methods, cells, beh, ex = list(cfg["conditions"]), cfg["methods"], summary["cells"], summary["behaviour"], cfg["example_trajectories"]
    n, ne = reg["n_repeats"], reg["n_eval_episodes"]
    lines = [f"### 每轮原始累计步数奖励（{n} 个重复的均值 ± 重复间标准差；每个重复先对 {ne} 个 episode 求平均）", "",
             md_table(["方法", *conditions], [[METHOD_TEXT[m], *[f"{cells[f'{c}|{m}']['mean']:.1f} ± {cells[f'{c}|{m}']['sd']:.1f}" for c in conditions]] for m in methods]), "",
             f"### 配对差（同一重复内相减；95% 区间为 t 分布，自由度 {n - 1}）", "",
             md_table(["比较", "性质", "差的均值", "差的标准差", "95% 区间", f"前者更高的重复数（共 {n}）", "最小 / 最大差"],
                      [[("**" + x["name"] + "**") if x["role"] == "主要" else x["name"], x["role"], f"{x['mean']:.1f}", f"{x['sd']:.1f}", f"[{x['ci95_low']:.1f}, {x['ci95_high']:.1f}]", x["n_positive"], f"{x['min']:.1f} / {x['max']:.1f}"]
                       for x in summary["comparisons"]]), "",
             "### 提醒、定制与退出（每轮平均；匹配率的分母是实际发出的定制消息数，不提醒不计入）", "",
             md_table(["条件", "方法", "存活步数", "提前退出率", "退出时的平均步数", "每轮提醒数", "存活期间提醒比例", "通用 / 情境0定制 / 情境1定制", "定制匹配率（正确数 / 定制数）", "每轮定制错误数"],
                      [[c, METHOD_TEXT[m], f"{v['steps']:.1f}", pct(v["disengaged"]), "—" if v["mean_exit_step_when_disengaged"] is None else f"{v['mean_exit_step_when_disengaged']:.1f}", f"{v['n_messages']:.1f}",
                        pct(v["message_share_while_alive"]), f"{v['n_action_1']:.1f} / {v['n_action_2']:.1f} / {v['n_action_3']:.1f}",
                        f"{pct(v['tailored_match_rate'])}（{v['tailored_correct_total']} / {v['tailored_total']}）", f"{v['n_tailored_wrong']:.2f}"]
                       for c in conditions for m in methods for v in [cells[f"{c}|{m}"]]]), "",
             "「存活期间提醒比例」= 提醒数 ÷ 存活步数；它和「每轮提醒数」是两回事（存活更久的策略比例可以更低而总数更多）。", "",
             "### 不提醒的比例，按动作前的习惯化 H 分段（括号内为决策点数）", "",
             md_table(["条件", "方法", *[b["range"] for b in beh[f"{conditions[0]}|ts_greedy"]["no_message_by_h"]], "H 中位数 / 95 分位"],
                      [[c, METHOD_TEXT[m], *[f"{pct(b['share']) if b['n'] else '—'}（{b['n']}）" for b in beh[f"{c}|{m}"]["no_message_by_h"]], f"{beh[f'{c}|{m}']['h_median']:.2f} / {beh[f'{c}|{m}']['h_p95']:.2f}"]
                       for c in conditions for m in ("ts_greedy", "dqn_greedy")]), "",
             "### 动作分布，按观测的把握程度 |2u − 1| 分段", "",
             "每格四个数依次为：不发 / 通用 / 定制给观测上更可能的情境 / 定制给更不可能的情境（括号内为决策点数）。`u = 0.5` 一行没有「更可能」的一方，四个数是原始动作 0/1/2/3 的比例。", "",
             md_table(["条件", "方法", *[b["range"] for b in beh[f"{conditions[1]}|ts_greedy"]["by_confidence"]]],
                      [[c, METHOD_TEXT[m], *[("—（0）" if not b["n"] else " / ".join(f"{100 * s:.0f}%" for s in b["shares"]) + f"（{b['n']}）") for b in beh[f"{c}|{m}"]["by_confidence"]]]
                       for c in conditions for m in ("ts_greedy", "dqn_greedy")]), "",
             f"### 示例轨迹（运行前固定：重复 {ex['repeat']} 的第 {ex['episode']} 个评估 episode；各格同一个环境种子）", "",
             md_table(["条件", "方法", "轨迹"], [[c, METHOD_TEXT[m], trajectory_text([r for r in data["eval_rows"][c] if r["method"] == m and r["repeat"] == ex["repeat"] and r["episode"] == ex["episode"]])]
                                            for c in conditions for m in ("ts_greedy", "dqn_greedy")]), "",
             "### 训练", "",
             md_table(["条件", "学习方法", "环境交互数", "更新次数", "平均耗时（秒）", "完成的训练 episode 数", "训练最后 10% 的平均回报（含探索）"],
                      [[c, learner, t["env_steps"], t["updates"], f"{t['seconds_mean']:.1f}", f"{t['completed_episodes_mean']:.0f}", f"{t['training_return_last_10pct']:.1f}"]
                       for c in conditions for learner in ("ts", "dqn") for t in [summary["training"][f"{c}|{learner}"]]])]
    return lines


def write_final(run_dir: Path, cfg: dict, reg: dict, data: dict, summary: dict, checks: Checks, ctx: dict) -> None:
    formal = reg["mode"] == "formal"
    q = ctx["observation_quality"]
    head = [f"运行目录：`{rel(run_dir)}`（{ctx['started']}）。规格：`part2_stepcount/docs/S3A_SPEC.md`；配置：`part2_stepcount/configs/s3a.json`。", "",
            f"**检查：{checks.count()} 项通过。**", ""]
    tables = results_tables(cfg, reg, data, summary)
    if not formal:
        stage_file(run_dir / "STAGE3_DEV.md", "S3A 阶段 3：小型开发运行与预算确认（不是结论）",
                   f"每个条件 1 个重复、每种学习方法 {reg['train_steps_per_learner_per_condition']:,} 步、{reg['n_eval_episodes']} 个评估 episode，用开发种子，把整条流程走一遍。",
                   "在动用正式种子之前，确认四个条件并行训练、冻结评估、日志和全部检查都能跑通，并估计正式预算的耗时。",
                   "与正式运行同一份代码，只换预算和种子；不根据这里的数值调任何参数。", "`scripts/s3a_run.py` 的 `run_matrix`；`src/s3_stepcount/experiment.py`。",
                   [*head, f"- 墙钟耗时：训练与评估 {data['wall_seconds']:.0f} 秒（四个条件并行）。按步数线性外推，正式矩阵（{cfg['formal']['train_steps']:,} 步 × {cfg['formal']['n_repeats']} 个重复）约需 "
                    f"{data['wall_seconds'] * cfg['formal']['train_steps'] * cfg['formal']['n_repeats'] / (reg['train_steps_per_learner_per_condition'] * reg['n_repeats']) / 60:.0f} 分钟，可行；**正式预算不作调整**。",
                    "- 下面的数值只有 1 个重复、5 个 episode，只用来确认流程，不作任何比较结论。", "", *tables], checks, "", ["开发运行不提供统计结论。"])
        return
    stage_file(run_dir / "STAGE4_TRAINING.md", "S3A 阶段 4：正式训练与冻结评估",
               f"四个条件各自重新训练 TS 与 DQN（每次 {reg['train_steps_per_learner_per_condition']:,} 步 × {reg['n_repeats']} 个重复），保存检查点；再从检查点加载，冻结参数，在 {reg['n_eval_episodes']} 个新的评估 episode 上评估四种方法。",
               "每个观测条件下策略要学的东西不同，必须各自训练；评估冻结才能说明「训练后的策略」而不是「边学边用」。",
               "四个条件在四个独立进程中并行运行（互不共享状态）；同一重复内各条件、各方法共用训练环境种子、算法种子和评估种子；种子、预算、超参数在训练前写入 `registration.json`。",
               "`src/s3_stepcount/experiment.py` 的 `run_condition`；`scripts/s3a_run.py` 的 `run_matrix`；训练循环与算法实现直接调用 S2 的 `s2_stepcount.runner`、`s2_stepcount.policies`。",
               [*head, f"- 墙钟耗时 {data['wall_seconds']:.0f} 秒；各条件进程内耗时：{ {k: round(v) for k, v in data['condition_seconds'].items()} }。",
                "- 检查点：`checkpoints/<条件>/ts_r<重复>.npz`、`dqn_r<重复>.zip`；训练日志 `logs/train_<条件>_<方法>_r<重复>.csv.gz`；评估日志 `logs/eval_<条件>.csv.gz`（含 `diag_true_C` 等诊断列）。",
                "- 正式矩阵只运行了这一次。"], checks, "4", ["训练期日志中的回报含探索，不是评估成绩。", "并行只为缩短墙钟时间；每个条件的结果与单独运行相同（各进程的随机源相互独立、由登记的种子决定）。"])
    primary = [x for x in summary["comparisons"] if x["role"] == "主要"]
    lines = ["# Part 2 · S3A 报告：情境观测误差实验", "", *head,
             "这是模拟器里的算法行为实验：奖励是模拟步数；P 是上游生成的模拟情境概率，不是 WESAD 分数、真实压力概率或压力强度；不是减压效果或真人干预的证据。",
             "S2 的结果在设计 S3A 之前已被查看；下面的「主要比较」只表示它们写于 S3A 的训练和评估之前。", "",
             "## 1. 本轮只改变了什么", "",
             "只改变策略拿到的情境信息：`C_reference` 给真实情境；三个概率条件给上游的情境概率 P（sigma = 0.2、0.4、0.8）。H、D、时钟 τ 照常公开；状态转移、四个动作、奖励、51 步、结束规则、TS 与 DQN 的超参数和预算都与 S2 相同。",
             f"门槛检查（`STAGE2_GATE.md`）确认：固定种子与固定动作下，四个条件的真实情境、H、D、奖励、结束步与原因逐步完全相同，上游 `rng0` 的状态逐步相同——**sigma 只影响观测**。", "",
             "## 2. 观测误差实际是多少（一直不提醒的轨迹，配对种子，第 1–50 步）", "",
             md_table(["条件", "sigma", "误判率（阈值 0.5）", "理论值", "Brier 分数"], [[c, v["sigma"], f"{100 * v['error_rate_at_0.5']:.2f}%（{v['n_errors']} / {v['n']}）", f"{100 * v['theoretical_error_rate']:.2f}%", f"{v['brier']:.4f}"] for c, v in q.items()]), "",
             "`C_reference` 的观测就是真实情境（误判率 0）。概率条件每轮首步的观测固定为 P = 0.5（上游初始化），单独统计、不计入上表。可靠性表与图见 `STAGE2_GATE.md`、`figures/observation_quality.png`。", "",
             "## 3. 预定主要比较", "",
             *[f"- **{x['name']}**：{x['mean']:+.1f} 步，95% 区间 [{x['ci95_low']:.1f}, {x['ci95_high']:.1f}]，{x['n_positive']}/{reg['n_repeats']} 个重复中前者更高（最小差 {x['min']:.1f}，最大差 {x['max']:.1f}）。" for x in primary], "",
             f"统计单位是 {reg['n_repeats']} 个独立训练重复。区间不跨 0 也只说明在这个模拟器、这套设置、这些重复里的差异，不是普遍的算法优劣。", "",
             "## 4. 全部结果", "", *tables, "",
             "图：`figures/returns_by_condition.png`、`figures/no_message_share_by_habituation.png`、`figures/example_episode.png`、`figures/training_curves.png`。", "",
             "## 5. 检查结果", "", checks.table(), "",
             "## 6. 结论边界", "",
             "- 奖励是模拟步数，「情境」是抽象的二值变量；观测噪声是独立同分布的高斯特征噪声，没有时间相关性；P 是校准良好的后验。真实传感器分数的误差结构不是这样。",
             "- H、D 仍然完全公开，现实中拿不到。只有确定性动力学、一套未搜索的超参数、一个训练预算、10 个重复。",
             "- TS 与 DQN 的差别同时来自目标（即时 / 累计）、模型（线性 / 神经网络）和探索方式，本轮没有拆分。",
             "- 结果不能说明任何策略适用于真实的减压设备或真人干预。", "",
             "## 7. 复现", "", "```bash",
             "part2_stepcount/s2_env/.venv/bin/python part2_stepcount/scripts/s3a_run.py gate      # 阶段 1–2",
             "part2_stepcount/s2_env/.venv/bin/python part2_stepcount/scripts/s3a_run.py dev       # 阶段 1–3",
             "part2_stepcount/s2_env/.venv/bin/python part2_stepcount/scripts/s3a_run.py formal    # 阶段 1、2、4、5",
             "part2_stepcount/s2_env/.venv/bin/python -m pytest -q part2_stepcount/tests_s3a", "```", "",
             f"本次运行总耗时 {ctx['elapsed_s']:.0f} 秒（{ctx['machine']}；四个条件并行）。登记 `registration.json`；逐 episode 汇总 `eval_episodes.csv`；逐重复汇总 `summary_by_repeat.csv`；全部统计 `summary.json`。"]
    (run_dir / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("mode", choices=["gate", "dev", "formal"])
    args = parser.parse_args()
    cfg = read_json(CONFIG_PATH)
    started, t0 = datetime.now().astimezone(), time.perf_counter()
    run_dir = PART2 / "outputs" / "s3a" / f"{started:%Y%m%dT%H%M%S}_{args.mode}"
    if run_dir.exists():
        print(f"运行目录已存在，不覆盖：{run_dir}", file=sys.stderr)
        return 2
    run_dir.mkdir(parents=True, exist_ok=False)
    import gymnasium
    import scipy
    import stable_baselines3
    import torch

    versions = {"python": platform.python_version(), "gymnasium": gymnasium.__version__, "numpy": np.__version__, "scipy": scipy.__version__, "torch": torch.__version__, "stable-baselines3": stable_baselines3.__version__}
    ctx = {"started": started.isoformat(timespec="seconds"), "versions": versions, "machine": f"{platform.system()} {platform.machine()}，CPU"}
    shutil.copy2(CONFIG_PATH, run_dir / "s3a_config_snapshot.json")
    shutil.copy2(PART2 / "docs" / "S3A_SPEC.md", run_dir / "S3A_SPEC_snapshot.md")
    (run_dir / "pip_freeze.txt").write_text(subprocess.run([sys.executable, "-m", "pip", "freeze"], capture_output=True, text=True, check=False).stdout, encoding="utf-8")
    info = {"stage": "Part 2 S3A", "mode": args.mode, "status": "running", "command": [Path(sys.executable).name, *sys.argv], "started_at": ctx["started"], "versions": versions,
            "source_sha256": {n: sha256_of_file(PART2 / n) for n in SOURCES + S2_SOURCES if (PART2 / n).is_file()}, "protection_baseline": rel(BASELINE)}
    write_json(run_dir / "run_info.json", info)
    checks, error, summary = Checks(), None, None
    try:
        stage1(run_dir, cfg, checks, ctx)
        if not checks.ok("1"):
            raise RuntimeError("输入审查未通过，停止")
        cls = import_env_class(cfg["upstream"])
        stage2(run_dir, cfg, cls, checks, ctx)
        if args.mode != "gate":
            if not checks.ok("2"):
                raise RuntimeError("门槛检查未全部通过，不开始训练：" + "、".join(c["name"] for c in checks.items if not c["passed"]))
            reg = registration(cfg, args.mode)
            reg.update(registered_at=datetime.now().astimezone().isoformat(timespec="seconds"), versions=versions, source_sha256=info["source_sha256"], upstream=cfg["upstream"],
                       note="本文件在任何训练和评估开始之前写入；S2 的结果此前已被查看")
            write_json(run_dir / "registration.json", reg)
            data = run_matrix(run_dir, cfg, reg, checks, "4 训练与冻结评估" if args.mode == "formal" else "3 开发运行")
            summary = summarize(cfg, reg, data)
            write_rows(run_dir / "summary_by_repeat.csv", summary["by_repeat"], list(summary["by_repeat"][0]))
            write_json(run_dir / "training_summary.json", [{k: v for k, v in t.items() if k not in ("episode_returns", "true_context_head")} for t in data["training"]])
            write_json(run_dir / "summary.json", {k: v for k, v in summary.items() if k != "by_repeat"})
            make_figures(run_dir, cfg, reg, data, summary)
        protection_checks(run_dir, checks, "5 既有工作未改动")
        ctx["elapsed_s"] = time.perf_counter() - t0
        if summary is not None:
            write_final(run_dir, cfg, reg, data, summary, checks, ctx)
    except Exception:  # noqa: BLE001 - 失败原因写入运行目录
        error = traceback.format_exc()
        print(error, file=sys.stderr)
    write_json(run_dir / "checks.json", checks.items)
    (run_dir / "CHECKS.md").write_text(f"# S3A 检查结果（{args.mode}）\n\n{checks.count()} 项通过。\n\n" + checks.table() + "\n", encoding="utf-8")
    ok = error is None and checks.ok()
    info.update({"status": "passed" if ok else "failed", "finished_at": datetime.now().astimezone().isoformat(timespec="seconds"), "elapsed_s": time.perf_counter() - t0, "traceback": error,
                 "checks_passed": checks.count(), "failed_checks": [c for c in checks.items if not c["passed"]], "cells": summary["cells"] if summary else None,
                 "comparisons": summary["comparisons"] if summary else None, "observation_quality": ctx.get("observation_quality")})
    write_json(run_dir / "run_info.json", info)
    print(f"[检查] {info['checks_passed']} 项通过" + ("" if ok else "；有未通过项或流程中断"))
    print(f"[输出] {rel(run_dir)}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
