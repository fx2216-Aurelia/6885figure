"""Part 2 · S3B：逐步隐藏内部状态 H、D 的观测消融实验（part2_stepcount/docs/S3B_SPEC.md）。

用法（在项目根目录，用 S2 的环境）：
    part2_stepcount/s2_env/.venv/bin/python part2_stepcount/scripts/s3b_run.py gate     # 阶段 1–2
    part2_stepcount/s2_env/.venv/bin/python part2_stepcount/scripts/s3b_run.py dev      # 阶段 1–3
    part2_stepcount/s2_env/.venv/bin/python part2_stepcount/scripts/s3b_run.py formal   # 阶段 1、2、4、5

三个条件只在「策略能看到什么」上不同：[P,H,D,tau,P·H]、[P,H,tau,P·H]、[P,tau]。模拟器内部照常更新 H、D。
不修改上游源码、S1、S2、S3A、Part 1 或硬件部分；通用的小工具从 S3A 的入口脚本只读导入。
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
sys.path.insert(0, str(PART2 / "scripts"))
os.environ.setdefault("MPLCONFIGDIR", str(PART2 / ".cache" / "matplotlib"))

import numpy as np  # noqa: E402

from s1_stepcount.upstream import import_env_class, sha256_of_file, verify_upstream  # noqa: E402
from s2_stepcount.policies import DQNGreedyPolicy, LinearThompsonSampling, NoReminderPolicy, RandomPolicy, dqn_fingerprint  # noqa: E402
from s2_stepcount.runner import build_dqn, paired_stats, seed_list, train_dqn, train_ts  # noqa: E402
from s3_stepcount.evaluation import run_episodes, score_episodes  # noqa: E402
from s3_stepcount.experiment import write_rows  # noqa: E402
from s3_stepcount.views import make_env as s3a_make_env  # noqa: E402
from s3a_run import Checks, md_table, pct, raises, read_json, rel, stage_file, write_json  # noqa: E402 - 只读复用 S3A 入口里的通用小工具
from s3b_stepcount.training import count_parameters, run_condition, train_ts_view  # noqa: E402
from s3b_stepcount.views import LOG_FIELDS, make_env  # noqa: E402

CONFIG_PATH = PART2 / "configs" / "s3b.json"
BASELINE = PART2 / "outputs" / "s3b" / "_protection" / "baseline_20261203T1907.json"
SOURCES = ["src/s3b_stepcount/views.py", "src/s3b_stepcount/training.py", "scripts/s3b_run.py", "scripts/s3b_protect.py", "configs/s3b.json", "docs/S3B_SPEC.md", "tests_s3b/test_s3b.py"]
REUSED = ["src/s2_stepcount/policies.py", "src/s2_stepcount/runner.py", "src/s3_stepcount/adapter.py", "src/s3_stepcount/evaluation.py", "src/s3_stepcount/experiment.py", "scripts/s3a_run.py", "configs/s3a.json", "configs/s2.json"]
METHOD_TEXT = {"no_reminder": "不提醒", "random": "随机", "ts_greedy": "TS 贪心", "dqn_greedy": "DQN 贪心"}
FLOATS = ("diag_P", "diag_true_H", "diag_true_D", "reward_raw", "reward_learning", "diag_next_true_H", "diag_next_true_D", "cumulative_reward_raw")
INTS = ("repeat", "env_seed", "episode", "step", "diag_true_C", "action", "diag_next_true_C")


def read_log(path: Path) -> "list[dict]":
    with gzip.open(path, "rt", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        for k in FLOATS:
            r[k] = float(r[k])
        for k in INTS:
            r[k] = int(r[k])
        r["terminated"], r["truncated"], r["policy_obs"] = r["terminated"] == "True", r["truncated"] == "True", json.loads(r["policy_obs"])
    return rows


def registration(cfg: dict, mode: str) -> dict:
    plan = cfg[mode]
    repeats = [{"repeat": r, "train_env_seed": seed_list(plan["seeds"]["train_env"], r)[0], "ts_policy_seed": seed_list(plan["seeds"]["ts_policy"], r)[0], "dqn_seed": seed_list(plan["seeds"]["dqn"], r)[0],
                "random_policy_seed": seed_list(plan["seeds"]["random_policy"], r)[0], "eval_env_seeds": seed_list(plan["seeds"]["eval_env"], r, plan["n_eval_episodes"])} for r in range(plan["n_repeats"])]
    return {"mode": mode, "train_steps_per_learner_per_condition": plan["train_steps"], "n_repeats": plan["n_repeats"], "n_eval_episodes": plan["n_eval_episodes"], "conditions": cfg["conditions"],
            "env_kwargs": cfg["env"]["kwargs"], "methods": cfg["methods"], "repeats": repeats, "comparisons": cfg["comparisons"], "bins": cfg["bins"], "ts": cfg["ts"], "dqn": cfg["dqn"],
            "reward_scale": cfg["reward_scale"], "expected_model_sizes": cfg["expected_model_sizes"], "pairing": "同一重复内，三个条件与四种方法共用训练环境种子、算法种子和评估环境种子"}


def seeds_of(config: dict) -> set:
    out = {s for mode in ("formal", "dev") for key, rule in config[mode]["seeds"].items() for r in range(config[mode]["n_repeats"]) for s in seed_list(rule, r, config[mode]["n_eval_episodes"] if key == "eval_env" else 1)}
    gate = config.get("gate", {})
    for key in ("isolation_seeds", "observation_check_seeds"):
        if key in gate:
            out |= {gate[key]["base"] + i for i in range(gate[key]["n"])}
    if gate:
        out |= {gate["isolation_random_sequence_seed"], *gate["diagnostic_independence_seeds"].values()}
    return out


def fixed_sequences(cfg: dict) -> "dict[str, list[int]]":
    rng = np.random.default_rng(cfg["gate"]["isolation_random_sequence_seed"])
    return {"always_0": [0] * 51, "always_1": [1] * 51, "always_2": [2] * 51, "always_3": [3] * 51, "generic_x4_then_0": [1] * 4 + [0] * 47, "fixed_random": [int(a) for a in rng.integers(4, size=51)]}


def rollout(cls, cfg: dict, condition: str, seed: int, actions: "list[int]", diagnostics: str = "on") -> "list[dict]":
    env = make_env(cls, cfg, 1, condition, "gate", "fixed", 0, diagnostics)
    env.reset(seed=seed)
    for a in actions:
        if env.step(a)[2]:
            break
    return [dict(r, policy_obs=json.loads(r["policy_obs"]), next_policy_obs=json.loads(r["next_policy_obs"])) for r in env.rows]


TRUTH = ("diag_true_C", "diag_true_H", "diag_true_D", "reward_raw", "diag_next_true_C", "diag_next_true_H", "diag_next_true_D", "terminated", "termination_reasons")


# ---------- 阶段 1 ----------


def stage1(run_dir: Path, cfg: dict, checks: Checks, ctx: dict) -> None:
    g = "1 输入审查"
    s3a_cfg, s2_cfg = read_json(PART2 / cfg["s3a_reference"]["config"]), read_json(PART2 / cfg["s2_reference"]["config"])
    s3a_run = PART2 / cfg["s3a_reference"]["formal_run"]
    info, reg = read_json(s3a_run / "run_info.json"), read_json(s3a_run / "registration.json")
    expected = ["REPORT.md", "INTERPRETATION.md", "STAGE2_GATE.md", "summary.json", "eval_episodes.csv", "registration.json", "s3a_config_snapshot.json", "logs/eval_P_medium_noise.csv.gz"] \
        + [f"checkpoints/P_medium_noise/{k}_r{r}.{ext}" for r in range(10) for k, ext in (("ts", "npz"), ("dqn", "zip"))]
    missing = [n for n in expected if not (s3a_run / n).is_file()]
    checks.add(g, "s3a_formal_run_exists_and_is_complete", info["status"] == "passed" and info["mode"] == "formal" and info["checks_passed"] == "38/38" and not missing and reg["mode"] == "formal" and reg["n_repeats"] == 10,
               f"`{cfg['s3a_reference']['formal_run']}`：run_info 状态 {info['status']}、模式 {info['mode']}、检查 {info['checks_passed']}；{len(expected)} 个应有文件缺失 {missing}。按运行记录的内容确认，不按目录日期挑选")
    same = {n: info["source_sha256"].get(n) == sha256_of_file(PART2 / n) for n in info["source_sha256"]}
    checks.add(g, "s3a_and_s2_code_unchanged_since_s3a_formal_run", all(same.values()) and sha256_of_file(s3a_run / "s3a_config_snapshot.json") == sha256_of_file(PART2 / "configs" / "s3a.json"),
               f"S3A 正式运行记录的 {len(same)} 个源文件（S3A 与 S2 的代码、配置）校验值与当前相同；S3A 配置与其快照相同")
    want_kw = {**s3a_cfg["env"]["kwargs_without_sigma"], "sigma": s3a_cfg["conditions"]["P_medium_noise"]["sigma"]}
    checks.add(g, "environment_is_s3a_medium_noise", cfg["env"]["kwargs"] == want_kw and cfg["env"]["kwargs"]["sigma"] == 0.4 and cfg["env"]["context_view"] == "P" and cfg["env"]["kwargs"]["n_version"] == 0,
               "S3B 的上游参数与 S3A 的 `P_medium_noise` 逐项相同（sigma 0.4、确定性动力学、观测含 P）")
    checks.add(g, "learners_and_scaling_equal_s2_and_s3a", all(cfg[k] == s3a_cfg[k] == s2_cfg[k] for k in ("ts", "dqn", "reward_scale", "methods", "upstream"))
               and all(cfg[m][k] == s3a_cfg[m][k] for m in ("formal", "dev") for k in ("train_steps", "n_repeats", "n_eval_episodes")),
               "TS、DQN 的全部超参数、奖励缩放、方法清单、上游版本与 S2、S3A 相同；训练预算、重复数、评估 episode 数与 S3A 相同")
    feats = {c: v["features"] for c, v in cfg["conditions"].items()}
    checks.add(g, "three_conditions_as_specified", feats == {"B0_P_H_D": ["P", "H", "D", "tau", "PH"], "B1_P_H": ["P", "H", "tau", "PH"], "B2_P": ["P", "tau"]}, f"三个条件的策略输入（顺序固定）：{feats}")
    mine = seeds_of(cfg)
    used = {0, 1, 3, 5, 7, 11, 21, 31, 41, 77, 78, 12345, 4000} | seeds_of(s2_cfg) | seeds_of(s3a_cfg)
    n_listed = sum(len(seed_list(rule, r, cfg[m]["n_eval_episodes"] if k == "eval_env" else 1)) for m in ("formal", "dev") for k, rule in cfg[m]["seeds"].items() for r in range(cfg[m]["n_repeats"])) + cfg["gate"]["isolation_seeds"]["n"] + 4
    checks.add(g, "seeds_new_and_disjoint", len(mine) == n_listed and not (mine & used), f"S3B 登记的 {len(mine)} 个种子互不重复，也不与 S1、S2、S3A 用过的 {len(used)} 个种子（含它们的开发、训练、评估、门槛检查种子）重叠")
    upstream = verify_upstream(cfg["upstream"])
    checks.add(g, "upstream_is_the_pinned_unmodified_commit", upstream["commit_matches"] and upstream["worktree_clean"] and upstream["sha256_matches"], f"上游 HEAD `{upstream['head']}`，工作区无改动，校验值相符")
    base = read_json(BASELINE)
    checks.add(g, "protection_baseline_recorded_before_any_s3b_file", len(base["files"]) > 1500 and not any("s3b" in n.lower() for n in base["files"]),
               f"基线 `{rel(BASELINE)}`（{base['taken_at']}）：{len(base['files'])} 个已有文件（Part 1、硬件、S1、S2、S3A 的代码、配置、模型、结果）的 SHA-256，Git 状态与暂存区，上游提交，四个虚拟环境的依赖清单；其中没有 S3B 文件")
    stage_file(run_dir / "STAGE1_INPUT_AUDIT.md", "S3B 阶段 1：规格、输入审查与保护清单",
               "确认 S3B 要沿用的 S3A 正式运行确实存在且完整；确认 S3B 的环境、算法、预算与 S3A 的中等噪声条件相同，只有策略输入不同；记录保护基线。",
               "S3B 的比较以「除了策略能看到什么，其余都不变」为前提。引用的运行或配置若有出入，后面的差异就说不清来源。",
               "读取 S3A 的 run_info、registration 与文件清单（按内容判断）；逐项比较配置；核对种子集合；核对上游提交；读取开始时保存的保护基线。",
               "`scripts/s3b_run.py` 的 `stage1`；`scripts/s3b_protect.py`。",
               ["- 规格：`part2_stepcount/docs/S3B_SPEC.md`（快照 `S3B_SPEC_snapshot.md`）；配置：`part2_stepcount/configs/s3b.json`（快照 `s3b_config_snapshot.json`）。",
                f"- 开始时的 Git 暂存区（原样保留）：`{base['git_staged'].strip().replace(chr(10), '；').replace(chr(9), ' ')}`。",
                f"- 依赖（S2 的环境，未升级、未新增）：{ctx['versions']}。完整清单 `pip_freeze.txt`。"],
               checks, g, ["S2、S3A 的结果已被查看，S3B 不是未受其影响的预注册实验。", "保护基线只覆盖项目目录内的文件。"])
    print(f"[阶段 1] 输入审查 {checks.count(g)} 项通过", flush=True)


# ---------- 阶段 2：门槛检查 ----------


def stage2(run_dir: Path, cfg: dict, cls, checks: Checks, ctx: dict) -> None:
    from stable_baselines3 import DQN

    conditions, gate = list(cfg["conditions"]), cfg["gate"]
    seeds = [gate["isolation_seeds"]["base"] + i for i in range(gate["isolation_seeds"]["n"])]
    sequences = fixed_sequences(cfg)
    runs = {(c, s, name): rollout(cls, cfg, c, s, actions) for c in conditions for s in seeds for name, actions in sequences.items()}

    g = "2a 动力学一致"
    bad, n_steps, ends = [], 0, set()
    for s in seeds:
        for name in sequences:
            ref = [tuple(r[k] for k in TRUTH) for r in runs[(conditions[0], s, name)]]
            n_steps += len(ref)
            ends.add(runs[(conditions[0], s, name)][-1]["termination_reasons"])
            bad += [(c, s, name) for c in conditions[1:] if [tuple(r[k] for k in TRUTH) for r in runs[(c, s, name)]] != ref]
    checks.add(g, "true_dynamics_identical_across_conditions", not bad and n_steps > 2000,
               f"{len(seeds)} 个种子 × {len(sequences)} 条固定动作序列，三个条件逐步比较（每个条件 {n_steps} 步）：真实 C、H、D、奖励、结束步与结束原因完全相同（出现过的结束原因 {sorted(ends)}）。不同的：{bad}")

    g = "2b 与 S3A 中等噪声一致"
    s3a_same = True
    for s in seeds:
        env = s3a_make_env(cls, cfg["env"]["kwargs"], 1, "P", cfg["reward_scale"], "gate", "P_medium_noise", "fixed", 0)
        env.reset(seed=s)
        for a in sequences["fixed_random"]:
            if env.step(a)[2]:
                break
        mine = runs[("B0_P_H_D", s, "fixed_random")]
        s3a_same &= len(env.rows) == len(mine) and all(m["policy_obs"] == [r["obs_u"], r["obs_H"], r["obs_D"], r["obs_tau"], r["obs_uH"]] and m["reward_learning"] == r["reward_learning"]
                                                       and m["diag_true_C"] == r["diag_true_C"] for m, r in zip(mine, env.rows))
    checks.add(g, "b0_observation_equals_s3a_medium_noise", s3a_same, f"同样的 {len(seeds)} 个种子和固定随机动作序列：`B0_P_H_D` 的策略观测、学习用奖励、真实情境与 S3A 的 `P_medium_noise` 环境逐步逐位相同")
    s3a_run = PART2 / cfg["s3a_reference"]["formal_run"]
    plan = read_json(s3a_run / "registration.json")["repeats"][0]
    with open(s3a_run / "eval_episodes.csv", newline="", encoding="utf-8") as f:
        want = {(r["method"], int(r["episode"])): (float(r["return_raw"]), int(r["steps"]), int(r["n_tailored_correct"])) for r in csv.DictReader(f) if r["condition"] == "P_medium_noise" and r["repeat"] == "0"}
    ckpt = s3a_run / "checkpoints" / "P_medium_noise"
    policies = {"no_reminder": NoReminderPolicy(), "random": RandomPolicy(plan["random_policy_seed"]), "ts_greedy": LinearThompsonSampling.load(ckpt / "ts_r0.npz"), "dqn_greedy": DQNGreedyPolicy(DQN.load(ckpt / "dqn_r0.zip", device="cpu"))}
    worst, same, n_eps = 0.0, True, 0
    for method, policy in policies.items():
        env = make_env(cls, cfg, 0, "B0_P_H_D", "gate", method, 0)
        run_episodes(policy, env, plan["eval_env_seeds"])
        for ep in score_episodes(env.rows):
            ref = want[(method, ep["episode"])]
            worst, same, n_eps = max(worst, abs(ep["return_raw"] - ref[0])), same and ep["steps"] == ref[1] and ep["n_tailored_correct"] == ref[2], n_eps + 1
    checks.add(g, "b0_replays_s3a_checkpoints_exactly", worst <= 1e-9 and same and n_eps == 120,
               f"用 S3A 正式运行 `P_medium_noise` 重复 0 的检查点（TS、DQN）和同样的随机策略种子，在 S3B 的 `B0_P_H_D` 环境上回放 S3A 的 30 个评估种子：四种方法共 {n_eps} 轮，累计奖励最大相差 {worst:.1e}，步数与定制正确数全部相同。（只作核对，不计入 S3B 的结果）")

    g = "2c 输入与信息边界"
    tau = lambda step: float(np.float32((51 - step) / 51))  # noqa: E731
    order_ok, shapes = True, {}
    for c in conditions:
        names = cfg["conditions"][c]["features"]
        for s in seeds:
            for r in runs[(c, s, "fixed_random")]:
                values = {"P": r["diag_P"], "H": r["diag_true_H"], "D": r["diag_true_D"], "tau": tau(r["step"]), "PH": float(np.float32(r["diag_P"]) * np.float32(r["diag_true_H"]))}
                order_ok &= r["policy_obs"] == [values[n] for n in names] and len(r["policy_obs"]) == len(names)
        env = make_env(cls, cfg, 1, c, "gate", "x", 0)
        model = build_dqn(env, cfg, seed=1)
        shapes[c] = {"obs_shape": list(env.observation_space.shape), "dqn_q_net_parameters": count_parameters(model), "ts_weights_per_action": env.observation_space.shape[0] + 1}
    ctx["shapes"] = shapes
    checks.add(g, "input_dimension_order_and_derived_terms", order_ok and all(shapes[c]["dqn_q_net_parameters"] == cfg["expected_model_sizes"]["dqn_q_net_parameters"][c]
                                                                                and shapes[c]["ts_weights_per_action"] == cfg["expected_model_sizes"]["ts_weights_per_action"][c] for c in conditions),
               f"每个条件的策略观测逐步等于按清单顺序取出的分量（P、H、D、τ 及 float32 的 P·H）：{ {c: cfg['conditions'][c]['features'] for c in conditions} }；维数与模型大小：{shapes}")
    b2_same, h_differs = True, 0
    for s in seeds:
        a, b, c3 = (runs[("B2_P", s, n)] for n in ("always_0", "always_1", "fixed_random"))
        for x, y in ((a, b), (a, c3)):
            n = min(len(x), len(y))
            b2_same &= [r["policy_obs"] for r in x[:n]] == [r["policy_obs"] for r in y[:n]]
            h_differs += sum(1 for p, q in zip(x[:n], y[:n]) if p["diag_true_H"] != q["diag_true_H"] or p["diag_true_D"] != q["diag_true_D"])
    checks.add(g, "b2_observation_independent_of_hidden_h_and_d", b2_same and h_differs > 500,
               f"`B2_P`：同一种子、不同动作序列（一直不发 / 一直通用 / 固定随机）下，策略观测在共同存活的每一步都逐位相同，而这些步里真实 H 或 D 有 {h_differs} 步不同——观测只取决于 P 和 τ，没有带出 H、D")
    b1_same, d_differs, n_cmp = True, 0, 0
    for s in seeds:
        x, y = runs[("B1_P_H", s, "always_1")], runs[("B1_P_H", s, "always_2")]
        n = min(len(x), len(y))
        n_cmp += n
        b1_same &= [r["policy_obs"] for r in x[:n]] == [r["policy_obs"] for r in y[:n]]
        d_differs += sum(1 for p, q in zip(x[:n], y[:n]) if p["diag_true_D"] != q["diag_true_D"])
    checks.add(g, "b1_observation_independent_of_hidden_d", b1_same and d_differs > 20,
               f"`B1_P_H`：一直发通用消息与一直发情境 0 定制消息，H 的变化相同而 D 的变化不同；共同存活的 {n_cmp} 步里策略观测逐位相同，其中 {d_differs} 步的真实 D 不同——观测没有带出 D")
    env = make_env(cls, cfg, 1, "B2_P", "gate", "x", 0)
    reset_keys = set(env.reset(seed=seeds[0])[1])
    step_keys = set()
    for a in sequences["fixed_random"]:
        out = env.step(a)
        step_keys |= set(out[4])
        if out[2]:
            break
    checks.add(g, "info_contains_no_hidden_state", step_keys == {"termination_reasons", "steps_taken", "reward_raw"} and reset_keys == {"upstream_seed", "episode_in_stream"},
               f"`step` 的 info 只有 {sorted(step_keys)}，`reset` 的 info 只有 {sorted(reset_keys)}：没有真实情境、H 或 D")
    n, ds = gate["diagnostic_independence_steps"], gate["diagnostic_independence_seeds"]
    diag_ok, diag_used = True, True
    for c in conditions:
        prints, cols = {}, {}
        for mode in ("on", "off", "scrambled"):
            env = make_env(cls, cfg, ds["env"], c, "gate", "ts", 0, diagnostics=mode)
            ts, _ = train_ts_view(env, cfg, ds["ts"], ds["env"], n)
            cols[mode] = [(r["diag_true_C"], r["diag_true_H"]) for r in env.rows[:300]]
            ts_actions = tuple(r["action"] for r in env.rows)
            env = make_env(cls, cfg, ds["env"], c, "gate", "dqn", 0, diagnostics=mode)
            model, _ = train_dqn(env, cfg, ds["dqn"], ds["env"], n)
            prints[mode] = (ts.fingerprint(), dqn_fingerprint(model), ts_actions, tuple(r["action"] for r in env.rows), tuple(r["policy_obs"] for r in env.rows[:300]))
        diag_ok &= prints["on"] == prints["off"] == prints["scrambled"]
        diag_used &= set(cols["off"]) == {(None, None)} and all(a[0] == 1 - b[0] and abs(a[1] - (1 - b[1])) < 1e-12 for a, b in zip(cols["on"], cols["scrambled"]))
    checks.add(g, "diagnostics_do_not_influence_policies", diag_ok and diag_used,
               f"三个条件各训练 {n} 步：诊断正常、关闭、故意篡改副本（C 取反，H、D 换成 1 减原值）三种情况下，TS 后验与 DQN 参数的校验值、训练中的动作序列和策略观测都相同；日志里的诊断列确实不同（正常 / 全空 / 被篡改）")

    g = "2d 时序、种子与接口"
    rows = [r for s in seeds for r in runs[("B1_P_H", s, "fixed_random")]]
    tailored = [r for r in rows if r["action"] >= 2 and not r["terminated"]]
    # 预期步数按规则直接写出：定制正确 0.1 + 200·(1 − 动作后的 H)，定制错误 0.1。（习惯化饱和时两者相同，所以不能只看「有没有增量」。）
    expected = lambda r, c: 0.1 + (200.0 * (1.0 - r["diag_next_true_H"]) if r["action"] - 2 == c else 0.0)  # noqa: E731
    before = sum(1 for r in tailored if abs(r["reward_raw"] - expected(r, r["diag_true_C"])) < 0.01)
    after = sum(1 for r in tailored if abs(r["reward_raw"] - expected(r, r["diag_next_true_C"])) < 0.01)
    chain = all(a["next_policy_obs"] == b["policy_obs"] and a["diag_next_true_H"] == b["diag_true_H"] for a, b in zip(rows, rows[1:]) if a["env_seed"] == b["env_seed"] and not a["terminated"])
    checks.add(g, "reward_and_observation_timing", before == len(tailored) and after < len(tailored) and chain and len(tailored) > 50,
               f"`B1_P_H` 下 {len(tailored)} 个未结束的定制消息步：奖励等于按「动作前的真实情境」和规则算出的步数，{before}/{len(tailored)} 相符（若错位一格用动作后的情境，只有 {after}/{len(tailored)} 相符）；每步返回的观测恰是下一步决策的观测")
    env = make_env(cls, cfg, seeds[1], "B2_P", "gate", "x", 0)

    def p_seq(seed):
        env.reset(seed=seed)
        return [float(env.step(0)[0][0]) for _ in range(12)]

    a, b, c2, d2 = p_seq(seeds[2]), p_seq(seeds[2]), p_seq(None), p_seq(None)
    checks.add(g, "seeding_and_consecutive_episodes", a == b and c2 != d2 and c2 != a and raises(RuntimeError, lambda: [env.step(0) for _ in range(60)]) and raises(ValueError, lambda: (env.reset(), env.step(4))),
               "指定同一种子两次得到相同的观测序列；不给种子连续两轮不同（随机流继续）；结束后再 step 报 RuntimeError；非法动作报 ValueError")
    from gymnasium.utils.env_checker import check_env as gym_check
    from stable_baselines3.common.env_checker import check_env as sb3_check

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        lib = {c: not raises(Exception, lambda c=c: gym_check(make_env(cls, cfg, 7, c, "gate", "x", 0).env, skip_render_check=True)) and not raises(Exception, lambda c=c: sb3_check(make_env(cls, cfg, 7, c, "gate", "x", 0))) for c in conditions}
    checks.add(g, "gymnasium_and_sb3_interface_checks", all(lib.values()), f"三个条件的环境都通过 Gymnasium 与 Stable-Baselines3 的 `check_env`：{lib}")
    mine, _ = train_ts_view(make_env(cls, cfg, ds["env"], "B0_P_H_D", "gate", "ts", 0), cfg, ds["ts"], ds["env"], n)
    theirs, _ = train_ts(make_env(cls, cfg, ds["env"], "B0_P_H_D", "gate", "ts", 0), cfg, ds["ts"], ds["env"], n)
    checks.add(g, "ts_training_loop_equals_s2_on_b0", mine.fingerprint() == theirs.fingerprint(), f"S3B 的 `train_ts_view` 与 S2 的 `train_ts` 在 `B0_P_H_D` 上训练 {n} 步，后验逐位相同（S3B 的循环只是把特征维数改为取自观测空间）")
    base_same = True
    for method, make in (("no_reminder", lambda: NoReminderPolicy()), ("random", lambda: RandomPolicy(gate["isolation_random_sequence_seed"]))):
        scored = []
        for c in conditions:
            env = make_env(cls, cfg, 0, c, "gate", method, 0)
            run_episodes(make(), env, seeds)
            scored.append([(e["return_raw"], e["steps"], e["n_action_1"], e["n_action_2"], e["n_action_3"], e["true_contexts"], e["termination_reasons"]) for e in score_episodes(env.rows)])
        base_same &= all(x == scored[0] for x in scored)
    checks.add(g, "no_reminder_and_random_identical_across_conditions", base_same, f"不提醒与随机策略（每个条件用同一策略种子重建）在三个条件下、{len(seeds)} 个种子上逐轮相同")
    write_json(run_dir / "gate_checks.json", [c for c in checks.items if c["group"].startswith("2")])
    stage_file(run_dir / "STAGE2_GATE.md", "S3B 阶段 2：动力学、信息边界与时序检查（训练前的门槛）",
               "确认三个条件的真实动力学完全相同，差别只在策略能看到什么；确认被隐藏的 H、D 和真实情境没有以任何形式进入策略；确认 `B0_P_H_D` 就是 S3A 的中等噪声条件。",
               "如果隐藏状态时不小心改了动力学，或隐藏量从别的通路漏给了策略，后面的比较就不是「信息限制」的效果。",
               "固定种子与固定动作序列逐步比较真实量；用「不同动作序列下观测是否相同」检查隐藏量有没有带出；把诊断关闭或篡改后重训；用 S3A 的检查点回放；对照错位一格的解释。",
               "`scripts/s3b_run.py` 的 `stage2`、`rollout`；`src/s3b_stepcount/views.py`（`ObservationView`、`DiagnosticLogger`）；`src/s3b_stepcount/training.py`。",
               ["## 各条件的输入与模型大小", "",
                md_table(["条件", "策略输入（顺序）", "维数", "DQN Q 网络参数量", "TS 每个动作的参数个数（含截距）"],
                         [[c, " , ".join(cfg["conditions"][c]["features"]), shapes[c]["obs_shape"][0], shapes[c]["dqn_q_net_parameters"], shapes[c]["ts_weights_per_action"]] for c in conditions]), "",
                "输入维数不同，DQN 第一层和 TS 的参数个数随之不同；隐藏层与训练设置不变。所以本轮反映的是当前实现在信息受限时的表现，不是某个状态变量普遍的信息价值。"],
               checks, "2",
               ["隔离检查用的是固定动作序列；正式运行后再用日志核对各条件、各方法共同存活前缀上的真实情境。",
                "这里确认的是「读数没有给策略」。奖励与终止反馈照常提供，H、D 原则上可从历史部分推断；本轮的两种策略都没有显式记忆。"])
    print(f"[阶段 2] 门槛检查 {checks.count('2')} 项通过", flush=True)


# ---------- 阶段 3/4：训练与冻结评估 ----------


def run_matrix(run_dir: Path, cfg: dict, reg: dict, checks: Checks, g: str) -> dict:
    import multiprocessing

    (run_dir / "logs").mkdir()
    (run_dir / "checkpoints").mkdir()
    conditions, methods, n_train = list(cfg["conditions"]), cfg["methods"], reg["train_steps_per_learner_per_condition"]
    tasks = [{"cfg": cfg, "condition": c, "run_dir": str(run_dir), "train_steps": n_train, "repeats": reg["repeats"]} for c in conditions]
    started = time.perf_counter()
    with ProcessPoolExecutor(max_workers=cfg["max_parallel_conditions"], mp_context=multiprocessing.get_context("spawn")) as pool:
        results = list(pool.map(run_condition, tasks))
    wall = time.perf_counter() - started
    episodes = [e for res in results for e in res["episodes"]]
    training = [t for res in results for t in res["training"]]
    flags = {k: all(res["flags"][k] for res in results) for k in results[0]["flags"]}
    eval_rows = {c: read_log(run_dir / "logs" / f"eval_{c}.csv.gz") for c in conditions}
    write_rows(run_dir / "eval_episodes.csv", episodes, list(episodes[0]))
    print(f"[训练与评估] 三个条件并行完成，墙钟 {wall:.0f} 秒；各条件进程内耗时 " + "，".join(f"{res['condition']} {res['seconds']:.0f}s" for res in results), flush=True)

    checks.add(g, "training_budget_and_seeds_as_registered", flags["budget_ok"] and len(training) == len(conditions) * 2 * reg["n_repeats"],
               f"每个条件、每个重复、每种学习方法的训练日志恰为 {n_train} 行，环境种子与登记相同，没有 truncated（共 {len(training)} 次训练）")
    checks.add(g, "model_input_sizes_as_registered", flags["shape_ok"], f"每次训练的 TS 维数、DQN 输入维数与 Q 网络参数量都与登记一致：{cfg['expected_model_sizes']}")
    heads = {}
    for t in training:
        heads.setdefault(t["repeat"], set()).add(t["true_context_head"])
    checks.add(g, "training_true_context_stream_shared", all(len(v) == 1 for v in heads.values()), "同一重复内，三个条件 × 两种学习方法的训练环境抽到的真实情境流（前 300 步）完全相同")
    checks.add(g, "replay_buffer_and_updates", flags["buffer_ok"] and flags["changed_ok"], "DQN 回放池保存全部转移，结束标志数等于完成的 episode 数、没有「超时」标记；训练后 DQN 参数改变；TS 更新次数等于训练步数")
    checks.add(g, "parameters_frozen_during_evaluation", flags["frozen_ok"], "评估用的 TS 后验与 DQN 参数从检查点重新加载（DQN 不带环境），校验值与训练结束时相同，评估前后也相同")
    sums_ok, n_rows, widths = True, 0, {}
    for c in conditions:
        logged = {}
        for r in eval_rows[c]:
            key = (r["method"], r["repeat"], r["episode"])
            logged[key] = logged.get(key, 0.0) + r["reward_raw"]
        n_rows += len(eval_rows[c])
        mine = {(e["method"], e["repeat"], e["episode"]): e["return_raw"] for e in episodes if e["condition"] == c}
        sums_ok &= logged.keys() == mine.keys() and all(abs(logged[k] - mine[k]) < 1e-9 for k in mine)
        widths[c] = sorted({len(r["policy_obs"]) for r in eval_rows[c]})
    checks.add(g, "episode_returns_equal_sum_of_saved_logs", sums_ok and len(episodes) == len(conditions) * len(methods) * reg["n_repeats"] * reg["n_eval_episodes"],
               f"从保存的评估逐步日志（{n_rows} 行）重新读入求和，与 {len(episodes)} 个 episode 的累计奖励一致")
    checks.add(g, "logged_policy_observation_width", widths == {c: [len(cfg["conditions"][c]["features"])] for c in conditions}, f"评估日志中每个条件的策略观测维数：{widths}（隐藏量不在其中；真实 H、D 只在 `diag_` 列）")
    index = {(e["condition"], e["method"], e["repeat"], e["episode"]): e for e in episodes}
    checks.add(g, "evaluation_seeds_paired", all(index[(c, m, p["repeat"], k)]["env_seed"] == s for c in conditions for m in methods for p in reg["repeats"] for k, s in enumerate(p["eval_env_seeds"])),
               "每个重复内，三个条件 × 四种方法使用同一批评估种子，与登记相同")
    fields = ("return_raw", "steps", "n_action_1", "n_action_2", "n_action_3", "true_contexts")
    base_same = all(tuple(index[(c, m, r, k)][f] for f in fields) == tuple(index[(conditions[0], m, r, k)][f] for f in fields)
                    for c in conditions for m in ("no_reminder", "random") for r in range(reg["n_repeats"]) for k in range(reg["n_eval_episodes"]))
    checks.add(g, "no_reminder_and_random_identical_across_conditions", base_same, "不提醒与随机策略在三个条件下的每个评估 episode 完全相同（它们不看观测）")
    prefix_ok, compared = True, 0
    for r in range(reg["n_repeats"]):
        for k in range(reg["n_eval_episodes"]):
            seqs = [index[(c, m, r, k)]["true_contexts"] for c in conditions for m in methods]
            n = min(map(len, seqs))
            compared += n
            prefix_ok &= all(s[:n] == seqs[0][:n] for s in seqs)
    checks.add(g, "true_contexts_identical_on_common_prefix", prefix_ok, f"逐个评估 episode 比较 12 个（条件 × 方法）组合在共同存活步数内的真实情境序列：共 {compared} 个决策点，全部相同")
    ends_ok = all(sum(1 for r in eval_rows[c] if r["terminated"]) == len(methods) * reg["n_repeats"] * reg["n_eval_episodes"] and not any(r["truncated"] for r in eval_rows[c]) for c in conditions)
    checks.add(g, "each_episode_ends_once_without_refill", ends_ok, "每个评估 episode 恰有一行 terminated（最后一行），没有 truncated；退出后没有继续 step，也没有重开补齐")
    return {"episodes": episodes, "training": training, "eval_rows": eval_rows, "wall_seconds": wall, "condition_seconds": {res["condition"]: res["seconds"] for res in results}}


def binned(values: np.ndarray, actions: np.ndarray, edges: "list[float]") -> "list[dict]":
    out = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        mask = (values >= lo) & (values < hi)
        out.append({"range": f"[{lo:.1f}, {min(hi, 1.0):.1f}{']' if hi > 1 else ')'}", "n": int(mask.sum()), "shares": [float(np.mean(actions[mask] == k)) for k in range(4)] if mask.any() else None})
    return out


def summarize(cfg: dict, reg: dict, data: dict) -> dict:
    from scipy import stats as scipy_stats

    conditions, methods, n, episodes = list(cfg["conditions"]), cfg["methods"], reg["n_repeats"], data["episodes"]
    keys = ("return_raw", "steps", "n_messages", "message_share_while_alive", "n_action_0", "n_action_1", "n_action_2", "n_action_3", "n_tailored", "n_tailored_correct", "n_tailored_wrong", "disengaged")
    by_repeat = []
    for c in conditions:
        for m in methods:
            for r in range(n):
                eps = [e for e in episodes if e["condition"] == c and e["method"] == m and e["repeat"] == r]
                by_repeat.append({"condition": c, "method": m, "repeat": r, "n_episodes": len(eps), **{k: float(np.mean([e[k] for e in eps])) for k in keys}})
    col = lambda c, m, k="return_raw": np.array([x[k] for x in by_repeat if x["condition"] == c and x["method"] == m])  # noqa: E731
    t95 = float(scipy_stats.t.ppf(0.975, n - 1)) if n > 1 else float("nan")
    t_bonf = float(scipy_stats.t.ppf(1 - 0.025 / 2, n - 1)) if n > 1 else float("nan")
    cells = {}
    for c in conditions:
        for m in methods:
            eps = [e for e in episodes if e["condition"] == c and e["method"] == m]
            tailored, correct, steps = sum(e["n_tailored"] for e in eps), sum(e["n_tailored_correct"] for e in eps), sum(e["steps"] for e in eps)
            exits = [e["steps"] for e in eps if e["disengaged"]]
            cells[f"{c}|{m}"] = {"mean": float(col(c, m).mean()), "sd": float(col(c, m).std(ddof=1)) if n > 1 else float("nan"), "min": float(col(c, m).min()), "max": float(col(c, m).max()),
                                 **{k: float(col(c, m, k).mean()) for k in keys[1:]}, "tailored_total": tailored, "tailored_correct_total": correct, "tailored_match_rate": correct / tailored if tailored else None,
                                 "action_share_of_decisions": [sum(e[f"n_action_{a}"] for e in eps) / steps for a in range(4)], "mean_exit_step_when_disengaged": float(np.mean(exits)) if exits else None}
    comparisons = []

    def add(name, role, a, b):
        stats95 = paired_stats(a, b, t95)
        item = {"name": name, "role": role, **stats95}
        if role == "DQN 主要":
            wide = paired_stats(a, b, t_bonf)
            item.update(bonferroni_ci_low=wide["ci95_low"], bonferroni_ci_high=wide["ci95_high"])
        comparisons.append(item)

    for a, b in cfg["comparisons"]["primary_dqn"]:
        add(f"dqn_greedy: {a} - {b}", "DQN 主要", col(a, "dqn_greedy"), col(b, "dqn_greedy"))
    for a, b in cfg["comparisons"]["secondary_ts"]:
        add(f"ts_greedy: {a} - {b}", "TS 次要", col(a, "ts_greedy"), col(b, "ts_greedy"))
    for c in cfg["comparisons"]["secondary_dqn_minus_ts"]:
        add(f"{c}: dqn_greedy - ts_greedy", "次要", col(c, "dqn_greedy"), col(c, "ts_greedy"))
    for a, b in cfg["comparisons"]["exploratory"]:
        for m in ("dqn_greedy", "ts_greedy"):
            add(f"{m}: {a} - {b}", "探索性", col(a, m), col(b, m))
    behaviour, bins = {}, cfg["bins"]
    for c in conditions:
        for m in ("ts_greedy", "dqn_greedy"):
            rows = [r for r in data["eval_rows"][c] if r["method"] == m]
            a, p = np.array([r["action"] for r in rows]), np.array([r["diag_P"] for r in rows])
            h, d = np.array([r["diag_true_H"] for r in rows]), np.array([r["diag_true_D"] for r in rows])
            conf, likely, half = np.abs(2 * p - 1), (p > 0.5).astype(int), p == 0.5
            kind = np.where(a == 0, 0, np.where(a == 1, 1, np.where(a - 2 == likely, 2, 3)))
            by_conf = [{"range": "P = 0.5（首步）", "n": int(half.sum()), "shares": [float(np.mean(a[half] == k)) for k in range(4)] if half.any() else None}]
            for lo, hi in zip(bins["confidence"][:-1], bins["confidence"][1:]):
                mask = (conf >= lo) & (conf < hi) & ~half
                by_conf.append({"range": f"[{lo:.1f}, {min(hi, 1.0):.1f}{']' if hi > 1 else ')'}", "n": int(mask.sum()), "shares": [float(np.mean(kind[mask] == k)) for k in range(4)] if mask.any() else None})
            behaviour[f"{c}|{m}"] = {"n_decisions": len(rows), "by_confidence": by_conf, "by_true_H": binned(h, a, bins["true_H"]), "by_true_D": binned(d, a, bins["true_D"]),
                                     "true_H_median": float(np.median(h)), "true_H_p95": float(np.percentile(h, 95)), "true_D_median": float(np.median(d)), "true_D_p95": float(np.percentile(d, 95))}
    train = {}
    for c in conditions:
        for learner in ("ts", "dqn"):
            runs = [t for t in data["training"] if t["condition"] == c and t["learner"] == learner]
            tail = [np.mean([ret for end, ret in t["episode_returns"] if end > 0.9 * reg["train_steps_per_learner_per_condition"]]) for t in runs]
            train[f"{c}|{learner}"] = {"env_steps": sorted({t["env_steps"] for t in runs}), "updates": sorted({t["updates"] for t in runs}), "seconds_mean": float(np.mean([t["seconds"] for t in runs])),
                                       "completed_episodes_mean": float(np.mean([t["completed_episodes"] for t in runs])), "training_return_last_10pct": float(np.mean(tail))}
    return {"by_repeat": by_repeat, "cells": cells, "comparisons": comparisons, "t_critical_95": t95, "t_critical_bonferroni_97.5": t_bonf, "behaviour": behaviour, "training": train}


def make_figures(run_dir: Path, cfg: dict, reg: dict, data: dict, summary: dict) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig_dir = run_dir / "figures"
    fig_dir.mkdir(exist_ok=True)
    conditions, methods = list(cfg["conditions"]), cfg["methods"]
    colors = {"no_reminder": "tab:gray", "random": "tab:olive", "ts_greedy": "tab:blue", "dqn_greedy": "tab:red", "ts": "tab:blue", "dqn": "tab:red"}
    labels = [f"{c}\n[{', '.join(cfg['conditions'][c]['features'])}]" for c in conditions]
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), gridspec_kw={"width_ratios": [3, 2]})
    for j, m in enumerate(methods):
        for i, c in enumerate(conditions):
            values = [x["return_raw"] for x in summary["by_repeat"] if x["condition"] == c and x["method"] == m]
            x0 = i + (j - 1.5) * 0.18
            axes[0].scatter([x0] * len(values), values, color=colors[m], alpha=0.6, s=14, label=m if i == 0 else None)
            axes[0].hlines(np.mean(values), x0 - 0.07, x0 + 0.07, color="k")
    axes[0].set_xticks(range(len(conditions)))
    axes[0].set_xticklabels(labels, fontsize=8)
    axes[0].set_ylabel(f"raw return per evaluation episode\n(dot = one training repeat, mean of {reg['n_eval_episodes']} episodes)")
    axes[0].legend(fontsize=8, ncol=4)
    for m in ("ts_greedy", "dqn_greedy"):
        for r in range(reg["n_repeats"]):
            axes[1].plot(range(len(conditions)), [next(x["return_raw"] for x in summary["by_repeat"] if x["condition"] == c and x["method"] == m and x["repeat"] == r) for c in conditions],
                         color=colors[m], alpha=0.45, lw=0.9, marker="o", ms=3, label=m if r == 0 else None)
    axes[1].set_xticks(range(len(conditions)))
    axes[1].set_xticklabels(conditions, fontsize=8)
    axes[1].set_title("same training repeat connected across conditions (paired)", fontsize=9)
    axes[1].legend(fontsize=8)
    for ax in axes:
        ax.grid(alpha=0.3)
    fig.suptitle("Frozen-policy evaluation; simulator dynamics identical, only the policy input differs", fontsize=10)
    fig.tight_layout()
    fig.savefig(fig_dir / "returns_by_condition.png", dpi=130)
    plt.close(fig)

    n_train, width = reg["train_steps_per_learner_per_condition"], max(1000, reg["train_steps_per_learner_per_condition"] // 50)
    fig, axes = plt.subplots(1, len(conditions), figsize=(4.3 * len(conditions), 3.8), sharey=True)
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

    names = ["no message", "generic", "tailored ctx 0", "tailored ctx 1"]
    shade = ["lightgray", "tab:green", "tab:orange", "tab:purple"]
    for key, title, fname in (("by_true_H", "true habituation H before the action (diagnostic only)", "actions_by_true_H.png"), ("by_true_D", "true disengagement risk D before the action (diagnostic only)", "actions_by_true_D.png")):
        fig, axes = plt.subplots(2, len(conditions), figsize=(4.3 * len(conditions), 6.5), sharey=True)
        for i, m in enumerate(("ts_greedy", "dqn_greedy")):
            for j, c in enumerate(conditions):
                bins = summary["behaviour"][f"{c}|{m}"][key]
                bottom = np.zeros(len(bins))
                for k in range(4):
                    vals = np.array([b["shares"][k] if b["shares"] else 0.0 for b in bins])
                    axes[i, j].bar(range(len(bins)), vals, bottom=bottom, color=shade[k], label=names[k] if (i, j) == (0, 0) else None)
                    bottom += vals
                for x, b in enumerate(bins):
                    axes[i, j].text(x, 1.01, f"n={b['n']}", ha="center", fontsize=6)
                axes[i, j].set_xticks(range(len(bins)))
                axes[i, j].set_xticklabels([b["range"] for b in bins], fontsize=7)
                axes[i, j].set_title(f"{m} | {c}", fontsize=9)
                axes[i, j].set_ylim(0, 1.1)
        axes[0, 0].legend(fontsize=7)
        axes[1, 1].set_xlabel(title)
        axes[0, 0].set_ylabel("share of decisions")
        axes[1, 0].set_ylabel("share of decisions")
        fig.tight_layout()
        fig.savefig(fig_dir / fname, dpi=120)
        plt.close(fig)

    ex = cfg["example_trajectories"]
    fig, axes = plt.subplots(4, len(conditions), figsize=(4.3 * len(conditions), 8.5), sharex=True)
    for j, c in enumerate(conditions):
        for m in ("ts_greedy", "dqn_greedy"):
            rows = [r for r in data["eval_rows"][c] if r["method"] == m and r["repeat"] == ex["repeat"] and r["episode"] == ex["episode"]]
            steps = [r["step"] for r in rows]
            axes[0, j].step(steps, [r["action"] for r in rows], where="post", color=colors[m], label=m, alpha=0.8)
            axes[1, j].plot(steps, [r["diag_true_H"] for r in rows], color=colors[m])
            axes[2, j].plot(steps, [r["diag_true_D"] for r in rows], color=colors[m])
            axes[3, j].plot(steps, [r["cumulative_reward_raw"] for r in rows], color=colors[m])
        ref = [r for r in data["eval_rows"][c] if r["method"] == "no_reminder" and r["repeat"] == ex["repeat"] and r["episode"] == ex["episode"]]
        axes[0, j].scatter([r["step"] for r in ref], [r["diag_true_C"] + 2 for r in ref], marker="_", color="k", s=25, label="true context + 2 (diagnostic)")
        axes[0, j].plot([r["step"] for r in ref], [2 + r["diag_P"] for r in ref], color="gray", lw=0.6, label="2 + P (observed)")
        axes[0, j].set_title(c, fontsize=9)
        axes[3, j].set_xlabel("step")
    for ax, name in zip(axes[:, 0], ("action", "true H (diagnostic)", "true D (diagnostic)", "cumulative raw reward")):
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
    s2 = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", str(PART2 / "tests_s2"), str(PART2 / "tests_s3a")], cwd=PROJECT_ROOT, capture_output=True, text=True, check=False)
    last = lambda p: ([x for x in p.stdout.strip().splitlines() if "passed" in x or "failed" in x or "error" in x] or [p.stderr.strip()[-200:]])[-1]  # noqa: E731
    checks.add(g, "s1_s2_s3a_tests_pass", s1.returncode == 0 and s2.returncode == 0, f"S1 的测试（S1 的环境）：{last(s1)}；S2 与 S3A 的测试（S2 的环境）：{last(s2)}")
    result_path = run_dir / "protection_check.json"
    proc = subprocess.run(["/usr/bin/python3", str(PART2 / "scripts" / "s3b_protect.py"), "verify", str(BASELINE), str(result_path)], cwd=PROJECT_ROOT, capture_output=True, text=True, check=False)
    result = read_json(result_path) if result_path.is_file() else {"ok": False}
    checks.add(g, "protected_files_unchanged", proc.returncode == 0 and result["ok"],
               f"与本轮开始时的基线（{result.get('n_baseline_files')} 个文件：Part 1、硬件、S1、S2、S3A 的代码、配置、模型和结果）比较：缺失 {result.get('missing')}，被改动 {result.get('changed_not_allowed')}，"
               f"S3B 之外的新文件 {result.get('new_outside_s3b')}；允许追加的说明文件有变化的：{result.get('changed_allowed')}；Git 暂存区不变 = {result.get('git_index_same')}；"
               f"上游仍为固定提交且无改动 = {result.get('upstream_same')}；四个虚拟环境的依赖清单不变 = {result.get('venvs_same')}")


def shares_text(b: dict) -> str:
    return "—（0）" if not b["n"] else " / ".join(f"{100 * s:.0f}%" for s in b["shares"]) + f"（{b['n']}）"


def trajectory_text(rows: "list[dict]") -> str:
    digit = lambda v: str(min(9, int(v * 10)))  # noqa: E731
    return (f"真实情境 `{''.join(str(r['diag_true_C']) for r in rows)}`<br>P×10 取整 `{''.join(digit(r['diag_P']) for r in rows)}`<br>动作 `{''.join(str(r['action']) for r in rows)}`<br>"
            f"真实 H×10 取整 `{''.join(digit(r['diag_true_H']) for r in rows)}`<br>{len(rows)} 步，H → {rows[-1]['diag_next_true_H']:.2f}，D → {rows[-1]['diag_next_true_D']:.2f}，累计 {rows[-1]['cumulative_reward_raw']:.1f}，{rows[-1]['termination_reasons']}")


def results_tables(cfg: dict, reg: dict, data: dict, summary: dict) -> "list[str]":
    conditions, methods, cells, beh, ex = list(cfg["conditions"]), cfg["methods"], summary["cells"], summary["behaviour"], cfg["example_trajectories"]
    n, ne = reg["n_repeats"], reg["n_eval_episodes"]
    return [
        f"### 每轮原始累计模拟步数（{n} 个重复的均值 ± 重复间标准差；每个重复先对 {ne} 个 episode 求平均）", "",
        md_table(["方法", *[f"{c}（{'、'.join(cfg['conditions'][c]['features'])}）" for c in conditions]], [[METHOD_TEXT[m], *[f"{cells[f'{c}|{m}']['mean']:.1f} ± {cells[f'{c}|{m}']['sd']:.1f}" for c in conditions]] for m in methods]), "",
        "各重复的数值（同一列是同一个训练重复：相同的训练环境种子、算法种子和评估种子）：", "",
        md_table(["条件", "方法", *[f"r{r}" for r in range(n)]], [[c, METHOD_TEXT[m], *[f"{x['return_raw']:.0f}" for x in summary["by_repeat"] if x["condition"] == c and x["method"] == m]] for c in conditions for m in ("ts_greedy", "dqn_greedy")]), "",
        f"### 配对差（同一重复内相减；95% 区间 = 均值 ± t(0.975, {n - 1}) × 标准差 / √{n}，t = {summary['t_critical_95']:.3f}；Bonferroni 区间用 t(0.9875, {n - 1}) = {summary['t_critical_bonferroni_97.5']:.3f}，只对两个 DQN 主要比较给出）", "",
        md_table(["比较", "性质", "差的均值", "差的标准差", "未校正 95% 区间", "Bonferroni 97.5% 区间", f"前者更高的重复数（共 {n}）", "最小 / 最大差"],
                 [[("**" + x["name"] + "**") if x["role"] == "DQN 主要" else x["name"], x["role"], f"{x['mean']:.1f}", f"{x['sd']:.1f}", f"[{x['ci95_low']:.1f}, {x['ci95_high']:.1f}]",
                   f"[{x['bonferroni_ci_low']:.1f}, {x['bonferroni_ci_high']:.1f}]" if "bonferroni_ci_low" in x else "—", x["n_positive"], f"{x['min']:.1f} / {x['max']:.1f}"] for x in summary["comparisons"]]), "",
        "### 提醒、定制与退出（每轮平均；匹配率的分母是实际发出的定制消息数，不提醒不计入）", "",
        md_table(["条件", "方法", "存活步数", "提前退出率", "退出时的平均步数", "每轮提醒数", "存活期间提醒比例", "每轮：不发 / 通用 / 情境0定制 / 情境1定制", "占全部决策的比例（同序）", "定制匹配率（正确数 / 定制数）", "每轮定制错误数"],
                 [[c, METHOD_TEXT[m], f"{v['steps']:.1f}", pct(v["disengaged"]), "—" if v["mean_exit_step_when_disengaged"] is None else f"{v['mean_exit_step_when_disengaged']:.1f}", f"{v['n_messages']:.1f}",
                   pct(v["message_share_while_alive"]), f"{v['n_action_0']:.1f} / {v['n_action_1']:.1f} / {v['n_action_2']:.1f} / {v['n_action_3']:.1f}", " / ".join(f"{100 * s:.0f}%" for s in v["action_share_of_decisions"]),
                   f"{pct(v['tailored_match_rate'])}（{v['tailored_correct_total']} / {v['tailored_total']}）", f"{v['n_tailored_wrong']:.2f}"] for c in conditions for m in methods for v in [cells[f"{c}|{m}"]]]), "",
        "「存活期间提醒比例」= 提醒数 ÷ 存活步数。提前退出会让每轮提醒总数变少，这不是「节省打扰」；两列要分开看。", "",
        "### 事后行为分析（分箱在运行前固定；真实 H、D 只来自诊断通路，策略在隐藏条件下看不到）", "",
        "按真实 H 分段的动作分布——每格为 不发 / 通用 / 情境0定制 / 情境1定制（括号内为决策点数）：", "",
        md_table(["条件", "方法", *[b["range"] for b in beh[f"{conditions[0]}|ts_greedy"]["by_true_H"]], "真实 H 中位数 / 95 分位"],
                 [[c, METHOD_TEXT[m], *[shares_text(b) for b in beh[f"{c}|{m}"]["by_true_H"]], f"{beh[f'{c}|{m}']['true_H_median']:.2f} / {beh[f'{c}|{m}']['true_H_p95']:.2f}"] for c in conditions for m in ("ts_greedy", "dqn_greedy")]), "",
        "按真实 D 分段的动作分布（同上）：", "",
        md_table(["条件", "方法", *[b["range"] for b in beh[f"{conditions[0]}|ts_greedy"]["by_true_D"]], "真实 D 中位数 / 95 分位"],
                 [[c, METHOD_TEXT[m], *[shares_text(b) for b in beh[f"{c}|{m}"]["by_true_D"]], f"{beh[f'{c}|{m}']['true_D_median']:.2f} / {beh[f'{c}|{m}']['true_D_p95']:.2f}"] for c in conditions for m in ("ts_greedy", "dqn_greedy")]), "",
        "按 P 的把握程度 |2P − 1| 分段——每格为 不发 / 通用 / 定制给 P 上更可能的情境 / 定制给更不可能的情境；`P = 0.5` 一列是原始动作 0/1/2/3 的比例：", "",
        md_table(["条件", "方法", *[b["range"] for b in beh[f"{conditions[0]}|ts_greedy"]["by_confidence"]]], [[c, METHOD_TEXT[m], *[shares_text(b) for b in beh[f"{c}|{m}"]["by_confidence"]]] for c in conditions for m in ("ts_greedy", "dqn_greedy")]), "",
        f"### 示例轨迹（运行前固定：重复 {ex['repeat']} 的第 {ex['episode']} 个评估 episode；各格同一个环境种子）", "",
        md_table(["条件", "方法", "轨迹"], [[c, METHOD_TEXT[m], trajectory_text([r for r in data["eval_rows"][c] if r["method"] == m and r["repeat"] == ex["repeat"] and r["episode"] == ex["episode"]])]
                                       for c in conditions for m in ("ts_greedy", "dqn_greedy")]), "",
        "### 训练", "",
        md_table(["条件", "学习方法", "环境交互数", "更新次数", "平均耗时（秒）", "完成的训练 episode 数", "训练最后 10% 的平均回报（含探索）"],
                 [[c, learner, t["env_steps"], t["updates"], f"{t['seconds_mean']:.1f}", f"{t['completed_episodes_mean']:.0f}", f"{t['training_return_last_10pct']:.1f}"]
                  for c in conditions for learner in ("ts", "dqn") for t in [summary["training"][f"{c}|{learner}"]]]),
    ]


def write_final(run_dir: Path, cfg: dict, reg: dict, data: dict, summary: dict, checks: Checks, ctx: dict) -> None:
    head = [f"运行目录：`{rel(run_dir)}`（{ctx['started']}）。规格：`part2_stepcount/docs/S3B_SPEC.md`；配置：`part2_stepcount/configs/s3b.json`。", "", f"**检查：{checks.count()} 项通过。**", ""]
    tables = results_tables(cfg, reg, data, summary)
    if reg["mode"] != "formal":
        stage_file(run_dir / "STAGE3_DEV.md", "S3B 阶段 3：小型开发运行与预算确认（不是结论）",
                   f"每个条件 1 个重复、每种学习方法 {reg['train_steps_per_learner_per_condition']:,} 步、{reg['n_eval_episodes']} 个评估 episode，用开发种子把整条流程走一遍。",
                   "在动用正式种子之前，确认三个条件的训练、冻结评估、日志和全部检查都能跑通，并估计正式预算的耗时。",
                   "与正式运行同一份代码，只换预算和种子；不根据这里的数值调任何参数。", "`scripts/s3b_run.py` 的 `run_matrix`；`src/s3b_stepcount/training.py`。",
                   [*head, f"- 墙钟耗时：训练与评估 {data['wall_seconds']:.0f} 秒（三个条件并行）。按步数线性外推，正式矩阵约需 "
                    f"{data['wall_seconds'] * cfg['formal']['train_steps'] * cfg['formal']['n_repeats'] / (reg['train_steps_per_learner_per_condition'] * reg['n_repeats']) / 60:.0f} 分钟，可行；**正式预算不作调整**。",
                    "- 下面的数值只有 1 个重复、5 个 episode，只用来确认流程，不作任何比较结论。", "", *tables], checks, "", ["开发运行不提供统计结论。"])
        return
    stage_file(run_dir / "STAGE4_TRAINING.md", "S3B 阶段 4：正式训练与冻结评估",
               f"三个条件各自从头训练 TS 与 DQN（每次 {reg['train_steps_per_learner_per_condition']:,} 步 × {reg['n_repeats']} 个重复），保存检查点；再从检查点加载、冻结参数，在 {reg['n_eval_episodes']} 个新的评估 episode 上评估四种方法。",
               "输入不同，策略要学的东西不同，必须各自训练；不能把完整输入的模型删掉几维直接拿来用。",
               "三个条件在三个独立进程中并行；同一重复内各条件、各方法共用训练环境种子、算法种子和评估种子；种子、预算、超参数在训练前写入 `registration.json`。",
               "`src/s3b_stepcount/training.py` 的 `run_condition`、`train_ts_view`；`scripts/s3b_run.py` 的 `run_matrix`；DQN 调用 S2 的 `train_dqn`。",
               [*head, f"- 墙钟耗时 {data['wall_seconds']:.0f} 秒；各条件进程内耗时：{ {k: round(v) for k, v in data['condition_seconds'].items()} }。",
                "- 检查点 `checkpoints/<条件>/`；训练日志 `logs/train_<条件>_<方法>_r<重复>.csv.gz`；评估日志 `logs/eval_<条件>.csv.gz`（`policy_obs` 是策略实际收到的向量，`diag_` 列是诊断真值）。",
                "- 正式矩阵只运行了这一次。"], checks, "4", ["训练期日志中的回报含探索，不是评估成绩。"])
    primary = [x for x in summary["comparisons"] if x["role"] == "DQN 主要"]
    lines = ["# Part 2 · S3B 报告：逐步隐藏内部状态 H、D 的观测消融实验", "", *head,
             "这是现有策略在信息受限时的表现实验：不是新算法验证，不是真人干预效果验证。奖励是模拟步数；P 是上游生成的模拟情境概率，不是 WESAD 压力分数。",
             "S2、S3A 的结果在设计 S3B 之前已被查看；「预定比较」只表示它们写于 S3B 的训练和评估之前。", "",
             "## 1. 隐藏了什么，保留了什么", "",
             md_table(["条件", "策略输入", "DQN Q 网络参数量", "TS 每动作参数个数"], [[c, "[" + ", ".join(cfg["conditions"][c]["features"]) + "]", ctx["shapes"][c]["dqn_q_net_parameters"], ctx["shapes"][c]["ts_weights_per_action"]] for c in cfg["conditions"]]), "",
             "保留不变：情境概率 P（sigma = 0.4，误判率约 10%）、公开时钟 τ、四个动作、奖励与终止反馈、51 步、模拟器内部的 H、D 更新、TS 与 DQN 的超参数和预算。",
             "门槛检查（`STAGE2_GATE.md`）确认：三个条件的真实动力学逐步相同；被隐藏的量没有以任何形式进入策略；`B0_P_H_D` 回放 S3A 的检查点与 S3A 记录完全一致。", "",
             "## 2. DQN 的预定主要比较", "",
             *[f"- **{x['name']}**：{x['mean']:+.1f} 步；未校正 95% 区间 [{x['ci95_low']:.1f}, {x['ci95_high']:.1f}]；Bonferroni 97.5% 区间 [{x['bonferroni_ci_low']:.1f}, {x['bonferroni_ci_high']:.1f}]；"
               f"{x['n_positive']}/{reg['n_repeats']} 个重复中前者更高（最小差 {x['min']:.1f}，最大差 {x['max']:.1f}）。" for x in primary], "",
             "`B2_P − B1_P_H` 是「D 已经看不到时再拿走 H 和 P·H」的效果，不是「H 单独的作用」；本设计不能分解 H、D 各自的独立作用与交互。",
             f"统计单位是 {reg['n_repeats']} 个独立训练重复。区间只描述这个模拟器、这套设置、这些重复里的差异。", "",
             "## 3. 全部结果", "", *tables, "",
             "图：`figures/returns_by_condition.png`、`figures/actions_by_true_H.png`、`figures/actions_by_true_D.png`、`figures/example_episode.png`、`figures/training_curves.png`。", "",
             "## 4. 检查结果", "", checks.table(), "",
             "## 5. 结论边界", "",
             "- **信息不足与学习能力不足分不开**：隐藏后变差，可能是缺的读数确实必需，也可能是这两种无记忆策略（即时线性模型、只看当前输入的前馈网络）、这套超参数和预算没能利用剩下的信息（时钟 τ、奖励与终止反馈）。本轮没有带记忆的方法或最优策略作对照。",
             "- 输入维数不同使模型大小不同；不是某个状态变量普遍信息价值的证明。没有「只隐藏 H、保留 D」的条件。",
             "- 奖励是模拟步数；情境是抽象二值变量；观测噪声独立同分布且校准良好；只有确定性动力学、一套未搜索的超参数、一个预算、10 个重复。不能用于真实减压效果的结论。", "",
             "## 6. 复现", "", "```bash",
             "part2_stepcount/s2_env/.venv/bin/python part2_stepcount/scripts/s3b_run.py gate      # 阶段 1–2",
             "part2_stepcount/s2_env/.venv/bin/python part2_stepcount/scripts/s3b_run.py dev       # 阶段 1–3",
             "part2_stepcount/s2_env/.venv/bin/python part2_stepcount/scripts/s3b_run.py formal    # 阶段 1、2、4、5",
             "part2_stepcount/s2_env/.venv/bin/python -m pytest -q part2_stepcount/tests_s3b", "```", "",
             f"本次运行总耗时 {ctx['elapsed_s']:.0f} 秒（{ctx['machine']}；三个条件并行）。登记 `registration.json`；逐 episode 汇总 `eval_episodes.csv`；逐重复汇总 `summary_by_repeat.csv`；全部统计 `summary.json`。",
             "解读与是否继续的决定另见 `INTERPRETATION.md`、`DECISION.md`（看到结果之后写）。"]
    (run_dir / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("mode", choices=["gate", "dev", "formal"])
    args = parser.parse_args()
    cfg = read_json(CONFIG_PATH)
    started, t0 = datetime.now().astimezone(), time.perf_counter()
    run_dir = PART2 / "outputs" / "s3b" / f"{started:%Y%m%dT%H%M%S}_{args.mode}"
    if run_dir.exists():
        print(f"运行目录已存在，拒绝覆盖：{run_dir}", file=sys.stderr)
        return 2
    run_dir.mkdir(parents=True, exist_ok=False)
    import gymnasium
    import scipy
    import stable_baselines3
    import torch

    versions = {"python": platform.python_version(), "gymnasium": gymnasium.__version__, "numpy": np.__version__, "scipy": scipy.__version__, "torch": torch.__version__, "stable-baselines3": stable_baselines3.__version__}
    ctx = {"started": started.isoformat(timespec="seconds"), "versions": versions, "machine": f"{platform.system()} {platform.machine()}，CPU"}
    shutil.copy2(CONFIG_PATH, run_dir / "s3b_config_snapshot.json")
    shutil.copy2(PART2 / "docs" / "S3B_SPEC.md", run_dir / "S3B_SPEC_snapshot.md")
    (run_dir / "pip_freeze.txt").write_text(subprocess.run([sys.executable, "-m", "pip", "freeze"], capture_output=True, text=True, check=False).stdout, encoding="utf-8")
    info = {"stage": "Part 2 S3B", "mode": args.mode, "status": "running", "command": [Path(sys.executable).name, *sys.argv], "started_at": ctx["started"], "versions": versions,
            "source_sha256": {n: sha256_of_file(PART2 / n) for n in SOURCES + REUSED if (PART2 / n).is_file()}, "protection_baseline": rel(BASELINE)}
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
                       note="本文件在任何训练和评估开始之前写入；S2、S3A 的结果此前已被查看")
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
    (run_dir / "CHECKS.md").write_text(f"# S3B 检查结果（{args.mode}）\n\n{checks.count()} 项通过。\n\n" + checks.table() + "\n", encoding="utf-8")
    ok = error is None and checks.ok()
    info.update({"status": "passed" if ok else "failed", "finished_at": datetime.now().astimezone().isoformat(timespec="seconds"), "elapsed_s": time.perf_counter() - t0, "traceback": error,
                 "checks_passed": checks.count(), "failed_checks": [c for c in checks.items if not c["passed"]], "cells": summary["cells"] if summary else None,
                 "comparisons": summary["comparisons"] if summary else None, "shapes": ctx.get("shapes")})
    write_json(run_dir / "run_info.json", info)
    print(f"[检查] {info['checks_passed']} 项通过" + ("" if ok else "；有未通过项或流程中断"))
    print(f"[输出] {rel(run_dir)}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
