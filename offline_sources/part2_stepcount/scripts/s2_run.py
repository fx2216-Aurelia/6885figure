"""Part 2 · S2：训练接口兼容检查 + 不提醒 / 随机 / Contextual TS / DQN 的基线比较（part2_stepcount/docs/S2_SPEC.md）。

用法（在项目根目录，用 S2 的独立环境）：
    part2_stepcount/s2_env/.venv/bin/python part2_stepcount/scripts/s2_run.py preflight   # 只做训练前的兼容与正确性检查
    part2_stepcount/s2_env/.venv/bin/python part2_stepcount/scripts/s2_run.py dev         # 小型开发运行（检查实现与速度，不调参）
    part2_stepcount/s2_env/.venv/bin/python part2_stepcount/scripts/s2_run.py formal      # 正式矩阵：10 个重复 × 100,000 步 × 30 个评估 episode

这是算法比较基线：不是新算法，不是减压效果或真人干预验证。上游源码、S1 与 Part 1 都不修改。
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
from datetime import datetime
from pathlib import Path

PART2 = Path(__file__).resolve().parents[1]
PROJECT_ROOT = PART2.parent
sys.path.insert(0, str(PART2 / "src"))
os.environ.setdefault("MPLCONFIGDIR", str(PART2 / ".cache" / "matplotlib"))

import numpy as np  # noqa: E402

from s1_stepcount.upstream import import_env_class, sha256_of_file, verify_upstream  # noqa: E402 - 只读复用 S1 的上游核对
from s2_stepcount.adapter import StepCountAdapter  # noqa: E402
from s2_stepcount.policies import DQNGreedyPolicy, LinearThompsonSampling, NoReminderPolicy, RandomPolicy, dqn_fingerprint  # noqa: E402
from s2_stepcount.runner import build_dqn, evaluate, paired_stats, seed_list, train_dqn, train_ts  # noqa: E402
from s2_stepcount.views import FEATURE_NAMES, LOG_FIELDS, features, make_env  # noqa: E402

CONFIG_PATH = PART2 / "configs" / "s2.json"
BASELINE = PART2 / "outputs" / "s2" / "_protection" / "baseline_20261203T1450.json"
SOURCES = ["src/s2_stepcount/adapter.py", "src/s2_stepcount/views.py", "src/s2_stepcount/policies.py", "src/s2_stepcount/runner.py", "scripts/s2_run.py", "scripts/s2_protect.py",
           "configs/s2.json", "docs/S2_SPEC.md", "requirements_s2.txt", "requirements_s2.lock.txt", "tests_s2/test_s2.py"]
METHOD_TEXT = {"no_reminder": "不提醒", "random": "随机", "ts_greedy": "TS 训练后的贪心策略", "dqn_greedy": "DQN 贪心策略"}
ACTION_TEXT = ["0 不发", "1 通用", "2 情境0定制", "3 情境1定制"]


def rel(path) -> str:
    return str(Path(path).relative_to(PROJECT_ROOT))


def write_json(path: Path, payload) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o)) + "\n", encoding="utf-8")


def md_table(headers, rows) -> str:
    return "\n".join(["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)] + ["| " + " | ".join(str(c) for c in r) + " |" for r in rows])


def write_rows(path: Path, rows: "list[dict]", fields) -> None:
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "wt", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(fields), extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def read_rows(path: Path) -> "list[dict]":
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rt", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


class Checks:
    def __init__(self):
        self.items = []

    def add(self, group: str, name: str, passed: bool, detail: str) -> None:
        self.items.append({"group": group, "name": name, "passed": bool(passed), "detail": detail})

    @property
    def ok(self) -> bool:
        return all(c["passed"] for c in self.items)

    def table(self) -> str:
        return md_table(["组", "检查", "结果", "说明"], [[c["group"], c["name"], "通过" if c["passed"] else "**未通过**", c["detail"]] for c in self.items])


def raises(kind, call) -> bool:
    try:
        call()
    except kind:
        return True
    except Exception:  # noqa: BLE001
        return False
    return False


# ---------- 训练前的检查 ----------


def preflight(cfg: dict, cls, checks: Checks) -> None:
    kwargs, s1 = cfg["env"]["kwargs"], PART2 / cfg["s1_reference_run"] / "logs"
    s1_cfg = json.loads((PART2 / "configs" / "s1.json").read_text(encoding="utf-8"))
    checks.add("0 环境", "same_env_config_as_s1_primary", kwargs == s1_cfg["env_configs"]["paper_appendix_c_deterministic"]["kwargs"] and kwargs["n_version"] == 0,
               "S2 的环境参数与 S1 主配置（确定性动力学）逐项相同")

    # 1 与 S1 正式日志逐步对照
    g = "1 兼容层与 S1 一致"
    rows = read_rows(s1 / "steps_paper_appendix_c_deterministic.csv") + read_rows(s1 / "time_limit_check.csv")
    by_traj: "dict[str, list[dict]]" = {}
    for r in rows:
        by_traj.setdefault(r["trajectory"], []).append(r)
    n_steps, mismatches = 0, []
    cause_map = {"": [], "disengagement": ["disengagement"], "time_limit": ["finite_horizon"], "disengagement+time_limit": ["disengagement", "finite_horizon"]}
    for name, traj in by_traj.items():
        env = StepCountAdapter(cls, kwargs, seed=12345)
        obs, _ = env.reset(seed=int(traj[0]["seed"]))
        for i, r in enumerate(traj):
            before = np.array([float(r["obs_before_C"]), float(r["obs_before_H"]), float(r["obs_before_D"])], dtype=np.float32)
            same = np.array_equal(obs[:3], before) and obs[3] == np.float32((51 - i) / 51)
            obs, reward, terminated, truncated, info = env.step(int(r["action"]))
            after = np.array([float(r["obs_after_C"]), float(r["obs_after_H"]), float(r["obs_after_D"])], dtype=np.float32)
            same &= np.array_equal(obs[:3], after) and reward == float(r["reward"]) and terminated == (r["terminated"] == "True") and truncated is False \
                and info["termination_reasons"] == cause_map[r["termination_cause"]] and int(r["step"]) == i
            n_steps += 1
            if not same:
                mismatches.append((name, i))
        if not terminated:
            env.step(0)  # S1 的轨迹只走了 12 步就停，适配器此时应仍可继续
    checks.add(g, "matches_s1_official_logs_step_by_step", not mismatches,
               f"用 S1 的种子和动作序列（{'、'.join(n.split('_')[0] for n in by_traj)}）通过适配器运行，与 S1 正式日志逐步比较 {n_steps} 步：C、H、D（按 float32）、奖励（逐位）、步序号、结束标志与原因全部相同。不同的：{mismatches}")
    f_len = len(by_traj["F_never_send_until_done"])
    checks.add(g, "finite_horizon_is_51_steps_with_zero_last_reward", f_len == 51 and float(by_traj["F_never_send_until_done"][-1]["reward"]) == 0.0, f"序列 F 仍是 {f_len} 步，最后一步奖励为 0（上游行为保留）")

    # 2 种子与连续 episode
    g = "2 reset 与种子"

    def contexts(env, seed, n=12):
        obs, _ = env.reset(seed=seed)
        out = []
        for _ in range(n):
            obs, *_ = env.step(0)
            out.append(int(obs[0]))
        return out

    env = StepCountAdapter(cls, kwargs, seed=5)
    a, b = contexts(env, 77), contexts(env, 77)
    c = contexts(StepCountAdapter(cls, kwargs, seed=5), 78)
    checks.add(g, "explicit_seed_reproduces_trajectory", a == b and a != c, f"`reset(seed=77)` 两次得到相同的情境序列 {a}；种子 78 不同 {c}")
    env = StepCountAdapter(cls, kwargs, seed=0)
    first = contexts(env, None)
    second = contexts(env, None)
    s1_second = read_rows(s1 / "second_episode_check.csv")
    want0 = [int(r["diag_after_c_true"]) for r in s1_second if r["episode"] == "0"]
    want1 = [int(r["diag_after_c_true"]) for r in s1_second if r["episode"] == "1"]
    checks.add(g, "unseeded_reset_continues_stream", first != second and first == want0 and second == want1 and env.episode_in_stream == 1,
               f"不给种子连续两轮：第一轮 {first}，第二轮 {second}，互不相同；并与 S1 记录的「同一上游环境连续两轮」完全一致（随机流继续，没有被重新固定）")
    env = StepCountAdapter(cls, kwargs, seed=0)
    env.reset(seed=3)
    x = contexts(env, None, 5)
    env.reset(seed=3)
    y = contexts(env, None, 5)
    checks.add(g, "reseeding_restarts_the_same_stream", x == y, "重新给同一个种子后，后续不给种子的一轮也重现")

    # 3 错误处理
    g = "3 非法动作与结束后 step"
    env = StepCountAdapter(cls, kwargs, seed=1)
    not_reset = raises(RuntimeError, lambda: env.step(0))
    env.reset(seed=1)
    bad = {repr(v): raises(ValueError, lambda v=v: env.step(v)) for v in (4, -1, 1.0, "1", None, True, np.float32(2.0), [1])}
    ok_np = not raises(Exception, lambda: env.step(np.int64(1))) and not raises(Exception, lambda: env.step(np.array(0)))
    steps = 2
    terminated = False
    while not terminated:
        _o, _r, terminated, _t, info = env.step(0)
        steps += 1
    after_end = raises(RuntimeError, lambda: env.step(0))
    checks.add(g, "errors_raised", not_reset and all(bad.values()) and ok_np and after_end and steps == 51,
               f"未 reset 就 step 报 RuntimeError = {not_reset}；非法动作报 ValueError：{bad}；numpy 整数可用 = {ok_np}；走满 {steps} 步结束后再 step 报 RuntimeError = {after_end}")

    # 4 公开时钟与结束语义
    g = "4 公开时钟与结束语义"
    env = make_env(cls, kwargs, 11, cfg["reward_scale"], "check", "x", 0)
    obs, _ = env.reset(seed=11)
    taus, flags, scaled_ok, feat_ok = [float(obs[3])], [], True, obs.dtype == np.float32 and obs.shape == (5,)
    terminated = False
    while not terminated:
        obs, reward, terminated, truncated, info = env.step(0)
        taus.append(float(obs[3]))
        flags.append((terminated, truncated))
        scaled_ok &= reward == info["reward_raw"] / cfg["reward_scale"]
        feat_ok &= bool(obs[4] == obs[0] * obs[1]) and env.observation_space.contains(obs)
    expected_tau = [float(np.float32((51 - k) / 51)) for k in range(52)]
    checks.add(g, "public_clock_values", taus == expected_tau, f"τ 从 {taus[0]:.4f} 起每步减 1/51，最后一步之前为 {taus[50]:.4f}，结束后为 {taus[51]:.1f}；只由已执行步数决定")
    checks.add(g, "finite_horizon_is_terminated_not_truncated", flags == [(False, False)] * 50 + [(True, False)] and info["termination_reasons"] == ["finite_horizon"],
               "不退出的一轮：前 50 步 (False, False)，第 51 步 terminated=True、truncated=False，原因 finite_horizon")
    env = make_env(cls, kwargs, 11, cfg["reward_scale"], "check", "x", 0)
    obs, _ = env.reset(seed=11)
    terminated, n = False, 0
    while not terminated:
        obs, reward, terminated, truncated, info = env.step(3 if obs[0] == 0 else 2)  # 故意每次都定制错误
        n += 1
    checks.add(g, "disengagement_is_terminated_with_reason", n == 3 and truncated is False and info["termination_reasons"] == ["disengagement"] and reward == 0.0 and float(obs[2]) == 1.0,
               f"连续定制错误：第 {n} 步退出风险到 1.0，terminated=True、truncated=False，原因 disengagement，当步奖励 0")
    checks.add(g, "features_and_reward_scaling", scaled_ok and feat_ok, "共同特征是 5 维 float32、在观测空间内、第 5 维等于 C·H；学习用奖励恰为原始奖励 ÷ 100（原始值在 info 中保留）")

    # 5 接口检查
    g = "5 Gymnasium 与 SB3 接口检查"
    from gymnasium.utils.env_checker import check_env as gym_check
    from stable_baselines3.common.env_checker import check_env as sb3_check

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        gym_ok = not raises(Exception, lambda: gym_check(StepCountAdapter(cls, kwargs, 7), skip_render_check=True))
        sb3_ok = not raises(Exception, lambda: sb3_check(make_env(cls, kwargs, 7, cfg["reward_scale"], "check", "x", 0)))
    notes = sorted({str(w.message).replace("\x1b[33m", "").replace("\x1b[0m", "")[:120] for w in caught})
    checks.add(g, "gymnasium_check_env", gym_ok, f"`gymnasium.utils.env_checker.check_env`（适配器）通过 = {gym_ok}")
    checks.add(g, "sb3_check_env", sb3_ok, f"`stable_baselines3.common.env_checker.check_env`（完整包装）通过 = {sb3_ok}；检查器给出的警告：{notes or '无'}")

    # 6 TS 手算
    g = "6 TS 更新"
    ts = LinearThompsonSampling(1, lam=1.0, sigma=0.5, seed=0, n_actions=2)
    ts.update(np.array([0.0]), 0, 2.0)   # z = [1, 0]
    ts.update(np.array([1.0]), 0, 3.0)   # z = [1, 1]
    hand_ok = np.array_equal(ts.A[0], [[3.0, 1.0], [1.0, 2.0]]) and np.array_equal(ts.b[0], [5.0, 3.0]) and np.allclose(ts.posterior_mean(0), [1.4, 0.8], atol=1e-12) \
        and np.allclose(ts.posterior_cov(0), 0.25 * np.array([[0.4, -0.2], [-0.2, 0.6]]), atol=1e-12)
    untouched = np.array_equal(ts.A[1], np.eye(2)) and np.array_equal(ts.b[1], [0.0, 0.0]) and np.array_equal(ts.posterior_mean(1), [0.0, 0.0])
    mean, chol = ts._cache[0]
    transform = ts.sigma * np.linalg.inv(chol.T)
    checks.add(g, "matches_hand_computed_example", hand_ok and untouched and np.allclose(transform @ transform.T, ts.posterior_cov(0), atol=1e-12),
               "手算：λ=1、σ=0.5，动作 0 先后见到 (z=[1,0], r=2)、(z=[1,1], r=3) → A=[[3,1],[1,2]]，b=[5,3]，后验均值 [1.4, 0.8]，协方差 0.25·[[0.4,−0.2],[−0.2,0.6]]；程序结果相同。"
               "未被选的动作 1 仍是先验。抽样用的线性变换满足 M·Mᵀ = σ²A⁻¹")

    # 7 DQN 的 TD 目标
    g = "7 DQN 的 TD 目标"
    import torch
    from stable_baselines3.common.logger import configure

    def td_loss(terminal: bool):
        env = make_env(cls, kwargs, 21, cfg["reward_scale"], "check", "x", 0)
        tiny = dict(cfg, dqn=dict(cfg["dqn"], buffer_size=10, learning_starts=0, batch_size=4))
        model = build_dqn(env, tiny, seed=5)
        model.set_logger(configure(None, []))
        s, s2 = np.array([[0.0, 0.3, 0.2, 0.5, 0.0]], dtype=np.float32), np.array([[1.0, 0.35, 0.18, 0.48, 0.35]], dtype=np.float32)
        model.replay_buffer.add(s, s2, np.array([2]), np.array([1.3], dtype=np.float32), np.array([terminal]), [{}])
        with torch.no_grad():
            q = model.q_net(torch.as_tensor(s))[0, 2].item()
            boot = model.q_net_target(torch.as_tensor(s2)).max(dim=1).values.item()
        before = dqn_fingerprint(model)
        model.train(gradient_steps=1, batch_size=4)
        return model.logger.name_to_value["train/loss"], q, boot, dqn_fingerprint(model) != before

    def huber(x):
        return 0.5 * x * x if abs(x) < 1 else abs(x) - 0.5

    loss_n, q_n, boot_n, changed_n = td_loss(False)
    loss_t, q_t, boot_t, changed_t = td_loss(True)
    ok_n = abs(loss_n - huber(q_n - (1.3 + 1.0 * boot_n))) < 1e-5
    ok_t = abs(loss_t - huber(q_t - 1.3)) < 1e-5 and abs(loss_t - huber(q_t - (1.3 + boot_t))) > 1e-4
    checks.add(g, "non_terminal_target_bootstraps", ok_n, f"非终止转移：库算出的损失 {loss_n:.6f} = Huber(Q(s,a) − (r + 1·max Q_target(s')))，其中 Q={q_n:.4f}、max Q_target={boot_n:.4f}、r=1.3（gamma = 1）")
    checks.add(g, "terminal_target_does_not_bootstrap", ok_t, f"终止转移：损失 {loss_t:.6f} = Huber(Q(s,a) − r)；若错误地加上 max Q_target(s')={boot_t:.4f} 则不相等")
    checks.add(g, "gradient_step_changes_parameters", changed_n and changed_t, "一次梯度更新后网络参数的校验值改变")

    # 8 策略的信息范围
    g = "8 策略的信息范围"
    import inspect

    sigs = {c.__name__: list(inspect.signature(c.act).parameters) for c in (NoReminderPolicy, RandomPolicy, LinearThompsonSampling, DQNGreedyPolicy)}
    ts = LinearThompsonSampling(5, 1.0, 0.5, 0)
    holds_env = any("env" in k.lower() for obj in (NoReminderPolicy(), RandomPolicy(0), ts) for k in vars(obj))
    checks.add(g, "policies_receive_only_the_feature_vector", all(v == ["self", "x"] for v in sigs.values()) and not holds_env and list(inspect.signature(ts.update).parameters) == ["x", "action", "reward"],
               f"四种策略的 `act` 只有一个输入 x（5 维特征）：{sigs}；策略对象不持有环境；TS 的 `update(x, action, reward)` 没有下一状态")
    env = StepCountAdapter(cls, kwargs, seed=31)
    obs, _ = env.reset(seed=31)
    leak_ok = True
    for t in range(20):
        obs, *_ = env.step(1)
        state = env._env.get_current_state()
        leak_ok &= obs.shape == (4,) and obs[0] == np.float32(state[0]) and obs[1] == np.float32(state[4]) and obs[2] == np.float32(state[5]) and obs[3] == np.float32((51 - (t + 1)) / 51)
    checks.add(g, "observation_contains_only_c_h_d_and_clock", leak_ok, "适配器的观测逐步等于（当前 C、当前 H、当前 D、由步数算出的 τ）；不含 P、L、S、下一步的情境或任何发生器状态")
    rng_env = StepCountAdapter(cls, kwargs, seed=41)
    rng_env.reset(seed=41)
    state_before = json.dumps(rng_env._env.rng0.bit_generator.state, default=str)
    random_policy = RandomPolicy(4000)
    picks = [random_policy.act(np.zeros(5, dtype=np.float32)) for _ in range(4000)]
    counts = np.bincount(picks, minlength=4)
    again = RandomPolicy(4000)  # 同一个策略种子的另一个实例，应给出同一串动作
    checks.add(g, "random_policy_uses_its_own_rng", json.dumps(rng_env._env.rng0.bit_generator.state, default=str) == state_before and counts.min() > 900 and counts.max() < 1100
               and picks == [again.act(None) for _ in range(4000)],
               f"随机策略抽 4000 次：四个动作各 {counts.tolist()} 次；可由策略种子重现；环境的发生器状态没有因此改变")


# ---------- 实验矩阵 ----------


def registration(cfg: dict, mode: str) -> dict:
    plan = cfg[mode]
    repeats = []
    for r in range(plan["n_repeats"]):
        repeats.append({"repeat": r, "train_env_seed": seed_list(plan["seeds"]["train_env"], r)[0], "ts_policy_seed": seed_list(plan["seeds"]["ts_policy"], r)[0],
                        "dqn_seed": seed_list(plan["seeds"]["dqn"], r)[0], "random_policy_seed": seed_list(plan["seeds"]["random_policy"], r)[0],
                        "eval_env_seeds": seed_list(plan["seeds"]["eval_env"], r, plan["n_eval_episodes"])})
    train, evals = {x["train_env_seed"] for x in repeats}, {s for x in repeats for s in x["eval_env_seeds"]}
    other = {s for x in repeats for s in (x["ts_policy_seed"], x["dqn_seed"], x["random_policy_seed"])}
    return {"mode": mode, "train_steps_per_learner": plan["train_steps"], "n_repeats": plan["n_repeats"], "n_eval_episodes": plan["n_eval_episodes"], "repeats": repeats,
            "seed_sets_disjoint": not (train & evals) and not (train & other) and not (evals & other) and not ({0, 1} & (train | evals | other)) and len(evals) == plan["n_repeats"] * plan["n_eval_episodes"],
            "methods": cfg["methods"], "primary_comparison": cfg["primary_comparison"], "ts": cfg["ts"], "dqn": cfg["dqn"], "reward_scale": cfg["reward_scale"], "env_kwargs": cfg["env"]["kwargs"]}


def run_matrix(run_dir: Path, cfg: dict, cls, reg: dict, checks: Checks) -> dict:
    from stable_baselines3 import DQN

    kwargs, scale, n_train = cfg["env"]["kwargs"], cfg["reward_scale"], reg["train_steps_per_learner"]
    (run_dir / "logs").mkdir()
    (run_dir / "checkpoints").mkdir()
    eval_rows, episodes, training, frozen_ok, budget_ok, buffer_ok, changed_ok, sums_ok = [], [], [], True, True, True, True, True
    for plan in reg["repeats"]:
        r = plan["repeat"]
        # 训练 TS
        env = make_env(cls, kwargs, plan["train_env_seed"], scale, "train", "ts", r)
        ts, ts_stats = train_ts(env, cfg, plan["ts_policy_seed"], plan["train_env_seed"], n_train)
        write_rows(run_dir / "logs" / f"train_ts_r{r}.csv.gz", env.rows, LOG_FIELDS)
        ts.save(run_dir / "checkpoints" / f"ts_r{r}.npz")
        ts_train_rows = env.rows
        # 训练 DQN
        env = make_env(cls, kwargs, plan["train_env_seed"], scale, "train", "dqn", r)
        model, dqn_stats = train_dqn(env, cfg, plan["dqn_seed"], plan["train_env_seed"], n_train)
        write_rows(run_dir / "logs" / f"train_dqn_r{r}.csv.gz", env.rows, LOG_FIELDS)
        model.save(run_dir / "checkpoints" / f"dqn_r{r}.zip")
        dqn_train_rows = env.rows
        for name, rows, stats in (("ts", ts_train_rows, ts_stats), ("dqn", dqn_train_rows, dqn_stats)):
            done = sum(1 for x in rows if x["terminated"])
            ep_returns = [(i + 1, x["cumulative_reward_raw"]) for i, x in enumerate(rows) if x["terminated"]]
            budget_ok &= len(rows) == n_train == stats["env_steps"] and {x["env_seed"] for x in rows} == {plan["train_env_seed"]} and not any(x["truncated"] for x in rows)
            training.append({"repeat": r, "learner": name, **{k: v for k, v in stats.items() if k != "updates_per_action"}, "completed_episodes": done,
                             "unfinished_last_episode_steps": 0 if rows[-1]["terminated"] else rows[-1]["step"] + 1, "episode_returns": ep_returns})
        buffer_ok &= dqn_stats["buffer_transitions"] == n_train and dqn_stats["buffer_timeouts"] == 0 and dqn_stats["buffer_dones"] == sum(1 for x in dqn_train_rows if x["terminated"])
        changed_ok &= dqn_stats["parameters_changed_by_training"] and ts_stats["updates"] == n_train
        same_stream = [x["obs_C"] for x in ts_train_rows[:51] if x["episode"] == 0][:3] == [x["obs_C"] for x in dqn_train_rows[:51] if x["episode"] == 0][:3]
        # 评估：从检查点重新加载（DQN 不带环境），参数冻结
        ts_frozen = LinearThompsonSampling.load(run_dir / "checkpoints" / f"ts_r{r}.npz")
        dqn_frozen = DQN.load(run_dir / "checkpoints" / f"dqn_r{r}.zip", device="cpu")
        before = (ts_frozen.fingerprint(), dqn_fingerprint(dqn_frozen))
        frozen_ok &= before == (ts.fingerprint(), dqn_fingerprint(model)) and dqn_frozen.get_env() is None
        policies = {"no_reminder": NoReminderPolicy(), "random": RandomPolicy(plan["random_policy_seed"]), "ts_greedy": ts_frozen, "dqn_greedy": DQNGreedyPolicy(dqn_frozen)}
        for method in cfg["methods"]:
            env = make_env(cls, kwargs, 0, scale, "eval", method, r)
            for ep in evaluate(policies[method], env, plan["eval_env_seeds"]):
                episodes.append({"repeat": r, "method": method, **ep})
            eval_rows += env.rows
            logged = {}
            for x in env.rows:
                logged[x["episode"]] = logged.get(x["episode"], 0.0) + x["reward_raw"]
            mine = [e for e in episodes if e["repeat"] == r and e["method"] == method]
            sums_ok &= len(logged) == len(mine) and all(abs(logged[e["episode"]] - e["return_raw"]) < 1e-9 for e in mine) and all(x["terminated"] for x in env.rows if x["step"] == mine[x["episode"]]["steps"] - 1)
        frozen_ok &= before == (ts_frozen.fingerprint(), dqn_fingerprint(dqn_frozen)) and same_stream
        print(f"[重复 {r}] TS {ts_stats['seconds']:.1f}s / DQN {dqn_stats['seconds']:.1f}s；评估均值 " + "，".join(
            f"{m}={np.mean([e['return_raw'] for e in episodes if e['repeat'] == r and e['method'] == m]):.0f}" for m in cfg["methods"]), flush=True)
    write_rows(run_dir / "logs" / "eval_steps.csv.gz", eval_rows, LOG_FIELDS)
    write_rows(run_dir / "eval_episodes.csv", [{**e, "contexts": "".join(map(str, e["contexts"]))} for e in episodes], list(episodes[0]))

    g = "9 运行与登记一致"
    checks.add(g, "training_budget_and_seeds_as_registered", budget_ok,
               f"每个重复、每种学习方法的训练日志恰为 {n_train} 行（= 登记的环境交互数），环境种子与登记相同，训练中没有 truncated；TS 与 DQN 在同一重复内用同一个训练环境种子")
    checks.add(g, "eval_seeds_shared_by_methods", all({(e["episode"], e["env_seed"]) for e in episodes if e["repeat"] == p["repeat"] and e["method"] == m} == set(enumerate(p["eval_env_seeds"]))
                                                      for p in reg["repeats"] for m in cfg["methods"]) and reg["seed_sets_disjoint"],
               f"每个重复内四种方法用同一批 {reg['n_eval_episodes']} 个评估种子，与登记相同；训练、评估、策略三类种子互不重叠，也不含 S1 用过的 0、1")
    checks.add("4 公开时钟与结束语义", "replay_buffer_dones_match_completed_episodes", buffer_ok,
               "DQN 回放池保存了全部训练转移；其中结束标志的个数等于训练日志中完成的 episode 数，没有任何一条被标成「超时」（即结束时不 bootstrap）")
    checks.add("7 DQN 的 TD 目标", "training_changed_parameters", changed_ok, "每个重复：训练后 DQN 网络参数的校验值与初始化时不同；TS 的更新次数等于训练步数")
    checks.add("10 评估冻结", "parameters_identical_before_and_after_evaluation", frozen_ok,
               "评估用的 TS 后验与 DQN 参数从检查点重新加载（DQN 不带环境），校验值与训练结束时相同，评估前后也相同")
    checks.add("11 日志与汇总一致", "episode_returns_equal_sum_of_logged_rewards", sums_ok, f"评估逐步日志（{len(eval_rows)} 行）按 episode 求和，与汇总表中的累计奖励一致；每个 episode 的最后一行是 terminated，之后没有再 step")

    # 共同存活前缀上的情境
    same_ctx, compared = True, 0
    for p in reg["repeats"]:
        for e in range(reg["n_eval_episodes"]):
            seqs = [next(x["contexts"] for x in episodes if x["repeat"] == p["repeat"] and x["method"] == m and x["episode"] == e) for m in cfg["methods"]]
            k = min(map(len, seqs))
            compared += k
            same_ctx &= all(s[:k] == seqs[0][:k] for s in seqs)
    checks.add("12 共同存活前缀", "contexts_identical_on_common_prefix", same_ctx,
               f"逐个评估 episode 比较四种方法在共同存活步数内的情境序列：共比较 {compared} 个决策点，全部相同。H、D、奖励和退出时间因动作不同而不同，属正常")
    return {"episodes": episodes, "eval_rows": eval_rows, "training": training}


# ---------- 汇总、图与报告 ----------


def summarize(cfg: dict, reg: dict, data: dict) -> dict:
    from scipy import stats as scipy_stats

    methods, episodes, n = cfg["methods"], data["episodes"], reg["n_repeats"]
    keys = ("return_raw", "steps", "n_messages", "n_action_1", "n_action_2", "n_action_3", "disengaged")
    by_repeat = [{"repeat": r, "method": m, "n_episodes": sum(1 for e in episodes if e["repeat"] == r and e["method"] == m),
                  **{k: float(np.mean([e[k] for e in episodes if e["repeat"] == r and e["method"] == m])) for k in keys}} for r in range(n) for m in methods]
    col = lambda m, k: np.array([x[k] for x in by_repeat if x["method"] == m])  # noqa: E731
    t_crit = float(scipy_stats.t.ppf(0.975, n - 1)) if n > 1 else float("nan")
    per_method = {m: {"mean": float(col(m, "return_raw").mean()), "sd": float(col(m, "return_raw").std(ddof=1)) if n > 1 else float("nan"), "min": float(col(m, "return_raw").min()),
                      "max": float(col(m, "return_raw").max()), **{k: float(col(m, k).mean()) for k in keys[1:]},
                      "exit_step_when_disengaged": float(np.mean([e["steps"] for e in episodes if e["method"] == m and e["disengaged"]])) if any(e["disengaged"] for e in episodes if e["method"] == m) else None}
                  for m in methods}
    pairs = [("dqn_greedy", "ts_greedy"), ("dqn_greedy", "random"), ("dqn_greedy", "no_reminder"), ("ts_greedy", "random"), ("ts_greedy", "no_reminder"), ("random", "no_reminder")]
    paired = {f"{a} - {b}": paired_stats(col(a, "return_raw"), col(b, "return_raw"), t_crit) for a, b in pairs}
    # 行为：动作分布按情境、按习惯化分段
    behaviour = {}
    edges = cfg["h_bins"]
    for m in methods:
        rows = [x for x in data["eval_rows"] if x["method"] == m]
        actions, c, h = np.array([x["action"] for x in rows]), np.array([x["obs_C"] for x in rows]), np.array([x["obs_H"] for x in rows])
        tailored = actions >= 2
        behaviour[m] = {
            "n_decisions": len(rows), "action_share": [float(np.mean(actions == a)) for a in range(4)],
            "action_share_by_context": {str(k): [float(np.mean(actions[c == k] == a)) for a in range(4)] for k in (0, 1)},
            "tailored_correct_rate": float(np.mean(actions[tailored] - 2 == c[tailored])) if tailored.any() else None,
            "by_h_bin": [{"h_range": f"[{lo:.1f}, {min(hi, 1.0):.1f}{']' if hi > 1 else ')'}", "n": int(np.sum((h >= lo) & (h < hi))),
                          "share_no_message": float(np.mean(actions[(h >= lo) & (h < hi)] == 0)) if np.any((h >= lo) & (h < hi)) else None} for lo, hi in zip(edges[:-1], edges[1:])]}
    train = {}
    for learner in ("ts", "dqn"):
        runs = [x for x in data["training"] if x["learner"] == learner]
        last = [np.mean([ret for end, ret in x["episode_returns"] if end > 0.9 * reg["train_steps_per_learner"]]) for x in runs]
        train[learner] = {"env_steps_each": [x["env_steps"] for x in runs], "updates_each": [x["updates"] for x in runs], "seconds_mean": float(np.mean([x["seconds"] for x in runs])),
                          "seconds_total": float(np.sum([x["seconds"] for x in runs])), "completed_episodes_mean": float(np.mean([x["completed_episodes"] for x in runs])),
                          "training_return_last_10pct_mean": float(np.mean(last)), "note": "训练期回报含探索（TS 抽样 / DQN 的 ε），不是评估成绩"}
    return {"by_repeat": by_repeat, "per_method": per_method, "paired": paired, "t_critical": t_crit, "behaviour": behaviour, "training": train}


def make_figures(run_dir: Path, cfg: dict, reg: dict, data: dict, summary: dict) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig_dir = run_dir / "figures"
    fig_dir.mkdir()
    colors = {"no_reminder": "tab:gray", "random": "tab:olive", "ts_greedy": "tab:blue", "dqn_greedy": "tab:red", "ts": "tab:blue", "dqn": "tab:red"}
    # 训练曲线
    n_train, width = reg["train_steps_per_learner"], max(1000, reg["train_steps_per_learner"] // 50)
    fig, ax = plt.subplots(figsize=(9, 4.5))
    for learner, label in (("ts", "TS (sampling while learning)"), ("dqn", "DQN (epsilon-greedy while learning)")):
        curves = []
        for run in (x for x in data["training"] if x["learner"] == learner):
            ends, rets = np.array([e for e, _ in run["episode_returns"]]), np.array([v for _, v in run["episode_returns"]])
            curves.append([rets[(ends > lo) & (ends <= lo + width)].mean() if np.any((ends > lo) & (ends <= lo + width)) else np.nan for lo in range(0, n_train, width)])
        curves, x = np.array(curves), np.arange(0, n_train, width) + width / 2
        ax.plot(x, np.nanmean(curves, axis=0), color=colors[learner], label=label)
        ax.fill_between(x, np.nanmin(curves, axis=0), np.nanmax(curves, axis=0), color=colors[learner], alpha=0.15)
    ax.set_xlabel("environment steps used for training")
    ax.set_ylabel("raw return per training episode\n(mean over repeats; band = min-max)")
    ax.set_title("Training-time returns (include exploration; not the evaluation result)", fontsize=10)
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(fig_dir / "training_curves.png", dpi=130)
    plt.close(fig)
    # 评估：每个重复的均值
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for i, m in enumerate(cfg["methods"]):
        values = [x["return_raw"] for x in summary["by_repeat"] if x["method"] == m]
        ax.scatter([i] * len(values), values, color=colors[m], alpha=0.7)
        ax.hlines(np.mean(values), i - 0.25, i + 0.25, color="k")
    for r in range(reg["n_repeats"]):
        pair = [next(x["return_raw"] for x in summary["by_repeat"] if x["method"] == m and x["repeat"] == r) for m in ("ts_greedy", "dqn_greedy")]
        ax.plot([2, 3], pair, color="gray", lw=0.6, alpha=0.6)
    ax.set_xticks(range(4))
    ax.set_xticklabels(["never send", "random", "TS greedy\n(after training)", "DQN greedy\n(after training)"])
    ax.set_ylabel(f"raw return per evaluation episode\n(one dot = one training repeat, mean of {reg['n_eval_episodes']} episodes)")
    ax.set_title("Evaluation with frozen policies; unit of analysis = independent training repeat", fontsize=10)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(fig_dir / "evaluation_by_repeat.png", dpi=130)
    plt.close(fig)
    # 示例轨迹
    ex = cfg["example_trajectories"]
    fig, axes = plt.subplots(4, 1, figsize=(10, 9), sharex=True)
    for m in cfg["methods"]:
        rows = [x for x in data["eval_rows"] if x["method"] == m and x["repeat"] == ex["repeat"] and x["episode"] == ex["episode"]]
        steps = [x["step"] for x in rows]
        axes[0].step(steps, [x["action"] for x in rows], where="post", color=colors[m], label=m, alpha=0.8)
        axes[1].plot(steps, [x["obs_H"] for x in rows], color=colors[m])
        axes[2].plot(steps, [x["obs_D"] for x in rows], color=colors[m])
        axes[3].plot(steps, [x["cumulative_reward_raw"] for x in rows], color=colors[m])
    first = [x for x in data["eval_rows"] if x["method"] == "no_reminder" and x["repeat"] == ex["repeat"] and x["episode"] == ex["episode"]]
    axes[0].scatter([x["step"] for x in first], [x["obs_C"] + 2 for x in first], marker="_", color="k", s=30, label="context + 2 (= the correct tailored action)")
    axes[0].set_ylabel("action")
    axes[0].set_yticks(range(4))
    axes[0].legend(fontsize=7, ncol=5)
    axes[1].set_ylabel("habituation H\n(before action)")
    axes[2].set_ylabel("disengagement risk D\n(before action)")
    axes[3].set_ylabel("cumulative raw reward")
    axes[3].set_xlabel("step")
    for a in axes:
        a.grid(alpha=0.3)
    fig.suptitle(f"Example evaluation episode fixed in advance: repeat {ex['repeat']}, episode {ex['episode']} (same environment seed for all methods)", fontsize=10)
    fig.tight_layout()
    fig.savefig(fig_dir / "example_episode.png", dpi=130)
    plt.close(fig)
    # 不发消息的比例按习惯化分段
    fig, ax = plt.subplots(figsize=(8, 4))
    for k, m in enumerate(("ts_greedy", "dqn_greedy", "random")):
        bins = summary["behaviour"][m]["by_h_bin"]
        ax.bar(np.arange(len(bins)) + (k - 1) * 0.27, [b["share_no_message"] if b["share_no_message"] is not None else 0 for b in bins], width=0.27, color=colors[m], label=m)
        for j, b in enumerate(bins):
            ax.text(j + (k - 1) * 0.27, (b["share_no_message"] or 0) + 0.01, f"n={b['n']}", ha="center", fontsize=6, rotation=90)
    ax.set_xticks(range(len(bins)))
    ax.set_xticklabels([b["h_range"] for b in bins])
    ax.set_xlabel("habituation H before the action")
    ax.set_ylabel("share of decisions with action 0 (no message)")
    ax.set_ylim(0, 1.15)
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(fig_dir / "no_message_share_by_habituation.png", dpi=130)
    plt.close(fig)


def protection_checks(run_dir: Path, checks: Checks) -> None:
    g = "13 既有工作未改动"
    s1 = subprocess.run([str(PART2 / ".venv" / "bin" / "python"), "-m", "pytest", "-q", str(PART2 / "tests")], cwd=PROJECT_ROOT, capture_output=True, text=True, check=False)
    tail = (s1.stdout.strip().splitlines() or [s1.stderr.strip()[-200:]])[-1]
    checks.add(g, "s1_tests_pass_in_s1_environment", s1.returncode == 0, f"用 S1 自己的环境运行 S1 的测试：{tail}")
    result_path = run_dir / "protection_check.json"
    proc = subprocess.run(["/usr/bin/python3", str(PART2 / "scripts" / "s2_protect.py"), "verify", str(BASELINE), str(result_path)], cwd=PROJECT_ROOT, capture_output=True, text=True, check=False)
    result = json.loads(result_path.read_text(encoding="utf-8")) if result_path.is_file() else {"ok": False}
    checks.add(g, "protected_files_unchanged", proc.returncode == 0 and result["ok"],
               f"与本轮开始时的基线（{result.get('n_baseline_files')} 个文件：Part 1、硬件部分、S1 的代码、配置、测试、正式结果）比较：缺失 {result.get('missing')}，被改动 {result.get('changed_not_allowed')}，"
               f"S2 之外的新文件 {result.get('new_outside_s2')}；允许追加的说明文件有变化的：{result.get('changed_allowed')}；上游仍为固定提交且无改动 = {result.get('upstream_same')}；"
               f"Part 1 与 S1 两个虚拟环境的依赖清单不变 = {result.get('venvs_same')}")


def trajectory_text(rows: "list[dict]") -> str:
    acts = "".join(str(x["action"]) for x in rows)
    ctx = "".join(str(int(x["obs_C"])) for x in rows)
    return f"情境 `{ctx}`<br>动作 `{acts}`<br>共 {len(rows)} 步，H {rows[0]['obs_H']:.2f} → {rows[-1]['next_H']:.2f}，D → {rows[-1]['next_D']:.2f}，累计奖励 {rows[-1]['cumulative_reward_raw']:.1f}，结束原因 {rows[-1]['termination_reasons']}"


def write_report(run_dir: Path, cfg: dict, reg: dict, data: dict, summary: dict, checks: Checks, ctx: dict) -> None:
    mode, n, ne = reg["mode"], reg["n_repeats"], reg["n_eval_episodes"]
    pm, beh, ex = summary["per_method"], summary["behaviour"], cfg["example_trajectories"]
    pct = lambda v: "—" if v is None else f"{100 * v:.1f}%"  # noqa: E731
    primary = summary["paired"]["dqn_greedy - ts_greedy"]
    lines = [
        f"# Part 2 · S2 报告（{'正式矩阵' if mode == 'formal' else '小型开发运行：只检查实现与速度，不是结论'}）", "",
        f"运行目录：`{rel(run_dir)}`（{ctx['started']}）。规范：`part2_stepcount/docs/S2_SPEC.md`；配置：`part2_stepcount/configs/s2.json`。", "",
        f"**检查：{sum(c['passed'] for c in checks.items)}/{len(checks.items)} 项通过。**",
        "这是算法比较基线：不是新算法，不是减压效果，不是真人干预验证，也不是论文数值结果的复现。完整状态（C、H、D）对所有方法公开——现实中拿不到这些量。", "",
        "## 1. 设置", "",
        f"- 环境：官方 StepCountJITAI 提交 `{cfg['upstream']['commit'][:7]}`，S1 主配置（确定性动力学；情境每步随机），经 S2 适配器；四个动作原样保留；奖励为模拟步数，无额外扣分或限制。",
        f"- 学习预算：TS 与 DQN 各 {reg['train_steps_per_learner']:,} 次环境 step × {n} 个独立训练重复；每个重复用 {ne} 个新的评估 episode，四种方法共用评估种子。",
        f"- 输入：共同特征 `{list(FEATURE_NAMES)}`（τ 与 C·H 是 S2 的实验选择）；学习用奖励 = 原始 ÷ {cfg['reward_scale']:.0f}；评价只用原始奖励。",
        f"- 依赖：{ctx['versions']}。", "",
        "## 2. 主要结果：每个评估 episode 的原始累计奖励", "",
        f"统计单位是独立训练重复（n = {n}）：每个重复先对它的 {ne} 个 episode 求平均。", "",
        md_table(["方法", "均值", "重复间标准差", "最小", "最大", "平均存活步数", "提前退出率", "每轮消息数（通用 / 情境0 / 情境1）"],
                 [[METHOD_TEXT[m], f"{pm[m]['mean']:.1f}", f"{pm[m]['sd']:.1f}", f"{pm[m]['min']:.1f}", f"{pm[m]['max']:.1f}", f"{pm[m]['steps']:.1f}", pct(pm[m]["disengaged"]),
                   f"{pm[m]['n_messages']:.1f}（{pm[m]['n_action_1']:.1f} / {pm[m]['n_action_2']:.1f} / {pm[m]['n_action_3']:.1f}）"] for m in cfg["methods"]]), "",
        f"配对差（同一重复内相减；95% 区间用 t 分布，自由度 {n - 1}，t = {summary['t_critical']:.3f}）：", "",
        md_table(["对比", "差的均值", "差的标准差", "95% 区间", f"{n} 个重复中前者更高的个数", "最小差 / 最大差"],
                 [[("**" + k + "（主要对比）**") if k == "dqn_greedy - ts_greedy" else k, f"{v['mean']:.1f}", f"{v['sd']:.1f}", f"[{v['ci95_low']:.1f}, {v['ci95_high']:.1f}]", v["n_positive"], f"{v['min']:.1f} / {v['max']:.1f}"]
                  for k, v in summary["paired"].items()]), "",
        f"预先指定的主要对比（DQN 贪心 − TS 训练后的贪心）：{primary['mean']:.1f} 步，95% 区间 [{primary['ci95_low']:.1f}, {primary['ci95_high']:.1f}]，{primary['n_positive']}/{n} 个重复中 DQN 更高。"
        f"{n} 个重复很少，区间只是粗略的不确定性描述；提前退出的 episode 之后的收益按 0 计，没有按存活步数平均，也没有重开补齐。", "",
        "每个重复的数值见 `summary_by_repeat.csv`，图 `figures/evaluation_by_repeat.png`。", "",
        "## 3. 行为：动作分布（评估，冻结策略）", "",
        md_table(["方法", "决策点数", *ACTION_TEXT, "情境 0 时的动作分布（0/1/2/3）", "情境 1 时的动作分布（0/1/2/3）", "定制消息中定制正确的比例"],
                 [[METHOD_TEXT[m], beh[m]["n_decisions"], *[pct(v) for v in beh[m]["action_share"]], " / ".join(pct(v) for v in beh[m]["action_share_by_context"]["0"]),
                   " / ".join(pct(v) for v in beh[m]["action_share_by_context"]["1"]), pct(beh[m]["tailored_correct_rate"])] for m in cfg["methods"]]), "",
        "不发消息（动作 0）的比例，按动作前的习惯化水平分段（括号内为该段的决策点数）：", "",
        md_table(["方法", *[b["h_range"] for b in beh["ts_greedy"]["by_h_bin"]]],
                 [[METHOD_TEXT[m], *[f"{pct(b['share_no_message'])}（{b['n']}）" for b in beh[m]["by_h_bin"]]] for m in cfg["methods"]]), "",
        f"示例轨迹（运行前固定：重复 {ex['repeat']} 的第 {ex['episode']} 个评估 episode，四种方法同一个环境种子；图 `figures/example_episode.png`）：", "",
        md_table(["方法", "轨迹"], [[METHOD_TEXT[m], trajectory_text([x for x in data["eval_rows"] if x["method"] == m and x["repeat"] == ex["repeat"] and x["episode"] == ex["episode"]])] for m in cfg["methods"]]), "",
        "## 4. 训练过程", "",
        md_table(["学习方法", "每次训练的环境交互数", "每次训练的更新次数", "每次训练平均耗时", "每次训练完成的 episode 数", "训练最后 10% 的平均回报（含探索）"],
                 [[name, sorted(set(t["env_steps_each"])), sorted(set(t["updates_each"])), f"{t['seconds_mean']:.1f} 秒", f"{t['completed_episodes_mean']:.0f}", f"{t['training_return_last_10pct_mean']:.1f}"]
                  for name, t in (("TS（逐步抽样 + 贝叶斯更新）", summary["training"]["ts"]), ("DQN（ε-贪心 + 回放）", summary["training"]["dqn"]))]), "",
        "训练期曲线见 `figures/training_curves.png`。训练期回报包含探索，**不是**评估成绩；训练后的评估成绩也不是在线部署期间的累计收益。", "",
        "## 5. 检查结果", "", checks.table(), "",
        "## 6. 限制", "",
        "- **完整状态参考实验**：真实情境 C、习惯化 H、退出风险 D 都直接给了策略，现实中拿不到。结论不能外推到只有推断情境或没有 H、D 的情形。",
        "- **只用了确定性动力学版本**；随机版本（H、D、步数带噪声）没有运行。",
        f"- **只有 {n} 个训练重复**、一套未经搜索的超参数、一个训练预算。换预算或换超参数，方法之间的差距可能改变。",
        "- **TS 与 DQN 的差别不只是「是否规划」**：线性即时模型与神经网络的表达能力不同，探索方式不同（后验抽样 / ε-贪心），TS 评估时用后验均值而训练时抽样。",
        "- 公开时钟 τ、乘积特征 C·H、奖励缩放、「研究终点算 terminated」都是 S2 的实验选择，不是原论文的设定。",
        "- 奖励是模拟步数；与压力、减压、真人行为都没有关系。", "",
        "## 7. 复现", "", "```bash",
        "part2_stepcount/s2_env/.venv/bin/python part2_stepcount/scripts/s2_run.py preflight",
        "part2_stepcount/s2_env/.venv/bin/python part2_stepcount/scripts/s2_run.py dev",
        "part2_stepcount/s2_env/.venv/bin/python part2_stepcount/scripts/s2_run.py formal",
        "part2_stepcount/s2_env/.venv/bin/python -m pytest -q part2_stepcount/tests_s2", "```", "",
        f"本次运行总耗时 {ctx['elapsed_s']:.0f} 秒（{ctx['machine']}）。检查点在 `checkpoints/`，逐步日志在 `logs/`，登记在 `registration.json`。",
    ]
    (run_dir / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("mode", choices=["preflight", "dev", "formal"])
    args = parser.parse_args()
    cfg = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    started, t0 = datetime.now().astimezone(), time.perf_counter()
    run_dir = PART2 / "outputs" / "s2" / f"{started:%Y%m%dT%H%M%S}_{args.mode}"
    run_dir.mkdir(parents=True, exist_ok=False)
    import gymnasium
    import scipy
    import stable_baselines3
    import torch

    versions = {"python": platform.python_version(), "gymnasium": gymnasium.__version__, "numpy": np.__version__, "scipy": scipy.__version__, "torch": torch.__version__,
                "stable-baselines3": stable_baselines3.__version__}
    ctx = {"started": started.isoformat(timespec="seconds"), "versions": versions, "machine": f"{platform.system()} {platform.machine()}，CPU，torch 线程数 {cfg['dqn']['torch_threads']}"}
    shutil.copy2(CONFIG_PATH, run_dir / "s2_config_snapshot.json")
    shutil.copy2(PART2 / "docs" / "S2_SPEC.md", run_dir / "S2_SPEC_snapshot.md")
    (run_dir / "pip_freeze.txt").write_text(subprocess.run([sys.executable, "-m", "pip", "freeze"], capture_output=True, text=True, check=False).stdout, encoding="utf-8")
    info = {"stage": "Part 2 S2", "mode": args.mode, "status": "running", "command": [Path(sys.executable).name, *sys.argv], "started_at": ctx["started"], "versions": versions,
            "source_sha256": {n: sha256_of_file(PART2 / n) for n in SOURCES if (PART2 / n).is_file()}, "protection_baseline": rel(BASELINE)}
    write_json(run_dir / "run_info.json", info)
    checks, error, summary = Checks(), None, None
    try:
        upstream = verify_upstream(cfg["upstream"])
        checks.add("0 环境", "upstream_is_the_pinned_unmodified_commit", upstream["commit_matches"] and upstream["worktree_clean"] and upstream["sha256_matches"],
                   f"上游 HEAD `{upstream['head']}` 为固定提交，工作区无改动，文件校验值相符")
        cls = import_env_class(cfg["upstream"])
        preflight(cfg, cls, checks)
        write_json(run_dir / "preflight_checks.json", checks.items)
        print(f"[训练前检查] {sum(c['passed'] for c in checks.items)}/{len(checks.items)} 项通过", flush=True)
        if args.mode != "preflight":
            if not checks.ok:
                raise RuntimeError("训练前检查未全部通过，不开始训练：" + "、".join(c["name"] for c in checks.items if not c["passed"]))
            reg = registration(cfg, args.mode)
            reg.update(registered_at=datetime.now().astimezone().isoformat(timespec="seconds"), versions=versions, source_sha256=info["source_sha256"], upstream=cfg["upstream"],
                       note="本文件在任何训练和评估开始之前写入")
            write_json(run_dir / "registration.json", reg)
            data = run_matrix(run_dir, cfg, cls, reg, checks)
            summary = summarize(cfg, reg, data)
            write_rows(run_dir / "summary_by_repeat.csv", summary["by_repeat"], list(summary["by_repeat"][0]))
            write_json(run_dir / "training_summary.json", [{k: v for k, v in x.items() if k != "episode_returns"} for x in data["training"]])
            make_figures(run_dir, cfg, reg, data, summary)
        protection_checks(run_dir, checks)
        ctx["elapsed_s"] = time.perf_counter() - t0
        if summary is not None:
            write_json(run_dir / "summary.json", {k: v for k, v in summary.items() if k != "by_repeat"})
            write_report(run_dir, cfg, reg, data, summary, checks, ctx)
    except Exception:  # noqa: BLE001 - 失败原因写入运行目录
        error = traceback.format_exc()
        print(error, file=sys.stderr)
    write_json(run_dir / "checks.json", checks.items)
    (run_dir / "CHECKS.md").write_text(f"# S2 检查结果（{args.mode}）\n\n{sum(c['passed'] for c in checks.items)}/{len(checks.items)} 项通过。\n\n" + checks.table() + "\n", encoding="utf-8")
    ok = error is None and checks.ok
    info.update({"status": "passed" if ok else "failed", "finished_at": datetime.now().astimezone().isoformat(timespec="seconds"), "elapsed_s": time.perf_counter() - t0, "traceback": error,
                 "checks_passed": f"{sum(c['passed'] for c in checks.items)}/{len(checks.items)}", "failed_checks": [c for c in checks.items if not c["passed"]],
                 "per_method": summary["per_method"] if summary else None, "paired": summary["paired"] if summary else None})
    write_json(run_dir / "run_info.json", info)
    print(f"[检查] {info['checks_passed']} 项通过" + ("" if ok else "；有未通过项或流程中断"))
    print(f"[输出] {rel(run_dir)}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
