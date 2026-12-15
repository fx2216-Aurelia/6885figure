"""Part 2 · S1：StepCountJITAI 官方环境的运行复现与动力学核查（part2_stepcount/docs/S1_SPEC.md）。

只按预先写死的动作序列运行官方环境并核查；不训练、不比较策略、不修改上游代码。

用法（在项目根目录，用 Part 2 的独立环境）：
    part2_stepcount/.venv/bin/python part2_stepcount/scripts/s1_run.py
"""

from __future__ import annotations

import csv
import json
import math
import os
import platform
import random
import re
import shutil
import subprocess
import sys
import traceback
import unicodedata
import warnings
from datetime import datetime
from pathlib import Path

PART2_ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = PART2_ROOT.parent
sys.path.insert(0, str(PART2_ROOT / "src"))
os.environ.setdefault("MPLCONFIGDIR", str(PART2_ROOT / ".cache" / "matplotlib"))

import numpy as np  # noqa: E402

from s1_stepcount.recorder import STATE_FIELDS, action_sequence, run_trajectory, snapshot  # noqa: E402
from s1_stepcount.reference import context_stream, reference_step  # noqa: E402
from s1_stepcount.upstream import import_env_class, sha256_of_file, verify_upstream  # noqa: E402

CONFIG_PATH = PART2_ROOT / "configs" / "s1.json"
PASS, MISMATCH, FAIL = "通过", "不一致", "失败"


def rel(path: Path) -> str:
    return str(Path(path).relative_to(PROJECT_ROOT))


def write_json(path: Path, payload) -> None:
    def default(o):
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, (np.floating,)):
            return float(o)
        if isinstance(o, (np.bool_,)):
            return bool(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        raise TypeError(type(o))

    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=default) + "\n", encoding="utf-8")


def md_table(headers, rows) -> str:
    lines = ["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)]
    lines += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return "\n".join(lines)


def write_csv(path: Path, rows: "list[dict]") -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def make_env(cls, kwargs: dict, seed=None):
    # Python 会把标识符按 NFKC 规范化：上游源码里写的 µs（U+00B5 微符号）实际的参数名是 μs（U+03BC 希腊字母）。
    # 用 ** 传参时必须给规范化后的名字；配置文件保持上游源码的写法，这里只转换键名，不改任何取值。
    kw = {unicodedata.normalize("NFKC", key): value for key, value in kwargs.items()}
    if seed is not None:
        kw["seed"] = seed
    return cls(**kw)


def run_all(cls, cfg: dict, config_name: str, seed=None) -> "tuple[list[dict], dict]":
    """对一个环境配置运行 A–E 五条预定轨迹，每条都新建环境。"""
    env_cfg = cfg["env_configs"][config_name]
    rows, summaries = [], {}
    for name, spec in cfg["trajectories"].items():
        env = make_env(cls, env_cfg["kwargs"], seed)
        actions = action_sequence(spec, cfg["max_steps_per_trajectory"])
        meta = {"trajectory": name, "config": config_name, "seed": env.seed, "episode": 0}
        r, summary = run_trajectory(env, actions, meta, env_cfg["kwargs"]["chosen_obs_names"])
        summary["env_current_t"] = int(env.current_t)
        rows += r
        summaries[name] = summary
    return rows, summaries


def by_trajectory(rows: "list[dict]") -> "dict[str, list[dict]]":
    out: "dict[str, list[dict]]" = {}
    for row in rows:
        out.setdefault(row["trajectory"], []).append(row)
    return out


class Checks:
    def __init__(self):
        self.items = []

    def add(self, group: str, name: str, status: str, detail: str) -> None:
        self.items.append({"group": group, "name": name, "status": status, "detail": detail})

    def ok(self, group, name, condition, detail, otherwise=FAIL):
        self.add(group, name, PASS if condition else otherwise, detail)

    def count(self, status):
        return sum(1 for c in self.items if c["status"] == status)


# ---------- 核查 ----------


def check_interface(cls, cfg, checks: Checks) -> None:
    g = "1 接口"
    kwargs = cfg["env_configs"]["paper_appendix_c_deterministic"]["kwargs"]
    env = make_env(cls, kwargs)
    out = env.reset()
    checks.ok(g, "reset_returns_obs_and_info", isinstance(out, tuple) and len(out) == 2 and out[1] == {}, f"`reset()` 返回 {type(out).__name__}，长度 {len(out)}，info = {out[1]}")
    obs = out[0]
    checks.ok(g, "obs_length_matches_chosen_names", len(obs) == len(kwargs["chosen_obs_names"]) == env.get_obs_length(), f"观测长度 {len(obs)}，对应 {kwargs['chosen_obs_names']}；初始观测 {obs}")
    space, act = env.observation_space, env.action_space
    checks.ok(g, "action_space_is_discrete_4", type(act).__name__ == "Discrete" and int(act.n) == 4 and int(act.start) == 0, f"动作空间 {act}：取值 0–3")
    checks.ok(g, "observation_space_declared", type(space).__name__ == "Box" and space.shape == (3,) and str(space.dtype) == "float32",
              f"观测空间 {type(space).__name__}，形状 {space.shape}，dtype {space.dtype}，下界 {space.low.tolist()}，上界 {space.high.tolist()}")
    as_array = np.asarray(obs, dtype=np.float32)
    checks.ok(g, "obs_values_inside_declared_space", bool(space.contains(as_array)), f"把观测转成 float32 数组后在观测空间内：{as_array.tolist()}")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        raw_inside = bool(space.contains(obs))
    is_array = isinstance(obs, np.ndarray) and obs.dtype == np.float32
    messages = [re.sub("\x1b\\[[0-9;]*m", "", str(w.message)) for w in caught]  # 去掉终端颜色码
    checks.add(g, "raw_obs_is_float32_ndarray", PASS if is_array else MISMATCH,
               f"上游返回的观测原样是 `{type(obs).__name__}`（元素类型 {sorted({type(v).__name__ for v in obs})}），不是观测空间声明的 float32 数组。"
               f"`observation_space.contains(obs)` 仍返回 {raw_inside}，但那是 Gymnasium 先把列表转成数组再判断（并给出警告：{messages}）。适配代码在环境外面转换，不改上游")
    step_out = env.step(0)
    types = [type(v).__name__ for v in step_out]
    checks.ok(g, "step_returns_five_values", isinstance(step_out, tuple) and len(step_out) == 5 and isinstance(step_out[1], float)
              and isinstance(step_out[2], bool) and isinstance(step_out[3], bool) and isinstance(step_out[4], dict),
              f"`step(a)` 返回 5 项，类型 {types}：观测、奖励、terminated、truncated、info")
    try:
        make_env(cls, kwargs).reset(seed=0)
        accepted, message = True, "接受了 seed 参数"
    except TypeError as exc:
        accepted, message = False, f"TypeError: {exc}"
    checks.add(g, "reset_accepts_seed", PASS if accepted else MISMATCH, f"`reset(seed=0)`：{message}。Gymnasium 的 `Env.reset(seed=None, options=None)` 接受种子；上游只能在构造时给种子")


def check_reproducibility(cls, cfg, runs, checks: Checks) -> None:
    g = "2 复现"
    for name, (rows, _summaries) in runs.items():
        again, _ = run_all(cls, cfg, name)
        checks.ok(g, f"rerun_identical[{name}]", again == rows, f"{name}：五条轨迹新建环境重跑一遍，共 {len(rows)} 行，所有字段逐位相同")


def check_random_sources(cls, cfg, runs, checks: Checks, extra: dict) -> None:
    g = "3 随机源"
    seq = lambda rows, key: [r[key] for r in rows]  # noqa: E731
    for name, (rows, _s) in runs.items():
        kwargs = cfg["env_configs"][name]["kwargs"]
        groups = by_trajectory(rows)
        # 换种子
        other_rows, _ = run_all(cls, cfg, name, seed=cfg["seed_check"]["other_seed"])
        a0, a1 = groups["A_never_send"], by_trajectory(other_rows)["A_never_send"]
        checks.ok(g, f"different_seed_changes_context[{name}]", seq(a0, "diag_after_c_true") != seq(a1, "diag_after_c_true") or seq(a0, "diag_after_p1") != seq(a1, "diag_after_p1"),
                  f"{name}：种子 {kwargs['seed']} 的情境序列 {seq(a0, 'diag_after_c_true')}；种子 {cfg['seed_check']['other_seed']} 的 {seq(a1, 'diag_after_c_true')}")
        # 全局随机状态
        np.random.seed(123)
        random.seed(123)
        state_np, state_py = np.random.get_state(), random.getstate()
        first, _ = run_all(cls, cfg, name)
        untouched = all(np.array_equal(x, y) if isinstance(x, np.ndarray) else x == y for x, y in zip(state_np, np.random.get_state())) and state_py == random.getstate()
        np.random.seed(999)
        random.seed(999)
        second, _ = run_all(cls, cfg, name)
        checks.ok(g, f"global_numpy_and_python_random_not_used[{name}]", first == rows and second == rows and untouched,
                  f"{name}：把 `np.random.seed` 和 `random.seed` 设为 123 或 999，轨迹都与原来逐位相同；运行前后全局随机状态没有变化。环境只用自己的发生器")
        # 独立重现情境序列
        n = cfg["max_steps_per_trajectory"]
        stream = context_stream(kwargs["seed"], kwargs["sigma"], n)
        worst, exact = 0.0, True
        for traj in groups.values():
            for r in traj:
                ref = stream[r["step"]]
                exact &= r["diag_after_c_true"] == ref["c"] and r["diag_after_c_infer"] == ref["c_infer"] and r["obs_after_C"] == ref["c"]
                worst = max(worst, abs(r["diag_after_p1"] - ref["p1"]), abs(r["diag_after_p0"] - (1 - ref["p1"])))
        checks.ok(g, f"context_stream_independently_reproduced[{name}]", exact and worst <= 1e-12,
                  f"{name}：用另建的 `default_rng({kwargs['seed']})` 按「先抽情境、再抽一个标准正态」重现，五条轨迹每一步的真实情境、推断情境完全相同，概率最大相差 {worst:.1e}")
        # 不同动作序列之间的情境是否相同（实际比对）
        same = True
        for traj in groups.values():
            for r in traj:
                ref = groups["A_never_send"][r["step"]]
                same &= r["diag_after_c_true"] == ref["diag_after_c_true"] and r["diag_after_p1"] == ref["diag_after_p1"]
        checks.ok(g, f"context_identical_across_action_sequences[{name}]", same,
                  f"{name}：逐步比对，B–E 在各自走到的每一步上，情境与概率都与 A 的同一步逐位相同（`rng0` 每步固定抽两次，与动作无关）。这是比对出来的，不是由「种子相同」推定的")

    # reset 不重置发生器：同一个环境的第二轮
    name = "paper_appendix_c_deterministic"
    kwargs = cfg["env_configs"][name]["kwargs"]
    env = make_env(cls, kwargs)
    actions = action_sequence(cfg["trajectories"][cfg["seed_check"]["second_episode_trajectory"]], cfg["max_steps_per_trajectory"])
    meta = {"trajectory": cfg["seed_check"]["second_episode_trajectory"], "config": name, "seed": env.seed}
    ep0, _ = run_trajectory(env, actions, {**meta, "episode": 0}, kwargs["chosen_obs_names"])
    ep1, _ = run_trajectory(env, actions, {**meta, "episode": 1}, kwargs["chosen_obs_names"])
    extra["second_episode_rows"] = ep0 + ep1
    c0, c1 = seq(ep0, "diag_after_c_true"), seq(ep1, "diag_after_c_true")
    start_restored = all(ep1[0][f"diag_before_{k}"] == ep0[0][f"diag_before_{k}"] for k in STATE_FIELDS)
    checks.ok(g, "reset_restores_initial_state", start_restored, f"`reset()` 后第二轮的起始内部状态与第一轮相同：{ {k: ep1[0][f'diag_before_{k}'] for k in STATE_FIELDS} }")
    checks.add(g, "reset_restarts_random_stream", PASS if c0 == c1 else MISMATCH,
               f"同一个环境对象、同样的动作：第一轮情境 {c0}，`reset()` 后第二轮 {c1}。`reset()` 不重置发生器，第二轮接着用随机流；要重复同一轮只能新建环境")
    stream = context_stream(kwargs["seed"], kwargs["sigma"], len(ep0) + len(ep1))
    checks.ok(g, "second_episode_continues_the_same_stream", [s["c"] for s in stream] == c0 + c1,
              f"独立重现的随机流前 {len(ep0)} 步对应第一轮、后 {len(ep1)} 步对应第二轮，完全相同")

    # 两个发生器
    det = make_env(cls, kwargs)
    same_start = det.rng0.bit_generator.state == det.rng1.bit_generator.state
    rng1_before = json.dumps(det.rng1.bit_generator.state, default=str)
    for a in actions:
        det.step(a)
    checks.ok(g, "deterministic_version_does_not_consume_rng1", json.dumps(det.rng1.bit_generator.state, default=str) == rng1_before,
              "确定性版本（`n_version = 0`）走完 12 步后 `rng1` 的状态没有变化：H、D、S 的更新不用随机数；随机性全部来自情境（`rng0`）")
    checks.add(g, "rng0_and_rng1_are_independent_streams", MISMATCH if same_start else PASS,
               f"构造时 `rng0` 与 `rng1` 的内部状态相同 = {same_start}：两个发生器用同一个种子建立，随机版里「情境」和「H、D、S 的噪声」两条随机流从同一点出发，不是相互独立的种子")

    # 随机版：rng1 的噪声范围
    name = "quickstart_uniform"
    kwargs = cfg["env_configs"][name]["kwargs"]
    rows = runs[name][0]
    a, inside, n_checked, s_noise = kwargs["chosen_a"], True, 0, 0
    for r in rows:
        ref = reference_step(r["diag_before_h"], r["diag_before_d"], r["diag_before_c_true"], r["action"], r["step"], kwargs)
        for key in ("h", "d"):
            lo, hi = (1 - a / 2) * ref[key], (1 + a / 2) * ref[key]
            inside &= min(1.0, lo) - 1e-12 <= r[f"diag_after_{key}"] <= min(1.0, hi) + 1e-12
            n_checked += 1
        if not (r["terminated"] or r["truncated"]):
            s_noise += int(abs(r["reward"] - ref["s_before_zeroing"]) > 1e-9)
    n_live = sum(1 for r in rows if not (r["terminated"] or r["truncated"]))
    checks.ok(g, "uniform_noise_within_declared_band[quickstart_uniform]", inside,
              f"随机版：{n_checked} 个动作后的 h、d 都落在以确定性均值为中心、相对宽度 ±{a / 2:g} 的区间内（达到上限 1 的按 1 截断）")
    checks.ok(g, "step_count_is_noisy_in_stochastic_version[quickstart_uniform]", s_noise == n_live and n_live > 0,
              f"随机版：未结束的 {n_live} 步中有 {s_noise} 步的步数与确定性均值不同（Gamma 噪声，σs = {kwargs['σs']}）")
    det_rows = runs["paper_appendix_c_deterministic"][0]
    det_reward = {(x["trajectory"], x["step"]): x["reward"] for x in det_rows}
    differ = sum(1 for y in rows if (y["trajectory"], y["step"]) in det_reward and det_reward[(y["trajectory"], y["step"])] != y["reward"])
    checks.add(g, "note_same_seed_does_not_make_noise_comparable", PASS,
               f"说明项：两个配置种子相同，情境序列相同，但随机版的 h、d、步数带噪声（同名同步的行中 {differ} 行奖励不同）；随机版里不同动作序列的噪声值不能逐步对照")


def check_hand_computed(cls, cfg, runs, checks: Checks, extra: dict) -> None:
    g = "4 手算与独立重算"
    name = "paper_appendix_c_deterministic"
    kwargs, hand = cfg["env_configs"][name]["kwargs"], cfg["hand_computed_single_step"]
    tol, table = hand["abs_tolerance"], []
    for action_text, want in hand["expected"].items():
        env = make_env(cls, kwargs)
        env.reset()
        before = snapshot(env)
        obs, reward, terminated, truncated, _info = env.step(int(action_text))
        after = snapshot(env)
        start_ok = (before["c_true"], before["h"], before["d"]) == (hand["initial"]["c"], hand["initial"]["h"], hand["initial"]["d"])
        good = start_ok and abs(after["h"] - want["h"]) <= tol and abs(after["d"] - want["d"]) <= tol and abs(after["s"] - want["s"]) <= tol and abs(reward - want["s"]) <= tol \
            and abs(obs[1] - want["h"]) <= tol and abs(obs[2] - want["d"]) <= tol and not terminated and not truncated
        table.append([action_text, f"{want['h']} / {after['h']!r}", f"{want['d']} / {after['d']!r}", f"{want['s']} / {reward!r}", PASS if good else FAIL])
        checks.ok(g, f"hand_computed_single_step[action={action_text}]", good,
                  f"初始 c=0、h=0.1、d=0.1，动作 {action_text}：手算 h'={want['h']}、d'={want['d']}、奖励={want['s']}；环境给出 h'={after['h']!r}、d'={after['d']!r}、奖励={reward!r}（容差 {tol}）")
    extra["hand_table"] = table

    rows = runs[name][0]
    worst, flags_ok, n = 0.0, True, 0
    for traj in by_trajectory(rows).values():
        h, d = traj[0]["diag_before_h"], traj[0]["diag_before_d"]  # 只取起点；之后的 h、d 由参考实现自己推进
        for r in traj:
            ref = reference_step(h, d, r["diag_before_c_true"], r["action"], r["step"], kwargs)
            worst = max(worst, abs(ref["h"] - r["diag_after_h"]), abs(ref["d"] - r["diag_after_d"]), abs(ref["s"] - r["diag_after_s"]), abs(ref["reward"] - r["reward"]),
                        abs(ref["h"] - r["obs_after_H"]), abs(ref["d"] - r["obs_after_D"]))
            flags_ok &= ref["done"] == r["terminated"] == r["truncated"] and ref["cause"] == r["termination_cause"]
            h, d, n = ref["h"], ref["d"], n + 1
    checks.ok(g, "independent_replay_of_all_primary_steps", worst <= tol and flags_ok,
              f"按论文附录 C 另写的参考实现，只取初始 h、d 和日志中的情境序列作输入，自己逐步推进，重算主配置全部 {n} 步的 h、d、步数、奖励与结束标志：最大绝对差 {worst:.1e}（容差 {tol}），结束标志全部相同")


def check_returns(run_dir: Path, runs, checks: Checks) -> None:
    g = "5 累计奖励"
    for name, (rows, summaries) in runs.items():
        with open(run_dir / "logs" / f"steps_{name}.csv", newline="", encoding="utf-8") as f:
            saved = list(csv.DictReader(f))
        good, details = len(saved) == len(rows), []
        for traj, traj_rows in by_trajectory(saved).items():
            total = math.fsum(float(r["reward"]) for r in traj_rows)
            good &= abs(total - float(traj_rows[-1]["cumulative_reward"])) <= 1e-9 and abs(total - summaries[traj]["return"]) <= 1e-9
            details.append(f"{traj.split('_')[0]}={total:.4f}")
        checks.ok(g, f"return_equals_sum_of_step_rewards[{name}]", good, f"{name}：从保存的 CSV 重新读入，逐步奖励之和与最后一行的累计值、运行时的累计值一致（容差 1e-9）：{'，'.join(details)}")


def check_termination(cfg, runs, checks: Checks, extra: dict) -> None:
    g = "6 终止"
    all_rows = [r for rows, _ in runs.values() for r in rows] + extra["time_limit_rows"]
    last_only, consistent, zeroed, equal_flags, text_ok, n_done = True, True, True, True, True, 0
    groups: "dict[tuple, list[dict]]" = {}
    for r in all_rows:
        groups.setdefault((r["config"], r["trajectory"]), []).append(r)
    for traj in groups.values():
        for i, r in enumerate(traj):
            done = r["terminated"] or r["truncated"]
            equal_flags &= r["terminated"] == r["truncated"]
            consistent &= done == (r["termination_cause"] != "")
            if done:
                n_done += 1
                last_only &= i == len(traj) - 1
                zeroed &= r["reward"] == 0 and r["diag_after_s"] == 0
                text = json.loads(r["info"]).get("done", "")
                text_ok &= ("disengage" in text) == ("disengagement" in r["termination_cause"]) and ("max episode length" in text) == (r["termination_cause"] == "time_limit")
            else:
                text_ok &= r["info"] == "{}"
    checks.ok(g, "done_only_on_last_logged_row", last_only, f"{len(groups)} 条轨迹中共 {n_done} 条由环境给出结束信号，结束标志都只出现在该轨迹的最后一行（之后没有再记录任何一步）")
    for name, (_rows, summaries) in runs.items():
        checks.ok(g, f"no_step_after_done[{name}]", all(s["env_current_t"] == s["n_steps"] for s in summaries.values()),
                  f"{name}：每条轨迹结束后，上游自己的步计数 `current_t` 等于日志行数（{ {k.split('_')[0]: v['n_steps'] for k, v in summaries.items()} }）——结束后没有再调用 `step`")
    checks.ok(g, "done_iff_threshold_or_time_limit", consistent, "每一步：结束标志为真，当且仅当动作后的 d ≥ 阈值 或 步序号 ≥ 最长天数（由日志中的 d 和步序号另行判定）")
    checks.ok(g, "info_text_matches_cause", text_ok, "结束时 `info['done']` 的文字与判定的原因一致；未结束时 info 为空")
    checks.ok(g, "reward_and_step_count_zeroed_on_done", zeroed, "结束的那一步，奖励与状态中的 S 都是 0")
    checks.add(g, "terminated_and_truncated_are_distinguished", MISMATCH if equal_flags else PASS,
               f"全部 {len(all_rows)} 步中 terminated 与 truncated 始终相等 = {equal_flags}。上游把同一个 `done` 返回两次，没有按 Gymnasium 约定区分「退出」和「时间到」；原因见日志的 `termination_cause` 列")
    f_rows, limit = extra["time_limit_rows"], cfg["env_configs"]["paper_appendix_c_deterministic"]["kwargs"]["max_episode_length"]
    f_ok = f_rows[-1]["termination_cause"] == "time_limit" and f_rows[-1]["step"] == limit and all(not (r["terminated"] or r["truncated"]) for r in f_rows[:-1])
    checks.ok(g, "time_limit_run_ends_by_time_limit", f_ok, f"序列 F（一直不发消息）在步序号 {f_rows[-1]['step']} 结束，原因 `{f_rows[-1]['termination_cause']}`，info：{f_rows[-1]['info']}")
    checks.add(g, "episode_length_equals_paper_50", PASS if len(f_rows) == limit else MISMATCH,
               f"论文：最长 {limit} 天。实际：序列 F 共 {len(f_rows)} 步（序号 0–{f_rows[-1]['step']}），其中 {sum(1 for r in f_rows if r['reward'] > 0)} 步有非零奖励，最后一步奖励被置 0。"
               f"原因是结束条件写成 `last_t >= {limit}` 而 `last_t` 从 0 起")


def check_ranges(cls, cfg, runs, checks: Checks, extra: dict) -> None:
    g = "7 范围"
    for name, (rows, _s) in runs.items():
        kwargs = cfg["env_configs"][name]["kwargs"]
        rows = rows + (extra["time_limit_rows"] if name == "paper_appendix_c_deterministic" else [])
        space = make_env(cls, kwargs).observation_space
        unit, obs_ok = True, True
        for r in rows:
            for when in ("before", "after"):
                unit &= all(0.0 <= r[f"diag_{when}_{k}"] <= 1.0 for k in ("h", "d", "p0", "p1")) and r[f"diag_{when}_c_true"] in (0, 1) and r[f"diag_{when}_c_infer"] in (0, 1) and r[f"diag_{when}_s"] >= 0
                obs = np.array([r[f"obs_{when}_{n}"] for n in kwargs["chosen_obs_names"]])
                obs_ok &= bool(np.all(obs >= space.low) and np.all(obs <= space.high))
        rewards = [r["reward"] for r in rows]
        checks.ok(g, f"state_within_declared_ranges[{name}]", unit and min(rewards) >= 0,
                  f"{name}：{len(rows)} 步的 h、d、P ∈ [0, 1]，情境 ∈ {{0, 1}}，步数与奖励 ≥ 0（奖励范围 {min(rewards):.4g}–{max(rewards):.4g}）")
        checks.ok(g, f"observations_within_space_bounds[{name}]", obs_ok, f"{name}：动作前后的观测都在观测空间的上下界内")
        if kwargs["n_version"] == 0:
            cap = max(kwargs["µs"]) + kwargs["ρ2"]
            checks.ok(g, f"deterministic_reward_at_most_ms_plus_rho2[{name}]", max(rewards) <= cap, f"确定性版本下奖励最大 {max(rewards):.4g}，不超过 ms + ρ2 = {cap}")
        else:
            base = [r["reward"] for r in rows if not (r["terminated"] or r["truncated"]) and (r["action"] == 0 or (r["action"] >= 2 and r["action"] - 2 != r["diag_before_c_true"]))]
            extra["stochastic_baseline"] = {"n": len(base), "n_below_1e-6": sum(1 for v in base if v < 1e-6), "max": max(base) if base else None}
            checks.add(g, f"note_stochastic_baseline_step_count_is_almost_always_zero[{name}]", PASS,
                       f"说明项：随机版中「只有基线步数」（不发消息或定制错误）的未结束步共 {len(base)} 个，其中 {extra['stochastic_baseline']['n_below_1e-6']} 个的步数小于 1e-6（最大 {max(base):.3g}）。"
                       f"基线均值 0.1、σs = {kwargs['σs']} 时 Gamma 的形状参数只有 (0.1/σs)² = {(kwargs['µs'][0] / kwargs['σs']) ** 2:.0e}，抽到的值几乎总是 0")
            checks.add(g, f"note_stochastic_step_count_has_no_upper_bound[{name}]", PASS,
                       f"说明项：随机版的步数服从 Gamma 分布，没有上界；本次最大 {max(r['diag_after_s'] for r in rows):.1f}。上游为 S 声明的观测上界是 300，但 S 不在本轮的观测里")


def check_reward_timing(cfg, runs, checks: Checks) -> None:
    g = "8 奖励时序"
    name = "paper_appendix_c_deterministic"
    kwargs, rows = cfg["env_configs"][name]["kwargs"], runs[name][0]
    live = [r for r in rows if not (r["terminated"] or r["truncated"])]
    switch = [r for r in live if r["action"] in (2, 3) and r["diag_before_c_true"] != r["diag_after_c_true"]]
    high = lambda r: r["reward"] > kwargs["µs"][0] + 1e-9  # noqa: E731
    follows_before = all(high(r) == (r["action"] - 2 == r["diag_before_c_true"]) for r in switch)
    follows_after = all(high(r) == (r["action"] - 2 == r["diag_after_c_true"]) for r in switch)
    checks.add(g, "tailored_reward_uses_pre_action_context", PASS if switch and follows_before and not follows_after else FAIL,
               f"发了定制消息、且动作前后情境不同的未结束步共 {len(switch)} 个：奖励全部与「动作前的情境是否匹配」一致 = {follows_before}；若按动作后的情境解释则全部一致 = {follows_after}")
    msg = [r for r in live if r["action"] == 1 or r["action"] - 2 == r["diag_before_c_true"]]
    rho = lambda r: kwargs["ρ1"] if r["action"] == 1 else kwargs["ρ2"]  # noqa: E731
    post = max(abs(r["reward"] - (kwargs["µs"][0] + (1 - r["diag_after_h"]) * rho(r))) for r in msg)
    pre = min(abs(r["reward"] - (kwargs["µs"][0] + (1 - r["diag_before_h"]) * rho(r))) for r in msg)
    checks.ok(g, "reward_uses_post_action_habituation", post <= 1e-12 and pre > 1e-6,
              f"有步数增量的 {len(msg)} 步：奖励 = ms + (1 − 动作后的 h)·ρ，最大偏差 {post:.1e}；若改用动作前的 h，最小偏差也有 {pre:.3g}")
    stay = [r for r in live if r["action"] != 0]
    checks.ok(g, "disengagement_does_not_enter_reward_formula", all(abs(r["reward"] - reference_step(r["diag_before_h"], 0.0, r["diag_before_c_true"], r["action"], r["step"], kwargs)["s_before_zeroing"]) <= 1e-12 for r in stay),
              f"未结束的 {len(stay)} 个发消息的步：把退出风险换成 0 重算，步数不变——退出风险不进入步数公式，只通过结束时置零影响奖励")


# ---------- 图与报告 ----------


def plot_config(path: Path, rows: "list[dict]", title: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(3, 1, figsize=(8, 7.5), sharex=True)
    for name, traj in by_trajectory(rows).items():
        steps = [r["step"] for r in traj]
        x_state = [0] + [s + 1 for s in steps]
        label = name.split("_", 1)[0] + ": " + name.split("_", 1)[1]
        for ax, key in ((axes[0], "h"), (axes[1], "d")):
            ax.plot(x_state, [traj[0][f"diag_before_{key}"]] + [r[f"diag_after_{key}"] for r in traj], marker="o", ms=3, label=label)
        axes[2].plot(steps, [r["reward"] for r in traj], marker="o", ms=3, label=label)
        if traj[-1]["terminated"] or traj[-1]["truncated"]:
            axes[1].plot([x_state[-1]], [traj[-1]["diag_after_d"]], marker="x", ms=10, color="k")
            axes[2].plot([steps[-1]], [traj[-1]["reward"]], marker="x", ms=10, color="k")
    axes[0].set_ylabel("habituation h\n(diagnostic-only)", fontsize=8)
    axes[1].set_ylabel("disengagement risk d\n(diagnostic-only)", fontsize=8)
    axes[2].set_ylabel("reward\n(= step count after action)", fontsize=8)
    axes[0].set_xlabel("number of steps taken (state before step 0 is the initial state)")
    axes[2].set_xlabel("step index (x = env signalled done; reward on that step is set to 0)")
    axes[0].tick_params(labelbottom=True)
    axes[0].legend(fontsize=7, ncol=2)
    for ax in axes:
        ax.grid(alpha=0.3)
    fig.suptitle(title + "\npre-specified action sequences, for understanding the environment only (not a policy comparison)", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def explain(traj: "list[dict]", kwargs: dict, action_text: dict) -> "list[str]":
    """把一条主配置轨迹逐步讲成「动作 → 哪个变量变了 → 为什么是这个奖励」。数值全部取自日志。"""
    lines = []
    for r in traj:
        a, c, h0, h1, d0, d1 = r["action"], r["diag_before_c_true"], r["diag_before_h"], r["diag_after_h"], r["diag_before_d"], r["diag_after_d"]
        done = r["terminated"] or r["truncated"]
        if a == 0:
            what = f"不发消息。习惯化衰减 {h0:.4f} × 0.9 = {h1:.4f}；退出风险不变（{d1:.4f}）；步数只有基线 {kwargs['µs'][c]}"
        elif a == 1:
            what = (f"发通用消息。习惯化 {h0:.4f} + 0.05 = {h1:.4f}；退出风险 {d0:.4f} × 0.9 = {d1:.4f}；"
                    f"步数 = 0.1 + (1 − {h1:.4f}) × 50 = {kwargs['µs'][c] + (1 - h1) * kwargs['ρ1']:.4f}")
        elif a - 2 == c:
            what = (f"发情境 {a - 2} 定制消息，动作前的真实情境正是 {c}（定制正确）。习惯化 {h0:.4f} + 0.05 = {h1:.4f}；退出风险 {d0:.4f} × 0.9 = {d1:.4f}；"
                    f"步数 = 0.1 + (1 − {h1:.4f}) × 200 = {kwargs['µs'][c] + (1 - h1) * kwargs['ρ2']:.4f}")
        else:
            what = (f"发情境 {a - 2} 定制消息，但动作前的真实情境是 {c}（定制错误）。习惯化照样 {h0:.4f} + 0.05 = {h1:.4f}；"
                    f"退出风险 min(1, {d0:.4f} + 0.4) = {d1:.4f}；步数只有基线 0.1")
        tail = f"奖励 {r['reward']:.4f}。" if not done else f"**动作后的退出风险 {d1:.4f} ≥ 阈值 {kwargs['D_threshold']}，环境结束本轮，并把这一步的奖励和步数置为 0（奖励 {r['reward']:.1f}）。**" \
            if "disengagement" in r["termination_cause"] else f"**时间到，环境结束本轮，奖励置为 {r['reward']:.1f}。**"
        nxt = "" if done else f" 随后环境抽出下一步的情境 {r['diag_after_c_true']}（与动作无关）。"
        lines.append(f"- **第 {r['step']} 步**（动作 {a}，{action_text[str(a)]}）：{what}。{tail}{nxt}")
    return lines


def write_report(run_dir: Path, cfg, runs, checks: Checks, extra: dict, ctx: dict) -> None:
    prim, sec = "paper_appendix_c_deterministic", "quickstart_uniform"
    kwargs = cfg["env_configs"][prim]["kwargs"]
    groups = by_trajectory(runs[prim][0])
    status = {c["name"]: c["status"] for c in checks.items}
    detail = {c["name"]: c["detail"] for c in checks.items}
    n_fail = checks.count(FAIL)

    def summary_rows(name):
        out = []
        for traj, s in runs[name][1].items():
            last = by_trajectory(runs[name][0])[traj][-1]
            end = "环境结束：" + last["termination_cause"] if s["stopped"] == "env_done" else "走满预定步数，环境未结束"
            out.append([traj.split("_")[0], cfg["trajectories"][traj]["description"], s["n_steps"], f"{s['return']:.2f}", f"{last['diag_after_h']:.4f}", f"{last['diag_after_d']:.4f}", end])
        return out

    chosen = "C_always_tailored_context0"
    f_rows = extra["time_limit_rows"]
    lines = [
        "# Part 2 · S1 报告：StepCountJITAI 官方环境的运行复现与动力学核查", "",
        f"运行目录：`{rel(run_dir)}`（{ctx['started']}）。规范：`part2_stepcount/docs/S1_SPEC.md`；配置：`part2_stepcount/configs/s1.json`。", "",
        f"**核查结果：{checks.count(PASS)} 项通过，{checks.count(MISMATCH)} 项不一致（代码与论文或与 Gymnasium 约定不同，属于要记录的发现），{n_fail} 项失败。**",
        "本轮只运行官方环境并核查它的行为；没有训练 RL，没有比较策略，没有修改上游代码，没有接 Part 1、WESAD 或硬件。", "",
        "## 1. 用的是什么", "",
        f"- 官方源码：`{cfg['upstream']['url']}`，提交 `{cfg['upstream']['commit']}`，原样放在 `part2_stepcount/upstream/StepCountJITAI/`（工作区无改动，校验值相符；没有打补丁）。详见 `part2_stepcount/docs/UPSTREAM.md`。",
        f"- 独立环境 `part2_stepcount/.venv`：{ctx['versions']}。Part 1 的 `.venv` 没有动。",
        f"- **主配置** `{prim}`：{cfg['env_configs'][prim]['source']}。", f"- **辅配置** `{sec}`：{cfg['env_configs'][sec]['source']}。只用于核查随机源和范围。",
        f"- 上游报告的主配置：`{extra['env_config_printed'][prim]}`", "",
        "## 2. 五条预定轨迹（主配置，种子 0，每条最多 12 步）", "",
        md_table(["轨迹", "动作序列", "步数", "逐步奖励之和", "最后的 h", "最后的 d", "怎样结束"], summary_rows(prim)), "",
        "动作序列在运行前写死，不看任何状态。**这些数字只用于理解环境，不能用来说哪种做法更好**：每条只有十来步、一个种子，而且定制消息对不对取决于随机抽到的情境。",
        "图：`figures/trajectories_paper_appendix_c_deterministic.png`（习惯化、退出风险、奖励）；辅配置的图与日志在同一目录下。",
        "逐步日志：`logs/steps_paper_appendix_c_deterministic.csv`。`obs_` 开头的列是交给智能体的观测；`diag_` 开头的列是环境的完整内部状态，**diagnostic-only**，现实中的控制器拿不到。", "",
        f"## 3. 用一条实际轨迹讲清楚：{chosen.split('_')[0]}（{cfg['trajectories'][chosen]['description']}）", "",
        "初始状态：真实情境 0，习惯化 0.1，退出风险 0.1。参数：εh = 0.05，δd = 0.1，εd = 0.4，ρ2 = 200，基线步数 0.1，退出阈值 0.99。", "",
        *explain(groups[chosen], kwargs, {"0": "不发消息", "1": "通用消息", "2": "情境 0 定制", "3": "情境 1 定制"}), "",
        "从这条轨迹能看到的规律：", "",
        "- 奖励看的是**动作前**的情境：情境是 0 时定制正确，步数高；情境是 1 时定制错误，只有基线 0.1。下一步的情境是动作之后才抽的，与本步奖励无关。",
        "- 习惯化用的是**动作后**的值：每发一次消息 h 加 0.05，当步的步数就按 (1 − h') 打折，所以同样是定制正确，步数一次比一次少。",
        "- 定制错误一次，退出风险加 0.4；定制正确一次只乘 0.9。退出风险达到 0.99 时这一轮结束，结束那一步的奖励被置 0。",
        "- 情境每步独立随机抽取（一半一半），与动作无关——所以「确定性版本」里仍然有随机性。", "",
        "对照（轨迹 A，一直不发）：每步奖励都是基线 0.1，习惯化每步乘 0.9，退出风险不变。轨迹 E（发 4 步通用消息后停止）：前 4 步习惯化上升、奖励逐步下降，停止后习惯化开始衰减、奖励回到 0.1。", "",
        "## 4. 已经实际检查通过的内容", "",
        md_table(["组", "检查项", "结果", "说明"], [[c["group"], c["name"], c["status"], c["detail"]] for c in checks.items if c["status"] == PASS]), "",
        "手算单步（预期值写在规范里，不调用被检查的函数）：", "", md_table(["动作", "h'：手算 / 环境", "d'：手算 / 环境", "奖励：手算 / 环境", "结果"], extra["hand_table"]), "",
        "## 5. 论文与代码不一致、或与 Gymnasium 约定不一致的内容", "",
        "### 5.1 本轮运行实际核对到的", "",
        md_table(["组", "检查项", "说明"], [[c["group"], c["name"], c["detail"]] for c in checks.items if c["status"] == MISMATCH]) if checks.count(MISMATCH) else "无。", "",
        "### 5.2 读代码确认、本轮没有用运行去触发的", "",
        md_table(["#", "论文", "代码", "状态"], [
            ["a", "退出风险「超过」阈值时结束", "`d' >= D_threshold`（含等于）", "默认阈值 0.99 下两种写法结果相同（本轮结束时 d 都是 1.0）。quickstart 第 1.2 节用阈值 1：按论文字面永远不会结束，按代码 d = 1 时结束。未运行该配置"],
            ["b", "结束后「此后的奖励为 0」", "结束当步的奖励也被置 0", "本轮已看到（检查项 `reward_and_step_count_zeroed_on_done`）；论文的表述是否包含当步，无法从文字确定"],
            ["c", "随机版：δh、εh、δd、εd 每轮随机抽取（`a_de` 或各 κ）", "`envs.py` 中没有这部分；只有 H、D、S 的逐步噪声，由一个参数 `chosen_a` 控制", "读代码确认；论文图 1(b) 的设置（a_hd = 0.2、a_de = 0.5）用这份代码无法照搬"],
            ["d", "随机版：步数均值用带噪声的 h_{t+1}", "用不带噪声的均值 ĥ_{t+1}", "读代码确认；辅配置下噪声只有 ±0.5%，本轮没有专门区分"],
            ["e", "未说明初始状态", "固定为 c=0、P=[0.5, 0.5]、L=0、h=0.1、d=0.1、s=0.1；每轮第 0 步的情境总是 0", "本轮每条轨迹的起点都如此"],
            ["f", "步数公式第三种情形为 ms", "定制错误时为 ms + (1 − h')·ρ3，ρ3 默认 0", "默认值下相同"],
            ["g", "—", "quickstart 文字写「εd 默认 0.1」", "代码默认值与论文表 3 都是 0.4；以代码为准"],
            ["h", "—", "`requirements.txt` 只列 gymnasium，实际还需要 numpy、scipy、scikit-learn", "已在独立环境中补齐并记录版本"],
            ["i", "—", "源码把基线步数参数写作 `µs`（U+00B5 微符号）；Python 把标识符规范化后，真正的参数名是 `μs`（U+03BC）。用 `**kwargs` 传 `µs` 会报 TypeError", "本轮第一次运行因此中断（保留在 `outputs/s1/20261203T133455`）；适配代码在传参前把键名按 NFKC 规范化，取值不变"],
        ]), "",
        "## 6. 仍待核实的内容", "",
        "- **许可**：GitHub 仓库没有 LICENSE 文件；PyPI 上的 `StepCountJITAI 0.0.1` 元数据声明 MIT。两者是不是同一份代码没有核对（本轮没有下载 PyPI 包）。源码克隆只留在本机，已用 `part2_stepcount/.gitignore` 排除。",
        "- **论文数值结果**：本轮没有复现任何论文图表（例如图 1(b) 的平均回报），也无法用现有代码照搬其随机参数设置（见 5.2 c）。",
        "- **51 步是不是作者的本意**：代码如此，论文写 50 天。按代码一轮最多有 50 个非零奖励，所以对「回报」的影响只是多一次不计分的交互；是否有意未知。",
        f"- **随机版的细节**：`rng0` 与 `rng1` 同种子起点；Gamma 抽样在不同动作序列下消耗的随机数个数是否一致，没有核查。辅配置只跑了 {len(runs[sec][0])} 步。",
        f"- **随机版的基线步数**：本轮看到 {extra['stochastic_baseline']['n']} 个只有基线步数的步里 {extra['stochastic_baseline']['n_below_1e-6']} 个几乎为 0（见检查项说明）。按公式它的长期均值仍应是 0.1（靠极少数很大的值撑起来），这一点本轮没有用大样本核实。",
        "- **β 分布版本**（`b_using_uniform=False`）、其他 σ、其他观测组合（如 `['L','H','D']`）、`b_add_time_inhomogeneous=True`、`b_gymnasium=False`：都没有运行。",
        "- **与减压任务的对应关系**：论文说情境可以表示「有压力 / 无压力」，但这个环境的奖励是步数，情境每步独立抽取，没有任何生理信号。它能不能、该怎样改编，不在本轮范围内，这里不作任何推断。", "",
        "## 7. 复现", "", "```bash",
        "sh part2_stepcount/scripts/fetch_upstream.sh                                   # 仅当 upstream/StepCountJITAI 不存在时需要",
        "part2_stepcount/.venv/bin/python part2_stepcount/scripts/s1_run.py             # 运行五条轨迹并核查",
        "part2_stepcount/.venv/bin/python -m pytest -q part2_stepcount/tests            # 参考实现与适配代码的单元测试", "```", "",
        f"时间上限的核查轨迹 F（一直不发，直到环境结束）：共 {len(f_rows)} 步，日志 `logs/time_limit_check.csv`；同一环境两轮的日志 `logs/second_episode_check.csv`。",
        "全部检查项（含说明）：`CHECKS.md`、`checks.json`。依赖清单：`pip_freeze.txt`。",
    ]
    (run_dir / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (run_dir / "CHECKS.md").write_text("# S1 自动检查结果\n\n" + f"{checks.count(PASS)} 项通过，{checks.count(MISMATCH)} 项不一致，{n_fail} 项失败。\n\n"
                                       "- **通过**：与规范对代码的理解一致。\n- **不一致**：代码与论文或与 Gymnasium 约定不同，是要记录的发现，不是本轮的运行错误。\n- **失败**：与规范的理解不符，需要解释。\n\n"
                                       + md_table(["组", "检查项", "结果", "说明"], [[c["group"], c["name"], c["status"] if c["status"] == PASS else f"**{c['status']}**", c["detail"]] for c in checks.items]) + "\n", encoding="utf-8")


def pipeline(run_dir: Path, cfg: dict, ctx: dict) -> Checks:
    checks, extra = Checks(), {}
    upstream = verify_upstream(cfg["upstream"])
    ctx["upstream"] = upstream
    checks.ok("0 上游", "upstream_is_the_pinned_unmodified_commit", upstream["commit_matches"] and upstream["worktree_clean"] and upstream["sha256_matches"],
              f"上游目录的 HEAD 为 `{upstream['head']}`，与固定提交相同 = {upstream['commit_matches']}；工作区无改动 = {upstream['worktree_clean']}；5 个文件的 SHA-256 与配置相同 = {upstream['sha256_matches']}")
    if checks.count(FAIL):
        return checks
    cls = import_env_class(cfg["upstream"])
    (run_dir / "logs").mkdir()
    (run_dir / "figures").mkdir()
    runs, extra["env_config_printed"] = {}, {}
    for name, env_cfg in cfg["env_configs"].items():
        runs[name] = run_all(cls, cfg, name)
        write_csv(run_dir / "logs" / f"steps_{name}.csv", runs[name][0])
        extra["env_config_printed"][name] = ", ".join(f"{k}={v}" for k, v in make_env(cls, env_cfg["kwargs"]).config.items())
        plot_config(run_dir / "figures" / f"trajectories_{name}.png", runs[name][0], f"StepCountJITAI @ {cfg['upstream']['commit'][:7]} - {name} (seed {env_cfg['kwargs']['seed']})")
    tl = cfg["time_limit_check"]
    env = make_env(cls, cfg["env_configs"]["paper_appendix_c_deterministic"]["kwargs"])
    extra["time_limit_rows"], _ = run_trajectory(env, [tl["action"]] * tl["safety_cap_steps"], {"trajectory": tl["name"], "config": "paper_appendix_c_deterministic", "seed": env.seed, "episode": 0}, ["C", "H", "D"])
    write_csv(run_dir / "logs" / "time_limit_check.csv", extra["time_limit_rows"])

    check_interface(cls, cfg, checks)
    check_reproducibility(cls, cfg, runs, checks)
    check_random_sources(cls, cfg, runs, checks, extra)
    write_csv(run_dir / "logs" / "second_episode_check.csv", extra["second_episode_rows"])
    check_hand_computed(cls, cfg, runs, checks, extra)
    check_returns(run_dir, runs, checks)
    check_termination(cfg, runs, checks, extra)
    check_ranges(cls, cfg, runs, checks, extra)
    check_reward_timing(cfg, runs, checks)
    write_json(run_dir / "checks.json", checks.items)
    ctx["summaries"] = {name: s for name, (_r, s) in runs.items()}
    write_report(run_dir, cfg, runs, checks, extra, ctx)
    return checks


def main() -> int:
    cfg = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    started = datetime.now().astimezone()
    run_dir = PART2_ROOT / "outputs" / "s1" / f"{started:%Y%m%dT%H%M%S}"
    run_dir.mkdir(parents=True, exist_ok=False)
    import gymnasium
    import scipy
    import sklearn

    versions = {"python": platform.python_version(), "gymnasium": gymnasium.__version__, "numpy": np.__version__, "scipy": scipy.__version__, "scikit-learn": sklearn.__version__}
    ctx = {"started": started.isoformat(timespec="seconds"), "versions": versions}
    shutil.copy2(CONFIG_PATH, run_dir / "s1_config_snapshot.json")
    shutil.copy2(PART2_ROOT / "docs" / "S1_SPEC.md", run_dir / "S1_SPEC_snapshot.md")
    (run_dir / "pip_freeze.txt").write_text(subprocess.run([sys.executable, "-m", "pip", "freeze"], capture_output=True, text=True, check=False).stdout, encoding="utf-8")
    sources = ["scripts/s1_run.py", "src/s1_stepcount/recorder.py", "src/s1_stepcount/reference.py", "src/s1_stepcount/upstream.py", "configs/s1.json", "docs/S1_SPEC.md", "upstream/SHA256SUMS"]
    run_info = {"stage": "Part 2 S1: StepCountJITAI run reproduction and dynamics check", "status": "running", "command": [Path(sys.executable).name, *sys.argv], "started_at": ctx["started"],
                "versions": versions, "python_executable": sys.executable, "source_sha256": {n: sha256_of_file(PART2_ROOT / n) for n in sources},
                "trains_rl": False, "modifies_upstream": False, "uses_part1_or_wesad": False}
    write_json(run_dir / "run_info.json", run_info)
    error, checks = None, None
    try:
        checks = pipeline(run_dir, cfg, ctx)
    except Exception:  # noqa: BLE001 - 失败原因写入运行目录
        error = traceback.format_exc()
        print(error, file=sys.stderr)
    counts = {s: checks.count(s) for s in (PASS, MISMATCH, FAIL)} if checks else None
    passed = error is None and checks is not None and checks.count(FAIL) == 0
    run_info.update({"status": "passed" if passed else "failed", "finished_at": datetime.now().astimezone().isoformat(timespec="seconds"), "traceback": error,
                     "upstream": ctx.get("upstream"), "check_counts": counts, "failed_checks": [c for c in checks.items if c["status"] == FAIL] if checks else None,
                     "trajectory_summaries": ctx.get("summaries")})
    write_json(run_dir / "run_info.json", run_info)
    print(f"[核查] {counts}")
    print(f"[结果] {'完成，无失败项' if passed else '有失败项或流程中断'}")
    print(f"[输出] {rel(run_dir)}")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
