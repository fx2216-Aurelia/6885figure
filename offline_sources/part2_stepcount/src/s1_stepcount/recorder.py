"""按预先写死的动作序列驱动环境，并逐步记录。适配只发生在环境外面：读取状态、把观测转成数组，不改变环境行为。

带 diag_ 前缀的列是环境的完整内部状态，diagnostic-only：只用于核查环境，现实中的控制器拿不到。
"""

from __future__ import annotations

import json

import numpy as np

STATE_FIELDS = ("c_true", "p0", "p1", "c_infer", "h", "d", "z", "w", "s")


def action_sequence(spec: dict, n_steps: int) -> "list[int]":
    """由配置生成动作序列。只依赖步序号，不看任何状态。"""
    if spec["actions"] == "constant":
        return [int(spec["action"])] * n_steps
    if spec["actions"] == "prefix_then":
        return [int(spec["prefix_action"]) if t < spec["prefix_steps"] else int(spec["then_action"]) for t in range(n_steps)]
    raise ValueError(f"未知的动作序列类型：{spec['actions']}")


def snapshot(env) -> dict:
    """读出环境的完整内部状态（diagnostic-only）。通过上游公开的 get_current_state() 读取，不改动它。"""
    state = np.asarray(env.get_current_state(), dtype=np.float64)
    c = env.C
    return {"c_true": int(state[0]), "p0": float(state[1]), "p1": float(state[2]), "c_infer": int(state[c + 1]), "h": float(state[c + 2]),
            "d": float(state[c + 3]), "z": int(state[c + 4]), "w": int(state[c + 5]), "s": float(state[c + 6])}


def termination_cause(d_after: float, step_index: int, env) -> str:
    """按上游 step() 末尾的两个条件判定结束原因（由动作后的 d 和步序号得出，不读 info）。"""
    causes = []
    if d_after >= env.D_threshold:
        causes.append("disengagement")
    if step_index >= env.max_episode_length:
        causes.append("time_limit")
    return "+".join(causes)


def run_trajectory(env, actions: "list[int]", meta: dict, obs_names: "list[str]", reset_first: bool = True) -> "tuple[list[dict], dict]":
    """运行一条轨迹，遇到 terminated 或 truncated 立即停止。返回 (逐步记录, 汇总)。

    env 应是刚构造的（上游在构造函数里已经 reset 过一次）；reset_first 为真时再显式调用一次 reset()，取它返回的观测。
    """
    if reset_first:
        obs, _info = env.reset()
    else:
        obs = env.obs
    rows, total, stopped = [], 0.0, "action_sequence_exhausted_without_env_done"
    for t, action in enumerate(actions):
        before = snapshot(env)
        obs_before = [float(v) for v in obs]
        obs, reward, terminated, truncated, info = env.step(action)
        after = snapshot(env)
        obs_after = [float(v) for v in obs]
        total += float(reward)
        cause = termination_cause(after["d"], t, env)
        row = {**meta, "step": t}
        row.update({f"obs_before_{n}": v for n, v in zip(obs_names, obs_before)})
        row.update({f"diag_before_{k}": before[k] for k in STATE_FIELDS})
        row.update({"action": int(action), "reward": float(reward)})
        row.update({f"obs_after_{n}": v for n, v in zip(obs_names, obs_after)})
        row.update({f"diag_after_{k}": after[k] for k in STATE_FIELDS})
        row.update({"terminated": bool(terminated), "truncated": bool(truncated), "info": json.dumps(info, ensure_ascii=False),
                    "termination_cause": cause, "cumulative_reward": total})
        rows.append(row)
        if terminated or truncated:
            stopped = "env_done"
            break
    return rows, {"n_steps": len(rows), "return": total, "stopped": stopped, "n_step_calls": len(rows)}
