"""训练与评估循环（docs/S2_SPEC.md 第 6、7 节）。"""

from __future__ import annotations

import time

import numpy as np

from s2_stepcount.policies import LinearThompsonSampling
from s2_stepcount.views import FEATURE_NAMES


def train_ts(env, cfg: dict, policy_seed: int, env_seed: int, n_steps: int) -> "tuple[LinearThompsonSampling, dict]":
    """TS 在线训练：恰好 n_steps 次环境 step；每步抽样选动作，只用该动作的即时（缩放后）奖励更新。"""
    policy = LinearThompsonSampling(len(FEATURE_NAMES), cfg["ts"]["prior_precision_lambda"], cfg["ts"]["noise_sigma"], policy_seed)
    started = time.perf_counter()
    obs, _ = env.reset(seed=env_seed)  # 只在开头给一次种子；之后的 reset 不给种子，随机流继续
    for _ in range(n_steps):
        action = policy.sample_action(obs)
        next_obs, reward, terminated, _truncated, _info = env.step(action)
        policy.update(obs, action, reward)  # 不使用 next_obs
        obs = env.reset()[0] if terminated else next_obs
    return policy, {"env_steps": n_steps, "updates": int(policy.n_updates.sum()), "updates_per_action": policy.n_updates.tolist(), "seconds": time.perf_counter() - started}


def build_dqn(env, cfg: dict, seed: int):
    import torch
    from stable_baselines3 import DQN

    d = cfg["dqn"]
    torch.set_num_threads(d["torch_threads"])
    return DQN(d["policy"], env, learning_rate=d["learning_rate"], buffer_size=d["buffer_size"], learning_starts=d["learning_starts"], batch_size=d["batch_size"], tau=d["tau"],
               gamma=d["gamma"], train_freq=d["train_freq"], gradient_steps=d["gradient_steps"], target_update_interval=d["target_update_interval"],
               exploration_fraction=d["exploration_fraction"], exploration_initial_eps=d["exploration_initial_eps"], exploration_final_eps=d["exploration_final_eps"],
               max_grad_norm=d["max_grad_norm"], policy_kwargs={"net_arch": list(d["net_arch"])}, seed=seed, device=d["device"], verbose=0)


def train_dqn(env, cfg: dict, seed: int, env_seed: int, n_steps: int):
    """SB3 标准 DQN：恰好 n_steps 次环境 step。训练环境的种子与 DQN 自己的种子分开设置。"""
    from s2_stepcount.policies import dqn_fingerprint

    model = build_dqn(env, cfg, seed)
    initial = dqn_fingerprint(model)
    model.get_env().seed(env_seed)  # 第一次 reset 用训练环境种子；之后 SB3 的自动 reset 不给种子
    started = time.perf_counter()
    model.learn(total_timesteps=n_steps, log_interval=None)
    buffer = model.replay_buffer
    filled = buffer.buffer_size if buffer.full else buffer.pos
    stats = {"env_steps": int(model.num_timesteps), "updates": int(model._n_updates), "seconds": time.perf_counter() - started,
             "buffer_transitions": int(filled), "buffer_dones": int(buffer.dones[:filled].sum()), "buffer_timeouts": int(buffer.timeouts[:filled].sum()),
             "final_exploration_rate": float(model.exploration_rate),
             "parameters_changed_by_training": dqn_fingerprint(model) != initial}
    return model, stats


def evaluate(policy, env, seeds: "list[int]") -> "list[dict]":
    """冻结的策略在给定种子的评估 episode 上各跑一轮。每轮走到 terminated 为止；结束后不再 step，也不重开补齐。"""
    episodes = []
    for episode, seed in enumerate(seeds):
        obs, _ = env.reset(seed=seed)
        total, steps, counts, contexts, terminated, info = 0.0, 0, [0, 0, 0, 0], [], False, {}
        while not terminated:
            contexts.append(int(obs[0]))
            action = policy.act(obs)
            obs, _reward, terminated, truncated, info = env.step(action)
            if truncated:
                raise RuntimeError("评估中出现 truncated：按规范不应发生")
            total += info["reward_raw"]
            steps += 1
            counts[action] += 1
        episodes.append({"episode": episode, "env_seed": seed, "return_raw": total, "steps": steps, "n_action_0": counts[0], "n_action_1": counts[1], "n_action_2": counts[2],
                         "n_action_3": counts[3], "n_messages": steps - counts[0], "disengaged": "disengagement" in info["termination_reasons"],
                         "termination_reasons": "+".join(info["termination_reasons"]), "final_H": float(obs[1]), "final_D": float(obs[2]), "contexts": contexts})
    return episodes


def seed_list(rule: dict, r: int, n: int = 1) -> "list[int]":
    """把登记的种子规则 {base, per_repeat, per_episode} 展开：base + per_repeat·r + per_episode·e。"""
    return [int(rule["base"] + rule.get("per_repeat", 0) * r + rule.get("per_episode", 0) * e) for e in range(n)]


def paired_stats(a: np.ndarray, b: np.ndarray, t_crit: float) -> dict:
    """同一重复内相减的配对差：均值、标准差、95% 区间（t 分布）。统计单位是独立训练重复。"""
    diff = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    n = len(diff)
    sd = float(np.std(diff, ddof=1)) if n > 1 else float("nan")
    half = t_crit * sd / np.sqrt(n) if n > 1 else float("nan")
    return {"n": n, "mean": float(np.mean(diff)), "sd": sd, "ci95_low": float(np.mean(diff) - half), "ci95_high": float(np.mean(diff) + half),
            "n_positive": int(np.sum(diff > 0)), "min": float(np.min(diff)), "max": float(np.max(diff))}
