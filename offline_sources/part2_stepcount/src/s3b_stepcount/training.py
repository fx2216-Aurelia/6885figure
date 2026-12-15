"""S3B：一个观测条件的训练与冻结评估（docs/S3B_SPEC.md 第 5、6 节）。可在独立进程中运行。

DQN 直接调用 S2 的 train_dqn（输入维数取自环境的观测空间）。S2 的 train_ts 把特征维数写死为 5，
所以这里另写一个逐行对应的 train_ts_view：维数取自观测空间，其余完全相同。每个条件都从头训练，不加载任何旧权重。
"""

from __future__ import annotations

import time
from pathlib import Path

from s2_stepcount.policies import DQNGreedyPolicy, LinearThompsonSampling, NoReminderPolicy, RandomPolicy, dqn_fingerprint
from s2_stepcount.runner import train_dqn
from s3_stepcount.evaluation import run_episodes, score_episodes
from s3_stepcount.experiment import write_rows
from s3b_stepcount.views import LOG_FIELDS, make_env


def train_ts_view(env, cfg: dict, policy_seed: int, env_seed: int, n_steps: int):
    """TS 在线训练，恰好 n_steps 次环境 step。与 S2 的 train_ts 逐行对应，只有特征维数来自 env.observation_space。"""
    policy = LinearThompsonSampling(env.observation_space.shape[0], cfg["ts"]["prior_precision_lambda"], cfg["ts"]["noise_sigma"], policy_seed)
    started = time.perf_counter()
    obs, _ = env.reset(seed=env_seed)
    for _ in range(n_steps):
        action = policy.sample_action(obs)
        next_obs, reward, terminated, _truncated, _info = env.step(action)
        policy.update(obs, action, reward)
        obs = env.reset()[0] if terminated else next_obs
    return policy, {"env_steps": n_steps, "updates": int(policy.n_updates.sum()), "seconds": time.perf_counter() - started}


def count_parameters(model) -> int:
    return int(sum(p.numel() for p in model.q_net.parameters()))


def run_condition(task: dict) -> dict:
    from s1_stepcount.upstream import import_env_class
    from stable_baselines3 import DQN

    cfg, condition, run_dir, n_train = task["cfg"], task["condition"], Path(task["run_dir"]), task["train_steps"]
    cls = import_env_class(cfg["upstream"])
    ckpt = run_dir / "checkpoints" / condition
    ckpt.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    episodes, training, eval_rows = [], [], []
    flags = {"budget_ok": True, "buffer_ok": True, "changed_ok": True, "frozen_ok": True, "shape_ok": True}
    n_features = len(cfg["conditions"][condition]["features"])
    for plan in task["repeats"]:
        r = plan["repeat"]
        env = make_env(cls, cfg, plan["train_env_seed"], condition, "train", "ts", r)
        ts, ts_stats = train_ts_view(env, cfg, plan["ts_policy_seed"], plan["train_env_seed"], n_train)
        write_rows(run_dir / "logs" / f"train_{condition}_ts_r{r}.csv.gz", env.rows, LOG_FIELDS)
        ts.save(ckpt / f"ts_r{r}.npz")
        ts_rows = env.rows
        env = make_env(cls, cfg, plan["train_env_seed"], condition, "train", "dqn", r)
        model, dqn_stats = train_dqn(env, cfg, plan["dqn_seed"], plan["train_env_seed"], n_train)
        write_rows(run_dir / "logs" / f"train_{condition}_dqn_r{r}.csv.gz", env.rows, LOG_FIELDS)
        model.save(ckpt / f"dqn_r{r}.zip")
        dqn_rows = env.rows
        flags["shape_ok"] &= ts.dim == n_features + 1 and model.observation_space.shape == (n_features,) and count_parameters(model) == cfg["expected_model_sizes"]["dqn_q_net_parameters"][condition]
        for name, rows, stats in (("ts", ts_rows, ts_stats), ("dqn", dqn_rows, dqn_stats)):
            flags["budget_ok"] &= len(rows) == n_train == stats["env_steps"] and {x["env_seed"] for x in rows} == {plan["train_env_seed"]} and not any(x["truncated"] for x in rows)
            training.append({"condition": condition, "repeat": r, "learner": name, **stats, "completed_episodes": sum(1 for x in rows if x["terminated"]),
                             "true_context_head": "".join(str(x["diag_next_true_C"]) for x in rows[:300]),
                             "episode_returns": [(i + 1, x["cumulative_reward_raw"]) for i, x in enumerate(rows) if x["terminated"]]})
        flags["buffer_ok"] &= dqn_stats["buffer_transitions"] == n_train and dqn_stats["buffer_timeouts"] == 0 and dqn_stats["buffer_dones"] == sum(1 for x in dqn_rows if x["terminated"])
        flags["changed_ok"] &= dqn_stats["parameters_changed_by_training"] and ts_stats["updates"] == n_train
        ts_frozen = LinearThompsonSampling.load(ckpt / f"ts_r{r}.npz")
        dqn_frozen = DQN.load(ckpt / f"dqn_r{r}.zip", device="cpu")
        before = (ts_frozen.fingerprint(), dqn_fingerprint(dqn_frozen))
        flags["frozen_ok"] &= before == (ts.fingerprint(), dqn_fingerprint(model)) and dqn_frozen.get_env() is None
        policies = {"no_reminder": NoReminderPolicy(), "random": RandomPolicy(plan["random_policy_seed"]), "ts_greedy": ts_frozen, "dqn_greedy": DQNGreedyPolicy(dqn_frozen)}
        for method in cfg["methods"]:
            env = make_env(cls, cfg, 0, condition, "eval", method, r)
            run_episodes(policies[method], env, plan["eval_env_seeds"])
            for ep in score_episodes(env.rows):
                episodes.append({"condition": condition, "repeat": r, "method": method, **ep})
            eval_rows += env.rows
        flags["frozen_ok"] &= before == (ts_frozen.fingerprint(), dqn_fingerprint(dqn_frozen))
        training[-2]["checkpoint_fingerprint"], training[-1]["checkpoint_fingerprint"] = before
        training[-1]["q_net_parameters"] = count_parameters(model)
    write_rows(run_dir / "logs" / f"eval_{condition}.csv.gz", eval_rows, LOG_FIELDS)
    return {"condition": condition, "episodes": episodes, "training": training, "flags": flags, "seconds": time.perf_counter() - started}
