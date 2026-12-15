"""S3A：一个观测条件的训练与冻结评估（docs/S3A_SPEC.md 第 5、6 节）。可在独立进程中运行；各条件互不共享状态。

TS、DQN 的实现与训练循环直接调用 S2 的代码（只读导入）；每个条件、每个重复都重新初始化，不加载 S2 的权重。
"""

from __future__ import annotations

import csv
import gzip
import time
from pathlib import Path

from s2_stepcount.policies import DQNGreedyPolicy, LinearThompsonSampling, NoReminderPolicy, RandomPolicy, dqn_fingerprint
from s2_stepcount.runner import train_dqn, train_ts
from s3_stepcount.evaluation import run_episodes, score_episodes
from s3_stepcount.views import LOG_FIELDS, condition_kwargs, make_env


def write_rows(path: Path, rows: "list[dict]", fields) -> None:
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "wt", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(fields), extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def run_condition(task: dict) -> dict:
    """训练 TS 与 DQN（各 n_train 步），保存检查点与日志，再用冻结的四种策略评估。返回汇总（不含逐步日志）。"""
    from s1_stepcount.upstream import import_env_class
    from stable_baselines3 import DQN

    cfg, condition, run_dir, phase = task["cfg"], task["condition"], Path(task["run_dir"]), task["phase"]
    cls = import_env_class(cfg["upstream"])
    kwargs, view, scale, n_train = condition_kwargs(cfg, condition), cfg["conditions"][condition]["context_view"], cfg["reward_scale"], task["train_steps"]
    ckpt = run_dir / "checkpoints" / condition
    ckpt.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    episodes, training, eval_rows = [], [], []
    flags = {"budget_ok": True, "buffer_ok": True, "changed_ok": True, "frozen_ok": True}
    for plan in task["repeats"]:
        r = plan["repeat"]
        env = make_env(cls, kwargs, plan["train_env_seed"], view, scale, "train", condition, "ts", r)
        ts, ts_stats = train_ts(env, cfg, plan["ts_policy_seed"], plan["train_env_seed"], n_train)
        write_rows(run_dir / "logs" / f"train_{condition}_ts_r{r}.csv.gz", env.rows, LOG_FIELDS)
        ts.save(ckpt / f"ts_r{r}.npz")
        ts_rows = env.rows
        env = make_env(cls, kwargs, plan["train_env_seed"], view, scale, "train", condition, "dqn", r)
        model, dqn_stats = train_dqn(env, cfg, plan["dqn_seed"], plan["train_env_seed"], n_train)
        write_rows(run_dir / "logs" / f"train_{condition}_dqn_r{r}.csv.gz", env.rows, LOG_FIELDS)
        model.save(ckpt / f"dqn_r{r}.zip")
        dqn_rows = env.rows
        for name, rows, stats in (("ts", ts_rows, ts_stats), ("dqn", dqn_rows, dqn_stats)):
            flags["budget_ok"] &= len(rows) == n_train == stats["env_steps"] and {x["env_seed"] for x in rows} == {plan["train_env_seed"]} and not any(x["truncated"] for x in rows)
            training.append({"condition": condition, "repeat": r, "learner": name, **{k: v for k, v in stats.items() if k != "updates_per_action"},
                             "completed_episodes": sum(1 for x in rows if x["terminated"]), "true_context_head": "".join(str(x["diag_next_true_C"]) for x in rows[:300]),
                             "episode_returns": [(i + 1, x["cumulative_reward_raw"]) for i, x in enumerate(rows) if x["terminated"]]})
        flags["buffer_ok"] &= dqn_stats["buffer_transitions"] == n_train and dqn_stats["buffer_timeouts"] == 0 and dqn_stats["buffer_dones"] == sum(1 for x in dqn_rows if x["terminated"])
        flags["changed_ok"] &= dqn_stats["parameters_changed_by_training"] and ts_stats["updates"] == n_train
        # 冻结评估：从检查点重新加载（DQN 不带环境）
        ts_frozen = LinearThompsonSampling.load(ckpt / f"ts_r{r}.npz")
        dqn_frozen = DQN.load(ckpt / f"dqn_r{r}.zip", device="cpu")
        before = (ts_frozen.fingerprint(), dqn_fingerprint(dqn_frozen))
        flags["frozen_ok"] &= before == (ts.fingerprint(), dqn_fingerprint(model)) and dqn_frozen.get_env() is None
        policies = {"no_reminder": NoReminderPolicy(), "random": RandomPolicy(plan["random_policy_seed"]), "ts_greedy": ts_frozen, "dqn_greedy": DQNGreedyPolicy(dqn_frozen)}
        for method in cfg["methods"]:
            env = make_env(cls, kwargs, 0, view, scale, "eval", condition, method, r)
            run_episodes(policies[method], env, plan["eval_env_seeds"])
            for ep in score_episodes(env.rows):
                episodes.append({"condition": condition, "repeat": r, "method": method, **ep})
            eval_rows += env.rows
        flags["frozen_ok"] &= before == (ts_frozen.fingerprint(), dqn_fingerprint(dqn_frozen))
        training[-2]["checkpoint_fingerprint"], training[-1]["checkpoint_fingerprint"] = before
    write_rows(run_dir / "logs" / f"eval_{condition}.csv.gz", eval_rows, LOG_FIELDS)
    return {"condition": condition, "episodes": episodes, "training": training, "flags": flags, "seconds": time.perf_counter() - started, "n_eval_rows": len(eval_rows)}
