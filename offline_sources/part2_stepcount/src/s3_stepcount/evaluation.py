"""S3A 的冻结评估与事后评分（docs/S3A_SPEC.md 第 6、9 节）。「定制是否正确」只用诊断真值判断，不用观测取整。"""

from __future__ import annotations

import numpy as np


def run_episodes(policy, env, seeds: "list[int]") -> None:
    """冻结的策略在给定种子上各跑一轮，走到 terminated 为止；结束后不再 step，也不重开补齐。策略只拿到观测。"""
    for seed in seeds:
        obs, _ = env.reset(seed=seed)
        terminated = False
        while not terminated:
            obs, _reward, terminated, truncated, _info = env.step(policy.act(obs))
            if truncated:
                raise RuntimeError("评估中出现 truncated：按规范不应发生")


def score_episodes(rows: "list[dict]") -> "list[dict]":
    """由逐步日志（含诊断真值）汇总每个 episode。匹配率的分母是实际发出的定制消息数；没有定制消息时为 None（不适用）。"""
    by_episode: "dict[int, list[dict]]" = {}
    for r in rows:
        by_episode.setdefault(r["episode"], []).append(r)
    out = []
    for episode, steps in sorted(by_episode.items()):
        actions = [s["action"] for s in steps]
        tailored = [s for s in steps if s["action"] >= 2]
        correct = sum(1 for s in tailored if s["action"] - 2 == s["diag_true_C"])
        last = steps[-1]
        if not last["terminated"]:
            raise RuntimeError("评估 episode 没有走到 terminated")
        n = len(steps)
        out.append({"episode": episode, "env_seed": last["env_seed"], "return_raw": float(sum(s["reward_raw"] for s in steps)), "steps": n,
                    "n_action_0": actions.count(0), "n_action_1": actions.count(1), "n_action_2": actions.count(2), "n_action_3": actions.count(3),
                    "n_messages": n - actions.count(0), "message_share_while_alive": (n - actions.count(0)) / n,
                    "n_tailored": len(tailored), "n_tailored_correct": correct, "n_tailored_wrong": len(tailored) - correct,
                    "disengaged": "disengagement" in last["termination_reasons"], "termination_reasons": last["termination_reasons"],
                    "true_contexts": "".join(str(s["diag_true_C"]) for s in steps)})
    return out


def observation_quality(p: np.ndarray, c: np.ndarray, n_bins: int) -> dict:
    """P 作为「情境为 1」的概率的质量：阈值 0.5 的错误率、Brier 分数、等宽分箱的可靠性表。"""
    p, c = np.asarray(p, dtype=float), np.asarray(c, dtype=int)
    predicted = (p > 0.5).astype(int)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    index = np.minimum((p * n_bins).astype(int), n_bins - 1)
    bins = [{"range": f"[{edges[k]:.1f}, {edges[k + 1]:.1f}{']' if k == n_bins - 1 else ')'}", "n": int(np.sum(index == k)),
             "mean_P": float(p[index == k].mean()) if np.any(index == k) else None, "share_true_C1": float(c[index == k].mean()) if np.any(index == k) else None} for k in range(n_bins)]
    return {"n": int(len(p)), "error_rate_at_0.5": float(np.mean(predicted != c)), "n_errors": int(np.sum(predicted != c)), "brier": float(np.mean((p - c) ** 2)),
            "share_exactly_0.5": float(np.mean(p == 0.5)), "mean_P_when_C1": float(p[c == 1].mean()), "mean_P_when_C0": float(p[c == 0].mean()),
            "share_within_0.1_of_0_or_1": float(np.mean((p < 0.1) | (p > 0.9))), "reliability_bins": bins}
