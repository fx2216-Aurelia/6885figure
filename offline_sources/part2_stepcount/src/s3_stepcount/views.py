"""S3A 的包装与日志：共同特征和奖励缩放沿用 S2（只读导入）；日志另写，增加诊断真值列（docs/S3A_SPEC.md 第 4 节）。"""

from __future__ import annotations

import gymnasium as gym

from s2_stepcount.views import LearningView  # 特征 [u, H, D, tau, u·H] 与奖励 ÷ 100：对第一维是 C 还是 P 都同样适用
from s3_stepcount.adapter import ContextObsAdapter

FEATURES = ("u", "H", "D", "tau", "uH")
LOG_FIELDS = ("phase", "condition", "method", "repeat", "env_seed", "episode", "step", *(f"obs_{n}" for n in FEATURES), "diag_true_C", "diag_P", "action", "reward_raw", "reward_learning",
              *(f"next_{n}" for n in FEATURES), "diag_next_true_C", "terminated", "truncated", "termination_reasons", "cumulative_reward_raw")


class DiagnosticLogger(gym.Wrapper):
    """最外层的逐步记录。策略观测来自 step/reset 的返回值；诊断真值另从适配器的 diagnostic() 读取，只写日志。

    记录器不改变任何返回值：把诊断关掉或篡改，只会改变日志里的 diag_ 列。
    """

    def __init__(self, env, phase: str, condition: str, method: str, repeat: int):
        super().__init__(env)
        self.meta = {"phase": phase, "condition": condition, "method": method, "repeat": repeat}
        self.rows: "list[dict]" = []
        self.episode, self._step, self._total, self._obs, self._seed, self._truth = -1, 0, 0.0, None, None, None

    def _diag(self) -> dict:
        return self.env.unwrapped.diagnostic() or {"true_C": None, "P": None}

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self.episode, self._step, self._total, self._obs, self._seed, self._truth = self.episode + 1, 0, 0.0, obs, info["upstream_seed"], self._diag()
        return obs, info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        truth_after = self._diag()
        self._total += info["reward_raw"]
        row = {**self.meta, "env_seed": self._seed, "episode": self.episode, "step": self._step}
        row.update({f"obs_{n}": float(v) for n, v in zip(FEATURES, self._obs)})
        row.update(diag_true_C=self._truth["true_C"], diag_P=self._truth["P"], action=int(action), reward_raw=info["reward_raw"], reward_learning=reward)
        row.update({f"next_{n}": float(v) for n, v in zip(FEATURES, obs)})
        row.update(diag_next_true_C=truth_after["true_C"], terminated=bool(terminated), truncated=bool(truncated), termination_reasons="+".join(info["termination_reasons"]),
                   cumulative_reward_raw=self._total)
        self.rows.append(row)
        self._step, self._obs, self._truth = self._step + 1, obs, truth_after
        return obs, reward, terminated, truncated, info


def make_env(upstream_cls, env_kwargs: dict, seed: int, context_view: str, reward_scale: float, phase: str, condition: str, method: str, repeat: int, diagnostics: str = "on") -> DiagnosticLogger:
    return DiagnosticLogger(LearningView(ContextObsAdapter(upstream_cls, env_kwargs, seed, context_view, diagnostics), reward_scale), phase, condition, method, repeat)


def condition_kwargs(cfg: dict, condition: str) -> dict:
    """某个条件的上游构造参数：S2 的主配置 + 该条件的 sigma。"""
    return {**cfg["env"]["kwargs_without_sigma"], "sigma": cfg["conditions"][condition]["sigma"]}
