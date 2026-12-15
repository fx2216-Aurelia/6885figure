"""共同输入特征、奖励缩放和逐步日志（docs/S2_SPEC.md 第 4、5、9 节）。所有方法经过同一套包装。"""

from __future__ import annotations

import gymnasium as gym
import numpy as np
from gymnasium import spaces

FEATURE_NAMES = ("C", "H", "D", "tau", "CxH")
LOG_FIELDS = ("phase", "method", "repeat", "env_seed", "episode", "step", *(f"obs_{n}" for n in FEATURE_NAMES), "action", "reward_raw", "reward_learning",
              *(f"next_{n}" for n in FEATURE_NAMES), "terminated", "truncated", "termination_reasons", "cumulative_reward_raw")


def features(adapter_obs: np.ndarray) -> np.ndarray:
    """[C, H, D, tau] → [C, H, D, tau, C·H]（float32）。只用观测本身。"""
    c, h, d, tau = (np.float32(v) for v in adapter_obs)
    return np.array([c, h, d, tau, c * h], dtype=np.float32)


class LearningView(gym.Wrapper):
    """把观测换成共同特征，把奖励按固定比例缩放（原始奖励放在 info["reward_raw"]）。不裁剪。"""

    def __init__(self, env, reward_scale: float):
        super().__init__(env)
        self.reward_scale = float(reward_scale)
        self.observation_space = spaces.Box(low=0.0, high=1.0, shape=(len(FEATURE_NAMES),), dtype=np.float32)

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        return features(obs), info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        info = {**info, "reward_raw": reward}
        return features(obs), reward / self.reward_scale, terminated, truncated, info


class StepLogger(gym.Wrapper):
    """在最外层逐步记录。只记录，不改变任何返回值；策略看不到这里的内容。"""

    def __init__(self, env, phase: str, method: str, repeat: int):
        super().__init__(env)
        self.meta = {"phase": phase, "method": method, "repeat": repeat}
        self.rows: "list[dict]" = []
        self.episode, self._step, self._total, self._obs, self._seed = -1, 0, 0.0, None, None

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self.episode, self._step, self._total, self._obs, self._seed = self.episode + 1, 0, 0.0, obs, info["upstream_seed"]
        return obs, info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        self._total += info["reward_raw"]
        row = {**self.meta, "env_seed": self._seed, "episode": self.episode, "step": self._step}
        row.update({f"obs_{n}": float(v) for n, v in zip(FEATURE_NAMES, self._obs)})
        row.update(action=int(action), reward_raw=info["reward_raw"], reward_learning=reward)
        row.update({f"next_{n}": float(v) for n, v in zip(FEATURE_NAMES, obs)})
        row.update(terminated=bool(terminated), truncated=bool(truncated), termination_reasons="+".join(info["termination_reasons"]), cumulative_reward_raw=self._total)
        self.rows.append(row)
        self._step, self._obs = self._step + 1, obs
        return obs, reward, terminated, truncated, info


def make_env(upstream_cls, env_kwargs: dict, seed: int, reward_scale: float, phase: str, method: str, repeat: int) -> StepLogger:
    from s2_stepcount.adapter import StepCountAdapter

    return StepLogger(LearningView(StepCountAdapter(upstream_cls, env_kwargs, seed), reward_scale), phase, method, repeat)
