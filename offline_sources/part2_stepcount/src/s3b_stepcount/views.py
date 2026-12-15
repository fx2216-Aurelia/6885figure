"""S3B 的观测视图与日志：只把所属条件允许的分量交给策略（docs/S3B_SPEC.md 第 3、4 节）。

下面一层是 S3A 的 ContextObsAdapter（只读复用，context_view="P"），它给出 [P, H, D, tau]。本层：
- 按条件的特征清单投影成策略观测（B0: [P,H,D,tau,P·H]；B1: [P,H,tau,P·H]；B2: [P,tau]），隐藏量不以任何形式进入观测或 info；
- 把真实 C、P、H、D 另存到诊断通路 diagnostic()，只供日志和事后评分；
- 学习用奖励 = 原始 ÷ reward_scale，原始奖励放在 info["reward_raw"]。
"""

from __future__ import annotations

import json

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from s3_stepcount.adapter import ContextObsAdapter  # S3A 的适配器，只读复用

ALLOWED = ("P", "H", "D", "tau", "PH")
LOG_FIELDS = ("phase", "condition", "method", "repeat", "env_seed", "episode", "step", "policy_obs", "diag_true_C", "diag_P", "diag_true_H", "diag_true_D", "action", "reward_raw", "reward_learning",
              "next_policy_obs", "diag_next_true_C", "diag_next_true_H", "diag_next_true_D", "terminated", "truncated", "termination_reasons", "cumulative_reward_raw")


class ObservationView(gym.Wrapper):
    def __init__(self, env: ContextObsAdapter, feature_names: "list[str]", reward_scale: float, diagnostics: str = "on"):
        super().__init__(env)
        if not feature_names or any(n not in ALLOWED for n in feature_names) or len(set(feature_names)) != len(feature_names):
            raise ValueError(f"特征清单只能取自 {ALLOWED} 且不重复：{feature_names}")
        if env.context_view != "P" or diagnostics not in ("on", "off", "scrambled"):
            raise ValueError("S3B 的观测视图要求下层适配器给出 P；diagnostics 只能是 'on'、'off' 或 'scrambled'")
        self.feature_names, self.reward_scale, self._diagnostics, self._truth = tuple(feature_names), float(reward_scale), diagnostics, None
        self.observation_space = spaces.Box(low=0.0, high=1.0, shape=(len(self.feature_names),), dtype=np.float32)

    def _project(self, full_obs: np.ndarray) -> np.ndarray:
        p, h, d, tau = (np.float32(v) for v in full_obs)
        self._truth = {"true_C": self.env.diagnostic()["true_C"], "P": float(p), "true_H": float(h), "true_D": float(d)}
        values = {"P": p, "H": h, "D": d, "tau": tau, "PH": p * h}
        return np.array([values[name] for name in self.feature_names], dtype=np.float32)  # 只取清单里的分量

    def diagnostic(self) -> "dict | None":
        """诊断真值（diagnostic-only）。'off' 返回 None；'scrambled' 故意篡改副本——只用于检查「诊断不影响策略」。"""
        if self._diagnostics == "off" or self._truth is None:
            return None
        if self._diagnostics == "scrambled":
            return {"true_C": 1 - self._truth["true_C"], "P": self._truth["P"], "true_H": 1.0 - self._truth["true_H"], "true_D": 1.0 - self._truth["true_D"]}
        return dict(self._truth)

    def reset(self, **kwargs):
        full_obs, info = self.env.reset(**kwargs)
        return self._project(full_obs), info

    def step(self, action):
        full_obs, reward, terminated, truncated, info = self.env.step(action)
        return self._project(full_obs), reward / self.reward_scale, terminated, truncated, {**info, "reward_raw": reward}


class DiagnosticLogger(gym.Wrapper):
    """最外层的逐步记录：策略观测原样记下；诊断真值另从 ObservationView.diagnostic() 读取。不改变任何返回值。"""

    def __init__(self, env: ObservationView, phase: str, condition: str, method: str, repeat: int):
        super().__init__(env)
        self.meta = {"phase": phase, "condition": condition, "method": method, "repeat": repeat}
        self.rows: "list[dict]" = []
        self.episode, self._step, self._total, self._obs, self._seed, self._truth = -1, 0, 0.0, None, None, None

    def _diag(self) -> dict:
        return self.env.diagnostic() or {"true_C": None, "P": None, "true_H": None, "true_D": None}

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self.episode, self._step, self._total, self._obs, self._seed, self._truth = self.episode + 1, 0, 0.0, obs, info["upstream_seed"], self._diag()
        return obs, info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        after = self._diag()
        self._total += info["reward_raw"]
        self.rows.append({**self.meta, "env_seed": self._seed, "episode": self.episode, "step": self._step, "policy_obs": json.dumps([float(v) for v in self._obs]),
                          "diag_true_C": self._truth["true_C"], "diag_P": self._truth["P"], "diag_true_H": self._truth["true_H"], "diag_true_D": self._truth["true_D"],
                          "action": int(action), "reward_raw": info["reward_raw"], "reward_learning": reward, "next_policy_obs": json.dumps([float(v) for v in obs]),
                          "diag_next_true_C": after["true_C"], "diag_next_true_H": after["true_H"], "diag_next_true_D": after["true_D"],
                          "terminated": bool(terminated), "truncated": bool(truncated), "termination_reasons": "+".join(info["termination_reasons"]), "cumulative_reward_raw": self._total})
        self._step, self._obs, self._truth = self._step + 1, obs, after
        return obs, reward, terminated, truncated, info


def make_env(upstream_cls, cfg: dict, seed: int, condition: str, phase: str, method: str, repeat: int, diagnostics: str = "on") -> DiagnosticLogger:
    adapter = ContextObsAdapter(upstream_cls, cfg["env"]["kwargs"], seed, cfg["env"]["context_view"])
    return DiagnosticLogger(ObservationView(adapter, cfg["conditions"][condition]["features"], cfg["reward_scale"], diagnostics), phase, condition, method, repeat)
