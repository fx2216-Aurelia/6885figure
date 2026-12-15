"""S3A 的观测适配器：只改变策略拿到的情境信息（docs/S3A_SPEC.md 第 2、4 节）。上游文件与 S2 的适配器都不改。

- 策略观测：float32 数组 [u, H, D, tau]；context_view="C" 时 u 是真实情境，"P" 时 u 是上游的情境概率 P(C=1)。
- 诊断真值：真实情境 C（和 P）只保存在适配器内部，由 diagnostic() 交给日志记录器；不进入观测，也不进入 info。
- 其余语义与 S2 相同：reset(seed=) 新建上游环境；不给种子时随机流继续；退出与研究终点都是 terminated；非法动作和结束后 step 报错。
"""

from __future__ import annotations

import unicodedata

import gymnasium as gym
import numpy as np
from gymnasium import spaces

UPSTREAM_OBS = ["C", "P", "H", "D"]


class ContextObsAdapter(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, upstream_cls, env_kwargs: dict, seed: int, context_view: str, diagnostics: str = "on"):
        super().__init__()
        if list(env_kwargs["chosen_obs_names"]) != UPSTREAM_OBS or env_kwargs["chosen_context_for_P"] != 1:
            raise ValueError("S3A 的适配器要求上游观测为 ['C','P','H','D'] 且 chosen_context_for_P = 1")
        if context_view not in ("C", "P") or diagnostics not in ("on", "off", "scrambled"):
            raise ValueError("context_view 只能是 'C' 或 'P'；diagnostics 只能是 'on'、'off' 或 'scrambled'")
        self._cls, self.context_view, self._diagnostics = upstream_cls, context_view, diagnostics
        self._kwargs = {unicodedata.normalize("NFKC", k): v for k, v in env_kwargs.items()}
        self._default_seed = int(seed)
        self.max_steps = int(env_kwargs["max_episode_length"]) + 1
        self.d_threshold = float(env_kwargs["D_threshold"])
        self.observation_space = spaces.Box(low=0.0, high=1.0, shape=(4,), dtype=np.float32)
        self.action_space = spaces.Discrete(4)
        self._env, self._needs_reset, self._steps, self._truth = None, True, 0, None
        self.upstream_seed, self.episode_in_stream = None, -1

    def _observe(self, upstream_obs) -> np.ndarray:
        """从上游的 [C, P, H, D] 取策略观测；真实情境另存到诊断通路。"""
        c, p, h, d = upstream_obs
        self._truth = {"true_C": int(c), "P": float(p)}
        u = c if self.context_view == "C" else p
        tau = (self.max_steps - self._steps) / self.max_steps
        return np.array([u, h, d, tau], dtype=np.float32)

    def diagnostic(self) -> "dict | None":
        """诊断真值（diagnostic-only）：当前的真实情境与 P。只供日志与事后评分；策略不调用它。

        'off' 返回 None；'scrambled' 故意把真实情境取反——这两种只用于检查「诊断不影响策略」。
        """
        if self._diagnostics == "off" or self._truth is None:
            return None
        if self._diagnostics == "scrambled":
            return {"true_C": 1 - self._truth["true_C"], "P": self._truth["P"]}
        return dict(self._truth)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        if seed is not None or self._env is None:
            self.upstream_seed = int(seed) if seed is not None else self._default_seed
            self._env = self._cls(**{**self._kwargs, "seed": self.upstream_seed})
            self.episode_in_stream = 0
        else:
            self.episode_in_stream += 1
        upstream_obs, _ = self._env.reset()
        self._steps, self._needs_reset = 0, False
        return self._observe(upstream_obs), {"upstream_seed": self.upstream_seed, "episode_in_stream": self.episode_in_stream}

    def step(self, action):
        if self._needs_reset:
            raise RuntimeError("这一轮已经结束或尚未 reset()：必须先调用 reset() 才能继续 step()")
        if isinstance(action, np.ndarray) and action.shape == () and np.issubdtype(action.dtype, np.integer):
            action = action.item()
        if isinstance(action, (bool, np.bool_)) or not isinstance(action, (int, np.integer)) or not 0 <= int(action) < 4:
            raise ValueError(f"非法动作 {action!r}：只接受整数 0、1、2、3")
        upstream_obs, reward, upstream_done, _same_flag, _upstream_info = self._env.step(int(action))
        self._steps += 1
        reasons = []
        if float(upstream_obs[3]) >= self.d_threshold:
            reasons.append("disengagement")
        if self._steps >= self.max_steps:
            reasons.append("finite_horizon")
        terminated = bool(reasons)
        if terminated != bool(upstream_done):
            raise RuntimeError(f"适配器判定的结束（{reasons}）与上游的 done={upstream_done} 不一致；不把它当作正常结束")
        self._needs_reset = terminated
        return self._observe(upstream_obs), float(reward), terminated, False, {"termination_reasons": reasons, "steps_taken": self._steps}  # info 中没有真实情境
