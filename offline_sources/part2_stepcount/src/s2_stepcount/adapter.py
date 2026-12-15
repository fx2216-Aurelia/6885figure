"""S2 的接口兼容层：把官方 StepCountJITAI 包成符合 Gymnasium 约定的环境（docs/S2_SPEC.md 第 5 节）。上游文件不改。

- 观测：float32 数组 [C, H, D, tau]；tau 是 S2 新增的公开时钟（剩余决策比例）。
- reset(seed=s) 按种子新建上游环境；reset() 不给种子时随机流继续。
- 用户退出与走到研究终点都是 terminated；truncated 恒为 False；原因写在 info["termination_reasons"]。
- 非法动作、未 reset 或结束后再 step 都报错。上游的异常原样上抛。
"""

from __future__ import annotations

import unicodedata

import gymnasium as gym
import numpy as np
from gymnasium import spaces


class StepCountAdapter(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, upstream_cls, env_kwargs: dict, seed: int):
        super().__init__()
        self._cls = upstream_cls
        # 上游参数名 µs（U+00B5）经 Python 规范化后是 μs（U+03BC）；只转换键名，不改取值（同 S1）。
        self._kwargs = {unicodedata.normalize("NFKC", k): v for k, v in env_kwargs.items()}
        if list(env_kwargs["chosen_obs_names"]) != ["C", "H", "D"]:
            raise ValueError("S2 的适配器只支持观测 ['C','H','D']")
        self._default_seed = int(seed)
        self.max_steps = int(env_kwargs["max_episode_length"]) + 1  # 上游实际最多 51 步
        self.d_threshold = float(env_kwargs["D_threshold"])
        self.observation_space = spaces.Box(low=0.0, high=1.0, shape=(4,), dtype=np.float32)
        self.action_space = spaces.Discrete(4)
        self._env, self._needs_reset, self._steps = None, True, 0
        self.upstream_seed, self.episode_in_stream = None, -1

    def _obs(self, upstream_obs) -> np.ndarray:
        tau = (self.max_steps - self._steps) / self.max_steps
        return np.array([upstream_obs[0], upstream_obs[1], upstream_obs[2], tau], dtype=np.float32)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        if seed is not None or self._env is None:
            self.upstream_seed = int(seed) if seed is not None else self._default_seed
            self._env = self._cls(**{**self._kwargs, "seed": self.upstream_seed})  # 上游只能在构造时给种子
            self.episode_in_stream = 0
        else:
            self.episode_in_stream += 1  # 不给种子：随机流继续，是新的一轮
        upstream_obs, _ = self._env.reset()
        self._steps, self._needs_reset = 0, False
        return self._obs(upstream_obs), {"upstream_seed": self.upstream_seed, "episode_in_stream": self.episode_in_stream}

    def step(self, action):
        if self._needs_reset:
            raise RuntimeError("这一轮已经结束或尚未 reset()：必须先调用 reset() 才能继续 step()")
        if isinstance(action, np.ndarray) and action.shape == () and np.issubdtype(action.dtype, np.integer):
            action = action.item()
        if isinstance(action, (bool, np.bool_)) or not isinstance(action, (int, np.integer)) or not 0 <= int(action) < 4:
            raise ValueError(f"非法动作 {action!r}：只接受整数 0、1、2、3")
        upstream_obs, reward, upstream_done, _same_flag, upstream_info = self._env.step(int(action))
        self._steps += 1
        reasons = []
        if float(upstream_obs[2]) >= self.d_threshold:
            reasons.append("disengagement")
        if self._steps >= self.max_steps:
            reasons.append("finite_horizon")
        terminated = bool(reasons)
        if terminated != bool(upstream_done):
            raise RuntimeError(f"适配器判定的结束（{reasons}）与上游的 done={upstream_done} 不一致；不把它当作正常结束")
        self._needs_reset = terminated
        info = {"termination_reasons": reasons, "steps_taken": self._steps, "upstream_info": dict(upstream_info)}
        return self._obs(upstream_obs), float(reward), terminated, False, info
