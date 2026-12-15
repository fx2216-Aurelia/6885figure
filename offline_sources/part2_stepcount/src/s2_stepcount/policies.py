"""四种策略（docs/S2_SPEC.md 第 6 节）。每个策略的 act() 只接收共同特征向量 x，不接触环境。"""

from __future__ import annotations

import hashlib

import numpy as np

N_ACTIONS = 4


class NoReminderPolicy:
    name = "no_reminder"

    def act(self, x: np.ndarray) -> int:
        return 0


class RandomPolicy:
    """每个决策点独立、等概率选一个动作；用自己的发生器，不碰环境的随机源。"""

    name = "random"

    def __init__(self, seed: int):
        self.rng = np.random.default_rng(seed)

    def act(self, x: np.ndarray) -> int:
        return int(self.rng.integers(N_ACTIONS))


class LinearThompsonSampling:
    """每动作独立的贝叶斯线性即时奖励模型（S2 的实验选择）。

    r ≈ wₐᵀz，z = [1, x]；先验 wₐ ~ N(0, (σ²/λ)I)；Aₐ = λI + Σ z zᵀ，bₐ = Σ z r；后验 wₐ ~ N(Aₐ⁻¹bₐ, σ²Aₐ⁻¹)。
    只用被选动作的即时奖励更新；不用下一状态或以后的奖励。
    """

    name = "ts"

    def __init__(self, n_features: int, lam: float, sigma: float, seed: int, n_actions: int = N_ACTIONS):
        self.dim, self.lam, self.sigma, self.n_actions = n_features + 1, float(lam), float(sigma), n_actions
        self.A = np.stack([self.lam * np.eye(self.dim) for _ in range(n_actions)])
        self.b = np.zeros((n_actions, self.dim))
        self.n_updates = np.zeros(n_actions, dtype=np.int64)
        self.rng = np.random.default_rng(seed)
        self._cache = [self._factor(a) for a in range(n_actions)]

    @staticmethod
    def z(x: np.ndarray) -> np.ndarray:
        return np.concatenate(([1.0], np.asarray(x, dtype=np.float64)))

    def _factor(self, a: int):
        chol = np.linalg.cholesky(self.A[a])  # A = L Lᵀ
        mean = np.linalg.solve(chol.T, np.linalg.solve(chol, self.b[a]))
        return mean, chol

    def posterior_mean(self, a: int) -> np.ndarray:
        return self._cache[a][0]

    def posterior_cov(self, a: int) -> np.ndarray:
        return self.sigma ** 2 * np.linalg.inv(self.A[a])

    def sample_weights(self, a: int) -> np.ndarray:
        mean, chol = self._cache[a]
        return mean + self.sigma * np.linalg.solve(chol.T, self.rng.standard_normal(self.dim))  # 协方差 σ²·L⁻ᵀL⁻¹ = σ²A⁻¹

    def sample_action(self, x: np.ndarray) -> int:
        """训练时：每个动作抽一组参数，选预测即时奖励最大的动作。"""
        z = self.z(x)
        return int(np.argmax([self.sample_weights(a) @ z for a in range(self.n_actions)]))

    def act(self, x: np.ndarray) -> int:
        """评估时（TS 训练后的贪心策略）：用后验均值，不抽样；并列取编号最小的动作。"""
        z = self.z(x)
        return int(np.argmax([self._cache[a][0] @ z for a in range(self.n_actions)]))

    def update(self, x: np.ndarray, action: int, reward: float) -> None:
        z = self.z(x)
        self.A[action] += np.outer(z, z)
        self.b[action] += z * float(reward)
        self.n_updates[action] += 1
        self._cache[action] = self._factor(action)

    def fingerprint(self) -> str:
        return hashlib.sha256(self.A.tobytes() + self.b.tobytes()).hexdigest()

    def save(self, path) -> None:
        np.savez(path, A=self.A, b=self.b, n_updates=self.n_updates, lam=self.lam, sigma=self.sigma)

    @classmethod
    def load(cls, path, seed: int = 0) -> "LinearThompsonSampling":
        data = np.load(path)
        policy = cls(data["A"].shape[1] - 1, float(data["lam"]), float(data["sigma"]), seed, n_actions=data["A"].shape[0])
        policy.A, policy.b, policy.n_updates = data["A"].copy(), data["b"].copy(), data["n_updates"].copy()
        policy._cache = [policy._factor(a) for a in range(policy.n_actions)]
        return policy


class DQNGreedyPolicy:
    """SB3 DQN 的贪心动作。model 应从检查点加载且不带环境。"""

    name = "dqn"

    def __init__(self, model):
        self.model = model

    def act(self, x: np.ndarray) -> int:
        action, _ = self.model.predict(np.asarray(x, dtype=np.float32), deterministic=True)
        return int(action)


def dqn_fingerprint(model) -> str:
    digest = hashlib.sha256()
    for name, tensor in sorted(model.policy.state_dict().items()):
        digest.update(name.encode() + tensor.detach().cpu().numpy().tobytes())
    return digest.hexdigest()
