"""Four-action HeartSteps-inspired proposal fixed by the design-review v2."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


N_ACTIONS = 4
N_FEATURES = 6
N_PARAMS = 42
N_BINS = 100
DAGGER = 100


def design_features(obs: np.ndarray) -> np.ndarray:
    obs = np.asarray(obs, dtype=np.float64)
    if obs.shape != (5,) or not np.all(np.isfinite(obs)):
        raise ValueError("expected finite five-dimensional policy observation")
    p, h, d, tau, ph = obs
    if not all(-1e-7 <= v <= 1.0 + 1e-7 for v in (p, h, d, tau)):
        raise ValueError("P,H,D,tau must be in [0,1]")
    if abs(ph - p * h) > 2e-6:
        raise ValueError("last observation feature must equal P*H")
    return np.asarray([1.0, p, h, d, tau, p * h], dtype=np.float64)


def remaining_steps(obs: np.ndarray, tol: float = 1e-5) -> int:
    tau = float(np.asarray(obs, dtype=np.float64)[3])
    value = 51.0 * tau
    m = int(np.rint(value))
    if not (1 <= m <= 51) or abs(value - m) > tol:
        raise ValueError(f"tau does not encode remaining integer steps: 51*tau={value}")
    return m


def bin_index(obs: np.ndarray, tol: float = 1e-5) -> tuple[int, int]:
    obs = np.asarray(obs, dtype=np.float64)
    ip, ih, id_ = [min(n - 1, int(np.floor(n * float(v)))) for n, v in zip((4, 5, 5), obs[:3])]
    x = 25 * ip + 5 * ih + id_
    return x, remaining_steps(obs, tol)


def psi_vector(obs: np.ndarray, action: int, pi: np.ndarray) -> np.ndarray:
    """Review-v2 joint action-centered regression vector, dimension 42."""
    phi = design_features(obs)
    pi = np.asarray(pi, dtype=np.float64)
    if pi.shape != (4,) or np.any(~np.isfinite(pi)) or np.any(pi <= 0) or abs(float(pi.sum()) - 1.0) > 1e-10:
        raise ValueError("pi must be a strictly positive probability vector over four actions")
    if action not in range(4):
        raise ValueError("action must be in {0,1,2,3}")
    e = np.eye(4, dtype=np.float64)[action]
    return np.concatenate((phi, *(pi[j] * phi for j in (1, 2, 3)), *((e[j] - pi[j]) * phi for j in (1, 2, 3))))


@dataclass
class BatchRecord:
    obs: np.ndarray
    action: int
    reward_learning: float
    next_obs: np.ndarray
    terminated: bool
    pi: np.ndarray


class HeartStepsInspired:
    """A project-defined, four-action inspired method; not an original-algorithm reproduction."""

    name = "heartsteps_inspired"

    def __init__(self, posterior_seed: int, action_seed: int, *, sigma_r: float = 0.5,
                 batch_size: int = 256, votes: int = 128, epsilon: float = 0.10,
                 tau_tol: float = 1e-5):
        self.sigma_r = float(sigma_r)
        self.batch_size, self.votes, self.epsilon, self.tau_tol = int(batch_size), int(votes), float(epsilon), float(tau_tol)
        if self.sigma_r <= 0 or self.batch_size < 1 or self.votes < 1 or not (0 <= self.epsilon < 1):
            raise ValueError("invalid fixed HS-inspired settings")
        self.Lambda = np.eye(N_PARAMS, dtype=np.float64)
        self.b = np.zeros(N_PARAMS, dtype=np.float64)
        self.counts = np.zeros((N_BINS, N_ACTIONS, N_BINS + 1), dtype=np.int64)
        self.F = np.zeros((52, N_BINS, N_ACTIONS), dtype=np.float64)
        self.W = np.zeros((52, N_BINS), dtype=np.float64)
        self.theta_mean = np.zeros(N_PARAMS, dtype=np.float64)
        self._inv_chol = np.eye(N_PARAMS, dtype=np.float64)
        self.rng_posterior = np.random.default_rng(posterior_seed)
        self.rng_action = np.random.default_rng(action_seed)
        self.pending: list[BatchRecord] = []
        self.n_updates = 0
        self.n_consumed = 0
        self.n_draws = 0

    def _refresh_posterior_cache(self) -> None:
        chol = np.linalg.cholesky(self.Lambda)
        self.theta_mean = np.linalg.solve(chol.T, np.linalg.solve(chol, self.b))
        # Row-wise eps @ inv(chol) is equivalent to column-wise chol^-T @ eps.
        self._inv_chol = np.linalg.solve(chol, np.eye(N_PARAMS, dtype=np.float64))

    def _transition_probabilities(self) -> np.ndarray:
        smoothed = self.counts.astype(np.float64)
        idx = np.arange(N_BINS)
        smoothed[idx, :, idx] += 1.0
        denom = smoothed.sum(axis=2, keepdims=True)
        return smoothed / denom

    @staticmethod
    def _representative_features() -> np.ndarray:
        rows = []
        for ip in range(4):
            p = (ip + 0.5) / 4.0
            for ih in range(5):
                h = (ih + 0.5) / 5.0
                for id_ in range(5):
                    d = (id_ + 0.5) / 5.0
                    rows.append((p, h, d))
        return np.asarray(rows, dtype=np.float64)

    def _instantaneous_planning_rewards(self) -> np.ndarray:
        """R[m,x,a], using posterior mean and fixed uniform reference pi* as in H4."""
        coords = self._representative_features()
        alpha0 = self.theta_mean[0:6]
        alphas = [self.theta_mean[6 + 6*j:12 + 6*j] for j in range(3)]
        betas = [self.theta_mean[24 + 6*j:30 + 6*j] for j in range(3)]
        common = alpha0 + sum(0.25 * (alphas[j] - betas[j]) for j in range(3))
        rewards = np.zeros((52, N_BINS, N_ACTIONS), dtype=np.float64)
        for m in range(2, 52):
            p, h, d = coords.T
            tau = np.full(N_BINS, m / 51.0)
            phi = np.column_stack((np.ones(N_BINS), p, h, d, tau, p*h))
            base = phi @ common
            rewards[m, :, 0] = base
            for a in range(1, 4):
                rewards[m, :, a] = base + phi @ betas[a-1]
        return rewards

    def recompute_future_values(self) -> None:
        trans = self._transition_probabilities()[:, :, :N_BINS]
        rhat = self._instantaneous_planning_rewards()
        f = np.zeros_like(self.F)
        w = np.zeros_like(self.W)
        # m=1 remains a deterministic zero-reward, zero-future terminal step.
        for m in range(2, 52):
            f[m] = np.einsum("xaz,z->xa", trans, w[m-1], optimize=True)
            w[m] = np.max(rhat[m] + f[m], axis=1)
        self.F, self.W = f, w

    def update_batch(self) -> None:
        if not self.pending:
            return
        new = self.pending
        inv_var = self.sigma_r ** -2
        for rec in new:
            psi = psi_vector(rec.obs, rec.action, rec.pi)
            self.Lambda += inv_var * np.outer(psi, psi)
            self.b += inv_var * psi * float(rec.reward_learning)
            x, m = bin_index(rec.obs, self.tau_tol)
            if m >= 2:
                z = DAGGER if rec.terminated else bin_index(rec.next_obs, self.tau_tol)[0]
                self.counts[x, rec.action, z] += 1
        self.pending = []
        self.n_updates += 1
        self.n_consumed += len(new)
        self._refresh_posterior_cache()
        self.recompute_future_values()

    def _eta(self, m: int, x: int) -> np.ndarray:
        return self.F[m, x, 0] - self.F[m, x, :]

    def training_decision(self, obs: np.ndarray) -> tuple[int, np.ndarray, dict]:
        phi = design_features(obs)
        x, m = bin_index(obs, self.tau_tol)
        eta = self._eta(m, x)
        if m == 1:
            votes = np.zeros(4, dtype=np.int64)
            votes[0] = self.votes
        else:
            eps = self.rng_posterior.standard_normal((self.votes, N_PARAMS))
            samples = self.theta_mean + self.sigma_r * (eps @ self._inv_chol)
            beta = samples[:, 24:].reshape(self.votes, 3, 6)
            scores = np.column_stack((np.zeros(self.votes), *(beta[:, j, :] @ phi - eta[j+1] for j in range(3))))
            winners = np.argmax(scores, axis=1)
            votes = np.bincount(winners, minlength=4)
            self.n_draws += self.votes
        q = votes.astype(np.float64) / self.votes
        pi = (1.0 - self.epsilon) * q + self.epsilon / 4.0
        action = int(self.rng_action.choice(4, p=pi))
        details = {"bin": x, "remaining_steps": m, "votes": votes.tolist(), "q": q.tolist(), "pi": pi.tolist(),
                   "eta": eta.tolist(), "unseen_bin": not bool(self.counts[x].sum()),
                   "unseen_bin_action": not bool(self.counts[x, action].sum())}
        return action, pi, details

    def observe(self, obs: np.ndarray, action: int, reward_learning: float, next_obs: np.ndarray,
                terminated: bool, pi: np.ndarray) -> bool:
        self.pending.append(BatchRecord(np.asarray(obs, dtype=np.float64).copy(), int(action), float(reward_learning),
                                        np.asarray(next_obs, dtype=np.float64).copy(), bool(terminated), np.asarray(pi, dtype=np.float64).copy()))
        if len(self.pending) >= self.batch_size:
            self.update_batch()
            return True
        return False

    def flush(self) -> bool:
        if self.pending:
            self.update_batch()
            return True
        return False

    def greedy_decision(self, obs: np.ndarray) -> tuple[int, dict]:
        phi = design_features(obs)
        x, m = bin_index(obs, self.tau_tol)
        if m == 1:
            scores = np.zeros(4, dtype=np.float64)
        else:
            beta = self.theta_mean[24:].reshape(3, 6)
            eta = self._eta(m, x)
            scores = np.concatenate(([0.0], *(np.asarray([beta[j] @ phi - eta[j+1]]) for j in range(3))))
        return int(np.argmax(scores)), {"bin": x, "remaining_steps": m, "scores": scores.tolist(),
                                        "unseen_bin": not bool(self.counts[x].sum()),
                                        "unseen_bin_action": not bool(self.counts[x, int(np.argmax(scores))].sum())}

    def fingerprint(self) -> str:
        import hashlib
        h = hashlib.sha256()
        for a in (self.Lambda, self.b, self.counts, self.F, self.W):
            h.update(a.tobytes())
        return h.hexdigest()

    def save(self, path) -> None:
        np.savez_compressed(path, Lambda=self.Lambda, b=self.b, counts=self.counts, F=self.F, W=self.W,
                            n_updates=self.n_updates, n_consumed=self.n_consumed)

    @classmethod
    def load(cls, path, *, posterior_seed: int = 0, action_seed: int = 1, **kwargs):
        data = np.load(path)
        model = cls(posterior_seed, action_seed, **kwargs)
        model.Lambda = data["Lambda"].copy()
        model.b = data["b"].copy()
        model.counts = data["counts"].copy()
        model.F = data["F"].copy()
        model.W = data["W"].copy()
        model.n_updates = int(data["n_updates"])
        model.n_consumed = int(data["n_consumed"])
        model._refresh_posterior_cache()
        return model
