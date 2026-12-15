"""独立的参考计算：按论文附录 C 的确定性方程重算一步，以及按上游的抽取顺序重现情境序列。

这里不导入也不调用上游的 envs.py。它的用途是给被检查的环境提供「另一条路算出来的预期值」。
终止规则与结束时奖励置零是按上游代码的行为写的（论文对这两点的表述不同，见 docs/S1_SPEC.md 第 8 节）。
"""

from __future__ import annotations

import math

import numpy as np


def reference_step(h: float, d: float, c: int, action: int, step_index: int, p: dict) -> dict:
    """确定性动力学的一步。h、d、c 是动作前的值；step_index 从 0 起。返回动作后的 h、d、置零前的步数、奖励和结束原因。"""
    if action == 0:
        h_next = (1.0 - p["δh"]) * h
    else:
        h_next = min(1.0, h + p["εh"])
    correct = action == c + 2
    if action == 0:
        d_next = d
    elif action == 1 or correct:
        d_next = (1.0 - p["δd"]) * d
    else:
        d_next = min(1.0, d + p["εd"])
    base = p["µs"][c]
    if action == 1:
        s_raw = base + (1.0 - h_next) * p["ρ1"]
    elif correct:
        s_raw = base + (1.0 - h_next) * p["ρ2"]
    elif action == 0:
        s_raw = base
    else:
        s_raw = base + (1.0 - h_next) * p["ρ3"]
    causes = []
    if d_next >= p["D_threshold"]:
        causes.append("disengagement")
    if step_index >= p["max_episode_length"]:
        causes.append("time_limit")
    done = bool(causes)
    return {"h": h_next, "d": d_next, "s_before_zeroing": s_raw, "s": 0.0 if done else s_raw, "reward": 0.0 if done else s_raw,
            "done": done, "cause": "+".join(causes)}


def context_stream(seed: int, sigma: float, n: int) -> "list[dict]":
    """用自己新建的发生器，按「先抽情境、再抽一个标准正态」的顺序重现 n 步的情境、概率和推断情境。

    后验按贝叶斯公式直接写：两类先验各 0.5、方差相同，P(C=1|x) = φ((x−1)/σ) / (φ(x/σ) + φ((x−1)/σ))。
    """
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        c = int(rng.choice(2, p=np.array([0.5, 0.5])))
        x = c + sigma * rng.standard_normal()
        if sigma > 0.1:
            like0 = math.exp(-0.5 * (x / sigma) ** 2)
            like1 = math.exp(-0.5 * ((x - 1.0) / sigma) ** 2)
            p1 = like1 / (like0 + like1)
        else:
            p1 = float(c)
        out.append({"c": c, "x": float(x), "p1": p1, "c_infer": int(p1 > 0.5)})
    return out
