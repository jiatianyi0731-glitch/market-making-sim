"""M1 价格过程 + M2 订单到达/成交模型.

约定（全项目通用）：
- 所有函数都对 n_paths 条路径做向量化，数组形状是 (n_paths,) 或 (n_paths, n_steps+1)。
- 挂单距离 delta 用 NaN 表示"这一侧不挂单"，NaN 永远不会成交。
- 每笔成交固定 1 单位。
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class MarketParams:
    """默认值取自 Avellaneda & Stoikov (2008) 的数值实验。"""

    S0: float = 100.0      # 初始中间价
    sigma: float = 2.0     # 波动率（每单位时间）
    dt: float = 0.005      # 每步时长 Δt
    n_steps: int = 200     # 总步数；总时长 = n_steps * dt = 1
    A: float = 140.0       # 成交强度 λ(δ) = A e^{-kδ} 的尺度
    k: float = 1.5         # 成交强度对距离的衰减速度

    @property
    def horizon(self) -> float:
        """总时长（以时间计，不是步数）。"""
        return self.n_steps * self.dt

    def time_left(self, t: int) -> float:
        """第 t 步时的剩余时间 T - t（以时间计）。"""
        return (self.n_steps - t) * self.dt


# ---------------------------------------------------------------- M1 价格过程

def simulate_mid_paths(S0: float, sigma: float, dt: float, n_steps: int,
                       n_paths: int, rng: np.random.Generator) -> np.ndarray:
    """S_{t+1} = S_t + σ√Δt ε_t，返回形状 (n_paths, n_steps+1)。

    注意：终点方差是 σ² · n_steps · Δt（= σ² × 总时长），
    只有 Δt = 1 时才等于 "σ² T"（T 为步数）。
    """
    increments = sigma * np.sqrt(dt) * rng.standard_normal((n_paths, n_steps))
    paths = np.empty((n_paths, n_steps + 1))
    paths[:, 0] = S0
    paths[:, 1:] = S0 + np.cumsum(increments, axis=1)
    return paths


# ---------------------------------------------------------------- M2 成交模型

def fill_intensity(delta, A: float, k: float) -> np.ndarray:
    """λ(δ) = A e^{-kδ}：挂得越远，市价单打到你的强度越低。"""
    return A * np.exp(-k * np.asarray(delta, dtype=float))


def fill_probability(delta, A: float, k: float, dt: float) -> np.ndarray:
    """单步成交概率 ≈ λ(δ)Δt，截断到 [0, 1]。

    λΔt 只有在远小于 1 时才是好的近似；δ 很小或为负（挂穿中间价）时会被截断到 1。
    """
    return np.clip(fill_intensity(delta, A, k) * dt, 0.0, 1.0)


class Market:
    """把价格演化和成交判定放在一起，M6 通过继承来改写价格对成交的反应。"""

    def __init__(self, params: MarketParams, rng: np.random.Generator):
        self.p = params
        self.rng = rng

    def sample_fills(self, delta_bid: np.ndarray, delta_ask: np.ndarray):
        """买卖两侧各自独立按 λ(δ)Δt 判断是否成交，返回两个 bool 数组。"""
        return self._sample_side(delta_bid), self._sample_side(delta_ask)

    def _sample_side(self, delta: np.ndarray) -> np.ndarray:
        delta = np.asarray(delta, dtype=float)
        quoted = ~np.isnan(delta)
        prob = np.where(quoted,
                        fill_probability(np.where(quoted, delta, 0.0),
                                         self.p.A, self.p.k, self.p.dt),
                        0.0)
        return self.rng.random(delta.shape) < prob

    def next_mid(self, S: np.ndarray, bid_fill: np.ndarray,
                 ask_fill: np.ndarray) -> np.ndarray:
        """M1：纯随机游走，价格和你是否成交无关。"""
        return S + self.p.sigma * np.sqrt(self.p.dt) * self.rng.standard_normal(S.shape)


# ---------------------------------------------------------------- M6 逆向选择

class InformedMarket(Market):
    """每笔成交以概率 π 来自知情交易者，成交后价格朝对做市商不利的方向跳 κ：

    - 知情者买走你的卖单（ask 成交，你变空）→ 价格 +κ
    - 知情者卖给你买单（bid 成交，你变多）→ 价格 -κ

    跳动是永久的（信息进入价格）。对空仓起步的做市商，每笔成交的平均"被收割"成本
    是 c = π·κ，所以单笔期望利润从 δ 变成 δ - πκ：δ < πκ 时挂得越多亏得越多。
    """

    def __init__(self, params: MarketParams, rng: np.random.Generator,
                 informed_share: float = 0.5, impact: float = 2.0):
        super().__init__(params, rng)
        self.pi = informed_share
        self.kappa = impact

    @property
    def adverse_cost(self) -> float:
        """每笔成交的期望不利价格移动 c = π·κ。"""
        return self.pi * self.kappa

    @classmethod
    def factory(cls, informed_share: float, impact: float):
        """给 simulator.run(market=...) 用：返回 (params, rng) -> InformedMarket。"""
        return lambda params, rng: cls(params, rng, informed_share, impact)

    def next_mid(self, S, bid_fill, ask_fill):
        S = super().next_mid(S, bid_fill, ask_fill)
        # 两侧都抽随机数（不论是否成交），保证所有策略消耗的随机数一致
        informed_bid = self.rng.random(S.shape) < self.pi
        informed_ask = self.rng.random(S.shape) < self.pi
        return (S + self.kappa * (ask_fill & informed_ask)
                  - self.kappa * (bid_fill & informed_bid))
