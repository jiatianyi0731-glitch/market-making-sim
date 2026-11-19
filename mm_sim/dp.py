"""RL 线：已知模型时的精确动态规划，作为 RL agent 的理论上限.

环境的单步期望奖励可以写成闭式（成交两侧独立，各自概率 p(δ) = clip(A e^{-kδ} Δt, 0, 1)）：

    E[r | q, δb, δa] = Σ_{bf, af ∈ {0,1}} P(bf) P(af) · [ δb·bf + δa·af
                       + π κ · q' · (af − bf) − φ q'² ],      q' = q + bf − af

- δb·bf + δa·af：成交那一刻相对中间价赚到的价差；
- q'·ΔS 的期望：随机游走部分均值为 0；知情者让价格朝不利方向跳 κ（概率 π），
  所以是 π κ q' (af − bf)。普通市场 π = 0；
- −φ q'²：环境的库存惩罚。

从 t = n_steps 往回做 V_t(q) = max_a { E[r] + E[V_{t+1}(q')] } 就得到这个动作集合下
的最优期望总奖励和最优策略。动作集合可以和 agent 的网格一样（衡量 RL 本身学得好不好），
也可以取细网格（衡量离散化损失）。库存截断在 ±q_bound，边界效应可以忽略（φq² 在边界很大）。
"""
from __future__ import annotations

import numpy as np

from .market import MarketParams, fill_probability


def _expected_total(qs, db, da, params, phi, c, V_next, q_bound, flat_cost=False):
    """E[r + V_{t+1}(q')]，db/da 形状 (nQ, nA) 或可广播到它；NaN 表示不挂单（成交概率 0）。

    flat_cost=True 是一个对照模型（环境里没有对应的市场）：每笔成交固定损失 c，
    和成交后的库存方向无关。环境的 InformedMarket 里这一项是 c·q'·(af − bf)，
    多头时卖单成交引起的上跳反而让剩下的多头赚钱（README M6「模型局限」）。"""
    pb = np.where(np.isnan(db), 0.0, fill_probability(np.nan_to_num(db), params.A, params.k, params.dt))
    pa = np.where(np.isnan(da), 0.0, fill_probability(np.nan_to_num(da), params.A, params.k, params.dt))
    db0, da0 = np.nan_to_num(db), np.nan_to_num(da)
    total = 0.0
    for bf, af in ((0, 0), (1, 0), (0, 1), (1, 1)):
        prob = (pb if bf else 1 - pb) * (pa if af else 1 - pa)
        q2 = (qs + bf - af)[:, None]
        q2c = np.clip(q2, -q_bound, q_bound)
        adverse = -c * (bf + af) if flat_cost else c * q2 * (af - bf)
        imm = bf * db0 + af * da0 + adverse - phi * q2 ** 2
        total = total + prob * (imm + V_next[q2c + q_bound])
    return total


def policy_value(quote_fn, params: MarketParams = MarketParams(), inventory_penalty: float = 0.01,
                 informed_share: float = 0.0, impact: float = 0.0, q_bound: int = 30,
                 flat_cost: bool = False) -> np.ndarray:
    """任意确定性策略的精确期望总奖励。quote_fn(q 数组, t) -> (delta_bid, delta_ask)。
    返回 V，形状 (n_steps+1, 2*q_bound+1)；V[0, q_bound] 是从空仓出发的期望总奖励。"""
    qs = np.arange(-q_bound, q_bound + 1)
    T = params.n_steps
    V = np.zeros((T + 1, len(qs)))
    c = informed_share * impact
    for t in range(T - 1, -1, -1):
        db, da = quote_fn(qs, t)
        db = np.broadcast_to(np.asarray(db, dtype=float), qs.shape)[:, None]
        da = np.broadcast_to(np.asarray(da, dtype=float), qs.shape)[:, None]
        V[t] = _expected_total(qs, db, da, params, inventory_penalty, c, V[t + 1], q_bound,
                               flat_cost)[:, 0]
    return V


class DPPolicy:
    def __init__(self, bid_levels, ask_levels, params: MarketParams = MarketParams(),
                 inventory_penalty: float = 0.01, informed_share: float = 0.0,
                 impact: float = 0.0, q_bound: int = 30, flat_cost: bool = False):
        self.params = params
        self.qb = q_bound
        bl = np.asarray(bid_levels, dtype=float)
        al = np.asarray(ask_levels, dtype=float)
        B, A_ = np.meshgrid(bl, al, indexing="ij")
        self.bid_of, self.ask_of = B.ravel(), A_.ravel()             # (nA,)
        c = informed_share * impact
        qs = np.arange(-q_bound, q_bound + 1)
        T = params.n_steps
        self.V = np.zeros((T + 1, len(qs)))
        self.policy = np.zeros((T, len(qs)), dtype=np.int64)
        for t in range(T - 1, -1, -1):
            total = _expected_total(qs, self.bid_of[None, :], self.ask_of[None, :], params,
                                    inventory_penalty, c, self.V[t + 1], q_bound, flat_cost)
            self.policy[t] = total.argmax(axis=1)
            self.V[t] = total.max(axis=1)

    @property
    def value(self) -> float:
        """从 q=0、t=0 出发的最优期望总奖励。"""
        return float(self.V[0, self.qb])

    def quotes(self, q, t):
        a = self.policy[t, np.clip(q, -self.qb, self.qb) + self.qb]
        return self.bid_of[a], self.ask_of[a]

    def __call__(self, obs):
        q = int(round(obs[0]))
        t = int(round((1.0 - obs[1]) * self.params.n_steps))
        db, da = self.quotes(q, t)
        return np.array([db, da])
