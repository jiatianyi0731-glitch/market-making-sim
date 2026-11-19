"""M3 固定对称价差 + M4 Avellaneda–Stoikov.

策略接口：quote(t, S, q, params) -> (delta_bid, delta_ask)
- t: 当前步编号（0 .. n_steps-1）
- S: 当前中间价，形状 (n_paths,)
- q: 当前库存，形状 (n_paths,)
- 返回两侧挂单离中间价的距离，形状 (n_paths,)。NaN = 这一侧不挂单。
  买单价 = S - delta_bid，卖单价 = S + delta_ask。
"""
from __future__ import annotations

import numpy as np

from .market import MarketParams


def apply_inventory_limit(delta_bid: np.ndarray, delta_ask: np.ndarray,
                          q: np.ndarray, q_max: int | None):
    """库存到上限就只挂单边：多头满了不再买，空头满了不再卖。"""
    if q_max is None:
        return delta_bid, delta_ask
    delta_bid = np.where(q >= q_max, np.nan, delta_bid)
    delta_ask = np.where(q <= -q_max, np.nan, delta_ask)
    return delta_bid, delta_ask


class Strategy:
    name = "base"

    def quote(self, t: int, S: np.ndarray, q: np.ndarray, params: MarketParams):
        raise NotImplementedError


class FixedSpread(Strategy):
    """M3 基准：中间价上下各偏移固定的 δ，完全不看库存。"""

    def __init__(self, delta: float, q_max: int | None = None):
        self.delta = delta
        self.q_max = q_max
        self.name = f"Fixed(δ={delta:g})"

    def quote(self, t, S, q, params):
        db = np.full(S.shape, self.delta, dtype=float)
        da = np.full(S.shape, self.delta, dtype=float)
        return apply_inventory_limit(db, da, q, self.q_max)


class AvellanedaStoikov(Strategy):
    """M4：考虑库存的报价。"""

    def __init__(self, gamma: float, q_max: int | None = None):
        self.gamma = gamma
        self.q_max = q_max
        self.name = f"A-S(γ={gamma:g})"

    def reservation_price(self, t, S, q, params):
        """r = S - q·γ·σ²·(T-t)：多头时 r < S，报价整体下移，更容易卖出去。"""
        return S - q * self.gamma * params.sigma ** 2 * params.time_left(t)

    def total_spread(self, t, params):
        """δa + δb = γσ²(T-t) + (2/γ)ln(1+γ/k)。
        第一项是库存风险补偿（越接近收盘越小），第二项来自订单流强度。"""
        g = self.gamma
        return g * params.sigma ** 2 * params.time_left(t) + 2 / g * np.log1p(g / params.k)

    def quote(self, t, S, q, params):
        r = self.reservation_price(t, S, q, params)
        half = self.total_spread(t, params) / 2
        # 报价围绕 r 对称；换成相对中间价 S 的距离：
        #   bid = r - half → delta_bid = S - bid = (S - r) + half
        #   ask = r + half → delta_ask = ask - S = (r - S) + half
        # q > 0 时 S - r > 0：买单更远、卖单更近，于是更容易卖掉、库存被推回 0。
        delta_bid = (S - r) + half
        delta_ask = (r - S) + half
        return apply_inventory_limit(delta_bid, delta_ask, q, self.q_max)


class Widened(Strategy):
    """M6：在任意策略的两侧报价上各加 extra，用来补偿逆向选择。

    若每笔成交的期望不利移动是 c = π·κ，单笔期望利润是 δ - c。对固定价差，
    最大化 (δ - c)·e^{-kδ} 得到 δ* = c + 1/k：最优半价差正好平移 c。
    所以 extra 取 c，就是把"被收割"的成本直接加进报价。
    """

    def __init__(self, base: Strategy, extra: float):
        self.base = base
        self.extra = extra
        self.name = f"{base.name} + {extra:g}"

    def quote(self, t, S, q, params):
        db, da = self.base.quote(t, S, q, params)
        return db + self.extra, da + self.extra  # NaN + extra 仍是 NaN，单边挂单保持
