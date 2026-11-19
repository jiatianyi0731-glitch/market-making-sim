"""主循环：报价 → 成交 → 更新现金/库存 → 价格前进一步."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np

from .market import Market, MarketParams
from .strategies import Strategy

MarketFactory = Callable[[MarketParams, np.random.Generator], Market]


@dataclass
class SimResult:
    """除 delta_* 外，每个数组形状都是 (n_paths, n_steps+1)，第 0 列是初始状态。"""

    strategy: str
    S: np.ndarray          # 中间价
    cash: np.ndarray       # 现金
    q: np.ndarray          # 库存
    pnl: np.ndarray        # 盯市盈亏 = 现金 + q × 中间价
    delta_bid: np.ndarray  # (n_paths, n_steps) 每步买单距离，NaN = 未挂
    delta_ask: np.ndarray  # (n_paths, n_steps)
    n_bid_fills: np.ndarray  # (n_paths,)
    n_ask_fills: np.ndarray  # (n_paths,)
    spread_pnl: np.ndarray   # (n_paths,) 价差收入 Σδ：每笔成交相对当时中间价赚到的钱

    @property
    def inventory_pnl(self) -> np.ndarray:
        """终点 PnL 中价差收入以外的部分 = Σ q_{t+1}·(S_{t+1} - S_t)，
        即持仓随价格变动的盯市盈亏；逆向选择的损失就体现在这里。"""
        return self.pnl[:, -1] - self.spread_pnl


def run(strategy: Strategy, params: MarketParams = MarketParams(),
        n_paths: int = 1000, seed: int = 0,
        market: MarketFactory = Market) -> SimResult:
    """market：(params, rng) -> Market，比如 Market 或 InformedMarket.factory(π, κ)。"""
    rng = np.random.default_rng(seed)
    market = market(params, rng)
    n = params.n_steps

    S_hist = np.empty((n_paths, n + 1))
    cash_hist = np.empty((n_paths, n + 1))
    q_hist = np.empty((n_paths, n + 1), dtype=int)
    db_hist = np.empty((n_paths, n))
    da_hist = np.empty((n_paths, n))

    S = np.full(n_paths, params.S0, dtype=float)
    cash = np.zeros(n_paths)
    q = np.zeros(n_paths, dtype=int)
    n_bid = np.zeros(n_paths, dtype=int)
    n_ask = np.zeros(n_paths, dtype=int)
    spread_pnl = np.zeros(n_paths)
    S_hist[:, 0], cash_hist[:, 0], q_hist[:, 0] = S, cash, q

    for t in range(n):
        db, da = strategy.quote(t, S, q, params)
        db_hist[:, t], da_hist[:, t] = db, da

        bid_fill, ask_fill = market.sample_fills(db, da)
        # 买单成交：我们以 S - δb 买入 1 单位；卖单成交：以 S + δa 卖出 1 单位
        cash = cash - np.where(bid_fill, S - np.nan_to_num(db), 0.0) \
                    + np.where(ask_fill, S + np.nan_to_num(da), 0.0)
        q = q + bid_fill.astype(int) - ask_fill.astype(int)
        n_bid += bid_fill
        n_ask += ask_fill
        spread_pnl += np.where(bid_fill, np.nan_to_num(db), 0.0) \
                    + np.where(ask_fill, np.nan_to_num(da), 0.0)

        S = market.next_mid(S, bid_fill, ask_fill)
        S_hist[:, t + 1], cash_hist[:, t + 1], q_hist[:, t + 1] = S, cash, q

    return SimResult(
        strategy=strategy.name, S=S_hist, cash=cash_hist, q=q_hist,
        pnl=cash_hist + q_hist * S_hist,
        delta_bid=db_hist, delta_ask=da_hist,
        n_bid_fills=n_bid, n_ask_fills=n_ask, spread_pnl=spread_pnl,
    )
