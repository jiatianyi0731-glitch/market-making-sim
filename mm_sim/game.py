"""人机对战做市游戏的引擎（不含界面，界面见仓库根目录 play.py）.

规则：
- 一局分成 n_rounds 轮，每轮玩家报一次买价和卖价（绝对价格），这组报价挂 steps_per_round 步不变；
  中间价在这期间照常波动，所以报价离中间价的距离会变，中间价穿过你的报价时几乎必然成交。
- 每步的撮合、价格演化和 MarketMakingEnv 完全一样（复用 env.step），成交价就是你的报价。
- 随机数的消耗与报价无关：同一个 seed 下，任何玩家（人或策略）面对的随机数完全相同。
  普通市场里连价格路径都一模一样；知情交易者市场里价格会因各自的成交而不同。
  所以"和 A-S 比"是在同一副牌上比，不是比运气。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Optional

import numpy as np

from .env import MarketMakingEnv
from .market import Market, MarketParams
from .strategies import Strategy

Price = Optional[float]  # None = 这一侧不挂单


@dataclass
class Fill:
    step: int
    side: str        # "buy"（你的买单成交）或 "sell"（你的卖单成交）
    price: float     # 成交价 = 你的报价
    mid: float       # 成交时的中间价

    @property
    def edge(self) -> float:
        """成交那一刻相对中间价赚到的钱（价差收入）。"""
        return self.mid - self.price if self.side == "buy" else self.price - self.mid


@dataclass
class View:
    """玩家报价前能看到的全部信息。"""
    round: int                 # 第几轮（从 0 开始）
    n_rounds: int
    t: int                     # 已经走过的步数
    time_left: float           # 剩余时间占比 (T-t)/T
    mid: float
    q: int
    cash: float
    pnl: float
    last_fills: list = field(default_factory=list)
    mids_last_round: list = field(default_factory=list)


@dataclass
class RoundRecord:
    round: int
    t: int
    mid: float          # 报价时的中间价
    q: int              # 报价时的库存
    bid: Price
    ask: Price
    fills: list
    pnl_after: float
    q_after: int


class QuoteGame:
    def __init__(self, params: MarketParams = MarketParams(), market=Market,
                 seed: int = 0, steps_per_round: int = 10, size: int = 3,
                 q_max: int | None = None):
        """size：每轮每一侧挂单的数量，成交满 size 笔这一侧就撤掉，直到下一轮重新报价。
        没有这个上限时，被价格穿过的旧报价会在一轮内每步都成交，库存会被甩来甩去。"""
        if params.n_steps % steps_per_round:
            raise ValueError("n_steps 必须是 steps_per_round 的整数倍")
        if size < 1:
            raise ValueError("size 至少为 1")
        self.params = params
        self.steps_per_round = steps_per_round
        self.size = size
        self.n_rounds = params.n_steps // steps_per_round
        self.seed = seed
        self.env = MarketMakingEnv(params, market=market, q_max=q_max)
        self.reset()

    def reset(self) -> View:
        self.env.reset(seed=self.seed)
        self.round = 0
        self.history: list[RoundRecord] = []
        self.fills: list[Fill] = []
        self.pnl_path = [self.env.pnl]
        self._mids_last_round = [self.env.S]
        return self.view()

    @property
    def done(self) -> bool:
        return self.round >= self.n_rounds

    def view(self) -> View:
        e = self.env
        return View(round=self.round, n_rounds=self.n_rounds, t=e.t,
                    time_left=self.params.time_left(e.t) / self.params.horizon,
                    mid=e.S, q=e.q, cash=e.cash, pnl=e.pnl,
                    last_fills=list(self.history[-1].fills) if self.history else [],
                    mids_last_round=list(self._mids_last_round))

    def play_round(self, bid: Price, ask: Price) -> View:
        if self.done:
            raise RuntimeError("这一局已经结束")
        if bid is not None and ask is not None and bid >= ask:
            raise ValueError(f"买价 {bid} 必须低于卖价 {ask}")
        e = self.env
        rec = RoundRecord(self.round, e.t, e.S, e.q, bid, ask, [], 0.0, 0)
        mids = [e.S]
        bid_left = ask_left = self.size
        for _ in range(self.steps_per_round):
            S, step = e.S, e.t
            db = np.nan if bid is None or bid_left == 0 else S - bid
            da = np.nan if ask is None or ask_left == 0 else ask - S
            e.step([db, da])
            info = e.last_info
            if info["bid_fill"]:
                rec.fills.append(Fill(step, "buy", bid, S))
                bid_left -= 1
            if info["ask_fill"]:
                rec.fills.append(Fill(step, "sell", ask, S))
                ask_left -= 1
            mids.append(e.S)
            self.pnl_path.append(e.pnl)
        rec.pnl_after, rec.q_after = e.pnl, e.q
        self.history.append(rec)
        self.fills.extend(rec.fills)
        self._mids_last_round = mids
        self.round += 1
        return self.view()

    # ------------------------------------------------------------ 结算

    def summary(self) -> dict:
        spread = sum(f.edge for f in self.fills)
        qs = [r.q for r in self.history] + [self.env.q]
        return {
            "pnl": self.env.pnl,
            "spread_pnl": spread,
            "inventory_pnl": self.env.pnl - spread,
            "n_fills": len(self.fills),
            "final_q": self.env.q,
            "max_abs_q": max(abs(x) for x in qs),
        }

    def quoting_style(self) -> dict:
        """报价习惯：平均半价差，以及报价中心随库存移动的斜率（A-S 的偏斜）。"""
        two = [r for r in self.history if r.bid is not None and r.ask is not None]
        out = {"avg_half_spread": np.nan, "skew_per_unit_q": np.nan}
        if two:
            out["avg_half_spread"] = float(np.mean([(r.ask - r.bid) / 2 for r in two]))
            qs = np.array([r.q for r in two], float)
            offset = np.array([(r.bid + r.ask) / 2 - r.mid for r in two])
            if len(two) >= 3 and qs.std() > 0:
                # 中心偏移 ≈ -slope · q；slope > 0 表示库存多时把报价往下压
                out["skew_per_unit_q"] = float(-np.polyfit(qs, offset, 1)[0])
        return out


Policy = Callable[[View], "tuple[Price, Price]"]


def play(game: QuoteGame, policy: Policy) -> QuoteGame:
    """用 policy 把一整局打完（policy: View -> (bid, ask)）。"""
    view = game.reset()
    while not game.done:
        view = game.play_round(*policy(view))
    return game


def strategy_policy(strategy: Strategy, params: MarketParams) -> Policy:
    """把 Strategy（输出离中间价的距离）变成游戏玩家（输出绝对价格）。"""
    def policy(view: View):
        db, da = strategy.quote(view.t, np.array([view.mid]), np.array([view.q]), params)
        bid = None if np.isnan(db[0]) else float(view.mid - db[0])
        ask = None if np.isnan(da[0]) else float(view.mid + da[0])
        return bid, ask
    return policy


# ------------------------------------------------------------ 输入解析（界面无关，便于测试）

MAX_DISTANCE = 20.0  # 报价离中间价超过这个距离，多半是手误


def parse_quote(text: str, mid: float, last_distances=None):
    """把玩家输入解析成 (bid, ask) 绝对价格。

    支持：
      "99.4 100.6"   直接报买价、卖价
      "d 0.8 0.6"    报离中间价的距离：买价 = mid - 0.8，卖价 = mid + 0.6
      ""             沿用上一轮的距离（围绕新的中间价）
      "- 100.6"      买侧不挂；"99.4 -" 卖侧不挂（距离模式同样可以用 -）
    出错时抛 ValueError，信息可以直接给玩家看。
    """
    s = text.strip().lower()
    if s == "":
        if last_distances is None:
            raise ValueError("第一轮没有可以沿用的报价，请输入买价和卖价")
        db, da = last_distances
        return (None if db is None else mid - db), (None if da is None else mid + da)

    parts = s.split()
    distance_mode = parts[0] == "d"
    if distance_mode:
        parts = parts[1:]
    if len(parts) != 2:
        raise ValueError("需要两个数：买价 卖价（或 d 买距离 卖距离），不挂的一侧写 -")

    def num(x):
        if x == "-":
            return None
        try:
            v = float(x)
        except ValueError:
            raise ValueError(f"看不懂 {x!r}，需要数字或 -") from None
        if not np.isfinite(v):
            raise ValueError("报价必须是有限的数字")
        return v

    a, b = num(parts[0]), num(parts[1])
    if distance_mode:
        bid = None if a is None else mid - a
        ask = None if b is None else mid + b
    else:
        bid, ask = a, b
    if bid is None and ask is None:
        raise ValueError("两侧都不挂就不是做市了，至少挂一侧")
    for name, p in (("买价", bid), ("卖价", ask)):
        if p is not None and abs(p - mid) > MAX_DISTANCE:
            raise ValueError(f"{name} {p:.2f} 离中间价 {mid:.2f} 太远，可能是手误")
    if bid is not None and ask is not None and bid >= ask:
        raise ValueError(f"买价 {bid:.2f} 必须低于卖价 {ask:.2f}")
    return bid, ask


def distances(bid: Price, ask: Price, mid: float):
    """绝对价格 → 离中间价的距离，用于"回车沿用上一轮"。"""
    return (None if bid is None else mid - bid), (None if ask is None else ask - mid)
