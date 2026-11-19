"""M7：gym 风格的强化学习接口（只提供接口，不训练）.

- 单条路径（不向量化），一个 episode = 一次完整的 n_steps 模拟。
- obs    = [q, (T-t)/T, 近期波动]，float 数组，形状 (3,)
    近期波动 = 最近 vol_window 步中间价变化的标准差 / √Δt，和 σ 同一量纲；
    历史少于 2 步时用 params.sigma 作为先验。
- action = (delta_bid, delta_ask)，相对中间价的距离；NaN 表示该侧不挂单
- reward = ΔPnL - inventory_penalty · q²（q 为这一步结束后的库存）
- done   = t == n_steps

成交和价格演化直接复用 Market，所以 M6 的 InformedMarket 也能接进来：
    MarketMakingEnv(market=InformedMarket.factory(0.5, 2.0))

和 simulator.run 消耗随机数的顺序完全一样：同一个 seed 下，用某个策略跑一个 episode，
得到的路径和 run(strategy, n_paths=1, seed=seed) 逐步一致（tests/test_env.py 检验了这一点）。
"""
from __future__ import annotations

import numpy as np

from .market import Market, MarketParams
from .strategies import Strategy, apply_inventory_limit


class MarketMakingEnv:
    obs_names = ("inventory", "time_left_frac", "recent_vol")

    def __init__(self, params: MarketParams = MarketParams(),
                 inventory_penalty: float = 0.0, vol_window: int = 20,
                 market=Market, q_max: int | None = None, seed: int | None = None):
        self.params = params
        self.inventory_penalty = inventory_penalty
        self.vol_window = vol_window
        self.market_factory = market  # (params, rng) -> Market，可传 InformedMarket.factory(π, κ)
        self.q_max = q_max            # 库存硬上限：到上限的那一侧报价会被强制改成 NaN
        self._rng = np.random.default_rng(seed)
        self._needs_reset = True

    # ------------------------------------------------------------ gym 接口

    def reset(self, seed: int | None = None) -> np.ndarray:
        """开始新的 episode。传 seed 可复现；不传则沿用构造时的 seed 序列继续抽。"""
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        self.market = self.market_factory(self.params, self._rng)

        self.t = 0
        self.S = float(self.params.S0)
        self.cash = 0.0
        self.q = 0
        self._mids = [self.S]
        self._needs_reset = False
        self.last_info: dict = {}
        return self._obs()

    def step(self, action) -> tuple[np.ndarray, float, bool]:
        if self._needs_reset:
            raise RuntimeError("episode 已结束（或还没开始），先调用 reset()")
        db, da = np.asarray(action, dtype=float).reshape(2)
        q_arr = np.array([self.q])
        db_arr, da_arr = apply_inventory_limit(np.array([db]), np.array([da]), q_arr, self.q_max)
        S_arr = np.array([self.S])
        pnl_before = self.pnl

        bid_fill, ask_fill = self.market.sample_fills(db_arr, da_arr)
        bf, af = bool(bid_fill[0]), bool(ask_fill[0])
        if bf:
            self.cash -= self.S - db_arr[0]
            self.q += 1
        if af:
            self.cash += self.S + da_arr[0]
            self.q -= 1

        self.S = float(self.market.next_mid(S_arr, bid_fill, ask_fill)[0])
        self._mids.append(self.S)
        self.t += 1

        reward = self.pnl - pnl_before - self.inventory_penalty * self.q ** 2
        done = self.t == self.params.n_steps
        self._needs_reset = done
        self.last_info = {"bid_fill": bf, "ask_fill": af, "pnl": self.pnl,
                          "delta_bid": db_arr[0], "delta_ask": da_arr[0]}
        return self._obs(), float(reward), done

    # ------------------------------------------------------------ 辅助

    @property
    def pnl(self) -> float:
        """盯市盈亏 = 现金 + q × 中间价。"""
        return self.cash + self.q * self.S

    def _obs(self) -> np.ndarray:
        diffs = np.diff(self._mids[-(self.vol_window + 1):])
        vol = diffs.std(ddof=1) / np.sqrt(self.params.dt) if len(diffs) >= 2 else self.params.sigma
        return np.array([self.q, self.params.time_left(self.t) / self.params.horizon, vol])

    def strategy_action(self, strategy: Strategy) -> np.ndarray:
        """用现有策略在当前状态下给出 action，方便拿 A-S 当 RL 的基准或做模仿学习。"""
        db, da = strategy.quote(self.t, np.array([self.S]), np.array([self.q]), self.params)
        return np.array([db[0], da[0]])


def rollout(env: MarketMakingEnv, policy, seed: int | None = None) -> dict:
    """跑一个完整 episode。policy: obs -> action（或传一个 Strategy）。"""
    obs = env.reset(seed)
    total, done = 0.0, False
    while not done:
        action = env.strategy_action(policy) if isinstance(policy, Strategy) else policy(obs)
        obs, r, done = env.step(action)
        total += r
    return {"total_reward": total, "final_pnl": env.pnl, "final_q": env.q}
