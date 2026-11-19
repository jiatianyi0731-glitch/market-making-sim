"""RL 线：MarketMakingEnv 的向量化版本，一次推进 n_envs 个 episode，只用于加速训练。

语义和 `MarketMakingEnv` 完全相同（观测、动作、奖励、q_max、NaN 不挂单），区别只有：
- 所有量都是形状 (n_envs,) 的数组，所有 episode 同时开始、同时结束（固定 n_steps）。
- 随机数从一个 Generator 里按 (n_envs,) 的形状抽，和 `simulator.run(n_paths=n_envs)`
  的消耗方式一样。n_envs=1 时与 `MarketMakingEnv` 逐步一致（tests/test_vec_env.py 检验）。

最终评估仍然用原来的 `MarketMakingEnv` + `rollout`，和 A-S 基准走完全相同的代码路径。
"""
from __future__ import annotations

import numpy as np

from .market import Market, MarketParams
from .strategies import apply_inventory_limit


class VecMarketMakingEnv:
    obs_names = ("inventory", "time_left_frac", "recent_vol")

    def __init__(self, n_envs: int, params: MarketParams = MarketParams(),
                 inventory_penalty: float = 0.0, vol_window: int = 20,
                 market=Market, q_max: int | None = None, seed: int | None = None):
        self.n_envs = n_envs
        self.params = params
        self.inventory_penalty = inventory_penalty
        self.vol_window = vol_window
        self.market_factory = market
        self.q_max = q_max
        self._rng = np.random.default_rng(seed)
        self._needs_reset = True

    def reset(self, seed: int | None = None) -> np.ndarray:
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        self.market = self.market_factory(self.params, self._rng)
        n = self.n_envs
        self.t = 0
        self.S = np.full(n, float(self.params.S0))
        self.cash = np.zeros(n)
        self.q = np.zeros(n, dtype=np.int64)
        self._mids = np.empty((n, self.params.n_steps + 1))
        self._mids[:, 0] = self.S
        self._needs_reset = False
        return self._obs()

    @property
    def pnl(self) -> np.ndarray:
        return self.cash + self.q * self.S

    def step(self, delta_bid, delta_ask):
        """delta_bid / delta_ask：形状 (n_envs,)。返回 (obs, reward, done, info)。"""
        if self._needs_reset:
            raise RuntimeError("episode 已结束（或还没开始），先调用 reset()")
        db = np.broadcast_to(np.asarray(delta_bid, dtype=float), (self.n_envs,))
        da = np.broadcast_to(np.asarray(delta_ask, dtype=float), (self.n_envs,))
        db, da = apply_inventory_limit(db, da, self.q, self.q_max)
        pnl_before = self.pnl

        bid_fill, ask_fill = self.market.sample_fills(db, da)
        self.cash = (self.cash - np.where(bid_fill, self.S - db, 0.0)
                     + np.where(ask_fill, self.S + da, 0.0))
        self.q = self.q + bid_fill.astype(np.int64) - ask_fill.astype(np.int64)

        self.S = self.market.next_mid(self.S, bid_fill, ask_fill)
        self.t += 1
        self._mids[:, self.t] = self.S

        reward = self.pnl - pnl_before - self.inventory_penalty * self.q.astype(float) ** 2
        done = self.t == self.params.n_steps
        self._needs_reset = done
        info = {"bid_fill": bid_fill, "ask_fill": ask_fill, "pnl": self.pnl}
        return self._obs(), reward, done, info

    def _obs(self) -> np.ndarray:
        lo = max(0, self.t - self.vol_window)
        diffs = np.diff(self._mids[:, lo:self.t + 1], axis=1)
        if diffs.shape[1] >= 2:
            vol = diffs.std(axis=1, ddof=1) / np.sqrt(self.params.dt)
        else:
            vol = np.full(self.n_envs, self.params.sigma)
        tl = np.full(self.n_envs, self.params.time_left(self.t) / self.params.horizon)
        return np.stack([self.q.astype(float), tl, vol], axis=1)
